//! A JOB'S IMPLEMENTATIONS MUST PARTITION THE ENTITIES THEY SELECT (E0215).
//!
//! One implementation per job is the rule; a second is legal only when the shape
//! of the computation differs AND the split has a checkable boundary. This is the
//! boundary being checked, so every RED case is paired with a control that makes
//! the same split correctly - a check that reported every multi-system job would
//! "catch" the planted violation while being useless.

use aurora_check::check;
use aurora_parser::parse_str;

fn errors(src: &str) -> Vec<String> {
    let (module, pdiags) = parse_str(src);
    assert!(
        !pdiags.iter().any(|d| d.is_error()),
        "source failed to parse: {:?}",
        pdiags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    check(&module)
        .into_iter()
        .filter(|d| d.is_error())
        .map(|d| d.message)
        .collect()
}

const OVERLAPPING: &str = "component Motion { x: f64 }
     component Walker { s: i64 }
     component Flyer  { s: i64 }
     system move_walkers() stage(FixedUpdate) job(move) {
         for m in query<&mut Motion, +Walker> { m.x = m.x + 1.0 }
     }
     system move_flyers() stage(FixedUpdate) job(move) after(move_walkers) {
         for m in query<&mut Motion, +Flyer> { m.x = m.x + 2.0 }
     }
     fn main() { run_systems() }";

/// `+Walker` beside `!Walker`: every entity is selected by exactly one of them.
const PARTITIONED: &str = "component Motion { x: f64 }
     component Walker { s: i64 }
     system move_walkers() stage(FixedUpdate) job(move) {
         for m in query<&mut Motion, +Walker> { m.x = m.x + 1.0 }
     }
     system move_others() stage(FixedUpdate) job(move) after(move_walkers) {
         for m in query<&mut Motion, !Walker> { m.x = m.x + 2.0 }
     }
     fn main() { run_systems() }";

#[test]
fn two_implementations_that_both_claim_an_entity_are_refused() {
    let e = errors(OVERLAPPING);
    assert!(
        e.iter()
            .any(|m| m.contains("claims") && m.contains("Flyer")),
        "an entity with both capabilities is claimed twice and must be refused: {e:?}"
    );
}

#[test]
fn two_implementations_that_leave_an_entity_unhandled_are_refused() {
    // The same program: an entity with NEITHER capability is selected by nothing,
    // so the job silently does not happen to it.
    let e = errors(OVERLAPPING);
    assert!(
        e.iter()
            .any(|m| m.contains("none of its systems") && m.contains("none of them")),
        "an entity with neither capability is handled by nothing: {e:?}"
    );
}

#[test]
fn a_real_partition_is_left_alone() {
    // THE CONTROL. Without it, a check that fired on every job with two systems
    // would pass the two tests above while being worthless.
    let e = errors(PARTITIONED);
    assert!(
        !e.iter().any(|m| m.contains("job(move)")),
        "a correct `+X` / `!X` split was reported: {e:?}"
    );
}

#[test]
fn one_implementation_is_not_a_partition_question() {
    // A job with a single system that filters is not a gap - it is a job that
    // applies to flyers. Demanding a partition here would report every such job.
    let e = errors(
        "component Motion { x: f64 }
         component Flyer { s: i64 }
         system move_flyers() stage(FixedUpdate) job(move) {
             for m in query<&mut Motion, +Flyer> { m.x = m.x + 1.0 }
         }
         fn main() { run_systems() }",
    );
    assert!(
        !e.iter().any(|m| m.contains("job(move)")),
        "a single implementation was asked to partition: {e:?}"
    );
}

#[test]
fn systems_without_a_job_are_not_partitioned() {
    // The declaration is what opts a system in. Two unrelated systems that happen
    // to filter differently are not two implementations of anything.
    let e = errors(
        "component Motion { x: f64 }
         component Walker { s: i64 }
         component Flyer  { s: i64 }
         system a() stage(FixedUpdate) {
             for m in query<&mut Motion, +Walker> { m.x = m.x + 1.0 }
         }
         system b() stage(FixedUpdate) after(a) {
             for m in query<&mut Motion, +Flyer> { m.x = m.x + 2.0 }
         }
         fn main() { run_systems() }",
    );
    assert!(
        !e.iter()
            .any(|m| m.contains("E0215") || m.contains("claims")),
        "systems with no `job` were partitioned: {e:?}"
    );
}

/// TWO IMPLEMENTATIONS THAT DO NOT FILTER AT ALL, which is the shape the design
/// document says the `pose` job is in today: `play_character` and
/// `play_player_body`, both selecting unconditionally.
///
/// It is also the case that made the message wrong. With no capability
/// components anywhere there is nothing for "none of them" to refer to, so the
/// report has to say `every entity` - naming a set the program never mentions is
/// the same defect as a comment asserting something untrue.
#[test]
fn two_unfiltered_implementations_claim_every_entity() {
    let e = errors(
        "component Pose { f: i64 }
         system play_character() stage(FixedUpdate) job(pose) {
             for p in query<&mut Pose> { p.f = 1 }
         }
         system play_player_body() stage(FixedUpdate) job(pose) after(play_character) {
             for p in query<&mut Pose> { p.f = 2 }
         }
         fn main() { run_systems() }",
    );
    assert!(
        e.iter().any(|m| m.contains("claims every entity")),
        "two unconditional implementations must be reported, and named as every \
         entity rather than as a combination of capabilities: {e:?}"
    );
    assert!(
        !e.iter().any(|m| m.contains("none of them")),
        "there are no capability components here, so nothing may be described by \
         its absence: {e:?}"
    );
}

/// READING A COMPONENT IS A FILTER, and until it counted as one the check was
/// blind to the only kind of partition this game writes: its systems select by
/// binding `&Boss` or `&Player`, not by `+`/`!`.
///
/// This is the POSITIVE case - a read term taking part in a real partition.
/// `&Boss` beside `!Boss`, both over the same subject, selects every entity
/// exactly once.
#[test]
fn a_read_term_can_partition() {
    let e = errors(
        "component Blow { n: i64 }
         component Boss { k: i64 }
         system creature_blow() stage(FixedUpdate) job(blow) {
             for (x, b) in query<&mut Blow, &Boss> { x.n = b.k }
         }
         system player_blow() stage(FixedUpdate) job(blow) after(creature_blow) {
             for x in query<&mut Blow, !Boss> { x.n = 1 }
         }
         fn main() { run_systems() }",
    );
    assert!(
        !e.iter()
            .any(|m| m.contains("claims") || m.contains("handles")),
        "a read term in a real partition was reported as a fork: {e:?}"
    );
}

/// And IDENTITY components do NOT partition, however natural the split reads.
///
/// `&Boss` beside `&Player` looks like "creatures here, the player there", but
/// nothing says an entity cannot be both, so one is claimed twice and an entity
/// that is neither is dropped. It is `+Walker` beside `+Flyer` wearing different
/// clothes - which is what the game would have to answer for before `job(blow)`
/// could go on its two blade-resolvers.
#[test]
fn two_identity_reads_are_not_a_partition() {
    let e = errors(
        "component Blow { n: i64 }
         component Boss { k: i64 }
         component Player { k: i64 }
         system creature_blow() stage(FixedUpdate) job(blow) {
             for (x, b) in query<&mut Blow, &Boss> { x.n = b.k }
         }
         system player_blow() stage(FixedUpdate) job(blow) after(creature_blow) {
             for (x, p) in query<&mut Blow, &Player> { x.n = p.k }
         }
         fn main() { run_systems() }",
    );
    assert!(
        e.iter().any(|m| m.contains("Boss + Player")),
        "an entity carrying both must be reported as claimed twice: {e:?}"
    );
}

/// An OPTIONAL term constrains nothing - an entity is selected whether it has
/// the component or not - so it cannot partition anything.
#[test]
fn an_optional_term_does_not_partition() {
    let e = errors(
        "component Pose { f: i64 }
         component Hat  { n: i64 }
         system a() stage(FixedUpdate) job(pose) {
             for (p, h) in query<&mut Pose, ?&Hat> { p.f = 1 }
         }
         system b() stage(FixedUpdate) job(pose) after(a) {
             for p in query<&mut Pose> { p.f = 2 }
         }
         fn main() { run_systems() }",
    );
    assert!(
        e.iter().any(|m| m.contains("claims every entity")),
        "an optional term is not a partition and must not read as one: {e:?}"
    );
}
