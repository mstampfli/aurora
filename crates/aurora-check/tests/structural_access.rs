//! Structural component access enters the section 6.2 access set.
//!
//! The race-freedom theorem the checker enforces is proved over what a system
//! TOUCHES. A query declares its own access, so `&mut Pos` was never the
//! problem. Everything that changes component storage without naming it in a
//! query was invisible:
//!
//!   - `spawn(Pos { .. })` CREATES a row in a column another system iterates;
//!   - `despawn(e)` destroys every row that entity owns, in every column;
//!   - `world_clear()` and `scene_load(..)` destroy all of them, everywhere;
//!   - `scene_save(..)` reads all of them.
//!
//! `attach`/`detach` were already counted. The rest contributed NOTHING, so a
//! system that destroys rows shared a parallel layer with one iterating them,
//! and the compiler said the layer was race-free while emitting the race.
//! Measured before this: {reaper despawns, spawner spawns Pos, mover writes
//! Pos} in one layer, ~1100 entities, every entity spawned with `x: 0` - and
//! 940 of them read back another system's write, through a pointer into a row a
//! concurrent despawn had vacated and a concurrent spawn had reused. No crash,
//! no diagnostic, every run.
//!
//! Each case here is a pair: the unordered form must be REFUSED, and the same
//! program with an `after(..)` must be accepted. A test that only checks the
//! refusal cannot tell a rule from a blanket ban.

use aurora_parser::parse_str;

fn errors(src: &str) -> Vec<String> {
    let (module, diags) = parse_str(src);
    assert!(
        !diags.iter().any(|d| d.is_error()),
        "source failed to parse: {:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    aurora_check::check(&module)
        .iter()
        .filter(|d| d.is_error())
        .map(|d| d.message.clone())
        .collect()
}

/// The one error this file is about, and nothing else.
fn unordered_conflict(errs: &[String]) -> bool {
    errs.iter().any(|e| e.contains("but are not ordered"))
}

fn assert_refused(src: &str, what: &str) {
    let errs = errors(src);
    assert!(
        unordered_conflict(&errs),
        "{what}: expected an unordered-conflict error, got {errs:?}"
    );
}

fn assert_accepted(src: &str, what: &str) {
    let errs = errors(src);
    assert!(errs.is_empty(), "{what}: expected no errors, got {errs:?}");
}

const COMPS: &str = "component Pos { x: i64 }\ncomponent Vel { x: i64 }\ncomponent Dead { }\n";

// --- spawn -----------------------------------------------------------------

/// `spawn(Pos { .. })` is a WRITE of `Pos`.
///
/// It was left out on the grounds that it mints an id no other system can be
/// holding. That is true of the id and false of the component: whether the new
/// entity is in the other system's match set this frame or the next was decided
/// by which thread got there first, and which system observes the other's write
/// is exactly what section 6.2 exists to make a property of the program.
#[test]
fn spawning_a_component_conflicts_with_a_system_that_reads_it() {
    assert_refused(
        &format!(
            "{COMPS}
             system maker() {{ spawn(Pos {{ x: 1 }}) }}
             system reader() {{ for p in query<&Pos> {{ let _ = p.x }} }}
             fn main() {{ run_systems() }}"
        ),
        "spawn(Pos) beside a reader of Pos",
    );
}

#[test]
fn spawning_is_fine_once_the_two_are_ordered() {
    assert_accepted(
        &format!(
            "{COMPS}
             system maker() {{ spawn(Pos {{ x: 1 }}) }}
             system reader() after(maker) {{ for p in query<&Pos> {{ let _ = p.x }} }}
             fn main() {{ run_systems() }}"
        ),
        "spawn(Pos) ordered before a reader of Pos",
    );
}

/// And it is a write of the components it NAMES, not of everything.
///
/// The distinction matters: a rule that made `spawn` conflict with every system
/// would be easy to write and would refuse programs that cannot race.
#[test]
fn spawning_one_component_does_not_conflict_with_a_reader_of_another() {
    assert_accepted(
        &format!(
            "{COMPS}
             system maker() {{ spawn(Pos {{ x: 1 }}) }}
             system reader() {{ for v in query<&Vel> {{ let _ = v.x }} }}
             fn main() {{ run_systems() }}"
        ),
        "spawn(Pos) beside a reader of Vel",
    );
}

// --- attach / detach (already counted; kept so they stay counted) ----------

#[test]
fn attaching_a_component_conflicts_with_a_system_that_reads_it() {
    assert_refused(
        &format!(
            "{COMPS}
             system marker() {{ for (e, p) in query<Entity, &Pos> {{ attach(e, Dead {{ }}) }} }}
             system counter() {{ for d in query<&Dead> {{ let _ = 1 }} }}
             fn main() {{ run_systems() }}"
        ),
        "attach(Dead) beside a reader of Dead",
    );
}

#[test]
fn detaching_a_component_conflicts_with_a_system_that_reads_it() {
    assert_refused(
        &format!(
            "{COMPS}
             system cleaner() {{ for (e, d) in query<Entity, &Dead> {{ detach(e, Pos) }} }}
             system reader() {{ for p in query<&Pos> {{ let _ = p.x }} }}
             fn main() {{ run_systems() }}"
        ),
        "detach(Pos) beside a reader of Pos",
    );
}

// --- through a helper ------------------------------------------------------

/// Structural access one call deep counts, exactly as a query one call deep
/// does. A rule that only reads the system's own body can be defeated by moving
/// the line into a function.
#[test]
fn structural_access_through_a_helper_still_counts() {
    assert_refused(
        &format!(
            "{COMPS}
             fn make() {{ spawn(Pos {{ x: 1 }}) }}
             system maker() {{ make() }}
             system reader() {{ for p in query<&Pos> {{ let _ = p.x }} }}
             fn main() {{ run_systems() }}"
        ),
        "spawn(Pos) inside a helper the system calls",
    );
}

// --- no false positives ----------------------------------------------------

/// Two readers of one component never conflict, and a system with no component
/// access at all conflicts with nothing.
#[test]
fn readers_and_bystanders_are_left_alone() {
    assert_accepted(
        &format!(
            "{COMPS}
             system a() {{ for p in query<&Pos> {{ let _ = p.x }} }}
             system b() {{ for p in query<&Pos> {{ let _ = p.x }} }}
             system c() {{ let _ = 1 }}
             fn main() {{ run_systems() }}"
        ),
        "two readers of Pos and one bystander",
    );
}

/// A run condition may not change the world - including structurally.
///
/// It runs while the scheduler is deciding what to run, so a write there changes
/// the answer for every system after it.
#[test]
fn a_run_condition_may_not_spawn() {
    let errs = errors(&format!(
        "{COMPS}
         fn ready() -> bool {{ spawn(Pos {{ x: 1 }}); true }}
         system s() run_if(ready) {{ let _ = 1 }}
         fn main() {{ run_systems() }}"
    ));
    assert!(
        errs.iter().any(|e| e.contains("writes `Pos`")),
        "a run condition that spawns Pos must be refused, got {errs:?}"
    );
}

// --- the builtins that touch what they do not name -------------------------
//
// `despawn`, `world_clear` and `scene_load` create or destroy component rows
// without naming a component anywhere, so there is no set of names to put in a
// write set: which components an entity carries is not known statically. They
// conflict with any system that touches any component. `scene_save` reads every
// component, so it conflicts with any system that writes one.
//
// Driven off one `world` column in aurora-abi's builtin table, so a builtin that
// joins the family is a row rather than an edit to the analysis.

#[test]
fn despawning_conflicts_with_a_system_that_reads_any_component() {
    assert_refused(
        &format!(
            "{COMPS}
             system reaper() {{ for (e, d) in query<Entity, &Dead> {{ despawn(e) }} }}
             system reader() {{ for p in query<&Pos> {{ let _ = p.x }} }}
             fn main() {{ run_systems() }}"
        ),
        "despawn beside a reader of an unrelated component",
    );
}

#[test]
fn world_clear_conflicts_with_a_system_that_reads_any_component() {
    assert_refused(
        &format!(
            "{COMPS}
             system wiper() {{ world_clear() }}
             system reader() {{ for p in query<&Pos> {{ let _ = p.x }} }}
             fn main() {{ run_systems() }}"
        ),
        "world_clear beside a reader",
    );
}

#[test]
fn scene_load_conflicts_with_a_system_that_reads_any_component() {
    assert_refused(
        &format!(
            "{COMPS}
             system loader() {{ scene_load(\"save.scn\") }}
             system reader() {{ for p in query<&Pos> {{ let _ = p.x }} }}
             fn main() {{ run_systems() }}"
        ),
        "scene_load beside a reader",
    );
}

/// `scene_save` READS everything, so it races a writer and not a reader.
#[test]
fn scene_save_conflicts_with_a_writer_but_not_with_a_reader() {
    assert_refused(
        &format!(
            "{COMPS}
             system saver() {{ scene_save(\"save.scn\") }}
             system mover() {{ for p in query<&mut Pos> {{ p.x = p.x + 1 }} }}
             fn main() {{ run_systems() }}"
        ),
        "scene_save beside a writer",
    );
    assert_accepted(
        &format!(
            "{COMPS}
             system saver() {{ scene_save(\"save.scn\") }}
             system reader() {{ for p in query<&Pos> {{ let _ = p.x }} }}
             fn main() {{ run_systems() }}"
        ),
        "scene_save beside a reader",
    );
}

/// Ordered, it is fine - the rule is about which of them observes the other, not
/// a ban on destroying the world from a system.
#[test]
fn a_world_destroying_system_is_fine_once_it_is_ordered() {
    assert_accepted(
        &format!(
            "{COMPS}
             system wiper() {{ world_clear() }}
             system reader() after(wiper) {{ for p in query<&Pos> {{ let _ = p.x }} }}
             fn main() {{ run_systems() }}"
        ),
        "world_clear ordered before a reader",
    );
}

/// And it does not conflict with a system that touches NO component at all -
/// otherwise this would be a ban rather than a rule.
#[test]
fn a_world_destroying_system_does_not_conflict_with_a_bystander() {
    assert_accepted(
        &format!(
            "{COMPS}
             system wiper() {{ world_clear() }}
             system bystander() {{ let _ = 1 + 1 }}
             fn main() {{ run_systems() }}"
        ),
        "world_clear beside a system that touches nothing",
    );
}

/// Through a helper, like every other kind of access.
#[test]
fn universal_access_through_a_helper_still_counts() {
    assert_refused(
        &format!(
            "{COMPS}
             fn reset() {{ world_clear() }}
             system wiper() {{ reset() }}
             system reader() {{ for p in query<&Pos> {{ let _ = p.x }} }}
             fn main() {{ run_systems() }}"
        ),
        "world_clear inside a helper the system calls",
    );
}

/// A run condition may not destroy the world either: it runs while the scheduler
/// is deciding what to run.
#[test]
fn a_run_condition_may_not_clear_the_world() {
    let errs = errors(&format!(
        "{COMPS}
         fn ready() -> bool {{ world_clear(); true }}
         system s() run_if(ready) {{ let _ = 1 }}
         fn main() {{ run_systems() }}"
    ));
    assert!(
        errs.iter().any(|e| e.contains("reaches `world_clear`")),
        "a run condition that clears the world must be refused, got {errs:?}"
    );
}

/// A COMPONENT NAMED FROM OUTSIDE ITS MODULE IS THE SAME COMPONENT.
///
/// `spawn`/`attach`/`detach` record what they touch into the same access set that
/// queries fill, so both have to spell the component the same way. They did not:
/// queries join the path (`sim::Hull`) and structural access read only the last
/// segment, which agree inside the module - the flattener collapses the path to
/// one segment there - and differ the moment the component is named from outside
/// it.
///
/// The cost was a data race the analysis could not see. These two systems write
/// one column; with the component at TOP LEVEL, where the two spellings coincide,
/// the conflict is correctly refused (the control below). With it in a module, it
/// was accepted in silence and the two were free to share a parallel layer.
#[test]
fn a_module_components_name_is_the_same_in_a_query_and_in_a_spawn() {
    let errs = errors(
        "mod sim {
             component Hull { x: i64 }
             system tick() stage(FixedUpdate) {
                 for b in query<&mut Hull> { b.x = b.x + 1 }
             }
         }
         system outside() stage(FixedUpdate) {
             let e = spawn(sim::Hull { x: 0 })
         }
         fn main() { run_systems() }",
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("conflict on component `sim::Hull`")),
        "a spawn naming another module's component must conflict with a query on \
         it, exactly as it does when the names happen to coincide: {errs:?}"
    );
}

/// THE CONTROL that made the above measurable: the identical shape with the
/// component at top level, where the last segment and the joined path are the
/// same string. This was refused before the fix and must stay refused.
#[test]
fn the_same_conflict_is_refused_when_the_names_coincide() {
    let errs = errors(
        "component Hull { x: i64 }
         system tick() stage(FixedUpdate) {
             for b in query<&mut Hull> { b.x = b.x + 1 }
         }
         system outside() stage(FixedUpdate) {
             let e = spawn(Hull { x: 0 })
         }
         fn main() { run_systems() }",
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("conflict on component `Hull`")),
        "the top-level case must remain refused: {errs:?}"
    );
}
