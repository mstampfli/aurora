//! WHICH LAYER A COMPONENT BELONGS TO (`@sim`/`@frame`, E0332/E0333/E0334).
//!
//! Every RED case is paired with a CONTROL differing in one property. The rule
//! exists because a component nobody declared is indistinguishable from one
//! nobody thought about, so the cases that matter are the ones where the
//! difference is a single declaration.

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

#[test]
fn sim_state_with_an_owner_is_clean() {
    let e = errors(
        "@sim
         component Body { x: i64 }
         system physics(dt: Time) stage(FixedUpdate) owns(Body) {
             for b in query<&mut Body> { b.x = 0 }
         }
         fn main() {}",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn sim_state_with_no_owner_is_refused() {
    // THE PAIR. Identical but for the `owns`, so what the test proves is that the
    // DECLARATION is doing the work.
    let e = errors(
        "@sim
         component Body { x: i64 }
         system physics(dt: Time) stage(FixedUpdate) {
             for b in query<&mut Body> { b.x = 0 }
         }
         fn main() {}",
    );
    assert_eq!(e.len(), 1, "{e:?}");
    assert!(
        e[0].contains("`Body` is `@sim` and no system owns it"),
        "{}",
        e[0]
    );
}

#[test]
fn an_undeclared_component_is_not_yet_an_error() {
    // NOT MANDATORY YET, and deliberately so: requiring a layer on every
    // component is a flag day that cannot land until the ones wanting an owner
    // have one. The population is visible debt, not a build break.
    let e = errors(
        "component Body { x: i64 }
         system physics(dt: Time) stage(FixedUpdate) {
             for b in query<&mut Body> { b.x = 0 }
         }
         fn main() {}",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn a_rule_may_not_read_what_the_frame_owns() {
    let e = errors(
        "@frame
         component Cam { yaw: f64 }
         @sim
         component Body { x: i64 }
         system physics(dt: Time) stage(FixedUpdate) owns(Body) {
             for (b, c) in query<&mut Body, &Cam> { b.x = c.yaw as i64 }
         }
         fn main() {}",
    );
    assert_eq!(e.len(), 1, "{e:?}");
    assert!(e[0].contains("reads `Cam`"), "{}", e[0]);
    assert!(e[0].contains("physics"), "{}", e[0]);
}

#[test]
fn a_mut_term_on_frame_state_is_a_read() {
    // `&mut T` GRANTS READ CAPABILITY, so a fixed-step system holding it can ask
    // the picture what is true whether or not it happens to look - and the rule
    // is about what a rule CAN depend on. Found on `sim::Effort`, which
    // `player_tick` owns and reads through `&mut` every tick: it passed `@frame`
    // in silence because the check collected only `Read`/`OptRead`.
    //
    // Reported as a READ, not as a write. There is no write-only query term, so
    // "a tick that writes presentation state and never reads it" cannot be
    // written in this language, and a second diagnostic for it would name a
    // violation that never occurs on its own.
    let e = errors(
        "@frame
         component Cam { yaw: f64 }
         system physics(dt: Time) stage(FixedUpdate) {
             for c in query<&mut Cam> { c.yaw = 0.0 }
         }
         fn main() {}",
    );
    assert_eq!(e.len(), 1, "{e:?}");
    assert!(e[0].contains("reads `Cam`"), "{}", e[0]);
    assert!(e[0].contains("physics"), "{}", e[0]);
}

#[test]
fn the_frame_may_write_what_the_frame_owns() {
    // CONTROL, and the reason the write case cannot simply be folded into the
    // read one: writing frame state is exactly what the frame is for.
    let e = errors(
        "@frame
         component Cam { yaw: f64 }
         system draw(dt: Time) {
             for c in query<&mut Cam> { c.yaw = 0.0 }
         }
         fn main() {}",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn frame_state_may_have_an_owner() {
    // Ownership and layer are DIFFERENT PROPERTIES. `@frame` says no rule
    // depends on the value, which is why it may be written from anywhere; it
    // does not say a single writer is forbidden. Someone who wants one system
    // authoritative over the camera is asking for a real guarantee, and there is
    // no reason to refuse it.
    let e = errors(
        "@frame
         component Cam { yaw: f64 }
         system draw(dt: Time) owns(Cam) {
             for c in query<&mut Cam> { c.yaw = 0.0 }
         }
         fn main() {}",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn a_plain_field_write_with_no_owner_is_refused() {
    // THE CASE THAT WENT SILENT. A previous version of this check shortened the
    // component name before looking it up, so the mailbox map and the plain-field
    // test disagreed about which component was being asked about, and the answer
    // came back "nothing is written" for everything. `sim::Player` - seventeen
    // mutable sites, `p.dead = p.dead + 1`, no owner - passed clean.
    //
    // A component that assigns a plain field and has no owner must be refused,
    // and that is the whole point of the rule.
    let e = errors(
        "@sim
         component Player { dead: i64 }
         system tick(dt: Time) stage(FixedUpdate) {
             for p in query<&mut Player> { p.dead = p.dead + 1 }
         }
         fn main() {}",
    );
    assert_eq!(e.len(), 1, "{e:?}");
    assert!(e[0].contains("Player"), "{}", e[0]);
}

#[test]
fn sim_state_nobody_writes_needs_no_owner() {
    // WHAT IS NEVER WRITTEN CANNOT HAVE TWO WRITERS. The rule exists so a value
    // a rule depends on has one answer; a component spawned once and read for
    // the rest of its life cannot disagree with itself, and demanding an owner
    // would mean nominating a system to write something it never writes.
    // Measured in poly-souls: `arena::Room`, `sim::Npc` and `sim::RootMotion`
    // are all spawn-and-read, with no `&mut` anywhere in the tree.
    let e = errors(
        "@sim
         component Room { a: i64 }
         system pick(dt: Time) stage(FixedUpdate) {
             for r in query<&Room> { let _ = r.a }
         }
         fn main() {}",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn a_rule_may_not_select_on_what_the_frame_owns() {
    // MEMBERSHIP IS A QUESTION TOO. `+T` and `!T` bind nothing, so they are
    // neither `Read` nor `Write` and both earlier passes walked past them - but a
    // system whose match set depends on whether an entity HAS a component is
    // asking the picture what is true just as much as one that reads a field.
    // Found on `sim::RootMotion`, which `anim::ground` (stage(FixedUpdate))
    // selects on with `+sim::RootMotion`.
    let e = errors(
        "@frame
         component Tagged { }
         component Body { x: i64 }
         system physics(dt: Time) stage(FixedUpdate) {
             for b in query<&mut Body, +Tagged> { b.x = 0 }
         }
         fn main() {}",
    );
    assert_eq!(e.len(), 1, "{e:?}");
    assert!(e[0].contains("selects on `Tagged`"), "{}", e[0]);
}

#[test]
fn the_frame_may_select_on_what_the_frame_owns() {
    // CONTROL: selecting on frame state from a frame system is ordinary.
    let e = errors(
        "@frame
         component Tagged { }
         component Body { x: i64 }
         system draw(dt: Time) {
             for b in query<&mut Body, +Tagged> { b.x = 0 }
         }
         fn main() {}",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn the_frame_may_read_what_the_frame_owns() {
    // CONTROL. The same read from a system that is NOT on the fixed step. The
    // rule is about the simulation depending on the picture, not about who is
    // allowed to look at it.
    let e = errors(
        "@frame
         component Cam { yaw: f64 }
         system draw(dt: Time) {
             for c in query<&Cam> { let _ = c.yaw }
         }
         fn main() {}",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn reading_it_through_a_helper_is_still_reading_it() {
    // A rule that only looked at the system's own text would be evaded by moving
    // one line into a function, which is not a fix and would be a very easy one
    // to reach for.
    let e = errors(
        "@frame
         component Cam { yaw: f64 }
         fn peek() -> f64 {
             let mut y = 0.0
             for c in query<&Cam> { y = c.yaw }
             y
         }
         system physics(dt: Time) stage(FixedUpdate) { let _ = peek() }
         fn main() {}",
    );
    assert_eq!(e.len(), 1, "{e:?}");
    assert!(e[0].contains("reads `Cam`"), "{}", e[0]);
}

#[test]
fn a_component_belongs_to_one_layer() {
    let e = errors(
        "@sim
         @frame
         component Cam { yaw: f64 }
         fn main() {}",
    );
    assert!(
        e.iter().any(|m| m.contains("both `@sim` and `@frame`")),
        "{e:?}"
    );
}
