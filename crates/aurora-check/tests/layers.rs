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
    assert!(e[0].contains("`Body` is `@sim` and no system owns it"), "{}", e[0]);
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
fn a_rule_may_not_write_what_the_frame_owns() {
    // THE HALF THE RULE MISSED. It collected `Read` terms, so a `&mut C` - which
    // is a `Write` - walked straight past it. Found on a real component:
    // `sim::Effort` is owned by `player_tick`, written every tick, and passed
    // `@frame` with no error at all.
    let e = errors(
        "@frame
         component Cam { yaw: f64 }
         system physics(dt: Time) stage(FixedUpdate) {
             for c in query<&mut Cam> { c.yaw = 0.0 }
         }
         fn main() {}",
    );
    assert_eq!(e.len(), 1, "{e:?}");
    assert!(e[0].contains("writes `Cam`"), "{}", e[0]);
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
fn frame_state_may_not_have_an_owner() {
    // `owns` names the single authority for a value other code relies on, and
    // `@frame` says no rule may rely on this one. A component carrying both had
    // its layer guessed.
    let e = errors(
        "@frame
         component Cam { yaw: f64 }
         system draw(dt: Time) owns(Cam) {
             for c in query<&mut Cam> { c.yaw = 0.0 }
         }
         fn main() {}",
    );
    assert_eq!(e.len(), 1, "{e:?}");
    assert!(e[0].contains("owns(Cam)"), "{}", e[0]);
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
