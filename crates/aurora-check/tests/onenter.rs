//! `on_enter(Phase::Active)` MUST NAME SOMETHING REAL (E0217).
//!
//! Every refusal is paired with a control that writes the same declaration
//! correctly. The failure being prevented is a silent one - a system that never
//! runs because its state was misspelled - so a check that reported every
//! `on_enter` would "catch" it while making the feature unusable.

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

/// A well-formed declaration, used as the control for every case below.
const GOOD: &str = "enum Phase { Ready, Windup, Active }
     component Act { phase: Phase, t: i64 }
     system on_active() stage(FixedUpdate) on_enter(Phase::Active) {
         for a in query<&mut Act> { a.t = 0 }
     }
     fn main() { run_systems() }";

#[test]
fn a_correct_declaration_is_left_alone() {
    // THE CONTROL. Without it the refusals below prove nothing.
    let e = errors(GOOD);
    assert!(
        !e.iter()
            .any(|m| m.contains("on_enter") || m.contains("Phase")),
        "a correct on_enter was reported: {e:?}"
    );
}

#[test]
fn an_enum_nobody_declared_is_refused() {
    let e = errors(
        "enum Phase { Ready, Active }
         component Act { phase: Phase, t: i64 }
         system on_active() stage(FixedUpdate) on_enter(Stage::Active) {
             for a in query<&mut Act> { a.t = 0 }
         }
         fn main() { run_systems() }",
    );
    assert!(
        e.iter()
            .any(|m| m.contains("`Stage`") && m.contains("not an enum")),
        "on_enter naming an undeclared enum must be refused: {e:?}"
    );
}

#[test]
fn a_variant_that_does_not_exist_is_refused_and_the_real_ones_are_named() {
    // A misspelled variant is the case this check exists for: it costs a
    // playtest to find otherwise, and the body it looks like a bug in is fine.
    let e = errors(
        "enum Phase { Ready, Windup, Active }
         component Act { phase: Phase, t: i64 }
         system on_active() stage(FixedUpdate) on_enter(Phase::Activate) {
             for a in query<&mut Act> { a.t = 0 }
         }
         fn main() { run_systems() }",
    );
    assert!(
        e.iter().any(|m| m.contains("no variant `Activate`")),
        "a misspelled variant must be refused: {e:?}"
    );
}

#[test]
fn a_path_with_no_variant_at_all_is_refused() {
    let e = errors(
        "enum Phase { Ready, Active }
         component Act { phase: Phase, t: i64 }
         system on_active() stage(FixedUpdate) on_enter(Phase) {
             for a in query<&mut Act> { a.t = 0 }
         }
         fn main() { run_systems() }",
    );
    assert!(
        e.iter().any(|m| m.contains("does not name a variant")),
        "`on_enter(Phase)` names a type, not a state: {e:?}"
    );
}

#[test]
fn a_state_no_component_carries_is_refused() {
    // The enum and the variant both exist, so the first three checks pass. No
    // entity can hold this state, so the system can never fire - which is the
    // same silent failure by a different route.
    let e = errors(
        "enum Phase { Ready, Active }
         component Act { t: i64 }
         system on_active() stage(FixedUpdate) on_enter(Phase::Active) {
             for a in query<&mut Act> { a.t = 0 }
         }
         fn main() { run_systems() }",
    );
    assert!(
        e.iter().any(|m| m.contains("no component carries")),
        "a state no entity holds must be refused: {e:?}"
    );
}

#[test]
fn the_enum_may_be_carried_through_a_generic() {
    // `Option<Phase>` still means the entity holds the state, so this must NOT
    // be refused - the check reads type arguments, not just the outermost name.
    let e = errors(
        "enum Phase { Ready, Active }
         component Act { phase: Option<Phase>, t: i64 }
         system on_active() stage(FixedUpdate) on_enter(Phase::Active) {
             for a in query<&mut Act> { a.t = 0 }
         }
         fn main() { run_systems() }",
    );
    assert!(
        !e.iter().any(|m| m.contains("no component carries")),
        "a state carried inside a generic was called uncarried: {e:?}"
    );
}

/// A plain `struct` carrying the enum is NOT a component, so it does not count.
/// Entities carry components; a struct is a value and nothing enters a state by
/// being one.
#[test]
fn a_plain_struct_carrying_the_enum_does_not_count() {
    let e = errors(
        "enum Phase { Ready, Active }
         struct NotCarried { phase: Phase }
         component Act { t: i64 }
         system on_active() stage(FixedUpdate) on_enter(Phase::Active) {
             for a in query<&mut Act> { a.t = 0 }
         }
         fn main() { run_systems() }",
    );
    assert!(
        e.iter().any(|m| m.contains("no component carries")),
        "a struct was accepted as carrying entity state: {e:?}"
    );
}

/// A frame-clock system is refused, and this is a real gap rather than a
/// tidiness rule: entered states are collected and cleared per FIXED tick, so a
/// system on the frame clock would read a set nobody empties and fire again,
/// every frame, on entities that entered ticks ago.
#[test]
fn on_enter_requires_the_simulation_clock() {
    let e = errors(
        "enum Phase { Ready, Active }
         component Act { phase: Phase, t: i64 }
         system on_active() on_enter(Phase::Active) {
             for a in query<&mut Act> { a.t = 0 }
         }
         fn main() { run_systems() }",
    );
    assert!(
        e.iter().any(|m| m.contains("simulation clock")),
        "a frame-clock `on_enter` must be refused: {e:?}"
    );
}

/// A WRITER SCHEDULED AFTER THE REACTION IS REFUSED.
///
/// The entered set is emptied at the end of the tick, so a system that writes
/// the state into a later layer records a transition this system has already
/// looked past - the effect is dropped silently, every tick, for as long as the
/// program runs.
#[test]
fn a_writer_that_runs_after_the_reaction_is_refused() {
    let e = errors(
        "enum Phase { Ready, Active }
         component Act { phase: Phase }
         component Hits { n: i64 }
         system react() stage(FixedUpdate) on_enter(Phase::Active) {
             for h in query<&mut Hits> { h.n = h.n + 1 }
         }
         system flip() stage(FixedUpdate) after(react) {
             for a in query<&mut Act> { a.phase = Phase::Active }
         }
         fn main() { run_systems() }",
    );
    assert!(
        e.iter()
            .any(|m| m.contains("does not run before") && m.contains("flip")),
        "a writer ordered after the reaction must be refused: {e:?}"
    );
}

/// THE CONTROL: the same two systems, ordered the right way round. Without it a
/// check that reported every `on_enter` beside a writer would pass the test
/// above and make the feature unusable.
#[test]
fn a_writer_that_runs_first_is_left_alone() {
    let e = errors(
        "enum Phase { Ready, Active }
         component Act { phase: Phase }
         component Hits { n: i64 }
         system flip() stage(FixedUpdate) {
             for a in query<&mut Act> { a.phase = Phase::Active }
         }
         system react() stage(FixedUpdate) after(flip) on_enter(Phase::Active) {
             for h in query<&mut Hits> { h.n = h.n + 1 }
         }
         fn main() { run_systems() }",
    );
    assert!(
        !e.iter().any(|m| m.contains("does not run before")),
        "a correctly ordered writer was reported: {e:?}"
    );
}

/// THE CROSS-MODULE CASE. A variant belongs to its type and its type belongs to
/// its module, so `on_enter` must mangle like `owns` and not stay global like
/// `job`. If it did not, the enum would resolve to nothing and every correct
/// declaration inside a module would be refused.
#[test]
fn a_state_inside_a_module_survives_flattening() {
    let e = errors(
        "mod sim {
             enum Phase { Ready, Active }
             component Act { phase: Phase, t: i64 }
             system on_active() stage(FixedUpdate) on_enter(Phase::Active) {
                 for a in query<&mut Act> { a.t = 0 }
             }
         }
         fn main() { run_systems() }",
    );
    assert!(
        !e.iter()
            .any(|m| m.contains("E0217") || m.contains("not an enum")),
        "a correct on_enter inside a module was refused, so the declaration and \
         the enum disagree about the name after flattening: {e:?}"
    );
}

/// And the same shape still CATCHES a bad variant across the boundary, so the
/// test above is known to pass because the names agree rather than because the
/// check went quiet inside a module.
#[test]
fn a_bad_variant_inside_a_module_is_still_caught() {
    let e = errors(
        "mod sim {
             enum Phase { Ready, Active }
             component Act { phase: Phase, t: i64 }
             system on_active() stage(FixedUpdate) on_enter(Phase::Activate) {
                 for a in query<&mut Act> { a.t = 0 }
             }
         }
         fn main() { run_systems() }",
    );
    assert!(
        e.iter().any(|m| m.contains("no variant `Activate`")),
        "a misspelled variant inside a module was not caught: {e:?}"
    );
}
