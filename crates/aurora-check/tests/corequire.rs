//! `A requires B`, CHECKED WHERE ENTITIES ARE MADE (E0216).
//!
//! Every planted violation here is paired with a control that writes the same
//! program correctly. Without the controls, a check that simply reported every
//! `spawn` would pass all the RED tests while being worthless - which is the
//! failure mode of a check nobody wrote a negative case for.

use aurora_check::check;
use aurora_parser::parse_str;

/// The parsed fragment, refusing one that does not parse.
///
/// The CONTROLS need this. A control asserts that the check said NOTHING - that
/// no message contains some phrase - and a fragment that fails to parse yields a
/// partial module the check has nothing to say about either, so the assertion is
/// satisfied whether the rule cleared the program or never saw it. This
/// assertion already lived inside `errors`; the control that asked `check`
/// directly reached for `parse_str` and dropped the diagnostics.
fn module_of(src: &str) -> aurora_parser::ast::Module {
    let (module, pdiags) = parse_str(src);
    assert!(
        !pdiags.iter().any(|d| d.is_error()),
        "source failed to parse: {:?}",
        pdiags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    module
}

fn errors(src: &str) -> Vec<String> {
    let module = module_of(src);
    check(&module)
        .into_iter()
        .filter(|d| d.is_error())
        .map(|d| d.message)
        .collect()
}

#[test]
fn spawning_a_component_without_one_it_requires_is_refused() {
    let e = errors(
        "component Hull { hp: i64 }
         component Shown { vis: i64 }
         component Hull2 requires Shown { hp: i64 }
         fn make() { spawn(Hull2 { hp: 1 }) }
         fn main() { make() }",
    );
    assert!(
        e.iter()
            .any(|m| m.contains("`Hull2`") && m.contains("`Shown`")),
        "an entity spawned without a component it requires must be refused: {e:?}"
    );
}

#[test]
fn spawning_it_together_with_what_it_requires_is_left_alone() {
    // THE CONTROL. A check that fired on every spawn would pass the test above
    // and still be useless.
    let e = errors(
        "component Shown { vis: i64 }
         component Hull2 requires Shown { hp: i64 }
         fn make() { spawn(Hull2 { hp: 1 }, Shown { vis: 1 }) }
         fn main() { make() }",
    );
    assert!(
        !e.iter().any(|m| m.contains("requires")),
        "a spawn that satisfies the requirement was reported: {e:?}"
    );
}

#[test]
fn a_requirement_is_transitive() {
    // `Hull2` needs `Shown`, `Shown` needs `Placed`. An entity with a `Hull2`
    // has a `Shown`, and that `Shown` needs its `Placed` like any other, so
    // stopping at one level would accept an entity that cannot satisfy itself.
    let e = errors(
        "component Placed { x: f64 }
         component Shown requires Placed { vis: i64 }
         component Hull2 requires Shown { hp: i64 }
         fn make() { spawn(Hull2 { hp: 1 }, Shown { vis: 1 }) }
         fn main() { make() }",
    );
    assert!(
        e.iter().any(|m| m.contains("`Placed`")),
        "a requirement one step further down the chain was missed: {e:?}"
    );
}

#[test]
fn a_satisfied_chain_is_left_alone() {
    let e = errors(
        "component Placed { x: f64 }
         component Shown requires Placed { vis: i64 }
         component Hull2 requires Shown { hp: i64 }
         fn make() { spawn(Hull2 { hp: 1 }, Shown { vis: 1 }, Placed { x: 0.0 }) }
         fn main() { make() }",
    );
    assert!(
        !e.iter().any(|m| m.contains("requires")),
        "a fully satisfied chain was reported: {e:?}"
    );
}

#[test]
fn two_components_may_require_each_other() {
    // A cycle is satisfiable - spawn both - so it must not be refused, and the
    // closure must terminate rather than chase the loop.
    let e = errors(
        "component Left requires Right { a: i64 }
         component Right requires Left { b: i64 }
         fn make() { spawn(Left { a: 1 }, Right { b: 2 }) }
         fn main() { make() }",
    );
    assert!(
        !e.iter().any(|m| m.contains("requires")),
        "a satisfied mutual requirement was reported: {e:?}"
    );
}

#[test]
fn requiring_something_that_is_not_a_component_is_refused_at_the_declaration() {
    // Reported once, where the mistake is. Left unchecked it would instead
    // report every spawn of `Hull2` as missing a component that cannot exist.
    let e = errors(
        "struct NotAComponent { x: i64 }
         component Hull2 requires NotAComponent { hp: i64 }
         fn make() { spawn(Hull2 { hp: 1 }) }
         fn main() { make() }",
    );
    assert!(
        e.iter()
            .any(|m| m.contains("not a component") && m.contains("NotAComponent")),
        "a requirement naming a non-component must be refused: {e:?}"
    );
}

#[test]
fn a_plain_struct_may_not_require_anything() {
    // The AST field exists for every struct, so its emptiness on a plain one is
    // enforced here rather than merely assumed by everything downstream.
    let (_, pdiags) = parse_str(
        "component Shown { vis: i64 }
         struct Plain requires Shown { x: i64 }
         fn main() { }",
    );
    let msgs: Vec<&String> = pdiags
        .iter()
        .filter(|d| d.is_error())
        .map(|d| &d.message)
        .collect();
    assert!(
        msgs.iter().any(|m| m.contains("only a `component`")),
        "`requires` on a plain struct must be refused: {msgs:?}"
    );
}

#[test]
fn a_spawn_this_pass_cannot_read_is_not_guessed_at() {
    // One argument is a call whose return type is NOT a component, so the set of
    // components is not fully known.
    // The check must stay quiet: a false "you are missing Shown" on a spawn that
    // supplies it dynamically would get the whole check switched off.
    //
    // This said `shown()` until calls gained a return-type resolution, at which
    // point the fixture stopped demonstrating anything - the spawn became fully
    // readable AND satisfied, so the assertion passed for a reason that had
    // nothing to do with guessing. A call that yields no component is what this
    // pass still cannot see - and a BINDING is not, because a bare identifier is
    // read as a component NAME, which is its own defect and not this one.
    let e = errors(
        "component Shown { vis: i64 }
         component Hull2 requires Shown { hp: i64 }
         fn hp() -> i64 { 1 }
         fn other() -> i64 { 2 }
         fn make() { spawn(Hull2 { hp: hp() }, other()) }
         fn main() { make() }",
    );
    assert!(
        !e.iter().any(|m| m.contains("requires")),
        "a spawn with an unreadable argument was guessed at: {e:?}"
    );
}

/// The other half of the test above: it must not report a MISSING component,
/// but it must not go quiet either. A spawn it cannot read is a spawn where the
/// co-requirement is simply not enforced, and silence there reads exactly like a
/// pass - the same reason the partition check refuses to skip without saying so.
#[test]
fn a_spawn_it_cannot_read_is_reported_as_unchecked() {
    let module = module_of(
        "component Shown { vis: i64 }
         component Hull2 requires Shown { hp: i64 }
         fn hp() -> i64 { 1 }
         fn other() -> i64 { 2 }
         fn make() { spawn(Hull2 { hp: hp() }, other()) }
         fn main() { make() }",
    );
    let warnings: Vec<String> = check(&module)
        .into_iter()
        .filter(|d| !d.is_error())
        .map(|d| d.message)
        .collect();
    assert!(
        warnings
            .iter()
            .any(|m| m.contains("NOT checked") && m.contains("Hull2")),
        "an unenforceable spawn must say so rather than skip in silence: {warnings:?}"
    );
}

/// And it stays quiet when there is genuinely nothing to enforce: a dynamic
/// spawn of components that require nothing is not a gap, and warning about it
/// would train the reader to ignore the warning that matters.
#[test]
fn a_dynamic_spawn_with_no_requirements_says_nothing() {
    let module = module_of(
        "component Plain { vis: i64 }
         fn plain() -> Plain { Plain { vis: 1 } }
         fn make() { spawn(plain()) }
         fn main() { make() }",
    );
    let all: Vec<String> = check(&module).into_iter().map(|d| d.message).collect();
    assert!(
        !all.iter().any(|m| m.contains("NOT checked")),
        "a dynamic spawn with nothing to enforce was warned about: {all:?}"
    );
}

/// THE CROSS-MODULE CASE, which is where the naming actually gets decided.
///
/// `sim::Hull2` requires a sibling written unqualified as `Shown`. The
/// flattener has to mangle that to `sim::Shown`, because the spawn names it as
/// `sim::Shown` too. If the two namers disagree the requirement silently never
/// matches, and the check reports a missing component that is right there.
#[test]
fn a_requirement_on_a_sibling_survives_module_flattening() {
    let src = "mod sim {
             component Shown { vis: i64 }
             component Hull2 requires Shown { hp: i64 }
         }
         fn make() { spawn(sim::Hull2 { hp: 1 }, sim::Shown { vis: 1 }) }
         fn main() { make() }";
    let e = errors(src);
    assert!(
        !e.iter().any(|m| m.contains("requires")),
        "a satisfied requirement on a sibling component was reported, so the \
         requirement path and the spawn disagree about the name: {e:?}"
    );
}

/// The same shape with the requirement genuinely unmet, so the test above is
/// known to be passing because the names AGREE and not because the check went
/// quiet across a module boundary.
#[test]
fn an_unmet_requirement_is_still_caught_across_module_flattening() {
    let src = "mod sim {
             component Shown { vis: i64 }
             component Hull2 requires Shown { hp: i64 }
         }
         fn make() { spawn(sim::Hull2 { hp: 1 }) }
         fn main() { make() }";
    let e = errors(src);
    assert!(
        e.iter().any(|m| m.contains("Shown")),
        "an unmet requirement inside a module was not caught: {e:?}"
    );
}

// --- a component reached through a helper is still a component --------------
//
// Hoisting the components a set of spawns share into one function is how they
// stop drifting apart, and it used to cost the whole site its check: one
// computed argument downgraded every requirement at that spawn to a warning.
// A return type is not a guess, so it does not have to.

#[test]
fn a_component_returned_by_a_helper_is_still_checked() {
    let e = errors(
        "component Shown { vis: i64 }
         component Hull requires Shown { hp: i64 }
         fn hull() -> Hull { Hull { hp: 1 } }
         fn make() { spawn(hull()) }
         fn main() { make() }",
    );
    assert!(
        e.iter()
            .any(|m| m.contains("`Hull`") && m.contains("`Shown`")),
        "a spawn whose component comes from a helper must still be checked: {e:?}"
    );
}

#[test]
fn two_helpers_that_satisfy_the_requirement_are_accepted() {
    let e = errors(
        "component Shown { vis: i64 }
         component Hull requires Shown { hp: i64 }
         fn hull() -> Hull { Hull { hp: 1 } }
         fn shown() -> Shown { Shown { vis: 1 } }
         fn make() { spawn(hull(), shown()) }
         fn main() { make() }",
    );
    assert!(
        e.is_empty(),
        "the requirement IS satisfied, through helpers: {e:?}"
    );
}

#[test]
fn a_call_that_returns_no_component_still_suppresses_the_check() {
    // The honest limit stays honest: a function whose return type is not a
    // component tells this pass nothing, so the site is still incomplete.
    let module = module_of(
        "component Shown { vis: i64 }
         component Hull requires Shown { hp: i64 }
         fn hp() -> i64 { 1 }
         fn make() { spawn(Hull { hp: hp() }, other()) }
         fn other() -> i64 { 2 }
         fn main() { make() }",
    );
    let warned = check(&module)
        .into_iter()
        .any(|d| !d.is_error() && d.message.contains("NOT checked"));
    assert!(
        warned,
        "an argument this pass cannot resolve must still be reported as unchecked"
    );
}

#[test]
fn a_component_supplied_through_a_binding_is_not_reported_missing() {
    // A bare identifier is a VARIABLE. Reading it as a component NAMED `c` made
    // this pass report a requirement as unmet on a spawn that plainly meets it -
    // the cries-wolf failure its own header is written against. Found while
    // re-aiming an unrelated fixture, which is the only reason anyone looked.
    let e = errors(
        "component Shown { vis: i64 }
         component Hull3 requires Shown { hp: i64 }
         fn shown() -> Shown { Shown { vis: 1 } }
         fn make() { let c = shown(); spawn(Hull3 { hp: 1 }, c) }
         fn main() { make() }",
    );
    assert!(
        !e.iter().any(|m| m.contains("requires")),
        "a spawn supplying its requirement through a binding was reported as missing it: {e:?}"
    );
}

#[test]
fn a_spawn_naming_a_component_by_bare_path_is_still_read() {
    // The control. Narrowing to declared names must not stop a bare component
    // name from counting, or the fix would trade one blind spot for another.
    let e = errors(
        "component Shown { vis: i64 }
         component Hull4 requires Shown { hp: i64 }
         fn make() { spawn(Hull4 { hp: 1 }) }
         fn main() { make() }",
    );
    assert!(
        e.iter()
            .any(|m| m.contains("`Hull4`") && m.contains("`Shown`")),
        "a spawn missing its requirement must still be caught: {e:?}"
    );
}
