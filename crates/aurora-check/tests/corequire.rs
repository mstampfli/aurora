//! `A requires B`, CHECKED WHERE ENTITIES ARE MADE (E0216).
//!
//! Every planted violation here is paired with a control that writes the same
//! program correctly. Without the controls, a check that simply reported every
//! `spawn` would pass all the RED tests while being worthless - which is the
//! failure mode of a check nobody wrote a negative case for.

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
    // One argument is a call, so the set of components is not fully known. The
    // check must stay quiet: a false "you are missing Shown" on a spawn that
    // supplies it dynamically would get the whole check switched off.
    let e = errors(
        "component Shown { vis: i64 }
         component Hull2 requires Shown { hp: i64 }
         fn shown() -> Shown { Shown { vis: 1 } }
         fn make() { spawn(Hull2 { hp: 1 }, shown()) }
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
    let (module, _) = parse_str(
        "component Shown { vis: i64 }
         component Hull2 requires Shown { hp: i64 }
         fn shown() -> Shown { Shown { vis: 1 } }
         fn make() { spawn(Hull2 { hp: 1 }, shown()) }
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
    let (module, _) = parse_str(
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
