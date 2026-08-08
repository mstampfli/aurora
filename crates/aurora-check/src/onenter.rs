//! `on_enter(Phase::Active)` - THE DECLARATION MUST NAME SOMETHING REAL.
//!
//! A system declared `on_enter` runs for an entity on the tick its state enters
//! the named variant. The point of it is to keep identity out of effect bodies:
//! without it the first line of every effect system is `if act.current == Roll`,
//! which is a system asking who it is running for, and that question is how a
//! job's second implementation gets written.
//!
//! # Why a declaration that names nothing has to be an error
//!
//! This is the same argument the `run_if` check already makes. A scheduling
//! clause naming something that does not exist cannot be a no-op, because a
//! no-op here is INVISIBLE and wrong in the worst direction: the system quietly
//! never runs, the effect quietly never happens, and the failure looks like a
//! gameplay bug in a body that is correct. A typo in a variant name must fail
//! the build, not the playtest.
//!
//! So this refuses, in order:
//!
//! - a path with no `::` at all, which cannot name a variant;
//! - an enum nobody declared;
//! - a variant that enum does not have - and it says which ones it does;
//! - an enum no component carries, because a state no entity holds is a system
//!   that can never fire.

use std::collections::BTreeMap;

use aurora_ast::{ItemKind, Module, SysSched};
use aurora_diag::Diagnostic;

/// `on_enter` names something that cannot be entered.
pub const E_ON_ENTER: &str = "E0217";

pub(crate) fn check_on_enter(module: &Module, diags: &mut Vec<Diagnostic>) {
    // What enums exist, and what each one's variants are called.
    let mut enums: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for item in &module.items {
        if let ItemKind::Enum(e) = &item.kind {
            enums.insert(
                e.name.name.clone(),
                e.variants.iter().map(|v| v.name.name.clone()).collect(),
            );
        }
    }

    // Which enums a component actually carries. A state no entity holds is a
    // state nothing can enter. Asked of `aurora_ast` so that this check and the
    // codegen that instruments those same fields cannot disagree about which
    // ones they are.
    let carried = aurora_ast::enum_carriers(module);

    for item in &module.items {
        let ItemKind::System(sys) = &item.kind else {
            continue;
        };
        for sched in &sys.schedule {
            let SysSched::OnEnter(path) = sched else {
                continue;
            };
            let Some((ty, variant)) = path.split_tail() else {
                diags.push(
                    Diagnostic::error(format!(
                        "`on_enter({})` does not name a variant",
                        path.joined()
                    ))
                    .with_code(E_ON_ENTER)
                    .primary(path.span, "expected `Enum::Variant`")
                    .note("a system enters a STATE, and a state is one variant of an enum"),
                );
                continue;
            };
            let Some(variants) = enums.get(&ty) else {
                diags.push(
                    Diagnostic::error(format!("`on_enter` names `{ty}`, which is not an enum"))
                        .with_code(E_ON_ENTER)
                        .primary(path.span, "no enum by this name is declared")
                        .note(
                            "a declaration that names nothing cannot be a no-op here: the \
                             system would silently never run",
                        ),
                );
                continue;
            };
            if !variants.iter().any(|v| v == variant) {
                diags.push(
                    Diagnostic::error(format!("`{ty}` has no variant `{variant}`"))
                        .with_code(E_ON_ENTER)
                        .primary(path.span, "this state does not exist")
                        .note(format!("`{ty}` has: {}", variants.join(", "))),
                );
                continue;
            }
            // THE ENTERED SETS ARE CLEARED PER FIXED STEP, so a system on the
            // frame clock would be handed a set nobody empties: entities that
            // entered ticks ago would still be in it, and the system would fire
            // on them again every frame for ever. The alternative was to invent
            // a second clearing point and with it a cross-clock rule about which
            // transitions a frame sees; a state machine is simulation, so it is
            // refused instead.
            if aurora_ast::stage_of(sys) != aurora_ast::FIXED_STAGE {
                diags.push(
                    Diagnostic::error(format!(
                        "`{}` reacts to a state but does not run on the simulation clock",
                        sys.name.name
                    ))
                    .with_code(E_ON_ENTER)
                    .primary(path.span, "`on_enter` needs `stage(FixedUpdate)`")
                    .note(
                        "entered states are collected and cleared per fixed tick, so a                          frame-clock system would keep firing on entities that entered                          ticks ago",
                    ),
                );
            }
            if !carried.contains_key(&ty) {
                diags.push(
                    Diagnostic::error(format!(
                        "no component carries a `{ty}`, so nothing can enter `{variant}`"
                    ))
                    .with_code(E_ON_ENTER)
                    .primary(path.span, "this state is never held by an entity")
                    .note(format!(
                        "give a component a field of type `{ty}`, or the system can never run"
                    )),
                );
            }
        }
    }
}
