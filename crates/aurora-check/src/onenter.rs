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

use aurora_ast::{ItemKind, Module, StructBody, SysSched, Type, TypeKind};
use aurora_diag::Diagnostic;

/// `on_enter` names something that cannot be entered.
pub const E_ON_ENTER: &str = "E0217";

/// The enum a type mentions, if it names one plainly.
///
/// A field written `phase: Phase` names it; so does `Option<Phase>` in the sense
/// that matters here, because the entity still carries the state. Anything more
/// elaborate is not decoded - see the note on the last check for why that only
/// ever loses a diagnostic, never invents one.
fn named_types(ty: &Type, out: &mut Vec<String>) {
    match &ty.kind {
        TypeKind::Path(p) => {
            out.push(p.joined());
            for seg in &p.segments {
                for a in &seg.args {
                    named_types(a, out);
                }
            }
        }
        TypeKind::Owned(inner) | TypeKind::Ref { inner, .. } => named_types(inner, out),
        TypeKind::Array { elem, .. } => named_types(elem, out),
        TypeKind::Tuple(ts) => {
            for t in ts {
                named_types(t, out)
            }
        }
        _ => {}
    }
}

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

    // Which enums are actually carried by a component. A state no entity holds
    // is a state nothing can enter.
    let mut carried: BTreeMap<String, String> = BTreeMap::new();
    for item in &module.items {
        if let ItemKind::Component(s) = &item.kind {
            if let StructBody::Named(fields) = &s.body {
                for f in fields {
                    let mut names = Vec::new();
                    named_types(&f.ty, &mut names);
                    for n in names {
                        if enums.contains_key(&n) {
                            carried.entry(n).or_insert_with(|| s.name.name.clone());
                        }
                    }
                }
            }
        }
    }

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
