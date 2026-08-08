//! `component Body requires Shown` - CHECKED WHERE ENTITIES ARE MADE.
//!
//! A co-requirement says an entity carrying one component must carry another.
//! The design document puts the declaration on the component and the check at
//! `spawn`, and the reason it can live there is the shape of `spawn` itself:
//! it takes ALL of an entity's starting components in one expression, so the
//! full set is visible at the call site. The check is static and costs nothing
//! at runtime - no per-tick scan, no per-entity bookkeeping.
//!
//! # Why static, when a continuous check was on the table
//!
//! The original argument for checking at spawn was that a runtime check needed
//! a debug profile to hide in, and there wasn't one. There is now, so that
//! argument is dead and the decision has to be made on COST instead. A
//! continuous check is O(entities) every tick, for ever, to catch a mistake
//! that is almost always written once at a spawn site. Static analysis catches
//! that same mistake at compile time, for free, and reports it with the source
//! line rather than a runtime abort.
//!
//! # What it does not catch, stated plainly
//!
//! **`detach` can break a co-requirement after the fact**, and so can an
//! `attach` on an entity this pass cannot see the full component set of. That
//! residual is where the per-tick cost question actually applies, and it is not
//! answered here. What IS answered is the failure the design document names -
//! an entity spawned without a component it needs.
//!
//! **A spawn whose components are not all named literally is not enforced, and
//! says so.** If an argument is a call or a variable, this pass cannot know
//! which component it produces, so the set it can see is incomplete and any
//! "missing" it reported would be a guess - a check that cries wolf gets
//! switched off. It warns instead, and only when one of the components it CAN
//! read carries a requirement, because a skip nobody is told about reads
//! exactly like a pass.

use std::collections::{BTreeMap, BTreeSet};

use aurora_ast::{visit, Expr, ItemKind, Module, Path};
use aurora_diag::Diagnostic;
use aurora_span::Span;

/// A component was spawned without a component it requires.
pub const E_COREQUIRE: &str = "E0216";

/// What one component demands, and where it said so.
struct Demand {
    on: String,
    span: Span,
}

/// Everything an entity carrying `start` must also carry, following the
/// requirement chain.
///
/// The closure is TRANSITIVE because the property is: if `Body` requires
/// `Shown` and `Shown` requires `Transform`, then an entity with a `Body` has a
/// `Shown`, and that `Shown` needs a `Transform` just as much as any other.
/// Checking only one level would accept an entity that provably cannot satisfy
/// its own components.
///
/// `seen` also makes a requirement CYCLE terminate rather than hang. A cycle is
/// not an error - `A requires B` beside `B requires A` is satisfied by spawning
/// both, and refusing it would ban a pair of components that genuinely imply
/// each other.
fn required_closure(start: &str, decls: &BTreeMap<String, Vec<Demand>>) -> Vec<(String, Span)> {
    let mut out = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    seen.insert(start.to_string());
    let mut stack = vec![start.to_string()];
    while let Some(c) = stack.pop() {
        let Some(demands) = decls.get(&c) else {
            continue;
        };
        for d in demands {
            if seen.insert(d.on.clone()) {
                out.push((d.on.clone(), d.span));
                stack.push(d.on.clone());
            }
        }
    }
    out
}

/// Every `spawn(...)` in the module, with the components it names.
///
/// `complete` is false when an argument is not a literal component - see the
/// module doc for why that suppresses the report rather than being ignored.
struct SpawnSite {
    span: Span,
    named: BTreeSet<String>,
    complete: bool,
}

#[derive(Default)]
struct Spawns {
    sites: Vec<SpawnSite>,
}

impl<'ast> visit::Visitor<'ast> for Spawns {
    fn visit_expr(&mut self, e: &'ast Expr) {
        // Both shapes, via the one function that knows there are two - see
        // `spawn_args`. Matching `ExprKind::Spawn` alone finds nothing at all,
        // because the parser builds a plain call.
        if let Some(args) = aurora_ast::spawn_args(e) {
            let mut named = BTreeSet::new();
            let mut complete = true;
            for a in args {
                match aurora_ast::structural_component(&a.value) {
                    Some(n) => {
                        named.insert(n);
                    }
                    None => complete = false,
                }
            }
            self.sites.push(SpawnSite {
                span: e.span,
                named,
                complete,
            });
        }
        visit::walk_expr(self, e)
    }
}

pub(crate) fn check_corequire(module: &Module, diags: &mut Vec<Diagnostic>) {
    let mut decls: BTreeMap<String, Vec<Demand>> = BTreeMap::new();
    let mut components: BTreeSet<String> = BTreeSet::new();
    for item in &module.items {
        if let ItemKind::Component(s) = &item.kind {
            components.insert(s.name.name.clone());
            let demands: Vec<Demand> = s
                .requires
                .iter()
                .map(|p: &Path| Demand {
                    on: p.joined(),
                    span: p.span,
                })
                .collect();
            if !demands.is_empty() {
                decls.insert(s.name.name.clone(), demands);
            }
        }
    }

    // A requirement naming something that is not a component can never be
    // satisfied, so every spawn of the requiring component would be reported
    // with a confusing "you are missing X" for an X that does not exist. Say
    // the true thing once, at the declaration.
    for (who, demands) in &decls {
        for d in demands {
            if !components.contains(&d.on) {
                diags.push(
                    Diagnostic::error(format!(
                        "`{who}` requires `{}`, which is not a component",
                        d.on
                    ))
                    .with_code(E_COREQUIRE)
                    .primary(d.span, "no component by this name is declared")
                    .note(
                        "only a component can be required: the rule is about what an entity \
                         carries",
                    ),
                );
            }
        }
    }

    let mut spawns = Spawns::default();
    visit::Visitor::visit_module(&mut spawns, module);

    for site in &spawns.sites {
        if !site.complete {
            // NOT a silent skip. If nothing here has a requirement there is
            // nothing to enforce and nothing to say; if something does, this is
            // a spawn where the guarantee does not hold, and saying so is the
            // difference between a known gap and an assumed one.
            let unverified: Vec<String> = site
                .named
                .iter()
                .filter(|c| !required_closure(c, &decls).is_empty())
                .cloned()
                .collect();
            if !unverified.is_empty() {
                diags.push(
                    Diagnostic::warning(format!(
                        "the requirements of `{}` were NOT checked at this spawn",
                        unverified.join("`, `")
                    ))
                    .with_code(E_COREQUIRE)
                    .primary(site.span, "one of these components is computed, not named")
                    .note(
                        "this pass reads components named literally; it cannot tell which \
                         component a call or a variable produces, so it does not guess",
                    ),
                );
            }
            continue;
        }
        // Report every missing component of a spawn at once. Fixing one and
        // recompiling to be told about the next is the same work spread over
        // more compiles.
        let mut missing: Vec<(String, String, Span)> = Vec::new();
        for c in &site.named {
            for (need, decl_span) in required_closure(c, &decls) {
                if !site.named.contains(&need) && components.contains(&need) {
                    missing.push((c.clone(), need, decl_span));
                }
            }
        }
        // By the MISSING component, so that one absent component reported by two
        // different requirers collapses to a single line: the reader has one
        // thing to add, and hearing it twice does not make it two things.
        missing.sort_by(|a, b| (&a.1, &a.0).cmp(&(&b.1, &b.0)));
        missing.dedup_by(|a, b| a.1 == b.1);
        for (who, need, decl_span) in missing {
            diags.push(
                Diagnostic::error(format!(
                    "this entity has `{who}` but not `{need}`, which `{who}` requires"
                ))
                .with_code(E_COREQUIRE)
                .primary(site.span, "spawned without a component it needs")
                .secondary(decl_span, "required here")
                .note(format!("add `{need}` to this spawn")),
            );
        }
    }
}
