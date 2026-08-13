//! WHICH LAYER A COMPONENT BELONGS TO, declared rather than inferred.
//!
//! `@sim component Body { .. }` is state the simulation owns: it persists across
//! ticks, a rule reads it, and exactly one system may write it. `@frame component
//! Cam { .. }` is what the picture needs: the frame writes it, as often as it
//! likes, and NOTHING IN THE RULES MAY READ IT.
//!
//! # Why a component needs to say which it is
//!
//! `owns(C)` is opt-in, and it FAILS OPEN: a component no system declares carries
//! no constraint at all. That makes a deliberate decision and an oversight
//! IDENTICAL IN THE SOURCE - "nobody owns this because many things legitimately
//! write it" and "nobody has ever thought about this" read the same, which is to
//! say they do not read at all. Measured on the game that drove this: 28
//! components, ONE owned, and 142 `&mut` queries against the other 27. The one
//! guarded component ranked FIFTH by writer count.
//!
//! So the silence is the defect, and this is the rule that removes it.
//!
//! # Why `@frame` is not an exemption
//!
//! A blanket "this component is shared" mark would exempt the COMPONENT, and so
//! would silently bless every writer added afterwards - the twentieth write next
//! year meets no objection, because the thing was already declared free-for-all.
//!
//! `@frame` grants no writer anything. It constrains READERS: no fixed-step
//! system may read the component at all. That is the property which actually
//! makes many writers harmless - not that presentation is unimportant, but that
//! NOTHING DOWNSTREAM DEPENDS ON IT. A camera written by eight frame-side
//! functions cannot corrupt a rule that is forbidden from asking. And a future
//! reader inside a system is a one-line diff that goes red, which is exactly
//! where the alarm belongs.
//!
//! It is the same direction the layering rule already runs in: the simulation
//! decides and the presentation shows. This makes it checkable instead of
//! remembered.
//!
//! # What this deliberately does not do
//!
//! It does not yet REQUIRE every component to declare a layer. That is a flag
//! day, and it cannot land until the components that want an owner have one -
//! marking a component `@sim` today is an error unless some system owns it, which
//! is the point, and turning it on everywhere at once would be 27 errors and no
//! way to work. The population of undeclared components is visible debt to be
//! ratcheted down, the way `@anyclock`'s is.
//!
//! It checks READS for `@frame`, and READ CAPABILITY is what that means. `&mut T`
//! lets a system read T, so a fixed-step system holding `&mut Cam` is asking the
//! picture what is true whether or not it happens to look - and there is no
//! write-only query term, so "a tick that writes presentation state and never
//! reads it" is not a thing this language can express. The case does not need a
//! second diagnostic because it cannot occur apart from the first.
//!
//! If a write-only term is ever added, the answer is REFUSE, and the reason is
//! not that a rule would depend on the picture - it would not. It is that the
//! LAYER IS FIXED BY WHO PRODUCES THE VALUE. `@frame`'s licence to write it from
//! anywhere, in any order, is earned by nothing depending on it; a value the
//! simulation produces on the simulation's clock has a producer, and the frame
//! restating it at will would clobber a fact. Such a component is `@sim` state
//! with an owner, CONSUMED by presentation. Consumption downstream is free; it is
//! production that decides the layer, which is the same reasoning that makes
//! `owns` on a `@frame` component (E0335) a contradiction.
//!
//! **Place in the graph.** Sits on `ast`, beside the ownership check it completes.

use std::collections::{BTreeMap, BTreeSet};

use aurora_ast::{ItemKind, Module};
use aurora_diag::Diagnostic;
use aurora_span::Span;

/// A `@sim` component that no system declares `owns` for.
pub const E_SIM_UNOWNED: &str = "E0332";
/// A fixed-step system reads state the frame owns.
pub const E_FRAME_READ: &str = "E0333";
/// A component declared as both layers.
pub const E_TWO_LAYERS: &str = "E0334";

/// Components carrying `attr`, and the span that declared it.
fn tagged(module: &Module, attr: &str) -> BTreeMap<String, Span> {
    let mut out = BTreeMap::new();
    for item in &module.items {
        let ItemKind::Component(sd) = &item.kind else {
            continue;
        };
        for a in &item.attrs {
            if a.name.name == attr {
                out.insert(sd.name.name.clone(), a.span);
            }
        }
    }
    out
}

/// Is this system dispatched on the fixed step - the simulation's clock?
fn is_fixed(s: &aurora_ast::SystemDecl) -> bool {
    s.schedule.iter().any(|c| match c {
        aurora_ast::SysSched::Stage(i) => i.name == "FixedUpdate",
        _ => false,
    })
}

/// Every component this body READS through a query, following the calls it makes.
///
/// Reachability rather than the body alone, for the reason ownership uses it: a
/// system that reads through three helpers still read it, and a rule that only
/// looked at the system's own text would be evaded by moving one line into a
/// function.
/// What a system's body can ASK about, by field and by membership.
///
/// It collected `Read`/`OptRead` alone, which let two whole term kinds through.
/// `&mut C` grants read capability - `sim::Effort`, owned by `player_tick` and
/// read through `&mut` every tick, passed `@frame` in silence - and `+C`/`!C`
/// decide the match set without binding anything at all.
fn touches_reachable(
    module: &Module,
    body: &aurora_ast::Block,
) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut reads = BTreeSet::new();
    let mut selects = BTreeSet::new();
    for q in aurora_ast::reachable_queries(module, body) {
        for t in &q.terms {
            match t {
                // `&mut T` GRANTS READ CAPABILITY, so it is a read. Not a
                // separate violation: the system can ask the picture, which is
                // the thing the rule already forbids.
                aurora_ast::QTerm::Read(p)
                | aurora_ast::QTerm::OptRead(p)
                | aurora_ast::QTerm::Write(p)
                | aurora_ast::QTerm::OptWrite(p) => {
                    reads.insert(p.joined());
                }
                // MEMBERSHIP IS A QUESTION TOO. `+T` and `!T` bind nothing, so
                // they are neither read nor write - and a system whose MATCH SET
                // depends on whether an entity carries a component is asking the
                // picture exactly as much as one reading a field.
                aurora_ast::QTerm::With(p) | aurora_ast::QTerm::Without(p) => {
                    selects.insert(p.joined());
                }
                _ => {}
            }
        }
    }
    (reads, selects)
}

pub(crate) fn check_layers(module: &Module, diags: &mut Vec<Diagnostic>) {
    let sim = tagged(module, "sim");
    let frame = tagged(module, "frame");

    for (comp, span) in &sim {
        if frame.contains_key(comp) {
            diags.push(
                Diagnostic::error(format!("`{comp}` is declared both `@sim` and `@frame`"))
                    .with_code(E_TWO_LAYERS)
                    .primary(*span, "a component belongs to one layer")
                    .note(
                        "`@sim` is state a rule reads and one system writes; `@frame` is state \
                         no rule may read - a component cannot be both, and if it looks like \
                         both it is two components",
                    ),
            );
        }
    }

    if !sim.is_empty() {
        let mut owned: BTreeSet<String> = BTreeSet::new();
        for item in &module.items {
            if let ItemKind::System(s) = &item.kind {
                for (comp, _) in aurora_ast::owned_components(s) {
                    owned.insert(comp);
                }
            }
        }
        // WHAT IS NEVER WRITTEN CANNOT HAVE TWO WRITERS.
        //
        // The rule exists so that a value a rule depends on has ONE answer. A
        // component written once at spawn and read for the rest of its life
        // cannot disagree with itself, and demanding an owner for it would mean
        // inventing one - a system nominated to write something it never writes.
        //
        // "Writes it" means what `owns` means by it, through the same code:
        // POSTING TO A MAILBOX IS NOT WRITING THE COMPONENT. A `&mut` term alone
        // is not enough - `anim::give_mesh` takes `&mut Shown` to call
        // `sh.mesh.set(..)` and touches none of its plain state. Asking a second
        // way would be a second answer, and this check would demand owners for
        // components nothing writes.
        let boxes_of = crate::owns::mailbox_fields(module);
        let mut written: BTreeSet<String> = BTreeSet::new();
        for item in &module.items {
            let body = match &item.kind {
                ItemKind::System(s) => &s.body,
                ItemKind::Fn(f) => match &f.body {
                    Some(b) => b,
                    None => continue,
                },
                _ => continue,
            };
            // THE SAME QUESTION `owns` ASKS, THROUGH THE SAME CODE. Start from
            // the components this body writes THROUGH A QUERY, then drop the ones
            // it only posts to: if every field it touches is a `Held` or an
            // `Impulse`, it handed the owner an input rather than writing the
            // row. `anim::give_mesh` takes `&mut Shown` to call `sh.mesh.set(..)`
            // and touches none of its plain state.
            //
            // The component name comes from `query_writes` and is used unchanged
            // for both lookups. Shortening it to the last path segment was how
            // this went wrong: the mailbox map and the field test disagreed about
            // which component was being asked about, and the answer went first
            // over-strict and then silent.
            // THE NAME COMES FROM THE SOURCE AND IS USED UNCHANGED. Measured
            // rather than assumed: on a flattened tree `query_writes` yields
            // `"sim::Vitals"` and `tagged` keys `"sim::Player"` - both qualified,
            // both already agreeing. Shortening either side is what broke this
            // twice, in opposite directions, and each time the result was a check
            // that reported nothing at all.
            for comp in crate::owns::query_writes(body) {
                if !sim.contains_key(&comp) || written.contains(&comp) {
                    continue;
                }
                if let Some(boxes) = boxes_of.get(&comp) {
                    if !crate::owns::assigns_plain_field(body, &comp, boxes) {
                        continue;
                    }
                }
                written.insert(comp);
            }
        }
        for (comp, span) in &sim {
            if owned.contains(comp) || !written.contains(comp) {
                continue;
            }
            diags.push(
                Diagnostic::error(format!("`{comp}` is `@sim` and no system owns it"))
                    .with_code(E_SIM_UNOWNED)
                    .primary(*span, "simulation state with no declared writer")
                    .note(
                        "add `owns` to the system that writes it. Everything else hands that \
                         system an input through a mailbox field it drains, or declares the \
                         write with `@places` where it genuinely cannot wait a tick",
                    )
                    .note(
                        "if several systems must write it, none owns it and it is very likely \
                         two components sharing a name",
                    ),
            );
        }
    }

    if frame.is_empty() {
        return;
    }

    for item in &module.items {
        let ItemKind::System(s) = &item.kind else {
            continue;
        };
        if !is_fixed(s) {
            continue;
        }
        let (reads, selects) = touches_reachable(module, &s.body);
        for comp in &selects {
            let Some(span) = frame.get(comp) else {
                continue;
            };
            diags.push(
                Diagnostic::error(format!(
                    "`{}` runs on the tick and selects on `{comp}`, which the frame owns",
                    s.name.name
                ))
                .with_code(E_FRAME_READ)
                .primary(
                    s.name.span,
                    "which entities a rule acts on may not depend on the picture",
                )
                .secondary(*span, "declared `@frame` here")
                .note(
                    "`+T` and `!T` bind nothing, but they decide the MATCH SET: whether an \
                     entity carries the component is the question being asked, and asking it \
                     of presentation state makes the picture authoritative over which bodies \
                     the rule touches",
                ),
            );
        }
        for comp in reads {
            let Some(span) = frame.get(&comp) else {
                continue;
            };
            diags.push(
                Diagnostic::error(format!(
                    "`{}` runs on the tick and reads `{comp}`, which the frame owns",
                    s.name.name
                ))
                .with_code(E_FRAME_READ)
                .primary(s.name.span, "a rule may not ask the picture what is true")
                .secondary(*span, "declared `@frame` here")
                .note(
                    "presentation is DOWNSTREAM: it reads the simulation and draws it. The \
                     moment a rule reads it, the picture has become authoritative, and the \
                     first stale handle or missing clip makes the rules wrong",
                )
                .note(
                    "THE LAYER IS FIXED BY WHO PRODUCES THE VALUE, not by who consumes it. \
                     `@frame` is state the frame both produces and consumes, and that is what \
                     earns it the freedom to be written from anywhere in any order - nothing \
                     is waiting on it. A fact the SIMULATION produces is `@sim` state with an \
                     owner, and presentation reading that is the correct direction",
                )
                .note(
                    "`&mut` counts here even if this system never reads the field: it GRANTS \
                     read capability, and the rule is about what a rule may depend on",
                ),
            );
        }
    }
}
