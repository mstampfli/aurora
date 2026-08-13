//! ONE WRITER PER COMPONENT, declared rather than inferred.
//!
//! `system move() stage(FixedUpdate) owns(Motion)` says the quiet part out loud:
//! this system is the only thing that writes `Motion`, and everything else
//! reads. Â§6.2 already proves two writers do not RACE; this says there are not
//! two writers.
//!
//! # Why a declaration rather than more inference
//!
//! The question underneath is "may a frame write simulation state", and it was
//! being answered by inference: does a fixed system write this component, and
//! does this frame-only function ACCUMULATE into it? That needs an idempotence
//! judgement, and idempotence is not decidable from the syntax. Measured on a
//! real game, the inference:
//!
//! - flagged 32 frame-only writers, of which 24 were the frame writing its own
//!   mailbox and perfectly correct;
//! - could not see a read-modify-write split across a getter and a setter
//!   (`owe(d) { set_x(get_x() + d) }`), because the field name appears in
//!   neither half and `owe` performs no write of its own;
//! - reported one defect once per level of the call chain, because "reads and
//!   writes the same component" is true of every ancestor too.
//!
//! A declaration has none of those failure modes. The write is the owner's or it
//! is refused, and nothing has to guess what the value means.
//!
//! # What is refused
//!
//! 1. **Two systems owning one component** - an owner is unique or it is not an
//!    owner.
//! 2. **Anything else writing it.** Any function or system that writes an owned
//!    component and is not the owner, nor reachable from the owner, is refused -
//!    which is exactly "the frame may not write what the simulation owns" when
//!    the owner is a `stage(FixedUpdate)` system, and needs no clock analysis to
//!    say so.
//!
//! The owner's own helpers are fine: ownership is about the WRITE, and a system
//! that writes through three functions still wrote it. Reachability from the
//! owner is what distinguishes them.
//!
//! **Place in the graph.** Sits on `ast`; runs beside the other AST checks.

use std::collections::{BTreeMap, BTreeSet};

use aurora_ast::{ItemKind, Module};
use aurora_diag::Diagnostic;
use aurora_span::Span;

/// Two systems declared `owns` for one component.
pub const E_TWO_OWNERS: &str = "E0209";
/// Something that is not the owner writes an owned component.
pub const E_FOREIGN_WRITE: &str = "E0213";

/// Every component field whose type is a MAILBOX - `Held`, `Impulse` or `Once`.
///
/// These exist precisely to carry a value from the frame to the tick, and the
/// prelude says so: a `Held` is "true until restated ... never consumed", an
/// `Impulse` "must reach EXACTLY ONE tick ... and empty itself the moment one
/// does", and a `Once` is "a one-off ABSOLUTE STATEMENT ... the LAST wins".
/// Writing one FROM THE FRAME is not a second writer competing with the owner -
/// it is the supported way to hand the owner an input.
///
/// THIS LIST IS MATCHED BY NAME, so a mailbox kind added to the prelude and not
/// added here is one the ownership check calls a foreign write - which is how a
/// correct use of the mechanism the prelude provides would get reported as an
/// error. `Once` was added for placements, which are absolute and consumed and
/// which neither of the other two can express.
///
/// So ownership constrains a component's PLAIN state. Measured on a real game:
/// without this, `owns(Body)` refused `steer_body` (`want_x.set`) and `shove`
/// (`shove_x.add`), which are a Held and an Impulse used exactly as designed -
/// two false errors out of four, and "fixing" them would have meant deleting the
/// mechanism the prelude provides for this.
/// The prelude's carriers, by name. A field of one of these types is a MAILBOX:
/// posting to it is a message to the component's owner, not a second writer
/// competing with it.
///
/// A LIST rather than a chain of comparisons, because it was a chain and it was
/// missing one. `Asks` is the EVENT carrier - a press is posted by whatever
/// notices it and spent by the rule that acts on it - and while it was absent,
/// every `i.asks.ask(..)` read as a writer, so a component holding one could not
/// be given the owner it plainly has. Three of the four were known here and the
/// fourth was known only to whoever wrote the prelude.
const CARRIERS: [&str; 4] = ["Held", "Impulse", "Once", "Asks"];

pub(crate) fn mailbox_fields(module: &Module) -> BTreeMap<String, BTreeSet<String>> {
    let mut out: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for item in &module.items {
        let ItemKind::Component(sd) = &item.kind else {
            continue;
        };
        let aurora_ast::StructBody::Named(fields) = &sd.body else {
            continue;
        };
        let mut boxes = BTreeSet::new();
        for f in fields {
            if let aurora_ast::TypeKind::Path(p) = &f.ty.kind {
                if let Some(last) = p.segments.last() {
                    if CARRIERS.contains(&last.ident.name.as_str()) {
                        boxes.insert(f.name.name.clone());
                    }
                }
            }
        }
        if !boxes.is_empty() {
            out.insert(sd.name.name.clone(), boxes);
        }
    }
    out
}

/// Every function DECLARING it places a component, and which ones - `@places(C)`.
///
/// # The gap this fills, and why it is a declaration rather than an exemption
///
/// `owns` governs who MUTATES a row, and a mailbox handles the frame handing the
/// owner an input LATER. Neither covers the third thing a real game does: putting
/// a body somewhere RIGHT NOW. A placement is not a step and it cannot wait for
/// the next tick - a room that stands up, a script that stages a fight, a load
/// that restores a save all need the body to BE there before the next frame draws
/// it, and routing that through a mailbox draws one frame at the old position.
///
/// Measured on a real game: `sim::body_move` cannot declare `owns(Body)` at all
/// today, because `put_body`, `place_body` and `set_body` write `Body` from
/// outside it. So the component with fourteen writers and the longest drift
/// history in the tree is the one component ownership says nothing about, purely
/// because the mechanism had no word for "an authorised placement".
///
/// # Why this is not a hole in `owns`
///
/// It is DECLARED, on the function that does it, naming the component. So it is
/// greppable and countable exactly the way `@anyclock`'s population is - one grep
/// says how many authorised writers a component has, and a fourth appearing in a
/// diff is visible in review. An exemption inferred from the shape of the code
/// would have neither property.
///
/// It also does not widen: a function carrying `@places(Body)` is still refused
/// if it writes anything ELSE that is owned, because the exemption is keyed by
/// component, not by function.
///
/// Names are `joined()` exactly as [`aurora_ast::owned_components`] joins them,
/// so `@places(sim::Body)` and `owns(sim::Body)` name the same string. Matching
/// on the last segment instead would refuse to distinguish two modules' `Body`,
/// which is the collision that function's own doc warns about.
fn placing_fns(module: &Module) -> BTreeMap<String, BTreeSet<String>> {
    let mut out: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for item in &module.items {
        let name = match &item.kind {
            ItemKind::Fn(f) => f.name.name.clone(),
            ItemKind::System(s) => s.name.name.clone(),
            _ => continue,
        };
        let mut comps = BTreeSet::new();
        for a in &item.attrs {
            if a.name.name != "places" {
                continue;
            }
            for arg in &a.args {
                let aurora_ast::AttrArg::Positional(e) = arg else {
                    continue;
                };
                if let aurora_ast::ExprKind::Path(p) = &e.kind {
                    comps.insert(p.joined());
                }
            }
        }
        if !comps.is_empty() {
            out.insert(name, comps);
        }
    }
    out
}

/// The names a query loop binds to `comp`, paired POSITIONALLY with its terms.
///
/// `for (p, ef, a) in query<&mut Player, &mut Effort, &mut Act>` binds `ef` to
/// `Effort`, and `pattern_names` yields one slot per binding - `None` for a
/// wildcard - so the two lists line up index for index. `Entity` occupies a term
/// position too, which is why the pairing walks terms rather than filtering them
/// first.
pub(crate) fn bound_to(body: &aurora_ast::Block, comp: &str) -> BTreeSet<String> {
    use aurora_ast::visit::{walk_expr, Visitor};
    struct Find<'a> {
        comp: &'a str,
        names: BTreeSet<String>,
    }
    impl<'ast> Visitor<'ast> for Find<'_> {
        fn visit_expr(&mut self, e: &'ast aurora_ast::Expr) {
            if let aurora_ast::ExprKind::For { pat, iter, .. } = &e.kind {
                if let aurora_ast::ExprKind::Query(q) = &iter.kind {
                    let binds = aurora_ast::pattern_names(pat);
                    for (i, t) in q.terms.iter().enumerate() {
                        let path = match t {
                            aurora_ast::QTerm::Read(p)
                            | aurora_ast::QTerm::Write(p)
                            | aurora_ast::QTerm::OptRead(p)
                            | aurora_ast::QTerm::OptWrite(p) => Some(p),
                            _ => None,
                        };
                        let Some(path) = path else { continue };
                        if path.joined() != self.comp {
                            continue;
                        }
                        if let Some(Some(n)) = binds.get(i) {
                            self.names.insert(n.clone());
                        }
                    }
                }
            }
            walk_expr(self, e)
        }
    }
    let mut f = Find {
        comp,
        names: BTreeSet::new(),
    };
    f.visit_block(body);
    f.names
}

/// Does this body assign a PLAIN field OF `comp` - one that is not a mailbox?
///
/// `b.want_x.set(v)` is a method call on a mailbox and posts to it; `b.face = f`
/// assigns the component's own state. Only the second is a write in the sense
/// `owns` governs.
///
/// OF `comp` IS THE WHOLE POINT, and it was missing. The check used to match ANY
/// `x.field = ..` and ask only whether the FIELD NAME was one of this component's
/// mailboxes - so a function that posted to `Effort.spend` and set its own
/// `Act.state` was refused for writing `Effort`, which it never touched. Measured
/// on a real game: four functions converted correctly from direct writes to posts
/// were all still refused, and the only way out was to declare them `@places` -
/// which turns the narrow escape hatch into the normal route and defeats the
/// mechanism this exemption exists to make usable.
pub(crate) fn assigns_plain_field(
    body: &aurora_ast::Block,
    comp: &str,
    boxes: &BTreeSet<String>,
) -> bool {
    let mine = bound_to(body, comp);
    if mine.is_empty() {
        return true;
    }
    use aurora_ast::visit::{walk_expr, Visitor};
    struct Find<'a> {
        boxes: &'a BTreeSet<String>,
        mine: &'a BTreeSet<String>,
        hit: bool,
    }
    impl<'ast> Visitor<'ast> for Find<'_> {
        fn visit_expr(&mut self, e: &'ast aurora_ast::Expr) {
            if let aurora_ast::ExprKind::Assign(_, lhs, _) = &e.kind {
                if let aurora_ast::ExprKind::Field {
                    base,
                    field: aurora_ast::FieldAccess::Named(id),
                    ..
                } = &lhs.kind
                {
                    // `if let` rather than a `match` with a catch-all: a blind
                    // match over `ExprKind` is invisible to the next AST variant
                    // by construction, and the census refuses a new one.
                    if let aurora_ast::ExprKind::Path(base_path) = &base.kind {
                        if base_path.is_single()
                            && self.mine.contains(&base_path.joined())
                            && !self.boxes.contains(&id.name)
                        {
                            self.hit = true;
                        }
                    }
                }
            }
            walk_expr(self, e)
        }
    }
    let mut f = Find {
        boxes,
        mine: &mine,
        hit: false,
    };
    f.visit_block(body);
    f.hit
}

/// The components this body writes THROUGH A QUERY, and through a builtin that
/// touches storage it does not name. Not the ones it spawns.
pub(crate) fn query_writes(body: &aurora_ast::Block) -> BTreeSet<String> {
    let found = aurora_ast::calls_of(body);
    let mut out = BTreeSet::new();
    for q in &found.queries {
        for t in &q.terms {
            if let aurora_ast::QTerm::Write(p) | aurora_ast::QTerm::OptWrite(p) = t {
                out.insert(p.joined());
            }
        }
    }
    // `despawn`, `world_clear` and `scene_load` write every component without
    // naming one. An owner cannot be inferred for those, so they are the whole
    // world's business and not this rule's - but a builtin that writes a NAMED
    // component would belong here, and the ABI table is where that is decided.
    out
}

pub(crate) fn check_owners(module: &Module, diags: &mut Vec<Diagnostic>) {
    // component -> (owning system, the span that declared it)
    let mut owner: BTreeMap<String, (String, Span)> = BTreeMap::new();
    for item in &module.items {
        let ItemKind::System(s) = &item.kind else {
            continue;
        };
        for (comp, span) in aurora_ast::owned_components(s) {
            if let Some((first, _)) = owner.get(&comp) {
                diags.push(
                    Diagnostic::error(format!(
                        "`{comp}` is owned by both `{first}` and `{}`",
                        s.name.name
                    ))
                    .with_code(E_TWO_OWNERS)
                    .primary(span, "a second owner")
                    .note(
                        "an owner is unique or it is not an owner - if both must write it, \
                         neither owns it and the ordering rules of Â§6.2 are what apply",
                    ),
                );
                continue;
            }
            owner.insert(comp, (s.name.name.clone(), span));
        }
    }
    if owner.is_empty() {
        return;
    }

    // Everything each owner can reach, so its own helpers are not foreign.
    let mut sanctioned: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for item in &module.items {
        let ItemKind::System(s) = &item.kind else {
            continue;
        };
        for (comp, _) in aurora_ast::owned_components(s) {
            let mut ok: BTreeSet<String> = aurora_ast::reachable(module, &s.body)
                .calls
                .into_iter()
                .collect();
            ok.insert(s.name.name.clone());
            sanctioned.insert(comp, ok);
        }
    }

    let boxes_of = mailbox_fields(module);
    let places_of = placing_fns(module);

    // And every DIRECT write anywhere, so the diagnostic names the function that
    // actually performs it rather than every caller above it.
    let report = |name: &str, body: &aurora_ast::Block, span: Span, diags: &mut Vec<_>| {
        // CREATING a row is not writing one. `spawn(Body { .. })` mints an entity
        // nobody else is holding; ownership is about who MUTATES the row after
        // that, and a spawner that also had to be the owner would force every
        // spawn through the system that runs the thing. Which components an
        // entity is born with is `A requires B`'s question, not this one.
        //
        // Taken from the QUERIES rather than by subtracting the structural set
        // from the total, because subtracting exempts the whole component: a
        // function that spawned `B` and then wrote `B` through a query came out
        // clean, which is "spawn it, then write it" as a way around ownership.
        // `spawning_does_not_excuse_a_later_write` is that control, and it failed
        // against the subtracting version.
        for comp in query_writes(body) {
            let Some((who, _)) = owner.get(&comp) else {
                continue;
            };
            // POSTING TO A MAILBOX IS NOT WRITING THE COMPONENT. If every field
            // this body touches on `comp` is a `Held` or an `Impulse`, it handed
            // the owner an input by the route the prelude provides.
            if let Some(boxes) = boxes_of.get(&comp) {
                if !assigns_plain_field(body, &comp, boxes) {
                    continue;
                }
            }
            if sanctioned.get(&comp).is_some_and(|ok| ok.contains(name)) {
                continue;
            }
            // AN AUTHORISED PLACEMENT, declared on the function that performs it.
            // Keyed by COMPONENT, so `@places(Body)` does not excuse a write to
            // anything else this function happens to own-violate.
            if places_of.get(name).is_some_and(|cs| cs.contains(&comp)) {
                continue;
            }
            diags.push(
                Diagnostic::error(format!("`{name}` writes `{comp}`, which `{who}` owns"))
                    .with_code(E_FOREIGN_WRITE)
                    .primary(span, format!("`{comp}` has one writer, and it is `{who}`"))
                    .note(format!(
                        "either route this through `{who}`, or state the change as data \
                         `{who}` reads - a mailbox component the frame writes and the \
                         owner consumes"
                    ))
                    .note(
                        "if two things genuinely write it, neither owns it: drop the \
                         `owns` and let the Â§6.2 ordering rules apply instead",
                    ),
            );
        }
    };

    for item in &module.items {
        match &item.kind {
            ItemKind::Fn(f) => {
                if let Some(body) = &f.body {
                    report(&f.name.name, body, f.name.span, diags);
                }
            }
            ItemKind::System(s) => report(&s.name.name, &s.body, s.name.span, diags),
            _ => {}
        }
    }
}
