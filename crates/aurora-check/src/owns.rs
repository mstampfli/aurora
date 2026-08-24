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
/// A last-wins carrier posted from more than one place - two writers wearing a
/// method call. See `overwrites` and `check_last_wins_posters`.
pub const E_TWO_POSTERS: &str = "E0411";
/// Something that is not the owner writes an owned component.
pub const E_FOREIGN_WRITE: &str = "E0213";
/// A carrier spent from more than one place - a message with two consumers.
/// See `CONSUMING` and `check_carrier_consumers`.
pub const E_TWO_CONSUMERS: &str = "E0412";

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

/// Carriers whose posts COMPOSE: two posters in one tick both land.
///
/// `Impulse.add` is `self.v = self.v + d`, and `Asks.ask` starts a timer in the
/// slot for its own kind. Neither loses a contribution, so any number of things
/// may post to one and the exemption below is honest for all of them.
const COMPOSING: [&str; 2] = ["Impulse", "Asks"];

/// Does a second poster of this carrier LOSE a contribution?
///
/// `Held.set` is `self.v = v` and `Once.put` is the same with an armed flag. One
/// poster is exactly what they are for - a level stated by one authority and
/// read by every tick after. TWO is the defect `owns` exists to refuse, spelled
/// with a method call instead of an assignment.
///
/// There is no composition to give them. Two contributions add; two contradictory
/// statements of a level do not merge - "the stick is at 0.7" and "the stick is
/// at 0.2" have no sum. So a second poster leaves exactly three honest answers,
/// and the check below exists to make the author pick one: there is really only
/// one poster, or the contributions compose and it was an `Impulse`, or it is
/// owned state and needs an owner.
///
/// DERIVED, not a third list. This was `LAST_WINS = ["Held", "Once"]` sitting
/// beside `CARRIERS` and `COMPOSING`, which is one fact written down twice: the
/// two lists were free to disagree, and only `LAST_WINS` was ever consulted, so
/// a carrier added to `CARRIERS` and to neither sublist was silently exempt from
/// `E0411` - it could be posted from five places and the tree came back clean.
/// The lists have already drifted once in the other direction, `Asks` being
/// absent from `CARRIERS` long enough that every `i.asks.ask(..)` read as a
/// writer.
///
/// Deriving it also fails CLOSED: an unclassified carrier gets the stricter
/// rule, so forgetting to add one to `COMPOSING` produces a loud false positive
/// rather than a silent acceptance of two writers.
fn overwrites(name: &str) -> bool {
    CARRIERS.contains(&name) && !COMPOSING.contains(&name)
}

/// The carrier methods that SPEND what is in the box rather than post to it.
///
/// The mailbox exemption rests on one sentence: posting is a message to the
/// owner, not a second writer. `Impulse.add` accumulates, `Held.set` states a
/// level, `Once.put` states it absolutely, `Asks.ask` banks a press - none of
/// them can destroy what another poster put there.
///
/// These can. `Impulse.take` zeroes the value, `Once.take` disarms it and
/// `Asks.take` spends a press. In anyone else's hands they are exactly the loss
/// the carriers were invented to prevent: a stranger takes the impulse, the
/// owner's next tick reads 0, and the shove the frame posted is gone with
/// nothing said.
///
/// THE LINE IS THE PRELUDE'S OWN, not a judgement about harm. Every carrier
/// method is documented as frame side or tick side, and the three `take`s are
/// the only mutating ones labelled TICK - the owner reading its own mail.
///
/// `Asks.drop_ask` is deliberately absent, and it is the case that says why the
/// line has to be drawn there. Withdrawing a press that was superseded rather
/// than acted on is the POSTER retracting its own message, symmetric with `ask`
/// and frame side like it. Reading it as consumption refuses `forget(k)` beside
/// `want(k)`, which is a shape poly-souls actually has - and calling that a
/// stolen message would be this rule inventing a defect rather than catching
/// one.
///
/// Reads are absent for the plainer reason. `Held.get`, `Impulse.peek`,
/// `Once.peek`, `Once.pending` and `Asks.live` observe without spending, and
/// anyone may observe.
const CONSUMING: [&str; 1] = ["take"];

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
    assigns_plain_field_of(body, &mine, boxes)
}

/// The scan itself, over bindings the caller has already worked out.
///
/// Split out so a HELPER's `&mut C` parameter can be scanned exactly the way a
/// query binding is - the two must agree about what "writes a plain field of
/// this component" means, or the exemption and the thing that defeats it are
/// answering different questions.
fn assigns_plain_field_of(
    body: &aurora_ast::Block,
    mine: &BTreeSet<String>,
    boxes: &BTreeSet<String>,
) -> bool {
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
        mine,
        hit: false,
    };
    f.visit_block(body);
    f.hit
}

/// Helpers that write a PLAIN field of some component through a `&mut C`
/// parameter, by component.
///
/// # The hole this closes
///
/// The mailbox exemption asks whether THIS body assigns a plain field. When the
/// write sits in a helper the body merely hands the binding to, the answer is no
/// and the caller was excused - so on any component carrying a single mailbox
/// field, `E0213` could be walked straight past:
///
/// ```text
/// fn poke(b: &mut Body) { b.x = 1 }              // the write
/// fn stranger() { for b in query<&mut Body> { poke(b) } }   // excused
/// ```
///
/// Measured: with `Body { x: i64 }` that is refused, and with
/// `Body { x: i64, push: Impulse }` - one mailbox added, nothing else changed -
/// it came back clean. Adding a carrier to a component silently switched
/// ownership enforcement off for every write routed through a helper.
///
/// The poster rule already had this machinery and called it not an extra but the
/// case it was written for. This is the same `via` map, for plain writes.
fn plain_writing_helpers(
    module: &Module,
    boxes_of: &BTreeMap<String, BTreeSet<String>>,
) -> BTreeMap<String, BTreeSet<String>> {
    let mut out: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let none: BTreeSet<String> = BTreeSet::new();
    for item in &module.items {
        let ItemKind::Fn(f) = &item.kind else {
            continue;
        };
        let Some(body) = &f.body else {
            continue;
        };
        for prm in &f.params {
            let aurora_ast::Param::Normal { name, ty, .. } = prm else {
                continue;
            };
            let aurora_ast::TypeKind::Ref {
                mutable: true,
                inner,
            } = &ty.kind
            else {
                continue;
            };
            let aurora_ast::TypeKind::Path(tp) = &inner.kind else {
                continue;
            };
            let Some(comp) = tp.segments.last().map(|s| s.ident.name.clone()) else {
                continue;
            };
            let mut one = BTreeSet::new();
            one.insert(name.name.clone());
            let boxes = boxes_of.get(&comp).unwrap_or(&none);
            if assigns_plain_field_of(body, &one, boxes) {
                out.entry(f.name.name.clone()).or_default().insert(comp);
            }
        }
    }
    out
}

/// Does this body hand one of `comp`'s bindings to a helper that writes it?
fn hands_to_plain_writer(
    body: &aurora_ast::Block,
    comp: &str,
    helpers: &BTreeMap<String, BTreeSet<String>>,
) -> bool {
    let mine = bound_to(body, comp);
    if mine.is_empty() {
        return false;
    }
    let short = comp.rsplit("::").next().unwrap_or(comp);
    helpers.iter().any(|(helper, comps)| {
        (comps.contains(comp) || comps.contains(short)) && calls_with(body, helper, &mine) > 0
    })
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

/// Every function or system that POSTS to a last-wins field, by component and
/// field name.
///
/// A post is `binding.field.set(..)` or `.put(..)` where `binding` came from a
/// `&mut C` query term - the same pairing `assigns_plain_field` uses, so the two
/// agree about what "through this component" means.
/// Which of `names` this body posts to, through any binding in `mine`.
///
/// One function, asked by both passes - the direct scan and the through-a-helper
/// scan - so the two cannot drift about what counts as a post.
fn carrier_calls(
    body: &aurora_ast::Block,
    mine: &BTreeSet<String>,
    names: &BTreeSet<String>,
    methods: &[&str],
) -> BTreeMap<String, usize> {
    use aurora_ast::visit::{walk_expr, Visitor};
    // COUNTED, not collected. A set of field names cannot tell one post from
    // three, and three posts to one field inside a single body is exactly the
    // defect this exists for - poly-souls has that at boss.aur:1802, :1882 and
    // :1944, all inside `system boss_tick`.
    struct Find<'a> {
        mine: &'a BTreeSet<String>,
        names: &'a BTreeSet<String>,
        methods: &'a [&'a str],
        hit: BTreeMap<String, usize>,
    }
    impl<'ast> Visitor<'ast> for Find<'_> {
        fn visit_expr(&mut self, e: &'ast aurora_ast::Expr) {
            // `b.field.set(..)` is a CALL whose callee is a field access on a
            // field access: `Call{ Field{ Field{ Path(b), field }, set } }`.
            // There is no MethodCall variant - I assumed one and the compiler
            // said otherwise.
            if let aurora_ast::ExprKind::Call { callee, .. } = &e.kind {
                if let aurora_ast::ExprKind::Field {
                    base: recv,
                    field: aurora_ast::FieldAccess::Named(method),
                } = &callee.kind
                {
                    if self.methods.contains(&method.name.as_str()) {
                        if let aurora_ast::ExprKind::Field {
                            base,
                            field: aurora_ast::FieldAccess::Named(id),
                        } = &recv.kind
                        {
                            if let aurora_ast::ExprKind::Path(p) = &base.kind {
                                if p.is_single()
                                    && self.mine.contains(&p.joined())
                                    && self.names.contains(&id.name)
                                {
                                    *self.hit.entry(id.name.clone()).or_insert(0) += 1;
                                }
                            }
                        }
                    }
                }
            }
            walk_expr(self, e)
        }
    }
    let mut f = Find {
        mine,
        names,
        methods,
        hit: BTreeMap::new(),
    };
    f.visit_block(body);
    f.hit
}

/// Does this body call `helper`, handing it one of `mine`?
fn calls_with(body: &aurora_ast::Block, helper: &str, mine: &BTreeSet<String>) -> usize {
    use aurora_ast::visit::{walk_expr, Visitor};
    struct Find<'a> {
        helper: &'a str,
        mine: &'a BTreeSet<String>,
        hit: usize,
    }
    impl<'ast> Visitor<'ast> for Find<'_> {
        fn visit_expr(&mut self, e: &'ast aurora_ast::Expr) {
            if let aurora_ast::ExprKind::Call { callee, args, .. } = &e.kind {
                if let aurora_ast::ExprKind::Path(p) = &callee.kind {
                    // LAST SEGMENT AGAINST LAST SEGMENT. A flattened tree
                    // qualifies both sides but not identically: the map is keyed
                    // by the declaration, `sim::guard_ask`, while a call inside
                    // `sim` itself is written `guard_ask`. Comparing one against
                    // the other is never equal, which is why this reported a
                    // clean tree twice - the helper map was right all along and
                    // the lookup could not reach it.
                    // THE LAST PIECE OF THE JOINED PATH, not the last segment's
                    // NAME. A cross-module call is a genuine two-segment path
                    // (`sim` then `guard_ask`), while a call inside the defining
                    // module is folded into ONE segment whose name already
                    // contains the qualifier. Testing the segment name counted
                    // the first and missed the second, which is why `boss_tick`
                    // reported three calls and `guard_tick` reported none for
                    // the same helper. Joined, both spellings end in the same
                    // piece.
                    let short = self.helper.rsplit("::").next().unwrap_or(self.helper);
                    let joined = p.joined();
                    let seen = joined.rsplit("::").next().unwrap_or(&joined);
                    if seen == short {
                        for a in args {
                            if let aurora_ast::ExprKind::Path(ap) = &a.value.kind {
                                if ap.is_single() && self.mine.contains(&ap.joined()) {
                                    // COUNTED, once per call. Three calls to one
                                    // helper are three posts; a bool made them
                                    // one and that is how `boss_tick`'s three
                                    // `guard_ask` sites read as a single poster.
                                    self.hit += 1;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            walk_expr(self, e)
        }
    }
    let mut f = Find {
        helper,
        mine,
        hit: 0,
    };
    f.visit_block(body);
    f.hit
}

/// Which queries each posting function used to reach each component.
///
/// Keyed by (function, component) so the partition test can ask, of any two
/// posters, whether one entity could satisfy both.
fn poster_filters(module: &Module) -> BTreeMap<(String, String), Vec<BTreeSet<String>>> {
    let mut comps: BTreeSet<String> = BTreeSet::new();
    for item in &module.items {
        if let ItemKind::Component(sd) = &item.kind {
            comps.insert(sd.name.name.clone());
        }
    }
    let mut out: BTreeMap<(String, String), Vec<BTreeSet<String>>> = BTreeMap::new();
    let mut scan = |who: &str, body: &aurora_ast::Block| {
        for c in &comps {
            let f = query_filters_binding(body, c);
            if !f.is_empty() {
                out.insert((who.to_string(), c.clone()), f);
            }
        }
    };
    for item in &module.items {
        match &item.kind {
            ItemKind::Fn(f) => {
                if let Some(b) = &f.body {
                    scan(&f.name.name, b);
                }
            }
            ItemKind::System(s) => scan(&s.name.name, &s.body),
            _ => {}
        }
    }
    out
}

/// Every set of components born together, one entry per `spawn`.
///
/// Two queries can only collide on an entity that satisfies BOTH, so what an
/// entity can be made of is the fact the partition test needs. Asks
/// `structural_component`, which is public exactly so that "which component is
/// this?" has one answer - its own doc records a two-writer bug that got in
/// because a second implementation disagreed across a module boundary.
fn spawn_sets(module: &Module) -> Vec<BTreeSet<String>> {
    use aurora_ast::visit::{walk_expr, Visitor};
    struct Find {
        sets: Vec<BTreeSet<String>>,
        attached: BTreeSet<String>,
    }
    impl<'ast> Visitor<'ast> for Find {
        fn visit_expr(&mut self, e: &'ast aurora_ast::Expr) {
            if let Some(args) = aurora_ast::spawn_args(e) {
                let mut set = BTreeSet::new();
                for a in args {
                    if let Some(c) = aurora_ast::structural_component(&a.value) {
                        set.insert(c);
                    }
                }
                if !set.is_empty() {
                    self.sets.push(set);
                }
            }
            // `attach(e, C { .. })` gives a component to an entity that already
            // exists, so anything attached may end up beside anything at all and
            // the spawn sets stop being the whole story for it.
            if let aurora_ast::ExprKind::Call { callee, args, .. } = &e.kind {
                if let aurora_ast::ExprKind::Path(p) = &callee.kind {
                    if p.segments.last().is_some_and(|s| s.ident.name == "attach") {
                        for a in args {
                            if let Some(c) = aurora_ast::structural_component(&a.value) {
                                self.attached.insert(c);
                            }
                        }
                    }
                }
            }
            walk_expr(self, e)
        }
    }
    let mut f = Find {
        sets: Vec::new(),
        attached: BTreeSet::new(),
    };
    for item in &module.items {
        match &item.kind {
            ItemKind::Fn(fd) => {
                if let Some(b) = &fd.body {
                    f.visit_block(b);
                }
            }
            ItemKind::System(s) => f.visit_block(&s.body),
            _ => {}
        }
    }
    // An attached component could sit beside anything, so it can never be the
    // evidence that two queries are apart. Recorded as a set of its own that
    // every candidate pair must avoid.
    ATTACHED.with(|a| *a.borrow_mut() = f.attached);
    f.sets
}

thread_local! {
    /// Components handed out by `attach` rather than born in a `spawn`.
    static ATTACHED: std::cell::RefCell<BTreeSet<String>> =
        const { std::cell::RefCell::new(BTreeSet::new()) };
}

/// The REQUIRED components of every query in this body that binds `comp`.
///
/// Required means a term the entity must carry: a read or a write. An optional
/// term proves nothing about what the row is, and `Without` is the opposite
/// claim, so neither can argue that two queries meet.
fn query_filters_binding(body: &aurora_ast::Block, comp: &str) -> Vec<BTreeSet<String>> {
    use aurora_ast::visit::{walk_expr, Visitor};
    struct Find<'a> {
        comp: &'a str,
        short: &'a str,
        out: Vec<BTreeSet<String>>,
    }
    impl<'ast> Visitor<'ast> for Find<'_> {
        fn visit_expr(&mut self, e: &'ast aurora_ast::Expr) {
            if let aurora_ast::ExprKind::For { iter, .. } = &e.kind {
                if let aurora_ast::ExprKind::Query(q) = &iter.kind {
                    let mut req = BTreeSet::new();
                    let mut binds_it = false;
                    for t in &q.terms {
                        let path = match t {
                            aurora_ast::QTerm::Read(p) | aurora_ast::QTerm::Write(p) => Some(p),
                            _ => None,
                        };
                        if let Some(p) = path {
                            let j = p.joined();
                            let last = j.rsplit("::").next().unwrap_or(&j).to_string();
                            if j == self.comp || last == self.short {
                                binds_it = true;
                            }
                            req.insert(j);
                        }
                    }
                    if binds_it {
                        self.out.push(req);
                    }
                }
            }
            walk_expr(self, e)
        }
    }
    let short = comp.rsplit("::").next().unwrap_or(comp);
    let mut f = Find {
        comp,
        short,
        out: Vec::new(),
    };
    f.visit_block(body);
    f.out
}

/// Could one entity satisfy both of these queries?
///
/// NO only when two required components are provably apart: neither is ever
/// attached, and no spawn puts them in the same entity. Everything else answers
/// yes, because the check must keep flagging whenever it cannot prove otherwise.
fn can_meet(a: &BTreeSet<String>, b: &BTreeSet<String>, spawns: &[BTreeSet<String>]) -> bool {
    let attached = ATTACHED.with(|s| s.borrow().clone());
    let same = |x: &String, y: &String| x == y || x.rsplit("::").next() == y.rsplit("::").next();
    for x in a {
        for y in b {
            if same(x, y) || attached.contains(x) || attached.contains(y) {
                continue;
            }
            let together = spawns
                .iter()
                .any(|s| s.iter().any(|c| same(c, x)) && s.iter().any(|c| same(c, y)));
            if !together {
                // Two components that are never born together and never handed
                // out later: no row carries both, so these queries partition.
                return false;
            }
        }
    }
    true
}

/// The distinct FUNCTIONS that post to each last-wins field.
///
/// A set, not a count of sites. Two posts inside one body are one poster: the
/// author can see both lines and the later one is meant to win, which is exactly
/// what `once_mailbox` specifies. Two posts from two functions are two posters,
/// and neither author can see the other - that is the loss this rule is for.
fn carrier_actors(
    module: &Module,
    want: &dyn Fn(&str) -> bool,
    methods: &[&str],
) -> BTreeMap<(String, String), BTreeSet<String>> {
    let mut fields: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for item in &module.items {
        let ItemKind::Component(sd) = &item.kind else {
            continue;
        };
        let aurora_ast::StructBody::Named(fs) = &sd.body else {
            continue;
        };
        for f in fs {
            if let aurora_ast::TypeKind::Path(p) = &f.ty.kind {
                if let Some(last) = p.segments.last() {
                    if want(&last.ident.name) {
                        fields
                            .entry(sd.name.name.clone())
                            .or_default()
                            .insert(f.name.name.clone());
                    }
                }
            }
        }
    }

    // HELPERS THAT POST THROUGH A `&mut C` PARAMETER, and this is not an extra:
    // without it the check is blind to the case it was written for. poly-souls
    // posts every guard wish through ONE helper, `guard_ask(w, ..)`, so the
    // callers contain no post and the helper has no query binding - and the
    // first version of this reported a clean tree for a field posted from three
    // sites. A chokepoint helper is not a single poster: three callers of one
    // `set` are three posts, and the last before the read is still the only one
    // that survives.
    // helper -> (component, field, posts PER CALL)
    let mut via: BTreeMap<String, BTreeSet<(String, String, usize)>> = BTreeMap::new();
    for item in &module.items {
        let ItemKind::Fn(f) = &item.kind else {
            continue;
        };
        let Some(body) = &f.body else {
            continue;
        };
        for p in &f.params {
            let aurora_ast::Param::Normal { name, ty, .. } = p else {
                continue;
            };
            let aurora_ast::TypeKind::Ref {
                mutable: true,
                inner,
            } = &ty.kind
            else {
                continue;
            };
            // The head of `&mut C`, read here rather than through `type_head` -
            // that one lives in aurora-ast and is private to it.
            let aurora_ast::TypeKind::Path(tp) = &inner.kind else {
                continue;
            };
            let Some(comp) = tp.segments.last().map(|s| s.ident.name.clone()) else {
                continue;
            };
            let Some(names) = fields.get(&comp) else {
                continue;
            };
            let mut one = BTreeSet::new();
            one.insert(name.name.clone());
            for (field, n) in carrier_calls(body, &one, names, methods) {
                via.entry(f.name.name.clone())
                    .or_default()
                    .insert((comp.clone(), field, n));
            }
        }
    }

    let mut out: BTreeMap<(String, String), BTreeSet<String>> = BTreeMap::new();
    let mut scan = |who: &str, body: &aurora_ast::Block| {
        for (comp, names) in &fields {
            // BOTH SPELLINGS. `bound_to` matches the joined path exactly, and a
            // query inside the defining module writes the short form - so
            // `guard_tick`'s `&mut GuardWish` never matched the key
            // `sim::GuardWish`, and the flag named one function where two post.
            //
            // The union is taken here rather than loosening `bound_to`, which
            // the owner check shares and which wants its exact match: changing
            // it there would move which functions E0213 refuses, in a change
            // that is about this scan.
            let short = comp.rsplit("::").next().unwrap_or(comp);
            let mut mine = bound_to(body, comp);
            if short != comp {
                mine.extend(bound_to(body, short));
            }
            if mine.is_empty() {
                continue;
            }
            // ONE ENTRY PER FUNCTION, however many times it posts. A
            // restatement inside one body is the author's business: both lines
            // are in front of them and the later one is meant to win, which is
            // what `once_mailbox` in aurorac's stdlib tests exists to specify -
            // two adjacent `put`s whose comment says "the LAST is the true one".
            // Counting sites refused that program. The defect is two functions
            // posting, neither able to see the other.
            for (field, _n) in carrier_calls(body, &mine, names, methods) {
                out.entry((comp.clone(), field))
                    .or_default()
                    .insert(who.to_string());
            }
            // AND POSTS MADE THROUGH A HELPER, attributed to the CALLER. The
            // caller is what varies - one helper called from three places is
            // three posts - so naming the helper would collapse them into one
            // and hide the defect.
            for (helper, posts) in &via {
                let calls = calls_with(body, helper, &mine);
                if calls == 0 {
                    continue;
                }
                for (c, field, _per_call) in posts {
                    if c == comp {
                        out.entry((c.clone(), field.clone()))
                            .or_default()
                            .insert(who.to_string());
                    }
                }
            }
        }
    };
    for item in &module.items {
        match &item.kind {
            ItemKind::Fn(f) => {
                if let Some(b) = &f.body {
                    scan(&f.name.name, b);
                }
            }
            ItemKind::System(s) => scan(&s.name.name, &s.body),
            _ => {}
        }
    }
    out
}

/// The methods that POST to a last-wins carrier.
const POSTING: [&str; 2] = ["set", "put"];

/// Who posts to each last-wins carrier field.
fn last_wins_posters(module: &Module) -> BTreeMap<(String, String), BTreeSet<String>> {
    carrier_actors(module, &overwrites, &POSTING)
}

/// Who SPENDS each carrier field - every carrier, not just the last-wins ones.
///
/// An `Impulse` may be posted by any number of things and lose nothing, which is
/// why the poster rule leaves it alone. Spending is the other end and it is
/// exclusive for ALL of them: `take` empties the box, so the second caller in a
/// tick gets nothing whatever the carrier is.
fn carrier_consumers(module: &Module) -> BTreeMap<(String, String), BTreeSet<String>> {
    carrier_actors(module, &|n| CARRIERS.contains(&n), &CONSUMING)
}

/// A LAST-WINS CARRIER WITH TWO POSTERS IS TWO WRITERS.
///
/// See `overwrites`. This counts SITES and cannot see whether two posts are
/// mutually exclusive within a tick - in poly-souls two of `GuardWish`'s posters
/// are separated by a `continue`, which no scan of this kind can know. So it
/// OVER-REPORTS by design, and a flag is an argument to be had rather than a
/// proven defect. That is the right trade for a rule whose purpose is to make
/// the question unavoidable: the alternative was a compiler that blessed both
/// posters and said nothing, which is how a creature's guard recovery changed by
/// a tick and went unnoticed until someone read the call sites by hand.
pub(crate) fn check_last_wins_posters(module: &Module, diags: &mut Vec<Diagnostic>) {
    let spawns = spawn_sets(module);
    let filters = poster_filters(module);
    for ((comp, field), posters) in last_wins_posters(module) {
        if posters.len() < 2 {
            continue;
        }
        // THE PARTITION TEST. Two posters are rivals only if one entity can
        // satisfy both their queries. In poly-souls the player's `guard_tick`
        // requires `Intent` and a creature's `boss_tick` requires `Boss`, and no
        // entity carries both - they write different ROWS of the same column,
        // which is not last-wins at all. Without this the check reported that
        // pair and a real tree went red on a non-defect.
        let names: Vec<&String> = posters.iter().collect();
        let mut rivals = false;
        'pairs: for i in 0..names.len() {
            for j in (i + 1)..names.len() {
                let (Some(fa), Some(fb)) = (
                    filters.get(&(names[i].clone(), comp.clone())),
                    filters.get(&(names[j].clone(), comp.clone())),
                ) else {
                    // No recorded filter for one of them - it posts through a
                    // helper or from outside a query, and nothing here proves
                    // they are apart.
                    rivals = true;
                    break 'pairs;
                };
                if fa
                    .iter()
                    .any(|a| fb.iter().any(|b| can_meet(a, b, &spawns)))
                {
                    rivals = true;
                    break 'pairs;
                }
            }
        }
        if !rivals {
            continue;
        }
        let who: Vec<&str> = posters.iter().map(String::as_str).collect();
        diags.push(
            Diagnostic::error(format!(
                "`{comp}.{field}` is posted by {} functions: {}",
                posters.len(),
                who.join(", ")
            ))
            .with_code(E_TWO_POSTERS)
            .note(
                "this carrier OVERWRITES - the last post before the read is the only \
                 one that survives, so a second poster silently discards the first. \
                 That is two writers, spelled with a method call.",
            )
            .note(
                "there is no composition to give it: two contributions add, two \
                 statements of a level do not merge. So one of three is true - there \
                 is really only one poster and the others are exclusive, or the \
                 contributions compose and this wants an `Impulse`, or it is owned \
                 state and wants an owner.",
            )
            .note(
                "if the posts ARE exclusive, this cannot see that: it counts sites, \
                 not reachability. Say which branch separates them.",
            ),
        );
    }
}

/// A CARRIER SPENT FROM TWO PLACES IS A MESSAGE WITH TWO CONSUMERS.
///
/// The mirror of `check_last_wins_posters`, and the half that was missing.
/// Posting can be safe for many callers - an `Impulse` accumulates - but
/// SPENDING never is: `take` empties the box, so whoever calls it second in a
/// tick gets nothing. One of the two silently does not happen.
///
/// It says nothing about WHO consumes, deliberately. A mailbox is a channel and
/// a channel has a direction, which nothing in the language declares: poly-souls
/// runs `Player.impact` from the tick to the frame, and an earlier version of
/// this rule that assumed frame-posts-tick-consumes refused it as a foreign
/// write. Exclusivity is the property that holds in BOTH directions, so
/// exclusivity is what is checked.
///
/// Like the poster rule this counts SITES and over-reports rather than proving a
/// defect, for the same reason: the alternative was a compiler that blessed two
/// consumers and said nothing.
pub(crate) fn check_carrier_consumers(module: &Module, diags: &mut Vec<Diagnostic>) {
    let spawns = spawn_sets(module);
    let filters = poster_filters(module);
    let places_of = placing_fns(module);
    for ((comp, field), all) in carrier_consumers(module) {
        // A DECLARED PLACEMENT MAY DRAIN. Discarding what is queued is part of
        // PLACING, not a second reader of the message: a placement that left the
        // pending posts alone would apply them on top of the state it just
        // established. poly-souls has exactly that comment on `fill_to_full` -
        // setting stored health while a posted hurt survives stands the body up
        // and docks it again on the next drain, which is the blow that just
        // killed it arriving a tick after the fight restarted.
        //
        // So the exemption `@places(C)` already grants for writing C's plain
        // state extends to clearing C's carriers, and for the same reason it was
        // a declaration in the first place: it is greppable and countable, and a
        // fourth drainer appearing in a diff is visible in review.
        let consumers: BTreeSet<String> = all
            .iter()
            .filter(|who| !places_of.get(*who).is_some_and(|cs| cs.contains(&comp)))
            .cloned()
            .collect();
        if consumers.len() < 2 {
            continue;
        }
        // THE PARTITION TEST, exactly as the poster rule applies it: two
        // consumers are rivals only if one entity can satisfy both their
        // queries. Two systems spending one field over disjoint populations
        // spend different ROWS, which is not a race.
        let names: Vec<&String> = consumers.iter().collect();
        let mut rivals = false;
        'pairs: for i in 0..names.len() {
            for j in (i + 1)..names.len() {
                let (Some(fa), Some(fb)) = (
                    filters.get(&(names[i].clone(), comp.clone())),
                    filters.get(&(names[j].clone(), comp.clone())),
                ) else {
                    rivals = true;
                    break 'pairs;
                };
                if fa
                    .iter()
                    .any(|a| fb.iter().any(|b| can_meet(a, b, &spawns)))
                {
                    rivals = true;
                    break 'pairs;
                }
            }
        }
        if !rivals {
            continue;
        }
        let who: Vec<&str> = consumers.iter().map(String::as_str).collect();
        diags.push(
            Diagnostic::error(format!(
                "`{comp}.{field}` is spent by {} functions: {}",
                consumers.len(),
                who.join(", ")
            ))
            .with_code(E_TWO_CONSUMERS)
            .note(
                "a carrier is a message with ONE reader. `take` empties the box, so \
                 whichever of these runs second gets nothing - and neither author can \
                 see the other, which is the loss this refuses.",
            )
            .note(
                "so one of three is true: there is really only one consumer and the \
                 others are exclusive, or they should read it with `peek`/`live` and \
                 leave the spending to one place, or this is not a message at all and \
                 the value belongs in plain state with an owner.",
            ),
        );
    }
}

pub(crate) fn check_owners(module: &Module, diags: &mut Vec<Diagnostic>) {
    // BEFORE the early return below, and not inside it. A last-wins field with
    // two posters is two writers whether or not anybody has declared an owner -
    // the defect is in the carrier's semantics, not in the declaration.
    check_last_wins_posters(module, diags);
    // The other end of the same channel. Also before the early return: spending
    // twice is a defect in the carrier's semantics whether or not anybody
    // declared an owner.
    check_carrier_consumers(module, diags);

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
    // Helpers that write a plain field through a `&mut C` parameter. Without
    // this the mailbox exemption is defeated by moving the write one call away,
    // and a component gains that immunity the moment it carries any carrier.
    let plain_helpers = plain_writing_helpers(module, &boxes_of);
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
            //
            // SPENDING one is not an ownership question either, and trying to
            // make it one was wrong. A mailbox is a CHANNEL, not part of the
            // owned row, and a channel has its own discipline: one poster for a
            // carrier that overwrites, one consumer for every carrier. That is
            // `E0411` and `E0412`, and they hold whichever direction the channel
            // runs - which matters, because poly-souls runs at least one the
            // other way: `Player.impact` is posted by the tick and spent by the
            // frame to drive hitstop. Reading a spend as a foreign write refused
            // that, and it is not a defect.
            //
            // The exemption asks whether this body touches only mailboxes, so a
            // body that touches nothing and hands the binding to a helper used
            // to satisfy it by saying nothing at all. That is the write moved
            // one call away, and it excused every plain write on any component
            // carrying a carrier.
            if let Some(boxes) = boxes_of.get(&comp) {
                if !assigns_plain_field(body, &comp, boxes)
                    && !hands_to_plain_writer(body, &comp, &plain_helpers)
                {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The classification is DERIVED, so the thing worth pinning is the answer
    /// it gives for each carrier the prelude actually has.
    ///
    /// A carrier whose posts overwrite and that is wrongly listed as composing
    /// is `E0411` switched off for it: it would be posted from five places and
    /// the tree would come back clean.
    #[test]
    fn each_carrier_is_classified_the_way_its_prelude_type_behaves() {
        // Held.set and Once.put replace the value: a second poster discards the
        // first, so two of them is the defect the rule exists for.
        assert!(overwrites("Held"));
        assert!(overwrites("Once"));

        // Impulse.add accumulates and Asks.ask starts a timer in its own slot:
        // neither loses a contribution, so any number of posters is honest.
        assert!(!overwrites("Impulse"));
        assert!(!overwrites("Asks"));
    }

    /// Nothing that is not a carrier at all is classified either way, and the
    /// composing exemption cannot name a type the mailbox scan never yields.
    #[test]
    fn only_carriers_are_classified() {
        assert!(!overwrites("Motion"));
        assert!(!overwrites(""));
        for c in COMPOSING {
            assert!(
                CARRIERS.contains(&c),
                "`{c}` is exempted as composing but is not in CARRIERS, so no \
                 field is ever recognised as one"
            );
        }
    }
}
