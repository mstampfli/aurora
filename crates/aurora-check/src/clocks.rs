//! WHICH CLOCK A FUNCTION RUNS ON, and refusing the ones that answer "both".
//!
//! A system already declares its clock: `stage(FixedUpdate)` runs on the
//! simulation tick, anything else runs on the frame. That property stops dead at
//! the system boundary - a plain `fn` inherits nothing - so the same helper can
//! be reached from a fixed system and from a frame, and nothing says so.
//!
//! # Why that is worth a diagnostic
//!
//! A frame runs BETWEEN ticks. `tick_count()` read there is the last tick that
//! COMPLETED, so a duration armed from a frame is already one tick old when the
//! first fixed system sees it. The prelude handles that by asking the runtime
//! (`in_fixed_step()`), which is correct and costs a branch - but it is a runtime
//! answer to a question the compiler could settle, and it only exists because a
//! call site can have two answers.
//!
//! Measured in a game on this engine, `sim::hit_foe_of` arms a duration and is
//! reached from `boss_strike` - a fixed system - AND from check scripts' `fn
//! main()`. Four checks broke on the boundary in one afternoon: two stepped
//! exactly `STAGGER_TICKS` after arming a break from a frame, one held a hitstop
//! six ticks instead of seven, and one read a fresh blow as no blow at all.
//!
//! # Three ways a name gets a clock, in falling order of confidence
//!
//! 1. **It says so.** `@tick`, `@frame` and `@anyclock` are declarations, and a
//!    declaration is checked against the call graph rather than inferred from it.
//!    This is the only mechanism that can catch a PURE helper reached from the
//!    wrong clock, because there is nothing in such a body to give it away - only
//!    the author knows `nav_wx` is meant for the tick.
//! 2. **Its stage says so**, for a system.
//! 3. **Inference**, for everything else: colour by who can reach it, and refuse
//!    the names both clocks reach AND that touch the world.
//!
//! # What is refused, and what deliberately is not
//!
//! Only functions that TOUCH THE WORLD - write a component, spawn, attach, or
//! call a builtin that does. A pure helper reachable from both clocks is fine and
//! there are hundreds of them, so this is a soundness argument rather than a
//! judgement about whether a write "matters": if a function neither touches the
//! world nor asks the time, its result is a function of its arguments alone and
//! the caller's clock cannot change it.
//!
//! MEASURED, and the reason the filter exists: refusing every function reached
//! from both clocks flags 78 in one real game, of which about 70 are getters and
//! maths (`angle_delta`, `arena::nav_wx`, `bodies::feet_y`). Refusing the ones
//! that touch the world flags 8. A rule at 78 is annotation for its own sake and
//! gets deleted inside a week; a rule at 8 gets acted on.
//!
//! # The third tier, which is not an error
//!
//! Between "refused" and "silent" sits AMBIGUOUS: reached from both clocks,
//! touches nothing, but either reads the clock or accumulates. Neither shape is
//! provably wrong - the HUD reads the clock to draw, and a tally on a local is
//! nobody's business - so refusing them would be the 78 all over again. They are
//! reported by `aurorac clocks` instead, which is the point: the cases a rule
//! cannot decide are exactly the ones a person should look at, and burying them
//! in a compiler that has no opinion on them means nobody ever does.
//!
//! Ambiguity is also why [`Report`] carries the PATH from each clock rather than
//! the fact that two exist. "Reached from both" is not actionable; `main ->
//! scene::steer -> sim::owe_step` is.
//!
//! # Over-approximation, on purpose
//!
//! A method call names a method but not a receiver, and the receiver's type lives
//! above this crate, so `t.start_for(6)` follows EVERY `start_for` there is. Two
//! types sharing a method name over-report, which is the safe direction for a
//! rule that refuses: it may flag too much, never too little.
//!
//! The first version of this pass asked `reachable_calls`, which recorded a call
//! only when the callee was a path - so a `Timer` was invisible to it. It
//! answered "no clock-sensitive functions" for a game with several, and that read
//! as the code being clean. The fix went into the one call walker rather than
//! here, so the scheduler stopped being blind to methods at the same time.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use aurora_ast::{AssocKind, Block, ItemKind, Module, SysSched, SystemDecl};
use aurora_diag::Diagnostic;
use aurora_span::Span;

/// Reached from both clocks and touches the world.
pub const E_DUAL_CLOCK: &str = "E0205";
/// A `@tick`/`@frame` declaration the call graph contradicts.
pub const E_DECLARED_CLOCK: &str = "E0206";
/// Two clock attributes at once, one on a system, or `@anyclock` on a reader.
pub const E_CONTRADICTION: &str = "E0207";
/// The tick reaches a builtin that only means something on a frame.
pub const E_FRAME_ONLY_ON_TICK: &str = "E0208";

/// The clock a system runs on, from its own declaration.
fn is_fixed(sys: &SystemDecl) -> bool {
    sys.schedule.iter().any(|s| match s {
        SysSched::Stage(id) => id.name == aurora_ast::FIXED_STAGE,
        _ => false,
    })
}

/// A method's node name. Methods and functions share one namespace of nodes, and
/// a method `step` must not be able to stand in for a function `step`; the `.`
/// prefix cannot occur in a source identifier, so it separates them for free.
fn method_node(name: &str) -> String {
    format!(".{name}")
}

/// Does this body READ-MODIFY-WRITE a field - `x.n = x.n + 1` or `x.n += 1`?
///
/// THE OTHER HALF OF "the clock matters", and the half that has nothing to do
/// with reading a clock. An IDEMPOTENT write does not care who called it:
/// `b.x = <capsule position>` gives the same answer run once or three times in a
/// tick, so a frame caller and a tick caller agree. An ACCUMULATING one does not:
/// run three times instead of once and the result is three times as large.
///
/// This is not hypothetical and it is not a corner. `sim::owe_step` was
/// `b.owed_x = b.owed_x + ox`, banked once per FRAME and spent once per TICK,
/// and it never touched a clock - a filter that only looked for `tick_count()`
/// would have walked straight past the movement defect it caused.
///
/// Matched on the FIELD NAME, without types, so it over-approximates across two
/// components sharing a field name.
fn accumulates(b: &Block) -> bool {
    use aurora_ast::visit::{walk_expr, Visitor};
    // LOCALS THAT CARRY A FIELD'S VALUE. `let t = b.owed_x` then
    // `b.owed_x = t + d` is the same read-modify-write spelled over two
    // statements, and matching only `x.n = x.n + 1` walked straight past it.
    // Any local initialised from ANY field access is tainted, which
    // over-approximates - the safe direction for a rule that refuses.
    // TRANSITIVELY. A local initialised from a field carries its value, and so
    // does a local initialised from THAT one: `let t = b.x; let u = t + d;
    // b.x = u` is the same read-modify-write over three statements. Marking only
    // the first hop missed it - measured, caught=false - so this runs to a
    // fixpoint, which terminates because the name set only grows and is finite.
    let tainted = {
        struct Lets<'a> {
            names: &'a mut BTreeSet<String>,
            grew: bool,
        }
        impl<'ast> Visitor<'ast> for Lets<'_> {
            fn visit_block(&mut self, b: &'ast Block) {
                for s in &b.stmts {
                    if let aurora_ast::Stmt::Let(l) = s {
                        let Some(init) = &l.init else { continue };
                        if !mentions_any_field(init) && !mentions_local(init, self.names) {
                            continue;
                        }
                        if let aurora_ast::PatKind::Binding { name, .. } = &l.pat.kind {
                            self.grew |= self.names.insert(name.name.clone());
                        }
                    }
                }
                aurora_ast::visit::walk_block(self, b)
            }
        }
        let mut names: BTreeSet<String> = BTreeSet::new();
        loop {
            let mut v = Lets {
                names: &mut names,
                grew: false,
            };
            v.visit_block(b);
            if !v.grew {
                break;
            }
        }
        names
    };
    struct Find {
        hit: bool,
        tainted: BTreeSet<String>,
    }
    // The field a place expression ultimately names, THROUGH an index or a
    // paren. `b.xs[i] = b.xs[i] + 1` accumulates exactly as `b.x = b.x + 1`
    // does, and stopping at `ExprKind::Field` missed every tally kept in an
    // array - measured, before this peeled: caught=false.
    fn field_name(e: &aurora_ast::Expr) -> Option<&str> {
        use aurora_ast::ExprKind as K;
        match &e.kind {
            K::Field { field, .. } => match field {
                aurora_ast::FieldAccess::Named(id) => Some(id.name.as_str()),
                aurora_ast::FieldAccess::Index(_) => None,
            },
            // PEELED. `b.xs[i]` and `(b.x)` name the same field `b.x` does, and
            // stopping at `Field` missed every tally kept in an array.
            K::Index { base, .. } => field_name(base),
            K::Paren(inner) => field_name(inner),
            // EVERYTHING ELSE NAMES NO FIELD, spelled out rather than left to a
            // `_`. A new expression form that can stand on the left of an
            // assignment has to be considered here, and a blind arm would answer
            // "no field" for it in silence - which is how `arena` blocks got
            // past three checkers at once (`walker_census`).
            K::Int(..)
            | K::Float(..)
            | K::Str(..)
            | K::Char(..)
            | K::Bool(..)
            | K::Path(..)
            | K::SelfExpr
            | K::Dot(..)
            | K::Unary(..)
            | K::Binary(..)
            | K::Assign(..)
            | K::Cast(..)
            | K::Call { .. }
            | K::Range { .. }
            | K::Pipe { .. }
            | K::Struct { .. }
            | K::Array(..)
            | K::ArrayRepeat { .. }
            | K::Tuple(..)
            | K::If(..)
            | K::Match { .. }
            | K::For { .. }
            | K::While { .. }
            | K::Loop(..)
            | K::Block(..)
            | K::Unsafe(..)
            | K::Closure { .. }
            | K::Query(..)
            | K::Spawn(..)
            | K::Despawn(..)
            | K::Region { .. }
            | K::Arena { .. }
            | K::Return(..)
            | K::Break(..)
            | K::Continue
            | K::Try(..)
            | K::Error => None,
        }
    }
    fn mentions_field(e: &aurora_ast::Expr, want: &str) -> bool {
        struct M<'a> {
            want: &'a str,
            hit: bool,
        }
        impl<'ast> Visitor<'ast> for M<'_> {
            fn visit_expr(&mut self, e: &'ast aurora_ast::Expr) {
                if field_name(e) == Some(self.want) {
                    self.hit = true;
                }
                walk_expr(self, e)
            }
        }
        let mut m = M { want, hit: false };
        m.visit_expr(e);
        m.hit
    }
    impl<'ast> Visitor<'ast> for Find {
        fn visit_expr(&mut self, e: &'ast aurora_ast::Expr) {
            if let aurora_ast::ExprKind::Assign(op, lhs, rhs) = &e.kind {
                if let Some(f) = field_name(lhs) {
                    // `x.n += 1` is accumulating by construction; `x.n = x.n + 1`
                    // is the same thing spelled out, which is how this game
                    // writes it; and `let t = x.n; x.n = t + 1` is the version
                    // that used to slip past both.
                    if op.is_some() || mentions_field(rhs, f) || mentions_local(rhs, &self.tainted)
                    {
                        self.hit = true;
                    }
                }
            }
            walk_expr(self, e)
        }
    }
    let mut f = Find {
        hit: false,
        tainted,
    };
    f.visit_block(b);
    f.hit
}

/// Does this expression read ANY field? Used to taint a local that carries one.
fn mentions_any_field(e: &aurora_ast::Expr) -> bool {
    use aurora_ast::visit::{walk_expr, Visitor};
    struct M {
        hit: bool,
    }
    impl<'ast> Visitor<'ast> for M {
        fn visit_expr(&mut self, e: &'ast aurora_ast::Expr) {
            if matches!(&e.kind, aurora_ast::ExprKind::Field { .. }) {
                self.hit = true;
            }
            walk_expr(self, e)
        }
    }
    let mut m = M { hit: false };
    m.visit_expr(e);
    m.hit
}

/// Does this expression name one of these locals?
fn mentions_local(e: &aurora_ast::Expr, names: &BTreeSet<String>) -> bool {
    use aurora_ast::visit::{walk_expr, Visitor};
    struct M<'a> {
        names: &'a BTreeSet<String>,
        hit: bool,
    }
    impl<'ast> Visitor<'ast> for M<'_> {
        fn visit_expr(&mut self, e: &'ast aurora_ast::Expr) {
            if let aurora_ast::ExprKind::Path(p) = &e.kind {
                if p.segments.len() == 1 && self.names.contains(&p.segments[0].ident.name) {
                    self.hit = true;
                }
            }
            walk_expr(self, e)
        }
    }
    let mut m = M { names, hit: false };
    m.visit_expr(e);
    m.hit
}

/// Does this body's behaviour depend on WHICH CLOCK is running it - directly,
/// through a function, or through a method?
///
/// `tick_count()` on a frame is the last tick that COMPLETED, so a function that
/// reads it means two things depending on who called it. `in_fixed_step` is the
/// same question asked out loud. The walk is `reachable_calls`, which follows
/// methods since the call walker learned to record them.
fn reads_the_clock(module: &Module, body: &Block) -> bool {
    aurora_ast::reachable_calls(module, body)
        .iter()
        .any(|n| aurora_abi::clock_of(n) != aurora_abi::Clock::Any)
}

/// Does this body READ a component and WRITE THE SAME ONE, anywhere in reach?
///
/// THE ACCUMULATION `accumulates` CANNOT SEE, because the field name never
/// appears: `owe(d) { set_x(get_x() + d) }` is a read-modify-write spread across
/// three functions, and this codebase is written in exactly that style. Measured
/// before this existed: caught=false.
///
/// Transitive and coarse on purpose. It cannot tell whether the written value
/// DERIVES from the read one - that needs dataflow across functions - so it
/// answers "this function reads C and writes C", which a plain setter does not:
/// `place(d) { set_x(d) }` reads nothing. That difference is what makes it worth
/// having rather than a rule that flags every writer.
fn reads_and_writes_same(module: &Module, body: &Block) -> Option<String> {
    let a = aurora_ast::access_of_body(module, body);
    a.writes.iter().find(|w| a.reads.contains(*w)).cloned()
}

/// Does this body reach a builtin that is meaningless outside a FRAME?
///
/// STRONGER THAN THE DUAL-CLOCK RULE, and it needs no second caller: `frame_dt()`
/// is how long the current frame was and `tick_alpha()` is the interpolation
/// factor for rendering between ticks. Either one inside a fixed step is a
/// defect on its own - scaling a simulation by `frame_dt()` is exactly what made
/// one game's player step frame-sized while the boss it was fighting used the
/// tick's, so the two disagreed about distance at every frame rate but one.
///
/// There is deliberately no tick-only half. `tick_delta()` looks like one and is
/// not: it returns the configured step, the same answer from anywhere. Checking
/// the runtime rather than trusting the name is what kept that out of here.
fn reaches_frame_only(module: &Module, body: &Block) -> Option<String> {
    aurora_ast::reachable_calls(module, body)
        .into_iter()
        .find(|n| aurora_abi::clock_of(n) == aurora_abi::Clock::Frame)
}

/// Does this body reach a builtin whose EFFECT depends on how often it runs?
///
/// The set the component-write filter cannot see, because none of it is a
/// component. `rand()` advances a shared stream, so drawing three times per tick
/// instead of once gives every later draw a different number - the same failure
/// as spawning three entities instead of one, with nothing in the access set to
/// show for it. `now()` and `sleep_ms` are the same shape.
fn frequency_sensitive(module: &Module, body: &Block) -> Option<&'static str> {
    aurora_ast::reachable_calls(module, body)
        .iter()
        .find_map(|n| aurora_abi::frequency_sensitive(n))
}

// ---------------------------------------------------------------------------
// The call graph
// ---------------------------------------------------------------------------

/// One callable: a function, a system, or every method sharing a name.
struct Node<'a> {
    /// More than one only for a method node, which stands for every impl method
    /// of that name because a call site cannot say which it meant.
    bodies: Vec<&'a Block>,
    span: Span,
    /// `tick`, `frame` or `anyclock`, if the author declared one.
    declared: Option<&'static str>,
    /// `Some(fixed)` for a place a clock STARTS - a system, or `fn main`. These
    /// are the BFS roots, and nothing calls them.
    entry: Option<bool>,
}

struct Graph<'a> {
    nodes: BTreeMap<String, Node<'a>>,
    edges: BTreeMap<String, BTreeSet<String>>,
}

fn build(module: &Module) -> Graph<'_> {
    let mut nodes: BTreeMap<String, Node> = BTreeMap::new();
    for item in &module.items {
        let declared = aurora_ast::clock_attr(&item.attrs);
        match &item.kind {
            ItemKind::Fn(f) => {
                let Some(body) = &f.body else { continue };
                nodes.insert(
                    f.name.name.clone(),
                    Node {
                        bodies: vec![body],
                        span: f.name.span,
                        declared,
                        // AN ENTRY POINT, and `main` is a frame loop unless it
                        // says otherwise.
                        //
                        // `@tick fn main` is how a HEADLESS CHECK SCRIPT says it
                        // is a deterministic driver rather than a render loop:
                        // its `step(n)` runs n ticks, nothing is drawn, and no
                        // frame rate exists to change the answer. Without it
                        // every such script trips the dual-clock rule for
                        // driving the rules directly, which is the one thing a
                        // self-check is FOR - and `@anyclock` would be a lie,
                        // because it asserts idempotence rather than
                        // determinism. The declaration is still checked: a
                        // `@tick main` that reaches `frame_dt()` is `E0208`,
                        // so a real frame loop cannot quietly claim this.
                        // A `@harness` main is NOT one of the program's clocks:
                        // it drives the rules directly to test them, and it
                        // usually runs frames as well, so colouring it would
                        // make every stimulus it applies dual-clock while the
                        // GAME's own path stays single-clock. Declared away
                        // rather than argued about, and countable.
                        entry: (f.name.name == "main" && declared != Some("harness"))
                            .then(|| declared == Some("tick")),
                    },
                );
            }
            ItemKind::System(s) => {
                nodes.insert(
                    s.name.name.clone(),
                    Node {
                        bodies: vec![&s.body],
                        span: s.name.span,
                        declared,
                        entry: Some(is_fixed(s)),
                    },
                );
            }
            ItemKind::Impl(im) => {
                for it in &im.items {
                    let AssocKind::Fn(f) = &it.kind else { continue };
                    let Some(body) = &f.body else { continue };
                    let n = nodes
                        .entry(method_node(&f.name.name))
                        .or_insert_with(|| Node {
                            bodies: Vec::new(),
                            span: f.name.span,
                            declared: None,
                            entry: None,
                        });
                    n.bodies.push(body);
                    // A declaration on ANY method of this name colours the whole
                    // node: the call site cannot tell them apart, so neither can
                    // a rule that reads the call site.
                    if let Some(a) = aurora_ast::clock_attr(&it.attrs) {
                        n.declared = Some(a);
                    }
                }
            }
            _ => {}
        }
    }

    let mut edges = BTreeMap::new();
    for (name, node) in &nodes {
        let mut out = BTreeSet::new();
        for b in &node.bodies {
            let found = aurora_ast::calls_of(b);
            for c in found.calls {
                // A name that is not a node is a builtin; it has no body to
                // colour and `direct_access` already accounts for what it does.
                if nodes.contains_key(&c) {
                    out.insert(c);
                }
            }
            for m in found.methods {
                let k = method_node(&m);
                if nodes.contains_key(&k) {
                    out.insert(k);
                }
            }
        }
        edges.insert(name.clone(), out);
    }
    Graph { nodes, edges }
}

// ---------------------------------------------------------------------------
// The report
// ---------------------------------------------------------------------------

/// What the rule decided about one dual-clock name.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Verdict {
    /// Reached from both clocks and touches the world: refused (E0330).
    Refused,
    /// Would be refused, but the author marked it `@anyclock`.
    Excused,
    /// Touches nothing, but reads the clock or accumulates. NOT an error - a
    /// person decides. The string says which shape was seen.
    Ambiguous(&'static str),
}

/// One name the colouring has something to say about.
pub struct Finding {
    pub name: String,
    pub verdict: Verdict,
    /// `writes Body.x` or `spawns or attaches`, for the message.
    pub touches: String,
    /// Why the clock is likely to bite, when a known shape says so.
    pub why: Option<&'static str>,
    pub span: Span,
    /// The shortest route from a fixed system, and from frame code. THE
    /// actionable half: which caller to move or split.
    pub tick_path: Vec<String>,
    pub frame_path: Vec<String>,
}

/// A `@tick`/`@frame` declaration the call graph contradicts.
pub struct Violation {
    pub name: String,
    /// The clock the author declared this belongs to.
    pub declared: &'static str,
    /// The route from the clock that must not have reached it.
    pub path: Vec<String>,
    pub span: Span,
}

/// The whole colouring, for `aurorac clocks` as well as for the diagnostics.
///
/// The tool and the check read ONE result rather than each computing its own:
/// a report that disagreed with the compiler about what is refused would be
/// worse than no report, because it is the thing people would consult first.
pub struct Report {
    /// Every name a fixed system can reach, with the shortest route to it.
    pub tick: BTreeMap<String, Vec<String>>,
    /// The same for frame code.
    pub frame: BTreeMap<String, Vec<String>>,
    pub findings: Vec<Finding>,
    pub violations: Vec<Violation>,
    /// Callables no entry point reaches on either clock. Not an error - a
    /// library function nothing calls yet is legitimate - but it is the set the
    /// rule is BLIND to, and a rule's blind spot should be countable.
    ///
    /// Carries the span so a caller can tell the user's own dead code from the
    /// hundreds of prelude functions their program never calls. The first is
    /// worth looking at; the second is what a standard library is.
    pub unreached: Vec<(String, Span)>,
    /// `@anyclock` on a name that is not reached from both clocks, so the mark
    /// currently silences nothing. Debt that has already been paid, or a mark in
    /// the wrong place.
    pub idle_marks: Vec<(String, Span)>,
    /// Contradictory declarations: two clock attributes at once, a clock
    /// attribute on a system (whose stage already says), or `@anyclock` on a
    /// function that reads the clock.
    pub contradictions: Vec<(String, &'static str, Span)>,
    /// A name the TICK reaches that calls a frame-only builtin, with the route
    /// to it. Independent of the dual-clock rule and stronger: one caller is
    /// enough, because the builtin itself is the evidence.
    pub frame_only_on_tick: Vec<(String, String, Vec<String>, Span)>,
    /// Bodies that make a call this pass CANNOT RESOLVE - `let f = ...; f()`,
    /// a closure in a variable, a function-typed parameter. `(name, callee, span)`
    ///
    /// THE HONEST BLIND SPOT. An indirect call reaches something, and nothing
    /// here knows what, so every conclusion about the body making it is drawn
    /// from an incomplete graph. That is not the same as "clean", and a rule
    /// that cannot see must say so as loudly as one that fails - otherwise the
    /// first closure somebody stores turns this pass into a silent no-op for
    /// everything behind it.
    pub opaque: Vec<(String, String, Span)>,
    /// FRAME-DRIVEN SIMULATION: a name only the frame reaches that writes a
    /// component some fixed system also writes. `(name, components, route, span)`
    ///
    /// The dual-clock rule cannot see these, because there is only one clock -
    /// and that is worse, not better. Measured: `sim::grapple_tick` decrements
    /// `Player.grapple` once per FRAME and drives vertical velocity off it, so a
    /// rope pull lasted twice as long at 30fps as at 60.
    ///
    /// Which components count is read off the program rather than declared: if a
    /// `stage(FixedUpdate)` system writes it, it is simulation state, and nobody
    /// has to maintain a list saying so.
    pub frame_driven_sim: Vec<(String, Vec<String>, Vec<String>, Span)>,
    /// Frame-only names that READ a component and WRITE the same one, where the
    /// field never appears in the body. `(name, component, route, span)`
    ///
    /// The read-modify-write `accumulates` structurally cannot see, because its
    /// halves are in different functions. Coarse - it cannot tell whether the
    /// written value derives from the read one - so it is reported for a person
    /// and never refused.
    pub rmw: Vec<(String, String, Vec<String>, Span)>,
}

/// Shortest path from one clock's entry points to everything it reaches, and the
/// declarations it walks into.
fn colour(g: &Graph, fixed: bool) -> (BTreeMap<String, Vec<String>>, Vec<Violation>) {
    let other = if fixed { "frame" } else { "tick" };
    let mut path: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut viol = Vec::new();
    let mut q = VecDeque::new();
    for (name, node) in &g.nodes {
        if node.entry == Some(fixed) {
            path.insert(name.clone(), vec![name.clone()]);
            q.push_back(name.clone());
        }
    }
    // Breadth first, so the recorded route is the SHORTEST one. A depth-first
    // walk would report whichever path it happened to take, and a twelve-hop
    // route through the whole game is not something anybody acts on.
    while let Some(cur) = q.pop_front() {
        let Some(next) = g.edges.get(&cur) else {
            continue;
        };
        let here = path[&cur].clone();
        for n in next {
            if path.contains_key(n) {
                continue;
            }
            let node = &g.nodes[n];
            let mut p = here.clone();
            p.push(n.clone());
            // A DECLARATION IS A WALL, not a note. Colour stops here, so the
            // author gets ONE error at the boundary they drew rather than one
            // for every function behind it.
            if node.declared == Some(other) {
                viol.push(Violation {
                    name: n.clone(),
                    declared: other,
                    path: p,
                    span: node.span,
                });
                continue;
            }
            path.insert(n.clone(), p);
            q.push_back(n.clone());
        }
    }
    (path, viol)
}

/// Colour every callable and decide what to say about each.
pub fn report(module: &Module) -> Report {
    let g = build(module);
    let (tick, tick_viol) = colour(&g, true);
    let (frame, frame_viol) = colour(&g, false);

    let mut contradictions = Vec::new();
    for item in &module.items {
        let n = item
            .attrs
            .iter()
            .filter(|a| aurora_ast::CLOCK_ATTRS.contains(&a.name.name.as_str()))
            .count();
        let name = match &item.kind {
            ItemKind::Fn(f) => f.name.clone(),
            ItemKind::System(s) => s.name.clone(),
            _ => continue,
        };
        if n > 1 {
            contradictions.push((
                name.name.clone(),
                "a function runs on ONE clock - `@tick`, `@frame` and `@anyclock` are exclusive",
                name.span,
            ));
        }
        if n > 0 && matches!(&item.kind, ItemKind::System(_)) {
            contradictions.push((
                name.name.clone(),
                "a system already declares its clock with `stage(...)`, and two declarations \
                 are one that can disagree",
                name.span,
            ));
        }
    }

    // FRAME-ONLY CODE ON THE TICK - checked over everything the tick reaches,
    // entry systems included, because a fixed system calling `frame_dt()` in its
    // own body is the commonest form of this and it is not reached from
    // anywhere.
    let mut frame_only_on_tick = Vec::new();
    for (name, path) in &tick {
        let Some(node) = g.nodes.get(name) else {
            continue;
        };
        // The offence is committed by whoever CALLS the builtin, so report the
        // shallowest body that does - reporting every caller on the route would
        // list the whole path for one mistake.
        // DIRECT ONLY. A transitive fallback for entry points reported the same
        // defect twice - once against the helper that calls `frame_dt()` and
        // once against the fixed system that calls the helper - and only the
        // first is actionable. A system calling it in its own body is a direct
        // call and is caught here like any other.
        let called = node
            .bodies
            .iter()
            .filter_map(|b| {
                aurora_ast::calls_of(b)
                    .calls
                    .into_iter()
                    .find(|n| aurora_abi::clock_of(n) == aurora_abi::Clock::Frame)
            })
            .next();
        if let Some(b) = called {
            frame_only_on_tick.push((name.clone(), b, path.clone(), node.span));
        }
    }

    // WHICH COMPONENTS ARE SIMULATION STATE - read off the program, not declared.
    //
    // If a `stage(FixedUpdate)` system writes it, the simulation owns it. That
    // needs no list to maintain and no attribute to remember, and it cannot go
    // stale: a component stops being simulation state exactly when the last
    // fixed system stops writing it.
    let mut sim_components: BTreeSet<String> = BTreeSet::new();
    for item in &module.items {
        if let ItemKind::System(s) = &item.kind {
            if is_fixed(s) {
                sim_components.extend(aurora_ast::access_of_body(module, &s.body).writes);
            }
        }
    }

    // CALLS THIS PASS CANNOT FOLLOW. A name that is neither a function in the
    // module nor a builtin is a value being called - a closure in a local, a
    // function-typed parameter - and the graph stops there. `resolve` has
    // already refused genuine typos, so what is left really is indirect.
    let mut opaque = Vec::new();
    for (name, node) in &g.nodes {
        for b in &node.bodies {
            for c in aurora_ast::calls_of(b).calls {
                if g.nodes.contains_key(&c) || aurora_abi::is_builtin(&c) {
                    continue;
                }
                opaque.push((name.clone(), c, node.span));
            }
        }
    }

    let mut frame_driven_sim = Vec::new();
    let mut rmw = Vec::new();
    for (name, path) in &frame {
        let Some(node) = g.nodes.get(name) else {
            continue;
        };
        // Only the frame reaches it. Reached from both is E0205's business, and
        // an entry point is a loop rather than something that got called.
        if node.entry.is_some() || tick.contains_key(name) {
            continue;
        }
        if node.declared == Some("anyclock") {
            continue;
        }
        // A FRAME WRITE IS FINE IF IT IS IDEMPOTENT, and only then.
        //
        // The frame runs zero, one or several times per tick, so a LAST-WRITER-
        // WINS write says the same thing however many frames happened: that is
        // what a mailbox is, and `set_intent`/`set_block`/`set_drink` writing
        // `Intent` is the intended door between the two clocks, not a defect.
        // An ACCUMULATING one is a per-frame quantity - `p.grapple =
        // p.grapple - 1` is a countdown measured in frames, so the rope pulled
        // for twice as long at 30fps as at 60.
        //
        // Measured on one game: 32 frame-only writers of simulation state, of
        // which the accumulating ones are the defects and the rest are the
        // frame doing its job. Reporting all 32 would bury the difference.
        // THE SHAPE THIS CANNOT SEE, recorded rather than left implied.
        //
        // `owe(d) { set_x(get_x() + d) }` is a read-modify-write across three
        // functions: the field name never appears in `owe`, and `owe` performs
        // no write of its own - `set_x` does, and `set_x` is a plain setter.
        // Neither half looks wrong alone. Deciding it properly needs dataflow
        // ACROSS functions, which this pass does not have, so what is reported is
        // the coarse fact: this name reads a component and writes the same one.
        for b in &node.bodies {
            if let Some(c) = reads_and_writes_same(module, b) {
                if sim_components.contains(&c) && !accumulates(b) {
                    rmw.push((name.clone(), c, path.clone(), node.span));
                }
            }
        }

        let mut hit: BTreeSet<String> = BTreeSet::new();
        for b in &node.bodies {
            if !accumulates(b) {
                continue;
            }
            hit.extend(
                aurora_ast::direct_access(b)
                    .writes
                    .into_iter()
                    .filter(|c| sim_components.contains(c)),
            );
        }
        if !hit.is_empty() {
            frame_driven_sim.push((
                name.clone(),
                hit.into_iter().collect(),
                path.clone(),
                node.span,
            ));
        }
    }

    let mut findings = Vec::new();
    let mut idle_marks = Vec::new();
    for (name, node) in &g.nodes {
        // A system is where a clock starts; nothing calls it, so it cannot be
        // reached from the other one.
        if node.entry.is_some() {
            continue;
        }
        let both = tick.contains_key(name) && frame.contains_key(name);
        if !both {
            if node.declared == Some("anyclock") {
                idle_marks.push((name.clone(), node.span));
            }
            continue;
        }

        let mut writes: BTreeSet<String> = BTreeSet::new();
        let mut structural: BTreeSet<String> = BTreeSet::new();
        let mut reads_clock = false;
        let mut acc = false;
        // AN EFFECT THAT IS NOT A COMPONENT. `rand()` advances a shared stream,
        // so how often this runs changes every later draw - invisible to a write
        // set, and the same failure mode as spawning.
        let mut effect: Option<&'static str> = None;
        for b in &node.bodies {
            writes.extend(aurora_ast::direct_access(b).writes);
            structural.extend(aurora_ast::calls_of(b).attaches);
            reads_clock |= reads_the_clock(module, b);
            acc |= accumulates(b);
            effect = effect.or_else(|| frequency_sensitive(module, b));
        }
        // `direct_access` folds structural access INTO the write set, which is
        // right for Â§6.2 and wrong for a message: it made `spawn(Spark {..})`
        // read as "writes Spark", and the reason a spawn is clock-dependent is
        // that once per frame instead of once per tick is a different NUMBER OF
        // ENTITIES, not that a field changed. Separated so both facts survive.
        let field_writes: Vec<&String> = writes.difference(&structural).collect();

        if node.declared == Some("anyclock") && reads_clock {
            // A CONTRADICTION, not a judgement call. `@anyclock` asserts "either
            // clock produces the same world"; reading the clock is asking which
            // one you are on. An opt-out nobody can check is an opt-out that
            // rots, and this is the one part of it that IS checkable.
            contradictions.push((
                name.clone(),
                "`@anyclock` says the clock cannot change what this does, but it reads the clock",
                node.span,
            ));
        }

        let why = if let Some(e) = effect {
            Some(e)
        } else if reads_clock {
            Some("it reads the clock, so the same call means two different things")
        } else if acc {
            Some(
                "it ACCUMULATES, so running once per frame instead of once per tick \
                 multiplies the result - this is the shape that made a game's movement \
                 frame-rate dependent",
            )
        } else {
            None
        };

        // A FUNCTION THAT TOUCHES NOTHING AND ASKS NOTHING CANNOT CARE.
        //
        // A soundness argument, not a heuristic about whether a write "matters":
        // if a function neither touches the world nor reads the clock, its
        // output is a function of its arguments alone.
        //
        // DIRECT access, not transitive. With transitive access every caller on
        // the path to a writer is reported beside it and only the deepest is
        // actionable - and nothing is lost, because a dual-clock caller of a
        // dual-clock writer means that writer is itself in this list.
        //
        // A frequency-sensitive EFFECT counts as touching the world even with an
        // empty write set, because it is one - the stream it advances is shared
        // state that no query names.
        let verdict = if writes.is_empty() && structural.is_empty() && effect.is_none() {
            match why {
                Some(w) => Verdict::Ambiguous(w),
                None => continue,
            }
        } else if node.declared == Some("anyclock") {
            Verdict::Excused
        } else {
            Verdict::Refused
        };

        let mut parts = Vec::new();
        if !field_writes.is_empty() {
            parts.push(format!(
                "writes {}",
                field_writes
                    .iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        if !structural.is_empty() {
            parts.push(format!(
                "spawns or attaches {}",
                structural.iter().cloned().collect::<Vec<_>>().join(", ")
            ));
        }
        let touches = parts.join(" and ");
        findings.push(Finding {
            name: name.clone(),
            verdict,
            touches,
            why,
            span: node.span,
            tick_path: tick[name].clone(),
            frame_path: frame[name].clone(),
        });
    }

    let unreached = g
        .nodes
        .iter()
        .filter(|(n, node)| {
            node.entry.is_none() && !tick.contains_key(*n) && !frame.contains_key(*n)
        })
        .map(|(n, node)| (n.clone(), node.span))
        .collect();

    let mut violations = tick_viol;
    violations.extend(frame_viol);
    Report {
        tick,
        frame,
        findings,
        violations,
        unreached,
        idle_marks,
        contradictions,
        frame_only_on_tick,
        frame_driven_sim,
        rmw,
        opaque,
    }
}

/// How a route reads in a message: `main -> scene::steer -> sim::owe_step`.
fn render(path: &[String]) -> String {
    path.join(" -> ")
}

/// Colour every function by the clocks that can reach it, and refuse the ones
/// that both reach AND touch the world.
pub fn check_clocks(module: &Module, diags: &mut Vec<Diagnostic>) {
    let r = report(module);

    for (name, why, span) in r.contradictions {
        diags.push(
            Diagnostic::error(format!("`{name}`: {why}"))
                .with_code(E_CONTRADICTION)
                .primary(span, "contradictory clock declaration"),
        );
    }

    // ONE CALLER IS ENOUGH for this one. The builtin is the evidence, so unlike
    // the dual-clock rule it does not need a second caller to prove anything.
    for (name, builtin, path, span) in r.frame_only_on_tick {
        diags.push(
            Diagnostic::error(format!(
                "`{name}` calls `{builtin}()` and the simulation tick reaches it"
            ))
            .with_code(E_FRAME_ONLY_ON_TICK)
            .primary(
                span,
                format!("`{builtin}()` is meaningless inside a fixed step"),
            )
            .note(format!("reached by: {}", render(&path)))
            .note(
                "`frame_dt()` is how long the CURRENT FRAME was and `tick_alpha()` is the \
                 interpolation factor for drawing BETWEEN ticks - a fixed step has neither. \
                 Scaling a simulation by `frame_dt()` is what made one game's player step \
                 frame-sized while the boss it was fighting used the tick's, so the two \
                 disagreed about distance at every frame rate but one",
            )
            .note("use `tick_delta()` for a fixed step's duration - it is the configured step"),
        );
    }

    for v in r.violations {
        let from = if v.declared == "tick" {
            "frame"
        } else {
            "tick"
        };
        diags.push(
            Diagnostic::error(format!(
                "`{}` is declared `@{}` but the {from} reaches it",
                v.name, v.declared
            ))
            .with_code(E_DECLARED_CLOCK)
            .primary(v.span, format!("declared `@{}`", v.declared))
            .note(format!("reached by: {}", render(&v.path)))
            .note(
                "either the caller belongs on the other clock, or the declaration is wrong - \
                 a function that genuinely serves both and is idempotent is `@anyclock`",
            ),
        );
    }

    for f in r.findings {
        if f.verdict != Verdict::Refused {
            // `Excused` was argued out of the rule by an `@anyclock` the author
            // wrote, and `Ambiguous` is for a person to read in `aurorac clocks`
            // - a compiler that warns about what it cannot decide teaches people
            // to ignore its warnings.
            continue;
        }
        let mut d = Diagnostic::error(format!(
            "`{}` {} and is reached from both clocks",
            f.name, f.touches
        ))
        .with_code(E_DUAL_CLOCK)
        .primary(f.span, "reached from the tick and from the frame")
        .note(format!("on the tick:  {}", render(&f.tick_path)))
        .note(format!("on the frame: {}", render(&f.frame_path)))
        .note(
            "a frame runs BETWEEN ticks, so it happens zero, one or several times per tick \
             depending on the frame rate - the same call means something different depending \
             on which caller arrived",
        );
        if let Some(why) = f.why {
            d = d.note(why);
        }
        diags.push(d.note(
            "usually the frame caller is the mistake: a check that drives the simulation \
                 from its own loop is testing a path the game does not take. If this genuinely \
                 runs the same either way, say so with `@anyclock`",
        ));
    }
}
