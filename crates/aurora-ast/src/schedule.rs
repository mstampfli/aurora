//! Parallel system scheduling (grammar spec Â§6.2).
//!
//! Groups a module's `system`s into ordered *layers* of mutually-independent
//! systems that may execute concurrently. Everything else commutes, so fusing it
//! into one concurrent layer cannot change results. This is the runtime
//! realisation of the data-race-freedom theorem the checker enforces.
//!
//! Layering happens in two steps, and the order of the two is what makes
//! `after`/`before` mean what they say:
//!
//! 1. **Rank by ordering.** `after`/`before` form a DAG over the stage's systems,
//!    and each system is ranked one past the longest chain that must precede it.
//!    Ordering is therefore transitive by construction, and independent of
//!    declaration order - `a after(b)` puts b first even when a is declared
//!    first. Ranking only after the edges are known is the point: an earlier
//!    version split layers in declaration order and used the annotation merely as
//!    a hint to split, so `a after(b)` with a declared first ran a first, exactly
//!    backwards, and silently.
//! 2. **Split conflicts within a rank.** Same-rank systems are unordered relative
//!    to each other, so they may share a layer only where their component access
//!    does not conflict; conflicting ones are split into consecutive layers in
//!    declaration order. No pair inside a layer can race, which is what makes a
//!    layer safe to hand to the thread pool.

use std::collections::{BTreeMap, BTreeSet};

pub use aurora_abi::WorldAccess;

use crate::{
    Arg, Block, Expr, ExprKind, ItemKind, Module, Path, QTerm, QueryExpr, Span, Stmt, SysSched,
    SystemDecl,
};

/// What a system touches, for the section 6.2 race-freedom proof.
///
/// ONE definition, used both to decide whether a program is REFUSED
/// (`aurora-check`) and to decide which systems are fused into one concurrent
/// layer ([`parallel_layers`]). Those two answers must agree to be correct, and
/// while they were separate structs with separate conflict rules they did not:
/// the checker counted `attach`/`detach` as a write, and the layerer counted
/// them as nothing at all. Nothing made them match, and a comment saying they
/// must is not a mechanism.
#[derive(Default, Clone)]
pub struct Access {
    /// Components read by name: a query's `&T`.
    pub reads: BTreeSet<String>,
    /// Components written by name: a query's `&mut T`, and the rows
    /// `attach` / `detach` / `spawn` create or destroy.
    pub writes: BTreeSet<String>,
    /// A builtin this system reaches that touches component storage it does NOT
    /// name, and what it does to it - the strongest one, with the builtin's own
    /// name so the diagnostic can point at it.
    ///
    /// `despawn` removes the entity's row from every column; `world_clear` and
    /// `scene_load` drop all of them; `scene_save` reads all of them. Which
    /// components an entity carries is not known statically, so there is no set
    /// of names to put in `writes` - the access is universal, and a proof over
    /// `reads`/`writes` alone is a proof over a set that omits the largest
    /// writes in the language.
    pub world: Option<(String, WorldAccess)>,
}

/// Why two systems may not share a parallel layer.
pub enum Conflict {
    /// One writes this component while the other reads or writes it.
    Component(String),
    /// One reaches this builtin, which touches components nobody named.
    Whole(String, WorldAccess),
}

impl Access {
    /// Does this system touch component storage at all?
    pub fn touches_components(&self) -> bool {
        !self.reads.is_empty() || !self.writes.is_empty() || self.world.is_some()
    }

    /// Note a builtin that touches storage it does not name. The STRONGEST one
    /// is kept: a system that both saves and clears conflicts as a writer.
    pub fn reaches(&mut self, builtin: &str, w: WorldAccess) {
        if w == WorldAccess::None {
            return;
        }
        let stronger = match &self.world {
            Some((_, WorldAccess::Write)) => false,
            Some((_, WorldAccess::Read)) => w == WorldAccess::Write,
            _ => true,
        };
        if stronger {
            self.world = Some((builtin.to_string(), w));
        }
    }

    /// The reason these two may not run concurrently, or `None`.
    ///
    /// Symmetric, and deliberately not a bare `bool`: the checker has to name
    /// the thing they race on, and a rule that can only answer yes/no makes the
    /// diagnostic guess.
    pub fn conflict(&self, other: &Access) -> Option<Conflict> {
        // The universal access first, because it is the bigger fact: naming one
        // component two systems happen to share would describe a corner of a
        // conflict that covers everything.
        if let Some(w) = self.whole_against(other) {
            return Some(w);
        }
        if let Some(w) = other.whole_against(self) {
            return Some(w);
        }
        self.writes
            .iter()
            .find(|c| other.reads.contains(*c) || other.writes.contains(*c))
            .or_else(|| {
                other
                    .writes
                    .iter()
                    .find(|c| self.reads.contains(*c) || self.writes.contains(*c))
            })
            .cloned()
            .map(Conflict::Component)
    }

    /// This system's universal access against `other`'s, one direction.
    ///
    /// A universal WRITE conflicts with anything that touches a component at
    /// all. A universal READ conflicts only with a writer - two systems that
    /// both save the scene do not race, and saying they do would refuse a
    /// program that cannot go wrong.
    fn whole_against(&self, other: &Access) -> Option<Conflict> {
        let (name, w) = self.world.as_ref()?;
        let hits = match w {
            WorldAccess::Write => other.touches_components(),
            WorldAccess::Read => {
                !other.writes.is_empty() || matches!(other.world, Some((_, WorldAccess::Write)))
            }
            WorldAccess::None => false,
        };
        hits.then(|| Conflict::Whole(name.clone(), *w))
    }

    /// Fold in one query's terms.
    pub fn add_query(&mut self, q: &QueryExpr) {
        for term in &q.terms {
            match term {
                // Joined for the same reason ordering names are: `sim::Foe` and
                // a different module's `Foe` are different components, and the
                // layering must not fuse or split systems on a name collision.
                QTerm::Read(p) | QTerm::OptRead(p) => {
                    self.reads.insert(p.joined());
                }
                QTerm::Write(p) | QTerm::OptWrite(p) => {
                    self.writes.insert(p.joined());
                }
                // Filters / entity id are not data access.
                QTerm::With(_) | QTerm::Without(_) | QTerm::Entity => {}
            }
        }
    }
}

/// Everything one body's access set is built from, walked ONCE.
///
/// `access_of_body` is the only intended caller; it exists as a function so the
/// checker and the layerer build the same set from the same walk.
pub fn access_of_body(module: &Module, body: &Block) -> Access {
    let found = reachable(module, body);
    assemble(&found.queries, &found.calls, &found.structural)
}

/// The access a body performs ITSELF, not counting what its callees do.
///
/// [`access_of_body`] is transitive, which is what Â§6.2 needs - a system that
/// calls a helper which writes has written. A rule that wants to name the ONE
/// function responsible needs the opposite: with transitive access, every caller
/// on the path is reported alongside the writer and the deepest frame is the
/// only actionable one. Both are assembled by `assemble`, from the same walk,
/// so they cannot disagree about what counts as a write.
pub fn direct_access(body: &Block) -> Access {
    let found = calls_of(body);
    assemble(&found.queries, &found.calls, &found.attaches)
}

/// Turn a walk's findings into an access set. THE one definition of what counts.
fn assemble(queries: &[&QueryExpr], calls: &[String], structural: &[String]) -> Access {
    let mut a = Access::default();
    for q in queries {
        a.add_query(q);
    }
    // AND THE BUILTINS THAT TOUCH STORAGE THEY DO NOT NAME.
    //
    // Read off the ABI table's `world` column rather than a name list here, for
    // the same reason `is_owner_only` is: the row is the only place that says
    // what a builtin does, and a list beside the analysis is a second one that
    // drifts. A name that is not a builtin answers `None` and is attributed by
    // walking its body, which `reachable` has already done.
    for call in calls {
        a.reaches(call, aurora_abi::world_access(call));
    }
    // AND STRUCTURAL ACCESS, which no query declares.
    //
    // A WRITE, and for all three: `attach` overwrites a row a system running
    // beside this one may be iterating, `detach` removes one out from under it,
    // and `spawn` creates one that changes what the other's query matches.
    for c in structural {
        a.writes.insert(c.clone());
    }
    a
}

struct SysInfo {
    name: String,
    access: Access,
    /// Systems named by `after(..)`: each must run strictly before this one.
    after: BTreeSet<String>,
    /// Systems named by `before(..)`: each must run strictly after this one.
    before: BTreeSet<String>,
}

/// The name a call expression names, joined so a module-qualified path matches
/// the mangled item name flattening produced.
/// The component named by an `attach` / `detach` argument.
///
/// `attach` is given a value - `attach(e, Shown { .. })` - and `detach` is given
/// the TYPE, `detach(e, Shown)`, because there is nothing to take apart. Both
/// forms end in a path naming the component.
///
/// JOINED, because this name goes into the same `Access::writes` set that
/// queries fill with `Path::joined`, and the two have to be the same string for
/// one component. Reading the last segment instead made them differ the moment a
/// component was named from OUTSIDE its module: a query in `sim` recorded
/// `sim::Hull` while `spawn(sim::Hull { .. })` in another system recorded `Hull`,
/// the conflict analysis saw two unrelated components, and the two systems were
/// free to share a parallel layer while racing on one column.
///
/// Measured, both ways: the same two systems with the component at top level -
/// where the two spellings coincide - are correctly refused as an unordered
/// conflict, and with the component in a module they were accepted in silence.
/// The arguments of a `spawn`, WHICHEVER SHAPE IT ARRIVES IN.
///
/// `spawn` has two representations and only one of them is real today: the
/// parser builds an ordinary `Call` whose callee is named `spawn`, and the
/// backend special-cases that name at lowering, while `ExprKind::Spawn` exists
/// in the AST and is handled by every walker without anything ever building
/// one. A check written against the node alone matches nothing and passes its
/// own tests by finding no spawns at all.
///
/// So the question gets ONE answer, here. Anything asking "does this expression
/// make an entity?" asks this, and stays correct whichever way the answer is
/// spelled.
/// Written as positive tests rather than a `match` with a catch-all ON PURPOSE.
/// A blind `match` over `ExprKind` promises that every form invented later is
/// handled correctly by doing nothing, which is the debt the catch-all census
/// measures and refuses to let grow. Naming all fifty variants to answer a
/// two-form question would be noise that rots instead. What makes a new
/// entity-creating form discoverable is that there is exactly ONE function to
/// update, and this is it.
pub fn spawn_args(e: &Expr) -> Option<&[Arg]> {
    if let ExprKind::Spawn(args) = &e.kind {
        return Some(args);
    }
    if let ExprKind::Call { callee, args, .. } = &e.kind {
        if callee_name(callee).as_deref() == Some("spawn") {
            return Some(args);
        }
    }
    None
}

/// The component an expression NAMES, in the one place that decides it.
///
/// `spawn(Hull { .. })` and `attach(e, Hull)` both name `Hull`, and a query that
/// mentions `sim::Hull` names the same column. This returning `Path::joined` -
/// rather than the last segment - is what makes those two agree once the name
/// crosses a module boundary; they disagreed once, and two systems writing one
/// column were accepted in silence as a result.
///
/// It is public so that every check asking "which component is this?" asks HERE.
/// A second implementation of this question is exactly how that bug happened.
pub fn structural_component(e: &Expr) -> Option<String> {
    match &e.kind {
        ExprKind::Struct { path, .. } => Some(path.joined()),
        ExprKind::Path(p) => Some(p.joined()),
        _ => None,
    }
}

fn callee_name(e: &Expr) -> Option<String> {
    match &e.kind {
        ExprKind::Path(p) => Some(p.joined()),
        _ => None,
    }
}

/// The two ordering sets, kept apart because direction is the whole point.
///
/// Folding `after` and `before` into one "ordered with" set loses which side of
/// the edge a system is on, and an ordering that does not know its own direction
/// can only ever be used to keep two systems apart - never to put them in the
/// right sequence.
fn ordering_of(sys: &SystemDecl) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut after = BTreeSet::new();
    let mut before = BTreeSet::new();
    for s in &sys.schedule {
        match s {
            SysSched::After(ps) => after.extend(ps.iter().map(Path::joined)),
            SysSched::Before(ps) => before.extend(ps.iter().map(Path::joined)),
            _ => {}
        }
    }
    (after, before)
}

/// Rank every system by the longest chain of ordering constraints reaching it.
///
/// `after`/`before` form a DAG; a system's rank is one past the highest-ranked
/// system that must precede it, which makes the ordering transitive by
/// construction: `a after(b)` and `b after(c)` puts c, b and a in three ascending
/// ranks whatever order they were declared in.
///
/// The ready set is drained lowest-index-first so the result depends only on the
/// program, not on hash iteration order - a schedule that varied between runs
/// would defeat the point of having one.
///
/// Systems caught in an ordering cycle are unreachable here and keep rank 0. The
/// checker rejects those programs; this only has to stay deterministic and
/// race-free in the meantime, and the conflict split below guarantees both.
fn ranks(edges: &[BTreeSet<usize>], n: usize) -> Vec<usize> {
    let mut indegree = vec![0usize; n];
    for succs in edges.iter().take(n) {
        for &v in succs {
            indegree[v] += 1;
        }
    }
    let mut ready: BTreeSet<usize> = (0..n).filter(|&i| indegree[i] == 0).collect();
    let mut rank = vec![0usize; n];
    while let Some(&u) = ready.iter().next() {
        ready.remove(&u);
        for &v in &edges[u] {
            rank[v] = rank[v].max(rank[u] + 1);
            indegree[v] -= 1;
            if indegree[v] == 0 {
                ready.insert(v);
            }
        }
    }
    rank
}

/// Group the module's systems (declaration order) into ordered parallel layers.
/// Returns, for each layer, the indices into the declaration-ordered system
/// list â€” index `k` is the k-th `system` item in `module`. A layer with one
/// index runs sequentially; a layer with several runs them concurrently.
pub fn parallel_layers(module: &Module) -> Vec<Vec<usize>> {
    layers_matching(module, |_| true)
}

/// The stage a system runs in when it names none.
pub const DEFAULT_STAGE: &str = "Update";

/// The stage driven by a fixed-timestep accumulator rather than by the frame.
///
/// Simulation that must be reproducible belongs here. A rule stated in frames -
/// an invulnerability window from frame 6 to frame 27 - only means anything if
/// the frames are a fixed length; under a variable frame time the same input
/// produces different outcomes on different machines, and on the same machine
/// under load.
pub const FIXED_STAGE: &str = "FixedUpdate";

/// The stage a system declares, or [`DEFAULT_STAGE`].
pub fn stage_of(sys: &SystemDecl) -> String {
    sys.schedule
        .iter()
        .find_map(|s| match s {
            SysSched::Stage(id) => Some(id.name.clone()),
            _ => None,
        })
        .unwrap_or_else(|| DEFAULT_STAGE.to_string())
}

/// The condition a system declares with `run_if(..)`, joined to the mangled name
/// module flattening gives a function, or `None` for a system that always runs.
pub fn run_condition(sys: &SystemDecl) -> Option<String> {
    sys.schedule.iter().find_map(|s| match s {
        SysSched::RunIf(p) => Some(p.joined()),
        _ => None,
    })
}

/// The JOB a system declares it implements, or `None`.
///
/// A bare name, deliberately not joined to a module: two modules declaring
/// `job(move)` are two implementations of ONE job, which is the drift the census
/// exists to count. Qualifying it per module would make every count one.
pub fn job_of(sys: &SystemDecl) -> Option<(String, Span)> {
    sys.schedule.iter().find_map(|s| match s {
        SysSched::Job(id) => Some((id.name.clone(), id.span)),
        _ => None,
    })
}

/// Every enum a COMPONENT carries, as `enum name -> [(component, field)]`.
///
/// This is the one fact `on_enter` rests on, and it is here rather than in
/// either caller because BOTH need it and they must not disagree: the check
/// refuses `on_enter(P::V)` when no component carries a `P`, and codegen decides
/// which field writes to instrument from the same list. Two implementations of
/// "which component carries this state" would drift exactly the way two
/// implementations of "which component does this expression name" already did.
///
/// Type ARGUMENTS count: a field written `Option<Phase>` still means the entity
/// carries the state. A plain `struct` does not appear at all - entities carry
/// components, and nothing enters a state by being a value.
pub fn enum_carriers(module: &Module) -> BTreeMap<String, Vec<(String, String)>> {
    let mut enums: BTreeSet<String> = BTreeSet::new();
    for item in &module.items {
        if let ItemKind::Enum(e) = &item.kind {
            enums.insert(e.name.name.clone());
        }
    }
    let mut out: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    for item in &module.items {
        let ItemKind::Component(s) = &item.kind else {
            continue;
        };
        let crate::StructBody::Named(fields) = &s.body else {
            continue;
        };
        for f in fields {
            let mut names = Vec::new();
            type_names(&f.ty, &mut names);
            for n in names {
                if enums.contains(&n) {
                    out.entry(n)
                        .or_default()
                        .push((s.name.name.clone(), f.name.name.clone()));
                }
            }
        }
    }
    out
}

/// Every type name a type mentions, outermost first, following type arguments.
fn type_names(ty: &crate::Type, out: &mut Vec<String>) {
    match &ty.kind {
        crate::TypeKind::Path(p) => {
            out.push(p.joined());
            for seg in &p.segments {
                for a in &seg.args {
                    type_names(a, out);
                }
            }
        }
        crate::TypeKind::Owned(inner) | crate::TypeKind::Ref { inner, .. } => {
            type_names(inner, out)
        }
        crate::TypeKind::Array { elem, .. } => type_names(elem, out),
        crate::TypeKind::Tuple(ts) => {
            for t in ts {
                type_names(t, out)
            }
        }
        _ => {}
    }
}

/// The states some system declares `on_enter` for, as `(enum, variant, span)`.
///
/// Deduplicated: two systems reacting to the same state is ordinary, and codegen
/// wants to instrument that state's writes once.
pub fn on_enter_states(module: &Module) -> Vec<(String, String, Span)> {
    let mut seen: BTreeSet<(String, String)> = BTreeSet::new();
    let mut out = Vec::new();
    for item in &module.items {
        let ItemKind::System(sys) = &item.kind else {
            continue;
        };
        for sched in &sys.schedule {
            let SysSched::OnEnter(p) = sched else {
                continue;
            };
            let Some((ty, variant)) = p.split_tail() else {
                continue;
            };
            if seen.insert((ty.clone(), variant.to_string())) {
                out.push((ty, variant.to_string(), p.span));
            }
        }
    }
    out
}

/// The components a system declares it OWNS, with the span that declared each.
///
/// Joined to the mangled name module flattening gives a type, so `owns(sim::Body)`
/// and a write to `sim::Body` name the same string - a collision between two
/// modules' `Body` would otherwise fuse two owners into one.
pub fn owned_components(sys: &SystemDecl) -> Vec<(String, crate::Span)> {
    sys.schedule
        .iter()
        .filter_map(|s| match s {
            SysSched::Owns(p) => Some((p.joined(), p.span)),
            _ => None,
        })
        .collect()
}

/// Layers containing only the systems in `stage`.
///
/// Indices still address the module's full declaration-ordered system list, so a
/// caller holding that list can use them directly. Systems outside the stage are
/// skipped rather than renumbered: two stages that each renumbered would both be
/// right about a different list, and the caller has only one.
pub fn parallel_layers_in(module: &Module, stage: &str) -> Vec<Vec<usize>> {
    layers_matching(module, |s| stage_of(s) == stage)
}

fn layers_matching(module: &Module, keep: impl Fn(&SystemDecl) -> bool) -> Vec<Vec<usize>> {
    let decls: Vec<&SystemDecl> = module
        .items
        .iter()
        .filter_map(|it| match &it.kind {
            ItemKind::System(s) => Some(s),
            _ => None,
        })
        .collect();
    let infos: Vec<SysInfo> = decls
        .iter()
        .map(|s| {
            let (after, before) = ordering_of(s);
            SysInfo {
                name: s.name.name.clone(),
                access: access_of_body(module, &s.body),
                after,
                before,
            }
        })
        .collect();
    let wanted: Vec<usize> = (0..decls.len()).filter(|&i| keep(decls[i])).collect();

    // Ordering edges over positions within `wanted`. A system may only be ordered
    // against one in the same stage: stages already run in sequence, so an edge
    // across them is either redundant or unsatisfiable, and silently honouring it
    // here would let a stage boundary be reordered.
    let n = wanted.len();
    let mut at: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for (pos, &i) in wanted.iter().enumerate() {
        at.insert(infos[i].name.as_str(), pos);
    }
    let mut edges: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for (pos, &i) in wanted.iter().enumerate() {
        for name in &infos[i].after {
            if let Some(&other) = at.get(name.as_str()) {
                edges[other].insert(pos);
            }
        }
        for name in &infos[i].before {
            if let Some(&other) = at.get(name.as_str()) {
                edges[pos].insert(other);
            }
        }
    }
    let rank = ranks(&edges, n);

    // Systems of equal rank are unordered with respect to each other, so they may
    // share a layer - but only where they do not conflict. Conflicting systems
    // are split into consecutive layers in declaration order, which is what makes
    // a layer safe to run concurrently: no pair inside one can race.
    let mut by_rank: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (pos, r) in rank.iter().enumerate().take(n) {
        by_rank.entry(*r).or_default().push(pos);
    }

    let mut layers: Vec<Vec<usize>> = Vec::new();
    for group in by_rank.values() {
        let mut cur: Vec<usize> = Vec::new();
        for &pos in group {
            let joins = cur.iter().all(|&other| {
                infos[wanted[pos]]
                    .access
                    .conflict(&infos[wanted[other]].access)
                    .is_none()
            });
            if !joins && !cur.is_empty() {
                layers.push(cur.drain(..).map(|p| wanted[p]).collect());
            }
            cur.push(pos);
        }
        if !cur.is_empty() {
            layers.push(cur.into_iter().map(|p| wanted[p]).collect());
        }
    }
    layers
}

// --- query collection (read-only walk over a system body) ------------------

/// What a read-only walk finds: the queries written here, and the functions
/// called from here.
///
/// The calls matter as much as the queries. A system that calls a helper which
/// queries `&mut Player` accesses `Player` just as surely as if it had written
/// the query inline, and a race-freedom proof that only reads the system body
/// cannot see it. Collecting both in one pass keeps the two in step: a walker
/// that learned about a new expression form for queries but not for calls would
/// go quietly blind on exactly the programs that nest deepest.
#[derive(Default)]
pub struct Collected<'a> {
    pub queries: Vec<&'a QueryExpr>,
    pub calls: Vec<String>,
    /// Components given to or taken off an entity by `attach` / `detach` /
    /// `spawn`.
    ///
    /// Component access that no query declares. `attach` overwrites a row a
    /// concurrent system may be reading, `detach` removes one out from under it,
    /// and `spawn(Pos { .. })` CREATES one - so all three are writes as far as
    /// Â§6.2 is concerned.
    ///
    /// `spawn` was left out on the grounds that it mints an id no other system
    /// can be holding. That is true of the id and false of the component: a
    /// system spawning `Pos` while another iterates `Pos` decides, purely by
    /// which thread got there first, whether the new entity is in the other
    /// one's match set this frame or the next. Which system observes the other's
    /// write is exactly what Â§6.2 exists to make a property of the program.
    pub attaches: Vec<String>,
    /// Methods called here, by BARE NAME - `t.start_for(6)` records `start_for`.
    ///
    /// Separate from `calls` because it cannot be resolved the same way. A
    /// method call is `Call { callee: Field { .. } }` and picking the right body
    /// out of every impl needs the TYPE of the receiver, which lives above this
    /// crate. So the name is recorded here and whoever follows it decides how:
    /// [`reachable`] follows EVERY method of that name, which over-approximates
    /// across two types sharing one, and over-approximating is the safe
    /// direction for both consumers - a scheduler that refuses too much and a
    /// clock check that flags too much.
    ///
    /// Collected in the same walk as `calls` rather than by a second visitor,
    /// because a walker that learned a new expression form for one and not the
    /// other is precisely the drift `walker_census` exists to catch.
    pub methods: Vec<String>,
}

/// The calls, queries and structural access made DIRECTLY by one body.
///
/// The shallow half of [`reachable`], for callers that need the call GRAPH
/// rather than its transitive closure - `aurora-check`'s clock colouring walks
/// edges so it can report the PATH from a caller to a callee, and a closure has
/// no paths in it.
pub fn calls_of(body: &Block) -> Collected<'_> {
    let mut out = Collected::default();
    walk_block(body, &mut out);
    out
}

/// Every impl method in the module, indexed by BARE NAME.
///
/// One name maps to several bodies whenever two types share a method name, and
/// every consumer here follows all of them; see [`Collected::methods`].
pub fn methods_by_name(module: &Module) -> std::collections::BTreeMap<&str, Vec<&Block>> {
    let mut out: std::collections::BTreeMap<&str, Vec<&Block>> = std::collections::BTreeMap::new();
    for item in &module.items {
        if let ItemKind::Impl(im) = &item.kind {
            for it in &im.items {
                if let crate::AssocKind::Fn(f) = &it.kind {
                    if let Some(b) = &f.body {
                        out.entry(f.name.name.as_str()).or_default().push(b);
                    }
                }
            }
        }
    }
    out
}

/// Every query a system can reach, including through the functions it calls.
///
/// Follows calls transitively, so component access is attributed to the system
/// that ultimately performs it. Recursion terminates on the visited set; an
/// unresolved callee (an `@extern`) contributes nothing, which is correct - it
/// cannot run a query. `attach` and `detach` ARE builtins that touch component
/// storage, and they are collected explicitly for that reason; see `Collected`.
/// Every function name a body can reach, including through the helpers it calls.
///
/// The same walk `reachable_queries` does, for the same reason: a system that
/// calls a helper that draws has drawn, exactly as surely as an inline call
/// would, and attributing only the body would let anything hide one call deep.
/// Names that are not functions in this module are builtins - which is what the
/// caller is usually looking for.
pub fn reachable_calls(module: &Module, body: &Block) -> Vec<String> {
    reachable(module, body).calls
}

pub fn reachable_queries<'a>(module: &'a Module, body: &'a Block) -> Vec<&'a QueryExpr> {
    reachable(module, body).queries
}

/// Every query AND every structural component access a system can reach.
pub fn reachable_access<'a>(
    module: &'a Module,
    body: &'a Block,
) -> (Vec<&'a QueryExpr>, Vec<String>) {
    let found = reachable(module, body);
    (found.queries, found.structural)
}

/// Everything a body can reach: its queries, its structural component access,
/// and the functions and builtins it calls - its own and those of everything it
/// calls, transitively.
pub struct Reach<'a> {
    pub queries: Vec<&'a QueryExpr>,
    /// Components named by an `attach` / `detach` / `spawn` anywhere in reach.
    pub structural: Vec<String>,
    /// Every function and builtin name reachable from here.
    pub calls: Vec<String>,
}

/// ONE traversal answering all three, because they are found by the same walk
/// over the same call graph and three walks would be three chances to disagree
/// about which functions a system reaches. There were three, and they had
/// already drifted: the layerer asked only for queries, so `attach` was a write
/// to the checker and nothing to the scheduler.
///
/// Recursion terminates on the visited set; an unresolved callee (an `@extern`)
/// contributes nothing, which is correct - it cannot run a query.
pub fn reachable<'a>(module: &'a Module, body: &'a Block) -> Reach<'a> {
    let mut bodies: std::collections::HashMap<&str, &Block> = std::collections::HashMap::new();
    for item in &module.items {
        // A bodiless `@extern fn` has nothing to walk, and cannot run a query.
        // Modules are already flattened by the parser, so every function in the
        // program is one of these top-level items under its mangled name.
        if let ItemKind::Fn(f) = &item.kind {
            if let Some(body) = &f.body {
                bodies.insert(f.name.name.as_str(), body);
            }
        }
    }

    // Every impl method, by bare name - the receiver's type is not knowable
    // here, so a call to `start_for` follows every `start_for` there is.
    let methods = methods_by_name(module);

    let mut out = Reach {
        queries: Vec::new(),
        structural: Vec::new(),
        calls: Vec::new(),
    };
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut queue = vec![body];
    while let Some(b) = queue.pop() {
        let mut found = Collected::default();
        walk_block(b, &mut found);
        out.queries.append(&mut found.queries);
        out.structural.append(&mut found.attaches);
        for name in found.calls {
            if !seen.insert(name.clone()) {
                continue;
            }
            if let Some(next) = bodies.get(name.as_str()) {
                queue.push(next);
            }
            out.calls.push(name);
        }
        // Method bodies are walked exactly like function bodies; only the way a
        // name maps to a body differs. The `.` prefix keeps a method `step` from
        // being confused with a function `step` in the visited set - a bare name
        // would let one silently stand in for the other.
        for name in found.methods {
            let key = format!(".{name}");
            if !seen.insert(key) {
                continue;
            }
            if let Some(bodies) = methods.get(name.as_str()) {
                queue.extend(bodies.iter().copied());
            }
        }
    }
    out
}

fn walk_block<'a>(block: &'a Block, out: &mut Collected<'a>) {
    for stmt in &block.stmts {
        match stmt {
            Stmt::Let(l) => {
                if let Some(e) = &l.init {
                    walk_expr(e, out);
                }
            }
            Stmt::Defer(e) | Stmt::Expr(e) => walk_expr(e, out),
        }
    }
    if let Some(tail) = &block.tail {
        walk_expr(tail, out);
    }
}

fn walk_expr<'a>(e: &'a Expr, out: &mut Collected<'a>) {
    match &e.kind {
        ExprKind::Query(q) => {
            out.queries.push(q);
            if let Some(f) = &q.filter {
                walk_expr(f, out);
            }
        }
        ExprKind::Unary(_, a) | ExprKind::Cast(a, _) | ExprKind::Paren(a) => walk_expr(a, out),
        ExprKind::Binary(_, a, b) | ExprKind::Assign(_, a, b) => {
            walk_expr(a, out);
            walk_expr(b, out);
        }
        ExprKind::Pipe { value, func } => {
            walk_expr(value, out);
            walk_expr(func, out);
        }
        ExprKind::Call { callee, args, .. } => {
            if let Some(name) = callee_name(callee) {
                // Structural component access, which is not a query and so is
                // invisible to everything else in this file.
                //
                // `attach(e, C { .. })` and `detach(e, C)` name the entity
                // first; `spawn(C { .. }, ..)` is components all the way, since
                // it is the call that MAKES the entity.
                //
                // `spawn` reaches here as an ordinary call: the parser has no
                // `spawn` form, and the backend special-cases the NAME at the
                // call lowering. (`ExprKind::Spawn` exists in the AST and every
                // other walker handles it, so the arm below handles it too - but
                // nothing in the parser builds one today.)
                let skip = usize::from(name == "attach" || name == "detach");
                if skip == 1 || spawn_args(e).is_some() {
                    for arg in args.iter().skip(skip) {
                        if let Some(c) = structural_component(&arg.value) {
                            out.attaches.push(c);
                        }
                    }
                }
                out.calls.push(name);
            } else if let ExprKind::Field {
                field: crate::FieldAccess::Named(id),
                ..
            } = &callee.kind
            {
                // A METHOD. `callee_name` answers `None` for it because the name
                // alone does not identify a body, so it used to fall off the
                // graph entirely: a query written inside an impl was invisible
                // to Â§6.2, and a duration armed inside one was invisible to the
                // clock check. Recorded by name; see `Collected::methods`.
                out.methods.push(id.name.clone());
            }
            walk_expr(callee, out);
            for arg in args {
                walk_expr(&arg.value, out);
            }
        }
        ExprKind::Index { base, index } => {
            walk_expr(base, out);
            walk_expr(index, out);
        }
        ExprKind::Field { base, .. } => walk_expr(base, out),
        ExprKind::Range { start, end, .. } => {
            if let Some(s) = start {
                walk_expr(s, out);
            }
            if let Some(en) = end {
                walk_expr(en, out);
            }
        }
        ExprKind::Struct { fields, base, .. } => {
            for f in fields {
                if let Some(v) = &f.value {
                    walk_expr(v, out);
                }
            }
            if let Some(b) = base {
                walk_expr(b, out);
            }
        }
        ExprKind::Array(items) | ExprKind::Tuple(items) => {
            for it in items {
                walk_expr(it, out);
            }
        }
        ExprKind::ArrayRepeat { value, count } => {
            walk_expr(value, out);
            walk_expr(count, out);
        }
        ExprKind::If(ifx) => {
            walk_expr(&ifx.cond, out);
            walk_block(&ifx.then_branch, out);
            if let Some(e) = &ifx.else_branch {
                walk_expr(e, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            walk_expr(scrutinee, out);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    walk_expr(g, out);
                }
                walk_expr(&arm.body, out);
            }
        }
        ExprKind::For { iter, body, .. } => {
            walk_expr(iter, out);
            walk_block(body, out);
        }
        ExprKind::While { cond, body } => {
            walk_expr(cond, out);
            walk_block(body, out);
        }
        ExprKind::Loop(b) | ExprKind::Block(b) | ExprKind::Unsafe(b) => walk_block(b, out),
        ExprKind::Arena { body, .. } => walk_block(body, out),
        ExprKind::Closure { body, .. } => walk_expr(body, out),
        ExprKind::Spawn(args) => {
            // The components the new entity is born with are rows this system
            // creates, in columns other systems iterate. Its own AST node rather
            // than a call, so the `attach`/`detach` arm above never sees it.
            for arg in args {
                if let Some(c) = structural_component(&arg.value) {
                    out.attaches.push(c);
                }
                walk_expr(&arg.value, out);
            }
        }
        ExprKind::Despawn(e) | ExprKind::Region { value: e, .. } => walk_expr(e, out),
        ExprKind::Try(e) => walk_expr(e, out),
        ExprKind::Return(Some(e)) | ExprKind::Break(Some(e)) => walk_expr(e, out),
        ExprKind::Int(..)
        | ExprKind::Float(..)
        | ExprKind::Str(_)
        | ExprKind::Char(_)
        | ExprKind::Bool(_)
        | ExprKind::Path(_)
        | ExprKind::SelfExpr
        | ExprKind::Dot(_)
        | ExprKind::Return(None)
        | ExprKind::Break(None)
        | ExprKind::Continue
        | ExprKind::Error => {}
    }
}
