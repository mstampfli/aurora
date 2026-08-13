//! Abstract syntax tree for Aurora (grammar spec §3–§8).
//!
//! Nodes carry a [`Span`] for diagnostics. The tree is intentionally close to
//! the surface syntax; desugaring (pipes, struct-update, etc.) happens during
//! lowering to HIR, not here, so error messages can point at real source.
//!
//! **Place in the graph.** Sits on `span`, `lexer` and `abi`; every stage from `parser` up walks it.
//!
//! **Never.** Never type-checks, lowers or evaluates. It is the shape, not the meaning.

use aurora_lexer::{FloatTy, IntTy};
pub use aurora_span::Span;

mod builtins;
pub use builtins::{builtin_names, is_builtin, is_builtin_type};
mod captures;
pub use captures::{closure_captures, pattern_names};
mod constlen;
pub use constlen::{array_len, const_lengths, eval_const};
mod monomorphize;
pub use monomorphize::monomorphize;
pub mod visit;
pub use visit::{forwarded_values, Visitor};
mod schedule;
pub use schedule::{
    access_of_body, calls_of, direct_access, enum_carriers, job_of, methods_by_name,
    on_enter_states, owned_components, parallel_layers, parallel_layers_in, reachable,
    reachable_access, reachable_calls, reachable_queries, run_condition, spawn_args, stage_of,
    structural_component, Access, Collected, Conflict, Reach, WorldAccess, DEFAULT_STAGE,
    FIXED_STAGE,
};

// ---------------------------------------------------------------------------
// Shared leaves
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct Ident {
    pub name: String,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vis {
    Private,
    Pub,
}

/// A `::`-separated path; each segment may carry generic arguments
/// (`engine::load`, `rc<Texture>`, `Handle<Mesh>`).
#[derive(Clone, Debug, PartialEq)]
pub struct Path {
    pub segments: Vec<PathSeg>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PathSeg {
    pub ident: Ident,
    pub args: Vec<Type>,
}

impl Path {
    pub fn is_single(&self) -> bool {
        self.segments.len() == 1 && self.segments[0].args.is_empty()
    }

    /// The whole path as ONE name: `sim::Body`, not `Body`.
    ///
    /// THE FLATTENER MANGLES A DECLARATION TO `module::Name`, so the joined path
    /// IS the name the declaration carries afterwards. Reading only the last
    /// segment therefore turns two modules' same-named types into ONE type -
    /// which is the collision module flattening exists to prevent - or finds
    /// nothing at all and falls back to a default.
    ///
    /// Where that has already happened, because the list is the argument for
    /// this being a method rather than a rule each caller reimplements:
    ///
    ///   * `arena::Meshes` read as bare `Meshes` in `convert.rs`.
    ///   * a `query<&mut sim::Body>` binding read as bare `Body`.
    ///   * `after(sim::tick)` matched on `tick`, which would order a system
    ///     against a same-named system in some other module.
    ///   * a struct built from another module ("unknown struct `World`").
    ///   * and the one that did not fail loudly: `infer_cty` typed a call by its
    ///     last segment, so a closure returning a module's `f64` handed back the
    ///     bit pattern as an integer and `loop { break m::half(5.0) }` truncated
    ///     2.5 to 2. No diagnostic anywhere - the program ran and was wrong.
    ///
    /// This is the ONE implementation. Twenty-two hand-rolled copies of it were
    /// folded in here, and the reason they are worth folding rather than leaving
    /// alone is that every entry above is a copy that was written correctly and
    /// then found to have a sibling that was not.
    pub fn joined(&self) -> String {
        self.segments
            .iter()
            .map(|s| s.ident.name.as_str())
            .collect::<Vec<_>>()
            .join("::")
    }

    /// Split `E::Variant` - or `m::E::Variant` - into the ITEM's mangled name
    /// and the name hanging off it.
    ///
    /// Every segment but the last names the item, because that is how the
    /// flattener spells it; the last is a variant or an associated function and
    /// is not part of the item's name. `None` for a single-segment path, which
    /// names no item for anything to hang off.
    ///
    /// The sibling rule to [`Path::joined`], and it needs saying separately
    /// because reaching for `joined` here is exactly the mistake: it would fold
    /// the variant into the enum's name. Two passes wrote this out by hand and
    /// then disagreed about it.
    pub fn split_tail(&self) -> Option<(String, &str)> {
        let (last, rest) = self.segments.split_last()?;
        if rest.is_empty() {
            return None;
        }
        let head = rest
            .iter()
            .map(|s| s.ident.name.as_str())
            .collect::<Vec<_>>()
            .join("::");
        Some((head, last.ident.name.as_str()))
    }
}

// ---------------------------------------------------------------------------
// Attributes
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct Attr {
    pub name: Ident,
    pub args: Vec<AttrArg>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum AttrArg {
    /// `key = expr`
    Named(Ident, Expr),
    /// a bare expression, e.g. `0.01` in `@quantize(0.01)`
    Positional(Expr),
}

/// Attribute names that mark a function as a **GPU shader stage**.
///
/// Such a function is lowered to WGSL by `aurora-shader`; it is not CPU code,
/// and it may freely reference shader-only globals and intrinsics (`vec4`,
/// `texture`, bound uniforms). Both the native backend (which must not try to
/// compile it) and the front end (which must not report its intrinsics as
/// unknown names) key off this one list.
pub const SHADER_STAGE_ATTRS: &[&str] = &["vertex", "fragment", "compute"];

/// The shader-stage attribute on an item, if it carries one.
pub fn shader_stage_attr(attrs: &[Attr]) -> Option<&'static str> {
    attrs.iter().find_map(|a| {
        SHADER_STAGE_ATTRS
            .iter()
            .copied()
            .find(|s| *s == a.name.name)
    })
}

/// Is this item a GPU shader stage rather than CPU code?
pub fn is_shader_stage(attrs: &[Attr]) -> bool {
    shader_stage_attr(attrs).is_some()
}

/// Every attribute the compiler ACTS ON, and nothing else.
///
/// An attribute the compiler does not know used to check clean and then do
/// nothing at all - `@replicated`, `@aos`, `@predict`, `@rpc` and `@derive` are
/// all in `docs/02` describing a surface that was never built, and a program
/// written against them compiled to a program with none of that behaviour and
/// no diagnostic. `@totally_made_up` was equally silent, so a TYPO in a real
/// attribute was silent too: `@noreplicat` simply replicated the field.
///
/// This is the one list, and every entry is a name some pass reads:
///
/// | attribute | who reads it |
/// |---|---|
/// | `extern` | `aurora-codegen` (`has_attr`/`extern_symbol`): a bodiless fn linked from outside |
/// | `vertex`, `fragment`, `compute` | [`SHADER_STAGE_ATTRS`] - `aurora-shader` lowers the item to WGSL |
/// | `noreplicate` | `aurora-net`: a field the replicator must not send |
/// | `quantize` | `aurora-net`: the step a replicated field is quantized to |
/// | `tick`, `frame`, `anyclock` | [`CLOCK_ATTRS`] - `aurora-check`'s clock colouring |
/// | `places` | `aurora-check`'s `owns`: an AUTHORISED write to a component this fn does not own |
/// | `sim`, `frame` | `aurora-check`'s `layers`: WHICH LAYER a component belongs to. On a component `@frame` means "no rule may read this"; on a function it is the CLOCK attribute above, and the two checks each skip the other's item kind |
///
/// Adding an attribute means adding a consumer AND a row here; the point is that
/// a name with no consumer cannot look supported.
pub const KNOWN_ATTRS: &[&str] = &[
    "extern",
    "vertex",
    "fragment",
    "compute",
    "noreplicate",
    "quantize",
    "tick",
    "frame",
    "anyclock",
    "harness",
    "places",
    "sim",
];

/// Which clock a function DECLARES it runs on.
///
/// A system says so already (`stage(FixedUpdate)` is the tick, anything else is
/// the frame) and a plain `fn` inherits nothing, so these are how a function
/// says it for itself:
///
/// | attribute | meaning | what it costs to be wrong |
/// |---|---|---|
/// | `@tick` | reachable ONLY from fixed systems | calling it from a frame is an error, even if it is pure |
/// | `@frame` | reachable ONLY from frame code | calling it from a fixed system is an error |
/// | `@anyclock` | reached from both ON PURPOSE, and idempotent | nothing - it silences the dual-clock error for this one function |
/// | `@harness` | on a `fn main`: this entry is a TEST HARNESS, not one of the program's clocks | it colours nothing, so the rule sees only the real entries |
///
/// `@harness` exists because a check that applies a stimulus directly - "take 40
/// damage, now assert the flask" - is testing a rule in isolation, which is what
/// a unit check IS, and it usually drives `frame::step` as well. That makes it
/// dual-clock by construction while the GAME's own path stays single-clock.
/// Marking the FUNCTIONS `@anyclock` would be a lie and would silence them in
/// the game too, so the declaration goes on the entry point instead. Its
/// population is visible debt: one grep says how many harnesses there are.
///
/// `@tick`/`@frame` are DECLARATIONS and are checked against the call graph, so
/// they catch what inference cannot: a pure helper that must not be called from
/// a frame has nothing about its body to give it away, and only the author knows.
/// `@anyclock` is the opt-out, and its population is visible debt - one grep
/// says how much of a program has been argued out of the rule rather than fixed.
pub const CLOCK_ATTRS: &[&str] = &["tick", "frame", "anyclock", "harness"];

/// The clock attribute on an item, if it carries one.
pub fn clock_attr(attrs: &[Attr]) -> Option<&'static str> {
    attrs
        .iter()
        .find_map(|a| CLOCK_ATTRS.iter().copied().find(|s| *s == a.name.name))
}

/// Does the compiler act on `@name`?
pub fn is_known_attr(name: &str) -> bool {
    KNOWN_ATTRS.contains(&name)
}

/// Does this item declare an EXTERNAL symbol - a signature with no body, linked
/// from outside?
///
/// The one place that fact is named. `@extern fn ffi_keep(t: #perm Thing)` is a
/// complete top-level declaration precisely because it has no body; every rule
/// that says "a function must have a body" has to know about it, and the parser
/// learning it the hard way is what this exists to prevent.
pub fn is_extern(attrs: &[Attr]) -> bool {
    attrs.iter().any(|a| a.name.name == "extern")
}

// ---------------------------------------------------------------------------
// Module & items
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct Module {
    pub items: Vec<Item>,
    /// Every reference a module makes to ANOTHER module, as `(from, to, span)`.
    ///
    /// Collected while flattening, because that is the one pass that already knows which module
    /// each item came from - afterwards the names are mangled and the boundary is gone. A driver
    /// with a manifest can then refuse a use that was never declared as a dependency: without it
    /// the declared dependency graph is a drawing, since flattening puts every module in one
    /// scope and the checker sees no boundary at all.
    pub cross_refs: Vec<(String, String, Span)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    pub attrs: Vec<Attr>,
    pub vis: Vis,
    pub kind: ItemKind,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ItemKind {
    Use(UseDecl),
    Mod(Ident, Option<Vec<Item>>),
    Fn(FnDecl),
    Struct(StructDecl),
    Enum(EnumDecl),
    Component(StructDecl),
    System(SystemDecl),
    Trait(TraitDecl),
    Impl(ImplDecl),
    Pipeline(PipelineDecl),
    Const(ConstDecl),
    Comptime(Block),
    /// `arena Physics : #level` - a named subsystem arena.
    ///
    /// Unlike the lexical form, this one has to outlive any single block, so it
    /// gets a REGION of its own whose reset follows its parent's: resetting
    /// `#level` takes Physics with it, and a subsystem gets its own bump space
    /// without anyone having to remember to reclaim it.
    Arena(ArenaDecl),
    /// Recovery placeholder for an item that failed to parse.
    Error,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ArenaDecl {
    pub name: Ident,
    /// The built-in region it is reset with.
    pub parent: RegionKind,
}

#[derive(Clone, Debug, PartialEq)]
pub struct UseDecl {
    pub path: Path,
    pub kind: UseKind,
}

#[derive(Clone, Debug, PartialEq)]
pub enum UseKind {
    /// `use a::b;` or `use a::b as c;`
    Single(Option<Ident>),
    /// `use a::{x, y, z}`
    Group(Vec<Ident>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct FnDecl {
    pub name: Ident,
    pub generics: Vec<GenericParam>,
    pub params: Vec<Param>,
    pub ret: Option<Type>,
    pub where_clause: Vec<WherePred>,
    /// `None` for a trait method signature with no default body.
    pub body: Option<Block>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Param {
    /// `self`, `&self`, `&mut self`
    SelfParam { by_ref: bool, mutable: bool },
    Normal {
        mutable: bool,
        name: Ident,
        ty: Type,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct GenericParam {
    pub name: Ident,
    pub bounds: Vec<Path>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct WherePred {
    pub name: Ident,
    pub bounds: Vec<Path>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StructDecl {
    pub name: Ident,
    pub generics: Vec<GenericParam>,
    pub body: StructBody,
    /// `component Body requires Shown` - components an entity carrying THIS one
    /// must also carry, checked where entities are made.
    ///
    /// Empty for a plain `struct`, and empty there because the PARSER refuses the
    /// clause on one rather than because nobody writes it: a field whose
    /// emptiness rests on convention is a field that fills up.
    pub requires: Vec<Path>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum StructBody {
    Named(Vec<Field>),
    Tuple(Vec<Type>),
    Unit,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    pub attrs: Vec<Attr>,
    pub vis: Vis,
    pub name: Ident,
    pub ty: Type,
    pub default: Option<Expr>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EnumDecl {
    pub name: Ident,
    pub generics: Vec<GenericParam>,
    pub variants: Vec<Variant>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Variant {
    pub name: Ident,
    pub data: VariantData,
    pub discriminant: Option<Expr>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum VariantData {
    Unit,
    Tuple(Vec<Type>),
    Struct(Vec<Field>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct SystemDecl {
    pub name: Ident,
    pub params: Vec<SysParam>,
    pub schedule: Vec<SysSched>,
    pub body: Block,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SysParam {
    pub name: Ident,
    pub ty: Type,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SysSched {
    After(Vec<Path>),
    Before(Vec<Path>),
    Stage(Ident),
    /// `run_if(cond)` - a zero-argument `bool` function, re-read every time the
    /// system would be dispatched.
    ///
    /// Ordering used to depend on other systems and on nothing else, so a pause,
    /// a menu or a boss phase that disables a stage had to be an `if` at the top
    /// of every body - a branch on global state inside a system rather than a
    /// property of the schedule.
    RunIf(Path),
    /// `job(name)` - which JOB this system implements.
    ///
    /// One implementation per job is the rule the whole design rests on, and
    /// nothing could count them: "how many things move an entity" was answered by
    /// reading the tree, which is how a codebase ends up with a player mover and
    /// an enemy mover that agreed when written and drifted afterwards. The census
    /// this feeds prints the count every build, so the drift is visible on day one
    /// rather than after a playthrough.
    ///
    /// A NAME, not a path: a job is a role the program names for itself
    /// (`job(move)`, `job(draw)`), not an item that has to exist somewhere.
    Job(Ident),
    /// `owns(C)` - this system is the ONLY writer of component `C`.
    ///
    /// "Who writes this component" stops being a question you answer by reading
    /// the tree. Ordering and race-freedom (Â§6.2) already say two writers must
    /// not race; this says something stronger and simpler - there is one writer,
    /// named, and everybody else reads.
    ///
    /// The rule it makes structural: a component the SIMULATION owns cannot be
    /// written from a frame. Before this, that was inferred - "does a fixed
    /// system write it, and does this frame-only function accumulate into it" -
    /// through an idempotence heuristic that could not see a read-modify-write
    /// split across a getter and a setter. A declaration has no such blind spot:
    /// the write is either the owner's or it is refused.
    Owns(Path),
    /// `on_enter(Phase::Active)` - run this system for an entity on the tick its
    /// state ENTERS the named variant, and not on the ticks it stays there.
    ///
    /// It exists to keep identity out of effect bodies. Without it, the first
    /// line of every effect system is `if act.current == Roll`, which is a
    /// system asking WHO it is running for - the exact shape a job's second
    /// implementation grows out of. With it, the kind lives in the declaration
    /// where a lint can see it, and the body only ever knows its own phase.
    ///
    /// The path names an ENUM VARIANT, so it is mangled per module like
    /// `Owns(Path)` and unlike `Job(Ident)`: a variant is a type's, and a type
    /// belongs to the module that declared it.
    OnEnter(Path),
}

#[derive(Clone, Debug, PartialEq)]
pub struct TraitDecl {
    pub name: Ident,
    pub generics: Vec<GenericParam>,
    pub supertraits: Vec<Path>,
    pub items: Vec<AssocItem>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ImplDecl {
    pub generics: Vec<GenericParam>,
    pub trait_: Option<Path>,
    pub self_ty: Type,
    pub where_clause: Vec<WherePred>,
    pub items: Vec<AssocItem>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum AssocKind {
    Fn(FnDecl),
    Const(ConstDecl),
}

/// An item inside an `impl`, carrying everything a top-level [`Item`] does.
///
/// It did not: the parser read attributes and visibility off an associated item
/// and dropped both on the floor (`let _attrs = self.parse_attrs()`), so `@extern
/// fn`, `@vertex fn` and `@noreplicate` inside an `impl` were accepted and had no
/// effect - and the unknown-attribute check could not report the typo either,
/// because nothing ever reached it. That is exactly the silence [`KNOWN_ATTRS`]
/// exists to end, so this mirrors `Item` field for field rather than inventing a
/// smaller shape that would have to grow the same fields later.
#[derive(Clone, Debug, PartialEq)]
pub struct AssocItem {
    pub attrs: Vec<Attr>,
    pub vis: Vis,
    pub kind: AssocKind,
    pub span: Span,
}

impl AssocItem {
    /// The `fn` this item is, if it is one.
    pub fn as_fn(&self) -> Option<&FnDecl> {
        match &self.kind {
            AssocKind::Fn(f) => Some(f),
            AssocKind::Const(_) => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PipelineDecl {
    pub name: Ident,
    pub fields: Vec<PipelineField>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PipelineField {
    pub key: Ident,
    pub value: Expr,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConstDecl {
    pub name: Ident,
    pub ty: Option<Type>,
    pub value: Expr,
}

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct Type {
    pub kind: TypeKind,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TypeKind {
    /// `Vec3`, `engine::Mesh`, `rc<Texture>`, `Option<T>`
    Path(Path),
    /// `~T`
    Owned(Box<Type>),
    /// `&T` / `&mut T`
    Ref {
        mutable: bool,
        inner: Box<Type>,
    },
    /// `[T]` (slice) or `[T; N]` (array)
    Array {
        elem: Box<Type>,
        len: Option<Box<Expr>>,
    },
    Tuple(Vec<Type>),
    /// `dyn Trait`
    Dyn(Path),
    /// `fn(A, B) -> C`
    Fn {
        params: Vec<Type>,
        ret: Box<Type>,
    },
    /// A region-annotated type — `#frame T` / `#level T` / `#perm T` — used on
    /// function parameters and returns to declare a region contract at a
    /// boundary (trait signatures, `@extern`), where the body can't be inferred.
    /// The region is checking-only; the value's representation is `inner`'s.
    Region(RegionKind, Box<Type>),
    /// `_`
    Infer,
    Error,
}

// ---------------------------------------------------------------------------
// Statements & blocks
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    /// Trailing expression with no `;` — the block's value.
    pub tail: Option<Box<Expr>>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    Let(LetStmt),
    Defer(Expr),
    /// An expression used as a statement (terminated by `;` or a block form).
    Expr(Expr),
}

#[derive(Clone, Debug, PartialEq)]
pub struct LetStmt {
    pub mutable: bool,
    pub pat: Pat,
    pub ty: Option<Type>,
    pub init: Option<Expr>,
}

// ---------------------------------------------------------------------------
// Expressions
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExprKind {
    Int(u128, Option<IntTy>),
    Float(f64, Option<FloatTy>),
    Str(String),
    Char(char),
    Bool(bool),
    /// A name path, possibly with turbofish args on segments.
    Path(Path),
    /// `self`
    SelfExpr,
    /// `.variant` shorthand (enum/option/pipeline-field sugar, e.g. `.less`)
    Dot(Ident),

    Unary(UnOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    /// `lhs = rhs` (op = None) or compound `lhs += rhs` (op = Some).
    Assign(Option<BinOp>, Box<Expr>, Box<Expr>),
    Cast(Box<Expr>, Type),

    Call {
        callee: Box<Expr>,
        type_args: Vec<Type>,
        args: Vec<Arg>,
    },
    Index {
        base: Box<Expr>,
        index: Box<Expr>,
    },
    Field {
        base: Box<Expr>,
        field: FieldAccess,
    },

    Range {
        start: Option<Box<Expr>>,
        end: Option<Box<Expr>>,
        inclusive: bool,
    },
    /// `x |> f(a)`  (kept explicit; desugared during lowering)
    Pipe {
        value: Box<Expr>,
        func: Box<Expr>,
    },

    Struct {
        path: Path,
        fields: Vec<FieldInit>,
        base: Option<Box<Expr>>,
    },
    Array(Vec<Expr>),
    ArrayRepeat {
        value: Box<Expr>,
        count: Box<Expr>,
    },
    Tuple(Vec<Expr>),
    Paren(Box<Expr>),

    If(IfExpr),
    Match {
        scrutinee: Box<Expr>,
        arms: Vec<MatchArm>,
    },
    For {
        pat: Pat,
        iter: Box<Expr>,
        body: Block,
    },
    While {
        cond: Box<Expr>,
        body: Block,
    },
    Loop(Block),
    Block(Block),
    Unsafe(Block),
    Closure {
        params: Vec<Param>,
        body: Box<Expr>,
    },

    Query(QueryExpr),
    Spawn(Vec<Arg>),
    Despawn(Box<Expr>),
    /// `#frame e`, `#level e`, `#perm e`
    Region {
        region: RegionKind,
        value: Box<Expr>,
    },
    /// `arena tmp { .. }` - a lexical arena.
    ///
    /// The name is in scope for `#tmp e` inside the body, and the arena's space
    /// is given back at the closing brace. Built on a mark/release pair rather
    /// than a region per entry, so a block inside a loop costs two integers per
    /// iteration instead of a new region.
    Arena {
        name: Ident,
        /// The built-in region it is carved out of; `#frame` when unwritten.
        parent: RegionKind,
        body: Block,
    },

    Return(Option<Box<Expr>>),
    Break(Option<Box<Expr>>),
    Continue,
    /// `expr?` — error propagation: yields the success payload, or early-returns
    /// the error variant from the enclosing function.
    Try(Box<Expr>),

    Error,
}

#[derive(Clone, Debug, PartialEq)]
pub enum FieldAccess {
    Named(Ident),
    /// `.0`, `.1` tuple access
    Index(u32),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Arg {
    pub name: Option<Ident>,
    pub value: Expr,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FieldInit {
    pub name: Ident,
    /// `None` => shorthand `{ x }` meaning `{ x: x }`.
    pub value: Option<Expr>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct IfExpr {
    pub cond: Box<Expr>,
    pub then_branch: Block,
    pub else_branch: Option<Box<Expr>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MatchArm {
    pub pat: Pat,
    pub guard: Option<Expr>,
    pub body: Expr,
}

#[derive(Clone, Debug, PartialEq)]
pub struct QueryExpr {
    pub terms: Vec<QTerm>,
    pub filter: Option<Box<Expr>>,
    /// `query<&Vitals> of who` - ONE entity, resolved by row lookup.
    ///
    /// Not a filter. A filter narrows what the loop ACTS on after the match set
    /// is built, so it still costs a pass over the column; this narrows what is
    /// LOOKED AT, to a single O(1) row. The distinction is the whole point: the
    /// accessor shape a game writes dozens of times - "the component of this
    /// entity" - was paying for a walk it never needed.
    pub key: Option<Box<Expr>>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum QTerm {
    Read(Path),
    Write(Path),
    Entity,
    OptRead(Path),
    OptWrite(Path),
    /// `!T` — filter: must NOT have
    Without(Path),
    /// `+T` — filter: must have (no binding)
    With(Path),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegionKind {
    Frame,
    Level,
    Perm,
    /// A named arena: `arena tmp { .. }` inside a block, or
    /// `arena Physics : #level` at item level.
    ///
    /// Deliberately not `Copy`. A named region is a NAME, resolved against the
    /// arenas in scope, where the three built-in ones are constants - and its
    /// place in the outlives lattice is its parent's, so nothing can rank it
    /// without knowing what it hangs off.
    Named(String),
}

impl RegionKind {
    /// The name an error message should use.
    pub fn label(&self) -> String {
        match self {
            RegionKind::Frame => "#frame".into(),
            RegionKind::Level => "#level".into(),
            RegionKind::Perm => "#perm".into(),
            RegionKind::Named(n) => format!("#{n}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
    Deref,
    RefShared,
    RefMut,
    Own,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Eq,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
    And,
    Or,
}

// ---------------------------------------------------------------------------
// Patterns
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct Pat {
    pub kind: PatKind,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum PatKind {
    Wild,
    Lit(Box<Expr>),
    /// `name` or `name @ subpat`
    Binding {
        name: Ident,
        sub: Option<Box<Pat>>,
    },
    /// A path to a unit variant / constant.
    Path(Path),
    TupleStruct {
        path: Path,
        elems: Vec<Pat>,
    },
    Struct {
        path: Path,
        fields: Vec<FieldPat>,
        rest: bool,
    },
    Tuple(Vec<Pat>),
    /// `..`
    Rest,
    Error,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FieldPat {
    pub name: Ident,
    /// `None` => shorthand `{ x }`.
    pub pat: Option<Pat>,
}
