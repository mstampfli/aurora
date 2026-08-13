//! Native code generation via Cranelift — the **compiled** execution path.
//!
//! Aurora is a compiled language: this lowers programs to real machine code and
//! runs them, with no interpreter. It compiles:
//!
//! * scalar functions (`i*`/`u*`/`bool`/`f32`/`f64`) with arithmetic, comparisons,
//!   `&&`/`||`, numeric `as` casts, `if` (value + early-return), `while`/`for`,
//!   assignment, recursion, calls, and native math intrinsics;
//! * **aggregates** — structs, tuples, and fixed arrays — as stack-allocated
//!   memory, with field/index access, mutation, destructuring, and array
//!   iteration;
//! * native `print`/`println` via linked host functions.
//!
//! Values are either *scalars* (in registers) or *aggregates* (a pointer to a
//! stack slot). Aggregate fields/elements occupy 8-byte slots. Constructs still
//! ahead (closures, enums, ECS) cause the function to be stubbed; the tree-
//! walking interpreter covers those until their codegen lands.
//!
//! **Place in the graph.** Sits on `ast`, `abi`, `parser`, `std`, `gfx`, `runtime`; driven by `aurorac`.
//!
//! **Never.** Never reports a type error - by the time it runs, the program is already known to be well typed.

use std::collections::{HashMap, HashSet};

use aurora_ast::{
    BinOp, Block, Expr, ExprKind, FieldAccess, ItemKind, Module as AstModule, Pat, PatKind, Stmt,
    StructBody, TypeKind, UnOp,
};
use aurora_lexer::FloatTy;

use cranelift::codegen;
use cranelift::prelude::*;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{DataDescription, FuncId, Linkage, Module};
use cranelift_object::{ObjectBuilder, ObjectModule};

const SLOT: u32 = 8; // bytes per aggregate field/element

// Host functions live in the `aurora-runtime` crate as real C-ABI symbols, so
// the same code backs both the JIT (addresses registered below) and AOT
// executables (the emitted object's `aurora_*` imports resolve against it).
// Each is named by `aurora-abi`'s table and reached as `aurora_runtime::<sym>`.

/// A compiled value's type. Scalars live in registers; aggregates are pointers
/// to stack memory (each field/element an 8-byte slot of scalars only).
#[derive(Clone, PartialEq, Debug)]
enum Cty {
    I64,
    /// A `bool`. Machine-identical to [`Cty::I64`] (0 or 1 in a 64-bit slot) and
    /// deliberately a SEPARATE type anyway: without it the backend's type
    /// lattice cannot represent "this is a bool", and every decision that turns
    /// on it has to guess. That is why `println(1 == 1)` printed `1` in a
    /// compiled program and `true` in every other tool - the print lowering had
    /// nothing to branch on. Treat it as an integer everywhere arithmetic and
    /// comparison are concerned (see [`Cty::is_int`]); branch on it only where
    /// a bool *renders* differently.
    Bool,
    /// A `char`: one Unicode scalar value, held in a 64-bit integer slot. Same
    /// reason as [`Cty::Bool`] - it compares like an integer and RENDERS like a
    /// character, and without the type in the lattice the backend could not
    /// compile the keyword at all.
    Char,
    F32,
    F64,
    /// A string value: a 16-byte `[data_ptr, len]` aggregate.
    Str,
    /// A trait object `dyn Trait`: a 16-byte `[data_ptr, type_id]` fat pointer.
    /// Method calls dispatch dynamically on `type_id`.
    Dyn(String),
    Struct(String),
    Enum(String),
    Tuple(Vec<Cty>),
    Array(Box<Cty>, usize),
    /// A closure value (a `[fn_ptr, env_ptr]` pointer pair): its parameter types
    /// and return type. Args/captures cross the call as raw 64-bit slots and are
    /// reinterpreted to/from `f64` at the boundary (see the closure ABI in codegen).
    Fn(Vec<Cty>, Box<Cty>),
}

impl Cty {
    fn is_scalar(&self) -> bool {
        matches!(self, Cty::I64 | Cty::Bool | Cty::Char | Cty::F32 | Cty::F64)
    }
    /// Held in an integer register: `i64`, `bool` and `char`. Anything that
    /// asks "is this integer-shaped" asks THIS rather than `== Cty::I64`, so
    /// adding a variant to the lattice cannot silently turn an integer path off.
    fn is_int(&self) -> bool {
        matches!(self, Cty::I64 | Cty::Bool | Cty::Char)
    }
    /// The cranelift type used to hold this value (aggregates are pointers).
    fn clif(&self, ptr: Type) -> Type {
        match self {
            Cty::I64 | Cty::Bool | Cty::Char => types::I64,
            Cty::F32 => types::F32,
            Cty::F64 => types::F64,
            _ => ptr,
        }
    }
}

/// An enum's memory layout: a tag (slot 0) + payload slots. Each variant's
/// fields occupy slots `1..`. `slots` = 1 + max variant arity.
struct EnumLayout {
    variants: Vec<EnumVariant>,
    slots: usize,
}
#[derive(Clone)]
struct EnumVariant {
    name: String,
    /// (optional field name for struct variants, type) in slot order.
    fields: Vec<(Option<String>, Cty)>,
}

/// A closure's typed signature for the bitcasting ABI: the `Cty` of each
/// parameter and captured variable (in order), and the return `Cty`.
#[derive(Clone)]
struct ClosureSig {
    params: Vec<Cty>,
    captures: Vec<Cty>,
}

/// Result of translating an expression: a typed value, or a diverging path.
enum Term {
    Val(Value, Cty),
    Diverged,
}

#[derive(Clone)]
struct FnInfo {
    id: FuncId,
    /// Codegen types of the (non-self for methods are included) parameters.
    params: Vec<Cty>,
    ret: Cty,
    /// True if the return is an aggregate, passed via a leading sret pointer.
    sret: bool,
}

/// Whether a type is an aggregate (passed/returned by pointer + sret).
fn is_aggregate(c: &Cty) -> bool {
    !c.is_scalar()
}

/// Is this written as a reference - `&T`, `&mut T` - possibly under a region
/// annotation? A reference parameter shares the caller's storage on purpose.
fn is_reference_ty(k: &TypeKind) -> bool {
    match k {
        TypeKind::Ref { .. } => true,
        TypeKind::Region(_, inner) => is_reference_ty(&inner.kind),
        _ => false,
    }
}

/// Does evaluating this expression produce storage that nothing else can name?
///
/// Aggregates are held by pointer, so `let b = a` would otherwise make `b` an
/// alias of `a` and every later write to one show up in the other. Value
/// semantics say it must be a copy - but only when the right-hand side names
/// storage someone else can still reach. A freshly built temporary (a literal,
/// a constructor, a call's sret buffer, a string concat's output pair) is owned
/// by that expression site alone, so binding it directly is both correct and
/// free. Anything not on the fresh list is treated as a place and copied: the
/// conservative direction costs at most one copy, while guessing "fresh" wrong
/// silently aliases.
fn produces_fresh_storage(k: &ExprKind) -> bool {
    match k {
        ExprKind::Struct { .. }
        | ExprKind::Array(_)
        | ExprKind::ArrayRepeat { .. }
        | ExprKind::Tuple(_)
        | ExprKind::Str(_)
        | ExprKind::Call { .. }
        | ExprKind::Binary(..)
        | ExprKind::Spawn(_)
        | ExprKind::Query(_) => true,
        // `&x` / `&mut x` mean "share x" - copying would defeat the point.
        // `*p`, `~x` and arithmetic negation do not, so they fall through.
        ExprKind::Unary(UnOp::RefShared | UnOp::RefMut, _) => true,
        ExprKind::Paren(inner) => produces_fresh_storage(&inner.kind),
        ExprKind::Region { value, .. } => produces_fresh_storage(&value.kind),
        // A path, field, index, `self`, or any branching expression whose arms
        // may yield a place (`if c { a } else { b }`) can hand back storage that
        // is still reachable under another name.
        _ => false,
    }
}

/// Reinterpret an 8-byte value as another 8-byte type (via a stack slot, so it
/// doesn't depend on the exact `bitcast` API). Used by the closure ABI to move
/// `f64` payloads through `i64` argument/capture/return slots without changing
/// their bits.
fn reinterpret(b: &mut FunctionBuilder, v: Value, to: Type) -> Value {
    let slot = b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 3));
    b.ins().stack_store(v, slot, 0);
    b.ins().stack_load(to, slot, 0)
}

/// `f64`/`f32` → its raw bits in an `i64` slot for the closure ABI; other
/// scalars/pointers pass unchanged (they already occupy an i64-sized slot). For
/// `f32` the low 4 bytes carry the value and the high bytes are unused.
fn to_i64_bits(b: &mut FunctionBuilder, v: Value, cty: &Cty) -> Value {
    if matches!(cty, Cty::F32 | Cty::F64) {
        reinterpret(b, v, types::I64)
    } else {
        v
    }
}

/// Raw `i64` bits → `f64`/`f32` (or unchanged for other scalars/pointers).
fn from_i64_bits(b: &mut FunctionBuilder, raw: Value, cty: &Cty) -> Value {
    match cty {
        Cty::F64 => reinterpret(b, raw, types::F64),
        Cty::F32 => reinterpret(b, raw, types::F32),
        _ => raw,
    }
}

/// Infer the type of an unannotated closure parameter `name` from how the body
/// uses it: in `name <op> other` the parameter shares `other`'s (known) scalar
/// type; passed as a function argument it takes that parameter's type. `scope`
/// holds the closure's captures/outer variables (not the parameter itself).
/// Returns `None` when the use doesn't pin it (caller defaults to `i64`).
fn infer_param_cty(name: &str, e: &Expr, scope: &HashMap<String, Cty>, env: &Env) -> Option<Cty> {
    let is_p = |x: &Expr| matches!(&x.kind, ExprKind::Path(p) if p.segments.len() == 1 && p.segments[0].ident.name == name);
    match &e.kind {
        ExprKind::Binary(_, a, c) => {
            if is_p(a) {
                if let Some(t) = infer_cty(c, scope, env) {
                    if t.is_scalar() {
                        return Some(t);
                    }
                }
            }
            if is_p(c) {
                if let Some(t) = infer_cty(a, scope, env) {
                    if t.is_scalar() {
                        return Some(t);
                    }
                }
            }
            infer_param_cty(name, a, scope, env).or_else(|| infer_param_cty(name, c, scope, env))
        }
        ExprKind::Call { callee, args, .. } => {
            if let ExprKind::Path(p) = &callee.kind {
                // `Path::joined` and not the first segment: module flattening
                // mangles a module's function into the SINGLE name `m::half`,
                // so a lookup that reads one segment of a qualified path can
                // never find it. A single-segment path joins to itself, so this
                // is the same answer for a plain name and an answer at all for
                // a qualified one.
                if let Some(info) = env.fns.get(&p.joined()) {
                    for (i, a) in args.iter().enumerate() {
                        if is_p(&a.value) {
                            if let Some(t) = info.params.get(i) {
                                if t.is_scalar() {
                                    return Some(t.clone());
                                }
                            }
                        }
                    }
                }
            }
            args.iter()
                .find_map(|a| infer_param_cty(name, &a.value, scope, env))
        }
        ExprKind::Paren(x)
        | ExprKind::Unary(_, x)
        | ExprKind::Cast(x, _)
        | ExprKind::Field { base: x, .. }
        | ExprKind::Try(x)
        | ExprKind::Region { value: x, .. }
        | ExprKind::Despawn(x) => infer_param_cty(name, x, scope, env),
        ExprKind::Assign(_, a, c)
        | ExprKind::Index { base: a, index: c }
        | ExprKind::Pipe { value: a, func: c } => {
            infer_param_cty(name, a, scope, env).or_else(|| infer_param_cty(name, c, scope, env))
        }
        ExprKind::If(ifx) => infer_param_cty(name, &ifx.cond, scope, env)
            .or_else(|| {
                ifx.then_branch
                    .tail
                    .as_ref()
                    .and_then(|t| infer_param_cty(name, t, scope, env))
            })
            .or_else(|| {
                ifx.else_branch
                    .as_ref()
                    .and_then(|e| infer_param_cty(name, e, scope, env))
            }),
        ExprKind::Block(blk) | ExprKind::Unsafe(blk) | ExprKind::Loop(blk) => blk
            .stmts
            .iter()
            .find_map(|s| match s {
                Stmt::Expr(e) | Stmt::Defer(e) => infer_param_cty(name, e, scope, env),
                Stmt::Let(l) => l
                    .init
                    .as_ref()
                    .and_then(|e| infer_param_cty(name, e, scope, env)),
            })
            .or_else(|| {
                blk.tail
                    .as_ref()
                    .and_then(|t| infer_param_cty(name, t, scope, env))
            }),
        ExprKind::Match { scrutinee, arms } => infer_param_cty(name, scrutinee, scope, env)
            .or_else(|| {
                arms.iter()
                    .find_map(|a| infer_param_cty(name, &a.body, scope, env))
            }),
        _ => None,
    }
}

/// Best-effort inference of an expression's `Cty` from a name→`Cty` scope, used
/// to learn a closure's return type at its construction site. Returns `None`
/// when uncertain — the caller then falls back to the plain all-i64 closure path.
fn infer_cty(e: &Expr, scope: &HashMap<String, Cty>, env: &Env) -> Option<Cty> {
    use aurora_ast::BinOp;
    match &e.kind {
        ExprKind::Int(..) => Some(Cty::I64),
        ExprKind::Bool(_) => Some(Cty::Bool),
        ExprKind::Float(..) => Some(Cty::F64),
        ExprKind::Str(_) => Some(Cty::Str),
        ExprKind::Paren(x) => infer_cty(x, scope, env),
        ExprKind::Cast(_, ty) => Some(ty_to_cty(&ty.kind)),
        ExprKind::Path(p) if p.segments.len() == 1 => scope.get(&p.segments[0].ident.name).cloned(),
        ExprKind::Unary(_, x) => infer_cty(x, scope, env),
        ExprKind::Binary(op, a, c) => match op {
            BinOp::Eq
            | BinOp::Ne
            | BinOp::Lt
            | BinOp::Le
            | BinOp::Gt
            | BinOp::Ge
            | BinOp::And
            | BinOp::Or => Some(Cty::Bool),
            _ => match (infer_cty(a, scope, env), infer_cty(c, scope, env)) {
                (Some(Cty::F64), _) | (_, Some(Cty::F64)) => Some(Cty::F64),
                (Some(Cty::F32), _) | (_, Some(Cty::F32)) => Some(Cty::F32),
                (Some(Cty::I64), Some(Cty::I64)) => Some(Cty::I64),
                _ => None,
            },
        },
        ExprKind::Call { callee, .. } => {
            if let ExprKind::Path(p) = &callee.kind {
                // THE WHOLE PATH, joined the way the call itself resolves it.
                //
                // This read the LAST segment, which finds a plain `half()` and
                // never `m::half()` - module flattening mangles that into one
                // name. The miss was silent and it was not a missing answer, it
                // was a WRONG one: both callers fall back to `i64`, so a
                // closure returning a module's `f64` handed back its bit
                // pattern as an integer, and `loop { break m::half(5.0) }`
                // truncated 2.5 to 2. Neither is an error anywhere.
                if let Some(info) = env.fns.get(&p.joined()) {
                    return Some(info.ret.clone());
                }
            }
            None
        }
        ExprKind::Field {
            base,
            field: FieldAccess::Named(f),
        } => {
            if let Cty::Struct(sname) = infer_cty(base, scope, env)? {
                let fields = env.structs.get(&sname)?;
                return fields
                    .iter()
                    .find(|(n, _)| n == &f.name)
                    .map(|(_, c)| c.clone());
            }
            None
        }
        ExprKind::If(ifx) => ifx
            .then_branch
            .tail
            .as_ref()
            .and_then(|t| infer_cty(t, scope, env)),
        ExprKind::Block(blk) | ExprKind::Unsafe(blk) => {
            blk.tail.as_ref().and_then(|t| infer_cty(t, scope, env))
        }
        _ => None,
    }
}

struct Env {
    fns: HashMap<String, FnInfo>,
    hosts: HashMap<&'static str, FuncId>,
    /// Struct name -> ordered (field, type).
    structs: HashMap<String, Vec<(String, Cty)>>,
    /// Struct name -> field name -> the declaration's DEFAULT initializer.
    ///
    /// A declared default is the reason typeck does not raise E0302 for the
    /// field being absent from a literal. Until this existed the backend had no
    /// way to know that, so it filled the field with a zero and the default was
    /// a comment: `hp: i64 = 100` produced 0. Read here, evaluated at the
    /// construction site, once per unwritten field.
    struct_defaults: HashMap<String, HashMap<String, Expr>>,
    /// Enum name -> layout.
    enums: HashMap<String, EnumLayout>,
    /// `(component, field)` -> the `on_enter` states written through it, as
    /// `(state key, variant tag)`.
    ///
    /// Only fields some system actually declares an `on_enter` for are in here,
    /// so a program that declares none emits not one extra instruction. Built
    /// from `aurora_ast::enum_carriers` and `aurora_ast::on_enter_states`, the
    /// same two answers the check uses, so the fields instrumented here are
    /// exactly the fields it validated.
    watched: HashMap<(String, String), Vec<(i64, i64)>>,
    /// Top-level `const` name -> its initializer expression. A const is not a
    /// runtime global: each use lowers the initializer inline, so a literal folds
    /// to an immediate (no load, and no initialization order to get wrong) and a
    /// const is readable from every function.
    consts: HashMap<String, Expr>,
    /// Consts whose initializer is currently being lowered, so `const A = B`
    /// alongside `const B = A` is a clear error instead of unbounded recursion.
    /// `RefCell` because it is used while bodies compile (like `closure_sigs`).
    const_stack: std::cell::RefCell<std::collections::HashSet<String>>,
    /// (receiver type, method name) -> compiled function key.
    methods: HashMap<(String, String), String>,
    /// (receiver type, name) -> compiled key, for an ASSOCIATED function.
    ///
    /// Deliberately not the same map as `methods`: these answer two different
    /// questions - what `x.f()` dispatches to, and what `T::f()` calls - and a
    /// single table would let each form reach the other's items, which is the
    /// one thing the presence of `self` decides.
    assoc_fns: HashMap<(String, String), String>,
    /// Closure expression span -> lambda-lifted function name.
    closures: HashMap<aurora_span::Span, String>,
    /// Lambda name -> ordered captured variable names.
    lambda_captures: HashMap<String, Vec<String>>,
    /// Lambda name -> typed closure signature, recorded at the construction site
    /// (where capture types are known) when the closure involves `f64`. Drives
    /// the bitcasting closure ABI in `compile_lambda`; absent => the plain
    /// all-i64 path. `RefCell` because it's filled while bodies compile.
    closure_sigs: std::cell::RefCell<HashMap<String, ClosureSig>>,
    /// A named function used as a VALUE -> the shim that carries it.
    ///
    /// A closure value is the pair `[fn_ptr, env_ptr]`, called with the env
    /// pointer first and every argument in a raw i64 slot. A top-level function
    /// has neither, so its address cannot be handed over directly; the shim is
    /// that translation and nothing else.
    fn_value_shims: HashMap<String, String>,
    /// Systems in declaration order (compiled fn keys), for `run_systems()`.
    /// Struct names that are COMPONENTS, not plain structs.
    ///
    /// Both collapse into `structs` when the module is walked, because a
    /// component's layout is a struct's layout and nothing downstream needed the
    /// difference. The trace does: it records every write to a COMPONENT field,
    /// and a hook that cannot tell the two apart fires on every struct in the
    /// program.
    components: std::collections::HashSet<String>,
    system_order: Vec<String>,
    /// The `run_if(..)` condition for each entry of `system_order`, or `None`
    /// for a system that always runs. Parallel to `system_order`.
    system_conds: Vec<Option<String>>,
    /// `arena Physics : #level` declarations: name -> (site index, parent id).
    ///
    /// Module-wide, unlike a lexical arena, and each gets a REGION of its own
    /// whose reset follows its parent's - it has to outlive any one block.
    module_arenas: HashMap<String, (i64, i64)>,
    /// `run_systems()` schedule: ordered layers of indices into `system_order`.
    /// A layer with one system runs sequentially; a multi-system layer runs its
    /// systems concurrently (they are provably non-conflicting and unordered).
    system_layers: Vec<Vec<usize>>,
    /// The `stage(FixedUpdate)` schedule, in the same form. Driven by the
    /// simulation clock rather than the frame: `run_systems()` runs these once
    /// per whole step owed, which may be zero times on a fast frame and several
    /// on a slow one.
    fixed_layers: Vec<Vec<usize>>,
    ptr_ty: Type,
    /// Target shape, for the frontend helpers that need it (aggregate copies
    /// lower through `emit_small_memory_copy`, which picks inline moves or a
    /// `memcpy` call based on the target).
    frontend: cranelift::codegen::isa::TargetFrontendConfig,
    /// Value-stack allocations requested by the function currently being
    /// lowered: one entry per *call site*, as `(variable holding the pointer,
    /// size in bytes)`.
    ///
    /// Per site, not per execution - that distinction is the whole point. A
    /// machine stack slot is reserved once in the frame layout and reused on
    /// every trip through a loop, so allocating from the arena where the use
    /// appears would turn a loop's memory profile from constant into linear in
    /// trip count. Collecting the requests here and emitting them in the
    /// preamble, which runs once per activation, reproduces stack-slot
    /// semantics exactly while still giving each recursive activation its own
    /// buffers.
    ///
    /// `None` means no function body is open and `alloc` must fall back to a
    /// machine stack slot. `RefCell` because lowering only ever holds `&Env`
    /// (same reason as `const_stack` and `closure_sigs`).
    pending_vstack: std::cell::RefCell<Option<Vec<(Variable, u32)>>>,
    /// When true, emit native debug hooks (statement-line + variable reporting).
    debug: bool,
    /// When true, emit profiler hooks (per-function enter/exit timing).
    profile: bool,
    /// When true, emit a `trace_write` call at every component field store.
    trace: bool,
    /// Which build this is. Read by `is_debug()`, `debug_assert(..)` and the
    /// overflow checks - the only three things a profile is allowed to change.
    build_profile: Profile,
    /// Trait name -> concrete types implementing it (for `dyn Trait` dispatch).
    trait_types: HashMap<String, Vec<String>>,
    /// Names of `@extern` (foreign C-ABI) functions, so calls can marshal
    /// aggregate arguments to C's packed layout.
    extern_fns: std::collections::HashSet<String>,
    /// Byte offset of each source line start, for mapping spans → line numbers
    /// at compile time (empty unless debugging).
    line_starts: Vec<u32>,
}

impl Env {
    /// 1-based source line containing byte offset `off` (0 if unknown).
    fn line_of(&self, off: u32) -> u32 {
        if self.line_starts.is_empty() {
            return 0;
        }
        match self.line_starts.binary_search(&off) {
            Ok(i) => (i + 1) as u32,
            Err(i) => i as u32, // i = count of starts <= off
        }
    }

    /// Convert an AST type to a `Cty`, classifying known enum names as enums
    /// (not structs) so sizing/sret are correct.
    fn cty(&self, kind: &TypeKind) -> Cty {
        let c = ty_to_cty(kind);
        let names: HashSet<String> = self.enums.keys().cloned().collect();
        fix_enums(c, &names)
    }
}

// Builtin names come from `aurora-abi` (re-exported by `aurora-ast`) so the
// front end (which must not report them as unresolved names) and this backend
// (which lowers them to runtime calls) share one list.
use aurora_ast::builtin_names;

/// Byte size of a type (always a multiple of 8). Aggregates lay out their
/// fields/elements contiguously, so nesting is supported.
fn byte_size(env: &Env, cty: &Cty) -> u32 {
    match cty {
        Cty::I64 | Cty::Bool | Cty::Char | Cty::F32 | Cty::F64 => 8,
        Cty::Str => 16,    // [data_ptr, len]
        Cty::Dyn(_) => 16, // [data_ptr, type_id]
        Cty::Struct(n) => env
            .structs
            .get(n)
            .map(|fs| fs.iter().map(|(_, c)| byte_size(env, c)).sum())
            .unwrap_or(8),
        Cty::Tuple(ts) => ts.iter().map(|c| byte_size(env, c)).sum(),
        Cty::Array(e, n) => *n as u32 * byte_size(env, e),
        Cty::Enum(n) => {
            let payload = env
                .enums
                .get(n)
                .map(|e| {
                    e.variants
                        .iter()
                        .map(|v| v.fields.iter().map(|(_, c)| byte_size(env, c)).sum::<u32>())
                        .max()
                        .unwrap_or(0)
                })
                .unwrap_or(0);
            8 + payload // tag + largest payload
        }
        Cty::Fn(..) => 16, // [fn_ptr, env_ptr]
    }
}

/// Byte offset of a struct field, plus its type.
fn struct_field(env: &Env, name: &str, field: &str) -> Option<(u32, Cty)> {
    let layout = env.structs.get(name)?;
    let mut off = 0u32;
    for (fname, fcty) in layout {
        if fname == field {
            return Some((off, fcty.clone()));
        }
        off += byte_size(env, fcty);
    }
    None
}

/// Number of 8-byte slots an aggregate occupies (for sret copies).
fn agg_slots(env: &Env, cty: &Cty) -> usize {
    (byte_size(env, cty) / 8) as usize
}

/// A scalar's raw bits as an `i64`, for the write trace.
///
/// An `f64` is BITCAST, not converted: the trace has to round-trip the value
/// exactly, and `fcvt_to_sint` would turn 0.5 into 0 and call it a write of
/// zero. Everything else on this path is already an integer of some width.
fn bitcast_to_i64(b: &mut FunctionBuilder, v: Value, cty: &Cty) -> Value {
    match cty {
        Cty::F64 => b.ins().bitcast(types::I64, MemFlags::new(), v),
        Cty::F32 => {
            let w = b.ins().bitcast(types::I32, MemFlags::new(), v);
            b.ins().uextend(types::I64, w)
        }
        _ => {
            let t = b.func.dfg.value_type(v);
            if t == types::I64 {
                v
            } else {
                b.ins().uextend(types::I64, v)
            }
        }
    }
}

/// Stable id for a component type (FNV-1a of its name).
///
/// Also used for SYSTEM names in a trace record. One scheme rather than two:
/// the record says which field an id belongs to, so the namespaces cannot be
/// confused, and a second hash would be a second thing to keep in agreement.
/// The component and field an indexed write belongs to - `s.hit[i] = x` is a
/// write to `Sfx.hit`.
///
/// A `let ... else` rather than a `match` with a catch-all, and not to dodge
/// `exprkind_catch_alls_only_shrink`: that guard exists so a WALKER cannot
/// silently skip a new AST form. This is a "is it this shape" predicate, where
/// every other shape correctly answers "no name for it" - there is no arm to go
/// stale, because there are no arms.
fn element_owner(l: &Locals, env: &Env, base: &Expr) -> Option<(String, String)> {
    let ExprKind::Field { base: inner, field } = &base.kind else {
        return None;
    };
    let comp = component_named_by(l, env, inner)?;
    Some((comp, field_trace_name(field)))
}

/// The COMPONENT an expression names, if it names one directly.
///
/// Only the simple case - a binding whose type is a component struct, which is
/// what a query loop gives (`for b in query<&mut Sfx>`). That is enough for
/// `b.hit[i] = x` to say which component it wrote, and anything more elaborate
/// records nothing rather than guessing wrong.
fn component_named_by(l: &Locals, env: &Env, e: &Expr) -> Option<String> {
    let ExprKind::Path(p) = &e.kind else {
        return None;
    };
    if p.segments.len() != 1 {
        return None;
    }
    let (_, cty) = l.scope.get(&p.segments[0].ident.name)?;
    let Cty::Struct(sname) = cty else {
        return None;
    };
    env.components.contains(sname).then(|| sname.clone())
}

/// A field's name as the trace records it.
///
/// A tuple element has no identifier, so it is recorded as `.N` - a form no
/// identifier can collide with. One home for this, because the scalar and
/// aggregate write paths must agree on what a field is called or the same field
/// hashes to two different ids depending on its type.
fn field_trace_name(field: &aurora_ast::FieldAccess) -> String {
    match field {
        aurora_ast::FieldAccess::Named(n) => n.name.clone(),
        aurora_ast::FieldAccess::Index(i) => format!(".{i}"),
    }
}

/// What a traced aggregate write needs between "before" and "after".
///
/// `None` when there is nothing to trace - the flag is off, this is not a
/// component, or there is no entity in scope - so the call sites stay two plain
/// lines rather than two nested `if`s.
struct AggTrace {
    sysid: Value,
    compid: Value,
    fieldid: Value,
    ent: Value,
    addr: Value,
    len: Value,
    before: Value,
}

/// Hash the bytes a component's aggregate field or element occupies, BEFORE the
/// copy that is about to overwrite them.
#[allow(clippy::too_many_arguments)]
fn trace_agg_setup(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &Locals,
    env: &Env,
    cty: &Cty,
    ptr: Value,
    off: u32,
    fcty: &Cty,
    field_name: &str,
) -> Option<AggTrace> {
    if !env.trace {
        return None;
    }
    let Cty::Struct(sname) = cty else {
        return None;
    };
    if !env.components.contains(sname) {
        return None;
    }
    let ent = l.cur_entity?;
    let sname = sname.as_str();
    let addr = if off == 0 {
        ptr
    } else {
        b.ins().iadd_imm(ptr, off as i64)
    };
    let len = b.ins().iconst(types::I64, byte_size(env, fcty) as i64);
    let f = m.declare_func_in_func(env.hosts["hash_bytes"], b.func);
    let call = b.ins().call(f, &[addr, len]);
    let before = b.inst_results(call)[0];
    Some(AggTrace {
        sysid: b.ins().iconst(types::I64, comp_id(&l.system_name)),
        compid: b.ins().iconst(types::I64, comp_id(sname)),
        fieldid: b.ins().iconst(types::I64, comp_id(field_name)),
        ent,
        addr,
        len,
        before,
    })
}

/// The same, for one ELEMENT of a component's array field.
///
/// The field is recorded as `field[]` rather than `field[3]`: the index is a
/// runtime value, and a per-index name would make the id set unbounded and
/// unmatchable across two runs that indexed differently.
fn trace_elem_setup(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &Locals,
    env: &Env,
    owner: &Option<(String, String)>,
    addr: Value,
    elem: &Cty,
) -> Option<AggTrace> {
    if !env.trace {
        return None;
    }
    let (comp, field) = owner.as_ref()?;
    let ent = l.cur_entity?;
    let len = b.ins().iconst(types::I64, byte_size(env, elem) as i64);
    let f = m.declare_func_in_func(env.hosts["hash_bytes"], b.func);
    let call = b.ins().call(f, &[addr, len]);
    let before = b.inst_results(call)[0];
    Some(AggTrace {
        sysid: b.ins().iconst(types::I64, comp_id(&l.system_name)),
        compid: b.ins().iconst(types::I64, comp_id(comp)),
        fieldid: b.ins().iconst(types::I64, comp_id(&format!("{field}[]"))),
        ent,
        addr,
        len,
        before,
    })
}

/// Hash the same bytes AFTER the copy and record the pair.
fn trace_agg_finish(m: &mut dyn Module, b: &mut FunctionBuilder, env: &Env, agg: Option<AggTrace>) {
    let Some(a) = agg else {
        return;
    };
    let h = m.declare_func_in_func(env.hosts["hash_bytes"], b.func);
    let call = b.ins().call(h, &[a.addr, a.len]);
    let after = b.inst_results(call)[0];
    let f = m.declare_func_in_func(env.hosts["trace_write"], b.func);
    b.ins()
        .call(f, &[a.sysid, a.compid, a.fieldid, a.ent, a.before, after]);
}

fn comp_id(name: &str) -> i64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in name.bytes() {
        h ^= byte as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h as i64
}

impl Env {
    /// If `path` is `Enum::Variant`, return (enum name, variant index).
    ///
    /// The enum may be reached through a module path (`m::E::Variant`, or
    /// `a::b::E::Variant` for a nested module): module flattening mangles the
    /// declaration's name to `m::E`, so every segment but the last joins back into
    /// the enum name. A path that names no known enum yields `None`, which leaves
    /// it to be resolved as an ordinary call/path.
    fn enum_variant(&self, path: &aurora_ast::Path) -> Option<(String, usize)> {
        // Every segment but the last names the ENUM - `Path::split_tail`, which
        // also answers `None` for a single segment, since that names no enum for
        // a variant to hang off.
        let (enm, var) = path.split_tail()?;
        let layout = self.enums.get(&enm)?;
        let idx = layout.variants.iter().position(|v| v.name == var)?;
        Some((enm, idx))
    }
}

/// A named function as a VALUE: the closure pair `[shim_ptr, 0]`.
///
/// The null environment is the whole difference from a closure, and the indirect
/// call passes it straight back to the shim, which ignores it.
fn fn_value(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    env: &Env,
    name: &str,
) -> Option<(Value, Cty)> {
    let shim = env.fn_value_shims.get(name)?;
    let info = env.fns.get(name)?;
    let sid = env.fns.get(shim)?.id;
    let fref = m.declare_func_in_func(sid, b.func);
    let faddr = b.ins().func_addr(env.ptr_ty, fref);
    let cl = alloc(b, env, 2);
    store_at(b, cl, 0, faddr);
    let zero = b.ins().iconst(env.ptr_ty, 0);
    store_at(b, cl, 1, zero);
    Some((cl, Cty::Fn(info.params.clone(), Box::new(info.ret.clone()))))
}

/// JIT-compile and call an **all-integer** entry function.
pub fn jit_call(module: &AstModule, entry: &str, args: &[i64]) -> Result<i64, String> {
    build(module)?.call_i64(entry, args)
}

/// JIT-compile and call an **all-f64** entry function.
pub fn jit_call_f64(module: &AstModule, entry: &str, args: &[f64]) -> Result<f64, String> {
    build(module)?.call_f64(entry, args)
}

/// Compile `main` to native code and run it (producing native output).
pub fn run_main(module: &AstModule) -> Result<(), String> {
    let jit = build(module)?;
    jit.call_i64("main", &[])?;
    use std::io::Write;
    let _ = std::io::stdout().flush();
    Ok(())
}

/// What a build is FOR.
///
/// **A profile changes COST, never MEANING** - with exactly one deliberate
/// exception, named in [`Profile::Debug`], and no others may be added without
/// changing that sentence here and in `ARCHITECTURE.md`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Profile {
    /// What ships: `opt_level = speed`, Cranelift's IR verifier off, signed
    /// integer arithmetic wraps (two's complement).
    #[default]
    Release,
    /// What you develop against: `opt_level = none` so compiles are fast and
    /// the machine code follows the source, and the IR verifier ON so a
    /// malformed lowering is caught here rather than as a wrong answer.
    ///
    /// THE ONE SEMANTIC DIFFERENCE: signed `+`, `-` and `*` on integers abort
    /// on overflow instead of wrapping. That is deliberate - an overflow is
    /// almost always a bug, and a build whose job is to find bugs should stop on
    /// it - and it is the ONLY behaviour a profile is allowed to change.
    Debug,
}

/// Everything a build is parameterized by, in ONE value threaded from the CLI
/// to the emitter.
///
/// This used to be three entry points, each flipping a different positional
/// `bool` on the way to `build_inner(module, debug, profile, line_starts)`, and
/// none of them said anything about optimization at all: `aurorac run` was an
/// unoptimized build that nothing called a debug build, and `aurorac build` was
/// an optimized one with no way to ask for the other.
#[derive(Clone, Debug, Default)]
pub struct BuildOpts {
    pub profile: Profile,
    /// Emit debugger instrumentation, reporting each statement's line and its
    /// scalar locals. Carries the byte offset of each source line start, which
    /// is what turns a span into a line number.
    pub debugger: Option<Vec<u32>>,
    /// Emit profiler instrumentation: per-function call count and wall time.
    pub profiler: bool,
    /// Emit the WRITE TRACE: a record at every component field store.
    ///
    /// Its own flag rather than a `Profile` reading, deliberately. The profile
    /// is documented as changing exactly three things - `is_debug()`,
    /// `debug_assert` and the overflow checks - and a fourth hung off it makes
    /// that sentence false for whoever reads it next. It is also genuinely a
    /// separate question: tracing a RELEASE build is a thing somebody will want,
    /// and "verified arithmetic" and "record every write" have no reason to
    /// arrive together.
    pub trace: bool,
}

impl BuildOpts {
    /// The shipping build.
    pub fn release() -> BuildOpts {
        BuildOpts {
            profile: Profile::Release,
            ..BuildOpts::default()
        }
    }
    /// The development build: unoptimized, verified, overflow-checked.
    pub fn debug() -> BuildOpts {
        BuildOpts {
            profile: Profile::Debug,
            ..BuildOpts::default()
        }
    }
    /// Add debugger instrumentation for the program text `src`.
    pub fn with_debugger(mut self, src: &str) -> BuildOpts {
        self.debugger = Some(line_starts(src));
        self
    }
    /// Add profiler instrumentation.
    pub fn with_profiler(mut self) -> BuildOpts {
        self.profiler = true;
        self
    }
    /// Record every component field write.
    pub fn with_trace(mut self) -> BuildOpts {
        self.trace = true;
        self
    }
    /// Is this a Debug build? The one question `is_debug()` and `debug_assert`
    /// ask, so both answer from the same place the flags do.
    pub fn is_debug(&self) -> bool {
        self.profile == Profile::Debug
    }
}

/// Compile the eligible functions for in-process JIT execution, as a **Release**
/// build. See [`build_with`] to choose a profile.
pub fn build(module: &AstModule) -> Result<Jit, String> {
    build_with(module, &BuildOpts::release())
}

/// Compile for in-process JIT execution under `opts`.
pub fn build_with(module: &AstModule, opts: &BuildOpts) -> Result<Jit, String> {
    build_inner(module, opts)
}

/// Like [`build`], but emit native **debug instrumentation**: hooks into the
/// compiled code report each statement's line and scalar locals to the runtime
/// debugger (see `aurora-runtime`). `src` is the program text, for line mapping.
/// The program still runs as real machine code — only instrumented.
pub fn build_debug(module: &AstModule, src: &str) -> Result<Jit, String> {
    build_with(module, &BuildOpts::debug().with_debugger(src))
}

/// Like [`build`], but emit **profiler instrumentation**: each function records
/// its call count and wall-clock time to the runtime profiler.
///
/// A profile measures the code that SHIPS, so this is a Release build.
pub fn build_profile(module: &AstModule) -> Result<Jit, String> {
    build_with(module, &BuildOpts::release().with_profiler())
}

/// Stack probing, applied identically to the JIT and the AOT object path.
///
/// A frame bigger than a guard page must touch each page in order on the way
/// down. Without probes, a single `sub rsp, N` for a large frame jumps the
/// guard page entirely - the OS never sees the fault it uses to commit (Windows)
/// or grow (Linux) the stack, so the process dies on the first write with a bare
/// access violation and no message at all. `inline` rather than `outline`
/// because inline probes need no runtime support symbol, which keeps the JIT and
/// a freshly linked object behaving the same.
const STACK_PROBE_FLAGS: &[(&str, &str)] = &[
    ("enable_probestack", "true"),
    ("probestack_strategy", "inline"),
];

/// The cranelift settings a profile asks for, beyond the stack probes every
/// build gets. Applied IDENTICALLY to the JIT and the object path, so
/// `aurorac run --release` and `aurorac build --release` are the same build.
fn profile_flags(profile: Profile) -> &'static [(&'static str, &'static str)] {
    match profile {
        Profile::Release => &[("opt_level", "speed"), ("enable_verifier", "false")],
        Profile::Debug => &[("opt_level", "none"), ("enable_verifier", "true")],
    }
}

fn build_inner(module: &AstModule, opts: &BuildOpts) -> Result<Jit, String> {
    let mut flags: Vec<(&str, &str)> = STACK_PROBE_FLAGS.to_vec();
    flags.extend_from_slice(profile_flags(opts.profile));
    let mut builder = JITBuilder::with_flags(&flags, cranelift_module::default_libcall_names())
        .map_err(|e| format!("failed to create JIT: {e}"))?;
    register_host_symbols(&mut builder);
    let mut jmod = JITModule::new(builder);
    let module = monomorphized(module)?;
    let (env, failed) = lower(&module, &mut jmod, false, opts)?;
    jmod.finalize_definitions()
        .map_err(|e| format!("finalize: {e}"))?;
    Ok(Jit {
        module: Some(jmod),
        env,
        failed,
    })
}

/// Specialize generic functions for the concrete types they're called with,
/// so the backend only sees concrete functions. (Runs after type-checking, so
/// generic mismatches are still reported by the type checker.)
fn monomorphized(module: &AstModule) -> Result<AstModule, String> {
    Ok(AstModule {
        items: aurora_ast::monomorphize(module.items.clone())?,
        // Module boundaries are a front-end question, already answered by the time codegen runs.
        cross_refs: Vec::new(),
    })
}

/// Byte offsets of each source line start (line 1 begins at offset 0).
fn line_starts(src: &str) -> Vec<u32> {
    let mut starts = vec![0u32];
    for (i, c) in src.char_indices() {
        if c == '\n' {
            starts.push((i + 1) as u32);
        }
    }
    starts
}

// The JIT symbol table, the backend's host imports, and the call-site
// signature lookup are all generated from `aurora-abi`'s one builtin table, so
// they cannot drift apart. It is also where a bad row is caught: a table row
// naming a runtime function that does not exist fails to COMPILE here.
macro_rules! cl_ty {
    ($ptr:ident, I64) => {
        types::I64
    };
    // A `bool` crosses the ABI as an i64 holding 0 or 1. It is a SEPARATE row
    // type because the front end and the print/`str` lowering must know it is a
    // bool (see `Cty::Bool`); the machine slot is the same.
    ($ptr:ident, Bool) => {
        types::I64
    };
    ($ptr:ident, F64) => {
        types::F64
    };
    ($ptr:ident, Ptr) => {
        $ptr
    };
}

// A `Str` result is not returned: the caller allocates its two slots and passes
// their address as a leading pointer parameter, which the row does not spell.
macro_rules! cl_ret {
    ($ptr:ident, void) => {
        None
    };
    ($ptr:ident, Str) => {
        None
    };
    ($ptr:ident, $t:ident) => {
        Some(cl_ty!($ptr, $t))
    };
}

// A `Str` or `Arr` PARAMETER is one Aurora argument in two machine slots - the
// address and the length - so it pushes two. This must expand to exactly what
// `Builtin::abi_params` says; `abi_tests` compiles a real module and compares
// every declared signature against it, so the two cannot drift apart in silence.
macro_rules! cl_param_slots {
    ($v:ident, $ptr:ident, Str) => {{
        $v.push($ptr);
        $v.push(types::I64);
    }};
    ($v:ident, $ptr:ident, Arr) => {{
        $v.push($ptr);
        $v.push(types::I64);
    }};
    ($v:ident, $ptr:ident, $p:ident) => {{
        $v.push(cl_ty!($ptr, $p));
    }};
}

macro_rules! cl_params {
    ($ptr:ident, [$($p:ident),*], $r:ident) => {{
        let mut v: Vec<Type> = Vec::new();
        // A `Str` RESULT is written through a caller-allocated out-pointer that
        // leads the declared parameters, which the row does not spell.
        if matches!(stringify!($r), "Str") {
            v.push($ptr);
        }
        $( cl_param_slots!(v, $ptr, $p); )*
        v
    }};
}

// An `inline` builtin is expanded by the backend and has no runtime function to
// take the address of.
macro_rules! host_symbol {
    ($b:ident, inline, $sym:ident) => {};
    ($b:ident, $kind:ident, $sym:ident) => {
        $b.symbol(stringify!($sym), aurora_runtime::$sym as *const u8);
    };
}

macro_rules! gen_register_host_symbols {
    ($([$kind:ident, $name:ident, $sym:ident, [$($p:ident),*], $ret:ident, $home:ident $(, $world:ident)?])*) => {
        /// Register the addresses of every `aurora_*` host function with the JIT.
        fn register_host_symbols(builder: &mut JITBuilder) {
            $( host_symbol!(builder, $kind, $sym); )*
            register_ffi_symbols(builder);
        }
    };
}

aurora_abi::for_each_builtin!(gen_register_host_symbols);

// An `inline` builtin has no host function, and a `linkonly` one is never
// called by name from Aurora, so neither is imported into the backend's table.
macro_rules! host_import {
    ($h:ident, $m:ident, $ptr:ident, inline, $n:ident, $s:ident, [$($p:ident),*], $r:ident) => {};
    ($h:ident, $m:ident, $ptr:ident, linkonly, $n:ident, $s:ident, [$($p:ident),*], $r:ident) => {};
    ($h:ident, $m:ident, $ptr:ident, $k:ident, $n:ident, $s:ident, [$($p:ident),*], $r:ident) => {
        $h.insert(
            stringify!($n),
            import($m, stringify!($s), &cl_params!($ptr, [$($p),*], $r), cl_ret!($ptr, $r)),
        );
    };
}

macro_rules! gen_host_imports {
    ($([$kind:ident, $name:ident, $sym:ident, [$($p:ident),*], $ret:ident, $home:ident $(, $world:ident)?])*) => {
        /// Declare every runtime host function as an import in `jmod`, keyed by
        /// the name the call lowering looks it up by. An Aurora `str` argument
        /// is passed as the `Ptr, I64` pair its two slots hold.
        fn host_imports(jmod: &mut dyn Module) -> HashMap<&'static str, FuncId> {
            let ptr_ty = jmod.target_config().pointer_type();
            let mut hosts = HashMap::with_capacity(aurora_abi::TABLE.len());
            $( host_import!(hosts, jmod, ptr_ty, $kind, $name, $sym, [$($p),*], $ret); )*
            hosts
        }
    };
}

aurora_abi::for_each_builtin!(gen_host_imports);

/// Register common C-standard-library symbols so programs that bind them with
/// `@extern` resolve under the JIT (AOT resolves them at link time against the C
/// runtime). Referencing each `extern "C"` symbol here links it into `aurorac`
/// and yields its address. This is the curated set; bundled libraries (e.g. the
/// image loader) register their own symbols alongside the runtime's.
fn register_ffi_symbols(builder: &mut JITBuilder) {
    extern "C" {
        fn hypot(x: f64, y: f64) -> f64;
        fn cbrt(x: f64) -> f64;
        fn atan2(y: f64, x: f64) -> f64;
        fn log(x: f64) -> f64;
        fn log2(x: f64) -> f64;
        fn log10(x: f64) -> f64;
        fn exp(x: f64) -> f64;
        fn exp2(x: f64) -> f64;
        fn tan(x: f64) -> f64;
        fn asin(x: f64) -> f64;
        fn acos(x: f64) -> f64;
        fn atan(x: f64) -> f64;
        fn sinh(x: f64) -> f64;
        fn cosh(x: f64) -> f64;
        fn tanh(x: f64) -> f64;
        fn fmod(x: f64, y: f64) -> f64;
        // 32-bit variants, to exercise `f32` over FFI.
        fn sqrtf(x: f32) -> f32;
        fn cbrtf(x: f32) -> f32;
    }
    builder.symbol("hypot", hypot as *const u8);
    builder.symbol("cbrt", cbrt as *const u8);
    builder.symbol("atan2", atan2 as *const u8);
    builder.symbol("log", log as *const u8);
    builder.symbol("log2", log2 as *const u8);
    builder.symbol("log10", log10 as *const u8);
    builder.symbol("exp", exp as *const u8);
    builder.symbol("exp2", exp2 as *const u8);
    builder.symbol("tan", tan as *const u8);
    builder.symbol("asin", asin as *const u8);
    builder.symbol("acos", acos as *const u8);
    builder.symbol("atan", atan as *const u8);
    builder.symbol("sinh", sinh as *const u8);
    builder.symbol("cosh", cosh as *const u8);
    builder.symbol("tanh", tanh as *const u8);
    builder.symbol("fmod", fmod as *const u8);
    builder.symbol("sqrtf", sqrtf as *const u8);
    builder.symbol("cbrtf", cbrtf as *const u8);
    // `aurora_ffi_dot`/`aurora_ffi_dotf` - the Rust `extern "C"` functions that
    // exercise struct/array FFI by pointer - are `linkonly` rows in the builtin
    // table, so they are registered with the rest of the runtime's symbols.
}

/// Compile `module` to a native **object file** for the host target (COFF on
/// Windows, ELF on Linux, Mach-O on macOS). The user's `main` is emitted as the
/// symbol `aurora_user_main` so a tiny entry shim can wrap it; the program's
/// `aurora_*` host calls are left as undefined imports, resolved against the
/// `aurora-runtime` crate when the object is linked into an executable.
/// Compile to a native object. Returns the object bytes plus the map of
/// functions that FAILED to compile and were replaced with a no-op stub body
/// (name -> reason). A non-empty map means the produced binary will silently do
/// the wrong thing for those functions, so callers must surface it.
pub fn build_object(module: &AstModule) -> Result<(Vec<u8>, HashMap<String, String>), String> {
    build_object_with(module, &BuildOpts::release())
}

/// Emit a native object file under `opts`. Same profile flags as the JIT path,
/// from the same table, so a Debug build is a Debug build whichever way it runs.
pub fn build_object_with(
    module: &AstModule,
    opts: &BuildOpts,
) -> Result<(Vec<u8>, HashMap<String, String>), String> {
    let mut flags = codegen::settings::builder();
    // Statically linked into an executable, not a shared object. On Windows the
    // PE links non-PIC absolute relocations fine. On Linux/macOS the system
    // linker produces a position-independent executable (PIE) by default and
    // rejects absolute R_X86_64_64 relocations against symbols, so emit
    // position-independent code there (GOT/PLT-relative), which links into a PIE.
    let _ = flags.set("is_pic", if cfg!(windows) { "false" } else { "true" });
    // Not `let _ =`: a mistyped setting name would leave probing (or the
    // profile) silently off, which is exactly the failure this is here to
    // prevent. Both the JIT and this path read `profile_flags`, so they cannot
    // disagree about what a profile means.
    for (k, v) in STACK_PROBE_FLAGS.iter().chain(profile_flags(opts.profile)) {
        flags
            .set(k, v)
            .map_err(|e| format!("cranelift setting `{k} = {v}`: {e}"))?;
    }
    let isa = cranelift_native::builder()
        .map_err(|e| format!("host isa unavailable: {e}"))?
        .finish(codegen::settings::Flags::new(flags))
        .map_err(|e| format!("isa finish: {e}"))?;
    let builder = ObjectBuilder::new(isa, "aurora", cranelift_module::default_libcall_names())
        .map_err(|e| format!("object builder: {e}"))?;
    let mut omod = ObjectModule::new(builder);
    let module = monomorphized(module)?;
    let (_, failed) = lower(&module, &mut omod, true, opts)?;
    let product = omod.finish();
    let bytes = product.emit().map_err(|e| format!("emit object: {e}"))?;
    Ok((bytes, failed))
}

/// Declare and compile every function/method/closure/system in `module` into
/// `jmod` (a JIT or object module). When `aot`, the user `main` is exported
/// under the symbol `aurora_user_main`. Returns the populated environment and
/// the set of functions that fell back to a stub body.
fn lower(
    module: &AstModule,
    jmod: &mut dyn Module,
    aot: bool,
    opts: &BuildOpts,
) -> Result<(Env, HashMap<String, String>), String> {
    let debug = opts.debugger.is_some();
    let profile = opts.profiler;
    let trace = opts.trace;
    let line_starts = opts.debugger.clone().unwrap_or_default();
    let build_profile = opts.profile;
    let ptr_ty = jmod.target_config().pointer_type();

    let hosts = host_imports(jmod);

    // Enum names, so types can be classified as enums (not structs) below.
    let enum_names: HashSet<String> = module
        .items
        .iter()
        .filter_map(|it| match &it.kind {
            ItemKind::Enum(e) => Some(e.name.name.clone()),
            _ => None,
        })
        .collect();

    // Struct layouts: fields are laid out inline by byte_size, so NESTED AGGREGATES (array and
    // struct fields) ARE supported - stored inline as VALUE fields. Construction copies the field
    // in (see copy_agg in tr_struct). That is one instance of the language-wide rule: an aggregate
    // is a VALUE. Every place a name is bound to one it takes a copy - `let`, `=`, a struct field,
    // an array element, a parameter - and the only things that share storage are the ones written
    // down as sharing it: `&T` / `&mut T` parameters and a method's `self`. Held by pointer under
    // the hood, so "copy" means copy_agg; see `produces_fresh_storage` for the one case that needs
    // no copy, an expression whose result nothing else can name.
    // Array lengths named by a const must resolve BEFORE anything is lowered.
    //
    // This used to happen ~360 lines further down, after struct fields and
    // function signatures had already been converted. Those positions therefore
    // looked a name up in an EMPTY table and `ty_const_len` handed back 0, so a
    // const-named length silently became a zero-length array in a struct field
    // and in a return type - while the same const worked in a declaration,
    // because declarations are lowered after the fill. Three separately-filed
    // bugs, one ordering.
    //
    // Resolved from the AST through `aurora_ast::const_lengths`, the same
    // function typeck uses, so the two cannot disagree about what a length is.
    set_ty_consts_from_ast(module);

    let mut structs = HashMap::new();
    let mut components: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut struct_defaults: HashMap<String, HashMap<String, Expr>> = HashMap::new();
    for item in &module.items {
        if let ItemKind::Component(s) = &item.kind {
            // Recorded HERE, where the distinction still exists. One line below,
            // a component and a struct are the same layout and nothing can tell
            // them apart again.
            components.insert(s.name.name.clone());
        }
        if let ItemKind::Struct(s) | ItemKind::Component(s) = &item.kind {
            if let StructBody::Named(fields) = &s.body {
                let mut layout = Vec::new();
                for f in fields {
                    layout.push((
                        f.name.name.clone(),
                        fix_enums(ty_to_cty(&f.ty.kind), &enum_names),
                    ));
                }
                structs.insert(s.name.name.clone(), layout);
                let defaults: HashMap<String, Expr> = fields
                    .iter()
                    .filter_map(|f| f.default.clone().map(|d| (f.name.name.clone(), d)))
                    .collect();
                if !defaults.is_empty() {
                    struct_defaults.insert(s.name.name.clone(), defaults);
                }
            }
        }
    }

    // Enum layouts.
    let mut enums = HashMap::new();
    for item in &module.items {
        if let ItemKind::Enum(en) = &item.kind {
            let variants: Vec<EnumVariant> = en
                .variants
                .iter()
                .map(|v| {
                    let fields = match &v.data {
                        aurora_ast::VariantData::Unit => Vec::new(),
                        aurora_ast::VariantData::Tuple(tys) => tys
                            .iter()
                            .map(|t| (None, fix_enums(ty_to_cty(&t.kind), &enum_names)))
                            .collect(),
                        aurora_ast::VariantData::Struct(fs) => fs
                            .iter()
                            .map(|f| {
                                (
                                    Some(f.name.name.clone()),
                                    fix_enums(ty_to_cty(&f.ty.kind), &enum_names),
                                )
                            })
                            .collect(),
                    };
                    EnumVariant {
                        name: v.name.name.clone(),
                        fields,
                    }
                })
                .collect();
            let max_arity = variants.iter().map(|v| v.fields.len()).max().unwrap_or(0);
            enums.insert(
                en.name.name.clone(),
                EnumLayout {
                    variants,
                    slots: 1 + max_arity,
                },
            );
        }
    }

    // Top-level consts. Module flattening mangles a module's const to `m::NAME`,
    // so a module const is keyed by its qualified name here and needs no special
    // case at the use site.
    let mut consts = HashMap::new();
    for item in &module.items {
        if let ItemKind::Const(c) = &item.kind {
            consts.insert(c.name.name.clone(), c.value.clone());
        }
    }

    // Declare top-level functions and struct/enum `impl` methods. `compile_list`
    // pairs each (decl, key, optional self-receiver type) for pass 2.
    let mut fns: HashMap<String, FnInfo> = HashMap::new();
    let mut extern_fns: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut methods: HashMap<(String, String), String> = HashMap::new();
    let mut assoc_fns: HashMap<(String, String), String> = HashMap::new();
    let mut compile_list: Vec<(&aurora_ast::FnDecl, String, Option<Cty>)> = Vec::new();

    let declare = |jmod: &mut dyn Module,
                   fns: &mut HashMap<String, FnInfo>,
                   key: &str,
                   param_ctys: Vec<Cty>,
                   ret_cty: Cty|
     -> Result<(), String> {
        let sret = is_aggregate(&ret_cty);
        let mut sig = jmod.make_signature();
        if sret {
            sig.params.push(AbiParam::new(ptr_ty)); // leading sret pointer
        }
        for c in &param_ctys {
            sig.params.push(AbiParam::new(c.clif(ptr_ty)));
        }
        sig.returns.push(AbiParam::new(if sret {
            ptr_ty
        } else {
            ret_cty.clif(ptr_ty)
        }));
        // For AOT, expose only the entry point. Every other generated Aurora
        // function is an implementation detail of the object; exporting it can
        // interpose C/runtime symbols from dynamically loaded libraries.
        let (sym, linkage) = if aot && key == "main" {
            ("aurora_user_main", Linkage::Export)
        } else if aot {
            (key, Linkage::Local)
        } else {
            (key, Linkage::Export)
        };
        let id = jmod
            .declare_function(sym, linkage, &sig)
            .map_err(|e| format!("declare `{key}`: {e}"))?;
        fns.insert(
            key.to_string(),
            FnInfo {
                id,
                params: param_ctys,
                ret: ret_cty,
                sret,
            },
        );
        Ok(())
    };

    // FFI: an `@extern` (or `@extern("c_symbol")`) function with no body binds to
    // an external C-ABI symbol (a C library, or a Rust `#[no_mangle] extern "C"`
    // function). It's declared as an import; calls lower to a normal call, and the
    // symbol is resolved at link time (AOT) or via the registered/looked-up
    // symbols (JIT). Scalars and pointers (passed as `i64`) cross the boundary;
    // aggregates-by-value are not supported.
    let declare_import = |jmod: &mut dyn Module,
                          fns: &mut HashMap<String, FnInfo>,
                          key: &str,
                          sym: &str,
                          param_ctys: Vec<Cty>,
                          ret_cty: Cty|
     -> Result<(), String> {
        let mut sig = jmod.make_signature();
        for c in &param_ctys {
            // Scalars pass by value; structs/arrays pass as a pointer to their
            // (C-layout-compatible) storage — `const Foo*` / buffer parameters.
            let ct = if is_aggregate(c) {
                ptr_ty
            } else {
                c.clif(ptr_ty)
            };
            sig.params.push(AbiParam::new(ct));
        }
        sig.returns.push(AbiParam::new(ret_cty.clif(ptr_ty)));
        let id = jmod
            .declare_function(sym, Linkage::Import, &sig)
            .map_err(|e| format!("declare extern `{sym}`: {e}"))?;
        fns.insert(
            key.to_string(),
            FnInfo {
                id,
                params: param_ctys,
                ret: ret_cty,
                sret: false,
            },
        );
        Ok(())
    };

    for item in &module.items {
        // A `@vertex`/`@fragment`/`@compute` function is GPU code: `aurora-shader`
        // lowers it to WGSL, and its body legitimately names shader-only globals
        // and intrinsics (`model`, `albedo`, `vec4`, `texture`) that have no CPU
        // meaning. Compiling it here could only ever fail, and reporting that
        // failure would block every program shipping a shader beside its game
        // code. It is not CPU code, so it is not this backend's to compile.
        if aurora_ast::is_shader_stage(&item.attrs) {
            continue;
        }
        // FFI imports: `@extern` bodiless functions.
        if let ItemKind::Fn(f) = &item.kind {
            if f.body.is_none() && has_attr(&item.attrs, "extern") {
                let (p, r) = fn_abi(f);
                let p: Vec<Cty> = p.into_iter().map(|c| fix_enums(c, &enum_names)).collect();
                let r = fix_enums(r, &enum_names);
                // Struct/array parameters cross by pointer, so their layout must
                // match C's: every leaf an 8-byte `i64`/`f64` (Aurora stores each
                // field/element in an 8-byte slot). Reject anything else clearly.
                for c in &p {
                    if is_aggregate(c) && !ffi_layout_ok(c, &structs) {
                        return Err(format!(
                            "`@extern fn {}`: a struct/array parameter must have a \
                             C-compatible layout (fields of `i64`/`f64`); got a type \
                             with smaller or non-scalar fields",
                            f.name.name
                        ));
                    }
                }
                if is_aggregate(&r) {
                    return Err(format!(
                        "`@extern fn {}`: returning an aggregate by value isn't \
                         supported; return a scalar (or a pointer)",
                        f.name.name
                    ));
                }
                let sym = extern_symbol(&item.attrs, &f.name.name);
                declare_import(jmod, &mut fns, &f.name.name, &sym, p, r)?;
                extern_fns.insert(f.name.name.clone());
                continue;
            }
        }
        match &item.kind {
            ItemKind::Fn(f) if f.body.is_some() => {
                let (p, r) = fn_abi(f);
                let p = p.into_iter().map(|c| fix_enums(c, &enum_names)).collect();
                let r = fix_enums(r, &enum_names);
                declare(jmod, &mut fns, &f.name.name, p, r)?;
                compile_list.push((f, f.name.name.clone(), None));
            }
            ItemKind::Impl(im) => {
                let TypeKind::Path(p) = &im.self_ty.kind else {
                    continue;
                };
                let recv = p
                    .segments
                    .last()
                    .map(|s| s.ident.name.clone())
                    .unwrap_or_default();
                if !structs.contains_key(&recv) && !enums.contains_key(&recv) {
                    continue; // receiver must be a known struct or enum
                }
                let recv_is_enum = enums.contains_key(&recv);
                let self_cty = if recv_is_enum {
                    Cty::Enum(recv.clone())
                } else {
                    Cty::Struct(recv.clone())
                };
                for it in &im.items {
                    // AN ASSOCIATED CONST is an impl item too, and it was being
                    // dropped on the floor exactly as an associated function was
                    // - `impl P { const N: i64 = 41 }` parsed, checked clean, and
                    // then died in the backend as "unsupported path expression in
                    // JIT" when `P::N` was read.
                    //
                    // It needs no table of its own and no new lowering. `consts`
                    // is keyed by the MANGLED name, and the path arm that reads a
                    // const already asks it for `p.joined()` - so registering it
                    // under `T::N` is the whole fix, and every way of writing the
                    // path arrives there: `P::N` at top level, `P::N` inside P's
                    // own module (which the flattener rewrites to the single
                    // segment `m::P`), and `m::P::N` from outside.
                    //
                    // The JOINED self type rather than its last segment, because
                    // that is what the use site joins to.
                    if let aurora_ast::AssocKind::Const(c) = &it.kind {
                        consts.insert(format!("{}::{}", p.joined(), c.name.name), c.value.clone());
                        continue;
                    }
                    let aurora_ast::AssocKind::Fn(f) = &it.kind else {
                        continue;
                    };
                    if f.body.is_none() {
                        continue;
                    }
                    // A METHOD takes `self` first; an ASSOCIATED FUNCTION does
                    // not, and one without it used to be skipped here entirely -
                    // never declared, never compiled. `P::make(5)` then reported
                    // "cannot find function `P::make`" from the BACKEND, for a
                    // program `check` had accepted, because the checker holds
                    // both in one table and only this half of the compiler
                    // treated them as different kinds of item. They are the same
                    // item with one fewer parameter.
                    let takes_self =
                        matches!(f.params.first(), Some(aurora_ast::Param::SelfParam { .. }));
                    // self is the first param, when there is one; then the
                    // normal params.
                    let mut p = if takes_self {
                        vec![self_cty.clone()]
                    } else {
                        Vec::new()
                    };
                    for prm in &f.params {
                        if let aurora_ast::Param::Normal { ty, .. } = prm {
                            p.push(fix_enums(ty_to_cty(&ty.kind), &enum_names));
                        }
                    }
                    let r = match &f.ret {
                        Some(t) => fix_enums(ty_to_cty(&t.kind), &enum_names),
                        None => Cty::I64,
                    };
                    // ONE key format for both, because `T::f` names one
                    // function however it is written. Which TABLE it lands in is
                    // what decides how it may be called: a method answers
                    // `x.f()` and an associated function answers `T::f()`, and
                    // neither may answer the other's form.
                    let key = format!("{recv}#{}", f.name.name);
                    declare(jmod, &mut fns, &key, p, r)?;
                    if takes_self {
                        methods.insert((recv.clone(), f.name.name.clone()), key.clone());
                        compile_list.push((f, key, Some(self_cty.clone())));
                    } else {
                        assoc_fns.insert((recv.clone(), f.name.name.clone()), key.clone());
                        compile_list.push((f, key, None));
                    }
                }
            }
            _ => {}
        }
    }

    // Concrete types implementing each trait, for `dyn Trait` dispatch.
    let mut trait_types: HashMap<String, Vec<String>> = HashMap::new();
    for item in &module.items {
        if let ItemKind::Impl(im) = &item.kind {
            if let (Some(tr), TypeKind::Path(p)) = (&im.trait_, &im.self_ty.kind) {
                let trait_name = tr
                    .segments
                    .last()
                    .map(|s| s.ident.name.clone())
                    .unwrap_or_default();
                let ty = p
                    .segments
                    .last()
                    .map(|s| s.ident.name.clone())
                    .unwrap_or_default();
                trait_types.entry(trait_name).or_default().push(ty);
            }
        }
    }

    // Lambda-lift closures: each becomes a top-level function `__lambda_N`
    // taking `(env_ptr, params...)`; captured variables are loaded from `env`.
    let mut closures: HashMap<aurora_span::Span, String> = HashMap::new();
    let mut lambda_captures: HashMap<String, Vec<String>> = HashMap::new();
    let mut lambdas: Vec<(String, Vec<String>, Vec<String>, &Expr)> = Vec::new();
    let mut found = Lifted::default();
    for item in &module.items {
        match &item.kind {
            ItemKind::Fn(f) => {
                if let Some(body) = &f.body {
                    collect_closures(body, &mut found);
                }
            }
            ItemKind::Impl(im) => {
                for it in &im.items {
                    if let aurora_ast::AssocKind::Fn(f) = &it.kind {
                        if let Some(body) = &f.body {
                            collect_closures(body, &mut found);
                        }
                    }
                }
            }
            ItemKind::System(s) => collect_closures(&s.body, &mut found),
            _ => {}
        }
    }
    // Names that are NOT captures: top-level fns/methods and builtins.
    let mut exclude: HashSet<String> = fns.keys().cloned().collect();
    for bn in builtin_names() {
        exclude.insert(bn.to_string());
    }
    for (n, ce) in found.closures.iter().enumerate() {
        if let ExprKind::Closure { params, body } = &ce.kind {
            let name = format!("__lambda_{n}");
            let pnames: Vec<String> = params
                .iter()
                .filter_map(|p| match p {
                    aurora_ast::Param::Normal { name, .. } => Some(name.name.clone()),
                    _ => None,
                })
                .collect();
            let captures = aurora_ast::closure_captures(body, &pnames, &exclude);
            // Signature: env pointer (i64), then one i64 per param.
            let mut sig_ctys = vec![Cty::I64];
            sig_ctys.extend(std::iter::repeat_n(Cty::I64, pnames.len()));
            declare(jmod, &mut fns, &name, sig_ctys, Cty::I64)?;
            closures.insert(ce.span, name.clone());
            lambda_captures.insert(name.clone(), captures.clone());
            lambdas.push((name, pnames, captures, body));
        }
    }

    // A NAMED FUNCTION USED AS A VALUE needs a shim carrying the closure ABI.
    //
    // `apply(|x| x * 2, 5)` runs today and `apply(twice, 5)` does not, which is
    // one feature with a hole rather than two features: a `fn(i64) -> i64`
    // parameter is called indirectly through `[fn_ptr, env_ptr]`, and a
    // top-level function has no environment and a signature of its own declared
    // types. The shim reinterprets each raw slot, calls the real function, and
    // returns the result as bits - so the call site keeps ONE indirect path and
    // never learns which kind of function it holds.
    //
    // Only functions the program actually uses as a value get one, and only
    // those returning a scalar: an aggregate return travels by an sret pointer
    // that the closure convention has no slot for, and those keep the error they
    // already had rather than getting a shim that would quietly mis-marshal.
    let mut fn_value_shims: HashMap<String, String> = HashMap::new();
    let mut shim_list: Vec<(String, String)> = Vec::new();
    for pth in &found.fn_values {
        let target = pth.joined();
        if fn_value_shims.contains_key(&target) {
            continue;
        }
        let Some(info) = fns.get(&target) else {
            continue;
        };
        if info.sret {
            continue;
        }
        let arity = info.params.len();
        let shim = format!("__fnval_{}", fn_value_shims.len());
        let mut sig_ctys = vec![Cty::I64];
        sig_ctys.extend(std::iter::repeat_n(Cty::I64, arity));
        declare(jmod, &mut fns, &shim, sig_ctys, Cty::I64)?;
        fn_value_shims.insert(target.clone(), shim.clone());
        shim_list.push((target, shim));
    }

    // Systems compile to zero-arg functions; `run_systems()` calls them in order.
    let mut system_order = Vec::new();
    let mut system_conds: Vec<Option<String>> = Vec::new();
    let mut system_list: Vec<(&aurora_ast::SystemDecl, String)> = Vec::new();
    // (thunk key, the system it wraps, the state it restricts to)
    let mut thunks: Vec<(String, String, i64)> = Vec::new();
    for item in &module.items {
        if let ItemKind::System(s) = &item.kind {
            let key = format!("system#{}", s.name.name);
            declare(jmod, &mut fns, &key, vec![], Cty::I64)?;
            // AN `on_enter` SYSTEM IS SCHEDULED THROUGH A THUNK.
            //
            // The thunk sets the query restriction, calls the system, and clears
            // it. Registering the THUNK here rather than the system means every
            // way a system can be invoked is bracketed by construction - the
            // fixed schedule's array, a parallel layer, and the direct call
            // codegen emits for a single-system layer are all just "call what
            // `system_order` gave you". Threading a restriction argument through
            // instead would have meant changing two host ABIs and remembering
            // three call sites, and forgetting the third is invisible: those
            // systems would keep running every tick.
            //
            // It also cannot leak. The clear runs in the CALLER of the system
            // body, so an early `return` inside that body - which would defeat
            // bracketing from within - cannot carry the restriction into
            // whatever runs next on the thread.
            let scheduled = match on_enter_key(s, &enums) {
                Some(state) => {
                    let tkey = format!("system#{}#on_enter", s.name.name);
                    declare(jmod, &mut fns, &tkey, vec![], Cty::I64)?;
                    thunks.push((tkey.clone(), key.clone(), state));
                    tkey
                }
                None => key.clone(),
            };
            system_order.push(scheduled);
            system_conds.push(aurora_ast::run_condition(s));
            system_list.push((s, key));
        }
    }
    // Partition systems into ordered layers of mutually-independent systems
    // (§6.2): each multi-system layer is safe to run concurrently.
    //
    // Split by stage, because the two run on different clocks: the frame
    // schedule once per `run_systems()`, the fixed schedule once per whole
    // simulation step owed. Indices address `system_order` either way.
    // Named arenas get the FIRST site indices, so a lexical arena's site never
    // collides with one.
    let mut module_arenas: HashMap<String, (i64, i64)> = HashMap::new();
    for item in &module.items {
        if let ItemKind::Arena(a) = &item.kind {
            let parent = match a.parent {
                aurora_ast::RegionKind::Frame => 0,
                aurora_ast::RegionKind::Level => 1,
                aurora_ast::RegionKind::Perm => 2,
                aurora_ast::RegionKind::Named(_) => 0,
            };
            let site = module_arenas.len() as i64;
            module_arenas.insert(a.name.name.clone(), (site, parent));
        }
    }

    // WHICH FIELD WRITES CAN BE A STATE TRANSITION.
    //
    // A state is `Enum::Variant`; the field carrying it is whatever component
    // field has that enum's type. Both facts come from `aurora_ast` rather than
    // being worked out again here - the check refuses a state no component
    // carries using the same list, so the two cannot disagree about what is
    // instrumented and what was validated.
    let mut watched: HashMap<(String, String), Vec<(i64, i64)>> = HashMap::new();
    {
        let carriers = aurora_ast::enum_carriers(module);
        for (ety, variant, _) in aurora_ast::on_enter_states(module) {
            // The tag is the variant's INDEX in declaration order, which is what
            // codegen stores in slot 0 everywhere else.
            let Some(layout) = enums.get(&ety) else {
                continue;
            };
            let Some(tag) = layout.variants.iter().position(|v| v.name == variant) else {
                continue;
            };
            let key = comp_id(&format!("{ety}::{variant}"));
            for (comp, field) in carriers.get(&ety).into_iter().flatten() {
                watched
                    .entry((comp.clone(), field.clone()))
                    .or_default()
                    .push((key, tag as i64));
            }
        }
    }

    let system_layers = aurora_ast::parallel_layers_in(module, aurora_ast::DEFAULT_STAGE);
    let fixed_layers = aurora_ast::parallel_layers_in(module, aurora_ast::FIXED_STAGE);

    let env = Env {
        fns,
        hosts,
        structs,
        components,
        struct_defaults,
        enums,
        watched,
        consts,
        const_stack: std::cell::RefCell::new(std::collections::HashSet::new()),
        methods,
        assoc_fns,
        closures,
        lambda_captures,
        closure_sigs: std::cell::RefCell::new(HashMap::new()),
        extern_fns,
        system_order,
        system_conds,
        module_arenas,
        system_layers,
        fixed_layers,
        ptr_ty,
        frontend: jmod.target_config(),
        pending_vstack: std::cell::RefCell::new(None),
        debug,
        profile,
        trace,
        build_profile,
        trait_types,
        line_starts,
        fn_value_shims,
    };

    // A second pass, now that `env` can evaluate consts the AST pass could not
    // (anything needing type information). It ADDS to the table rather than
    // replacing it, so the AST-resolved lengths already used for struct layout
    // cannot change underneath the layout that was built from them.
    set_ty_consts(&env);
    let mut ctx = jmod.make_context();
    // Maps a function/lambda/system that failed to compile to native code → the
    // specific reason, so callers can report *why* (not just "codegen gap").
    let mut failed: HashMap<String, String> = HashMap::new();
    let p = ptr_ty;
    for (f, key, self_cty) in &compile_list {
        let (params, ret, sret) = {
            let info = &env.fns[key];
            (info.params.clone(), info.ret.clone(), info.sret)
        };
        set_sig(&mut ctx, &*jmod, &params, &ret, p);
        if let Err(e) = compile_body(jmod, &mut ctx, f, &env, self_cty.as_ref(), sret, &ret) {
            jmod.clear_context(&mut ctx);
            set_sig(&mut ctx, &*jmod, &params, &ret, p);
            stub_body(&mut ctx, sret, &ret, p);
            failed.insert(key.clone(), e);
        }
        let id = env.fns[key].id;
        jmod.define_function(id, &mut ctx)
            .map_err(|e| format!("define `{key}`: {e}"))?;
        jmod.clear_context(&mut ctx);
    }

    // Compile lambda-lifted closures.
    for (name, pnames, captures, body) in &lambdas {
        let mut ctys = vec![Cty::I64];
        ctys.extend(std::iter::repeat_n(Cty::I64, pnames.len()));
        set_sig(&mut ctx, &*jmod, &ctys, &Cty::I64, p);
        if let Err(e) = compile_lambda(jmod, &mut ctx, &env, name, pnames, captures, body) {
            jmod.clear_context(&mut ctx);
            set_sig(&mut ctx, &*jmod, &ctys, &Cty::I64, p);
            stub_body(&mut ctx, false, &Cty::I64, p);
            failed.insert(name.clone(), e);
        }
        let id = env.fns[name].id;
        jmod.define_function(id, &mut ctx)
            .map_err(|e| format!("define `{name}`: {e}"))?;
        jmod.clear_context(&mut ctx);
    }

    // Compile the fn-value shims.
    for (target, shim) in &shim_list {
        let info = env.fns[target].clone();
        let mut ctys = vec![Cty::I64];
        ctys.extend(std::iter::repeat_n(Cty::I64, info.params.len()));
        set_sig(&mut ctx, &*jmod, &ctys, &Cty::I64, p);
        if let Err(e) = compile_fn_value_shim(jmod, &mut ctx, &info) {
            jmod.clear_context(&mut ctx);
            set_sig(&mut ctx, &*jmod, &ctys, &Cty::I64, p);
            stub_body(&mut ctx, false, &Cty::I64, p);
            failed.insert(shim.clone(), e);
        }
        let id = env.fns[shim].id;
        jmod.define_function(id, &mut ctx)
            .map_err(|e| format!("define `{shim}`: {e}"))?;
        jmod.clear_context(&mut ctx);
    }

    // Compile system bodies (params bound to 0 — no resource providers yet).
    for (s, key) in &system_list {
        set_sig(&mut ctx, &*jmod, &[], &Cty::I64, p);
        let pnames: Vec<String> = s.params.iter().map(|p| p.name.name.clone()).collect();
        if let Err(e) = compile_system(jmod, &mut ctx, &env, &pnames, &s.name.name, &s.body) {
            jmod.clear_context(&mut ctx);
            set_sig(&mut ctx, &*jmod, &[], &Cty::I64, p);
            stub_body(&mut ctx, false, &Cty::I64, p);
            failed.insert(key.clone(), e);
        }
        let id = env.fns[key].id;
        jmod.define_function(id, &mut ctx)
            .map_err(|e| format!("define `{key}`: {e}"))?;
        jmod.clear_context(&mut ctx);
    }

    // The `on_enter` thunks: restrict, run, clear.
    for (tkey, target, state) in &thunks {
        set_sig(&mut ctx, &*jmod, &[], &Cty::I64, p);
        {
            let mut fb_ctx = FunctionBuilderContext::new();
            let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
            let entry = b.create_block();
            b.append_block_params_for_function_params(entry);
            b.switch_to_block(entry);
            b.seal_block(entry);
            let enter = jmod.declare_func_in_func(env.hosts["restrict_enter"], b.func);
            let kv = b.ins().iconst(types::I64, *state);
            b.ins().call(enter, &[kv]);
            let sysf = jmod.declare_func_in_func(env.fns[target].id, b.func);
            b.ins().call(sysf, &[]);
            let clear = jmod.declare_func_in_func(env.hosts["restrict_clear"], b.func);
            b.ins().call(clear, &[]);
            let zero = b.ins().iconst(types::I64, 0);
            b.ins().return_(&[zero]);
            b.finalize();
        }
        let id = env.fns[tkey].id;
        jmod.define_function(id, &mut ctx)
            .map_err(|e| format!("define `{tkey}`: {e}"))?;
        jmod.clear_context(&mut ctx);
    }

    Ok((env, failed))
}

/// The state key an `on_enter` system restricts to, if it declares one.
///
/// `None` for every other system, which is what keeps the thunk - and its two
/// host calls per tick - off the systems that do not need it.
fn on_enter_key(s: &aurora_ast::SystemDecl, enums: &HashMap<String, EnumLayout>) -> Option<i64> {
    for sched in &s.schedule {
        let aurora_ast::SysSched::OnEnter(p) = sched else {
            continue;
        };
        let (ety, variant) = p.split_tail()?;
        // A state the check would have refused: no enum, or no such variant.
        // Silently not restricting would be the worst of both - the system would
        // run every tick - but this is unreachable in a program that passed
        // `check`, and codegen is not where that diagnostic belongs.
        let layout = enums.get(&ety)?;
        layout.variants.iter().position(|v| v.name == variant)?;
        return Some(comp_id(&format!("{ety}::{variant}")));
    }
    None
}

fn import(jmod: &mut dyn Module, name: &str, params: &[Type], ret: Option<Type>) -> FuncId {
    let mut sig = jmod.make_signature();
    for &p in params {
        sig.params.push(AbiParam::new(p));
    }
    if let Some(r) = ret {
        sig.returns.push(AbiParam::new(r));
    }
    jmod.declare_function(name, Linkage::Import, &sig)
        .expect("declare host import")
}

fn set_sig(ctx: &mut codegen::Context, jmod: &dyn Module, params: &[Cty], ret: &Cty, ptr: Type) {
    let sret = is_aggregate(ret);
    ctx.func.signature = jmod.make_signature();
    if sret {
        ctx.func.signature.params.push(AbiParam::new(ptr));
    }
    for c in params {
        ctx.func.signature.params.push(AbiParam::new(c.clif(ptr)));
    }
    ctx.func
        .signature
        .returns
        .push(AbiParam::new(if sret { ptr } else { ret.clif(ptr) }));
}

fn compile_body(
    jmod: &mut dyn Module,
    ctx: &mut codegen::Context,
    f: &aurora_ast::FnDecl,
    env: &Env,
    self_cty: Option<&Cty>,
    sret: bool,
    ret_cty: &Cty,
) -> Result<(), String> {
    let mut fb_ctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);

    let mut locals = Locals {
        scope: HashMap::new(),
        arenas: Vec::new(),
        defers: Vec::new(),
        sret: None,
        epilogue: None,
        epilogue_used: false,
        loops: Vec::new(),
        query_depth: 0,
        cur_entity: None,
        // THE ENCLOSING FUNCTION, so the write trace never records an empty
        // writer. `stage(..)` overwrites this with the system name below.
        system_name: f.name.name.clone(),
    };
    if sret {
        // Record the caller's result slot so early returns can copy into it.
        locals.sret = Some((b.block_params(entry)[0], ret_cty.clone()));
    }
    let mut pi = if sret { 1 } else { 0 }; // leading sret pointer if aggregate return
                                           // Method receiver: bind `self` (a pointer to the aggregate) as first param.
    if let Some(cty) = self_cty {
        let var = b.declare_var(cty.clif(env.ptr_ty));
        b.def_var(var, b.block_params(entry)[pi]);
        locals.scope.insert("self".into(), (var, cty.clone()));
        pi += 1;
    }
    for p in &f.params {
        if let aurora_ast::Param::Normal { name, ty, .. } = p {
            let cty = env.cty(&ty.kind);
            let var = b.declare_var(cty.clif(env.ptr_ty));
            b.def_var(var, b.block_params(entry)[pi]);
            locals.scope.insert(name.name.clone(), (var, cty));
            pi += 1;
        }
    }
    b.seal_block(entry);

    // Four blocks: entry -> preamble -> body -> epilogue.
    //
    // Whether this function needs the value stack is only known once its body
    // has been lowered - that is when `alloc` meets an aggregate too large for a
    // frame - but the `enter` call has to run ahead of the body. So the block
    // holding it is filled LAST, once the answer is known, rather than predicted
    // by a separate pre-pass that could drift out of step with the allocator it
    // is trying to predict.
    //
    // That late-filled block cannot be `entry` itself. Cranelift appends a block
    // to the layout when its first instruction is inserted, and the verifier
    // requires the layout's first block to carry the function's parameters - so
    // an `entry` left empty until the end gets overtaken by `body` and loses
    // them. `entry` is therefore terminated straight away, and `preamble`, whose
    // position in the layout is irrelevant, is the one filled late.
    let preamble = b.create_block();
    let body = b.create_block();
    let epilogue = b.create_block();
    let ret_ty = if sret {
        env.ptr_ty
    } else {
        ret_cty.clif(env.ptr_ty)
    };
    b.append_block_param(epilogue, ret_ty);
    locals.epilogue = Some(epilogue);

    b.ins().jump(preamble, &[]);
    b.seal_block(preamble);

    b.switch_to_block(body);
    // Push a debugger call frame on entry; report parameters too.
    emit_dbg_enter(jmod, &mut b, env, &f.name.name);
    emit_prof_enter(jmod, &mut b, env, &f.name.name);
    if env.debug {
        for p in &f.params {
            if let aurora_ast::Param::Normal { name, ty, .. } = p {
                let cty = env.cty(&ty.kind);
                let (var, _) = locals.scope[&name.name];
                let v = b.use_var(var);
                emit_dbg_value(jmod, &mut b, env, &name.name, v, &cty);
            }
        }
    }

    *env.pending_vstack.borrow_mut() = Some(Vec::new());

    // An aggregate argument is passed as a pointer to the caller's storage, so
    // without this the callee's `p.x = 1` would reach back and rewrite the
    // caller's variable - action at a distance with nothing at either the call
    // or the signature to warn you. A parameter is a VALUE: take the copy here,
    // once, at the top of the body.
    //
    // `&T` / `&mut T` opt out: there the sharing is the point, and it is written
    // down at both ends. `self` opts out too - a method receiver is a reference,
    // which is the whole reason `c.bump()` can change `c`.
    //
    // Deliberately unconditional rather than "only when the body writes to it".
    // A write-detecting scan that misses one construct reintroduces the aliasing
    // silently, in exactly the cases nobody tests; a copy that is never read
    // costs a memcpy of a value small enough to pass by value in the first
    // place. This runs after `pending_vstack` is armed so a large parameter
    // takes its copy from the value stack rather than the frame.
    for p in &f.params {
        if let aurora_ast::Param::Normal { name, ty, .. } = p {
            let cty = env.cty(&ty.kind);
            if !is_aggregate(&cty) || is_reference_ty(&ty.kind) {
                continue;
            }
            let (var, _) = locals.scope[&name.name];
            let incoming = b.use_var(var);
            let own = alloc(&mut b, env, agg_slots(env, &cty));
            copy_agg(&mut b, env, own, 0, incoming, &cty);
            b.def_var(var, own);
        }
    }

    let term = tr_block(jmod, &mut b, &mut locals, env, f.body.as_ref().unwrap())?;
    let pending = env.pending_vstack.borrow_mut().take().unwrap_or_default();
    if let Term::Val(v, _) = term {
        // The value falling out of the body is just another way to reach the
        // exit, so it takes the same path as an explicit `return`.
        b.ins().jump(epilogue, &[v.into()]);
        locals.epilogue_used = true;
    }
    let used_vstack = !pending.is_empty();

    // `preamble` was left open for exactly this: the value-stack frame is pushed,
    // and this activation's buffers taken from it, only by the functions that
    // turned out to need one.
    b.switch_to_block(preamble);
    emit_vstack_frame(jmod, &mut b, env, &pending);
    b.ins().jump(body, &[]);
    b.seal_block(body);

    b.switch_to_block(epilogue);
    b.seal_block(epilogue);
    if locals.epilogue_used {
        let rv = b.block_params(epilogue)[0];
        emit_dbg_leave(jmod, &mut b, env);
        emit_prof_exit(jmod, &mut b, env);
        if sret {
            // Copy the aggregate result into the caller's slot. Emitted once
            // here rather than at every `return`, which for a large struct is
            // the difference between one memcpy and one per return site.
            let sret_ptr = b.block_params(entry)[0];
            copy_bytes(&mut b, env, sret_ptr, rv, byte_size(env, ret_cty));
            // Pop the frame AFTER the copy: `rv` may point into the value
            // stack, and `leave` invalidates everything this call allocated.
            if used_vstack {
                emit_vstack_leave(jmod, &mut b, env);
            }
            b.ins().return_(&[sret_ptr]);
        } else {
            if used_vstack {
                emit_vstack_leave(jmod, &mut b, env);
            }
            b.ins().return_(&[rv]);
        }
    } else {
        // Unreachable: every path diverged. Fill it with a self-contained
        // terminator - referencing `entry`'s params here would be a use with no
        // dominating definition, since no path arrives.
        let z = if ret_ty == types::F64 {
            b.ins().f64const(0.0)
        } else if ret_ty == types::F32 {
            b.ins().f32const(0.0)
        } else {
            b.ins().iconst(ret_ty, 0)
        };
        b.ins().return_(&[z]);
    }
    b.finalize();
    Ok(())
}

/// Compile a lambda-lifted closure (no captures): i64 params -> i64 body.
/// The body of a named function's value shim: unpack, call, repack.
///
/// Slot 0 is the environment pointer the closure convention always passes and a
/// named function has none, so it is ignored. Every other slot arrives as raw
/// i64 bits and is reinterpreted to the parameter's real type - which is what
/// makes an `f64` parameter survive the trip - and the result goes back the same
/// way.
///
/// There is no user code here, so nothing can fail to lower: the shim is a
/// translation between two calling conventions.
fn compile_fn_value_shim(
    jmod: &mut dyn Module,
    ctx: &mut codegen::Context,
    info: &FnInfo,
) -> Result<(), String> {
    let mut fb_ctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    b.seal_block(entry);
    let mut argv = Vec::with_capacity(info.params.len());
    for (i, pc) in info.params.iter().enumerate() {
        let raw = b.block_params(entry)[1 + i];
        argv.push(from_i64_bits(&mut b, raw, pc));
    }
    let fref = jmod.declare_func_in_func(info.id, b.func);
    let call = b.ins().call(fref, &argv);
    let ret = b.inst_results(call)[0];
    let raw = to_i64_bits(&mut b, ret, &info.ret);
    b.ins().return_(&[raw]);
    b.finalize();
    Ok(())
}

fn compile_lambda(
    jmod: &mut dyn Module,
    ctx: &mut codegen::Context,
    env: &Env,
    name: &str,
    pnames: &[String],
    captures: &[String],
    body: &Expr,
) -> Result<(), String> {
    // A typed signature (recorded at the construction site) means this closure
    // involves `f64`: params/captures arrive as raw i64 slots and are
    // reinterpreted to their real type, and the result is returned as i64 bits.
    // Without one, the plain all-i64 convention applies.
    let sig = env.closure_sigs.borrow().get(name).cloned();
    let mut fb_ctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let mut locals = Locals {
        scope: HashMap::new(),
        arenas: Vec::new(),
        defers: Vec::new(),
        sret: None,
        epilogue: None,
        epilogue_used: false,
        loops: Vec::new(),
        query_depth: 0,
        cur_entity: None,
        system_name: name.to_string(),
    };
    // Param 0 is the env pointer; load each captured value from it.
    let env_ptr = b.block_params(entry)[0];
    for (i, cap) in captures.iter().enumerate() {
        let cty = sig
            .as_ref()
            .map(|s| s.captures[i].clone())
            .unwrap_or(Cty::I64);
        let raw = load_at(&mut b, env_ptr, i, types::I64);
        let v = from_i64_bits(&mut b, raw, &cty);
        let var = b.declare_var(cty.clif(env.ptr_ty));
        b.def_var(var, v);
        locals.scope.insert(cap.clone(), (var, cty));
    }
    for (i, pn) in pnames.iter().enumerate() {
        let cty = sig
            .as_ref()
            .map(|s| s.params[i].clone())
            .unwrap_or(Cty::I64);
        let raw = b.block_params(entry)[1 + i];
        let v = from_i64_bits(&mut b, raw, &cty);
        let var = b.declare_var(cty.clif(env.ptr_ty));
        b.def_var(var, v);
        locals.scope.insert(pn.clone(), (var, cty));
    }
    b.seal_block(entry);
    // Same block shape as `compile_body`: a closure body lowers arbitrary user
    // code, so it can put an aggregate on the value stack and needs the same
    // bracketing, and `entry` must be terminated now to keep its place at the
    // head of the layout.
    let preamble = b.create_block();
    let body_blk = b.create_block();
    let epilogue = b.create_block();
    b.append_block_param(epilogue, types::I64);
    locals.epilogue = Some(epilogue);

    b.ins().jump(preamble, &[]);
    b.seal_block(preamble);

    b.switch_to_block(body_blk);
    *env.pending_vstack.borrow_mut() = Some(Vec::new());
    let term = tr_expr(jmod, &mut b, &mut locals, env, body)?;
    let pending = env.pending_vstack.borrow_mut().take().unwrap_or_default();
    if let Term::Val(v, vty) = term {
        // Return as raw i64 bits (the signature's return is i64).
        let raw = to_i64_bits(&mut b, v, &vty);
        b.ins().jump(epilogue, &[raw.into()]);
        locals.epilogue_used = true;
    }
    let used_vstack = !pending.is_empty();

    b.switch_to_block(preamble);
    emit_vstack_frame(jmod, &mut b, env, &pending);
    b.ins().jump(body_blk, &[]);
    b.seal_block(body_blk);

    b.switch_to_block(epilogue);
    b.seal_block(epilogue);
    if locals.epilogue_used {
        let rv = b.block_params(epilogue)[0];
        if used_vstack {
            emit_vstack_leave(jmod, &mut b, env);
        }
        b.ins().return_(&[rv]);
    } else {
        let z = b.ins().iconst(types::I64, 0);
        b.ins().return_(&[z]);
    }
    b.finalize();
    Ok(())
}

/// Compile a system body (zero-arg; named params bound to 0).
fn compile_system(
    jmod: &mut dyn Module,
    ctx: &mut codegen::Context,
    env: &Env,
    pnames: &[String],
    sys_name: &str,
    body: &Block,
) -> Result<(), String> {
    let mut fb_ctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
    let entry = b.create_block();
    b.switch_to_block(entry);
    b.seal_block(entry);
    let mut locals = Locals {
        scope: HashMap::new(),
        arenas: Vec::new(),
        defers: Vec::new(),
        sret: None,
        epilogue: None,
        epilogue_used: false,
        loops: Vec::new(),
        query_depth: 0,
        cur_entity: None,
        system_name: sys_name.to_string(),
    };
    for pn in pnames {
        let var = b.declare_var(types::I64);
        let zero = b.ins().iconst(types::I64, 0);
        b.def_var(var, zero);
        locals.scope.insert(pn.clone(), (var, Cty::I64));
    }
    // A system body is user code too, so it gets the same value-stack
    // bracketing as a function and a closure.
    let preamble = b.create_block();
    let body_blk = b.create_block();
    let epilogue = b.create_block();
    b.append_block_param(epilogue, types::I64);
    locals.epilogue = Some(epilogue);

    b.ins().jump(preamble, &[]);
    b.seal_block(preamble);

    b.switch_to_block(body_blk);
    *env.pending_vstack.borrow_mut() = Some(Vec::new());
    let term = tr_block(jmod, &mut b, &mut locals, env, body)?;
    let pending = env.pending_vstack.borrow_mut().take().unwrap_or_default();
    if let Term::Val(v, _) = term {
        b.ins().jump(epilogue, &[v.into()]);
        locals.epilogue_used = true;
    }
    let used_vstack = !pending.is_empty();

    b.switch_to_block(preamble);
    emit_vstack_frame(jmod, &mut b, env, &pending);
    b.ins().jump(body_blk, &[]);
    b.seal_block(body_blk);

    b.switch_to_block(epilogue);
    b.seal_block(epilogue);
    if locals.epilogue_used {
        let rv = b.block_params(epilogue)[0];
        if used_vstack {
            emit_vstack_leave(jmod, &mut b, env);
        }
        b.ins().return_(&[rv]);
    } else {
        let z = b.ins().iconst(types::I64, 0);
        b.ins().return_(&[z]);
    }
    b.finalize();
    Ok(())
}

fn stub_body(ctx: &mut codegen::Context, sret: bool, ret_cty: &Cty, ptr: Type) {
    let mut fb_ctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    b.seal_block(entry);
    let ret = if sret {
        b.block_params(entry)[0] // return the caller's sret pointer
    } else if *ret_cty == Cty::F32 {
        b.ins().f32const(0.0)
    } else if *ret_cty == Cty::F64 {
        b.ins().f64const(0.0)
    } else {
        b.ins()
            .iconst(if ret_cty.is_scalar() { types::I64 } else { ptr }, 0)
    };
    b.ins().return_(&[ret]);
    b.finalize();
}

/// A compiled entry point, BORROWED from the [`Jit`] whose code it is in.
///
/// The lifetime is the whole point. `Jit` frees its `JITModule` in `Drop`, so a
/// function address that outlived the Jit would be a call into unmapped memory -
/// and that obligation used to live in a comment beside a bare `*const u8`.
/// Here the borrow checker holds it.
struct Entry<'jit> {
    ptr: *const u8,
    arity: usize,
    _owner: std::marker::PhantomData<&'jit Jit>,
}

pub struct Jit {
    /// `Option` only so `Drop` can take the module BY VALUE:
    /// `JITModule::free_memory` consumes it, and it is the only way
    /// `cranelift-jit` releases the code and data it mapped.
    ///
    /// Nothing ever observes the `None` state - `module()` is the only reader
    /// and `drop` is the only writer - so this is a move-out marker, not a
    /// nullable field.
    module: Option<JITModule>,
    env: Env,
    failed: HashMap<String, String>,
}

impl Drop for Jit {
    /// Give the JIT's code and data memory back.
    ///
    /// Without this every `build()` leaked: LSan named `build_inner` in 169 leak
    /// stacks, 1.9 MB in aurora-codegen's own lib test binary and about 4 KB per
    /// module in every codegen integration binary. Unbounded for anything that
    /// compiles more than once - a language server, hot reload, a tool walking a
    /// directory of programs.
    ///
    /// # Safety
    /// `free_memory` requires that no compiled function is called afterwards.
    /// That is what [`Entry`]'s lifetime enforces: no address escapes a `&self`
    /// method, so none can outlive the `Jit` being dropped here.
    fn drop(&mut self) {
        if let Some(m) = self.module.take() {
            unsafe { m.free_memory() };
        }
    }
}

impl Jit {
    /// The address of a compiled all-`i64` (or all-`f64`) entry point, borrowed
    /// from this `Jit`.
    fn entry_ptr(&self, name: &str, want_int: bool) -> Result<Entry<'_>, String> {
        if let Some(reason) = self.failed.get(name) {
            return Err(format!("`{name}` did not compile: {reason}"));
        }
        let info = self
            .env
            .fns
            .get(name)
            .ok_or_else(|| format!("`{name}` was not compiled (not a scalar function?)"))?;
        let ok = if want_int {
            info.ret == Cty::I64 && info.params.iter().all(|t| *t == Cty::I64)
        } else {
            info.ret == Cty::F64 && info.params.iter().all(|t| *t == Cty::F64)
        };
        if !ok {
            return Err(format!(
                "`{name}` is not callable through this entry helper"
            ));
        }
        Ok(Entry {
            ptr: self.module().get_finalized_function(info.id),
            arity: info.params.len(),
            _owner: std::marker::PhantomData,
        })
    }

    /// The module, which is only ever `None` inside `drop`.
    fn module(&self) -> &JITModule {
        self.module
            .as_ref()
            .expect("the JIT module is taken only by Drop")
    }

    pub fn call_i64(&self, name: &str, args: &[i64]) -> Result<i64, String> {
        let Entry { ptr, arity, .. } = self.entry_ptr(name, true)?;
        if args.len() != arity {
            return Err(format!("`{name}` expects {arity} args, got {}", args.len()));
        }
        // SAFETY: verified all-i64 signature of `arity` params.
        unsafe {
            Ok(match args {
                [] => std::mem::transmute::<*const u8, extern "C" fn() -> i64>(ptr)(),
                [a] => std::mem::transmute::<*const u8, extern "C" fn(i64) -> i64>(ptr)(*a),
                [a, b] => {
                    std::mem::transmute::<*const u8, extern "C" fn(i64, i64) -> i64>(ptr)(*a, *b)
                }
                [a, b, c] => std::mem::transmute::<*const u8, extern "C" fn(i64, i64, i64) -> i64>(
                    ptr,
                )(*a, *b, *c),
                _ => return Err("JIT entry supports up to 3 args".into()),
            })
        }
    }

    pub fn call_f64(&self, name: &str, args: &[f64]) -> Result<f64, String> {
        let Entry { ptr, arity, .. } = self.entry_ptr(name, false)?;
        if args.len() != arity {
            return Err(format!("`{name}` expects {arity} args, got {}", args.len()));
        }
        // SAFETY: verified all-f64 signature of `arity` params.
        unsafe {
            Ok(match args {
                [] => std::mem::transmute::<*const u8, extern "C" fn() -> f64>(ptr)(),
                [a] => std::mem::transmute::<*const u8, extern "C" fn(f64) -> f64>(ptr)(*a),
                [a, b] => {
                    std::mem::transmute::<*const u8, extern "C" fn(f64, f64) -> f64>(ptr)(*a, *b)
                }
                [a, b, c] => std::mem::transmute::<*const u8, extern "C" fn(f64, f64, f64) -> f64>(
                    ptr,
                )(*a, *b, *c),
                _ => return Err("JIT entry supports up to 3 args".into()),
            })
        }
    }

    pub fn compiled(&self, name: &str) -> bool {
        self.env.fns.contains_key(name) && !self.failed.contains_key(name)
    }

    /// The specific reason a function failed to compile to native code, if it
    /// did — so callers can report *why* instead of a generic "codegen gap".
    pub fn compile_error(&self, name: &str) -> Option<&str> {
        self.failed.get(name).map(|s| s.as_str())
    }

    /// Every function/lambda/system that failed to compile, name -> reason.
    ///
    /// A failed body is replaced with a stub that returns 0, so a non-empty map
    /// means the program would silently compute nothing for those functions.
    /// Anything that RUNS the program must refuse instead: the same rule
    /// `build_object`'s failure map enforces for `aurorac build`.
    pub fn failures(&self) -> &HashMap<String, String> {
        &self.failed
    }
}

struct Locals {
    scope: HashMap<String, (Variable, Cty)>,
    /// Named arenas in scope, innermost last: the name, the SSA value holding
    /// its runtime region id, and the mark taken on entry.
    ///
    /// `#tmp e` resolves against this, so a named region is a name looked up in
    /// a scope exactly like a local is - and an unresolved one is a compile
    /// error rather than an allocation in some arbitrary region.
    ///
    /// The mark is what a `return` or a `break` out of the block has to release,
    /// exactly as an open query loop has to be closed: a scope that gives its
    /// memory back only on the happy path is a leak with extra steps.
    arenas: Vec<(String, Value, Value)>,
    /// `defer <expr>` statements still owed, innermost-block last.
    ///
    /// A defer runs when the scope it was written in EXITS, on every path out -
    /// normal completion, `break`, `continue` and `return` - and in LIFO order,
    /// exactly like `arenas` above, which is the same shape of obligation. It
    /// used to be a hard backend error, so `defer` was a keyword with a grammar
    /// production that no compiled program could contain.
    defers: Vec<Expr>,
    /// For an sret (aggregate-returning) function: the caller's result pointer
    /// and the return type, so an early `return <aggregate>` can copy into it.
    sret: Option<(Value, Cty)>,
    /// The single exit block. Every `return` jumps here carrying its value
    /// rather than emitting its own `return_`, so the sret copy, the debug and
    /// profile hooks, and the value-stack `leave` are emitted exactly once per
    /// function and cannot be missed on some path.
    epilogue: Option<cranelift::prelude::Block>,
    /// Whether any path actually reaches the epilogue. A body that diverges on
    /// every path leaves it unreachable, and an unreachable block must not
    /// reference values defined in `entry` - there is no path for `entry` to
    /// dominate it along.
    epilogue_used: bool,
    /// Stack of enclosing loops so `break`/`continue` know where to jump. The
    /// innermost loop is last. `continue_to` is the loop's latch (the increment
    /// step for `for`, the condition header for `while`/`loop`); `break_to` is
    /// the exit block. `cont_used` records whether `continue` actually targeted
    /// this loop, so a `for`'s step block isn't left as a dead block.
    loops: Vec<LoopFrame>,
    /// How many query loops are open at this point in the function being
    /// lowered. See `end_queries`.
    query_depth: usize,
    /// The system currently being lowered, or "" for a plain function. The
    /// write trace records it, and it is known statically: codegen is compiling
    /// that system when it emits the store.
    system_name: String,
    /// The entity id bound by the INNERMOST open query loop, if any.
    ///
    /// The loop reads the entity array once before iterating - that is the
    /// optimisation this backend exists around - so the id is a live value
    /// inside the loop and unreachable from anywhere that did not lower it. The
    /// trace needs it at the store site, which is in `assign`, several frames
    /// away. Saved and restored around the body so a nested query does not leave
    /// the outer loop's writes attributed to an inner entity.
    cur_entity: Option<Value>,
}

#[derive(Clone)]
struct LoopFrame {
    // cranelift IR blocks (the bare `Block` name resolves to `aurora_ast::Block`).
    continue_to: cranelift::prelude::Block,
    break_to: cranelift::prelude::Block,
    cont_used: std::rc::Rc<std::cell::Cell<bool>>,
    /// How many query loops were open when this loop was entered.
    ///
    /// A query loop owns a match set on a runtime stack, and it must be closed
    /// on every path out. `break`ing to a loop OUTSIDE a query loop skips that
    /// query loop's exit block, so the difference between this and the current
    /// depth is how many sets the jump has to close on its way.
    query_depth: usize,
    /// Lexical arenas open when this loop was entered, so a `break`/`continue`
    /// releases exactly those opened inside it - the same reasoning as
    /// `query_depth`, for the same class of leak.
    arena_depth: usize,
    /// Defers owed when this loop was entered, so `break`/`continue` runs
    /// exactly those written inside it - same reasoning as `arena_depth`.
    defer_depth: usize,
    /// Where `break <expr>` puts the loop's value, and its type.
    ///
    /// `Some` only for a `loop { .. }` whose body contains a value-bearing
    /// `break` - a `while`/`for` completes without one, so it has no value to
    /// carry (the interpreter agrees: `while` yields Unit, `loop` yields the
    /// break value). Before this existed the loop's result was a hardcoded
    /// `iconst 0` and `let v = loop { break 77 }` compiled to 0.
    value: Option<(Variable, Cty)>,
    /// Is this loop itself a query loop?
    ///
    /// If it is, its own exit block closes its set - so a `break` TO it must
    /// close everything opened since, and not that one as well. Getting this
    /// wrong is a double pop, which the runtime's balance assertion catches
    /// immediately and which it did.
    is_query: bool,
}

/// The first value-bearing `break` that belongs to THIS loop.
///
/// A `break` inside a NESTED loop belongs to that loop, and one inside a closure
/// body belongs to a loop in the closure, so neither is descended into. Built on
/// `aurora_ast::visit`, which has no catch-all arm - a new expression form
/// therefore cannot hide a `break` from this without breaking the build.
fn first_break_value(body: &Block) -> Option<&Expr> {
    struct Find<'a> {
        found: Option<&'a Expr>,
    }
    impl<'a> aurora_ast::Visitor<'a> for Find<'a> {
        fn visit_expr(&mut self, e: &'a Expr) {
            if self.found.is_some() {
                return;
            }
            match &e.kind {
                ExprKind::Break(Some(x)) => self.found = Some(x),
                ExprKind::Loop(_)
                | ExprKind::While { .. }
                | ExprKind::For { .. }
                | ExprKind::Closure { .. } => {}
                _ => aurora_ast::visit::walk_expr(self, e),
            }
        }
    }
    let mut f = Find { found: None };
    aurora_ast::Visitor::visit_block(&mut f, body);
    f.found
}

/// Trap codes for the aborts this backend emits. The host function called just
/// before each one exits the process, so the trap itself is unreachable - it is
/// the terminator the block still needs. Naming them means a disassembly says
/// WHICH abort a `ud2` belongs to.
const TRAP_NO_MATCH: TrapCode = match TrapCode::user(1) {
    Some(t) => t,
    None => TrapCode::HEAP_OUT_OF_BOUNDS,
};
const TRAP_OVERFLOW: TrapCode = match TrapCode::user(2) {
    Some(t) => t,
    None => TrapCode::HEAP_OUT_OF_BOUNDS,
};

/// Close `n` open query loops, innermost first.
///
/// Emitted on every path that leaves a query loop other than its own exit block:
/// a `return` from inside one, or a `break` to a loop outside it. Without this
/// the runtime's match-set stack is left with the inner loop's entities on top,
/// and the enclosing loop reads the wrong entities for the rest of its run.
fn end_queries(m: &mut dyn Module, b: &mut FunctionBuilder, env: &Env, n: usize) {
    if n == 0 {
        return;
    }
    let qend = m.declare_func_in_func(env.hosts["query_end"], b.func);
    for _ in 0..n {
        b.ins().call(qend, &[]);
    }
}

/// Release every lexical arena opened since `from`, innermost first.
///
/// Called on the way out of a block AND on every early exit through it, for the
/// same reason `end_queries` is: a `return` from inside `arena tmp { .. }` still
/// has to give the arena back.
fn release_arenas(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    env: &Env,
    open: &[(String, Value, Value)],
    from: usize,
) {
    let rel = m.declare_func_in_func(env.hosts["region_release"], b.func);
    for (_, id, mark) in open[from..].iter().rev() {
        b.ins().call(rel, &[*id, *mark]);
    }
}

// --- memory helpers --------------------------------------------------------

/// Aggregates of at least this many bytes come from the value stack instead of
/// the machine frame.
///
/// The machine stack is the right home for small aggregates: the allocation is
/// free (it is just frame layout), the access is a fixed offset from `rsp`, and
/// there is no call. It stops being the right home once a frame grows large
/// enough to matter against a thread's stack reserve - and on Windows that is
/// 1 MB by default, with no on-demand growth. So the split is by size.
///
/// 4 KiB is one page: below it a frame is a rounding error against any thread
/// stack, and above it a handful of nested calls can plausibly exhaust one.
/// Every allocation this catches is already big enough that the two calls
/// bracketing the function are noise next to touching the memory itself.
const VSTACK_THRESHOLD: u32 = 4096;

/// Allocate `slots` 8-byte slots with the lifetime of the current call; return
/// a pointer to slot 0.
fn alloc(b: &mut FunctionBuilder, env: &Env, slots: usize) -> Value {
    let size = (slots as u32).max(1) * SLOT;
    if size >= VSTACK_THRESHOLD {
        if let Some(pending) = env.pending_vstack.borrow_mut().as_mut() {
            // Reserve a slot in the arena for this *site* and read the pointer
            // from a variable. The matching `vstack_alloc` call is emitted in
            // the preamble once the body has been lowered, so a site inside a
            // loop allocates once per activation rather than once per
            // iteration - exactly what the frame slot it replaces did.
            let var = b.declare_var(env.ptr_ty);
            pending.push((var, size));
            return b.use_var(var);
        }
        // No open function body to attach the preamble allocation to. Falling
        // back to a frame slot is the safe direction: it is what this always
        // did, and it cannot leak the arena.
    }
    let slot = b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, size, 3));
    b.ins().stack_addr(env.ptr_ty, slot, 0)
}

fn store_at(b: &mut FunctionBuilder, ptr: Value, index: usize, v: Value) {
    b.ins()
        .store(MemFlags::new(), v, ptr, (index as i32) * SLOT as i32);
}

fn load_at(b: &mut FunctionBuilder, ptr: Value, index: usize, ty: Type) -> Value {
    b.ins()
        .load(ty, MemFlags::new(), ptr, (index as i32) * SLOT as i32)
}

fn store_b(b: &mut FunctionBuilder, ptr: Value, off: u32, v: Value) {
    b.ins().store(MemFlags::new(), v, ptr, off as i32);
}

fn load_b(b: &mut FunctionBuilder, ptr: Value, off: u32, ty: Type) -> Value {
    b.ins().load(ty, MemFlags::new(), ptr, off as i32)
}

/// A pointer to byte offset `off` within the aggregate at `base`.
fn agg_ptr(b: &mut FunctionBuilder, base: Value, off: u32) -> Value {
    if off == 0 {
        base
    } else {
        b.ins().iadd_imm(base, off as i64)
    }
}

/// Copy an aggregate (`byte_size` bytes, 8-byte chunks) from `src` to `dst+off`.
fn copy_agg(b: &mut FunctionBuilder, env: &Env, dst: Value, off: u32, src: Value, cty: &Cty) {
    let dst = if off == 0 {
        dst
    } else {
        b.ins().iadd_imm(dst, off as i64)
    };
    copy_bytes(b, env, dst, src, byte_size(env, cty));
}

/// Copy `bytes` from `src` to `dst`.
///
/// This used to be an unrolled chain of 8-byte load/store pairs, which meant a
/// 235 KB aggregate emitted ~60,000 instructions at *every* copy site - the
/// dominant term in both compile time and binary size for a program with big
/// structs. `emit_small_memory_copy` keeps the inline moves for the small
/// aggregates that are the common case and drops to a libc call for the large
/// ones, so both ends of the range get the right code.
///
/// Overlap is permitted (`non_overlapping: false`, i.e. `memmove` semantics):
/// Aurora hands out interior pointers that can alias within a frame, and the
/// old forward-order loop was only accidentally correct for those.
fn copy_bytes(b: &mut FunctionBuilder, env: &Env, dst: Value, src: Value, bytes: u32) {
    if bytes == 0 {
        return;
    }
    b.emit_small_memory_copy(
        env.frontend,
        dst,
        src,
        bytes as u64,
        SLOT as u8,
        SLOT as u8,
        false,
        MemFlags::new(),
    );
}

// --- translation -----------------------------------------------------------

/// Emit `aurora_vstack_enter()` — push a value-stack frame mark.
fn emit_vstack_enter(m: &mut dyn Module, b: &mut FunctionBuilder, env: &Env) {
    let f = m.declare_func_in_func(env.hosts["vstack_enter"], b.func);
    b.ins().call(f, &[]);
}

/// Open this activation's value-stack frame and take every buffer the body
/// asked for, binding each to the variable its use site reads.
///
/// Emitted into the preamble, which runs exactly once per activation - so a
/// request made inside a loop yields one buffer reused across iterations, the
/// same as the frame slot it replaces, and recursion still gives every
/// activation its own. A function that asked for nothing emits nothing.
fn emit_vstack_frame(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    env: &Env,
    pending: &[(Variable, u32)],
) {
    if pending.is_empty() {
        return;
    }
    emit_vstack_enter(m, b, env);
    let f = m.declare_func_in_func(env.hosts["vstack_alloc"], b.func);
    for (var, size) in pending {
        let n = b.ins().iconst(types::I64, *size as i64);
        let call = b.ins().call(f, &[n]);
        let p = b.inst_results(call)[0];
        b.def_var(*var, p);
    }
}

/// Emit `aurora_vstack_leave()` — pop to the matching mark, freeing every
/// aggregate this activation put on the value stack in one step.
fn emit_vstack_leave(m: &mut dyn Module, b: &mut FunctionBuilder, env: &Env) {
    let f = m.declare_func_in_func(env.hosts["vstack_leave"], b.func);
    b.ins().call(f, &[]);
}

/// Emit `aurora_dbg_enter(name)` — push a debugger call frame for `func`.
fn emit_dbg_enter(m: &mut dyn Module, b: &mut FunctionBuilder, env: &Env, func: &str) {
    if !env.debug {
        return;
    }
    if let Ok((ptr, len)) = emit_str_data(m, b, env, func) {
        let f = m.declare_func_in_func(env.hosts["dbg_enter"], b.func);
        b.ins().call(f, &[ptr, len]);
    }
}

/// Emit `aurora_dbg_leave()` — pop the debugger's current call frame.
fn emit_dbg_leave(m: &mut dyn Module, b: &mut FunctionBuilder, env: &Env) {
    if !env.debug {
        return;
    }
    let f = m.declare_func_in_func(env.hosts["dbg_leave"], b.func);
    b.ins().call(f, &[]);
}

/// Emit `aurora_prof_enter(name)` at a function's entry (profiling builds).
fn emit_prof_enter(m: &mut dyn Module, b: &mut FunctionBuilder, env: &Env, func: &str) {
    if !env.profile {
        return;
    }
    if let Ok((ptr, len)) = emit_str_data(m, b, env, func) {
        let f = m.declare_func_in_func(env.hosts["prof_enter"], b.func);
        b.ins().call(f, &[ptr, len]);
    }
}

/// Emit `aurora_prof_exit()` at a function's exit (profiling builds).
fn emit_prof_exit(m: &mut dyn Module, b: &mut FunctionBuilder, env: &Env) {
    if !env.profile {
        return;
    }
    let f = m.declare_func_in_func(env.hosts["prof_exit"], b.func);
    b.ins().call(f, &[]);
}

/// Emit a `aurora_dbg_stmt(line)` call before a statement at source `line`.
fn emit_dbg_stmt(m: &mut dyn Module, b: &mut FunctionBuilder, env: &Env, line: u32) {
    if !env.debug || line == 0 {
        return;
    }
    let f = m.declare_func_in_func(env.hosts["dbg_stmt"], b.func);
    let ln = b.ins().iconst(types::I64, line as i64);
    b.ins().call(f, &[ln]);
}

/// Report a local `name` of type `cty` (value `val`) to the debugger. Scalars
/// are reported directly; aggregates are reported leaf-by-leaf with dotted /
/// indexed names (`v.x`, `t.0`, `a[2]`), so floats and nested data are visible.
fn emit_dbg_value(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    env: &Env,
    name: &str,
    val: Value,
    cty: &Cty,
) {
    if !env.debug {
        return;
    }
    match cty {
        Cty::I64 | Cty::Bool | Cty::Char => {
            if let Ok((ptr, len)) = emit_str_data(m, b, env, name) {
                let f = m.declare_func_in_func(env.hosts["dbg_var"], b.func);
                b.ins().call(f, &[ptr, len, val]);
            }
        }
        Cty::F32 | Cty::F64 => {
            let v = if *cty == Cty::F32 {
                b.ins().fpromote(types::F64, val)
            } else {
                val
            };
            if let Ok((ptr, len)) = emit_str_data(m, b, env, name) {
                let f = m.declare_func_in_func(env.hosts["dbg_var_f64"], b.func);
                b.ins().call(f, &[ptr, len, v]);
            }
        }
        Cty::Struct(sname) => {
            if let Some(fields) = env.structs.get(sname).cloned() {
                let mut off = 0u32;
                for (fname, fcty) in &fields {
                    emit_dbg_field(m, b, env, &format!("{name}.{fname}"), val, off, fcty);
                    off += byte_size(env, fcty);
                }
            }
        }
        Cty::Tuple(elems) => {
            let mut off = 0u32;
            for (idx, ecty) in elems.iter().enumerate() {
                emit_dbg_field(m, b, env, &format!("{name}.{idx}"), val, off, ecty);
                off += byte_size(env, ecty);
            }
        }
        Cty::Array(elem, n) => {
            let stride = byte_size(env, elem);
            for idx in 0..*n {
                emit_dbg_field(
                    m,
                    b,
                    env,
                    &format!("{name}[{idx}]"),
                    val,
                    idx as u32 * stride,
                    elem,
                );
            }
        }
        // Report an enum's active variant tag (slot 0) as an integer.
        Cty::Enum(_) => {
            let tag = load_b(b, val, 0, types::I64);
            if let Ok((ptr, len)) = emit_str_data(m, b, env, &format!("{name}.tag")) {
                let f = m.declare_func_in_func(env.hosts["dbg_var"], b.func);
                b.ins().call(f, &[ptr, len, tag]);
            }
        }
        // Trait objects / function values aren't decomposed for inspection.
        Cty::Dyn(_) => {}
        // Strings report their length; function values aren't inspected.
        Cty::Str => {
            let len = load_at(b, val, 1, types::I64);
            if let Ok((ptr, nlen)) = emit_str_data(m, b, env, &format!("{name}.len")) {
                let f = m.declare_func_in_func(env.hosts["dbg_var"], b.func);
                b.ins().call(f, &[ptr, nlen, len]);
            }
        }
        Cty::Fn(..) => {}
    }
}

/// Report one field/element at byte offset `off` from aggregate pointer `base`.
fn emit_dbg_field(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    env: &Env,
    name: &str,
    base: Value,
    off: u32,
    cty: &Cty,
) {
    if cty.is_scalar() {
        let v = load_b(b, base, off, cty.clif(env.ptr_ty));
        emit_dbg_value(m, b, env, name, v, cty);
    } else {
        let sub = if off == 0 {
            base
        } else {
            let o = b.ins().iconst(types::I64, off as i64);
            b.ins().iadd(base, o)
        };
        emit_dbg_value(m, b, env, name, sub, cty);
    }
}

fn tr_block(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    block: &Block,
) -> Result<Term, String> {
    // Proper lexical BLOCK SCOPING: names bound with `let` inside this block live only
    // for the block. Snapshot the scope on entry and restore it on exit, so block-local
    // bindings are dropped and any outer names they shadowed come back. Reassignments to
    // outer mutables (`x = ...`) go through the same Cranelift variable, so their values
    // still persist - only NAME resolution is unwound. A name declared inside a block and
    // referenced after it is now a compile error, as it should be.
    let outer = l.scope.clone();
    let ddepth = l.defers.len();
    let result = tr_block_inner(m, b, l, env, block, ddepth);
    // The obligations this block recorded are discharged (or, on a diverging
    // path, were discharged by whatever diverged). Either way they are no longer
    // owed, so the stack unwinds with the scope.
    l.defers.truncate(ddepth);
    l.scope = outer;
    result
}

fn tr_block_inner(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    block: &Block,
    ddepth: usize,
) -> Result<Term, String> {
    for stmt in &block.stmts {
        if env.debug {
            let span = match stmt {
                Stmt::Let(s) => s.init.as_ref().map(|e| e.span).unwrap_or(s.pat.span),
                Stmt::Defer(e) | Stmt::Expr(e) => e.span,
            };
            emit_dbg_stmt(m, b, env, env.line_of(span.lo));
        }
        match stmt {
            Stmt::Let(let_stmt) => {
                let mut init = match &let_stmt.init {
                    Some(e) => val(m, b, l, env, e)?,
                    None => (b.ins().iconst(types::I64, 0), Cty::I64),
                };
                // Binding an aggregate that someone else can still name has to
                // take a copy, or the two names share storage forever.
                if is_aggregate(&init.1) {
                    let fresh = match &let_stmt.init {
                        Some(e) => produces_fresh_storage(&e.kind),
                        None => true,
                    };
                    if !fresh {
                        let own = alloc(b, env, agg_slots(env, &init.1));
                        copy_agg(b, env, own, 0, init.0, &init.1);
                        init.0 = own;
                    }
                }
                // Report a simple binding (scalar or aggregate) to the debugger.
                if env.debug {
                    if let PatKind::Binding { name, .. } = &let_stmt.pat.kind {
                        emit_dbg_value(m, b, env, &name.name, init.0, &init.1);
                    }
                }
                bind_let(b, l, env, &let_stmt.pat, init)?;
            }
            Stmt::Expr(e) => {
                if let ExprKind::If(ifx) = &e.kind {
                    tr_stmt_if(m, b, l, env, ifx)?;
                    continue;
                }
                if let Term::Diverged = tr_expr(m, b, l, env, e)? {
                    return Ok(Term::Diverged);
                }
            }
            // Recorded, not emitted: a `defer` runs when the SCOPE exits, on
            // every path out, which is below and in `break`/`continue`/`return`.
            Stmt::Defer(e) => l.defers.push(e.clone()),
        }
    }
    // The tail is evaluated FIRST and the defers run after it, so a defer can
    // clean up something the block's value was computed from.
    let term = match &block.tail {
        Some(e) => {
            if env.debug {
                emit_dbg_stmt(m, b, env, env.line_of(e.span.lo));
            }
            // An `if` without `else` in tail position is a statement, not a value
            // (it has no `else` branch to produce one), so lower it as such.
            if let ExprKind::If(ifx) = &e.kind {
                if ifx.else_branch.is_none() {
                    tr_stmt_if(m, b, l, env, ifx)?;
                    Term::Val(b.ins().iconst(types::I64, 0), Cty::I64)
                } else {
                    tr_expr(m, b, l, env, e)?
                }
            } else {
                tr_expr(m, b, l, env, e)?
            }
        }
        None => Term::Val(b.ins().iconst(types::I64, 0), Cty::I64),
    };
    // A diverging tail already left through `return`/`break`/`continue`, and
    // each of those ran the defers it was leaving.
    if let Term::Val(..) = term {
        run_defers(m, b, l, env, ddepth)?;
    }
    Ok(term)
}

/// Emit every `defer` owed above `depth`, innermost first (LIFO).
///
/// The stack is NOT truncated: this only emits code onto the path being lowered,
/// and other paths out of the same scope still owe the same obligations.
fn run_defers(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    depth: usize,
) -> Result<(), String> {
    if l.defers.len() <= depth {
        return Ok(());
    }
    let owed: Vec<Expr> = l.defers[depth..].iter().rev().cloned().collect();
    for e in &owed {
        tr_expr(m, b, l, env, e)?;
    }
    Ok(())
}

/// Bind a `let` pattern (a simple name or a tuple destructure).
fn bind_let(
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    pat: &Pat,
    (v, cty): (Value, Cty),
) -> Result<(), String> {
    match &pat.kind {
        PatKind::Binding { name, .. } => {
            let var = b.declare_var(cty.clif(env.ptr_ty));
            b.def_var(var, v);
            l.scope.insert(name.name.clone(), (var, cty));
            Ok(())
        }
        PatKind::Tuple(pats) => {
            let Cty::Tuple(elems) = &cty else {
                return Err("tuple pattern requires a tuple value (JIT)".into());
            };
            for (i, p) in pats.iter().enumerate() {
                let ety = elems[i].clone();
                let ev = load_at(b, v, i, ety.clif(env.ptr_ty));
                bind_let(b, l, env, p, (ev, ety))?;
            }
            Ok(())
        }
        PatKind::Wild => Ok(()),
        _ => Err("unsupported let-pattern in JIT".into()),
    }
}

fn tr_stmt_if(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    ifx: &aurora_ast::IfExpr,
) -> Result<(), String> {
    let (cond, _) = val(m, b, l, env, &ifx.cond)?;
    let then_b = b.create_block();
    let cont_b = b.create_block();
    let else_b = if ifx.else_branch.is_some() {
        Some(b.create_block())
    } else {
        None
    };
    let false_target = else_b.unwrap_or(cont_b);
    b.ins().brif(cond, then_b, &[], false_target, &[]);

    b.switch_to_block(then_b);
    b.seal_block(then_b);
    if let Term::Val(..) = tr_block(m, b, l, env, &ifx.then_branch)? {
        b.ins().jump(cont_b, &[]);
    }

    if let (Some(else_b), Some(else_e)) = (else_b, &ifx.else_branch) {
        b.switch_to_block(else_b);
        b.seal_block(else_b);
        if let Term::Val(..) = tr_expr(m, b, l, env, else_e)? {
            b.ins().jump(cont_b, &[]);
        }
    }

    b.switch_to_block(cont_b);
    b.seal_block(cont_b);
    Ok(())
}

/// Lower a use of `const NAME` by lowering its initializer inline at this use
/// site. Consts have no runtime storage, so this is both the cheapest lowering (a
/// literal folds to an immediate) and the reason a const needs no initialization
/// order. `name` is the mangled name, so a module's const arrives as `m::NAME`.
fn tr_const(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    name: &str,
) -> Result<Term, String> {
    let Some(value) = env.consts.get(name) else {
        return Err(format!("unknown variable `{name}` in JIT"));
    };
    // A const defined in terms of itself has no value; recursing would exhaust
    // the stack, so report it instead.
    if !env.const_stack.borrow_mut().insert(name.to_string()) {
        return Err(format!("`const {name}` is defined in terms of itself"));
    }
    let r = tr_expr(m, b, l, env, value);
    env.const_stack.borrow_mut().remove(name);
    r
}

fn tr_expr(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    e: &Expr,
) -> Result<Term, String> {
    let (v, t) = match &e.kind {
        ExprKind::Int(n, _) => (b.ins().iconst(types::I64, *n as i64), Cty::I64),
        ExprKind::Bool(x) => (b.ins().iconst(types::I64, *x as i64), Cty::Bool),
        // A `char` is its Unicode scalar value in an integer slot, with its own
        // static type so it PRINTS as a character rather than a number.
        ExprKind::Char(c) => (b.ins().iconst(types::I64, *c as u32 as i64), Cty::Char),
        ExprKind::Float(x, suffix) => match suffix {
            Some(FloatTy::F32) => (b.ins().f32const(*x as f32), Cty::F32),
            _ => (b.ins().f64const(*x), Cty::F64),
        },
        // A string literal is a first-class value: a `[data_ptr, len]` aggregate.
        ExprKind::Str(s) => {
            let (data_ptr, len) = emit_str_data(m, b, env, s)?;
            let ptr = alloc(b, env, 2);
            store_at(b, ptr, 0, data_ptr);
            store_at(b, ptr, 1, len);
            (ptr, Cty::Str)
        }
        ExprKind::Paren(inner) => return tr_expr(m, b, l, env, inner),
        // `#frame e` / `#level e` / `#perm e` - a REAL allocation.
        //
        // The value is built as usual and then copied into the named region's
        // bump arena, and what comes back points there. For an aggregate that is
        // the whole story, because an aggregate is already held by pointer here:
        // the annotation changes WHERE it lives, from a stack slot that dies
        // with the call to storage that lives until the region is reset. A
        // scalar is copied in too and read straight back, since a scalar is a
        // value and has nothing to observe about its address.
        //
        // Which region a pointer belongs to is a fact about its TYPE, and
        // `aurora-check/src/regions.rs` is what enforces the outlives lattice on
        // it - so the backend's job is only to put the bytes in the right arena.
        //
        // This arm did not exist at all: the expression form typechecked, passed
        // region checking, and then failed with "unsupported expression in JIT",
        // while the type form compiled and ran.
        // `arena tmp { .. }` - a lexical arena.
        //
        // A MARK ON THE PARENT REGION, not a region of its own. `#tmp e`
        // allocates from the parent and the brace rewinds to the mark, so the
        // block costs two integers per entry, nests by construction, and the
        // space really is the parent's - `region_used(#frame)` sees it come and
        // go, which a private region would hide.
        //
        // A region of its own is what the ITEM form is for: `arena Physics :
        // #level` has to outlive any one block, so it gets a region whose reset
        // follows its parent's.
        ExprKind::Arena { name, parent, body } => {
            let rid = b.ins().iconst(
                types::I64,
                match parent {
                    aurora_ast::RegionKind::Frame => 0,
                    aurora_ast::RegionKind::Level => 1,
                    aurora_ast::RegionKind::Perm => 2,
                    // An arena carved out of another named arena is not
                    // expressible yet; the parser only accepts a built-in one.
                    aurora_ast::RegionKind::Named(_) => 0,
                },
            );
            let rm = m.declare_func_in_func(env.hosts["region_mark"], b.func);
            let call = b.ins().call(rm, &[rid]);
            let mark = b.inst_results(call)[0];

            let depth = l.arenas.len();
            l.arenas.push((name.name.clone(), rid, mark));
            let term = tr_block(m, b, l, env, body);
            // Truncated before `?`: a body that failed to lower must not leave
            // the arena on the stack for whatever lowers next.
            let open: Vec<_> = l.arenas.split_off(depth);
            let term = term?;
            match term {
                Term::Val(v, t) => {
                    release_arenas(m, b, env, &open, 0);
                    (v, t)
                }
                // Every path out of the body left through a `return` or a
                // `break`, which released on the way.
                Term::Diverged => return Ok(Term::Diverged),
            }
        }
        ExprKind::Region { region, value } => {
            let (v, cty) = val(m, b, l, env, value)?;
            let slots = if cty.is_scalar() {
                1
            } else {
                agg_slots(env, &cty)
            };
            let rid = match region {
                aurora_ast::RegionKind::Frame => b.ins().iconst(types::I64, 0),
                aurora_ast::RegionKind::Level => b.ins().iconst(types::I64, 1),
                aurora_ast::RegionKind::Perm => b.ins().iconst(types::I64, 2),
                // A named arena: resolved against the arenas in scope, innermost
                // first, exactly as a local is.
                aurora_ast::RegionKind::Named(n) => {
                    match l.arenas.iter().rev().find(|(name, _, _)| name == n) {
                        Some((_, id, _)) => *id,
                        // Not a lexical arena: a module-level `arena N : #R`,
                        // whose region is created on first use and reused.
                        None => match env.module_arenas.get(n) {
                            Some(&(site, parent)) => {
                                let site_v = b.ins().iconst(types::I64, site);
                                let parent_v = b.ins().iconst(types::I64, parent);
                                let rn = m.declare_func_in_func(env.hosts["region_named"], b.func);
                                let call = b.ins().call(rn, &[site_v, parent_v]);
                                b.inst_results(call)[0]
                            }
                            None => return Err(format!("no arena named `{n}` is in scope")),
                        },
                    }
                }
            };
            let bytes = b.ins().iconst(types::I64, (slots as i64) * SLOT as i64);
            let ra = m.declare_func_in_func(env.hosts["region_alloc"], b.func);
            let call = b.ins().call(ra, &[rid, bytes]);
            let dst = b.inst_results(call)[0];
            if cty.is_scalar() {
                b.ins().store(MemFlags::new(), v, dst, 0);
                let loaded = b.ins().load(cty.clif(env.ptr_ty), MemFlags::new(), dst, 0);
                (loaded, cty)
            } else {
                for i in 0..slots {
                    let w = load_at(b, v, i, types::I64);
                    store_at(b, dst, i, w);
                }
                (dst, cty)
            }
        }
        ExprKind::SelfExpr => {
            let (var, cty) = l
                .scope
                .get("self")
                .cloned()
                .ok_or("`self` not bound in JIT")?;
            (b.use_var(var), cty)
        }
        ExprKind::Path(p) if p.is_single() => {
            let name = &p.segments[0].ident.name;
            match l.scope.get(name).cloned() {
                Some((var, cty)) => (b.use_var(var), cty),
                // Not a local, so it is a named function READ rather than called,
                // or a `const` (a module's const was mangled to the single name
                // `m::NAME`) lowered inline.
                None => match fn_value(m, b, env, name) {
                    Some(v) => v,
                    None => return tr_const(m, b, l, env, name),
                },
            }
        }
        ExprKind::Path(p) => {
            // Enum unit-variant `Enum::Variant`, or a const reached through a
            // module path (`m::NAME`) from outside that module.
            let Some((enm, idx)) = env.enum_variant(p) else {
                let joined = p.joined();
                if env.consts.contains_key(&joined) {
                    return tr_const(m, b, l, env, &joined);
                }
                // A module's function, read rather than called.
                if let Some(v) = fn_value(m, b, env, &joined) {
                    return Ok(Term::Val(v.0, v.1));
                }
                return Err("unsupported path expression in JIT".into());
            };
            let ptr = alloc(b, env, env.enums[&enm].slots);
            let tag = b.ins().iconst(types::I64, idx as i64);
            store_at(b, ptr, 0, tag);
            (ptr, Cty::Enum(enm))
        }
        ExprKind::Match { scrutinee, arms } => return tr_match(m, b, l, env, scrutinee, arms),
        ExprKind::Closure { params, body } => {
            // The closure was lambda-lifted. Build an env holding captured values,
            // then a [fn_ptr, env_ptr] closure pair; yield a pointer to it.
            let name = env
                .closures
                .get(&e.span)
                .ok_or("closure not lifted (JIT)")?
                .clone();
            let captures = env.lambda_captures.get(&name).cloned().unwrap_or_default();
            let arity = env.fns[&name].params.len().saturating_sub(1); // minus env param
            let id = env.fns[&name].id;

            // Capture types (from the enclosing scope) and parameter types (from
            // annotations) are known here. If the closure involves `f64`, infer
            // its return type and record a typed signature so `compile_lambda`
            // and the call site use the bitcasting ABI; otherwise the plain
            // all-i64 path applies (unchanged).
            let capture_ctys: Vec<Cty> = captures
                .iter()
                .map(|cap| {
                    l.scope
                        .get(cap)
                        .map(|(_, c)| c.clone())
                        .ok_or_else(|| format!("closure captures unknown `{cap}` (JIT)"))
                })
                .collect::<Result<_, _>>()?;
            // Parameter types: an annotation if present, otherwise inferred from
            // how the body uses the parameter (e.g. `|x| x * scale` ⇒ `x: f64`
            // when `scale` is an f64 capture). Falls back to `i64` when the use
            // doesn't pin it — same as before, so never a miscompile.
            let outer_scope: HashMap<String, Cty> = l
                .scope
                .iter()
                .map(|(k, (_, c))| (k.clone(), c.clone()))
                .collect();
            let param_ctys: Vec<Cty> = params
                .iter()
                .filter_map(|p| match p {
                    aurora_ast::Param::Normal { name, ty, .. } => {
                        Some(if matches!(ty.kind, TypeKind::Infer) {
                            infer_param_cty(&name.name, body, &outer_scope, env).unwrap_or(Cty::I64)
                        } else {
                            ty_to_cty(&ty.kind)
                        })
                    }
                    _ => None,
                })
                .collect();
            let mut infer_scope = outer_scope.clone();
            for (p, c) in params.iter().zip(param_ctys.iter()) {
                if let aurora_ast::Param::Normal { name, .. } = p {
                    infer_scope.insert(name.name.clone(), c.clone());
                }
            }
            // The return type completes the closure's signature. If the body's
            // type can't be inferred, default to i64 (the bitcasting ABI is then
            // a no-op, matching the legacy integer convention).
            let ret_cty = infer_cty(body, &infer_scope, env).unwrap_or(Cty::I64);
            // Record the full signature so `compile_lambda` reinterprets params
            // and captures consistently with how the call site passes them.
            env.closure_sigs.borrow_mut().insert(
                name.clone(),
                ClosureSig {
                    params: param_ctys.clone(),
                    captures: capture_ctys.clone(),
                },
            );

            let env_ptr = alloc(b, env, captures.len().max(1));
            for (i, cap) in captures.iter().enumerate() {
                let (var, _) = l.scope.get(cap).cloned().unwrap();
                let cv = b.use_var(var);
                // Store float captures as raw bits; the lambda reinterprets them.
                let raw = to_i64_bits(b, cv, &capture_ctys[i]);
                store_at(b, env_ptr, i, raw);
            }
            let fref = m.declare_func_in_func(id, b.func);
            let faddr = b.ins().func_addr(env.ptr_ty, fref);
            let cl = alloc(b, env, 2);
            store_at(b, cl, 0, faddr);
            store_at(b, cl, 1, env_ptr);
            let _ = arity;
            (cl, Cty::Fn(param_ctys, Box::new(ret_cty)))
        }
        ExprKind::Pipe { value, func } => {
            // `x |> f(a)` == `f(x, a)`; `x |> f` == `f(x)`. Desugar to a call.
            let (callee, extra) = match &func.kind {
                ExprKind::Call { callee, args, .. } => ((**callee).clone(), args.clone()),
                _ => ((**func).clone(), Vec::new()),
            };
            let mut args = vec![aurora_ast::Arg {
                name: None,
                value: (**value).clone(),
            }];
            args.extend(extra);
            let call = Expr {
                kind: ExprKind::Call {
                    callee: Box::new(callee),
                    type_args: Vec::new(),
                    args,
                },
                span: e.span,
            };
            return tr_expr(m, b, l, env, &call);
        }
        ExprKind::Unary(op, x) => {
            let (xv, xt) = val(m, b, l, env, x)?;
            match op {
                UnOp::Neg if xt == Cty::I64 => (b.ins().ineg(xv), xt),
                UnOp::Neg => (b.ins().fneg(xv), xt),
                UnOp::Not => {
                    let zero = b.ins().iconst(types::I64, 0);
                    let c = b.ins().icmp(IntCC::Equal, xv, zero);
                    (b.ins().uextend(types::I64, c), Cty::Bool)
                }
                // An aggregate is already held as a pointer to its storage, so
                // `&x` / `&mut x` IS that pointer - the marker's job is to say
                // at the call site that the callee shares this storage instead
                // of copying it. A scalar local lives in an SSA value with no
                // address, so there is nothing to point at; say so rather than
                // handing back the value and pretending.
                UnOp::RefShared | UnOp::RefMut if is_aggregate(&xt) => (xv, xt),
                UnOp::RefShared | UnOp::RefMut => {
                    return Err(
                        "cannot take a reference to a scalar in JIT: only aggregates \
                         (struct, array, tuple, str) have storage to point at"
                            .into(),
                    )
                }
                _ => return Err("unsupported unary operator in JIT".into()),
            }
        }
        ExprKind::Cast(inner, ty) => {
            let (xv, from) = val(m, b, l, env, inner)?;
            let to = ty_to_cty(&ty.kind);
            (cast(b, xv, &from, &to)?, to)
        }
        ExprKind::Binary(op, a, c) => {
            return tr_binary(m, b, l, env, *op, a, c).map(|(v, t)| Term::Val(v, t))
        }
        ExprKind::Assign(op, lhs, rhs) => {
            let (rv, rt) = val(m, b, l, env, rhs)?;
            assign(m, b, l, env, lhs, op, rv, rt)?;
            (b.ins().iconst(types::I64, 0), Cty::I64)
        }
        ExprKind::While { cond, body } => {
            let header = b.create_block();
            let body_b = b.create_block();
            let exit = b.create_block();
            b.ins().jump(header, &[]);
            b.switch_to_block(header);
            let (c, _) = val(m, b, l, env, cond)?;
            b.ins().brif(c, body_b, &[], exit, &[]);
            b.switch_to_block(body_b);
            b.seal_block(body_b);
            // `continue` jumps back to the condition header; `break` to the exit.
            l.loops.push(LoopFrame {
                continue_to: header,
                break_to: exit,
                cont_used: std::rc::Rc::new(std::cell::Cell::new(false)),
                value: None,
                defer_depth: l.defers.len(),
                query_depth: l.query_depth,
                arena_depth: l.arenas.len(),
                is_query: false,
            });
            let term = tr_block(m, b, l, env, body)?;
            l.loops.pop();
            if let Term::Val(..) = term {
                b.ins().jump(header, &[]);
            }
            b.seal_block(header);
            b.switch_to_block(exit);
            b.seal_block(exit);
            (b.ins().iconst(types::I64, 0), Cty::I64)
        }
        ExprKind::Loop(body) => {
            // `loop { .. }` runs forever until a `break`. The exit block is only
            // reachable from a `break`, so it is dead if the loop has none.
            let header = b.create_block();
            let exit = b.create_block();
            // A `loop` IS value-bearing: `let v = loop { .. break 77 }` is 77.
            // The type is fixed here, before the body is lowered, because every
            // `break` has to agree on it - so it is read off the first
            // value-bearing `break` this loop owns.
            let value = match first_break_value(body) {
                Some(e) => {
                    let scope: HashMap<String, Cty> = l
                        .scope
                        .iter()
                        .map(|(k, (_, c))| (k.clone(), c.clone()))
                        .collect();
                    let cty = infer_cty(e, &scope, env).unwrap_or(Cty::I64);
                    Some((b.declare_var(cty.clif(env.ptr_ty)), cty))
                }
                None => None,
            };
            b.ins().jump(header, &[]);
            b.switch_to_block(header);
            l.loops.push(LoopFrame {
                continue_to: header,
                break_to: exit,
                cont_used: std::rc::Rc::new(std::cell::Cell::new(false)),
                value: value.clone(),
                defer_depth: l.defers.len(),
                query_depth: l.query_depth,
                arena_depth: l.arenas.len(),
                is_query: false,
            });
            let term = tr_block(m, b, l, env, body)?;
            l.loops.pop();
            if let Term::Val(..) = term {
                b.ins().jump(header, &[]);
            }
            b.seal_block(header);
            b.switch_to_block(exit);
            b.seal_block(exit);
            match value {
                // Every edge into `exit` is a `break`, and every `break` defines
                // this variable, so the read is always dominated by a write.
                Some((var, cty)) => (b.use_var(var), cty),
                None => (b.ins().iconst(types::I64, 0), Cty::I64),
            }
        }
        ExprKind::Break(opt) => {
            // The loop's value, if this loop has one. A `while`/`for` does not
            // (it can finish without ever breaking, and the interpreter yields
            // Unit for it), so there a break value is evaluated for its side
            // effects only - which is exactly what the interpreter does.
            let slot = l
                .loops
                .last()
                .ok_or("`break` used outside of a loop")?
                .value
                .clone();
            match (&slot, opt) {
                (Some((var, cty)), Some(x)) => {
                    let (xv, xt) = val(m, b, l, env, x)?;
                    let xv = if &xt == cty {
                        xv
                    } else if xt.is_scalar() && cty.is_scalar() {
                        cast(b, xv, &xt, cty)?
                    } else {
                        return Err(format!(
                            "`break` yields `{xt:?}` but this loop's value is `{cty:?}` (JIT)"
                        ));
                    };
                    let var = *var;
                    b.def_var(var, xv);
                }
                // A bare `break` out of a value-bearing loop: the loop still has
                // to produce something on this edge, and zero is the only
                // answer nothing else names.
                (Some((var, cty)), None) => {
                    let z = zero_scalar(b, cty);
                    let var = *var;
                    b.def_var(var, z);
                }
                (None, Some(x)) => {
                    val(m, b, l, env, x)?;
                }
                (None, None) => {}
            }
            let ddepth = l
                .loops
                .last()
                .ok_or("`break` used outside of a loop")?
                .defer_depth;
            run_defers(m, b, l, env, ddepth)?;
            let frame = l.loops.last().ok_or("`break` used outside of a loop")?;
            let target = frame.break_to;
            // Everything opened SINCE the target loop. A query loop's own set is
            // closed by its exit block, which this jump is going to, so it is
            // not this jump's to close.
            let base = frame.query_depth + usize::from(frame.is_query);
            let close = l.query_depth.saturating_sub(base);
            let adepth = frame.arena_depth;
            end_queries(m, b, env, close);
            // And every lexical arena opened inside the loop being left.
            let open = l.arenas.clone();
            release_arenas(m, b, env, &open, adepth);
            b.ins().jump(target, &[]);
            return Ok(Term::Diverged);
        }
        ExprKind::Continue => {
            let ddepth = l
                .loops
                .last()
                .ok_or("`continue` used outside of a loop")?
                .defer_depth;
            run_defers(m, b, l, env, ddepth)?;
            let frame = l.loops.last().ok_or("`continue` used outside of a loop")?;
            frame.cont_used.set(true);
            let target = frame.continue_to;
            let adepth = frame.arena_depth;
            let open = l.arenas.clone();
            release_arenas(m, b, env, &open, adepth);
            b.ins().jump(target, &[]);
            return Ok(Term::Diverged);
        }
        ExprKind::For { pat, iter, body } => return tr_for(m, b, l, env, pat, iter, body),
        ExprKind::Call { callee, args, .. } => return tr_call(m, b, l, env, callee, args),
        ExprKind::Block(block) => return tr_block(m, b, l, env, block),
        // `unsafe { .. }` is a block that turns OFF front-end checks; it changes
        // nothing about lowering. Every other walker in the tree (typeck, moves,
        // regions, escape, walk, the interpreter) already said so; this backend
        // was the one that could not compile the keyword at all.
        ExprKind::Unsafe(block) => return tr_block(m, b, l, env, block),
        ExprKind::If(ifx) => return tr_value_if(m, b, l, env, ifx),
        ExprKind::Struct { path, fields, base } => {
            return tr_struct(m, b, l, env, path, fields, base.as_deref())
        }
        ExprKind::Tuple(items) => return tr_tuple(m, b, l, env, items),
        ExprKind::Array(items) => return tr_array(m, b, l, env, items),
        ExprKind::ArrayRepeat { value, count } => {
            return tr_array_repeat(m, b, l, env, value, count)
        }
        ExprKind::Field { base, field } => return tr_field(m, b, l, env, base, field),
        ExprKind::Index { base, index } => return tr_index(m, b, l, env, base, index),
        ExprKind::Return(opt) => {
            let rv = match opt {
                Some(inner) => val(m, b, l, env, inner)?.0,
                None => b.ins().iconst(types::I64, 0),
            };
            // Every `defer` this return is leaving, innermost first - the value
            // is already computed, so a defer cannot change it.
            run_defers(m, b, l, env, 0)?;
            // Every query loop this return is leaving. A callee's own loops are
            // balanced within it, so only THIS function's are open here.
            end_queries(m, b, env, l.query_depth);
            // And every lexical arena this return is leaving: a scope that gives
            // its memory back only on the happy path is a leak with extra steps.
            let open = l.arenas.clone();
            release_arenas(m, b, env, &open, 0);
            // Jump to the single exit carrying the value. The sret copy, the
            // debug/profile hooks and the value-stack pop all live there, so
            // they cannot be forgotten on one return path out of several.
            let epilogue = l
                .epilogue
                .ok_or("internal: `return` outside a function body")?;
            b.ins().jump(epilogue, &[rv.into()]);
            l.epilogue_used = true;
            return Ok(Term::Diverged);
        }
        ExprKind::Try(inner) => return tr_try(m, b, l, env, inner),
        _ => return Err("unsupported expression in JIT".into()),
    };
    Ok(Term::Val(v, t))
}

/// A struct or enum-variant literal.
///
/// `base` is the `..expr` spread. Three sources fill a field, most specific
/// first: the literal's own initializer, then `..base`, then the declaration's
/// default. Anything left has no value at all, and that is an internal error -
/// typeck raises E0302 for it - not a zero. Silently zeroing it is what made
/// `Cfg { hp: 900, ..base }` come back with dmg = 0 from a compiled program and
/// dmg = 12 from every other tool.
#[allow(clippy::too_many_arguments)]
fn tr_struct(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    path: &aurora_ast::Path,
    fields: &[aurora_ast::FieldInit],
    base: Option<&Expr>,
) -> Result<Term, String> {
    // Enum struct-variant `Enum::Variant { field: .. }`.
    if let Some((enm, idx)) = env.enum_variant(path) {
        let layout = &env.enums[&enm];
        let slots = layout.slots;
        let var_fields = layout.variants[idx].fields.clone();
        let ptr = alloc(b, env, slots);
        let tag = b.ins().iconst(types::I64, idx as i64);
        store_at(b, ptr, 0, tag);
        // `..base` on an enum literal: the base is the same enum, and only the
        // fields of THIS variant are copied.
        let base_ptr = match base {
            Some(e) => Some(val(m, b, l, env, e)?.0),
            None => None,
        };
        for (i, (fname, fcty)) in var_fields.iter().enumerate() {
            let init = fields
                .iter()
                .find(|fi| Some(&fi.name.name) == fname.as_ref());
            let v = match init {
                Some(fi) => match fi.value.as_ref() {
                    Some(e) => val(m, b, l, env, e)?.0,
                    // shorthand `{ x }` -> the variable `x`
                    None => {
                        let (var, _) = l.scope.get(&fi.name.name).cloned().ok_or_else(|| {
                            format!("unknown field init `{}` in JIT", fi.name.name)
                        })?;
                        b.use_var(var)
                    }
                },
                None => match base_ptr {
                    Some(bp) => load_at(b, bp, 1 + i, fcty.clif(env.ptr_ty)),
                    None => {
                        return Err(format!(
                            "internal: enum variant field `{}` has no initializer and no `..base`                              (typeck should have reported E0302)",
                            fname.clone().unwrap_or_else(|| i.to_string())
                        ))
                    }
                },
            };
            store_at(b, ptr, 1 + i, v);
        }
        return Ok(Term::Val(ptr, Cty::Enum(enm)));
    }

    // A module-qualified struct path (`world::World`) must join its segments with `::` to match
    // the flattened, mangled layout key - exactly like a module-qualified call. Taking only the
    // last segment dropped the module prefix, so a struct defined in one module could not be
    // constructed from another ("unknown struct").
    let name = path.joined();
    let layout = env
        .structs
        .get(&name)
        .ok_or_else(|| format!("unknown struct `{name}` in JIT"))?
        .clone();
    let cty = Cty::Struct(name.clone());
    let ptr = alloc(b, env, agg_slots(env, &cty));
    // The base is evaluated ONCE, before any field, so `Cfg { hp: 1, ..f() }`
    // calls `f` once no matter how many fields it fills.
    let base_ptr = match base {
        Some(e) => {
            let (bv, bt) = val(m, b, l, env, e)?;
            if bt != cty {
                return Err(format!(
                    "`..base` in a `{name}` literal has type `{bt:?}`, not `{name}` (JIT)"
                ));
            }
            Some(bv)
        }
        None => None,
    };
    let defaults = env.struct_defaults.get(&name);
    let mut off = 0u32;
    for (fname, fcty) in &layout {
        let init = fields.iter().find(|fi| &fi.name.name == fname);
        // Most specific source first: the literal, then `..base`, then the
        // declared default. Nothing left is an internal error - never a zero.
        let written = match init {
            Some(fi) => match fi.value.as_ref() {
                Some(e) => Some(val(m, b, l, env, e)?.0),
                // shorthand `{ x }` -> variable `x`
                None => {
                    let (var, _) = l
                        .scope
                        .get(&fi.name.name)
                        .cloned()
                        .ok_or_else(|| format!("unknown field init `{}`", fi.name.name))?;
                    Some(b.use_var(var))
                }
            },
            None => None,
        };
        let v = match written {
            Some(v) => v,
            None => match base_ptr {
                // A base field is a place someone else still names, so an
                // aggregate one is copied by `copy_agg` below exactly like an
                // explicit initializer; here we only take its address.
                Some(bp) => sub_place(b, env, bp, off, fcty),
                None => match defaults.and_then(|d| d.get(fname)) {
                    Some(dexpr) => val(m, b, l, env, dexpr)?.0,
                    None => {
                        return Err(format!(
                            "internal: field `{fname}` of `{name}` has no initializer, no                              `..base` and no declared default (typeck should have reported E0302)"
                        ))
                    }
                },
            },
        };
        if fcty.is_scalar() {
            store_b(b, ptr, off, v);
        } else {
            copy_agg(b, env, ptr, off, v, fcty);
        }
        off += byte_size(env, fcty);
    }
    Ok(Term::Val(ptr, cty))
}

/// The value of the field at `off` inside the aggregate at `base`: the loaded
/// scalar, or the ADDRESS of a nested aggregate (which is how an aggregate
/// value is represented everywhere in this backend).
fn sub_place(b: &mut FunctionBuilder, env: &Env, base: Value, off: u32, cty: &Cty) -> Value {
    if cty.is_scalar() {
        load_b(b, base, off, cty.clif(env.ptr_ty))
    } else {
        agg_ptr(b, base, off)
    }
}

fn tr_tuple(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    items: &[Expr],
) -> Result<Term, String> {
    let mut vals = Vec::new();
    let mut tys = Vec::new();
    let mut total = 0u32;
    for e in items {
        let (v, t) = val(m, b, l, env, e)?;
        total += byte_size(env, &t);
        vals.push((v, t.clone()));
        tys.push(t);
    }
    let ptr = alloc(b, env, (total / 8).max(1) as usize);
    let mut off = 0u32;
    for (v, t) in &vals {
        if t.is_scalar() {
            store_b(b, ptr, off, *v);
        } else {
            copy_agg(b, env, ptr, off, *v, t);
        }
        off += byte_size(env, t);
    }
    Ok(Term::Val(ptr, Cty::Tuple(tys)))
}

/// Fold an expression to an integer AT COMPILE TIME, or None if it is not constant.
///
/// Array sizes are fixed in codegen, so a repeat count has to be known here. Accepting
/// only a literal meant `const N: i64 = 6` could not be used as one - the value is
/// perfectly well known, it just had a name - which forces a magic number into the source
/// next to the constant it duplicates. This resolves named consts (including
/// module-qualified ones) and folds the arithmetic a size expression is actually written
/// with, so `[0; N]`, `[0; N + 1]` and `[0; ROWS * COLS]` all work.
///
/// `depth` bounds the recursion, so `const A = B` alongside `const B = A` reports as
/// non-constant instead of exhausting the stack.
fn const_int(env: &Env, e: &Expr, depth: u32) -> Option<i64> {
    if depth > 32 {
        return None;
    }
    match &e.kind {
        ExprKind::Int(v, _) => i64::try_from(*v).ok(),
        ExprKind::Path(p) => {
            let joined = p.joined();
            const_int(env, env.consts.get(&joined)?, depth + 1)
        }
        ExprKind::Unary(UnOp::Neg, inner) => const_int(env, inner, depth + 1)?.checked_neg(),
        ExprKind::Binary(op, lhs, rhs) => {
            let a = const_int(env, lhs, depth + 1)?;
            let b = const_int(env, rhs, depth + 1)?;
            match op {
                BinOp::Add => a.checked_add(b),
                BinOp::Sub => a.checked_sub(b),
                BinOp::Mul => a.checked_mul(b),
                BinOp::Div => a.checked_div(b),
                BinOp::Rem => a.checked_rem(b),
                _ => None,
            }
        }
        // A parenthesised or cast size expression is still a size.
        ExprKind::Cast(inner, _) => const_int(env, inner, depth + 1),
        _ => None,
    }
}

/// `[value; count]` — a fixed array of `count` copies of `value`. `count` must
/// fold to a non-negative integer at compile time (arrays are fixed-size in codegen).
fn tr_array_repeat(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    value: &Expr,
    count: &Expr,
) -> Result<Term, String> {
    let n = match const_int(env, count, 0) {
        Some(v) if v >= 0 => v as usize,
        Some(v) => {
            return Err(format!("array-repeat count must not be negative (got {v})"));
        }
        None => {
            return Err(
                "array-repeat count must be a compile-time integer: a literal, a const, \
                 or arithmetic over them"
                    .into(),
            );
        }
    };
    let (v, elem) = val(m, b, l, env, value)?;
    let stride = byte_size(env, &elem);
    let ptr = alloc(b, env, ((stride * n as u32) / 8).max(1) as usize);
    for i in 0..n {
        let off = stride * i as u32;
        if elem.is_scalar() {
            store_b(b, ptr, off, v);
        } else {
            copy_agg(b, env, ptr, off, v, &elem);
        }
    }
    Ok(Term::Val(ptr, Cty::Array(Box::new(elem), n)))
}

fn tr_array(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    items: &[Expr],
) -> Result<Term, String> {
    let mut vals = Vec::new();
    let mut elem = Cty::I64;
    for e in items {
        let (v, t) = val(m, b, l, env, e)?;
        elem = t.clone();
        vals.push((v, t));
    }
    let stride = byte_size(env, &elem);
    let ptr = alloc(b, env, ((stride * items.len() as u32) / 8).max(1) as usize);
    for (i, (v, t)) in vals.iter().enumerate() {
        let off = stride * i as u32;
        if t.is_scalar() {
            store_b(b, ptr, off, *v);
        } else {
            copy_agg(b, env, ptr, off, *v, t);
        }
    }
    Ok(Term::Val(ptr, Cty::Array(Box::new(elem), items.len())))
}

fn tr_field(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    base: &Expr,
    field: &FieldAccess,
) -> Result<Term, String> {
    let (ptr, cty) = val(m, b, l, env, base)?;
    let (off, fcty) = field_offset(env, &cty, field)?;
    if fcty.is_scalar() {
        Ok(Term::Val(load_b(b, ptr, off, fcty.clif(env.ptr_ty)), fcty))
    } else {
        // Aggregate field: a pointer into the parent.
        Ok(Term::Val(agg_ptr(b, ptr, off), fcty))
    }
}

/// Emit an array bounds check: if `iv` (unsigned, so negatives wrap huge) is
/// `>= len`, call the runtime's `aurora_oob` to print a clear panic and exit;
/// otherwise fall through. `len` is the static array length.
fn emit_bounds_check(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    env: &Env,
    iv: Value,
    len: usize,
) {
    let n = b.ins().iconst(types::I64, len as i64);
    let oob = b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, iv, n);
    let fail = b.create_block();
    let ok = b.create_block();
    b.ins().brif(oob, fail, &[], ok, &[]);
    b.switch_to_block(fail);
    b.seal_block(fail);
    let f = m.declare_func_in_func(env.hosts["oob"], b.func);
    b.ins().call(f, &[iv, n]);
    // `aurora_oob` exits the process, so this is unreachable — but the block
    // still needs a terminator.
    b.ins().trap(TrapCode::HEAP_OUT_OF_BOUNDS);
    b.switch_to_block(ok);
    b.seal_block(ok);
}

fn tr_index(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    base: &Expr,
    index: &Expr,
) -> Result<Term, String> {
    let (ptr, cty) = val(m, b, l, env, base)?;
    let Cty::Array(elem, len) = &cty else {
        return Err("indexing a non-array in JIT".into());
    };
    let len = *len;
    let elem = (**elem).clone();
    let stride = byte_size(env, &elem);
    let (iv, _) = val(m, b, l, env, index)?;
    emit_bounds_check(m, b, env, iv, len);
    let stridev = b.ins().iconst(types::I64, stride as i64);
    let off = b.ins().imul(iv, stridev);
    let addr = b.ins().iadd(ptr, off);
    if elem.is_scalar() {
        let v = b
            .ins()
            .load(elem.clif(env.ptr_ty), MemFlags::new(), addr, 0);
        Ok(Term::Val(v, elem))
    } else {
        Ok(Term::Val(addr, elem)) // pointer to the element
    }
}

/// `for v in <array | range> { body }`.
fn tr_for(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    pat: &Pat,
    iter: &Expr,
    body: &Block,
) -> Result<Term, String> {
    // ECS query form: `for (p, v) in query<&mut P, &V> { ... }`.
    if let ExprKind::Query(q) = &iter.kind {
        return tr_query_loop(m, b, l, env, pat, q, body);
    }

    let name = binding_name(pat).ok_or("JIT for-loop needs a simple binding")?;

    // Integer range form.
    if let ExprKind::Range {
        start: Some(s),
        end: Some(e),
        inclusive,
    } = &iter.kind
    {
        let (sv, _) = val(m, b, l, env, s)?;
        let (ev, _) = val(m, b, l, env, e)?;
        let var = b.declare_var(types::I64);
        b.def_var(var, sv);
        l.scope.insert(name, (var, Cty::I64));
        let end_var = b.declare_var(types::I64);
        b.def_var(end_var, ev);
        let cc = if *inclusive {
            IntCC::SignedLessThanOrEqual
        } else {
            IntCC::SignedLessThan
        };
        loop_count(m, b, l, env, var, |b| b.use_var(end_var), cc, body)?;
        return Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64));
    }

    // Array form: iterate elements by index.
    let (ptr, cty) = val(m, b, l, env, iter)?;
    let Cty::Array(elem, n) = cty else {
        return Err("JIT for-loops support integer ranges and arrays".into());
    };
    let elem = (*elem).clone();
    let idx = b.declare_var(types::I64);
    let zero = b.ins().iconst(types::I64, 0);
    b.def_var(idx, zero);
    let elem_var = b.declare_var(elem.clif(env.ptr_ty));
    l.scope.insert(name, (elem_var, elem.clone()));
    let len = b.ins().iconst(types::I64, n as i64);
    let len_var = b.declare_var(types::I64);
    b.def_var(len_var, len);

    let header = b.create_block();
    let body_b = b.create_block();
    let step = b.create_block();
    let exit = b.create_block();
    b.ins().jump(header, &[]);
    b.switch_to_block(header);
    let i = b.use_var(idx);
    let ln = b.use_var(len_var);
    let c = b.ins().icmp(IntCC::SignedLessThan, i, ln);
    b.ins().brif(c, body_b, &[], exit, &[]);
    b.switch_to_block(body_b);
    b.seal_block(body_b);
    // elem_var = &ptr[i] (scalars are loaded; aggregates bind the element pointer)
    let stride = b.ins().iconst(types::I64, byte_size(env, &elem) as i64);
    let off = b.ins().imul(i, stride);
    let addr = b.ins().iadd(ptr, off);
    let ev = if elem.is_scalar() {
        b.ins()
            .load(elem.clif(env.ptr_ty), MemFlags::new(), addr, 0)
    } else {
        addr
    };
    b.def_var(elem_var, ev);
    // `continue` advances the index via the step block; `break` exits.
    let cont_used = std::rc::Rc::new(std::cell::Cell::new(false));
    l.loops.push(LoopFrame {
        continue_to: step,
        break_to: exit,
        cont_used: cont_used.clone(),
        value: None,
        defer_depth: l.defers.len(),
        query_depth: l.query_depth,
        arena_depth: l.arenas.len(),
        is_query: false,
    });
    let term = tr_block(m, b, l, env, body)?;
    l.loops.pop();
    let body_falls = matches!(term, Term::Val(..));
    if body_falls {
        b.ins().jump(step, &[]);
    }
    // Step block: bump the index and re-test. If the body always diverges and no
    // `continue` reaches here, the block is dead - send it straight to the exit so
    // the index variable is never read in an unreachable block.
    b.seal_block(step);
    b.switch_to_block(step);
    if body_falls || cont_used.get() {
        let i2 = b.use_var(idx);
        let one = b.ins().iconst(types::I64, 1);
        let next = b.ins().iadd(i2, one);
        b.def_var(idx, next);
        b.ins().jump(header, &[]);
    } else {
        b.ins().jump(exit, &[]);
    }
    b.seal_block(header);
    b.switch_to_block(exit);
    b.seal_block(exit);
    Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64))
}

/// `match scrut { pat => body, ... }` as a value. Enums dispatch on their tag;
/// scalars compare by value. Each arm tests in sequence, binds payload in its
/// body block, and writes its value to a shared result variable.
/// `expr?` — evaluate `expr` (an enum like `Result`); if its tag is the success
/// variant (index 0) yield its payload, otherwise early-return the whole enum
/// from the enclosing function (which must return a compatible enum type).
fn tr_try(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    inner: &Expr,
) -> Result<Term, String> {
    let (eptr, ecty) = val(m, b, l, env, inner)?;
    let Cty::Enum(name) = &ecty else {
        return Err("`?` applies only to enum (Result/Option) values in JIT".into());
    };
    // Success variant is index 0; its (single) payload is the unwrapped value.
    let ok_payload = env.enums[name]
        .variants
        .first()
        .and_then(|v| v.fields.first())
        .map(|(_, c)| c.clone())
        .unwrap_or(Cty::I64);

    let tag = load_at(b, eptr, 0, types::I64);
    let is_ok = b.ins().icmp_imm(IntCC::Equal, tag, 0);
    let err_b = b.create_block();
    let ok_b = b.create_block();
    b.ins().brif(is_ok, ok_b, &[], err_b, &[]);

    // Error path: propagate by returning the whole enum (sret copy).
    b.switch_to_block(err_b);
    b.seal_block(err_b);
    emit_dbg_leave(m, b, env);
    emit_prof_exit(m, b, env);
    if let Some((sret_ptr, ret_cty)) = l.sret.clone() {
        for i in 0..agg_slots(env, &ret_cty) {
            let x = load_at(b, eptr, i, types::I64);
            store_at(b, sret_ptr, i, x);
        }
        b.ins().return_(&[sret_ptr]);
    } else {
        b.ins().return_(&[eptr]);
    }

    // Success path: yield the payload (scalar loaded, aggregate as sub-pointer).
    b.switch_to_block(ok_b);
    b.seal_block(ok_b);
    let val = if ok_payload.is_scalar() {
        load_at(b, eptr, 1, ok_payload.clif(env.ptr_ty))
    } else {
        // Payload begins at slot 1 (byte offset 8).
        let off = b.ins().iconst(types::I64, 8);
        b.ins().iadd(eptr, off)
    };
    Ok(Term::Val(val, ok_payload))
}

fn tr_match(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    scrut: &Expr,
    arms: &[aurora_ast::MatchArm],
) -> Result<Term, String> {
    let (sv, scty) = val(m, b, l, env, scrut)?;
    let merge = b.create_block();
    let mut result: Option<(Variable, Cty)> = None;

    for arm in arms {
        let body_blk = b.create_block();
        let next_blk = b.create_block();
        pattern_test(m, b, l, env, &arm.pat, sv, &scty, body_blk, next_blk)?;

        b.switch_to_block(body_blk);
        b.seal_block(body_blk);
        bind_pattern(b, l, env, &arm.pat, sv, &scty)?;
        if let Some(g) = &arm.guard {
            let (gv, _) = val(m, b, l, env, g)?;
            let real = b.create_block();
            b.ins().brif(gv, real, &[], next_blk, &[]);
            b.switch_to_block(real);
            b.seal_block(real);
        }
        match tr_expr(m, b, l, env, &arm.body)? {
            Term::Val(bv, bcty) => {
                let rvar = match &result {
                    Some((v, _)) => *v,
                    None => {
                        let v = b.declare_var(bcty.clif(env.ptr_ty));
                        result = Some((v, bcty.clone()));
                        v
                    }
                };
                b.def_var(rvar, bv);
                b.ins().jump(merge, &[]);
            }
            Term::Diverged => {} // arm returned; no value to merge
        }

        b.switch_to_block(next_blk);
        b.seal_block(next_blk);
    }

    // Nothing matched. This used to define the result as zero and CARRY ON,
    // which is the dangerous half of a missing exhaustiveness check: the
    // program keeps running on a value nobody wrote, and the interpreter - which
    // raised "no match arm matched the value" - disagreed silently. The
    // exhaustiveness CHECK belongs to typeck; this is the backstop for the hole
    // in it, and a backstop that defines an answer is not one.
    let f = m.declare_func_in_func(env.hosts["no_match"], b.func);
    b.ins().call(f, &[]);
    // `aurora_no_match` exits the process, so whatever terminates this block is
    // unreachable - but the block still needs a terminator, and `merge` still
    // needs to be well formed. When some arm produced a value, `merge` already
    // has that predecessor and a `trap` here says exactly what this path is.
    // When NO arm did (every arm diverged), `merge` would have no predecessors
    // at all, and reading a variable in a block nothing reaches is not something
    // the SSA builder can answer - so this edge keeps it reachable. Nothing can
    // observe the difference: the call above does not return.
    if result.is_some() {
        b.ins().trap(TRAP_NO_MATCH);
    } else {
        b.ins().jump(merge, &[]);
    }

    b.switch_to_block(merge);
    b.seal_block(merge);
    match result {
        Some((v, cty)) => Ok(Term::Val(b.use_var(v), cty)),
        None => Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64)),
    }
}

/// Emit the branch deciding whether `pat` matches `sv` (-> body or next).
// The first four parameters are the backend's context (module, builder,
// locals, env) threaded through every lowering function; the rest are this
// one's real inputs. Bundling the context into a struct is the right fix
// and a backend-wide refactor, not a lint edit.
#[allow(clippy::too_many_arguments)]
fn pattern_test(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    pat: &Pat,
    sv: Value,
    scty: &Cty,
    body: cranelift::prelude::Block,
    next: cranelift::prelude::Block,
) -> Result<(), String> {
    match &pat.kind {
        PatKind::Wild | PatKind::Binding { .. } => {
            b.ins().jump(body, &[]);
            Ok(())
        }
        PatKind::Path(path) | PatKind::TupleStruct { path, .. } | PatKind::Struct { path, .. } => {
            let (_, idx) = env
                .enum_variant(path)
                .ok_or("non-enum variant pattern in JIT match")?;
            let tag = load_at(b, sv, 0, types::I64);
            let want = b.ins().iconst(types::I64, idx as i64);
            let c = b.ins().icmp(IntCC::Equal, tag, want);
            b.ins().brif(c, body, &[], next, &[]);
            Ok(())
        }
        PatKind::Lit(litexpr) => {
            let (lv, lty) = val(m, b, l, env, litexpr)?;
            let c = if lty == Cty::F32 || lty == Cty::F64 {
                b.ins().fcmp(FloatCC::Equal, sv, lv)
            } else {
                b.ins().icmp(IntCC::Equal, sv, lv)
            };
            b.ins().brif(c, body, &[], next, &[]);
            let _ = scty;
            Ok(())
        }
        _ => Err("unsupported match pattern in JIT".into()),
    }
}

/// Bind any variables a (matched) pattern introduces.
fn bind_pattern(
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    pat: &Pat,
    sv: Value,
    scty: &Cty,
) -> Result<(), String> {
    match &pat.kind {
        PatKind::Binding { name, .. } => {
            bind_name(b, l, env, name.name.clone(), sv, scty.clone());
            Ok(())
        }
        PatKind::TupleStruct { path, elems } => {
            let (enm, idx) = env.enum_variant(path).ok_or("not an enum variant")?;
            let fields = env.enums[&enm].variants[idx].fields.clone();
            // A pattern with MORE elements than the variant has fields used to
            // fall back to `Cty::I64` and load slot `1 + i` anyway - a read past
            // the end of the value's storage, from a program the front end had
            // already accepted. The arity is known here; refuse instead.
            if elems.len() > fields.len() {
                return Err(format!(
                    "pattern binds {} field(s) of `{enm}` variant {idx}, which has {} (JIT)",
                    elems.len(),
                    fields.len()
                ));
            }
            for (i, ep) in elems.iter().enumerate() {
                let fcty = fields[i].1.clone();
                let pv = load_at(b, sv, 1 + i, fcty.clif(env.ptr_ty));
                if let PatKind::Binding { name, .. } = &ep.kind {
                    bind_name(b, l, env, name.name.clone(), pv, fcty);
                }
            }
            Ok(())
        }
        PatKind::Struct {
            path,
            fields: fpats,
            ..
        } => {
            let (enm, idx) = env.enum_variant(path).ok_or("not an enum variant")?;
            let vfields = env.enums[&enm].variants[idx].fields.clone();
            for fp in fpats {
                if let Some(pos) = vfields
                    .iter()
                    .position(|(n, _)| n.as_deref() == Some(fp.name.name.as_str()))
                {
                    let fcty = vfields[pos].1.clone();
                    let pv = load_at(b, sv, 1 + pos, fcty.clif(env.ptr_ty));
                    let target = match &fp.pat {
                        Some(inner) => match &inner.kind {
                            PatKind::Binding { name, .. } => Some(name.name.clone()),
                            _ => None,
                        },
                        None => Some(fp.name.name.clone()),
                    };
                    if let Some(n) = target {
                        bind_name(b, l, env, n, pv, fcty);
                    }
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn bind_name(b: &mut FunctionBuilder, l: &mut Locals, env: &Env, name: String, v: Value, cty: Cty) {
    let var = b.declare_var(cty.clif(env.ptr_ty));
    b.def_var(var, v);
    l.scope.insert(name, (var, cty));
}

/// `for <pat> in query<...> { body }` over the native ECS world. `&mut`
/// components are pointers into world storage, so writes persist directly.
fn tr_query_loop(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    pat: &Pat,
    q: &aurora_ast::QueryExpr,
    body: &Block,
) -> Result<Term, String> {
    use aurora_ast::QTerm;
    // Joined, not last-segment. Module flattening names a component by its full
    // path, so `query<&sim::Foe>` must look up `sim::Foe`. The last segment alone
    // missed the field layout - a hard error - and hashed to a different
    // `comp_id`, so the query would have matched no entity and quietly iterated
    // nothing had the layout lookup happened to succeed.
    let comp_name_of = |p: &aurora_ast::Path| p.joined();
    let mut required: Vec<String> = Vec::new();
    let mut excluded: Vec<String> = Vec::new();
    let mut data: Vec<Option<String>> = Vec::new(); // Some(comp) or None=Entity
    for term in &q.terms {
        match term {
            QTerm::Read(p) | QTerm::Write(p) => {
                let c = comp_name_of(p);
                required.push(c.clone());
                data.push(Some(c));
            }
            QTerm::With(p) => required.push(comp_name_of(p)),
            QTerm::OptRead(p) | QTerm::OptWrite(p) => data.push(Some(comp_name_of(p))),
            QTerm::Entity => data.push(None),
            // `!T` - collected, not discarded. This arm was empty, so every
            // compiled `!T` matched as though it were not written.
            QTerm::Without(p) => excluded.push(comp_name_of(p)),
        }
    }
    let bindings = aurora_ast::pattern_names(pat);

    // Required component ids array on the stack.
    let ids_ptr = alloc(b, env, required.len().max(1));
    for (i, c) in required.iter().enumerate() {
        let tid = b.ins().iconst(types::I64, comp_id(c));
        store_at(b, ids_ptr, i, tid);
    }
    let n = b.ins().iconst(types::I64, required.len() as i64);
    // And the ids an entity must NOT carry.
    let excl_ptr = alloc(b, env, excluded.len().max(1));
    for (i, c) in excluded.iter().enumerate() {
        let tid = b.ins().iconst(types::I64, comp_id(c));
        store_at(b, excl_ptr, i, tid);
    }
    let xn = b.ins().iconst(types::I64, excluded.len() as i64);
    // `of who` - ONE entity, resolved by row lookup instead of a walk.
    //
    // The KEY is read here, outside the loop, because that is what it means: the
    // entity the caller already has. Everything after this is identical for both
    // forms - the frame, the pointer table, the liveness bytes - which is why
    // `aurora_query_begin_of` shares `push_query_frame` with the walking form
    // rather than reimplementing it. The two differ only in how the match set is
    // COMPUTED, and a second copy of the rest is how `!T` came to be honoured by
    // the interpreter and dropped on the floor here.
    let count = match &q.key {
        Some(k) => {
            let (kv, _) = val(m, b, l, env, k)?;
            let qb = m.declare_func_in_func(env.hosts["query_begin_of"], b.func);
            let qbcall = b.ins().call(qb, &[ids_ptr, n, excl_ptr, xn, kv]);
            b.inst_results(qbcall)[0]
        }
        None => {
            let qb = m.declare_func_in_func(env.hosts["query_begin"], b.func);
            let qbcall = b.ins().call(qb, &[ids_ptr, n, excl_ptr, xn]);
            b.inst_results(qbcall)[0]
        }
    };

    // THE LOOP'S POINTERS, FETCHED ONCE.
    //
    // `query_begin` has already walked the matches, so it also built the entity
    // list and one pointer per match for every required component. Reading those
    // arrays here - before the loop - is what removes the per-entity host calls.
    //
    // Measured before this: 7ns an entity to iterate and 21ns MORE per component
    // the body binds, because each iteration called `query_entity` and then
    // `get_component` once per component. 5000 entities with two components is
    // 15,000 calls a frame. Now it is three, and the body does two loads.
    let qents_f = m.declare_func_in_func(env.hosts["query_entities"], b.func);
    let qents_call = b.ins().call(qents_f, &[]);
    let ents_base = b.inst_results(qents_call)[0];
    // One byte per match, saying whether that entity is still a legitimate
    // target of THIS loop. Despawning or detaching from inside the body clears
    // it; the body then skips that iteration instead of acting on a corpse.
    let qlive_f = m.declare_func_in_func(env.hosts["query_live"], b.func);
    let qlive_call = b.ins().call(qlive_f, &[]);
    let live_base = b.inst_results(qlive_call)[0];
    let mut col_base: Vec<Option<Value>> = Vec::with_capacity(data.len());
    for term in data.iter() {
        match term {
            Some(comp) => {
                let tid = b.ins().iconst(types::I64, comp_id(comp));
                let qc = m.declare_func_in_func(env.hosts["query_col"], b.func);
                let qccall = b.ins().call(qc, &[tid]);
                col_base.push(Some(b.inst_results(qccall)[0]));
            }
            None => col_base.push(None),
        }
    }

    let idx = b.declare_var(types::I64);
    let zero = b.ins().iconst(types::I64, 0);
    b.def_var(idx, zero);
    let count_var = b.declare_var(types::I64);
    b.def_var(count_var, count);

    let header = b.create_block();
    let body_b = b.create_block();
    let exit = b.create_block();
    b.ins().jump(header, &[]);
    b.switch_to_block(header);
    let iv = b.use_var(idx);
    let cv = b.use_var(count_var);
    let c = b.ins().icmp(IntCC::SignedLessThan, iv, cv);
    b.ins().brif(c, body_b, &[], exit, &[]);

    // Created before the body so the liveness skip has somewhere to jump: it
    // must advance to the next entity, exactly as `continue` does.
    let step = b.create_block();

    b.switch_to_block(body_b);
    b.seal_block(body_b);
    // AN ENTITY THAT DIED SINCE THIS LOOP OPENED IS SKIPPED.
    //
    // A match set is fixed when the loop opens, which is what makes spawning
    // during iteration harmless. Removal is not symmetric: `despawn(e)` from
    // inside the body leaves the loop holding a pointer to a row that belongs
    // to nobody, and it went on reading and writing through it.
    //
    // One byte load and a branch, not a host call - asking the runtime per
    // entity is precisely the cost the batched columns removed.
    let laddr = b.ins().iadd(live_base, iv);
    let alive = b.ins().load(types::I8, MemFlags::new(), laddr, 0);
    let live_b = b.create_block();
    b.ins().brif(alive, live_b, &[], step, &[]);
    b.switch_to_block(live_b);
    b.seal_block(live_b);
    // Two loads, no calls: the entity id, and this component's row address.
    let off = b.ins().imul_imm(iv, SLOT as i64);
    let eaddr = b.ins().iadd(ents_base, off);
    let e = b.ins().load(types::I64, MemFlags::new(), eaddr, 0);
    // The innermost open loop owns `cur_entity` for the duration of its body.
    // Saved rather than assigned, so a nested query restores the outer one on
    // its way out instead of leaving every later write attributed to whichever
    // entity the inner loop last saw.
    let outer_entity = l.cur_entity.replace(e);
    for (di, term) in data.iter().enumerate() {
        if let Some(Some(bname)) = bindings.get(di) {
            match term {
                Some(comp) => {
                    let base = col_base[di].expect("required component has a column");
                    let paddr = b.ins().iadd(base, off);
                    let ptr = b.ins().load(types::I64, MemFlags::new(), paddr, 0);
                    bind_name(b, l, env, bname.clone(), ptr, Cty::Struct(comp.clone()));
                }
                None => bind_name(b, l, env, bname.clone(), e, Cty::I64),
            }
        }
    }
    // A query loop is a loop, so `break` and `continue` have to reach it.
    //
    // Without a frame of its own the loop stack held whatever was OUTSIDE, which
    // failed in two ways. At the top level `continue` was rejected as "used
    // outside of a loop" - wrong, but loud. Nested inside a `while` it COMPILED,
    // and jumped to the while's step block: the rest of the query iteration and
    // the rest of the while body both skipped, silently, with no diagnostic
    // anywhere and no error at runtime. `break` left the outer loop entirely.
    //
    // The step block is the index increment, exactly as a counting loop's is, so
    // `continue` moves to the next entity rather than abandoning the query.
    let cont_used = std::rc::Rc::new(std::cell::Cell::new(false));
    l.loops.push(LoopFrame {
        continue_to: step,
        break_to: exit,
        cont_used: cont_used.clone(),
        value: None,
        defer_depth: l.defers.len(),
        query_depth: l.query_depth,
        arena_depth: l.arenas.len(),
        // This one IS a query loop: its exit block closes its own set, so a
        // `break` to it must not close that set as well.
        is_query: true,
    });
    // This loop's match set is on the runtime stack for the whole body, so
    // anything nested inside it is one deeper - and a `return` or a `break` out
    // of here has to close it on the way.
    l.query_depth += 1;
    // THE `where` FILTER, as a guard on the entity, after its bindings exist.
    //
    // `QueryExpr::filter` is in the grammar, parsed, name-resolved, and honoured
    // by the interpreter - and this backend never read it. `grep -n filter` had
    // no hit anywhere in the query lowering, so every COMPILED program iterated
    // the unfiltered match set. Measured: entities with x = 1, 2, 3 and
    // `for p in query<&Pos> where p.x > 2 { n += 1 }` printed 3.
    //
    // HERE and not in `query_begin`, and that is the design decision rather than
    // a convenience: the filter is a language expression over the loop's own
    // bindings, so it cannot be evaluated until they are bound. Making it a
    // match-set filter would mean handing an arbitrary expression to the runtime
    // and putting it in the query cache's key.
    //
    // After `loops.push` and the `query_depth` bump, so a filter containing
    // `continue`, `break` or a nested query is lowered against THIS loop.
    // False jumps to `step` - exactly where `continue` goes - so the entity is
    // skipped and the next one is tried.
    if let Some(filter) = &q.filter {
        let (cond, _) = val(m, b, l, env, filter)?;
        let keep = b.create_block();
        b.ins().brif(cond, keep, &[], step, &[]);
        b.switch_to_block(keep);
        b.seal_block(keep);
    }
    let term = tr_block(m, b, l, env, body)?;
    l.cur_entity = outer_entity;
    l.query_depth -= 1;
    l.loops.pop();
    let body_falls = matches!(term, Term::Val(..));
    if body_falls {
        b.ins().jump(step, &[]);
    }
    b.seal_block(step);
    b.switch_to_block(step);
    // Always the increment. It used to jump straight to the exit when every
    // path out of the body was a `break` or a `return`, on the grounds that the
    // step was then unreachable - but the liveness skip reaches it, and a
    // skipped entity has to advance to the next one rather than end the loop.
    let i2 = b.use_var(idx);
    let one = b.ins().iconst(types::I64, 1);
    let next = b.ins().iadd(i2, one);
    b.def_var(idx, next);
    b.ins().jump(header, &[]);
    b.seal_block(header);
    b.switch_to_block(exit);
    b.seal_block(exit);
    // Done with this loop's matches: the enclosing loop, if any, reads its own
    // again from here on.
    end_queries(m, b, env, 1);
    Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64))
}

// `pattern_names` - positional binding names from a for/match pattern - moved
// to `aurora-ast`, which documents it at the definition.

/// Counting loop with an incrementing `var` while `cmp(var, end())` holds.
// The first four parameters are the backend's context (module, builder,
// locals, env) threaded through every lowering function; the rest are this
// one's real inputs. Bundling the context into a struct is the right fix
// and a backend-wide refactor, not a lint edit.
#[allow(clippy::too_many_arguments)]
fn loop_count(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    var: Variable,
    end: impl Fn(&mut FunctionBuilder) -> Value,
    cc: IntCC,
    body: &Block,
) -> Result<(), String> {
    let header = b.create_block();
    let body_b = b.create_block();
    let step = b.create_block();
    let exit = b.create_block();
    b.ins().jump(header, &[]);
    b.switch_to_block(header);
    let cur = b.use_var(var);
    let e = end(b);
    let c = b.ins().icmp(cc, cur, e);
    b.ins().brif(c, body_b, &[], exit, &[]);
    b.switch_to_block(body_b);
    b.seal_block(body_b);
    // `continue` advances the counter via the step block; `break` exits.
    let cont_used = std::rc::Rc::new(std::cell::Cell::new(false));
    l.loops.push(LoopFrame {
        continue_to: step,
        break_to: exit,
        cont_used: cont_used.clone(),
        value: None,
        defer_depth: l.defers.len(),
        query_depth: l.query_depth,
        arena_depth: l.arenas.len(),
        is_query: false,
    });
    let term = tr_block(m, b, l, env, body)?;
    l.loops.pop();
    let body_falls = matches!(term, Term::Val(..));
    if body_falls {
        b.ins().jump(step, &[]);
    }
    b.seal_block(step);
    b.switch_to_block(step);
    if body_falls || cont_used.get() {
        let cur2 = b.use_var(var);
        let one = b.ins().iconst(types::I64, 1);
        let next = b.ins().iadd(cur2, one);
        b.def_var(var, next);
        b.ins().jump(header, &[]);
    } else {
        b.ins().jump(exit, &[]);
    }
    b.seal_block(header);
    b.switch_to_block(exit);
    b.seal_block(exit);
    Ok(())
}

/// Build a `dyn Trait` fat pointer `[data_ptr, type_id]` from a concrete value.
/// `val` must be an aggregate pointer (structs/enums); `type_name` identifies the
/// concrete type for runtime dispatch.
fn coerce_to_dyn(b: &mut FunctionBuilder, env: &Env, val: Value, type_name: &str) -> Value {
    let ptr = alloc(b, env, 2);
    store_at(b, ptr, 0, val); // data pointer
    let tid = b.ins().iconst(types::I64, comp_id(type_name));
    store_at(b, ptr, 1, tid); // type id
    ptr
}

/// Dynamic method dispatch on a `dyn Trait` value: switch on the runtime type id
/// and call the matching concrete `Type#method`. Args/return are scalar i64.
// The first four parameters are the backend's context (module, builder,
// locals, env) threaded through every lowering function; the rest are this
// one's real inputs. Bundling the context into a struct is the right fix
// and a backend-wide refactor, not a lint edit.
#[allow(clippy::too_many_arguments)]
fn tr_dyn_call(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    trait_name: &str,
    method: &str,
    dyn_val: Value,
    args: &[aurora_ast::Arg],
) -> Result<Term, String> {
    let data_ptr = load_at(b, dyn_val, 0, env.ptr_ty);
    let type_id = load_at(b, dyn_val, 1, types::I64);
    let mut argv = vec![data_ptr]; // self = data pointer
    for a in args {
        argv.push(val(m, b, l, env, &a.value)?.0);
    }
    let types = env.trait_types.get(trait_name).cloned().unwrap_or_default();
    if types.is_empty() {
        return Err(format!(
            "no impls of trait `{trait_name}` for dynamic dispatch"
        ));
    }
    // Return type from the first impl's method (all impls share the signature).
    let ret = env
        .methods
        .get(&(types[0].clone(), method.to_string()))
        .map(|k| env.fns[k].ret.clone())
        .unwrap_or(Cty::I64);
    let result = b.declare_var(ret.clif(env.ptr_ty));
    let cont = b.create_block();

    for tn in &types {
        let Some(key) = env.methods.get(&(tn.clone(), method.to_string())) else {
            continue;
        };
        let id = env.fns[key].id;
        let want = b.ins().iconst(types::I64, comp_id(tn));
        let is_t = b.ins().icmp(IntCC::Equal, type_id, want);
        let call_b = b.create_block();
        let next_b = b.create_block();
        b.ins().brif(is_t, call_b, &[], next_b, &[]);
        b.switch_to_block(call_b);
        b.seal_block(call_b);
        let fref = m.declare_func_in_func(id, b.func);
        let call = b.ins().call(fref, &argv);
        let rv = b.inst_results(call)[0];
        b.def_var(result, rv);
        b.ins().jump(cont, &[]);
        b.switch_to_block(next_b);
        b.seal_block(next_b);
    }
    // No match (shouldn't happen): default to a zero of the right type. Must
    // pick the constant instruction by type — `iconst` with a float type is
    // invalid IR (it panicked the verifier for `dyn` methods returning `f64`).
    let zero = match ret {
        Cty::F64 => b.ins().f64const(0.0),
        Cty::F32 => b.ins().f32const(0.0),
        _ => b.ins().iconst(ret.clif(env.ptr_ty), 0),
    };
    b.def_var(result, zero);
    b.ins().jump(cont, &[]);
    b.switch_to_block(cont);
    b.seal_block(cont);
    Ok(Term::Val(b.use_var(result), ret))
}

/// The address of system `si`'s run condition, or zero when it has none.
///
/// Zero rather than a sentinel function, because the runtime's check is
/// `c == 0 || cond() != 0` - an unconditional system costs one compare, not a
/// call.
fn cond_addr(m: &mut dyn Module, b: &mut FunctionBuilder, env: &Env, si: usize) -> Value {
    match &env.system_conds[si] {
        Some(cond) => {
            let cid = env.fns[cond].id;
            let cref = m.declare_func_in_func(cid, b.func);
            b.ins().func_addr(env.ptr_ty, cref)
        }
        None => b.ins().iconst(env.ptr_ty, 0),
    }
}

/// The `n`th argument of a builtin call, or a diagnostic instead of a panic.
///
/// 64 sites in `tr_call`'s builtin dispatch wrote `args[n]` directly, and 34 of
/// the table's `special` rows reached one of them with no arity check in front.
/// A short call therefore panicked `aurorac` ITSELF with a Rust
/// `index out of bounds` and a backtrace - while `aurorac check` printed
/// "ok: checked 1 item(s), no errors" for the same file, which breaks the
/// invariant ARCHITECTURE.md states, that `check` compiles the same program
/// `run` and `build` do.
///
/// The RULE lives in one place (the arity guard at the top of the builtin
/// dispatch, driven off `Builtin::arity`); this is only what makes reading an
/// argument incapable of aborting the compiler even if some future row escapes
/// that guard. A compiler that panics on bad input reports its own stack
/// instead of the user's mistake.
fn arg_at<'a>(
    name: &str,
    args: &'a [aurora_ast::Arg],
    n: usize,
) -> Result<&'a aurora_ast::Arg, String> {
    args.get(n).ok_or_else(|| {
        format!(
            "`{name}` needs at least {} argument(s), but the call passes {}",
            n + 1,
            args.len()
        )
    })
}

fn tr_call(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    callee: &Expr,
    args: &[aurora_ast::Arg],
) -> Result<Term, String> {
    // Method call `recv.method(args)` -> compiled `Type#method(self, args)`.
    if let ExprKind::Field {
        base,
        field: FieldAccess::Named(mname),
    } = &callee.kind
    {
        let (recv, cty) = val(m, b, l, env, base)?;
        // A METHOD ON A COMPONENT'S FIELD IS A COMPONENT WRITE, and the store
        // inside the method cannot say so.
        //
        // `b.want_x.set(v)` stores through `Held::set`'s `self`, where the
        // component and the entity are both out of scope - so the store path
        // records nothing, and `Held`/`Impulse` are the entire frame-to-tick
        // handoff. Here both are still known, and the bytes either side of the
        // call say whether anything moved. Same digest shape the aggregate path
        // uses, and it covers any nested mutator rather than naming these two.
        let mail = if env.trace {
            element_owner(l, env, base)
                .zip(l.cur_entity)
                .map(|((comp, fname), ent)| {
                    let len = b.ins().iconst(types::I64, byte_size(env, &cty) as i64);
                    let h = m.declare_func_in_func(env.hosts["hash_bytes"], b.func);
                    let call = b.ins().call(h, &[recv, len]);
                    (comp, fname, ent, len, b.inst_results(call)[0])
                })
        } else {
            None
        };
        // `dyn Trait` receiver: dispatch dynamically on the runtime type id.
        if let Cty::Dyn(trait_name) = &cty {
            return tr_dyn_call(m, b, l, env, trait_name, &mname.name, recv, args);
        }
        let (Cty::Struct(tyname) | Cty::Enum(tyname)) = &cty else {
            return Err("method receiver must be a struct/enum in JIT".into());
        };
        let key = env
            .methods
            .get(&(tyname.clone(), mname.name.clone()))
            .ok_or_else(|| format!("method `{}::{}` not compiled", tyname, mname.name))?;
        let (id, ret, sret) = {
            let info = &env.fns[key];
            (info.id, info.ret.clone(), info.sret)
        };
        let sret_ptr = if sret {
            Some(alloc(b, env, agg_slots(env, &ret)))
        } else {
            None
        };
        let mut argv = Vec::new();
        if let Some(sp) = sret_ptr {
            argv.push(sp);
        }
        argv.push(recv); // self
        for a in args {
            argv.push(val(m, b, l, env, &a.value)?.0);
        }
        let fref = m.declare_func_in_func(id, b.func);
        let call = b.ins().call(fref, &argv);
        if let Some((comp, fname, ent, len, before)) = mail {
            let h = m.declare_func_in_func(env.hosts["hash_bytes"], b.func);
            let after = b.ins().call(h, &[recv, len]);
            let after = b.inst_results(after)[0];
            let sysid = b.ins().iconst(types::I64, comp_id(&l.system_name));
            let compid = b.ins().iconst(types::I64, comp_id(&comp));
            let fieldid = b.ins().iconst(types::I64, comp_id(&fname));
            let f = m.declare_func_in_func(env.hosts["trace_write_changed"], b.func);
            b.ins()
                .call(f, &[sysid, compid, fieldid, ent, before, after]);
        }
        let result = sret_ptr.unwrap_or_else(|| b.inst_results(call)[0]);
        return Ok(Term::Val(result, ret));
    }

    let ExprKind::Path(p) = &callee.kind else {
        return Err("JIT supports only direct function calls".into());
    };

    // Enum tuple-variant construction `Enum::Variant(args)`.
    if let Some((enm, idx)) = env.enum_variant(p) {
        let slots = env.enums[&enm].slots;
        let ptr = alloc(b, env, slots);
        let tag = b.ins().iconst(types::I64, idx as i64);
        store_at(b, ptr, 0, tag);
        for (i, a) in args.iter().enumerate() {
            let (v, _) = val(m, b, l, env, &a.value)?;
            store_at(b, ptr, 1 + i, v);
        }
        return Ok(Term::Val(ptr, Cty::Enum(enm)));
    }

    // A multi-segment path is a module-qualified call (`math::square`); joining
    // the segments with `::` matches the flattened, mangled function name. A
    // single segment is a plain name (and the only form builtins/print take),
    // and joins to itself, so `Path::joined` covers both without a branch.
    //
    // THE ONE PLACE THIS RULE IS SPELLED. It used to be written out here and
    // approximated in two others, which is how `infer_cty` came to look up a
    // qualified call by its last segment and type it as i64.
    let mut name = p.joined();
    // AN ASSOCIATED FUNCTION is declared under `{recv}#{name}`, so the joined
    // path never finds it. Rewriting the name here rather than at the call below
    // means the arity check, the sret handling and the argument marshalling all
    // see an ordinary function and need to know nothing about impls.
    //
    // The receiver is whatever the impl's self type is called after flattening,
    // and every way of writing the path arrives at exactly that: `P::make` at
    // top level, `P::make` inside P's own module (which the flattener rewrites
    // to the single segment `m::P`), and `m::P::make` from outside all split to
    // the same head.
    if !env.fns.contains_key(&name) {
        if let Some((head, tail)) = p.split_tail() {
            if let Some(key) = env.assoc_fns.get(&(head, tail.to_string())) {
                name = key.clone();
            }
        }
    }

    // ONE ARITY GUARD, for every builtin the table can describe.
    //
    // 34 `special` rows indexed `args[N]` in their own lowering with nothing in
    // front of it, so `navmesh_build()` - no arguments - panicked the compiler
    // with a Rust `index out of bounds`, and `aurorac check` reported the same
    // file as clean. One guard here, reading the ARITY OFF THE TABLE, is what
    // makes a new builtin covered the day its row lands instead of the day
    // somebody remembers to add a case.
    //
    // `Builtin::arity` answers `None` for a row whose call the table does not
    // fully describe; those fall through exactly as before, and `arg_at` below
    // keeps them from aborting the process. It answers for more rows as the
    // table gains the types to describe them, and this guard covers each one
    // the moment it does, with no edit here.
    //
    // Skipped when a user function owns the name: a program may define `fn
    // len(a, b)` of its own, and refusing it against a builtin's arity would be
    // a new bug in place of the old one.
    if !env.fns.contains_key(&name) {
        if let Some(want) = aurora_abi::lookup(name.as_str()).and_then(|r| r.arity()) {
            if args.len() != want {
                return Err(format!(
                    "`{name}` takes {want} argument(s), but the call passes {}",
                    args.len()
                ));
            }
        }
    }

    // The two surface handles on the build profile. Both are decided HERE, at
    // compile time, so `is_debug()` is a constant and `debug_assert(..)` emits
    // nothing at all in a Release build - not even the evaluation of its
    // argument, which is the whole reason it is not just `assert`.
    if name == "is_debug" {
        if !args.is_empty() {
            return Err("`is_debug()` takes no arguments".into());
        }
        let v = b
            .ins()
            .iconst(types::I64, i64::from(env.build_profile == Profile::Debug));
        return Ok(Term::Val(v, Cty::Bool));
    }
    if name == "debug_assert" {
        if args.len() != 1 {
            return Err("`debug_assert(cond)` takes exactly one argument".into());
        }
        if env.build_profile == Profile::Debug {
            let (cv, _) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
            let f = m.declare_func_in_func(env.hosts["assert"], b.func);
            b.ins().call(f, &[cv]);
        }
        return Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64));
    }

    if name == "print" || name == "println" {
        emit_print(m, b, l, env, args)?;
        if name == "println" {
            let f = m.declare_func_in_func(env.hosts["print_nl"], b.func);
            b.ins().call(f, &[]);
        }
        return Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64));
    }

    // Builtin graphics — native calls into the host rasterizer.
    if aurora_abi::lookup(name.as_str()).is_some_and(|r| r.kind == aurora_abi::Kind::Raster) {
        let mut argv = Vec::with_capacity(args.len());
        for a in args {
            let (v, t) = val(m, b, l, env, &a.value)?;
            // Coords/colors are integers; coerce a stray float to int.
            argv.push(if t == Cty::F32 || t == Cty::F64 {
                b.ins().fcvt_to_sint_sat(types::I64, v)
            } else {
                v
            });
        }
        let host = env.hosts[name.as_str()];
        let f = m.declare_func_in_func(host, b.func);
        let call = b.ins().call(f, &argv);
        let result = if name == "fb_get" {
            b.inst_results(call)[0]
        } else {
            b.ins().iconst(types::I64, 0)
        };
        return Ok(Term::Val(result, Cty::I64));
    }
    if name == "save_ppm" || name == "save_png" {
        if let Some(a) = args.first() {
            let (ptr, len) = str_arg(m, b, l, env, &a.value)?;
            let f = m.declare_func_in_func(env.hosts[name.as_str()], b.func);
            b.ins().call(f, &[ptr, len]);
        }
        return Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64));
    }

    // Data builtins with string arguments and/or string results.
    // `read_file(path) -> str` (out-param [ptr,len] like substr).
    if name == "read_file" {
        let (pp, pl) = str_arg(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let out = alloc(b, env, 2);
        let f = m.declare_func_in_func(env.hosts["read_file"], b.func);
        b.ins().call(f, &[out, pp, pl]);
        return Ok(Term::Val(out, Cty::Str));
    }
    // `write_file(path, contents) -> 1|0`.
    if name == "write_file" {
        let (pp, pl) = str_arg(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let (dp, dl) = str_arg(m, b, l, env, &arg_at(&name, args, 1)?.value)?;
        let f = m.declare_func_in_func(env.hosts["write_file"], b.func);
        let call = b.ins().call(f, &[pp, pl, dp, dl]);
        return Ok(Term::Val(b.inst_results(call)[0], Cty::Bool));
    }
    // EVERY builtin that takes one string and answers an i64, from the table.
    //
    // `file_exists`, `json_parse`, `load_sound`, `r3d_capture`, `image_open` -
    // there is nothing to say about them one at a time, and saying it one at a
    // time is what went wrong: this was two hand-written lists of names, in two
    // places, and a builtin absent from both was a row in the table that the
    // compiler answered "cannot find function" for. The table now spells a
    // string argument `Str`, so the lowering follows from the row and a new one
    // needs no edit here at all.
    // The RESULT TYPE COMES FROM THE ROW TOO. This guard used to read
    // `row.ret == Some(Ty::I64)`, which quietly re-opened the hole the comment
    // above describes: declaring `file_exists` and `r3d_capture` as `Bool` -
    // which is what they are - stopped them matching, so they fell through to
    // "cannot find function `file_exists`" for a name that is a row in the
    // table. Keying a dispatch on the return type is the same defect as keying
    // it on a hand-written list of names, wearing different clothes.
    //
    // `I64` and `Bool` share this lowering because both are one i64-wide result
    // and the no-argument fallback below is a valid zero for each. A `F64`
    // return would need its own zero, so it is deliberately not swept in here.
    if let Some(row) = aurora_abi::lookup(name.as_str()) {
        let ret_ok = matches!(row.ret, Some(aurora_abi::Ty::I64 | aurora_abi::Ty::Bool));
        if row.params == [aurora_abi::Ty::Str] && ret_ok {
            let result = if let Some(a) = args.first() {
                let (pp, pl) = str_arg(m, b, l, env, &a.value)?;
                let f = m.declare_func_in_func(env.hosts[name.as_str()], b.func);
                let call = b.ins().call(f, &[pp, pl]);
                b.inst_results(call)[0]
            } else {
                b.ins().iconst(types::I64, 0)
            };
            return Ok(Term::Val(result, abi_cty(row.ret.expect("checked above"))));
        }
    }
    // `r3d_capture_size(path, w, h) -> 1|0`.
    if name == "r3d_capture_size" {
        let (pp, pl) = str_arg(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let (w, wt) = val(m, b, l, env, &arg_at(&name, args, 1)?.value)?;
        let w = cast(b, w, &wt, &Cty::I64)?;
        let (h, ht) = val(m, b, l, env, &arg_at(&name, args, 2)?.value)?;
        let h = cast(b, h, &ht, &Cty::I64)?;
        let f = m.declare_func_in_func(env.hosts["r3d_capture_size"], b.func);
        let call = b.ins().call(f, &[pp, pl, w, h]);
        return Ok(Term::Val(b.inst_results(call)[0], Cty::Bool));
    }
    // `json_get(h, key)` / `json_has(h, key)` -> i64.
    if name == "json_get" || name == "json_has" {
        let (h, _) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let (kp, kl) = str_arg(m, b, l, env, &arg_at(&name, args, 1)?.value)?;
        let f = m.declare_func_in_func(env.hosts[name.as_str()], b.func);
        let call = b.ins().call(f, &[h, kp, kl]);
        return Ok(Term::Val(b.inst_results(call)[0], Cty::I64));
    }
    // `json_str(h)` / `json_to_str(h)` -> str.
    if name == "json_str" || name == "json_to_str" {
        let (h, _) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let out = alloc(b, env, 2);
        let f = m.declare_func_in_func(env.hosts[name.as_str()], b.func);
        b.ins().call(f, &[out, h]);
        return Ok(Term::Val(out, Cty::Str));
    }
    // `json_key(h, i) -> str`.
    if name == "json_key" {
        let (h, _) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let (idx, _) = val(m, b, l, env, &arg_at(&name, args, 1)?.value)?;
        let out = alloc(b, env, 2);
        let f = m.declare_func_in_func(env.hosts["json_key"], b.func);
        b.ins().call(f, &[out, h, idx]);
        return Ok(Term::Val(out, Cty::Str));
    }
    // `json_set(h, key, child)` / `json_set_bool(h, key, b)` (both end in i64).
    if name == "json_set" || name == "json_set_bool" {
        let (h, _) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let (kp, kl) = str_arg(m, b, l, env, &arg_at(&name, args, 1)?.value)?;
        let (v, vt) = val(m, b, l, env, &arg_at(&name, args, 2)?.value)?;
        let v = cast(b, v, &vt, &Cty::I64)?;
        let f = m.declare_func_in_func(env.hosts[name.as_str()], b.func);
        b.ins().call(f, &[h, kp, kl, v]);
        return Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64));
    }
    // `json_set_num(h, key, x)`.
    if name == "json_set_num" {
        let (h, _) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let (kp, kl) = str_arg(m, b, l, env, &arg_at(&name, args, 1)?.value)?;
        let (v, vt) = val(m, b, l, env, &arg_at(&name, args, 2)?.value)?;
        let v = cast(b, v, &vt, &Cty::F64)?;
        let f = m.declare_func_in_func(env.hosts["json_set_num"], b.func);
        b.ins().call(f, &[h, kp, kl, v]);
        return Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64));
    }
    // `json_set_str(h, key, s)`.
    if name == "json_set_str" {
        let (h, _) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let (kp, kl) = str_arg(m, b, l, env, &arg_at(&name, args, 1)?.value)?;
        let (sp, sl) = str_arg(m, b, l, env, &arg_at(&name, args, 2)?.value)?;
        let f = m.declare_func_in_func(env.hosts["json_set_str"], b.func);
        b.ins().call(f, &[h, kp, kl, sp, sl]);
        return Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64));
    }
    // `json_push_str(h, s)`.
    if name == "json_push_str" {
        let (h, _) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let (sp, sl) = str_arg(m, b, l, env, &arg_at(&name, args, 1)?.value)?;
        let f = m.declare_func_in_func(env.hosts["json_push_str"], b.func);
        b.ins().call(f, &[h, sp, sl]);
        return Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64));
    }
    // `json_write(h, path) -> 1|0`.
    if name == "json_write" {
        let (h, _) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let (pp, pl) = str_arg(m, b, l, env, &arg_at(&name, args, 1)?.value)?;
        let f = m.declare_func_in_func(env.hosts["json_write"], b.func);
        let call = b.ins().call(f, &[h, pp, pl]);
        return Ok(Term::Val(b.inst_results(call)[0], Cty::Bool));
    }
    // `net_set_name("...")` - set the local player's replicated display name from a string.
    if name == "net_set_name" {
        if let Some(a) = args.first() {
            let (ptr, len) = str_arg(m, b, l, env, &a.value)?;
            let f = m.declare_func_in_func(env.hosts["net_set_name"], b.func);
            b.ins().call(f, &[ptr, len]);
        }
        return Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64));
    }
    // `net_set_bot_name(i, "...")` - host sets bot i's replicated display name.
    if name == "net_set_bot_name" {
        if args.len() == 2 {
            let (idx, _) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
            let (ptr, len) = str_arg(m, b, l, env, &arg_at(&name, args, 1)?.value)?;
            let f = m.declare_func_in_func(env.hosts["net_set_bot_name"], b.func);
            b.ins().call(f, &[idx, ptr, len]);
        }
        return Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64));
    }

    // Asset + scene builtins: take a path string, return an i64 status.
    if name == "draw_text" {
        // draw_text(x, y, text, px, color)
        if args.len() == 5 {
            let (x, _) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
            let (y, _) = val(m, b, l, env, &arg_at(&name, args, 1)?.value)?;
            let (tp, tl) = str_arg(m, b, l, env, &arg_at(&name, args, 2)?.value)?;
            let (px, _) = val(m, b, l, env, &arg_at(&name, args, 3)?.value)?;
            let (col, _) = val(m, b, l, env, &arg_at(&name, args, 4)?.value)?;
            let f = m.declare_func_in_func(env.hosts["draw_text"], b.func);
            b.ins().call(f, &[x, y, tp, tl, px, col]);
        }
        return Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64));
    }
    // Builtins taking one string and returning nothing: gather a clip, name the
    // rig it was authored on, name the bone allowed to carry root travel.
    if matches!(
        name.as_str(),
        "r3d_clip_rig" | "r3d_clip_add" | "r3d_clip_root"
    ) {
        let (ptr, len) = str_arg(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let f = m.declare_func_in_func(env.hosts[name.as_str()], b.func);
        b.ins().call(f, &[ptr, len]);
        return Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64));
    }

    // Two strings, returning nothing: a bone rename, an atlas by material name.
    if matches!(name.as_str(), "r3d_bone_map" | "r3d_material_texture") {
        let (ap, al) = str_arg(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let (bp, bl) = str_arg(m, b, l, env, &arg_at(&name, args, 1)?.value)?;
        let f = m.declare_func_in_func(env.hosts[name.as_str()], b.func);
        b.ins().call(f, &[ap, al, bp, bl]);
        return Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64));
    }

    // `r3d_load_part(path, host) -> i64`: a string and a handle.
    if name == "r3d_load_part" {
        let (ptr, len) = str_arg(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let (host, _) = val(m, b, l, env, &arg_at(&name, args, 1)?.value)?;
        let f = m.declare_func_in_func(env.hosts["r3d_load_part"], b.func);
        let call = b.ins().call(f, &[ptr, len, host]);
        return Ok(Term::Val(b.inst_results(call)[0], Cty::I64));
    }

    // `gpu_render("<wgsl>", time_ms)` — run a fragment shader into the framebuffer.
    if name == "gpu_render" {
        if let Some(ExprKind::Str(s)) = args.first().map(|a| &a.value.kind) {
            let (ptr, len) = emit_str_data(m, b, env, s)?;
            let time = if let Some(a) = args.get(1) {
                let (v, t) = val(m, b, l, env, &a.value)?;
                if t == Cty::F32 || t == Cty::F64 {
                    b.ins().fcvt_to_sint_sat(types::I64, v)
                } else {
                    v
                }
            } else {
                b.ins().iconst(types::I64, 0)
            };
            let f = m.declare_func_in_func(env.hosts["gpu_render"], b.func);
            b.ins().call(f, &[ptr, len, time]);
        }
        return Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64));
    }

    // String operations on `Str` values.
    if name == "char_at" {
        let (sp, sl) = str_arg(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let (iv, _) = val(m, b, l, env, &arg_at(&name, args, 1)?.value)?;
        let f = m.declare_func_in_func(env.hosts["str_char_at"], b.func);
        let call = b.ins().call(f, &[sp, sl, iv]);
        return Ok(Term::Val(b.inst_results(call)[0], Cty::I64));
    }
    if name == "starts_with" {
        let (sp, sl) = str_arg(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let (pp, pl) = str_arg(m, b, l, env, &arg_at(&name, args, 1)?.value)?;
        let f = m.declare_func_in_func(env.hosts["str_starts_with"], b.func);
        let call = b.ins().call(f, &[sp, sl, pp, pl]);
        // `Cty::Bool`, because the table says `Bool`. It said `I64` here, so
        // `print(starts_with(..))` wrote `1` where `print(is_i64(..))` - the
        // same declared type, reached through the table-driven path - wrote
        // `true`. The bits are identical, which is why nothing caught it.
        return Ok(Term::Val(b.inst_results(call)[0], Cty::Bool));
    }
    if name == "substr" {
        let (sp, sl) = str_arg(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let (start, _) = val(m, b, l, env, &arg_at(&name, args, 1)?.value)?;
        let (n, _) = val(m, b, l, env, &arg_at(&name, args, 2)?.value)?;
        let out = alloc(b, env, 2);
        let f = m.declare_func_in_func(env.hosts["str_substr"], b.func);
        b.ins().call(f, &[out, sp, sl, start, n]);
        return Ok(Term::Val(out, Cty::Str));
    }

    // `par_for(out_array, closure)` — fill `out[i] = closure(i)` across threads.
    if name == "par_for" {
        let (out, oct) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let n = match &oct {
            Cty::Array(_, n) => *n as i64,
            _ => return Err("par_for expects an array as its first argument in JIT".into()),
        };
        let (cl, _) = val(m, b, l, env, &arg_at(&name, args, 1)?.value)?;
        let fn_ptr = load_at(b, cl, 0, env.ptr_ty);
        let env_ptr = load_at(b, cl, 1, env.ptr_ty);
        let nv = b.ins().iconst(types::I64, n);
        let f = m.declare_func_in_func(env.hosts["par_for"], b.func);
        b.ins().call(f, &[out, nv, fn_ptr, env_ptr]);
        return Ok(Term::Val(out, oct));
    }

    // `navmesh_build(verts, indices)` / `phys3d_add_trimesh(verts, indices)` -
    // take an `[f64; N]` vertex array (N/3 vertices, xyz each) and an `[i64; M]`
    // triangle-index array; the counts are derived from the array lengths.
    if name == "navmesh_build" || name == "phys3d_add_trimesh" {
        let (vp, vt) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let vcount = match &vt {
            Cty::Array(_, n) => (*n as i64) / 3,
            _ => return Err(format!("{name} expects an [f64; N] vertex array in JIT")),
        };
        let (ip, it) = val(m, b, l, env, &arg_at(&name, args, 1)?.value)?;
        let icount = match &it {
            Cty::Array(_, n) => *n as i64,
            _ => return Err(format!("{name} expects an [i64; M] index array in JIT")),
        };
        let vn = b.ins().iconst(types::I64, vcount);
        let inn = b.ins().iconst(types::I64, icount);
        let f = m.declare_func_in_func(env.hosts[name.as_str()], b.func);
        let call = b.ins().call(f, &[vp, vn, ip, inn]);
        return Ok(Term::Val(b.inst_results(call)[0], Cty::I64));
    }

    // `gpu_compute(wgsl, arr)` — run a compute shader over an `[f64; n]` array
    // in place on the GPU; returns the (mutated) array.
    if name == "gpu_compute" {
        let (wp, wl) = str_arg(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let (arr, at) = val(m, b, l, env, &arg_at(&name, args, 1)?.value)?;
        let n = match &at {
            Cty::Array(_, n) => *n as i64,
            _ => return Err("gpu_compute expects an array argument in JIT".into()),
        };
        let nv = b.ins().iconst(types::I64, n);
        let f = m.declare_func_in_func(env.hosts["gpu_compute"], b.func);
        b.ins().call(f, &[wp, wl, arr, nv]);
        return Ok(Term::Val(arr, at));
    }

    // Networking builtins (reliable UDP messaging).
    if name == "net_bind" {
        let (port, _) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let f = m.declare_func_in_func(env.hosts["net_bind"], b.func);
        let call = b.ins().call(f, &[port]);
        return Ok(Term::Val(b.inst_results(call)[0], Cty::I64));
    }
    if name == "net_send" {
        let (p, len) = str_arg(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let f = m.declare_func_in_func(env.hosts["net_send"], b.func);
        let call = b.ins().call(f, &[p, len]);
        return Ok(Term::Val(b.inst_results(call)[0], Cty::I64));
    }
    // `net_connect(host_str, port)` and `net_join(host_str, port)` - a host string plus a port.
    //
    // net_connect used to share net_send's branch, which passes a string and nothing else, so
    // the port never reached the runtime and the host alone was parsed as a socket address -
    // "127.0.0.1" is not one, so every call failed. It takes the same shape as net_join now.
    if name == "net_connect" || name == "net_join" {
        let (p, len) = str_arg(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let (port, pt) = val(m, b, l, env, &arg_at(&name, args, 1)?.value)?;
        let port = if pt == Cty::F32 || pt == Cty::F64 {
            b.ins().fcvt_to_sint_sat(types::I64, port)
        } else {
            port
        };
        let f = m.declare_func_in_func(env.hosts[name.as_str()], b.func);
        let call = b.ins().call(f, &[p, len, port]);
        return Ok(Term::Val(b.inst_results(call)[0], Cty::I64));
    }
    if name == "net_recv" {
        let out = alloc(b, env, 2);
        let f = m.declare_func_in_func(env.hosts["net_recv"], b.func);
        b.ins().call(f, &[out]);
        return Ok(Term::Val(out, Cty::Str));
    }
    // `net_sim(move_closure, state_len, input_len)` - register the game's Aurora
    // simulation step. The closure is a `[fn_ptr, env_ptr]` pair (called natively
    // by the netcode each tick over a raw state/input blob, just like par_for).
    if name == "net_sim" {
        // SAFETY GUARD: the netcode STORES this closure and calls it every tick, long after
        // the current function returns. Aurora allocates a closure's captured environment on
        // the creating function's stack frame (see `alloc`), so any capture becomes a dangling
        // pointer once we return -> use-after-free (a segfault that typically strikes the first
        // time the stored callback runs). Reject captures up front with an actionable message.
        if let Some(a0) = args.first() {
            if let Some(lam) = env.closures.get(&a0.value.span) {
                if let Some(caps) = env.lambda_captures.get(lam) {
                    if !caps.is_empty() {
                        return Err(format!(
                            "closure passed to `net_sim` captures outer variable(s) [{}]; the netcode \
                             stores it and runs it on later ticks, after this function returns, so the \
                             captured value (held on this stack frame) dangles. Capture nothing: pass \
                             data through the state/input blob, or recompute it inside the closure.",
                            caps.join(", ")
                        ));
                    }
                }
            }
        }
        let (cl, _) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let fn_ptr = load_at(b, cl, 0, env.ptr_ty);
        let env_ptr = load_at(b, cl, 1, env.ptr_ty);
        let to_i = |b: &mut FunctionBuilder, v: Value, t: &Cty| {
            if *t == Cty::F32 || *t == Cty::F64 {
                b.ins().fcvt_to_sint_sat(types::I64, v)
            } else {
                v
            }
        };
        let (sl, slt) = val(m, b, l, env, &arg_at(&name, args, 1)?.value)?;
        let (il, ilt) = val(m, b, l, env, &arg_at(&name, args, 2)?.value)?;
        let sl = to_i(b, sl, &slt);
        let il = to_i(b, il, &ilt);
        let f = m.declare_func_in_func(env.hosts["net_sim"], b.func);
        b.ins().call(f, &[fn_ptr, env_ptr, sl, il]);
        return Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64));
    }
    // `net_serve(server_closure)` - run the authoritative server loop on its own thread. Like
    // net_sim it takes a `[fn_ptr, env_ptr]` closure pair; the engine spawns a thread that calls it.
    if name == "net_serve" {
        // SAFETY GUARD: the server closure runs on ITS OWN thread and must capture nothing (it
        // cannot reference the spawning thread's stack, which may vanish under it). Same dangling
        // stack-env problem as net_sim - reject captures with a clear message.
        if let Some(a0) = args.first() {
            if let Some(lam) = env.closures.get(&a0.value.span) {
                if let Some(caps) = env.lambda_captures.get(lam) {
                    if !caps.is_empty() {
                        return Err(format!(
                            "closure passed to `net_serve` captures outer variable(s) [{}]; it runs on \
                             a separate thread after this function returns, so the captured value (held \
                             on this stack frame) dangles. Capture nothing: the server closure must set \
                             up its own state inside itself.",
                            caps.join(", ")
                        ));
                    }
                }
            }
        }
        let (cl, _) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let fn_ptr = load_at(b, cl, 0, env.ptr_ty);
        let env_ptr = load_at(b, cl, 1, env.ptr_ty);
        let f = m.declare_func_in_func(env.hosts["net_serve"], b.func);
        b.ins().call(f, &[fn_ptr, env_ptr]);
        return Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64));
    }
    // `text_width(text, px)` - pixel width for centering. Works for a string LITERAL
    // or any runtime string value (str_arg handles both), so e.g. text_width(name, 18)
    // on a dynamic label/username measures correctly instead of returning 0.
    if name == "text_width" {
        if let Some(a) = args.first() {
            let (ptr, len) = str_arg(m, b, l, env, &a.value)?;
            let px = if let Some(a) = args.get(1) {
                let (v, t) = val(m, b, l, env, &a.value)?;
                if t == Cty::F32 || t == Cty::F64 {
                    b.ins().fcvt_to_sint_sat(types::I64, v)
                } else {
                    v
                }
            } else {
                b.ins().iconst(types::I64, 0)
            };
            let f = m.declare_func_in_func(env.hosts["text_width"], b.func);
            let call = b.ins().call(f, &[ptr, len, px]);
            return Ok(Term::Val(b.inst_results(call)[0], Cty::I64));
        }
        return Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64));
    }

    // `net_send_input(input_array)` - submit this tick's input blob from an
    // `[f64; n]` array (the length is taken from the array type).
    if name == "net_send_input" {
        let (arr, at) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let n = match &at {
            Cty::Array(_, n) => *n as i64,
            _ => return Err("net_send_input expects an [f64; n] array in JIT".into()),
        };
        let nv = b.ins().iconst(types::I64, n);
        let f = m.declare_func_in_func(env.hosts["net_send_input"], b.func);
        let call = b.ins().call(f, &[arr, nv]);
        return Ok(Term::Val(b.inst_results(call)[0], Cty::I64));
    }

    // `save_settings(arr)` / `load_settings(arr)` - persist/restore an [f64; n] blob to
    // a fixed file. Length is taken from the array type (like net_send_input).
    if name == "save_settings" || name == "load_settings" {
        let (arr, at) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let n = match &at {
            Cty::Array(_, n) => *n as i64,
            _ => return Err("save_settings/load_settings expect an [f64; n] array".into()),
        };
        let nv = b.ins().iconst(types::I64, n);
        let f = m.declare_func_in_func(env.hosts[name.as_str()], b.func);
        let call = b.ins().call(f, &[arr, nv]);
        return Ok(Term::Val(b.inst_results(call)[0], Cty::I64));
    }

    // Type-aware scalar builtins (physics, pathfinding): each argument is
    // coerced to the host function's declared parameter type and the result is
    // returned with the right `Cty` (e.g. `phys_x` returns `f64`).
    if let Some((params, ret)) = scalar_builtin_sig(name.as_str()) {
        if args.len() == params.len() {
            let mut argv = Vec::with_capacity(args.len());
            for (a, pc) in args.iter().zip(params.iter()) {
                let (v, t) = val(m, b, l, env, &a.value)?;
                argv.push(cast(b, v, &t, &abi_cty(*pc))?);
            }
            let f = m.declare_func_in_func(env.hosts[name.as_str()], b.func);
            let call = b.ins().call(f, &argv);
            let result = match ret {
                Some(_) => b.inst_results(call)[0],
                None => b.ins().iconst(types::I64, 0),
            };
            return Ok(Term::Val(result, ret.map_or(Cty::I64, abi_cty)));
        }
    }

    // Text builtins: same table-driven dispatch, extended to `str`. A `Str`
    // parameter is one Aurora argument passed as its two slots, and a `Str`
    // result is a caller-allocated 2-slot out-pointer passed first.
    if let Some(row) = aurora_abi::text_row(name.as_str()) {
        if Some(args.len()) == row.arity() {
            let mut argv = Vec::new();
            if row.ret == Some(aurora_abi::Ty::Str) {
                argv.push(alloc(b, env, 2));
            }
            // One row parameter, one argument. This used to walk a `Ptr` and
            // then step over the `I64` after it, because a string was spelled as
            // the two slots it occupies and the loop had to re-derive which
            // pairs of slots were one argument. The row says `Str` now.
            for (pc, a) in row.params.iter().zip(args.iter()) {
                if *pc == aurora_abi::Ty::Str {
                    let (ptr, len) = str_arg(m, b, l, env, &a.value)?;
                    argv.push(ptr);
                    argv.push(len);
                } else {
                    let (v, t) = val(m, b, l, env, &a.value)?;
                    argv.push(cast(b, v, &t, &abi_cty(*pc))?);
                }
            }
            let f = m.declare_func_in_func(env.hosts[name.as_str()], b.func);
            let call = b.ins().call(f, &argv);
            return Ok(match row.ret {
                Some(aurora_abi::Ty::Str) => Term::Val(argv[0], Cty::Str),
                Some(t) => Term::Val(b.inst_results(call)[0], abi_cty(t)),
                None => Term::Val(b.ins().iconst(types::I64, 0), Cty::I64),
            });
        }
    }

    // `frame_reset()` — free the frame arena (no args, no result).
    if name == "frame_reset" {
        let f = m.declare_func_in_func(env.hosts["frame_reset"], b.func);
        b.ins().call(f, &[]);
        return Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64));
    }

    // Audio + windowing + input builtins: all-integer arguments, and the row
    // says whether the result is kept.
    //
    // This asked the TABLE nothing and named sixteen builtins here, then named
    // eight of them again below to decide whether the call's result survived -
    // so a value-returning builtin added to the first list and forgotten in the
    // second had its result quietly replaced with a zero. Rule 11 is about
    // exactly this list, and `Kind::Raster` already carries the same lesson in
    // its own doc: a name list beside a lowering drifts, and `fill_rect_alpha`
    // was a row in the table the compiler could not find.
    if aurora_abi::lookup(name.as_str()).is_some_and(|b| b.kind == aurora_abi::Kind::HostInt) {
        let mut argv = Vec::with_capacity(args.len());
        for a in args {
            let (v, t) = val(m, b, l, env, &a.value)?;
            argv.push(if t == Cty::F32 || t == Cty::F64 {
                b.ins().fcvt_to_sint_sat(types::I64, v)
            } else {
                v
            });
        }
        let f = m.declare_func_in_func(env.hosts[name.as_str()], b.func);
        let call = b.ins().call(f, &argv);
        // The return column, not a second list of the same names.
        let returns_int = aurora_abi::lookup(name.as_str()).is_some_and(|b| b.ret.is_some());
        let result = if returns_int {
            b.inst_results(call)[0]
        } else {
            b.ins().iconst(types::I64, 0)
        };
        return Ok(Term::Val(result, Cty::I64));
    }

    // ECS builtins (native runtime).
    if name == "spawn" {
        let f = m.declare_func_in_func(env.hosts["spawn_entity"], b.func);
        let call = b.ins().call(f, &[]);
        let e = b.inst_results(call)[0];
        for a in args {
            let (cptr, cty) = val(m, b, l, env, &a.value)?;
            let Cty::Struct(cname) = &cty else {
                return Err("spawn arguments must be components (JIT)".into());
            };
            let tid = b.ins().iconst(types::I64, comp_id(cname));
            let nbytes = byte_size(env, &cty);
            let size = b.ins().iconst(types::I64, nbytes as i64);
            let sf = m.declare_func_in_func(env.hosts["store_component"], b.func);
            b.ins().call(sf, &[e, tid, cptr, size]);
            let cname = cname.clone();
            note_enter_on_store(m, b, env, &cname, cptr, e);
        }
        return Ok(Term::Val(e, Cty::I64));
    }
    // `attach(e, C { .. }, ..)` - `spawn`'s loop with the entity supplied rather
    // than minted. The same host call, because giving a component to an entity
    // that already exists and giving one to an entity being born are the same
    // operation on storage keyed by `(entity, component)`.
    if name == "attach" {
        if args.is_empty() {
            return Err("attach needs an entity: attach(e, C { .. }) (JIT)".into());
        }
        let (e, _) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        for a in &args[1..] {
            let (cptr, cty) = val(m, b, l, env, &a.value)?;
            let Cty::Struct(cname) = &cty else {
                return Err("attach takes components after the entity (JIT)".into());
            };
            let tid = b.ins().iconst(types::I64, comp_id(cname));
            let nbytes = byte_size(env, &cty);
            let size = b.ins().iconst(types::I64, nbytes as i64);
            let sf = m.declare_func_in_func(env.hosts["store_component"], b.func);
            b.ins().call(sf, &[e, tid, cptr, size]);
            let cname = cname.clone();
            note_enter_on_store(m, b, env, &cname, cptr, e);
        }
        return Ok(Term::Val(e, Cty::I64));
    }
    // `detach(e, C, ..)` - the components are NAMED, not built. There is no value
    // to take apart, so the argument is read as a path rather than evaluated:
    // `detach(e, Shown)`, never `detach(e, Shown { .. })`.
    if name == "detach" {
        if args.is_empty() {
            return Err("detach needs an entity: detach(e, C) (JIT)".into());
        }
        let (e, _) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        for a in &args[1..] {
            let ExprKind::Path(p) = &a.value.kind else {
                return Err("detach names a component type, not a value (JIT)".into());
            };
            let Some(seg) = p.segments.last() else {
                return Err("detach was given an empty path (JIT)".into());
            };
            let cname = seg.ident.name.to_string();
            let tid = b.ins().iconst(types::I64, comp_id(&cname));
            let df = m.declare_func_in_func(env.hosts["drop_component"], b.func);
            b.ins().call(df, &[e, tid]);
        }
        return Ok(Term::Val(e, Cty::I64));
    }
    if name == "despawn" {
        let (e, _) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let f = m.declare_func_in_func(env.hosts["despawn"], b.func);
        b.ins().call(f, &[e]);
        return Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64));
    }
    // `entity_alive(e)` - the escape hatch for holding a handle across a despawn.
    //
    // Deliberately a question you have to ask: every other use of a stale handle
    // is loud, so code that keeps one has to say so.
    if name == "entity_alive" {
        let (e, _) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let f = m.declare_func_in_func(env.hosts["entity_alive"], b.func);
        let call = b.ins().call(f, &[e]);
        let n = b.inst_results(call)[0];
        // `Cty::Bool`, from the table's row. See the note on `starts_with`:
        // spelling a type here that the table already states is how one
        // declared `Bool` came to print in two vocabularies.
        return Ok(Term::Val(n, Cty::Bool));
    }
    if name == "entity_count" {
        let f = m.declare_func_in_func(env.hosts["entity_count"], b.func);
        let call = b.ins().call(f, &[]);
        let n = b.inst_results(call)[0];
        return Ok(Term::Val(n, Cty::I64));
    }
    if name == "world_hash" {
        let f = m.declare_func_in_func(env.hosts["world_hash"], b.func);
        let call = b.ins().call(f, &[]);
        let n = b.inst_results(call)[0];
        return Ok(Term::Val(n, Cty::I64));
    }
    if name == "world_hash_of" {
        let (tid, _) = val(m, b, l, env, &arg_at(&name, args, 0)?.value)?;
        let f = m.declare_func_in_func(env.hosts["world_hash_of"], b.func);
        let call = b.ins().call(f, &[tid]);
        let n = b.inst_results(call)[0];
        return Ok(Term::Val(n, Cty::I64));
    }
    if name == "world_clear" {
        let f = m.declare_func_in_func(env.hosts["world_clear"], b.func);
        b.ins().call(f, &[]);
        return Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64));
    }
    if name == "run_systems" {
        // The fixed schedule first, and on its own clock.
        //
        // `stage(FixedUpdate)` systems run once per whole simulation step the
        // frame owes - possibly zero times, possibly several - so that rules
        // written in ticks mean the same thing however long frames take. The
        // whole schedule goes to the runtime in one call, flattened with a
        // length per layer, because the accumulator loop belongs in Rust rather
        // than in emitted code and a multi-system layer must still run
        // concurrently once inside it.
        // THE CLOCK ADVANCES BECAUSE TIME PASSES, NOT BECAUSE SOMETHING WANTS IT.
        //
        // This call used to be emitted only when `fixed_layers` was non-empty,
        // which read as an obvious economy: no fixed systems, nothing to run.
        // But `aurora_run_fixed` does not only RUN the fixed schedule, it is
        // also the only thing that advances the fixed clock - so a program with
        // no `stage(FixedUpdate)` system had no clock at all. `tick_count()`
        // answered 0 forever, `tick_alpha()` 0, and both stayed callable and
        // documented as "fixed ticks simulated since the program started".
        //
        // Measured, ten frames at a pinned 1/60 dt: `tick_count()` = 0 with no
        // fixed system, 10 with one trivial one. Nothing warned; the number was
        // simply wrong, and every rule written against it was wrong with it.
        //
        // The runtime already handles the empty case correctly - it advances
        // `ticks` BEFORE returning early on `n_layers == 0`, and never reads the
        // pointers - so an empty schedule passes nulls and costs one call.
        let (fns, conds, lens) = if env.fixed_layers.is_empty() {
            let null = b.ins().iconst(env.ptr_ty, 0);
            (null, null, null)
        } else {
            let total: usize = env.fixed_layers.iter().map(|l| l.len()).sum();
            let fns = alloc(b, env, total);
            // One condition address per system, or zero for "always runs". The
            // runtime re-reads them on every STEP, not once per frame.
            let conds = alloc(b, env, total);
            let lens = alloc(b, env, env.fixed_layers.len());
            let mut at = 0usize;
            for (li, layer) in env.fixed_layers.iter().enumerate() {
                let n = b.ins().iconst(types::I64, layer.len() as i64);
                store_at(b, lens, li, n);
                for &si in layer {
                    let id = env.fns[&env.system_order[si]].id;
                    let fref = m.declare_func_in_func(id, b.func);
                    let faddr = b.ins().func_addr(env.ptr_ty, fref);
                    store_at(b, fns, at, faddr);
                    let caddr = cond_addr(m, b, env, si);
                    store_at(b, conds, at, caddr);
                    at += 1;
                }
            }
            (fns, conds, lens)
        };
        let dt_f = m.declare_func_in_func(env.hosts["frame_dt"], b.func);
        let dt_call = b.ins().call(dt_f, &[]);
        let dt = b.inst_results(dt_call)[0];
        let n_layers = b.ins().iconst(types::I64, env.fixed_layers.len() as i64);
        let run_fixed = m.declare_func_in_func(env.hosts["run_fixed"], b.func);
        b.ins().call(run_fixed, &[fns, conds, lens, n_layers, dt]);

        // Then the frame schedule, layer by layer. A single-system layer is a
        // direct call; a multi-system layer is handed to `aurora_run_parallel`,
        // which runs its (provably non-conflicting, unordered) systems
        // concurrently over the shared world. Layer order preserves declaration
        // order for every conflicting or explicitly-ordered pair.
        for layer in &env.system_layers {
            if layer.len() == 1 {
                let si = layer[0];
                let id = env.fns[&env.system_order[si]].id;
                let fref = m.declare_func_in_func(id, b.func);
                match &env.system_conds[si] {
                    // A lone conditional system is a branch here rather than a
                    // one-element array handed to the runtime.
                    Some(cond) => {
                        let cid = env.fns[cond].id;
                        let cref = m.declare_func_in_func(cid, b.func);
                        let call = b.ins().call(cref, &[]);
                        let ok = b.inst_results(call)[0];
                        let run_b = b.create_block();
                        let skip_b = b.create_block();
                        b.ins().brif(ok, run_b, &[], skip_b, &[]);
                        b.switch_to_block(run_b);
                        b.seal_block(run_b);
                        b.ins().call(fref, &[]);
                        b.ins().jump(skip_b, &[]);
                        b.switch_to_block(skip_b);
                        b.seal_block(skip_b);
                    }
                    None => {
                        b.ins().call(fref, &[]);
                    }
                }
            } else {
                let arr = alloc(b, env, layer.len());
                let conds = alloc(b, env, layer.len());
                for (k, &si) in layer.iter().enumerate() {
                    let id = env.fns[&env.system_order[si]].id;
                    let fref = m.declare_func_in_func(id, b.func);
                    let faddr = b.ins().func_addr(env.ptr_ty, fref);
                    store_at(b, arr, k, faddr);
                    let caddr = cond_addr(m, b, env, si);
                    store_at(b, conds, k, caddr);
                }
                let n = b.ins().iconst(types::I64, layer.len() as i64);
                let run_par = m.declare_func_in_func(env.hosts["run_parallel"], b.func);
                b.ins().call(run_par, &[arr, conds, n]);
            }
        }
        return Ok(Term::Val(b.ins().iconst(types::I64, 0), Cty::I64));
    }

    // Indirect call: a local variable holding a closure pair [fn_ptr, env_ptr].
    if let Some((var, Cty::Fn(param_ctys, ret_cty))) = l.scope.get(&name).cloned() {
        let cl = b.use_var(var);
        let fn_ptr = load_at(b, cl, 0, env.ptr_ty);
        let env_ptr = load_at(b, cl, 1, env.ptr_ty);
        let mut argv = vec![env_ptr];
        for (idx, a) in args.iter().enumerate() {
            let (av, at) = val(m, b, l, env, &a.value)?;
            // Coerce the argument to the closure's declared parameter type
            // (a real numeric conversion, e.g. i64→f64), then pass it in a raw
            // i64 slot; the lambda reinterprets it. This keeps the call and the
            // lambda body in agreement even for inferred/unannotated params.
            let pc = param_ctys.get(idx).cloned().unwrap_or(at.clone());
            let coerced = cast(b, av, &at, &pc)?;
            argv.push(to_i64_bits(b, coerced, &pc));
        }
        let mut sig = cranelift::codegen::ir::Signature::new(m.target_config().default_call_conv);
        for _ in &argv {
            sig.params.push(AbiParam::new(types::I64));
        }
        sig.returns.push(AbiParam::new(types::I64));
        let sigref = b.import_signature(sig);
        let call = b.ins().call_indirect(sigref, fn_ptr, &argv);
        // The result comes back as i64 bits; reinterpret to the closure's
        // declared return type.
        let raw = b.inst_results(call)[0];
        let result = from_i64_bits(b, raw, &ret_cty);
        return Ok(Term::Val(result, (*ret_cty).clone()));
    }

    let mut typed = Vec::with_capacity(args.len());
    for a in args {
        typed.push(val(m, b, l, env, &a.value)?);
    }
    if let Some(result) = math_builtin(b, &name, &typed) {
        return Ok(Term::Val(result.0, result.1));
    }

    // Transcendental math (sin/cos/tan/pow/log/exp/atan2): no native Cranelift
    // instruction, so these are host calls into libm. Args are coerced to f64;
    // the result is demoted back to f32 if the (first) argument was f32, so the
    // builtin is float-width-preserving like the native ones.
    // SELECTED FROM THE TABLE, not from a list of names beside it.
    //
    // This was `matches!(name, "sin" | "cos" | ...)` with a second `matches!`
    // deciding one argument or two - a copy of the row set AND a copy of each
    // row's arity, in the crate that already reads the table for everything
    // else. It is the same shape that shipped `fill_rect_alpha` as a row the
    // compiler refused to find, and it had already cost a step: adding acos,
    // asin and atan meant editing this list, and forgetting to would have
    // compiled them into a call with the wrong float width and no diagnostic.
    //
    // The predicate is exact: a `special` row whose parameters are all F64 and
    // which returns F64 is a libm call and there is nothing else in the table
    // shaped like that. `transcendental_rows_are_exactly_the_libm_calls` in
    // aurora-abi states which names those are, in the manual's vocabulary, so
    // this cannot quietly start matching something new.
    let libm = aurora_abi::lookup(name.as_str()).filter(|b| {
        b.kind == aurora_abi::Kind::Special
            && b.ret == Some(aurora_abi::Ty::F64)
            && !b.params.is_empty()
            && b.params.iter().all(|t| *t == aurora_abi::Ty::F64)
    });
    if let Some(row) = libm {
        let want = row.params.len();
        if typed.len() == want && typed.iter().all(|(_, t)| *t == Cty::F32 || *t == Cty::F64) {
            let was_f32 = typed[0].1 == Cty::F32;
            let mut argv = Vec::with_capacity(want);
            for (v, t) in &typed {
                argv.push(if *t == Cty::F32 {
                    b.ins().fpromote(types::F64, *v)
                } else {
                    *v
                });
            }
            let f = m.declare_func_in_func(env.hosts[name.as_str()], b.func);
            let call = b.ins().call(f, &argv);
            let r = b.inst_results(call)[0];
            return if was_f32 {
                Ok(Term::Val(b.ins().fdemote(types::F32, r), Cty::F32))
            } else {
                Ok(Term::Val(r, Cty::F64))
            };
        }
    }

    // `len(x)` — string length (slot 1) or fixed-array length.
    if name == "len" {
        if let Some((v, t)) = typed.first() {
            let n = match t {
                Cty::Str => load_at(b, *v, 1, types::I64),
                Cty::Array(_, n) => b.ins().iconst(types::I64, *n as i64),
                _ => b.ins().iconst(types::I64, 0),
            };
            return Ok(Term::Val(n, Cty::I64));
        }
    }

    // `str(x)` — convert a value to a string.
    if name == "str" {
        if let Some((v, t)) = typed.first().cloned() {
            if t == Cty::Str {
                return Ok(Term::Val(v, Cty::Str));
            }
            let out = alloc(b, env, 2);
            if t == Cty::Bool {
                let f = m.declare_func_in_func(env.hosts["bool_to_str"], b.func);
                b.ins().call(f, &[out, v]);
            } else if t == Cty::Char {
                let f = m.declare_func_in_func(env.hosts["char_to_str"], b.func);
                b.ins().call(f, &[out, v]);
            } else if t == Cty::F32 || t == Cty::F64 {
                let v64 = if t == Cty::F32 {
                    b.ins().fpromote(types::F64, v)
                } else {
                    v
                };
                let f = m.declare_func_in_func(env.hosts["float_to_str"], b.func);
                b.ins().call(f, &[out, v64]);
            } else {
                let f = m.declare_func_in_func(env.hosts["int_to_str"], b.func);
                b.ins().call(f, &[out, v]);
            }
            return Ok(Term::Val(out, Cty::Str));
        }
    }

    let (id, ret, sret, params) = {
        let info = env.fns.get(&name).ok_or_else(|| {
            format!(
                "cannot find function `{name}` (not a user fn, local binding, or builtin) - \
                     run `aurorac check` for the source location"
            )
        })?;
        (info.id, info.ret.clone(), info.sret, info.params.clone())
    };
    if typed.len() != params.len() {
        return Err(format!("`{name}` arity mismatch in JIT"));
    }
    // Aggregate return uses a caller-allocated sret slot (leading argument).
    let sret_ptr = if sret {
        Some(alloc(b, env, agg_slots(env, &ret)))
    } else {
        None
    };
    let mut argv: Vec<Value> = Vec::new();
    if let Some(sp) = sret_ptr {
        argv.push(sp);
    }
    let is_extern = env.extern_fns.contains(&name);
    // Coerce a concrete argument to `dyn Trait` where the parameter expects one.
    for ((v, vt), pt) in typed.iter().zip(&params) {
        let arg = match (pt, vt) {
            // An `@extern` call whose parameter is an aggregate containing `f32`
            // gets it repacked into C's layout first.
            _ if is_extern && is_aggregate(pt) && ffi_needs_marshal(pt, &env.structs) => {
                marshal_to_c(b, env, *v, pt)
            }
            (Cty::Dyn(_), Cty::Struct(tn)) | (Cty::Dyn(_), Cty::Enum(tn)) => {
                coerce_to_dyn(b, env, *v, tn)
            }
            _ => *v,
        };
        argv.push(arg);
    }
    let callee_ref = m.declare_func_in_func(id, b.func);
    let call = b.ins().call(callee_ref, &argv);
    let result = sret_ptr.unwrap_or_else(|| b.inst_results(call)[0]);
    Ok(Term::Val(result, ret))
}

/// `lhs op= rhs` / `lhs = rhs`, where lhs is a variable, field, or index.
// The first four parameters are the backend's context (module, builder,
// locals, env) threaded through every lowering function; the rest are this
// one's real inputs. Bundling the context into a struct is the right fix
// and a backend-wide refactor, not a lint edit.
#[allow(clippy::too_many_arguments)]
fn assign(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    lhs: &Expr,
    op: &Option<BinOp>,
    rv: Value,
    rt: Cty,
) -> Result<(), String> {
    match &lhs.kind {
        ExprKind::Path(p) if p.is_single() => {
            let name = &p.segments[0].ident.name;
            let (var, vty) = l
                .scope
                .get(name)
                .cloned()
                .ok_or_else(|| format!("assignment to unbound variable `{name}` in JIT"))?;
            let report_cty = vty.clone();
            let newv = match op {
                None => rv,
                Some(binop) => {
                    let cur = b.use_var(var);
                    apply_bin(m, b, env, *binop, cur, vty, rv, rt)?.0
                }
            };
            if is_aggregate(&report_cty) {
                // A variable IS its storage. Overwrite the bytes rather than
                // rebinding the pointer: rebinding would alias the right-hand
                // side (so a later write to either shows up in both), and it
                // would silently stop writing through a binding that really is
                // a reference, such as a `&mut` component from a query loop.
                let dst = b.use_var(var);
                if dst != newv {
                    copy_agg(b, env, dst, 0, newv, &report_cty);
                }
                if env.debug {
                    emit_dbg_value(m, b, env, name, dst, &report_cty);
                }
                return Ok(());
            }
            b.def_var(var, newv);
            // Report the updated value to an attached debugger.
            if env.debug {
                emit_dbg_value(m, b, env, name, newv, &report_cty);
            }
            Ok(())
        }
        ExprKind::Field { base, field } => {
            let (ptr, cty) = val(m, b, l, env, base)?;
            let (off, fcty) = field_offset(env, &cty, field)?;
            if !fcty.is_scalar() {
                if op.is_some() {
                    return Err("compound assign to an aggregate field in JIT".into());
                }
                // AN AGGREGATE FIELD IS A COMPONENT WRITE TOO. It used to return
                // here untraced, so a fold over traced writes reported two runs
                // as agreeing about a region it had never inspected. The value
                // does not fit the scalar `before`/`after` slots, so it is
                // recorded as a DIGEST of the bytes - which compares, where "a
                // write happened, value unknown" would not.
                // A STATE TRANSITION IS AN AGGREGATE WRITE, and this is the only
                // branch it can take. An enum is `Cty::Enum`, which `is_scalar`
                // is not, so `act.phase = Active` arrives HERE and the scalar
                // path below - the one that computes before/after values for the
                // trace - never sees it. Instrumenting that path instead would
                // compile, run, and never fire once.
                //
                // Read before the copy and after it, at the field's own offset:
                // an enum is a tag in slot 0 plus payload, and the tag is the
                // variant's index in declaration order.
                let watch = match (&cty, l.cur_entity, field) {
                    (Cty::Struct(sname), Some(ent), aurora_ast::FieldAccess::Named(fname)) => env
                        .watched
                        .get(&(sname.clone(), fname.name.clone()))
                        .map(|states| (states.clone(), ent)),
                    // A tuple field carries no name for a component field to be
                    // declared under, so it can hold no declared state.
                    _ => None,
                };
                let before = watch.as_ref().map(|_| load_b(b, ptr, off, types::I64));
                let agg = trace_agg_setup(
                    m,
                    b,
                    l,
                    env,
                    &cty,
                    ptr,
                    off,
                    &fcty,
                    &field_trace_name(field),
                );
                copy_agg(b, env, ptr, off, rv, &fcty); // rv is the rhs pointer
                trace_agg_finish(m, b, env, agg);
                if let (Some((states, ent)), Some(before)) = (watch, before) {
                    let after = load_b(b, ptr, off, types::I64);
                    for (key, tag) in states {
                        // ENTERED, not merely IS: a write that leaves the state
                        // where it already was is not a transition, and firing on
                        // it would run an effect every tick the machine sits
                        // still.
                        let is_now = b.ins().icmp_imm(IntCC::Equal, after, tag);
                        let was_then = b.ins().icmp_imm(IntCC::Equal, before, tag);
                        let entered = b.ins().band_not(is_now, was_then);
                        let note_b = b.create_block();
                        let cont_b = b.create_block();
                        b.ins().brif(entered, note_b, &[], cont_b, &[]);
                        b.switch_to_block(note_b);
                        b.seal_block(note_b);
                        let f = m.declare_func_in_func(env.hosts["note_enter"], b.func);
                        let kv = b.ins().iconst(types::I64, key);
                        b.ins().call(f, &[kv, ent]);
                        b.ins().jump(cont_b, &[]);
                        b.switch_to_block(cont_b);
                        b.seal_block(cont_b);
                    }
                }
                return Ok(());
            }
            let newv = match op {
                None => rv,
                Some(binop) => {
                    let cur = load_b(b, ptr, off, fcty.clif(env.ptr_ty));
                    apply_bin(m, b, env, *binop, cur, fcty.clone(), rv, rt)?.0
                }
            };
            // THE WRITE TRACE. Emitted here because there is nowhere else it
            // could go: `aurora_query_begin` hands the loop one pointer per
            // match and the body stores straight through it, so the runtime
            // never sees this write. That is deliberate - the host call it
            // avoids was measured at ~21ns per component access against 7ns for
            // the iteration - and it means the record has to be emitted by the
            // compiler, at the store, or not at all.
            //
            // Only for a COMPONENT, and only inside a query loop: a struct local
            // is not what "which system wrote which component" is asking about,
            // and outside a loop there is no entity for the record to name.
            if env.trace {
                if let (Cty::Struct(sname), Some(ent)) = (&cty, l.cur_entity) {
                    if env.components.contains(sname) {
                        let before = load_b(b, ptr, off, fcty.clif(env.ptr_ty));
                        let bbits = bitcast_to_i64(b, before, &fcty);
                        let abits = bitcast_to_i64(b, newv, &fcty);
                        // THE WRITER'S NAME, and it may not be empty.
                        //
                        // `system_name` is only set inside a `stage(..)` system,
                        // so every frame-side write - most writes in a real game
                        // - recorded `comp_id("")`. The trace exists to answer
                        // "which system wrote this component" and it was
                        // answering with a number that decoded to nothing.
                        // Falling back to the enclosing FUNCTION means the field
                        // always names something a reader can find.
                        let sysid = b.ins().iconst(types::I64, comp_id(&l.system_name));
                        let compid = b.ins().iconst(types::I64, comp_id(sname));
                        // WHICH FIELD. Without it a fold keyed on (component,
                        // entity) collapses every field into whichever was
                        // written last, and two runs that disagree about a
                        // position read as agreeing.
                        let fieldid = b
                            .ins()
                            .iconst(types::I64, comp_id(&field_trace_name(field)));
                        let f = m.declare_func_in_func(env.hosts["trace_write"], b.func);
                        b.ins()
                            .call(f, &[sysid, compid, fieldid, ent, bbits, abits]);
                    }
                }
            }
            store_b(b, ptr, off, newv);
            Ok(())
        }
        ExprKind::Index { base, index } => {
            // WHICH COMPONENT THIS ELEMENT BELONGS TO, worked out from the AST
            // before anything is emitted - `base` is still evaluated exactly
            // once below.
            let owner = element_owner(l, env, base);
            let (ptr, cty) = val(m, b, l, env, base)?;
            let Cty::Array(elem, len) = &cty else {
                return Err("indexed assignment to a non-array in JIT".into());
            };
            let len = *len;
            let elem = (**elem).clone();
            let stride = byte_size(env, &elem);
            let (iv, _) = val(m, b, l, env, index)?;
            emit_bounds_check(m, b, env, iv, len);
            let stridev = b.ins().iconst(types::I64, stride as i64);
            let off = b.ins().imul(iv, stridev);
            let addr = b.ins().iadd(ptr, off);
            // AN ELEMENT OF A COMPONENT'S ARRAY IS A COMPONENT WRITE. Both
            // element paths below used to return without tracing, so `b.guard[i]
            // = x` was invisible and a fold over traced writes reported
            // agreement about it having never looked. Recorded against the
            // element's own address, under the field name `<elem>` because the
            // index is a runtime value and a per-index name would be unbounded.
            if !elem.is_scalar() {
                if op.is_some() {
                    return Err("compound assign to an aggregate element in JIT".into());
                }
                let agg = trace_elem_setup(m, b, l, env, &owner, addr, &elem);
                copy_agg(b, env, addr, 0, rv, &elem);
                trace_agg_finish(m, b, env, agg);
                return Ok(());
            }
            // A SCALAR ELEMENT OF A COMPONENT ARRAY - the path that fires for
            // `s.hit[i] = handle`. Traced through the same digest helpers as the
            // aggregate cases so every element write, of either shape, is
            // recorded by one mechanism rather than two that must agree.
            let agg = trace_elem_setup(m, b, l, env, &owner, addr, &elem);
            let newv = match op {
                None => rv,
                Some(binop) => {
                    let cur = b
                        .ins()
                        .load(elem.clif(env.ptr_ty), MemFlags::new(), addr, 0);
                    apply_bin(m, b, env, *binop, cur, elem, rv, rt)?.0
                }
            };
            b.ins().store(MemFlags::new(), newv, addr, 0);
            trace_agg_finish(m, b, env, agg);
            Ok(())
        }
        _ => Err("unsupported assignment target in JIT".into()),
    }
}

/// Byte offset + type of a struct field or tuple element.
/// Record any `on_enter` state a component arrives already in.
///
/// `spawn(Act { phase: Phase::Active })` and `attach(e, Act { .. })` hand the
/// runtime a BLOB - the whole component value at once, with no field assignment
/// for the write hook to hang off - so without this an entity that starts in a
/// state never enters it, and its `on_enter` system never runs for it. Silently:
/// the program is correct-looking and the effect simply never happens.
///
/// Done here rather than by teaching the runtime a table of watched fields,
/// because everything needed is already in hand at this call site: the component
/// pointer and its name. One mechanism, in the place that already knows.
///
/// There is no "before" to compare against. For `spawn` the entity did not
/// exist, so arriving in the state IS entering it. For `attach` the entity may
/// already carry the component in that same state, and this fires anyway: within
/// a tick `note_enter` dedupes it, and across ticks a re-attach counting as a
/// fresh entry is the honest reading of "this component was just put on".
fn note_enter_on_store(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    env: &Env,
    cname: &str,
    cptr: Value,
    ent: Value,
) {
    for ((comp, field), states) in &env.watched {
        if comp != cname {
            continue;
        }
        let Some((off, _)) = struct_field(env, cname, field) else {
            continue;
        };
        // The tag is slot 0 of the enum, at the field's own offset.
        let tag_now = load_b(b, cptr, off, types::I64);
        for (key, tag) in states {
            let is_now = b.ins().icmp_imm(IntCC::Equal, tag_now, *tag);
            let note_b = b.create_block();
            let cont_b = b.create_block();
            b.ins().brif(is_now, note_b, &[], cont_b, &[]);
            b.switch_to_block(note_b);
            b.seal_block(note_b);
            let f = m.declare_func_in_func(env.hosts["note_enter"], b.func);
            let kv = b.ins().iconst(types::I64, *key);
            b.ins().call(f, &[kv, ent]);
            b.ins().jump(cont_b, &[]);
            b.switch_to_block(cont_b);
            b.seal_block(cont_b);
        }
    }
}

fn field_offset(env: &Env, cty: &Cty, field: &FieldAccess) -> Result<(u32, Cty), String> {
    match (cty, field) {
        (Cty::Struct(name), FieldAccess::Named(id)) => struct_field(env, name, &id.name)
            .ok_or_else(|| format!("no field `{}` in JIT", id.name)),
        (Cty::Tuple(tys), FieldAccess::Index(i)) => {
            let i = *i as usize;
            if i >= tys.len() {
                return Err("tuple index out of range in JIT".into());
            }
            let off: u32 = tys[..i].iter().map(|t| byte_size(env, t)).sum();
            Ok((off, tys[i].clone()))
        }
        _ => Err("invalid field access in JIT".into()),
    }
}

fn emit_print(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    args: &[aurora_ast::Arg],
) -> Result<(), String> {
    for (idx, a) in args.iter().enumerate() {
        // Separate multiple arguments with a space, matching the interpreter.
        if idx > 0 {
            let (sp, sl) = emit_str_data(m, b, env, " ")?;
            let f = m.declare_func_in_func(env.hosts["print_str"], b.func);
            b.ins().call(f, &[sp, sl]);
        }
        if let ExprKind::Str(s) = &a.value.kind {
            let (ptr, len) = emit_str_data(m, b, env, s)?;
            let f = m.declare_func_in_func(env.hosts["print_str"], b.func);
            b.ins().call(f, &[ptr, len]);
        } else {
            let (v, t) = val(m, b, l, env, &a.value)?;
            if t == Cty::Str {
                // A string value: load `[data_ptr, len]` and print the bytes.
                let dptr = load_at(b, v, 0, env.ptr_ty);
                let len = load_at(b, v, 1, types::I64);
                let f = m.declare_func_in_func(env.hosts["print_str"], b.func);
                b.ins().call(f, &[dptr, len]);
            } else if t == Cty::Bool {
                // `true` / `false`, not `1` / `0`. One ABI row decides this for
                // every backend and every tool.
                let f = m.declare_func_in_func(env.hosts["print_bool"], b.func);
                b.ins().call(f, &[v]);
            } else if t == Cty::Char {
                let f = m.declare_func_in_func(env.hosts["print_char"], b.func);
                b.ins().call(f, &[v]);
            } else if t == Cty::F32 || t == Cty::F64 {
                let v64 = if t == Cty::F32 {
                    b.ins().fpromote(types::F64, v)
                } else {
                    v
                };
                let f = m.declare_func_in_func(env.hosts["print_f64"], b.func);
                b.ins().call(f, &[v64]);
            } else {
                let f = m.declare_func_in_func(env.hosts["print_i64"], b.func);
                b.ins().call(f, &[v]);
            }
        }
    }
    Ok(())
}

/// Emit a string's bytes into a data object; return (pointer, length) values.
fn emit_str_data(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    env: &Env,
    s: &str,
) -> Result<(Value, Value), String> {
    let data_id = m
        .declare_anonymous_data(false, false)
        .map_err(|e| format!("data: {e}"))?;
    let mut desc = DataDescription::new();
    desc.define(s.to_string().into_bytes().into_boxed_slice());
    m.define_data(data_id, &desc)
        .map_err(|e| format!("data: {e}"))?;
    let gv = m.declare_data_in_func(data_id, b.func);
    let ptr = b.ins().global_value(env.ptr_ty, gv);
    let len = b.ins().iconst(types::I64, s.len() as i64);
    Ok((ptr, len))
}

/// Produce `(data_ptr, len)` for a string argument — either a literal (emitted
/// as static data) or a `Str` value (its `[ptr, len]` slots loaded).
fn str_arg(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    e: &Expr,
) -> Result<(Value, Value), String> {
    if let ExprKind::Str(s) = &e.kind {
        return emit_str_data(m, b, env, s);
    }
    let (v, t) = val(m, b, l, env, e)?;
    if t != Cty::Str {
        return Err("expected a string argument in JIT".into());
    }
    Ok((load_at(b, v, 0, env.ptr_ty), load_at(b, v, 1, types::I64)))
}

fn tr_binary(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    op: BinOp,
    a: &Expr,
    c: &Expr,
) -> Result<(Value, Cty), String> {
    // Short-circuit `and`/`or`: evaluate the right side only when needed (so
    // `i < len and arr[i] > 0` never indexes when `i >= len`), and yield a
    // canonical 0/1 (so `2 and 1` is true, not `band(2,1)=0`).
    if matches!(op, BinOp::And | BinOp::Or) {
        let (av, _) = val(m, b, l, env, a)?;
        let a_true = b.ins().icmp_imm(IntCC::NotEqual, av, 0);
        let result = b.declare_var(types::I64);
        let rhs_b = b.create_block();
        let short_b = b.create_block();
        let merge = b.create_block();
        // `and`: if a is true, result = (rhs != 0); else result = 0.
        // `or`:  if a is true, result = 1;          else result = (rhs != 0).
        if op == BinOp::And {
            b.ins().brif(a_true, rhs_b, &[], short_b, &[]);
        } else {
            b.ins().brif(a_true, short_b, &[], rhs_b, &[]);
        }
        b.switch_to_block(rhs_b);
        b.seal_block(rhs_b);
        let (cv, _) = val(m, b, l, env, c)?;
        let c_true = b.ins().icmp_imm(IntCC::NotEqual, cv, 0);
        let c_i64 = b.ins().uextend(types::I64, c_true);
        b.def_var(result, c_i64);
        b.ins().jump(merge, &[]);
        b.switch_to_block(short_b);
        b.seal_block(short_b);
        let short_val = b
            .ins()
            .iconst(types::I64, if op == BinOp::And { 0 } else { 1 });
        b.def_var(result, short_val);
        b.ins().jump(merge, &[]);
        b.switch_to_block(merge);
        b.seal_block(merge);
        return Ok((b.use_var(result), Cty::Bool));
    }

    let (av, at) = val(m, b, l, env, a)?;
    let (cv, ct) = val(m, b, l, env, c)?;
    // String operations: `+` concatenates, `==`/`!=` compare by bytes.
    if at == Cty::Str || ct == Cty::Str {
        let (ap, al) = (load_at(b, av, 0, env.ptr_ty), load_at(b, av, 1, types::I64));
        let (cp, cl) = (load_at(b, cv, 0, env.ptr_ty), load_at(b, cv, 1, types::I64));
        match op {
            BinOp::Add => {
                let out = alloc(b, env, 2);
                let f = m.declare_func_in_func(env.hosts["str_concat"], b.func);
                b.ins().call(f, &[out, ap, al, cp, cl]);
                return Ok((out, Cty::Str));
            }
            BinOp::Eq | BinOp::Ne => {
                let f = m.declare_func_in_func(env.hosts["str_eq"], b.func);
                let call = b.ins().call(f, &[ap, al, cp, cl]);
                let mut eq = b.inst_results(call)[0];
                if op == BinOp::Ne {
                    let one = b.ins().iconst(types::I64, 1);
                    eq = b.ins().bxor(eq, one);
                }
                return Ok((eq, Cty::Bool));
            }
            // Byte-lexicographic ordering. These typecheck and the interpreter
            // answers them, so a backend that refuses is a hole - `check` green
            // plus a backend failure is not a third option.
            BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge => {
                let f = m.declare_func_in_func(env.hosts["str_cmp"], b.func);
                let call = b.ins().call(f, &[ap, al, cp, cl]);
                let ord = b.inst_results(call)[0];
                let zero = b.ins().iconst(types::I64, 0);
                let cc = match op {
                    BinOp::Lt => IntCC::SignedLessThan,
                    BinOp::Gt => IntCC::SignedGreaterThan,
                    BinOp::Le => IntCC::SignedLessThanOrEqual,
                    _ => IntCC::SignedGreaterThanOrEqual,
                };
                let c = b.ins().icmp(cc, ord, zero);
                return Ok((b.ins().uextend(types::I64, c), Cty::Bool));
            }
            _ => {
                return Err(format!(
                    "`{op:?}` is not defined on `str` (JIT): only `+`, `==`, `!=` and ordering are"
                ))
            }
        }
    }

    // Division / remainder need care: integer div/rem by zero must panic cleanly
    // (not a raw CPU trap), and float remainder has no Cranelift instruction so it
    // goes through libm fmod.
    if matches!(op, BinOp::Div | BinOp::Rem) && at == ct {
        let is_float = at == Cty::F32 || at == Cty::F64;
        if is_float && op == BinOp::Rem {
            let (a64, c64) = if at == Cty::F32 {
                (
                    b.ins().fpromote(types::F64, av),
                    b.ins().fpromote(types::F64, cv),
                )
            } else {
                (av, cv)
            };
            let f = m.declare_func_in_func(env.hosts["fmod"], b.func);
            let call = b.ins().call(f, &[a64, c64]);
            let mut r = b.inst_results(call)[0];
            if at == Cty::F32 {
                r = b.ins().fdemote(types::F32, r);
            }
            return Ok((r, at));
        }
        if !is_float {
            // Guard divisor != 0 -> clean panic via the runtime.
            let is_zero = b.ins().icmp_imm(IntCC::Equal, cv, 0);
            let fail = b.create_block();
            let ok = b.create_block();
            b.ins().brif(is_zero, fail, &[], ok, &[]);
            b.switch_to_block(fail);
            b.seal_block(fail);
            let f = m.declare_func_in_func(env.hosts["divzero"], b.func);
            b.ins().call(f, &[]);
            b.ins().trap(TrapCode::INTEGER_DIVISION_BY_ZERO);
            b.switch_to_block(ok);
            b.seal_block(ok);
            // fall through to apply_bin for the actual sdiv/srem
        }
    }
    // Structural equality on aggregates. typeck accepts `struct == struct`,
    // tuples, arrays and enums, and the interpreter answers them structurally;
    // this backend used to refuse to compile the program at all.
    if matches!(op, BinOp::Eq | BinOp::Ne) && at == ct && is_aggregate(&at) {
        let eq = emit_eq(m, b, env, av, cv, &at)?;
        let v = if op == BinOp::Ne {
            let one = b.ins().iconst(types::I64, 1);
            b.ins().bxor(eq, one)
        } else {
            eq
        };
        return Ok((v, Cty::Bool));
    }

    apply_bin(m, b, env, op, av, at, cv, ct)
}

/// `a op c` with a Debug-build overflow check: the wrapping result on the happy
/// path, and an abort through `fatal()` when the signed operation overflowed.
///
/// Emitted ONLY for [`Profile::Debug`]; a Release build has no branch at all.
fn emit_checked_arith(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    env: &Env,
    op: BinOp,
    av: Value,
    cv: Value,
) -> Result<Value, String> {
    let (res, ovf) = match op {
        BinOp::Add => b.ins().sadd_overflow(av, cv),
        BinOp::Sub => b.ins().ssub_overflow(av, cv),
        BinOp::Mul => b.ins().smul_overflow(av, cv),
        _ => return Err(format!("`{op:?}` has no overflow check (JIT)")),
    };
    let what = match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        _ => "*",
    };
    let fail = b.create_block();
    let ok = b.create_block();
    b.ins().brif(ovf, fail, &[], ok, &[]);
    b.switch_to_block(fail);
    b.seal_block(fail);
    let (ptr, len) = emit_str_data(m, b, env, what)?;
    let f = m.declare_func_in_func(env.hosts["overflow"], b.func);
    b.ins().call(f, &[ptr, len]);
    // `aurora_overflow` exits the process; the block still needs a terminator.
    b.ins().trap(TRAP_OVERFLOW);
    b.switch_to_block(ok);
    b.seal_block(ok);
    Ok(res)
}

/// Structural equality, lowered inline: 1 if the two values are equal, else 0.
///
/// `a` and `c` are the VALUE for a scalar and the ADDRESS of the storage for
/// everything else, which is how this backend represents every aggregate.
/// Recursive, so nesting works, and enum payloads are compared per VARIANT -
/// comparing the raw payload slots would read the slots a narrow variant never
/// wrote.
fn emit_eq(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    env: &Env,
    a: Value,
    c: Value,
    cty: &Cty,
) -> Result<Value, String> {
    match cty {
        Cty::I64 | Cty::Bool | Cty::Char => {
            let e = b.ins().icmp(IntCC::Equal, a, c);
            Ok(b.ins().uextend(types::I64, e))
        }
        Cty::F32 | Cty::F64 => {
            let e = b.ins().fcmp(FloatCC::Equal, a, c);
            Ok(b.ins().uextend(types::I64, e))
        }
        Cty::Str => {
            let (ap, al) = (load_at(b, a, 0, env.ptr_ty), load_at(b, a, 1, types::I64));
            let (cp, cl) = (load_at(b, c, 0, env.ptr_ty), load_at(b, c, 1, types::I64));
            let f = m.declare_func_in_func(env.hosts["str_eq"], b.func);
            let call = b.ins().call(f, &[ap, al, cp, cl]);
            Ok(b.inst_results(call)[0])
        }
        Cty::Struct(n) => {
            let fields = env
                .structs
                .get(n)
                .cloned()
                .ok_or_else(|| format!("unknown struct `{n}` in JIT"))?;
            emit_eq_fields(m, b, env, a, c, fields.iter().map(|(_, t)| t.clone()))
        }
        Cty::Tuple(ts) => emit_eq_fields(m, b, env, a, c, ts.iter().cloned()),
        Cty::Array(elem, n) => {
            emit_eq_fields(m, b, env, a, c, std::iter::repeat_n((**elem).clone(), *n))
        }
        Cty::Enum(n) => {
            let layout = env
                .enums
                .get(n)
                .ok_or_else(|| format!("unknown enum `{n}` in JIT"))?;
            let variants = layout.variants.clone();
            let atag = load_at(b, a, 0, types::I64);
            let ctag = load_at(b, c, 0, types::I64);
            let result = b.declare_var(types::I64);
            let same = b.ins().icmp(IntCC::Equal, atag, ctag);
            let payload_b = b.create_block();
            let done = b.create_block();
            let diff_b = b.create_block();
            b.ins().brif(same, payload_b, &[], diff_b, &[]);
            b.switch_to_block(diff_b);
            b.seal_block(diff_b);
            let zero = b.ins().iconst(types::I64, 0);
            b.def_var(result, zero);
            b.ins().jump(done, &[]);

            // Same tag: compare THAT variant's fields. A chain rather than a
            // jump table, because each arm compares a different shape.
            b.switch_to_block(payload_b);
            b.seal_block(payload_b);
            let mut cur = payload_b;
            for (i, v) in variants.iter().enumerate() {
                let _ = cur;
                let hit = b.create_block();
                let miss = b.create_block();
                let want = b.ins().iconst(types::I64, i as i64);
                let is_i = b.ins().icmp(IntCC::Equal, atag, want);
                b.ins().brif(is_i, hit, &[], miss, &[]);
                b.switch_to_block(hit);
                b.seal_block(hit);
                let mut acc = b.ins().iconst(types::I64, 1);
                for (slot, (_, fcty)) in v.fields.iter().enumerate() {
                    let av = load_at(b, a, 1 + slot, fcty.clif(env.ptr_ty));
                    let cvv = load_at(b, c, 1 + slot, fcty.clif(env.ptr_ty));
                    let e = emit_eq(m, b, env, av, cvv, fcty)?;
                    acc = b.ins().band(acc, e);
                }
                b.def_var(result, acc);
                b.ins().jump(done, &[]);
                b.switch_to_block(miss);
                b.seal_block(miss);
                cur = miss;
            }
            // Tags matched but named no variant: impossible unless the value was
            // never constructed by this backend. Equal tags, no payload.
            let one = b.ins().iconst(types::I64, 1);
            b.def_var(result, one);
            b.ins().jump(done, &[]);

            b.switch_to_block(done);
            b.seal_block(done);
            Ok(b.use_var(result))
        }
        Cty::Dyn(_) | Cty::Fn(..) => Err(format!(
            "`==` is not defined on `{cty:?}` (JIT): compare the data, not the vtable"
        )),
    }
}

/// AND together the field-by-field equality of an inline-laid-out aggregate.
fn emit_eq_fields(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    env: &Env,
    a: Value,
    c: Value,
    fields: impl Iterator<Item = Cty>,
) -> Result<Value, String> {
    let mut acc: Option<Value> = None;
    let mut off = 0u32;
    for fcty in fields {
        let av = sub_place(b, env, a, off, &fcty);
        let cv = sub_place(b, env, c, off, &fcty);
        let e = emit_eq(m, b, env, av, cv, &fcty)?;
        acc = Some(match acc {
            None => e,
            Some(prev) => b.ins().band(prev, e),
        });
        off += byte_size(env, &fcty);
    }
    Ok(acc.unwrap_or_else(|| b.ins().iconst(types::I64, 1)))
}

#[allow(clippy::too_many_arguments)]
fn apply_bin(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    env: &Env,
    op: BinOp,
    av: Value,
    at: Cty,
    cv: Value,
    ct: Cty,
) -> Result<(Value, Cty), String> {
    if at != ct || !at.is_scalar() {
        return Err("binary op needs matching scalar operands (JIT)".into());
    }
    let is_float = matches!(at, Cty::F32 | Cty::F64);
    // THE one deliberate difference a profile makes. Release wraps (documented
    // two's-complement semantics); Debug stops on the overflow, because a build
    // whose job is to find bugs should not carry on with a wrong number.
    if env.build_profile == Profile::Debug
        && at.is_int()
        && matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul)
    {
        return Ok((emit_checked_arith(m, b, env, op, av, cv)?, at));
    }
    let v = match op {
        BinOp::Add if is_float => b.ins().fadd(av, cv),
        BinOp::Sub if is_float => b.ins().fsub(av, cv),
        BinOp::Mul if is_float => b.ins().fmul(av, cv),
        BinOp::Div if is_float => b.ins().fdiv(av, cv),
        BinOp::Rem if is_float => return Err("float remainder not supported in JIT".into()),
        BinOp::Add => b.ins().iadd(av, cv),
        BinOp::Sub => b.ins().isub(av, cv),
        BinOp::Mul => b.ins().imul(av, cv),
        BinOp::Div => b.ins().sdiv(av, cv),
        BinOp::Rem => b.ins().srem(av, cv),
        BinOp::And => return Ok((b.ins().band(av, cv), Cty::I64)),
        BinOp::Or => return Ok((b.ins().bor(av, cv), Cty::I64)),
        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge => {
            let cmp = if is_float {
                let cc = match op {
                    BinOp::Eq => FloatCC::Equal,
                    BinOp::Ne => FloatCC::NotEqual,
                    BinOp::Lt => FloatCC::LessThan,
                    BinOp::Gt => FloatCC::GreaterThan,
                    BinOp::Le => FloatCC::LessThanOrEqual,
                    BinOp::Ge => FloatCC::GreaterThanOrEqual,
                    _ => unreachable!(),
                };
                b.ins().fcmp(cc, av, cv)
            } else {
                let cc = match op {
                    BinOp::Eq => IntCC::Equal,
                    BinOp::Ne => IntCC::NotEqual,
                    BinOp::Lt => IntCC::SignedLessThan,
                    BinOp::Gt => IntCC::SignedGreaterThan,
                    BinOp::Le => IntCC::SignedLessThanOrEqual,
                    BinOp::Ge => IntCC::SignedGreaterThanOrEqual,
                    _ => unreachable!(),
                };
                b.ins().icmp(cc, av, cv)
            };
            return Ok((b.ins().uextend(types::I64, cmp), Cty::Bool));
        }
    };
    Ok((v, at))
}

fn math_builtin(
    b: &mut FunctionBuilder,
    name: &str,
    args: &[(Value, Cty)],
) -> Option<(Value, Cty)> {
    let is_float = |t: &Cty| *t == Cty::F32 || *t == Cty::F64;
    match (name, args) {
        ("sqrt", [(v, t)]) if is_float(t) => Some((b.ins().sqrt(*v), t.clone())),
        ("floor", [(v, t)]) if is_float(t) => Some((b.ins().floor(*v), t.clone())),
        ("ceil", [(v, t)]) if is_float(t) => Some((b.ins().ceil(*v), t.clone())),
        ("round", [(v, t)]) if is_float(t) => Some((b.ins().nearest(*v), t.clone())),
        ("abs", [(v, t)]) if is_float(t) => Some((b.ins().fabs(*v), t.clone())),
        ("min", [(a, t), (c, _)]) if is_float(t) => Some((b.ins().fmin(*a, *c), t.clone())),
        ("max", [(a, t), (c, _)]) if is_float(t) => Some((b.ins().fmax(*a, *c), t.clone())),
        // clamp(x, lo, hi) = min(max(x, lo), hi), all native.
        ("clamp", [(x, t), (lo, _), (hi, _)]) if is_float(t) => {
            let lower = b.ins().fmax(*x, *lo);
            Some((b.ins().fmin(lower, *hi), t.clone()))
        }
        // Integer abs/min/max/clamp (these were unhandled, so any call on i64 args
        // silently stubbed the whole function). Signed throughout.
        ("abs", [(v, t)]) if !is_float(t) => {
            let neg = b.ins().ineg(*v);
            let is_neg = b.ins().icmp_imm(IntCC::SignedLessThan, *v, 0);
            Some((b.ins().select(is_neg, neg, *v), Cty::I64))
        }
        ("min", [(a, t), (c, _)]) if !is_float(t) => {
            let a_lt = b.ins().icmp(IntCC::SignedLessThan, *a, *c);
            Some((b.ins().select(a_lt, *a, *c), Cty::I64))
        }
        ("max", [(a, t), (c, _)]) if !is_float(t) => {
            let a_lt = b.ins().icmp(IntCC::SignedLessThan, *a, *c);
            Some((b.ins().select(a_lt, *c, *a), Cty::I64))
        }
        ("clamp", [(x, t), (lo, _), (hi, _)]) if !is_float(t) => {
            let below = b.ins().icmp(IntCC::SignedLessThan, *x, *lo);
            let lower = b.ins().select(below, *lo, *x);
            let above = b.ins().icmp(IntCC::SignedLessThan, *hi, lower);
            Some((b.ins().select(above, *hi, lower), Cty::I64))
        }
        // Integer bitwise ops (flags, masks, packing). `&`/`|` are taken by
        // references and closures, so these are spelled as functions.
        ("band", [(a, t), (c, _)]) if !is_float(t) => Some((b.ins().band(*a, *c), Cty::I64)),
        ("bor", [(a, t), (c, _)]) if !is_float(t) => Some((b.ins().bor(*a, *c), Cty::I64)),
        ("bxor", [(a, t), (c, _)]) if !is_float(t) => Some((b.ins().bxor(*a, *c), Cty::I64)),
        ("shl", [(a, t), (c, _)]) if !is_float(t) => Some((b.ins().ishl(*a, *c), Cty::I64)),
        ("shr", [(a, t), (c, _)]) if !is_float(t) => Some((b.ins().sshr(*a, *c), Cty::I64)),
        ("bnot", [(v, t)]) if !is_float(t) => Some((b.ins().bnot(*v), Cty::I64)),
        _ => None,
    }
}

fn cast(b: &mut FunctionBuilder, v: Value, from: &Cty, to: &Cty) -> Result<Value, String> {
    if from == to {
        return Ok(v);
    }
    let f = |t: &Cty| *t == Cty::F32 || *t == Cty::F64;
    Ok(match (f(from), f(to)) {
        (false, true) => b.ins().fcvt_from_sint(to.clif(types::I64), v),
        (true, false) => b.ins().fcvt_to_sint_sat(types::I64, v),
        (true, true) => {
            if *to == Cty::F64 {
                b.ins().fpromote(types::F64, v)
            } else {
                b.ins().fdemote(types::F32, v)
            }
        }
        (false, false) => v,
    })
}

fn tr_value_if(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    ifx: &aurora_ast::IfExpr,
) -> Result<Term, String> {
    let Some(else_e) = &ifx.else_branch else {
        return Err("`if` used as a value must have an `else` in the JIT".into());
    };
    let (cond, _) = val(m, b, l, env, &ifx.cond)?;
    let then_b = b.create_block();
    let else_b = b.create_block();
    let merge_b = b.create_block();
    b.ins().brif(cond, then_b, &[], else_b, &[]);

    b.switch_to_block(then_b);
    b.seal_block(then_b);
    let (tv, ty) = block_val(m, b, l, env, &ifx.then_branch)?;
    let result = b.declare_var(ty.clif(env.ptr_ty));
    b.def_var(result, tv);
    b.ins().jump(merge_b, &[]);

    b.switch_to_block(else_b);
    b.seal_block(else_b);
    let (ev, ety) = val(m, b, l, env, else_e)?;
    if ety != ty {
        return Err("`if` branches have different types in JIT".into());
    }
    b.def_var(result, ev);
    b.ins().jump(merge_b, &[]);

    b.switch_to_block(merge_b);
    b.seal_block(merge_b);
    Ok(Term::Val(b.use_var(result), ty))
}

fn block_val(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    block: &Block,
) -> Result<(Value, Cty), String> {
    match tr_block(m, b, l, env, block)? {
        Term::Val(v, t) => Ok((v, t)),
        Term::Diverged => Err("diverging branch where a value is required (JIT)".into()),
    }
}

fn val(
    m: &mut dyn Module,
    b: &mut FunctionBuilder,
    l: &mut Locals,
    env: &Env,
    e: &Expr,
) -> Result<(Value, Cty), String> {
    match tr_expr(m, b, l, env, e)? {
        Term::Val(v, t) => Ok((v, t)),
        Term::Diverged => Err("diverging expression used where a value is required".into()),
    }
}

fn zero_scalar(b: &mut FunctionBuilder, cty: &Cty) -> Value {
    match cty {
        Cty::F32 => b.ins().f32const(0.0),
        Cty::F64 => b.ins().f64const(0.0),
        _ => b.ins().iconst(types::I64, 0),
    }
}

/// AST type -> codegen type (scalars; named types become struct/agg descriptors).
fn ty_to_cty(kind: &TypeKind) -> Cty {
    match kind {
        TypeKind::Path(p) => match p
            .segments
            .last()
            .map(|s| s.ident.name.as_str())
            .unwrap_or("")
        {
            "f32" => Cty::F32,
            "f64" => Cty::F64,
            "bool" => Cty::Bool,
            "char" => Cty::Char,
            "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64" => Cty::I64,
            "str" | "String" => Cty::Str,
            // A struct/enum type: use the FULL module-qualified path (joined with `::`) so it
            // matches the flattened, mangled layout key (e.g. `world::World`). Primitives are
            // always unqualified, so they're matched on the last segment above.
            _ => Cty::Struct(p.joined()),
        },
        TypeKind::Dyn(p) => Cty::Dyn(
            p.segments
                .last()
                .map(|s| s.ident.name.clone())
                .unwrap_or_default(),
        ),
        TypeKind::Fn { params, ret } => Cty::Fn(
            params.iter().map(|t| ty_to_cty(&t.kind)).collect(),
            Box::new(ty_to_cty(&ret.kind)),
        ),
        TypeKind::Tuple(ts) => Cty::Tuple(ts.iter().map(|t| ty_to_cty(&t.kind)).collect()),
        TypeKind::Array { elem, len } => {
            // A length may be a literal OR a const - `[i64; TOWN_COUNT]`.
            //
            // Only the literal used to be honoured and everything else fell to
            // 0, so a const-named length produced a SILENT zero-length array.
            // The program type-checked, ran, and panicked at the first read with
            // "index 0 out of bounds (length 0)" - pointing at the read, nowhere
            // near the declaration that was wrong.
            //
            // `ty_to_cty` has no `env` and so cannot reach the const table
            // directly. That is a known shape here: `fix_enums` exists eight
            // lines below for exactly the same reason. This resolves the names
            // through a table filled once per build, which keeps all seventeen
            // call sites unchanged.
            let n = match len.as_ref().map(|e| &e.kind) {
                Some(ExprKind::Int(v, _)) => *v as usize,
                Some(ExprKind::Path(path)) => {
                    let joined = path.joined();
                    ty_const_len(&joined)
                }
                _ => 0,
            };
            Cty::Array(Box::new(ty_to_cty(&elem.kind)), n)
        }
        // A region annotation is checking-only; the representation is the inner type.
        TypeKind::Region(_, inner) => ty_to_cty(&inner.kind),
        // `&T`, `&mut T` and `~T` are the inner type's representation. Aggregates
        // are already held by pointer, so a reference to one is the same machine
        // value - what the marker changes is who owns the storage, which is a
        // checking question, not a layout one. These used to fall to the `_` arm
        // below and silently become `i64`: `fn f(out: &mut [f64; 2])` compiled,
        // then indexed an integer.
        TypeKind::Ref { inner, .. } | TypeKind::Owned(inner) => ty_to_cty(&inner.kind),
        _ => Cty::I64,
    }
}

thread_local! {
    /// Integer consts usable as array lengths in TYPE positions, by name.
    ///
    /// Filled once per build. `ty_to_cty` is a free function with no `env` and
    /// seventeen callers, so a side table costs one fill and no signature
    /// churn - the same trade `fix_enums` makes for structs versus enums.
    static TY_CONSTS: std::cell::RefCell<HashMap<String, usize>> =
        std::cell::RefCell::new(HashMap::new());
}

fn ty_const_len(name: &str) -> usize {
    TY_CONSTS.with(|c| c.borrow().get(name).copied().unwrap_or(0))
}

/// Publish every const that evaluates to a non-negative integer, so array
/// lengths written as names resolve.
/// Fill the length table from the AST alone, before anything is lowered.
fn set_ty_consts_from_ast(module: &aurora_ast::Module) {
    let out = aurora_ast::const_lengths(module);
    TY_CONSTS.with(|c| {
        let mut t = c.borrow_mut();
        for (k, v) in out {
            t.insert(k, v as usize);
        }
    });
}

fn set_ty_consts(env: &Env) {
    let mut out = HashMap::new();
    for name in env.consts.keys() {
        if let Some(v) = const_int(env, &env.consts[name], 0) {
            if v >= 0 {
                out.insert(name.clone(), v as usize);
            }
        }
    }
    TY_CONSTS.with(|c| {
        let mut t = c.borrow_mut();
        for (k, v) in out {
            t.insert(k, v);
        }
    });
}

/// Reclassify `Cty::Struct(n)` as `Cty::Enum(n)` when `n` names an enum.
/// `ty_to_cty` can't tell structs from enums (no env), so enum types in function
/// signatures / fields would otherwise be mis-sized (e.g. for sret returns).
fn fix_enums(c: Cty, enums: &HashSet<String>) -> Cty {
    match c {
        Cty::Struct(n) if enums.contains(&n) => Cty::Enum(n),
        Cty::Tuple(ts) => Cty::Tuple(ts.into_iter().map(|t| fix_enums(t, enums)).collect()),
        Cty::Array(e, n) => Cty::Array(Box::new(fix_enums(*e, enums)), n),
        other => other,
    }
}

/// Parameter types and return type of a "scalar" host builtin - one whose
/// arguments pass through with a simple per-type coercion, so the call site
/// needs no bespoke lowering at all. `None` return means void.
///
/// Read straight off the `aurora-abi` table, which is also what declares the
/// import the call will target, so the coercion and the callee's signature
/// cannot disagree.
fn scalar_builtin_sig(name: &str) -> Option<(&'static [aurora_abi::Ty], Option<aurora_abi::Ty>)> {
    aurora_abi::scalar_sig(name)
}

/// The compiled type an ABI type lowers to. `Ptr`/`Str` never reach here - the
/// text dispatch handles both before coercing anything - but a string value IS
/// a pointer to its two slots, and an address is an `i64` to the backend.
fn abi_cty(t: aurora_abi::Ty) -> Cty {
    match t {
        aurora_abi::Ty::F64 => Cty::F64,
        aurora_abi::Ty::Str => Cty::Str,
        aurora_abi::Ty::Bool => Cty::Bool,
        // An `Arr` argument is an address at the call site, like `Ptr`.
        aurora_abi::Ty::I64 | aurora_abi::Ty::Ptr | aurora_abi::Ty::Arr => Cty::I64,
    }
}

/// Whether a struct/array/tuple type has a C-compatible memory layout for FFI:
/// every leaf field/element is an 8-byte `i64`/`f64` (Aurora stores each in an
/// 8-byte slot, so such aggregates match C's layout). `f32`/strings/enums and
/// other non-8-byte leaves would need packing, so they're excluded.
fn ffi_layout_ok(c: &Cty, structs: &HashMap<String, Vec<(String, Cty)>>) -> bool {
    match c {
        // `f32` leaves are allowed too: the aggregate is marshaled to C's packed
        // layout at the call site (see `marshal_to_c`).
        Cty::I64 | Cty::Bool | Cty::Char | Cty::F64 | Cty::F32 => true,
        Cty::Struct(n) => structs
            .get(n)
            .map(|fs| fs.iter().all(|(_, t)| ffi_layout_ok(t, structs)))
            .unwrap_or(false),
        Cty::Array(e, _) => ffi_layout_ok(e, structs),
        Cty::Tuple(ts) => ts.iter().all(|t| ffi_layout_ok(t, structs)),
        _ => false,
    }
}

/// Whether an FFI aggregate argument must be repacked to C layout before the
/// call — true when it contains an `f32` leaf (Aurora stores `f32` in 8-byte
/// slots; C packs it to 4). Pure 8-byte-leaf aggregates already match C.
fn ffi_needs_marshal(c: &Cty, structs: &HashMap<String, Vec<(String, Cty)>>) -> bool {
    match c {
        Cty::F32 => true,
        Cty::Struct(n) => structs
            .get(n)
            .map(|fs| fs.iter().any(|(_, t)| ffi_needs_marshal(t, structs)))
            .unwrap_or(false),
        Cty::Array(e, _) => ffi_needs_marshal(e, structs),
        Cty::Tuple(ts) => ts.iter().any(|t| ffi_needs_marshal(t, structs)),
        _ => false,
    }
}

fn align_up(x: u32, a: u32) -> u32 {
    x.div_ceil(a) * a
}

/// Flatten an aggregate's scalar leaves with their Aurora byte offset (each leaf
/// in an 8-byte slot) and C byte offset (packed, naturally aligned). Tracks the
/// running C offset and the aggregate's C alignment.
fn flatten_ffi(
    cty: &Cty,
    structs: &HashMap<String, Vec<(String, Cty)>>,
    aurora_off: &mut u32,
    c_off: &mut u32,
    c_align: &mut u32,
    out: &mut Vec<(u32, u32, Cty)>,
) {
    match cty {
        Cty::I64 | Cty::Bool | Cty::Char | Cty::F64 => {
            *c_off = align_up(*c_off, 8);
            out.push((*aurora_off, *c_off, cty.clone()));
            *c_off += 8;
            *aurora_off += 8;
            *c_align = (*c_align).max(8);
        }
        Cty::F32 => {
            *c_off = align_up(*c_off, 4);
            out.push((*aurora_off, *c_off, Cty::F32));
            *c_off += 4;
            *aurora_off += 8;
            *c_align = (*c_align).max(4);
        }
        Cty::Struct(n) => {
            if let Some(fields) = structs.get(n) {
                for (_, ft) in fields {
                    flatten_ffi(ft, structs, aurora_off, c_off, c_align, out);
                }
            }
        }
        Cty::Array(elem, n) => {
            for _ in 0..*n {
                flatten_ffi(elem, structs, aurora_off, c_off, c_align, out);
            }
        }
        Cty::Tuple(ts) => {
            for t in ts {
                flatten_ffi(t, structs, aurora_off, c_off, c_align, out);
            }
        }
        _ => {}
    }
}

/// Copy an Aurora aggregate (8-byte-slot layout) at `aurora_ptr` into a freshly
/// allocated, C-packed buffer and return a pointer to it — so an `@extern`
/// function reads it with C's layout (e.g. a `[f32; 16]` matrix as `float[16]`).
fn marshal_to_c(b: &mut FunctionBuilder, env: &Env, aurora_ptr: Value, cty: &Cty) -> Value {
    let mut leaves = Vec::new();
    let (mut a_off, mut c_off, mut c_align) = (0u32, 0u32, 1u32);
    flatten_ffi(
        cty,
        &env.structs,
        &mut a_off,
        &mut c_off,
        &mut c_align,
        &mut leaves,
    );
    let size = align_up(c_off.max(1), c_align);
    let slot = b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, size, 3));
    let buf = b.ins().stack_addr(env.ptr_ty, slot, 0);
    for (ao, co, lt) in leaves {
        let v = b
            .ins()
            .load(lt.clif(env.ptr_ty), MemFlags::new(), aurora_ptr, ao as i32);
        b.ins().store(MemFlags::new(), v, buf, co as i32);
    }
    buf
}

/// Does `attrs` contain `@name`?
fn has_attr(attrs: &[aurora_ast::Attr], name: &str) -> bool {
    attrs.iter().any(|a| a.name.name == name)
}

/// The external C symbol an `@extern` function binds to: the string in
/// `@extern("symbol")` if given, else the function's own name.
fn extern_symbol(attrs: &[aurora_ast::Attr], fn_name: &str) -> String {
    for a in attrs {
        if a.name.name == "extern" {
            if let Some(aurora_ast::AttrArg::Positional(e)) = a.args.first() {
                if let ExprKind::Str(s) = &e.kind {
                    return s.clone();
                }
            }
        }
    }
    fn_name.to_string()
}

/// Codegen ABI for a top-level function: parameter types + return type. A unit
/// return maps to i64 (returns 0).
fn fn_abi(f: &aurora_ast::FnDecl) -> (Vec<Cty>, Cty) {
    let params = f
        .params
        .iter()
        .filter_map(|p| match p {
            aurora_ast::Param::Normal { ty, .. } => Some(ty_to_cty(&ty.kind)),
            aurora_ast::Param::SelfParam { .. } => None,
        })
        .collect();
    let ret = match &f.ret {
        Some(t) => ty_to_cty(&t.kind),
        None => Cty::I64,
    };
    (params, ret)
}

// `closure_captures`, `refs_and_binds` and `pattern_names` moved to
// `aurora-ast`, which documents each at its definition: the names a closure body
// references and must capture from the enclosing scope, being the free
// single-name references minus params, minus names bound inside the body, minus
// the `exclude` set (top-level fns + builtins).
//
// The CHECKER needs the same answer, to refuse a capturing closure that would
// outlive the frame its environment lives on - and a second copy of "what does
// this closure capture" is a second chance for the two passes to disagree about
// which closures are dangerous.

/// Collect every closure expression reachable from `block` (for lambda lifting).
/// What a body needs LIFTED out of it before it can be compiled.
///
/// ONE walk collects both, because two walks over the same expression tree would
/// have to agree about every form the language has, and the next form added
/// would be taught to only one of them.
#[derive(Default)]
struct Lifted<'a> {
    /// Closure expressions; each compiles to a function of its own.
    closures: Vec<&'a Expr>,
    /// Paths naming something used AS A VALUE rather than called. A named
    /// function in this position needs a shim carrying the closure ABI - see
    /// `fn_value_shims`.
    fn_values: Vec<&'a aurora_ast::Path>,
}

fn collect_closures<'a>(block: &'a Block, out: &mut Lifted<'a>) {
    for stmt in &block.stmts {
        match stmt {
            Stmt::Let(le) => {
                if let Some(e) = &le.init {
                    cc_expr(e, out);
                }
            }
            Stmt::Defer(e) | Stmt::Expr(e) => cc_expr(e, out),
        }
    }
    if let Some(t) = &block.tail {
        cc_expr(t, out);
    }
}

fn cc_expr<'a>(e: &'a Expr, out: &mut Lifted<'a>) {
    match &e.kind {
        ExprKind::Closure { body, .. } => {
            out.closures.push(e);
            cc_expr(body, out);
        }
        // A PATH IN VALUE POSITION. Every path that is not the callee of a call
        // reaches here, so a named function used as a value is visible before
        // any body is compiled - which is when its shim has to be declared.
        ExprKind::Path(p) => out.fn_values.push(p),
        ExprKind::Paren(x) | ExprKind::Unary(_, x) | ExprKind::Cast(x, _) | ExprKind::Try(x) => {
            cc_expr(x, out)
        }
        ExprKind::Binary(_, a, c) | ExprKind::Assign(_, a, c) => {
            cc_expr(a, out);
            cc_expr(c, out);
        }
        ExprKind::Pipe { value, func } => {
            cc_expr(value, out);
            // `x |> f` calls `f`; the same rule as a call's callee.
            if !matches!(func.kind, ExprKind::Path(_)) {
                cc_expr(func, out);
            }
        }
        ExprKind::Call { callee, args, .. } => {
            // A path callee is CALLED, not read - it needs no shim. Any other
            // callee shape is an ordinary value and is walked.
            if !matches!(callee.kind, ExprKind::Path(_)) {
                cc_expr(callee, out);
            }
            for a in args {
                cc_expr(&a.value, out);
            }
        }
        ExprKind::Index { base, index } => {
            cc_expr(base, out);
            cc_expr(index, out);
        }
        ExprKind::Field { base, .. } => cc_expr(base, out),
        ExprKind::Struct { fields, base, .. } => {
            for f in fields {
                if let Some(v) = &f.value {
                    cc_expr(v, out);
                }
            }
            if let Some(b) = base {
                cc_expr(b, out);
            }
        }
        ExprKind::Tuple(xs) | ExprKind::Array(xs) => {
            for x in xs {
                cc_expr(x, out);
            }
        }
        ExprKind::If(ifx) => {
            cc_expr(&ifx.cond, out);
            collect_closures(&ifx.then_branch, out);
            if let Some(el) = &ifx.else_branch {
                cc_expr(el, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            cc_expr(scrutinee, out);
            for arm in arms {
                cc_expr(&arm.body, out);
            }
        }
        ExprKind::For { iter, body, .. } => {
            cc_expr(iter, out);
            collect_closures(body, out);
        }
        ExprKind::While { cond, body } => {
            cc_expr(cond, out);
            collect_closures(body, out);
        }
        ExprKind::Loop(b) | ExprKind::Block(b) | ExprKind::Unsafe(b) => collect_closures(b, out),
        ExprKind::Return(Some(x)) | ExprKind::Break(Some(x)) => cc_expr(x, out),
        _ => {}
    }
}

fn binding_name(pat: &aurora_ast::Pat) -> Option<String> {
    match &pat.kind {
        aurora_ast::PatKind::Binding { name, .. } => Some(name.name.clone()),
        _ => None,
    }
}

#[cfg(test)]
mod abi_tests;
#[cfg(test)]
mod tests;

/// A `hostint` row must be one this backend can actually emit.
///
/// Now that the audio/window/input lowering selects on the KIND instead of a
/// list of names, the row is the only place that says a builtin belongs to it -
/// so the row has to be right. That lowering converts every argument to an i64
/// and either keeps one integer result or substitutes zero, which means a
/// `hostint` row taking a `str` would pass half a string as a number, and one
/// returning `Str` would drop the out-pointer. Neither would report anything.
///
/// This lives beside the lowering rather than in `aurora-abi` because it is a
/// claim about what THIS backend can emit, not about the table's own shape.
#[cfg(test)]
mod hostint_contract {
    #[test]
    fn every_hostint_row_is_all_integer() {
        for b in aurora_abi::TABLE
            .iter()
            .filter(|b| b.kind == aurora_abi::Kind::HostInt)
        {
            assert!(
                b.params.iter().all(|t| *t == aurora_abi::Ty::I64),
                "`{}` is `hostint` but takes {:?}; that lowering passes every \
                 argument as an i64",
                b.name,
                b.params
            );
            assert!(
                matches!(
                    b.ret,
                    None | Some(aurora_abi::Ty::I64) | Some(aurora_abi::Ty::Bool)
                ),
                "`{}` is `hostint` but returns {:?}; that lowering keeps a \
                 single integer result or none",
                b.name,
                b.ret
            );
        }
    }
}
