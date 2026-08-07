//! A `[T]` slice may not outlive the array it points into.
//!
//! A slice is a two-slot `[data_ptr, len]` descriptor that BORROWS: the bytes
//! live in somebody else's array. That makes it the third member of a family
//! this codebase has already paid for twice - the escaping closure (E0220) and
//! the `dyn Trait` fat pointer - where a value that fits in a register names
//! storage with a shorter life than itself.
//!
//! **`str` is not a precedent.** A string is the same 16-byte shape and may be
//! returned, stored in a field and kept forever, and it is tempting to conclude
//! the shape is safe. It is not the shape: `str`'s bytes are INTERNED, so the
//! pointer names static storage. A slice points into a stack frame, and a
//! by-value array PARAMETER is no better than a local - `compile_body` copies
//! every by-value aggregate parameter into the callee's own frame, so a slice of
//! one dies at the callee's `ret`.
//!
//! So a slice is allowed exactly where the array it borrows is guaranteed to
//! outlive it:
//!
//! ```text
//! fn sum(xs: [i64]) -> i64            parameter               OK
//! let ys: [i64] = arr                 local, same frame       OK
//! let zs = xs[1..3]                   sub-slice of a slice    OK
//! fn head(xs: [i64]) -> [i64]         returned, from a param  OK
//! fn head(xs: &[i64; 4]) -> [i64]     returned, from a &param OK
//!
//! struct S { xs: [i64] }              stored                  E0221
//! ([i64], i64) / [[i64]; 2]           element of an aggregate E0221
//! const C: [i64] = ..                 stored                  E0221
//! fn make() -> [i64] { let a = [1,2]; a }   from a local      E0222
//! fn make(a: [i64; 3]) -> [i64] { a }       from a BY-VALUE
//!                                            array parameter  E0222
//! ```
//!
//! **Why a whole pass and not one rule at the return.** Because "derived from"
//! has to look through everything that merely forwards a value. `(xs)`,
//! `{ xs }`, `unsafe { xs }`, `arena t { xs }`, both branches of an `if` and
//! every arm of a `match` are the same slice with the same lifetime, and a
//! matcher that recognises a SHAPE and stops at the first wrapper is not a
//! check - E0220 was defeated by one pair of parentheses for exactly this
//! reason. This pass asks [`aurora_ast::forwarded_values`] instead of keeping
//! its own list, so a new forwarding form is picked up here for free.
//!
//! Both branches of an `if` and every arm of a `match` must be safe, not one of
//! them: the value is whichever branch ran.

use std::collections::{HashMap, HashSet};

use aurora_ast::{
    forwarded_values, visit, AssocKind, Block, Expr, ExprKind, FnDecl, ItemKind, Module, Param,
    PatKind, Stmt, Type, TypeKind, UnOp, Visitor,
};
use aurora_diag::Diagnostic;
use aurora_span::Span;

pub(crate) fn check_slices(module: &Module, diags: &mut Vec<Diagnostic>) {
    // Part 1: a slice written where the value that holds it can be copied
    // anywhere - a field, an element, a const.
    storage_positions(module, diags);
    // Part 2: a slice handed back out of the frame that owns its bytes.
    let sigs = collect_signatures(module);
    for f in fns_of(module) {
        check_returns(f, &sigs, diags);
    }
}

// ---------------------------------------------------------------------------
// The type-level question: is this a slice, and does one hide inside?
// ---------------------------------------------------------------------------

/// Is this type a slice, once the markers that do not change its
/// representation are peeled off? `&[T]`, `&mut [T]`, `~[T]` and `#frame [T]`
/// are all "a slice" for this purpose - the descriptor is the same two slots
/// and it borrows the same bytes.
fn slice_span(t: &Type) -> Option<Span> {
    match &t.kind {
        TypeKind::Array { len: None, .. } => Some(t.span),
        TypeKind::Ref { inner, .. } | TypeKind::Owned(inner) | TypeKind::Region(_, inner) => {
            slice_span(inner)
        }
        _ => None,
    }
}

/// Every slice written INSIDE an aggregate type constructor, at any depth.
///
/// An array element and a tuple element are storage: the aggregate holding them
/// is a value that `let`, `=`, a field, an element and a by-value parameter all
/// COPY, so a slice sitting in one travels wherever the copy goes and there is
/// nothing left that knows how long its bytes live. A `fn(..) -> ..` type is not
/// an aggregate - its parameters are parameters and its result is a result - so
/// this looks THROUGH it rather than at it.
fn nested_slices(t: &Type, out: &mut Vec<Span>) {
    match &t.kind {
        TypeKind::Array { elem, .. } => {
            if let Some(s) = slice_span(elem) {
                out.push(s);
            }
            nested_slices(elem, out);
        }
        TypeKind::Tuple(tys) => {
            for ty in tys {
                if let Some(s) = slice_span(ty) {
                    out.push(s);
                }
                nested_slices(ty, out);
            }
        }
        TypeKind::Ref { inner, .. } | TypeKind::Owned(inner) | TypeKind::Region(_, inner) => {
            nested_slices(inner, out)
        }
        TypeKind::Fn { params, ret } => {
            for p in params {
                nested_slices(p, out);
            }
            nested_slices(ret, out);
        }
        TypeKind::Path(_) | TypeKind::Dyn(_) | TypeKind::Infer | TypeKind::Error => {}
    }
}

fn stored(span: Span, what: &str) -> Diagnostic {
    Diagnostic::error(format!("a slice `[T]` cannot be {what}"))
        .with_code("E0221")
        .primary(span, "a slice borrows an array it does not own")
        .note(
            "a slice is a `[pointer, length]` pair into somebody else's array; \
             stored, it outlives the array and reads a dead frame",
        )
        .note("use a fixed-size array `[T; N]` here, or pass the slice as a parameter")
}

/// Report every storage position holding a slice.
///
/// Two shapes, and they are different questions. A FIELD, a variant field and a
/// `const` are storage in their own right, so a slice AT that position is
/// refused. Everything else - a parameter, a return, a `let` annotation, a cast
/// - may be a slice at the top level and may not CONTAIN one, which is the
/// `nested_slices` half and applies to every type anywhere in the module.
fn storage_positions(module: &Module, diags: &mut Vec<Diagnostic>) {
    struct Nested<'a> {
        diags: &'a mut Vec<Diagnostic>,
    }
    impl<'ast> Visitor<'ast> for Nested<'_> {
        fn visit_type(&mut self, t: &'ast Type) {
            let mut spans = Vec::new();
            nested_slices(t, &mut spans);
            for s in spans {
                self.diags
                    .push(stored(s, "an element of an array or a tuple"));
            }
            visit::walk_type(self, t);
        }
    }
    // The nested rule holds for every type the module writes down, wherever it
    // is written. Walking with the shared visitor rather than a hand-rolled item
    // match is the point: a type position added to the AST later is covered
    // here without this file changing.
    {
        let mut v = Nested { diags };
        v.visit_module(module);
    }

    for item in &module.items {
        match &item.kind {
            ItemKind::Struct(s) | ItemKind::Component(s) => {
                for (span, _) in field_types(&s.body) {
                    if let Some(sp) = span {
                        diags.push(stored(sp, "a struct or component field"));
                    }
                }
            }
            ItemKind::Enum(e) => {
                for v in &e.variants {
                    for (span, _) in variant_types(&v.data) {
                        if let Some(sp) = span {
                            diags.push(stored(sp, "an enum variant's field"));
                        }
                    }
                }
            }
            ItemKind::Const(c) => {
                if let Some(t) = &c.ty {
                    if let Some(sp) = slice_span(t) {
                        diags.push(stored(sp, "the type of a `const`"));
                    }
                }
            }
            _ => {}
        }
    }
}

/// `(slice span if the field IS a slice, the field's type)` for each field.
fn field_types(body: &aurora_ast::StructBody) -> Vec<(Option<Span>, &Type)> {
    match body {
        aurora_ast::StructBody::Named(fs) => {
            fs.iter().map(|f| (slice_span(&f.ty), &f.ty)).collect()
        }
        aurora_ast::StructBody::Tuple(ts) => ts.iter().map(|t| (slice_span(t), t)).collect(),
        aurora_ast::StructBody::Unit => Vec::new(),
    }
}

fn variant_types(data: &aurora_ast::VariantData) -> Vec<(Option<Span>, &Type)> {
    match data {
        aurora_ast::VariantData::Unit => Vec::new(),
        aurora_ast::VariantData::Tuple(ts) => ts.iter().map(|t| (slice_span(t), t)).collect(),
        aurora_ast::VariantData::Struct(fs) => {
            fs.iter().map(|f| (slice_span(&f.ty), &f.ty)).collect()
        }
    }
}

// ---------------------------------------------------------------------------
// The value-level question: where did this slice come from?
// ---------------------------------------------------------------------------

/// What a function promises about the slices it hands back.
struct Sig {
    /// Does the declared return type mention a slice at all?
    returns_slice: bool,
    /// The parameter positions a returned slice is allowed to have come from:
    /// a slice parameter (already a borrow of the caller's array) or a
    /// `&`/`&mut [T; N]` parameter (the caller's array, shared on purpose).
    ///
    /// A BY-VALUE `[T; N]` parameter is deliberately not on this list. It is
    /// copied into the callee's own frame at the top of the body, so a slice of
    /// it dangles the instant the callee returns - which is exactly the trap
    /// that makes a slice different from a `str`.
    borrowing: HashSet<usize>,
}

fn is_borrowing_param(t: &Type) -> bool {
    if slice_span(t).is_some() {
        return true;
    }
    match &t.kind {
        TypeKind::Ref { inner, .. } | TypeKind::Region(_, inner) => {
            matches!(inner.kind, TypeKind::Array { .. }) || is_borrowing_param(inner)
        }
        _ => false,
    }
}

fn sig_of(f: &FnDecl) -> Sig {
    let mut returns_slice = false;
    if let Some(r) = &f.ret {
        let mut nested = Vec::new();
        nested_slices(r, &mut nested);
        returns_slice = slice_span(r).is_some() || !nested.is_empty();
    }
    let mut borrowing = HashSet::new();
    let mut idx = 0usize;
    for p in &f.params {
        if let Param::Normal { ty, .. } = p {
            if is_borrowing_param(ty) {
                borrowing.insert(idx);
            }
            idx += 1;
        }
    }
    Sig {
        returns_slice,
        borrowing,
    }
}

fn collect_signatures(module: &Module) -> HashMap<String, Sig> {
    let mut out = HashMap::new();
    for f in fns_of(module) {
        out.insert(f.name.name.clone(), sig_of(f));
    }
    out
}

/// Every function with a body, top level and in `impl` blocks.
fn fns_of(module: &Module) -> Vec<&FnDecl> {
    let mut out = Vec::new();
    for item in &module.items {
        match &item.kind {
            ItemKind::Fn(f) if f.body.is_some() => out.push(f),
            ItemKind::Impl(im) => {
                for it in &im.items {
                    if let AssocKind::Fn(f) = &it.kind {
                        if f.body.is_some() {
                            out.push(f);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Names currently bound to a slice whose bytes outlive this frame.
type Safe = HashSet<String>;

/// Does this expression produce a slice of storage that outlives the frame?
///
/// Conservative in the safe direction: anything not recognised answers `false`
/// and is refused. Looking through the forwarding forms is not an optimisation,
/// it is the check - `(xs)` is `xs`.
fn from_outliving_storage(e: &Expr, safe: &Safe, sigs: &HashMap<String, Sig>) -> bool {
    match &e.kind {
        ExprKind::Path(p) if p.segments.len() == 1 => safe.contains(&p.segments[0].ident.name),
        // `&xs` / `&mut xs` do not change what the bytes are.
        ExprKind::Unary(UnOp::RefShared | UnOp::RefMut, x) => from_outliving_storage(x, safe, sigs),
        // A sub-slice borrows exactly what its base borrows. `xs[i]` (a single
        // element) is not a slice at all, so only a RANGE index forwards.
        ExprKind::Index { base, index } => {
            matches!(index.kind, ExprKind::Range { .. }) && from_outliving_storage(base, safe, sigs)
        }
        // A call gives back a slice of whatever it was handed. Which arguments
        // could be the source is the callee's own declared contract, checked by
        // this same pass at the callee - so it is enough to require every
        // borrowing argument to be safe here.
        ExprKind::Call { callee, args, .. } => {
            let ExprKind::Path(p) = &callee.kind else {
                return false;
            };
            let Some(sig) = lookup_sig(p, sigs) else {
                return false;
            };
            if !sig.returns_slice {
                return false;
            }
            args.iter().enumerate().all(|(i, a)| {
                !sig.borrowing.contains(&i) || from_outliving_storage(&a.value, safe, sigs)
            })
        }
        // A block's own `let`s are in scope for its tail, so they have to be
        // folded in before the tail is judged. Without this,
        // `{ let ys = xs; ys }` in a return position refused a CORRECT program -
        // the opposite failure, and just as real as accepting a wrong one.
        ExprKind::Block(b) | ExprKind::Unsafe(b) => {
            let inner = bind_lets(b, safe, sigs);
            b.tail
                .as_ref()
                .is_some_and(|t| from_outliving_storage(t, &inner, sigs))
        }
        ExprKind::Arena { body, .. } => {
            let inner = bind_lets(body, safe, sigs);
            body.tail
                .as_ref()
                .is_some_and(|t| from_outliving_storage(t, &inner, sigs))
        }
        _ => {
            // Everything else that merely FORWARDS a value: parens, both `if`
            // branches, every `match` arm, `#region e`, `e?`. Whichever one ran
            // is the value, so they must ALL be safe - and there has to be at
            // least one, or an expression with no forwarded value would pass by
            // not looking.
            let mut any = false;
            for inner in forwarded_values(e) {
                any = true;
                if !from_outliving_storage(inner, safe, sigs) {
                    return false;
                }
            }
            any
        }
    }
}

/// A call's callee path, resolved against the signature table. A qualified path
/// is mangled to `m::f` by module flattening, so try the joined name first and
/// the bare one second.
fn lookup_sig<'a>(p: &aurora_ast::Path, sigs: &'a HashMap<String, Sig>) -> Option<&'a Sig> {
    let joined = p
        .segments
        .iter()
        .map(|s| s.ident.name.as_str())
        .collect::<Vec<_>>()
        .join("::");
    sigs.get(&joined)
        .or_else(|| sigs.get(p.segments.last()?.ident.name.as_str()))
}

/// The one rule for what a `let` does to the safe set, so the two places that
/// need it (a block's tail, and the walk that reports `return`s) cannot drift.
///
/// A binding whose initialiser is NOT safe removes the name, rather than merely
/// failing to add it: shadowing a slice parameter with a local array must
/// revoke the permission, not inherit it.
fn rebind(l: &aurora_ast::LetStmt, safe: &mut Safe, sigs: &HashMap<String, Sig>) {
    let PatKind::Binding { name, .. } = &l.pat.kind else {
        return;
    };
    let ok = l
        .init
        .as_ref()
        .is_some_and(|i| from_outliving_storage(i, safe, sigs));
    if ok {
        safe.insert(name.name.clone());
    } else {
        safe.remove(&name.name);
    }
}

/// `safe`, extended by every `let` in `b`, in source order.
fn bind_lets(b: &Block, safe: &Safe, sigs: &HashMap<String, Sig>) -> Safe {
    let mut inner = safe.clone();
    for s in &b.stmts {
        if let Stmt::Let(l) = s {
            rebind(l, &mut inner, sigs);
        }
    }
    inner
}

fn escaping(span: Span) -> Diagnostic {
    Diagnostic::error("a returned slice must borrow the caller's array")
        .with_code("E0222")
        .primary(span, "this slice points into the frame that is about to end")
        .note(
            "a `[T; N]` parameter is COPIED into this function's own frame, so a \
             slice of it dangles at the return, exactly like a slice of a local",
        )
        .note(
            "return a slice derived from a `[T]` or `&[T; N]` parameter, or return `[T; N]` by value",
        )
}

/// Reports every value of slice type that leaves `f`.
///
/// Built on the shared [`Visitor`] so the traversal is exhaustive, with three
/// overrides that carry the meaning: a block scopes its bindings, a `let`
/// rebinds, and a closure's `return` is the closure's own.
struct Escapes<'a> {
    safe: Safe,
    sigs: &'a HashMap<String, Sig>,
    diags: Vec<Diagnostic>,
}

impl<'ast> Visitor<'ast> for Escapes<'_> {
    fn visit_block(&mut self, b: &'ast Block) {
        let saved = self.safe.clone();
        visit::walk_block(self, b);
        self.safe = saved;
    }

    fn visit_stmt(&mut self, s: &'ast Stmt) {
        let Stmt::Let(l) = s else {
            return visit::walk_stmt(self, s);
        };
        if let Some(init) = &l.init {
            self.visit_expr(init);
        }
        rebind(l, &mut self.safe, self.sigs);
    }

    fn visit_expr(&mut self, e: &'ast Expr) {
        match &e.kind {
            // A `return` inside a closure returns from the CLOSURE, and a
            // closure has no declared return type that could be a slice.
            ExprKind::Closure { .. } => {}
            ExprKind::Return(Some(v)) => {
                if !from_outliving_storage(v, &self.safe, self.sigs) {
                    self.diags.push(escaping(v.span));
                }
                visit::walk_expr(self, e);
            }
            // `xs = <something short-lived>` revokes, exactly as a `let` does.
            ExprKind::Assign(_, lhs, rhs) => {
                visit::walk_expr(self, e);
                if let ExprKind::Path(p) = &lhs.kind {
                    if p.segments.len() == 1 && !from_outliving_storage(rhs, &self.safe, self.sigs)
                    {
                        self.safe.remove(&p.segments[0].ident.name);
                    }
                }
            }
            _ => visit::walk_expr(self, e),
        }
    }
}

fn check_returns(f: &FnDecl, sigs: &HashMap<String, Sig>, diags: &mut Vec<Diagnostic>) {
    if !sig_of(f).returns_slice {
        return;
    }
    let Some(body) = &f.body else { return };

    let mut safe: Safe = HashSet::new();
    for p in &f.params {
        if let Param::Normal { name, ty, .. } = p {
            if is_borrowing_param(ty) {
                safe.insert(name.name.clone());
            }
        }
    }

    let mut v = Escapes {
        safe,
        sigs,
        diags: Vec::new(),
    };
    // The body's own block is walked statement by statement rather than through
    // `visit_block`, because its bindings must still be in scope when the TAIL
    // - the function's result - is judged.
    for s in &body.stmts {
        v.visit_stmt(s);
    }
    if let Some(t) = &body.tail {
        v.visit_expr(t);
        if !from_outliving_storage(t, &v.safe, sigs) {
            v.diags.push(escaping(t.span));
        }
    }
    diags.append(&mut v.diags);
}
