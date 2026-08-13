//! The ONE exhaustive traversal of the AST, and the ONE list of value-forwarding forms.
//!
//! **Why this file exists.** Forty-seven `match` blocks over [`ExprKind`] were
//! counted across `aurora-ast`, `aurora-check`, `aurora-typeck`, `aurora-codegen`,
//! `aurora-interp` and `aurora-parser`. Forty-two ended in a catch-all and only
//! four named every variant, so a new AST form was invisible to forty-two places
//! *by construction*. That is not a slip anyone made: it is what a hand-rolled
//! `match` with `_ => {}` guarantees. It is how `arena { .. }` blocks slipped past
//! region checking, escape checking AND move checking at once, and how a module's
//! name mangling stopped dead at `arena t {` and silently called the wrong
//! function.
//!
//! So there are two primitives here and they have one home:
//!
//! 1. [`Visitor`] + [`walk_expr`] / [`walk_block`] / [`walk_arm`] (and the
//!    [`mut_visit`] mirror). The match over `ExprKind` has **no `_` arm**, so
//!    adding a variant is a compile error in exactly one file - here - and every
//!    pass that recurses through this walker picks the new form up for free.
//!    It visits every subexpression each variant carries, including the two that
//!    hand-written arms routinely dropped: [`QueryExpr::filter`] and
//!    [`MatchArm::guard`].
//!
//! 2. [`forwarded_values`], the list of forms that merely FORWARD a value:
//!    `(e)`, a block / `unsafe` / `arena` tail, both branches of an `if`, every
//!    `match` arm body, a `#region e` value and `e?`. Seven functions hand-rolled
//!    a different subset of that list, which is exactly why `net_sim(|| s)` was
//!    refused and `(net_sim(|| s))` - one pair of parentheses - was not. A shape
//!    matcher that asks "is this expression a closure / a fresh allocation / an
//!    lvalue" must look through these, and it must look through ALL of them.
//!
//! **How to use it.** A pass that wants to do something at some expressions and
//! recurse everywhere else implements [`Visitor::visit_expr`], handles its own
//! forms, and calls `walk_expr(self, e)` for the recursion. Its own `match` may
//! then legitimately end in `_ => {}` - it is choosing where to ACT, not where to
//! LOOK, and looking is no longer its job.
//!
//! **Never.** Never type-checks, lowers or evaluates, and never decides an order
//! that carries meaning: a pass whose traversal order is load-bearing (scopes,
//! branch snapshots) overrides the node it cares about instead.

use crate::{
    Arg, AssocItem, AssocKind, AttrArg, Block, ConstDecl, EnumDecl, Expr, ExprKind, Field,
    FieldInit, FieldPat, FnDecl, IfExpr, Item, ItemKind, MatchArm, Module, Param, Pat, PatKind,
    Path, PipelineDecl, QTerm, QueryExpr, Stmt, StructBody, StructDecl, SystemDecl, TraitDecl,
    Type, TypeKind, Variant, VariantData,
};

// ---------------------------------------------------------------------------
// forwarded_values - the one list of "this expression is really that one"
// ---------------------------------------------------------------------------

/// The subexpressions `e` merely FORWARDS its value from, without changing it.
///
/// `(x)` is `x`. `{ ...; x }` is `x`. `unsafe { x }` and `arena t { x }` are `x`.
/// `if c { a } else { b }` is `a` or `b`. `match .. { _ => a, _ => b }` is one of
/// the arm bodies. `#perm x` is `x` with a region annotation, and `x?` is `x`'s
/// success payload. Every one of those is the same VALUE, produced in the same
/// frame, with the same lifetime.
///
/// A pass that recognises a SHAPE (a closure, a fresh allocation, an lvalue, a
/// literal) must therefore ask this before giving up, or a wrapper switches it
/// off. Measured, before this existed: `net_sim(|| s)` was refused with E0220 and
/// `(net_sim(|| s))`, `{ net_sim(|| s) }` and `match k { _ => net_sim(|| s) }`
/// were all accepted.
///
/// Empty for every other form - and deliberately NOT transitive, so a caller
/// recurses and controls its own depth.
pub fn forwarded_values(e: &Expr) -> Forwarded<'_> {
    fn fixed<'a>(a: Option<&'a Expr>, b: Option<&'a Expr>) -> Forwarded<'a> {
        Forwarded {
            kind: Fw::Fixed { a, b },
        }
    }
    match &e.kind {
        ExprKind::Paren(x) | ExprKind::Region { value: x, .. } | ExprKind::Try(x) => {
            fixed(Some(x), None)
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) => fixed(b.tail.as_deref(), None),
        ExprKind::Arena { body, .. } => fixed(body.tail.as_deref(), None),
        // EITHER branch can be the value, so a caller looking for one bad shape
        // must see both.
        ExprKind::If(ifx) => fixed(ifx.then_branch.tail.as_deref(), ifx.else_branch.as_deref()),
        ExprKind::Match { arms, .. } => Forwarded {
            kind: Fw::Arms(arms.iter()),
        },
        ExprKind::Int(..)
        | ExprKind::Float(..)
        | ExprKind::Str(_)
        | ExprKind::Char(_)
        | ExprKind::Bool(_)
        | ExprKind::Path(_)
        | ExprKind::SelfExpr
        | ExprKind::Dot(_)
        | ExprKind::Unary(..)
        | ExprKind::Binary(..)
        | ExprKind::Assign(..)
        | ExprKind::Cast(..)
        | ExprKind::Call { .. }
        | ExprKind::Index { .. }
        | ExprKind::Field { .. }
        | ExprKind::Range { .. }
        | ExprKind::Pipe { .. }
        | ExprKind::Struct { .. }
        | ExprKind::Array(_)
        | ExprKind::ArrayRepeat { .. }
        | ExprKind::Tuple(_)
        | ExprKind::For { .. }
        | ExprKind::While { .. }
        | ExprKind::Loop(_)
        | ExprKind::Closure { .. }
        | ExprKind::Query(_)
        | ExprKind::Spawn(_)
        | ExprKind::Despawn(_)
        | ExprKind::Return(_)
        | ExprKind::Break(_)
        | ExprKind::Continue
        | ExprKind::Error => Forwarded { kind: Fw::Done },
    }
}

/// The iterator [`forwarded_values`] returns. Allocation-free: a walker asks this
/// at every node it visits.
pub struct Forwarded<'a> {
    kind: Fw<'a>,
}

enum Fw<'a> {
    Done,
    Fixed {
        a: Option<&'a Expr>,
        b: Option<&'a Expr>,
    },
    Arms(std::slice::Iter<'a, MatchArm>),
}

impl<'a> Iterator for Forwarded<'a> {
    type Item = &'a Expr;

    fn next(&mut self) -> Option<&'a Expr> {
        match &mut self.kind {
            Fw::Done => None,
            Fw::Fixed { a, b } => a.take().or_else(|| b.take()),
            Fw::Arms(it) => it.next().map(|arm| &arm.body),
        }
    }
}

// ---------------------------------------------------------------------------
// The walkers
// ---------------------------------------------------------------------------

/// Generates one complete set of `walk_*` free functions.
///
/// Invoked twice - once for `&T` and once for `&mut T` - so the exhaustive match
/// over `ExprKind` is written ONCE. Two hand-kept copies of it would be two
/// chances to forget a variant, which is the defect this whole file exists to
/// remove; a comment saying "keep in sync with mut_visit" is an admission that
/// nothing makes them match.
///
/// The bodies are byte-for-byte identical between the two expansions: `match &`
/// vs `match &mut` gives bindings of the right mutability, `for x in xs` works
/// for `&Vec<T>` and `&mut Vec<T>` alike, and `&Box<Expr>` / `&mut Box<Expr>`
/// both deref-coerce at the call.
macro_rules! define_walkers {
    ($Tr:ident, $($lt:lifetime)?, $($mutbl:ident)?) => {
        pub fn walk_module<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, m: &$($lt)? $($mutbl)? Module) {
            for item in &$($mutbl)? m.items {
                v.visit_item(item);
            }
        }

        pub fn walk_item<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, item: &$($lt)? $($mutbl)? Item) {
            for a in &$($mutbl)? item.attrs {
                for arg in &$($mutbl)? a.args {
                    match arg {
                        AttrArg::Named(_, e) | AttrArg::Positional(e) => v.visit_expr(e),
                    }
                }
            }
            match &$($mutbl)? item.kind {
                ItemKind::Use(u) => v.visit_path(&$($mutbl)? u.path),
                ItemKind::Mod(_, items) => {
                    if let Some(items) = items {
                        for it in items {
                            v.visit_item(it);
                        }
                    }
                }
                ItemKind::Fn(f) => v.visit_fn(f),
                ItemKind::Struct(s) | ItemKind::Component(s) => walk_struct_decl(v, s),
                ItemKind::Enum(e) => walk_enum_decl(v, e),
                ItemKind::System(s) => v.visit_system(s),
                ItemKind::Trait(t) => walk_trait_decl(v, t),
                ItemKind::Impl(i) => {
                    v.visit_type(&$($mutbl)? i.self_ty);
                    if let Some(t) = &$($mutbl)? i.trait_ {
                        v.visit_path(t);
                    }
                    for it in &$($mutbl)? i.items {
                        walk_assoc_item(v, it);
                    }
                }
                ItemKind::Pipeline(p) => walk_pipeline_decl(v, p),
                ItemKind::Const(c) => walk_const_decl(v, c),
                ItemKind::Comptime(b) => v.visit_block(b),
                // A named arena declares a NAME and a parent region; it carries no
                // expression and no type.
                ItemKind::Arena(_) => {}
                ItemKind::Error => {}
            }
        }

        pub fn walk_fn<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, f: &$($lt)? $($mutbl)? FnDecl) {
            for p in &$($mutbl)? f.params {
                walk_param(v, p);
            }
            if let Some(r) = &$($mutbl)? f.ret {
                v.visit_type(r);
            }
            if let Some(b) = &$($mutbl)? f.body {
                v.visit_block(b);
            }
        }

        pub fn walk_system<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, s: &$($lt)? $($mutbl)? SystemDecl) {
            for p in &$($mutbl)? s.params {
                v.visit_type(&$($mutbl)? p.ty);
            }
            v.visit_block(&$($mutbl)? s.body);
        }

        pub fn walk_param<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, p: &$($lt)? $($mutbl)? Param) {
            match p {
                Param::SelfParam { .. } => {}
                Param::Normal { ty, .. } => v.visit_type(ty),
            }
        }

        pub fn walk_struct_decl<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, s: &$($lt)? $($mutbl)? StructDecl) {
            match &$($mutbl)? s.body {
                StructBody::Named(fields) => {
                    for f in fields {
                        walk_field(v, f);
                    }
                }
                StructBody::Tuple(tys) => {
                    for t in tys {
                        v.visit_type(t);
                    }
                }
                StructBody::Unit => {}
            }
        }

        pub fn walk_field<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, f: &$($lt)? $($mutbl)? Field) {
            v.visit_type(&$($mutbl)? f.ty);
            if let Some(d) = &$($mutbl)? f.default {
                v.visit_expr(d);
            }
        }

        pub fn walk_enum_decl<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, e: &$($lt)? $($mutbl)? EnumDecl) {
            for var in &$($mutbl)? e.variants {
                walk_variant(v, var);
            }
        }

        pub fn walk_variant<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, var: &$($lt)? $($mutbl)? Variant) {
            match &$($mutbl)? var.data {
                VariantData::Unit => {}
                VariantData::Tuple(tys) => {
                    for t in tys {
                        v.visit_type(t);
                    }
                }
                VariantData::Struct(fields) => {
                    for f in fields {
                        walk_field(v, f);
                    }
                }
            }
            if let Some(d) = &$($mutbl)? var.discriminant {
                v.visit_expr(d);
            }
        }

        pub fn walk_trait_decl<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, t: &$($lt)? $($mutbl)? TraitDecl) {
            for it in &$($mutbl)? t.items {
                walk_assoc_item(v, it);
            }
        }

        pub fn walk_assoc_item<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, it: &$($lt)? $($mutbl)? AssocItem) {
            match &$($mutbl)? it.kind {
                AssocKind::Fn(f) => v.visit_fn(f),
                AssocKind::Const(c) => walk_const_decl(v, c),
            }
        }

        pub fn walk_const_decl<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, c: &$($lt)? $($mutbl)? ConstDecl) {
            if let Some(t) = &$($mutbl)? c.ty {
                v.visit_type(t);
            }
            v.visit_expr(&$($mutbl)? c.value);
        }

        pub fn walk_pipeline_decl<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, p: &$($lt)? $($mutbl)? PipelineDecl) {
            for f in &$($mutbl)? p.fields {
                v.visit_expr(&$($mutbl)? f.value);
            }
        }

        pub fn walk_block<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, b: &$($lt)? $($mutbl)? Block) {
            for s in &$($mutbl)? b.stmts {
                v.visit_stmt(s);
            }
            if let Some(t) = &$($mutbl)? b.tail {
                v.visit_expr(t);
            }
        }

        pub fn walk_stmt<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, s: &$($lt)? $($mutbl)? Stmt) {
            match s {
                Stmt::Let(l) => {
                    v.visit_pat(&$($mutbl)? l.pat);
                    if let Some(t) = &$($mutbl)? l.ty {
                        v.visit_type(t);
                    }
                    if let Some(e) = &$($mutbl)? l.init {
                        v.visit_expr(e);
                    }
                }
                Stmt::Defer(e) | Stmt::Expr(e) => v.visit_expr(e),
            }
        }

        pub fn walk_arm<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, arm: &$($lt)? $($mutbl)? MatchArm) {
            v.visit_pat(&$($mutbl)? arm.pat);
            // THE GUARD IS AN EXPRESSION AND IT RUNS. Hand-written arms dropped it
            // routinely: a closure in a guard was never lifted, a move in a guard
            // was never seen.
            if let Some(g) = &$($mutbl)? arm.guard {
                v.visit_expr(g);
            }
            v.visit_expr(&$($mutbl)? arm.body);
        }

        pub fn walk_if<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, ifx: &$($lt)? $($mutbl)? IfExpr) {
            v.visit_expr(&$($mutbl)? ifx.cond);
            v.visit_block(&$($mutbl)? ifx.then_branch);
            if let Some(e) = &$($mutbl)? ifx.else_branch {
                v.visit_expr(e);
            }
        }

        pub fn walk_query<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, q: &$($lt)? $($mutbl)? QueryExpr) {
            for t in &$($mutbl)? q.terms {
                match t {
                    QTerm::Read(p)
                    | QTerm::Write(p)
                    | QTerm::OptRead(p)
                    | QTerm::OptWrite(p)
                    | QTerm::Without(p)
                    | QTerm::With(p) => v.visit_path(p),
                    QTerm::Entity => {}
                }
            }
            // THE `where` FILTER IS AN EXPRESSION. Only two walkers in the whole
            // tree ever looked at it, so a name, a move, a region violation or a
            // capturing closure written inside one was checked by nothing.
            if let Some(f) = &$($mutbl)? q.filter {
                v.visit_expr(f);
            }
            // AND SO IS THE KEY, for the same reason and with the same history:
            // `of who` is read once before the loop opens rather than per row,
            // which makes it easy to forget and no less of an expression. The
            // test below asserts both, and it caught this one being missed.
            if let Some(k) = &$($mutbl)? q.key {
                v.visit_expr(k);
            }
        }

        pub fn walk_pat<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, p: &$($lt)? $($mutbl)? Pat) {
            match &$($mutbl)? p.kind {
                PatKind::Wild | PatKind::Rest | PatKind::Error => {}
                PatKind::Lit(e) => v.visit_expr(e),
                PatKind::Binding { sub, .. } => {
                    if let Some(s) = sub {
                        v.visit_pat(s);
                    }
                }
                PatKind::Path(path) => v.visit_path(path),
                PatKind::TupleStruct { path, elems } => {
                    v.visit_path(path);
                    for e in elems {
                        v.visit_pat(e);
                    }
                }
                PatKind::Struct { path, fields, .. } => {
                    v.visit_path(path);
                    for f in fields {
                        walk_field_pat(v, f);
                    }
                }
                PatKind::Tuple(ps) => {
                    for sub in ps {
                        v.visit_pat(sub);
                    }
                }
            }
        }

        pub fn walk_field_pat<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, f: &$($lt)? $($mutbl)? FieldPat) {
            if let Some(p) = &$($mutbl)? f.pat {
                v.visit_pat(p);
            }
        }

        pub fn walk_type<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, t: &$($lt)? $($mutbl)? Type) {
            match &$($mutbl)? t.kind {
                TypeKind::Path(p) => v.visit_path(p),
                TypeKind::Owned(inner) | TypeKind::Ref { inner, .. } => v.visit_type(inner),
                // AN ARRAY LENGTH IS AN EXPRESSION HIDING INSIDE A TYPE. Dropping
                // it once meant `[str; N]` in a module kept an unmangled `N` and
                // nothing downstream could resolve the length.
                TypeKind::Array { elem, len } => {
                    v.visit_type(elem);
                    if let Some(l) = len {
                        v.visit_expr(l);
                    }
                }
                TypeKind::Tuple(tys) => {
                    for ty in tys {
                        v.visit_type(ty);
                    }
                }
                TypeKind::Dyn(p) => v.visit_path(p),
                TypeKind::Fn { params, ret } => {
                    for p in params {
                        v.visit_type(p);
                    }
                    v.visit_type(ret);
                }
                TypeKind::Region(_, inner) => v.visit_type(inner),
                TypeKind::Infer | TypeKind::Error => {}
            }
        }

        pub fn walk_path<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, p: &$($lt)? $($mutbl)? Path) {
            for seg in &$($mutbl)? p.segments {
                for a in &$($mutbl)? seg.args {
                    v.visit_type(a);
                }
            }
        }

        /// EVERY subexpression of EVERY [`ExprKind`], with NO catch-all.
        ///
        /// Adding a variant to `ExprKind` breaks the build here and nowhere else,
        /// and every pass that recurses through this picks the new form up.
        pub fn walk_expr<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, e: &$($lt)? $($mutbl)? Expr) {
            match &$($mutbl)? e.kind {
                ExprKind::Int(..)
                | ExprKind::Float(..)
                | ExprKind::Str(_)
                | ExprKind::Char(_)
                | ExprKind::Bool(_)
                | ExprKind::SelfExpr
                | ExprKind::Dot(_)
                | ExprKind::Continue
                | ExprKind::Error => {}
                ExprKind::Path(p) => v.visit_path(p),
                ExprKind::Unary(_, x) | ExprKind::Paren(x) | ExprKind::Try(x) => v.visit_expr(x),
                ExprKind::Region { value, .. } => v.visit_expr(value),
                ExprKind::Binary(_, a, b) | ExprKind::Assign(_, a, b) => {
                    v.visit_expr(a);
                    v.visit_expr(b);
                }
                ExprKind::Cast(x, t) => {
                    v.visit_expr(x);
                    v.visit_type(t);
                }
                ExprKind::Call {
                    callee,
                    type_args,
                    args,
                } => {
                    v.visit_expr(callee);
                    for t in type_args {
                        v.visit_type(t);
                    }
                    for a in args {
                        walk_arg(v, a);
                    }
                }
                ExprKind::Index { base, index } => {
                    v.visit_expr(base);
                    v.visit_expr(index);
                }
                ExprKind::Field { base, .. } => v.visit_expr(base),
                ExprKind::Range { start, end, .. } => {
                    if let Some(s) = start {
                        v.visit_expr(s);
                    }
                    if let Some(en) = end {
                        v.visit_expr(en);
                    }
                }
                ExprKind::Pipe { value, func } => {
                    v.visit_expr(value);
                    v.visit_expr(func);
                }
                ExprKind::Struct { path, fields, base } => {
                    v.visit_path(path);
                    for f in fields {
                        walk_field_init(v, f);
                    }
                    if let Some(b) = base {
                        v.visit_expr(b);
                    }
                }
                ExprKind::Array(xs) | ExprKind::Tuple(xs) => {
                    for x in xs {
                        v.visit_expr(x);
                    }
                }
                ExprKind::ArrayRepeat { value, count } => {
                    v.visit_expr(value);
                    v.visit_expr(count);
                }
                ExprKind::If(ifx) => v.visit_if(ifx),
                ExprKind::Match { scrutinee, arms } => {
                    v.visit_expr(scrutinee);
                    for arm in arms {
                        v.visit_arm(arm);
                    }
                }
                ExprKind::For { pat, iter, body } => {
                    v.visit_pat(pat);
                    v.visit_expr(iter);
                    v.visit_block(body);
                }
                ExprKind::While { cond, body } => {
                    v.visit_expr(cond);
                    v.visit_block(body);
                }
                ExprKind::Loop(b) | ExprKind::Block(b) | ExprKind::Unsafe(b) => v.visit_block(b),
                ExprKind::Arena { body, .. } => v.visit_block(body),
                ExprKind::Closure { params, body } => {
                    for p in params {
                        walk_param(v, p);
                    }
                    v.visit_expr(body);
                }
                ExprKind::Query(q) => v.visit_query(q),
                // DEAD FORMS, kept only until the enum variants go: nothing in
                // the tree constructs them - `spawn(..)` / `despawn(..)` parse as
                // a Call to the path of that name.
                ExprKind::Spawn(args) => {
                    for a in args {
                        walk_arg(v, a);
                    }
                }
                ExprKind::Despawn(x) => v.visit_expr(x),
                ExprKind::Return(o) | ExprKind::Break(o) => {
                    if let Some(x) = o {
                        v.visit_expr(x);
                    }
                }
            }
        }

        pub fn walk_arg<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, a: &$($lt)? $($mutbl)? Arg) {
            v.visit_expr(&$($mutbl)? a.value);
        }

        pub fn walk_field_init<$($lt,)? V: $Tr$(<$lt>)? + ?Sized>(v: &mut V, f: &$($lt)? $($mutbl)? FieldInit) {
            // A shorthand initialiser (`Foo { x }`) has NO expression of its own -
            // the value is the local named by the field, and a pass that cares
            // about that reads `f.name` itself.
            if let Some(e) = &$($mutbl)? f.value {
                v.visit_expr(e);
            }
        }
    };
}

/// A read-only pass over the AST.
///
/// Override the nodes you act on and call the matching `walk_*` for the
/// recursion; every method's default does exactly that, so an empty impl is a
/// complete traversal that does nothing.
pub trait Visitor<'ast> {
    fn visit_module(&mut self, m: &'ast Module) {
        walk_module(self, m)
    }
    fn visit_item(&mut self, i: &'ast Item) {
        walk_item(self, i)
    }
    fn visit_fn(&mut self, f: &'ast FnDecl) {
        walk_fn(self, f)
    }
    fn visit_system(&mut self, s: &'ast SystemDecl) {
        walk_system(self, s)
    }
    fn visit_block(&mut self, b: &'ast Block) {
        walk_block(self, b)
    }
    fn visit_stmt(&mut self, s: &'ast Stmt) {
        walk_stmt(self, s)
    }
    fn visit_expr(&mut self, e: &'ast Expr) {
        walk_expr(self, e)
    }
    fn visit_arm(&mut self, a: &'ast MatchArm) {
        walk_arm(self, a)
    }
    fn visit_if(&mut self, i: &'ast IfExpr) {
        walk_if(self, i)
    }
    fn visit_query(&mut self, q: &'ast QueryExpr) {
        walk_query(self, q)
    }
    fn visit_pat(&mut self, p: &'ast Pat) {
        walk_pat(self, p)
    }
    fn visit_type(&mut self, t: &'ast Type) {
        walk_type(self, t)
    }
    fn visit_path(&mut self, p: &'ast Path) {
        walk_path(self, p)
    }
}

define_walkers!(Visitor, 'ast,);

/// The same traversal over `&mut` nodes, for the passes that REWRITE the tree
/// (module flattening, monomorphisation).
///
/// Generated from the same macro as [`Visitor`]'s walkers, so the two cannot
/// drift.
pub mod mut_visit {
    use super::*;

    pub trait VisitorMut {
        fn visit_module(&mut self, m: &mut Module) {
            walk_module(self, m)
        }
        fn visit_item(&mut self, i: &mut Item) {
            walk_item(self, i)
        }
        fn visit_fn(&mut self, f: &mut FnDecl) {
            walk_fn(self, f)
        }
        fn visit_system(&mut self, s: &mut SystemDecl) {
            walk_system(self, s)
        }
        fn visit_block(&mut self, b: &mut Block) {
            walk_block(self, b)
        }
        fn visit_stmt(&mut self, s: &mut Stmt) {
            walk_stmt(self, s)
        }
        fn visit_expr(&mut self, e: &mut Expr) {
            walk_expr(self, e)
        }
        fn visit_arm(&mut self, a: &mut MatchArm) {
            walk_arm(self, a)
        }
        fn visit_if(&mut self, i: &mut IfExpr) {
            walk_if(self, i)
        }
        fn visit_query(&mut self, q: &mut QueryExpr) {
            walk_query(self, q)
        }
        fn visit_pat(&mut self, p: &mut Pat) {
            walk_pat(self, p)
        }
        fn visit_type(&mut self, t: &mut Type) {
            walk_type(self, t)
        }
        fn visit_path(&mut self, p: &mut Path) {
            walk_path(self, p)
        }
    }

    define_walkers!(VisitorMut,, mut);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Ident, RegionKind, Span};

    fn int(n: u128) -> Expr {
        Expr {
            kind: ExprKind::Int(n, None),
            span: Span::DUMMY,
        }
    }
    fn bx(n: u128) -> Box<Expr> {
        Box::new(int(n))
    }
    fn blk(tail: Option<u128>) -> Block {
        Block {
            stmts: Vec::new(),
            tail: tail.map(bx),
            span: Span::DUMMY,
        }
    }
    fn wrap(kind: ExprKind) -> Expr {
        Expr {
            kind,
            span: Span::DUMMY,
        }
    }
    fn ident(n: &str) -> Ident {
        Ident {
            name: n.to_string(),
            span: Span::DUMMY,
        }
    }
    fn wild_arm(guard: Option<u128>, body: u128) -> MatchArm {
        MatchArm {
            pat: Pat {
                kind: PatKind::Wild,
                span: Span::DUMMY,
            },
            guard: guard.map(int),
            body: int(body),
        }
    }

    fn forwarded(e: &Expr) -> Vec<u128> {
        forwarded_values(e)
            .map(|f| match &f.kind {
                ExprKind::Int(n, _) => *n,
                other => panic!("unexpected forwarded expr {other:?}"),
            })
            .collect()
    }

    /// Every form that merely hands a value onward must be named, or a shape
    /// matcher is switched off by a wrapper: `(net_sim(|| s))` was accepted while
    /// `net_sim(|| s)` was refused, on one pair of parentheses.
    #[test]
    fn forwarded_values_names_every_forwarding_form() {
        assert_eq!(forwarded(&wrap(ExprKind::Paren(bx(1)))), vec![1]);
        assert_eq!(forwarded(&wrap(ExprKind::Try(bx(2)))), vec![2]);
        assert_eq!(
            forwarded(&wrap(ExprKind::Region {
                region: RegionKind::Perm,
                value: bx(3),
            })),
            vec![3]
        );
        assert_eq!(forwarded(&wrap(ExprKind::Block(blk(Some(4))))), vec![4]);
        assert_eq!(forwarded(&wrap(ExprKind::Unsafe(blk(Some(5))))), vec![5]);
        assert_eq!(
            forwarded(&wrap(ExprKind::Arena {
                name: ident("t"),
                parent: RegionKind::Frame,
                body: blk(Some(6)),
            })),
            vec![6]
        );
        // BOTH branches of an `if`, and EVERY arm of a `match`: either can be the
        // value that escapes, so seeing only the first proves nothing.
        assert_eq!(
            forwarded(&wrap(ExprKind::If(IfExpr {
                cond: bx(0),
                then_branch: blk(Some(7)),
                else_branch: Some(bx(8)),
            }))),
            vec![7, 8]
        );
        assert_eq!(
            forwarded(&wrap(ExprKind::Match {
                scrutinee: bx(0),
                arms: vec![wild_arm(None, 9), wild_arm(None, 10)],
            })),
            vec![9, 10]
        );
        // A tail-less block forwards nothing, and neither does anything that
        // BUILDS a value rather than passing one on.
        assert!(forwarded(&wrap(ExprKind::Block(blk(None)))).is_empty());
        assert!(forwarded(&wrap(ExprKind::Array(vec![int(1)]))).is_empty());
        assert!(forwarded(&wrap(ExprKind::Tuple(vec![int(1)]))).is_empty());
        assert!(forwarded(&int(1)).is_empty());
    }

    struct Ints(Vec<u128>);
    impl<'a> Visitor<'a> for Ints {
        fn visit_expr(&mut self, e: &'a Expr) {
            if let ExprKind::Int(n, _) = &e.kind {
                self.0.push(*n);
            }
            walk_expr(self, e);
        }
    }

    fn visited(e: &Expr) -> Vec<u128> {
        let mut v = Ints(Vec::new());
        v.visit_expr(e);
        v.0
    }

    /// The two subexpressions every hand-written walker in this tree dropped.
    ///
    /// A `match` guard RUNS and a `where` filter RUNS, so a name, a move, a
    /// region violation or a capturing closure written in one must be seen.
    #[test]
    fn walk_expr_visits_match_guards_and_query_filters() {
        let m = wrap(ExprKind::Match {
            scrutinee: bx(1),
            arms: vec![wild_arm(Some(2), 3)],
        });
        assert_eq!(visited(&m), vec![1, 2, 3], "a match guard was not visited");

        let q = wrap(ExprKind::Query(QueryExpr {
            terms: Vec::new(),
            filter: Some(bx(4)),
            key: None,
        }));
        assert_eq!(visited(&q), vec![4], "a `where` filter was not visited");

        // AND THE KEY. `of who` is read before the loop opens rather than per
        // row, but it is still an expression that runs, and an expression the
        // walker cannot see is one nothing can check or resolve.
        let k = wrap(ExprKind::Query(QueryExpr {
            terms: Vec::new(),
            filter: None,
            key: Some(bx(6)),
        }));
        assert_eq!(visited(&k), vec![6], "an `of` key was not visited");

        // An array length is an expression hiding inside a type.
        let c = wrap(ExprKind::Cast(
            bx(5),
            Type {
                kind: TypeKind::Array {
                    elem: Box::new(Type {
                        kind: TypeKind::Infer,
                        span: Span::DUMMY,
                    }),
                    len: Some(bx(6)),
                },
                span: Span::DUMMY,
            },
        ));
        assert_eq!(visited(&c), vec![5, 6], "an array length was not visited");
    }

    /// The `&mut` mirror walks the SAME nodes - it is generated from the same
    /// macro, and this proves the expansion really happened for both.
    #[test]
    fn mut_visit_reaches_the_same_hidden_nodes() {
        struct Bump;
        impl mut_visit::VisitorMut for Bump {
            fn visit_expr(&mut self, e: &mut Expr) {
                if let ExprKind::Int(n, _) = &mut e.kind {
                    *n += 100;
                }
                mut_visit::walk_expr(self, e);
            }
        }
        let mut m = wrap(ExprKind::Match {
            scrutinee: bx(1),
            arms: vec![wild_arm(Some(2), 3)],
        });
        mut_visit::VisitorMut::visit_expr(&mut Bump, &mut m);
        assert_eq!(visited(&m), vec![101, 102, 103]);
    }
}
