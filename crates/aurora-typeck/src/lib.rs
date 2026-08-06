//! Bidirectional type checker (grammar spec §7), driving the unification engine
//! in `aurora-types`.
//!
//! ## Leniency strategy (the prelude problem)
//!
//! Without a full stdlib we cannot know the type of `texture(...)`, `App.new`,
//! or a field like `t.pos`. So unresolved external names, method/field accesses,
//! and unknown calls evaluate to [`Ty::Error`], which unifies with anything. The
//! effect: we never false-positive on builtins we haven't modelled, yet we still
//! catch real mismatches between *known* types — `let x: bool = 1`, a function
//! returning the wrong type, mismatched `if` branches, `i32 + f32`, and so on.
//!
//! Leniency about a *type* is not leniency about a *name*, though. A direct call
//! to a plain name that resolves to nothing is a hard error (`E0313`): see
//! [`Typeck::report_unknown_callee`] for the exact set of callees that are
//! legitimately not top-level `fn` items.
//!
//! Vector/matrix algebra (`Vec3 * f32`, `Mat4 * Vec4`) is intentionally treated
//! permissively rather than strictly unified, matching the overloaded operators
//! in spec §7.5.
//!
//! **Place in the graph.** Sits on `ast`, `types`, `parser`, `span`, `diag`; the last front-end stage before codegen.
//!
//! **Never.** Never lowers or emits code, and never mutates the AST it checks.

mod convert;

use std::collections::HashMap;

use aurora_ast::{
    AssocItem, BinOp, Block, Expr, ExprKind, ItemKind, Module, Param, Pat, PatKind, QTerm,
    QueryExpr, Stmt, UnOp,
};
use aurora_diag::Diagnostic;
use aurora_span::Span;
use aurora_types::{InferCtx, Ty};

/// Type-check a module, returning diagnostics.
pub fn check_types(module: &Module) -> Vec<Diagnostic> {
    convert::set_const_lens(module);
    let mut tc = Typeck::new();
    tc.collect(module);
    tc.run(module);
    tc.diags
}

struct Typeck {
    cx: InferCtx,
    diags: Vec<Diagnostic>,
    scopes: Vec<HashMap<String, Ty>>,
    /// Local struct/component fields: name -> [(field, type)].
    structs: HashMap<String, Vec<(String, Ty)>>,
    /// Per struct, the fields that have no default (must be given in a literal).
    struct_required: HashMap<String, Vec<String>>,
    /// Top-level function signatures.
    fns: HashMap<String, Ty>,
    /// Generic type-parameter names per function (for call-site instantiation).
    fn_generics: HashMap<String, Vec<String>>,
    /// Generic type-parameter names per struct (fields of these types accept any
    /// value — generic structs are monomorphized later, in codegen).
    struct_generics: HashMap<String, std::collections::HashSet<String>>,
    /// `(type, trait)` pairs from `impl Trait for Type` — the implemented traits.
    trait_impls: std::collections::HashSet<(String, String)>,
    /// Per generic function: `(param, trait)` bounds to enforce at call sites.
    fn_bounds: HashMap<String, Vec<(String, String)>>,
    /// User-defined type names (structs/components/enums) — shadow builtins.
    user_types: std::collections::HashSet<String>,
    /// The type parameters legal in the item being checked right now.
    ///
    /// Generics are recorded per-fn and per-struct for call-site substitution,
    /// but nothing knew which ones were in scope at a given type annotation -
    /// which is exactly what "is this name a real type" needs to ask.
    scope_generics: std::collections::HashSet<String>,
    /// Unknown type names already reported, so one typo in a shared signature
    /// is one error and not one per position it reaches.
    reported_types: std::collections::HashSet<(String, u32)>,
    /// Top-level `const` names, so a bare use of one is not mistaken for an
    /// undefined value.
    consts: std::collections::HashSet<String>,
    /// Names brought into scope by `use`. We cannot see the other module, so a
    /// call to one of these is not judged.
    imported: std::collections::HashSet<String>,
    /// Are we inside a `@vertex`/`@fragment`/`@compute` body? Shader stages name
    /// GPU intrinsics and bound globals that have no CPU declaration, so callee
    /// resolution is off inside them.
    in_shader: bool,
    /// Parameters of the function being checked, so a local that shadows one with a
    /// DIFFERENT type can be warned about.
    cur_params: HashMap<String, Ty>,
    /// Depth of "do not judge bare names here" nesting. Raised while inferring the
    /// BASE of a field/method access, whose head may be a type or module the checker
    /// cannot see (`App.new(..)`) - the same leniency the crate docs describe for
    /// unresolved method and field access.
    lenient_names: i64,
    /// The declared return type of the function currently being checked, if it
    /// was written explicitly — used to check `return expr` against it.
    cur_ret: Option<Ty>,
}

impl Typeck {
    fn new() -> Typeck {
        Typeck {
            cx: InferCtx::new(),
            diags: Vec::new(),
            scopes: vec![HashMap::new()],
            structs: HashMap::new(),
            struct_required: HashMap::new(),
            fns: HashMap::new(),
            fn_generics: HashMap::new(),
            struct_generics: HashMap::new(),
            trait_impls: std::collections::HashSet::new(),
            fn_bounds: HashMap::new(),
            user_types: std::collections::HashSet::new(),
            scope_generics: std::collections::HashSet::new(),
            reported_types: std::collections::HashSet::new(),
            consts: std::collections::HashSet::new(),
            imported: std::collections::HashSet::new(),
            in_shader: false,
            cur_params: HashMap::new(),
            lenient_names: 0,
            cur_ret: None,
        }
    }

    // --- collection pass -----------------------------------------------------

    fn collect(&mut self, module: &Module) {
        // User-defined type names first (they shadow builtins in conversions).
        for item in &module.items {
            match &item.kind {
                ItemKind::Struct(s) | ItemKind::Component(s) => {
                    self.user_types.insert(s.name.name.clone());
                }
                ItemKind::Enum(e) => {
                    self.user_types.insert(e.name.name.clone());
                }
                ItemKind::Const(c) => {
                    self.consts.insert(c.name.name.clone());
                }
                _ => {}
            }
        }
        for item in &module.items {
            // A shader stage's SIGNATURE is converted here, not in `run` - so
            // setting `in_shader` only there left the guard covering the body
            // and not the `fn vs(in: VertexIn) -> VertexOut` above it, and a
            // vertex stage reported both of its own types as undefined.
            self.in_shader = aurora_ast::is_shader_stage(&item.attrs);
            match &item.kind {
                ItemKind::Struct(s) | ItemKind::Component(s) => {
                    let prev = self.enter_generics(s.generics.iter().map(|g| g.name.name.clone()));
                    if let aurora_ast::StructBody::Named(fields) = &s.body {
                        let fs = fields
                            .iter()
                            .map(|f| (f.name.name.clone(), self.to_ty(&f.ty)))
                            .collect();
                        self.structs.insert(s.name.name.clone(), fs);
                        if !s.generics.is_empty() {
                            self.struct_generics.insert(
                                s.name.name.clone(),
                                s.generics.iter().map(|g| g.name.name.clone()).collect(),
                            );
                        }
                        let required = fields
                            .iter()
                            .filter(|f| f.default.is_none())
                            .map(|f| f.name.name.clone())
                            .collect();
                        self.struct_required.insert(s.name.name.clone(), required);
                    }
                    self.scope_generics = prev;
                }
                ItemKind::Fn(f) => {
                    let ty = self.fn_type(f);
                    self.fns.insert(f.name.name.clone(), ty);
                    let gens = f.generics.iter().map(|g| g.name.name.clone()).collect();
                    self.fn_generics.insert(f.name.name.clone(), gens);
                    // Record each generic param's trait bounds for call-site checks.
                    let bounds: Vec<(String, String)> = f
                        .generics
                        .iter()
                        .flat_map(|g| {
                            g.bounds.iter().filter_map(move |b| {
                                b.segments
                                    .last()
                                    .map(|s| (g.name.name.clone(), s.ident.name.clone()))
                            })
                        })
                        .collect();
                    if !bounds.is_empty() {
                        self.fn_bounds.insert(f.name.name.clone(), bounds);
                    }
                }
                ItemKind::Impl(i) => {
                    // `impl Trait for Type` registers that Type implements Trait.
                    if let (Some(tr), Some(ty)) = (&i.trait_, type_head_name(&i.self_ty)) {
                        if let Some(tname) = tr.segments.last() {
                            self.trait_impls.insert((ty, tname.ident.name.clone()));
                        }
                    }
                }
                // `use` brings in names whose definitions we cannot see, so they
                // are not judged as unknown callees.
                ItemKind::Use(u) => match &u.kind {
                    aurora_ast::UseKind::Single(alias) => {
                        let name = alias
                            .as_ref()
                            .map(|a| a.name.clone())
                            .or_else(|| u.path.segments.last().map(|s| s.ident.name.clone()));
                        if let Some(n) = name {
                            self.imported.insert(n);
                        }
                    }
                    aurora_ast::UseKind::Group(names) => {
                        for n in names {
                            self.imported.insert(n.name.clone());
                        }
                    }
                },
                _ => {}
            }
        }
        self.in_shader = false;
    }

    /// Convert a type annotation AND report it if it names nothing.
    ///
    /// The single door. Every one of the eleven positions that used to call
    /// `convert::type_to_ty` directly goes through here, so an undefined type
    /// cannot slip in via a position somebody forgot - and a new position added
    /// later gets the check by construction rather than by remembering.
    fn to_ty(&mut self, t: &aurora_ast::Type) -> Ty {
        let mut unknown = Vec::new();
        let ty = {
            let mut scope = convert::TyScope {
                user: &self.user_types,
                generics: &self.scope_generics,
                unknown: &mut unknown,
            };
            convert::type_to_ty(t, &mut self.cx, &mut scope)
        };
        for (name, span) in unknown {
            self.report_unknown_type(&name, span);
        }
        ty
    }

    /// Report a type annotation that names nothing.
    ///
    /// Same escape hatches as the other `report_unknown_*`: shader bodies name
    /// GPU types with no CPU declaration, `lenient_names` covers the places
    /// where a name is deliberately not resolvable yet, and an `use`d import is
    /// a name this module was given rather than one it declares.
    fn report_unknown_type(&mut self, name: &str, span: Span) {
        if self.lenient_names > 0
            || self.in_shader
            || self.imported.contains(name)
            || self.user_types.contains(name)
            || self.scope_generics.contains(name)
        {
            return;
        }
        if !self.reported_types.insert((name.to_string(), span.lo)) {
            return;
        }
        self.diags.push(
            Diagnostic::error(format!("unknown type `{name}`"))
                .with_code("E0315")
                .primary(
                    span,
                    "no struct, component, enum, or builtin with this name",
                ),
        );
    }

    fn fn_type(&mut self, f: &aurora_ast::FnDecl) -> Ty {
        let prev = self.enter_generics(f.generics.iter().map(|g| g.name.name.clone()));
        let params = f
            .params
            .iter()
            .filter_map(|p| match p {
                Param::Normal { ty, .. } => Some(self.to_ty(ty)),
                Param::SelfParam { .. } => None,
            })
            .collect();
        let ret = f.ret.as_ref().map(|t| self.to_ty(t)).unwrap_or(Ty::Unit);
        self.scope_generics = prev;
        Ty::Fn(params, Box::new(ret))
    }

    /// Make `names` the type parameters in scope, and hand back what was there.
    ///
    /// Returned rather than pushed onto a stack because every caller is a single
    /// function that restores it before returning, and a stack would be a second
    /// thing to keep balanced.
    /// ADDITIVE. `impl<T> List<T> { fn push(self, x: T) }` needs T from the impl
    /// and any the method declares of its own, so entering extends rather than
    /// replaces - a method that replaced the set reported the impl's own
    /// parameter as an unknown type, which is the first thing this found.
    fn enter_generics(
        &mut self,
        names: impl Iterator<Item = String>,
    ) -> std::collections::HashSet<String> {
        let prev = self.scope_generics.clone();
        self.scope_generics.extend(names);
        prev
    }

    // --- driver --------------------------------------------------------------

    fn run(&mut self, module: &Module) {
        for item in &module.items {
            // A shader stage is GPU code lowered to WGSL, so its body may name
            // intrinsics and bound globals that have no CPU declaration.
            self.in_shader = aurora_ast::is_shader_stage(&item.attrs);
            match &item.kind {
                ItemKind::Fn(f) => self.check_fn(f),
                ItemKind::System(s) => self.check_system(&s.body, &s.params),
                ItemKind::Const(c) => {
                    let value_ty = self.infer(&c.value);
                    if let Some(ann) = &c.ty {
                        let ann_ty = self.to_ty(ann);
                        self.expect(c.value.span, &ann_ty, &value_ty, "constant");
                    }
                }
                ItemKind::Impl(i) => {
                    let prev = self.enter_generics(i.generics.iter().map(|g| g.name.name.clone()));
                    for it in &i.items {
                        if let AssocItem::Fn(f) = it {
                            self.check_fn(f);
                        }
                    }
                    self.scope_generics = prev;
                }
                _ => {}
            }
        }
        self.in_shader = false;
    }

    fn check_fn(&mut self, f: &aurora_ast::FnDecl) {
        let Some(body) = &f.body else { return };
        let prev_generics = self.enter_generics(f.generics.iter().map(|g| g.name.name.clone()));
        self.push();
        self.cur_params.clear();
        for p in &f.params {
            match p {
                Param::Normal { name, ty, .. } => {
                    let t = self.to_ty(ty);
                    self.cur_params.insert(name.name.clone(), t.clone());
                    self.bind(&name.name, t);
                }
                Param::SelfParam { .. } => self.bind("self", Ty::Named("Self".into())),
            }
        }
        // Make the declared return type available to `return expr` checks.
        let declared_ret = f.ret.as_ref().map(|ret| self.to_ty(ret));
        let prev_ret = self.cur_ret.take();
        self.cur_ret = declared_ret.clone();
        let body_ty = self.check_block_no_scope(body);
        // Only enforce the return type when it was written explicitly.
        if let Some(ret_ty) = &declared_ret {
            let span = body.tail.as_ref().map(|e| e.span).unwrap_or(body.span);
            self.expect(span, ret_ty, &body_ty, "function return value");
        }
        self.cur_ret = prev_ret;
        self.pop();
        self.scope_generics = prev_generics;
    }

    fn check_system(&mut self, body: &Block, params: &[aurora_ast::SysParam]) {
        self.push();
        for p in params {
            let t = self.to_ty(&p.ty);
            self.bind(&p.name.name, t);
        }
        self.check_block_no_scope(body);
        self.pop();
    }

    // --- scopes --------------------------------------------------------------

    fn push(&mut self) {
        self.scopes.push(HashMap::new());
    }
    fn pop(&mut self) {
        self.scopes.pop();
    }
    fn bind(&mut self, name: &str, ty: Ty) {
        self.scopes.last_mut().unwrap().insert(name.to_string(), ty);
    }
    fn lookup(&self, name: &str) -> Option<Ty> {
        self.scopes.iter().rev().find_map(|s| s.get(name).cloned())
    }

    // --- diagnostics ---------------------------------------------------------

    fn expect(&mut self, span: Span, expected: &Ty, actual: &Ty, ctx: &str) {
        if let Err(e) = self.cx.unify(expected, actual) {
            self.diags.push(
                Diagnostic::error(format!("type mismatch in {ctx}: {}", e.message))
                    .with_code("E0300")
                    .primary(
                        span,
                        format!("expected `{}`, found `{}`", e.expected, e.found),
                    ),
            );
        }
    }

    // --- blocks & statements -------------------------------------------------

    fn check_block(&mut self, block: &Block) -> Ty {
        self.push();
        let t = self.check_block_no_scope(block);
        self.pop();
        t
    }

    fn check_block_no_scope(&mut self, block: &Block) -> Ty {
        for stmt in &block.stmts {
            match stmt {
                Stmt::Let(l) => self.check_let(l),
                Stmt::Defer(e) | Stmt::Expr(e) => {
                    self.infer(e);
                }
            }
        }
        match &block.tail {
            Some(e) => self.infer(e),
            None => Ty::Unit,
        }
    }

    fn check_let(&mut self, l: &aurora_ast::LetStmt) {
        let declared = l.ty.as_ref().map(|t| self.to_ty(t));
        let init_ty = l.init.as_ref().map(|e| (e.span, self.infer(e)));

        let bind_ty = match (&declared, &init_ty) {
            (Some(d), Some((span, i))) => {
                self.expect(*span, d, i, "let binding");
                d.clone()
            }
            (Some(d), None) => d.clone(),
            (None, Some((_, i))) => i.clone(),
            (None, None) => self.cx.fresh(),
        };
        self.warn_shadowed_param(&l.pat, &bind_ty);
        self.bind_pat(&l.pat, &bind_ty);
    }

    /// Warn when a local shadows a PARAMETER of a different type.
    ///
    /// Shadowing is legal and often deliberate, so this is a warning and only fires
    /// when the types genuinely differ - which is the case that silently breaks
    /// things. A `let m = h.model[i]` (an `i64`) inside a function taking
    /// `m: Warren` made every later `m` the handle, so the struct pointer a callee
    /// expected arrived as an integer and the program segfaulted with nothing in
    /// the way of a diagnostic.
    fn warn_shadowed_param(&mut self, pat: &Pat, bind_ty: &Ty) {
        let PatKind::Binding { name, sub: None } = &pat.kind else {
            return;
        };
        let Some(param_ty) = self.cur_params.get(&name.name).cloned() else {
            return;
        };
        let a = self.cx.resolve_deep(&param_ty);
        let b = self.cx.resolve_deep(bind_ty);
        // Only complain when both types are actually known and disagree.
        if is_unknown(&a) || is_unknown(&b) || a == b {
            return;
        }
        self.diags.push(
            Diagnostic::warning(format!(
                "local `{}` shadows the parameter `{}` and has a different type",
                name.name, name.name
            ))
            .with_code("W0101")
            .primary(pat.span, "this shadows a parameter of another type"),
        );
    }

    // --- expression inference ------------------------------------------------

    fn infer(&mut self, e: &Expr) -> Ty {
        match &e.kind {
            ExprKind::Int(_, suffix) => suffix.map(Ty::Int).unwrap_or(Ty::IntLit),
            ExprKind::Float(_, suffix) => suffix.map(Ty::Float).unwrap_or(Ty::FloatLit),
            ExprKind::Bool(_) => Ty::Bool,
            ExprKind::Char(_) => Ty::Char,
            ExprKind::Str(_) => Ty::Str,
            ExprKind::SelfExpr => self.lookup("self").unwrap_or(Ty::Error),
            ExprKind::Path(p) => {
                if p.is_single() {
                    let name = &p.segments[0].ident.name;
                    match self.lookup(name) {
                        Some(t) => t,
                        None => {
                            self.report_unknown_value(name, p.span);
                            Ty::Error
                        }
                    }
                } else {
                    self.report_unknown_qualified_value(p);
                    Ty::Error
                }
            }
            ExprKind::Dot(_) => Ty::Error,
            ExprKind::Paren(inner) => self.infer(inner),
            ExprKind::Unary(op, inner) => self.infer_unary(*op, inner),
            ExprKind::Binary(op, a, b) => self.infer_binary(*op, a, b, e.span),
            ExprKind::Assign(_, lhs, rhs) => {
                let lt = self.infer(lhs);
                let rt = self.infer(rhs);
                // Lenient: only flag when both sides are known and incompatible.
                if !is_unknown(&self.cx.resolve_deep(&lt))
                    && !is_unknown(&self.cx.resolve_deep(&rt))
                {
                    self.expect(rhs.span, &lt, &rt, "assignment");
                }
                Ty::Unit
            }
            ExprKind::Cast(inner, ty) => {
                self.infer(inner);
                self.to_ty(ty)
            }
            ExprKind::Call { callee, args, .. } => self.infer_call(callee, args),
            ExprKind::Index { base, index } => {
                self.infer(base);
                self.infer(index);
                self.cx.fresh()
            }
            ExprKind::Field { base, field } => {
                // The head of a dotted access may be a type or module with no CPU
                // declaration, so a bare name here is not judged.
                self.lenient_names += 1;
                let base_ty = self.infer(base);
                self.lenient_names -= 1;
                // Tuple access (`.0`) is a different lookup and is left alone.
                match field {
                    aurora_ast::FieldAccess::Named(id) => self.infer_field(&base_ty, id, e.span),
                    aurora_ast::FieldAccess::Index(_) => Ty::Error,
                }
            }
            ExprKind::Range { start, end, .. } => {
                if let Some(s) = start {
                    self.infer(s);
                }
                if let Some(en) = end {
                    self.infer(en);
                }
                Ty::Error
            }
            ExprKind::Pipe { value, func } => {
                self.infer(value);
                self.infer(func);
                Ty::Error
            }
            ExprKind::Struct { path, fields, base } => {
                self.infer_struct(path, fields, base.as_deref())
            }
            ExprKind::Array(items) => {
                let elem = self.cx.fresh();
                for it in items {
                    let t = self.infer(it);
                    self.expect(it.span, &elem, &t, "array element");
                }
                Ty::Array(
                    Box::new(self.cx.resolve_deep(&elem)),
                    Some(items.len() as u64),
                )
            }
            ExprKind::ArrayRepeat { value, count } => {
                self.infer(count);
                let e = self.infer(value);
                // A known repeat count gives a known array size, so `[0; 32]`
                // and `[0; N]` both match a `[i64; 32]` annotation.
                //
                // Same resolver as the TYPE position, deliberately: when only
                // this one understood literals, `let a: [i64; N] = [7; N]`
                // produced a sized annotation and an unsized value and failed to
                // unify against itself.
                let n = convert::array_len_of(&count.kind);
                Ty::Array(Box::new(self.cx.resolve_deep(&e)), n)
            }
            ExprKind::Tuple(items) => Ty::Tuple(items.iter().map(|it| self.infer(it)).collect()),
            ExprKind::If(ifx) => {
                self.check_cond(&ifx.cond);
                let then_ty = self.check_block(&ifx.then_branch);
                match &ifx.else_branch {
                    Some(else_e) => {
                        let else_ty = self.infer(else_e);
                        // Branches must agree only when both are known.
                        if !is_unknown(&self.cx.resolve_deep(&then_ty))
                            && !is_unknown(&self.cx.resolve_deep(&else_ty))
                        {
                            self.expect(else_e.span, &then_ty, &else_ty, "if branches");
                        }
                        then_ty
                    }
                    None => Ty::Unit,
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.infer(scrutinee);
                let mut result: Option<Ty> = None;
                for arm in arms {
                    self.push();
                    self.bind_pat(&arm.pat, &Ty::Error);
                    if let Some(g) = &arm.guard {
                        self.check_cond(g);
                    }
                    let body_ty = self.infer(&arm.body);
                    self.pop();
                    result = Some(body_ty);
                }
                result.unwrap_or(Ty::Unit)
            }
            ExprKind::For { pat, iter, body } => {
                let elem = self.iter_elem_ty(iter);
                self.push();
                self.bind_pat(pat, &elem);
                self.check_block_no_scope(body);
                self.pop();
                Ty::Unit
            }
            ExprKind::While { cond, body } => {
                self.check_cond(cond);
                self.check_block(body);
                Ty::Unit
            }
            ExprKind::Loop(b) | ExprKind::Unsafe(b) | ExprKind::Block(b) => self.check_block(b),
            // A lexical arena is a block that also names a region; its type is
            // the block's.
            ExprKind::Arena { body, .. } => self.check_block(body),
            ExprKind::Closure { params, body } => {
                self.push();
                let mut param_tys = Vec::new();
                for p in params {
                    if let Param::Normal { name, ty, .. } = p {
                        let t = self.to_ty(ty);
                        self.bind(&name.name, t.clone());
                        param_tys.push(t);
                    }
                }
                let ret = self.infer(body);
                self.pop();
                Ty::Fn(param_tys, Box::new(ret))
            }
            ExprKind::Query(_) => Ty::Named("Query".into()),
            ExprKind::Spawn(args) => {
                for a in args {
                    self.infer(&a.value);
                }
                Ty::Named("Entity".into())
            }
            ExprKind::Despawn(inner) => {
                self.infer(inner);
                Ty::Unit
            }
            ExprKind::Region { value, .. } => self.infer(value),
            ExprKind::Return(opt) => {
                let actual = opt.as_ref().map(|inner| (inner.span, self.infer(inner)));
                // Check the returned value against the function's declared return.
                if let (Some(ret_ty), Some((span, actual))) = (self.cur_ret.clone(), &actual) {
                    if !is_unknown(actual) {
                        self.expect(*span, &ret_ty, actual, "returned value");
                    }
                }
                // Diverging expressions: a fresh var unifies with any context.
                self.cx.fresh()
            }
            ExprKind::Break(opt) => {
                if let Some(inner) = opt {
                    self.infer(inner);
                }
                self.cx.fresh()
            }
            ExprKind::Continue => self.cx.fresh(),
            // `expr?` unwraps the success payload; its type is left to inference
            // (the enum is monomorphized in codegen). Infer the inner for checks.
            ExprKind::Try(inner) => {
                self.infer(inner);
                self.cx.fresh()
            }
            ExprKind::Error => Ty::Error,
        }
    }

    fn infer_unary(&mut self, op: UnOp, inner: &Expr) -> Ty {
        let t = self.infer(inner);
        match op {
            UnOp::Neg => t,
            UnOp::Not => {
                if !is_unknown(&self.cx.resolve_deep(&t)) {
                    self.expect(inner.span, &Ty::Bool, &t, "`not` operand");
                }
                Ty::Bool
            }
            UnOp::RefShared => Ty::reference(false, t),
            UnOp::RefMut => Ty::reference(true, t),
            UnOp::Own => Ty::Owned(Box::new(t)),
            UnOp::Deref => match self.cx.resolve_deep(&t) {
                Ty::Ref { inner, .. } | Ty::Owned(inner) | Ty::Rc(inner) => *inner,
                _ => Ty::Error,
            },
        }
    }

    fn infer_binary(&mut self, op: BinOp, a: &Expr, b: &Expr, _span: Span) -> Ty {
        let ta = self.infer(a);
        let tb = self.infer(b);
        let ra = self.cx.resolve_deep(&ta);
        let rb = self.cx.resolve_deep(&tb);
        match op {
            BinOp::And | BinOp::Or => {
                if !is_unknown(&ra) {
                    self.expect(a.span, &Ty::Bool, &ra, "logical operand");
                }
                if !is_unknown(&rb) {
                    self.expect(b.span, &Ty::Bool, &rb, "logical operand");
                }
                Ty::Bool
            }
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge => {
                if !is_unknown(&ra) && !is_unknown(&rb) && !is_vectorish(&ra) && !is_vectorish(&rb)
                {
                    self.expect(b.span, &ra, &rb, "comparison");
                }
                Ty::Bool
            }
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem => {
                self.arith(&ra, &rb, b.span)
            }
        }
    }

    /// Arithmetic result type. Scalar+scalar must match; anything involving a
    /// vector/matrix/quat/color is permitted (overloaded algebra, §7.5);
    /// unknowns propagate leniently.
    fn arith(&mut self, a: &Ty, b: &Ty, span: Span) -> Ty {
        if is_unknown(a) {
            return if is_unknown(b) {
                self.cx.fresh()
            } else {
                b.clone()
            };
        }
        if is_unknown(b) {
            return a.clone();
        }
        if is_vectorish(a) {
            return a.clone();
        }
        if is_vectorish(b) {
            return b.clone();
        }
        // Integer literals adapt to a concrete integer operand (and vice versa).
        if is_int_like(a) && is_int_like(b) {
            return if matches!(a, Ty::Int(_)) {
                a.clone()
            } else {
                b.clone()
            };
        }
        if is_float_like(a) && is_float_like(b) {
            return if matches!(a, Ty::Float(_)) {
                a.clone()
            } else {
                b.clone()
            };
        }
        // Both scalar/known: require equality.
        if a == b {
            a.clone()
        } else {
            self.expect(span, a, b, "arithmetic operands");
            Ty::Error
        }
    }

    fn check_cond(&mut self, cond: &Expr) {
        let t = self.infer(cond);
        let rt = self.cx.resolve_deep(&t);
        if !is_unknown(&rt) {
            self.expect(cond.span, &Ty::Bool, &rt, "condition");
        }
    }

    fn infer_call(&mut self, callee: &Expr, args: &[aurora_ast::Arg]) -> Ty {
        // A METHOD call, not a field read.
        //
        // `a.b(c)` is a Call whose callee is a Field, so judging that Field as a
        // struct member reports every method in the language as a missing field:
        // `v.scale(2.0)`, `r.intersects(other)`, `p.step(dt)`. The prelude's own
        // examples lit up the moment field checking was switched on, which is
        // what "widening it is how a checker starts rejecting correct programs"
        // looks like from the inside.
        //
        // Methods are not modelled yet, so the receiver is inferred leniently and
        // the result is unknown - exactly the behaviour a dotted callee has
        // always had.
        if let ExprKind::Field { base, .. } = &callee.kind {
            for a in args {
                self.infer(&a.value);
            }
            self.lenient_names += 1;
            self.infer(base);
            self.lenient_names -= 1;
            return Ty::Error;
        }
        let arg_tys: Vec<(Span, Ty)> = args
            .iter()
            .map(|a| (a.value.span, self.infer(&a.value)))
            .collect();

        // A BUILTIN's return type comes from the ABI table.
        //
        // Without this, every value derived from a builtin call was a fresh type
        // variable that unified with anything, so an entire class of type error
        // passed `check` and died in codegen with "invalid field access in JIT".
        // Measured: `let p = 1.0` followed by `takes(p)` where `takes` wants a
        // struct is correctly rejected, while `let p = cos(p.a)` followed by the
        // same call reports no errors and then fails the verifier. That breaks
        // the invariant ARCHITECTURE.md states - `check` compiles the same
        // program `run` and `build` do.
        //
        // RETURN TYPES ONLY, deliberately. Checking builtin ARGUMENTS is a
        // separate feature: `special` and `raster` rows do not model their call
        // shape (`arity()` answers `None` for them), and widening the checker
        // without that is how it starts rejecting correct programs - which is
        // the failure the method-call comment above already records.
        if let ExprKind::Path(p) = &callee.kind {
            if p.is_single() {
                let name = &p.segments[0].ident.name;
                if !self.fns.contains_key(name.as_str()) {
                    if let Some(b) = aurora_abi::lookup(name) {
                        if let Some(ret) = abi_ret_ty(b) {
                            return ret;
                        }
                    }
                }
            }
        }

        // Resolve the callee to ONE name in `self.fns`, whatever shape its path
        // has, and check the call against that signature. Everything else
        // (methods, builtins, closures in locals) is unknown for TYPING purposes,
        // but a plain name still has to resolve to something.
        //
        // The qualified half of this used to be missing, and it was not a small
        // hole. A call INTO a submodule is collapsed by the flattener to a single
        // segment (`prefix::sub::f`) and so was checked; a call OUT to a sibling
        // top-level module keeps two segments and was only checked for EXISTENCE.
        // In a program where every file is its own top-level module - which is
        // how the game on this compiler is written - that is nearly every call in
        // the codebase going unchecked for arity. `fightshot.aur` passed two
        // arguments to a four-parameter function and `aurorac check` reported no
        // errors; it failed at runtime, in a capture script nobody ran that week.
        //
        // The signature was always available: the existence check below already
        // joins the segments and finds it in `self.fns`. It simply never used it.
        if let ExprKind::Path(p) = &callee.kind {
            let resolved: Option<String> = if p.is_single() {
                let name = p.segments[0].ident.name.clone();
                if !self.fns.contains_key(&name) {
                    self.report_unknown_callee(&name, p.span);
                }
                Some(name)
            } else {
                self.report_unknown_qualified_callee(p);
                // Only when it genuinely names a function. An enum variant
                // (`Opt::Some`) or a trait path is not in `self.fns`, so it falls
                // through untouched; an associated function IS, and checking its
                // arity is right.
                let joined = p
                    .segments
                    .iter()
                    .map(|s| s.ident.name.as_str())
                    .collect::<Vec<_>>()
                    .join("::");
                if self.fns.contains_key(&joined) {
                    Some(joined)
                } else {
                    None
                }
            };
            if let Some(name) = resolved {
                let name = &name;
                if let Some(Ty::Fn(params, ret)) = self.fns.get(name).cloned() {
                    // Instantiate generic type parameters with fresh variables so
                    // each call is checked independently (e.g. `pair(1, true)`).
                    let generics = self.fn_generics.get(name).cloned().unwrap_or_default();
                    let subst: HashMap<String, Ty> = generics
                        .iter()
                        .map(|g| (g.clone(), self.cx.fresh()))
                        .collect();
                    let params: Vec<Ty> = params.iter().map(|p| subst_ty(p, &subst)).collect();
                    let ret = subst_ty(&ret, &subst);

                    if params.len() == arg_tys.len() {
                        for (param, (span, actual)) in params.iter().zip(&arg_tys) {
                            self.expect(*span, param, actual, "function argument");
                        }
                    } else {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "`{name}` expects {} argument(s), found {}",
                                params.len(),
                                arg_tys.len()
                            ))
                            .with_code("E0312")
                            .primary(p.span, "wrong number of arguments"),
                        );
                    }
                    // Enforce trait bounds: each bounded generic param's resolved
                    // concrete (named) type must `impl` the required trait.
                    if let Some(bounds) = self.fn_bounds.get(name).cloned() {
                        let call_span = p.span;
                        for (param, trait_name) in bounds {
                            if let Some(tv) = subst.get(&param) {
                                if let Ty::Named(ty) = self.cx.resolve_deep(tv) {
                                    if !self.trait_impls.contains(&(ty.clone(), trait_name.clone()))
                                    {
                                        self.diags.push(
                                            Diagnostic::error(format!(
                                                "`{ty}` does not implement trait `{trait_name}`"
                                            ))
                                            .with_code("E0320")
                                            .primary(call_span, "required by this call's bound"),
                                        );
                                    }
                                }
                            }
                        }
                    }
                    return ret;
                }
            }
        }
        self.infer(callee);
        Ty::Error
    }

    /// A direct call `name(...)` whose `name` is not a top-level function.
    ///
    /// Aurora resolves names leniently ON PURPOSE, so this must reject only what
    /// is genuinely unresolvable. Everything else that can legitimately sit in
    /// callee position without being a `fn` item is enumerated here:
    ///
    /// * a **runtime builtin** (`println`, `r3d_draw`, `net_host`, ...): several
    ///   hundred names the backend lowers to host calls, declared once in
    ///   `aurora-abi`'s table (re-exported as [`aurora_ast::is_builtin`]), from
    ///   which the backend generates its lowering, so the two cannot disagree;
    /// * an **`@extern` import**: bodiless, but still a `fn` item, so it is in
    ///   `self.fns` already and never reaches here;
    /// * a **local or parameter holding a closure** (`let f = |x| x + 1; f(2)`);
    /// * a **user-defined type** used as a constructor (`Pair(1, 2)`);
    /// * a name brought in by **`use`**, whose definition we cannot see;
    /// * anything inside a **shader stage**, which is GPU code.
    ///
    /// Multi-segment callees (`Enum::Variant(x)`, `mod::f()`) are not judged
    /// here: resolving those needs variant and associated-item tables this pass
    /// does not build. They are still caught by the backend, which now refuses
    /// to stub a function it could not compile.
    /// Report a call to `module::missing(..)` where `module` demonstrably exists.
    ///
    /// Module functions are flattened to `module::name`, so a call to one that does
    /// not exist used to reach the backend and fail there with a codegen message
    /// and no source location - or, before `run` learned to refuse stubs, compile
    /// to a function that silently did nothing.
    ///
    /// The guard is deliberately narrow: it fires only when at least one OTHER
    /// function is qualified with the same prefix. That means the prefix really is
    /// a module rather than an enum (`Opt::Some`), a type with associated
    /// functions, or a trait path - so a typo in a module call is caught while
    /// nothing else is at risk of a false error.
    fn report_unknown_qualified_callee(&mut self, p: &aurora_ast::Path) {
        if self.in_shader || p.segments.len() != 2 {
            return;
        }
        let prefix = &p.segments[0].ident.name;
        let name = &p.segments[1].ident.name;
        let joined = format!("{prefix}::{name}");
        if self.fns.contains_key(&joined)
            || self.imported.contains(&joined)
            || self.user_types.contains(prefix)
            || self.imported.contains(prefix)
            || aurora_ast::is_builtin(&joined)
        {
            return;
        }
        // Is `prefix` a module at all? Only complain if it has other functions.
        let prefix_dots = format!("{prefix}::");
        if !self.fns.keys().any(|k| k.starts_with(&prefix_dots)) {
            return;
        }
        self.diags.push(
            Diagnostic::error(format!("module `{prefix}` has no function `{name}`"))
                .with_code("E0313")
                .primary(p.span, "not a function in that module"),
        );
    }

    /// Report a qualified path used as a VALUE that names nothing.
    ///
    /// `mod::CONST` where the const does not exist reached the backend and failed
    /// there as "unsupported path expression in JIT" - no line, no column, and
    /// only if you ran it. `check` said the program was fine.
    ///
    /// That is precisely the shape a rename produces. Delete a const and the
    /// dangling reference is in some other file, one the author was never
    /// editing, so nothing prompts them to look - and the one thing that exists
    /// to answer "does this program compile" answered yes. It cost a real
    /// afternoon in the game built on this compiler.
    ///
    /// Narrow in exactly the way the callee guard is: it fires only when the
    /// prefix demonstrably IS a module, because something else is already
    /// qualified with it. An enum variant (`Opt::Some`), an associated const on
    /// a type, and a trait path are all excluded before that test is reached,
    /// so a false error would need a module that shares a name with a type.
    fn report_unknown_qualified_value(&mut self, p: &aurora_ast::Path) {
        if self.in_shader || self.lenient_names > 0 || p.segments.len() != 2 {
            return;
        }
        let prefix = &p.segments[0].ident.name;
        let name = &p.segments[1].ident.name;
        let joined = format!("{prefix}::{name}");
        if self.consts.contains(&joined)
            || self.fns.contains_key(&joined)
            || self.user_types.contains(&joined)
            || self.imported.contains(&joined)
            || self.user_types.contains(prefix)
            || self.imported.contains(prefix)
            || aurora_ast::is_builtin(&joined)
        {
            return;
        }
        // Is `prefix` a module at all? Only complain if something else lives in
        // it. Flattening has already mangled every module member to `mod::name`,
        // so this is the only evidence a module ever existed.
        let prefix_dots = format!("{prefix}::");
        let inhabited = self.fns.keys().any(|k| k.starts_with(&prefix_dots))
            || self.consts.iter().any(|k| k.starts_with(&prefix_dots))
            || self.user_types.iter().any(|k| k.starts_with(&prefix_dots));
        if !inhabited {
            return;
        }
        self.diags.push(
            Diagnostic::error(format!("module `{prefix}` has no value `{name}`"))
                .with_code("E0314")
                .primary(p.span, "not a const or function in that module"),
        );
    }

    /// Report a bare name that resolves to no value at all.
    ///
    /// An undefined variable used to pass `check` and fail in the backend as
    /// "unknown variable `x` in JIT" - no line, no column, and only if you ran it.
    /// A misspelled or out-of-order local is one of the easiest mistakes to make in
    /// a large program, so it belongs in the checker.
    ///
    /// Everything a bare name can legitimately be is excluded first: a local or
    /// parameter (checked by the caller), a top-level fn used as a value, a `const`,
    /// a type name, an `@extern` or `use`d import, and a builtin. Shader bodies are
    /// skipped, since their intrinsics are not CPU declarations.
    fn report_unknown_value(&mut self, name: &str, span: Span) {
        if self.lenient_names > 0
            || self.in_shader
            || self.fns.contains_key(name)
            || self.consts.contains(name)
            || self.user_types.contains(name)
            || self.imported.contains(name)
            || aurora_ast::is_builtin(name)
        {
            return;
        }
        self.diags.push(
            Diagnostic::error(format!("cannot find value `{name}` in this scope"))
                .with_code("E0314")
                .primary(span, "not a local, parameter, const, or import"),
        );
    }

    fn report_unknown_callee(&mut self, name: &str, span: Span) {
        if self.in_shader
            || aurora_ast::is_builtin(name)
            || self.lookup(name).is_some()
            || self.user_types.contains(name)
            || self.imported.contains(name)
        {
            return;
        }
        self.diags.push(
            Diagnostic::error(format!("unknown function `{name}`"))
                .with_code("E0313")
                .primary(span, "no function, builtin, or import with this name"),
        );
    }

    /// Which declared name a path refers to.
    ///
    /// The flattener mangles an item in another module to `module::Name` - one
    /// identifier with the `::` inside it - so a qualified path has to be joined
    /// before it is looked up, and only falls back to its last segment when the
    /// joined form names nothing.
    ///
    /// This is the FOURTH place that had to learn it. `array_len_of` joined,
    /// `type_to_ty` did not until a parameter written `arena::Meshes` read as a
    /// bare `Meshes` and fifty files lit up at once; `infer_call` did not until
    /// argument types went unchecked for every cross-module call; and this one
    /// did not, so `arena::Stage { bogus: 3 }` was accepted while the identical
    /// same-module literal was rejected. Reading a path by its last segment is
    /// the recurring defect, so it is one function now.
    fn declared_name(&self, path: &aurora_ast::Path) -> String {
        let joined = path
            .segments
            .iter()
            .map(|s| s.ident.name.as_str())
            .collect::<Vec<_>>()
            .join("::");
        if self.structs.contains_key(&joined) || self.user_types.contains(&joined) {
            return joined;
        }
        path.segments
            .last()
            .map(|s| s.ident.name.clone())
            .unwrap_or_default()
    }

    /// The type of `base.name`, and an error when the struct has no such field.
    ///
    /// This used to answer `Ty::Error` unconditionally with a note that field
    /// resolution would come later, so NOTHING about a dotted access was
    /// checked: `s.nonexistent` type-checked green and failed in the backend as
    /// "no field `nonexistent` in JIT" - no line, no column, and only if you ran
    /// it. That is the same shape as the qualified-value hole `E0314` closed.
    ///
    /// It cost a real cycle in Poly Souls: a struct literal was edited to read a
    /// field off the wrong value, `check` passed, and the JIT refused the whole
    /// function.
    ///
    /// Deliberately narrow. A field is only judged when the base resolves to a
    /// struct this program declares - anything else (a tuple index, a method
    /// receiver, an engine type, an unresolved generic) answers `Ty::Error` and
    /// is left alone, exactly as before. Widening it is how a checker starts
    /// rejecting correct programs.
    fn infer_field(&mut self, base_ty: &Ty, field: &aurora_ast::Ident, span: Span) -> Ty {
        let resolved = self.cx.resolve_deep(base_ty);
        // Through references and owning pointers: `(&mut Session).hero` is a
        // field of the Session, and the game passes `&mut` sessions everywhere.
        let mut cur = &resolved;
        loop {
            match cur {
                Ty::Ref { inner, .. } | Ty::Owned(inner) | Ty::Rc(inner) => cur = inner,
                _ => break,
            }
        }
        let Ty::Named(name) = cur else {
            return Ty::Error;
        };
        let Some(fields) = self.structs.get(name) else {
            return Ty::Error;
        };
        match fields.iter().find(|(f, _)| f == &field.name) {
            Some((_, ty)) => ty.clone(),
            None => {
                // A generic struct's fields are monomorphized later, but a field
                // that does not EXIST is wrong at any instantiation.
                self.diags.push(
                    Diagnostic::error(format!("no field `{}` on `{name}`", field.name))
                        .with_code("E0301")
                        .primary(span, "unknown field"),
                );
                Ty::Error
            }
        }
    }

    fn infer_struct(
        &mut self,
        path: &aurora_ast::Path,
        fields: &[aurora_ast::FieldInit],
        base: Option<&Expr>,
    ) -> Ty {
        let name = self.declared_name(path);
        let known = self.structs.get(&name).cloned();

        for f in fields {
            let value_ty = match &f.value {
                Some(v) => self.infer(v),
                None => self.lookup(&f.name.name).unwrap_or(Ty::Error), // shorthand
            };
            if let Some(decls) = &known {
                match decls.iter().find(|(n, _)| *n == f.name.name) {
                    Some((_, declared)) => {
                        let span = f.value.as_ref().map(|v| v.span).unwrap_or(f.name.span);
                        // A field whose declared type mentions one of the struct's
                        // generic params (bare `T` or e.g. `[T; N]`) accepts any
                        // value — generic structs are monomorphized later.
                        let empty = std::collections::HashSet::new();
                        let gens = self.struct_generics.get(&name).unwrap_or(&empty);
                        let is_generic_field = ty_mentions_generic(declared, gens);
                        if !is_generic_field && !is_unknown(&self.cx.resolve_deep(&value_ty)) {
                            self.expect(span, declared, &value_ty, "struct field");
                        }
                    }
                    None => self.diags.push(
                        Diagnostic::error(format!("no field `{}` on `{name}`", f.name.name))
                            .with_code("E0301")
                            .primary(f.name.span, "unknown field"),
                    ),
                }
            }
        }
        // Missing-field check: a literal of a known local struct must supply
        // every field without a default (unless it spreads a `..base`).
        if known.is_some() && base.is_none() {
            if let Some(required) = self.struct_required.get(&name).cloned() {
                let provided: std::collections::HashSet<&str> =
                    fields.iter().map(|f| f.name.name.as_str()).collect();
                for req in required {
                    if !provided.contains(req.as_str()) {
                        let span = path
                            .segments
                            .last()
                            .map(|s| s.ident.span)
                            .unwrap_or(path.span);
                        self.diags.push(
                            Diagnostic::error(format!("missing field `{req}` in `{name}`"))
                                .with_code("E0302")
                                .primary(span, "this field has no default and must be set"),
                        );
                    }
                }
            }
        }

        if let Some(b) = base {
            self.infer(b);
        }
        Ty::Named(name)
    }

    // --- iteration & patterns ------------------------------------------------

    /// Element type produced by iterating `iter` (special-cased for queries).
    fn iter_elem_ty(&mut self, iter: &Expr) -> Ty {
        if let ExprKind::Query(q) = &iter.kind {
            return query_elem_ty(q);
        }
        self.infer(iter);
        self.cx.fresh()
    }

    fn bind_pat(&mut self, pat: &Pat, ty: &Ty) {
        match &pat.kind {
            PatKind::Wild | PatKind::Rest | PatKind::Lit(_) | PatKind::Path(_) => {}
            PatKind::Binding { name, sub } => {
                self.bind(&name.name, ty.clone());
                if let Some(s) = sub {
                    self.bind_pat(s, ty);
                }
            }
            PatKind::Tuple(pats) => {
                let resolved = self.cx.resolve_deep(ty);
                if let Ty::Tuple(elems) = &resolved {
                    if elems.len() == pats.len() {
                        for (p, t) in pats.iter().zip(elems.iter()) {
                            self.bind_pat(p, t);
                        }
                        return;
                    }
                }
                for p in pats {
                    let fresh = self.cx.fresh();
                    self.bind_pat(p, &fresh);
                }
            }
            PatKind::TupleStruct { elems, .. } => {
                for p in elems {
                    let fresh = self.cx.fresh();
                    self.bind_pat(p, &fresh);
                }
            }
            PatKind::Struct { fields, .. } => {
                for fp in fields {
                    let t = self.cx.fresh();
                    match &fp.pat {
                        Some(p) => self.bind_pat(p, &t),
                        None => self.bind(&fp.name.name, t),
                    }
                }
            }
            PatKind::Error => {}
        }
    }
}

/// The tuple type yielded by iterating a `query<...>` (data terms only).
fn query_elem_ty(q: &QueryExpr) -> Ty {
    let mut parts = Vec::new();
    for term in &q.terms {
        let part = match term {
            QTerm::Read(p) => Ty::reference(false, named(p)),
            QTerm::Write(p) => Ty::reference(true, named(p)),
            QTerm::OptRead(_) | QTerm::OptWrite(_) => Ty::Named("Option".into()),
            QTerm::Entity => Ty::Named("Entity".into()),
            QTerm::With(_) | QTerm::Without(_) => continue, // filters: no binding
        };
        parts.push(part);
    }
    match parts.len() {
        0 => Ty::Unit,
        1 => parts.into_iter().next().unwrap(),
        _ => Ty::Tuple(parts),
    }
}

fn named(p: &aurora_ast::Path) -> Ty {
    Ty::Named(
        p.segments
            .last()
            .map(|s| s.ident.name.clone())
            .unwrap_or_default(),
    )
}

/// Substitute generic type-parameter names with their instantiated types.
fn subst_ty(ty: &Ty, subst: &HashMap<String, Ty>) -> Ty {
    match ty {
        Ty::Named(n) => subst.get(n).cloned().unwrap_or_else(|| ty.clone()),
        Ty::Tuple(ts) => Ty::Tuple(ts.iter().map(|t| subst_ty(t, subst)).collect()),
        Ty::Ref { mutable, inner } => Ty::Ref {
            mutable: *mutable,
            inner: Box::new(subst_ty(inner, subst)),
        },
        Ty::Owned(t) => Ty::Owned(Box::new(subst_ty(t, subst))),
        Ty::Rc(t) => Ty::Rc(Box::new(subst_ty(t, subst))),
        Ty::Array(t, n) => Ty::Array(Box::new(subst_ty(t, subst)), *n),
        Ty::Fn(ps, r) => Ty::Fn(
            ps.iter().map(|t| subst_ty(t, subst)).collect(),
            Box::new(subst_ty(r, subst)),
        ),
        other => other.clone(),
    }
}

fn is_unknown(t: &Ty) -> bool {
    matches!(t, Ty::Error | Ty::Var(_))
}

/// The head type name of an `impl`'s self type, e.g. `Cat` or `Box<i64>` → "Box".
fn type_head_name(t: &aurora_ast::Type) -> Option<String> {
    match &t.kind {
        aurora_ast::TypeKind::Path(p) => p.segments.last().map(|s| s.ident.name.clone()),
        _ => None,
    }
}

/// Whether `t` mentions any of the given generic-param names (bare or nested in
/// an array/tuple/ref). Used to relax struct-field checks for generic structs.
fn ty_mentions_generic(t: &Ty, generics: &std::collections::HashSet<String>) -> bool {
    match t {
        Ty::Named(n) => generics.contains(n),
        Ty::Array(e, _) | Ty::Ref { inner: e, .. } | Ty::Owned(e) | Ty::Rc(e) => {
            ty_mentions_generic(e, generics)
        }
        Ty::Tuple(ts) => ts.iter().any(|t| ty_mentions_generic(t, generics)),
        Ty::Fn(ps, r) => {
            ps.iter().any(|t| ty_mentions_generic(t, generics)) || ty_mentions_generic(r, generics)
        }
        _ => false,
    }
}

fn is_int_like(t: &Ty) -> bool {
    matches!(t, Ty::Int(_) | Ty::IntLit)
}

fn is_float_like(t: &Ty) -> bool {
    matches!(t, Ty::Float(_) | Ty::FloatLit)
}

fn is_vectorish(t: &Ty) -> bool {
    matches!(t, Ty::Vec(_) | Ty::Mat(_) | Ty::Quat | Ty::Color)
}

#[cfg(test)]
mod tests;

/// An ABI return type as a checker type, or `None` when the row returns nothing
/// or something the checker does not model.
///
/// `Str` is the two-slot string RESULT convention on a `text` row, which is an
/// Aurora `str` at the source level.
fn abi_ret_ty(b: &aurora_abi::Builtin) -> Option<Ty> {
    match b.ret {
        Some(aurora_abi::Ty::I64) => Some(Ty::Int(aurora_lexer::IntTy::I64)),
        Some(aurora_abi::Ty::F64) => Some(Ty::Float(aurora_lexer::FloatTy::F64)),
        Some(aurora_abi::Ty::Str) => Some(Ty::Str),
        Some(aurora_abi::Ty::Bool) => Some(Ty::Bool),
        // A raw pointer result is a handle the checker has no name for, and no
        // row returns an array - `Arr` says how an array ARGUMENT is passed.
        Some(aurora_abi::Ty::Ptr) | Some(aurora_abi::Ty::Arr) => None,
        None => None,
    }
}
