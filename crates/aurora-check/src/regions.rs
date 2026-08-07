//! Region-escape checking (grammar spec §8.2): sound, and now spanning function
//! calls via inferred region-parameterized signatures (each parameter's
//! stored-into region is inferred and enforced at call sites).
//!
//! The region lattice is `'perm ⊐ 'level ⊐ 'frame` (outlives). A value in region
//! `R` may be stored into a location of region `R'` only if `R'` does not outlive
//! `R`. The clearest violation, detectable purely structurally, is **nesting a
//! shorter-lived allocation inside a longer-lived one** — e.g. storing a
//! `#frame` value in a field of a `#perm` allocation: the `#perm` data outlives
//! the frame, so the stored pointer would dangle.
//!
//! This is a *subset* of full region checking (which needs region-parameterized
//! function signatures and per-expression region inference); it does not chase
//! regions through bindings or calls. It only descends *storage positions*
//! (struct fields, array/tuple elements, the value of a region expression, and
//! value-producing tails), so a `#frame` value merely *passed* to a call inside
//! a `#perm` expression is not flagged. Region-free code is never affected.

use aurora_ast::{
    forwarded_values, AssocKind, Block, Expr, ExprKind, FnDecl, ItemKind, Module, PatKind,
    RegionKind, Stmt, Type, TypeKind,
};
use aurora_diag::Diagnostic;
use aurora_span::Span;

/// Outlives rank: higher outlives lower.
///
/// A NAMED arena ranks where its parent does: `arena tmp : #frame` dies when the
/// frame does, so a value in it may not be stored anywhere a `#frame` value
/// could not be. `arenas` maps each declared name to the built-in region it
/// hangs off; a name that is not there has no known lifetime, and is treated as
/// the shortest-lived so the checker errs towards refusing rather than allowing.
fn rank(r: &RegionKind, arenas: &Arenas) -> u8 {
    match r {
        RegionKind::Frame => 0,
        RegionKind::Level => 1,
        RegionKind::Perm => 2,
        RegionKind::Named(n) => arenas.get(n).map_or(0, |p| rank(p, arenas)),
    }
}

/// Declared named arenas: each maps to the built-in region it is reset with.
type Arenas = std::collections::HashMap<String, RegionKind>;

/// Record every LEXICAL `arena name { .. }` too, so a value in one is ranked
/// where its parent sits rather than defaulting to the shortest-lived region.
///
/// Flat rather than scoped: two blocks in one module that use the same arena
/// name and different parents would collide here, and the conservative reading
/// (the first one wins) can only make the checker refuse more, never less.
fn collect_lexical_arenas(items: &[aurora_ast::Item], out: &mut Arenas) {
    fn expr(e: &Expr, out: &mut Arenas) {
        match &e.kind {
            ExprKind::Arena { name, parent, body } => {
                out.entry(name.name.clone()).or_insert(parent.clone());
                block(body, out);
            }
            // Every form that can CONTAIN a block, which is the only place an
            // arena block can be.
            ExprKind::Loop(b) | ExprKind::Block(b) | ExprKind::Unsafe(b) => block(b, out),
            ExprKind::If(ifx) => {
                block(&ifx.then_branch, out);
                if let Some(el) = &ifx.else_branch {
                    expr(el, out);
                }
            }
            ExprKind::While { body, .. } => block(body, out),
            ExprKind::For { body, .. } => block(body, out),
            ExprKind::Match { arms, .. } => {
                for a in arms {
                    expr(&a.body, out);
                }
            }
            ExprKind::Paren(inner) => expr(inner, out),
            _ => {}
        }
    }
    fn block(b: &Block, out: &mut Arenas) {
        for st in &b.stmts {
            match st {
                Stmt::Let(l) => {
                    if let Some(e) = &l.init {
                        expr(e, out);
                    }
                }
                Stmt::Defer(e) | Stmt::Expr(e) => expr(e, out),
            }
        }
        if let Some(t) = &b.tail {
            expr(t, out);
        }
    }
    for it in items {
        match &it.kind {
            ItemKind::Fn(f) => {
                if let Some(b) = &f.body {
                    block(b, out)
                }
            }
            ItemKind::System(s) => block(&s.body, out),
            ItemKind::Mod(_, Some(inner)) => collect_lexical_arenas(inner, out),
            _ => {}
        }
    }
}

fn region_name(r: &RegionKind) -> String {
    r.label()
}

pub(crate) fn check_regions(module: &Module, diags: &mut Vec<Diagnostic>) {
    // First pass: infer each function's *return-region spec* — either a fixed
    // region allocation, or "the region of parameter N" (a region-polymorphic
    // signature like `fn id(x: T) -> T`). This lets calls carry a region across
    // function boundaries, including through region-generic passthroughs.
    // Named arenas first: everything below needs to know what each is reset
    // with, because that is where it sits in the outlives lattice.
    let mut arenas = Arenas::new();
    for item in &module.items {
        if let ItemKind::Arena(a) = &item.kind {
            arenas.insert(a.name.name.clone(), a.parent.clone());
        }
    }
    collect_lexical_arenas(&module.items, &mut arenas);

    let mut fn_regions: std::collections::HashMap<String, RetRegion> =
        std::collections::HashMap::new();
    let mut fn_param_cons: std::collections::HashMap<String, Vec<Option<RegionKind>>> =
        std::collections::HashMap::new();
    for item in &module.items {
        match &item.kind {
            ItemKind::Fn(f) => {
                if let Some(r) = fn_return_spec(f) {
                    fn_regions.insert(f.name.name.clone(), r);
                }
                let cons = compute_param_constraints(f, &arenas);
                if cons.iter().any(Option::is_some) {
                    fn_param_cons.insert(f.name.name.clone(), cons);
                }
            }
            ItemKind::Impl(i) => {
                for it in &i.items {
                    if let AssocKind::Fn(f) = &it.kind {
                        // Only fixed-region returns for methods (arg alignment of
                        // a region-polymorphic `self`/params is out of scope).
                        if let Some(r @ RetRegion::Fixed(_)) = fn_return_spec(f) {
                            fn_regions.insert(f.name.name.clone(), r);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let mut chk = RegionChk {
        diags,
        scopes: Vec::new(),
        fn_regions,
        fn_param_cons,
        arenas,
    };
    for item in &module.items {
        match &item.kind {
            ItemKind::Fn(f) => chk.fn_body(f),
            ItemKind::System(s) => chk.block(&s.body, None),
            ItemKind::Const(c) => chk.expr(&c.value, None),
            ItemKind::Impl(i) => {
                for it in &i.items {
                    if let AssocKind::Fn(f) = &it.kind {
                        chk.fn_body(f);
                    }
                }
            }
            _ => {}
        }
    }
}

struct RegionChk<'d> {
    diags: &'d mut Vec<Diagnostic>,
    /// Lexical scopes mapping a binding to the region it was allocated in (only
    /// for bindings whose initializer is a known region allocation). This lets
    /// the check chase a region value through a `let` into a later storage
    /// position — a step beyond the purely-inline check.
    scopes: Vec<std::collections::HashMap<String, (RegionKind, Span)>>,
    /// Inferred return-region spec per function, so a call's result carries a
    /// region (fixed, or inherited from an argument).
    fn_regions: std::collections::HashMap<String, RetRegion>,
    /// Inferred per-parameter region constraints per function (the region each
    /// parameter is stored into), so call sites can reject arguments that don't
    /// outlive what the callee stores them in.
    fn_param_cons: std::collections::HashMap<String, Vec<Option<RegionKind>>>,
    /// Declared named arenas and the built-in region each is reset with. Empty
    /// until a program declares one; a named region with no entry is treated as
    /// the shortest-lived, so the checker refuses rather than allows.
    arenas: Arenas,
}

/// How a function's return region is determined.
#[derive(Clone)]
enum RetRegion {
    /// Always a fixed region (the body allocates in `#region { .. }`).
    Fixed(RegionKind),
    /// The region of the call's Nth argument (region-polymorphic passthrough).
    Param(usize),
}

/// Infer a function's return-region spec from its body tail: a fixed-region
/// allocation, or a bare reference to one of its parameters (so the result
/// inherits that argument's region). `None` when not statically determinable —
/// callers then make no assumption, avoiding false positives.
fn fn_return_spec(f: &FnDecl) -> Option<RetRegion> {
    // An explicit return annotation (`-> #perm T`) is the declared contract and
    // applies even with no body (trait signature / `@extern`).
    if let Some(r) = f.ret.as_ref().and_then(type_region) {
        return Some(RetRegion::Fixed(r));
    }
    let tail = f.body.as_ref()?.tail.as_ref()?;
    if let Some(r) = fixed_region_of(tail) {
        return Some(RetRegion::Fixed(r));
    }
    // `fn id(x: T) -> T { x }`: the tail names parameter N.
    if let ExprKind::Path(p) = &tail.kind {
        if p.segments.len() == 1 {
            let name = &p.segments[0].ident.name;
            let mut idx = 0;
            for prm in &f.params {
                if let aurora_ast::Param::Normal { name: pname, .. } = prm {
                    if &pname.name == name {
                        return Some(RetRegion::Param(idx));
                    }
                    idx += 1;
                }
            }
        }
    }
    None
}

/// An explicit region annotation on a type (`#perm T`), if any.
fn type_region(t: &Type) -> Option<RegionKind> {
    match &t.kind {
        TypeKind::Region(r, _) => Some(r.clone()),
        _ => None,
    }
}

/// The fixed region of an expression that is a region allocation literal,
/// looking through everything that merely forwards the value. Does not consult
/// bindings.
///
/// The list of forwarding forms is [`aurora_ast::forwarded_values`], not a copy
/// written here. Four functions in this file each hand-rolled a different subset
/// of it, so `#perm x` was recognised through `(..)` in one and not the other,
/// and through `if`/`match` in neither.
fn fixed_region_of(e: &Expr) -> Option<RegionKind> {
    match &e.kind {
        ExprKind::Region { region, .. } => Some(region.clone()),
        _ => forwarded_values(e).find_map(fixed_region_of),
    }
}

/// Region-parameterized signature inference: for each parameter, the
/// longest-lived region it is *stored into* anywhere in the body (`None` if it
/// never escapes into a region). A call must then pass an argument that outlives
/// that region — e.g. `fn keep(x) { let c = #perm Box { v: x } }` constrains its
/// parameter to `#perm`, so `keep(#frame ..)` is rejected at the call site.
fn compute_param_constraints(f: &FnDecl, arenas: &Arenas) -> Vec<Option<RegionKind>> {
    let params: Vec<String> = f
        .params
        .iter()
        .filter_map(|p| match p {
            aurora_ast::Param::Normal { name, .. } => Some(name.name.clone()),
            _ => None,
        })
        .collect();
    let mut cons: Vec<Option<RegionKind>> = vec![None; params.len()];
    // Seed from explicit `#region` parameter annotations — the declared contract,
    // available with no body (trait signature / `@extern`).
    let mut idx = 0;
    for prm in &f.params {
        if let aurora_ast::Param::Normal { ty, .. } = prm {
            if let Some(r) = type_region(ty) {
                cons[idx] = Some(r);
            }
            idx += 1;
        }
    }
    // A visible body can only raise the requirement (`note_store` takes the max).
    if let Some(body) = &f.body {
        cons_block(body, None, &params, &mut cons, arenas);
    }
    cons
}

fn param_index(e: &Expr, params: &[String]) -> Option<usize> {
    match &e.kind {
        ExprKind::Path(p) if p.segments.len() == 1 => {
            params.iter().position(|n| n == &p.segments[0].ident.name)
        }
        _ => forwarded_values(e).find_map(|f| param_index(f, params)),
    }
}

// Record that `value` (if a bare parameter) is stored into region `enclosing`.
fn note_store(
    value: &Expr,
    enclosing: Option<RegionKind>,
    params: &[String],
    cons: &mut [Option<RegionKind>],
    arenas: &Arenas,
) {
    if let (Some(idx), Some(r)) = (param_index(value, params), enclosing) {
        let keep = matches!(&cons[idx], Some(p) if rank(p, arenas) >= rank(&r, arenas));
        if !keep {
            cons[idx] = Some(r);
        }
    }
}

fn cons_block(
    b: &Block,
    enclosing: Option<RegionKind>,
    params: &[String],
    cons: &mut [Option<RegionKind>],
    arenas: &Arenas,
) {
    for stmt in &b.stmts {
        match stmt {
            Stmt::Let(l) => {
                if let Some(e) = &l.init {
                    cons_expr(e, None, params, cons, arenas);
                }
            }
            Stmt::Defer(e) | Stmt::Expr(e) => cons_expr(e, None, params, cons, arenas),
        }
    }
    if let Some(t) = &b.tail {
        cons_expr(t, enclosing, params, cons, arenas);
    }
}

fn cons_expr(
    e: &Expr,
    enclosing: Option<RegionKind>,
    params: &[String],
    cons: &mut [Option<RegionKind>],
    arenas: &Arenas,
) {
    match &e.kind {
        ExprKind::Region { region, value } => {
            cons_expr(value, Some(region.clone()), params, cons, arenas)
        }
        ExprKind::Struct { fields, base, .. } => {
            for f in fields {
                if let Some(v) = &f.value {
                    note_store(v, enclosing.clone(), params, cons, arenas);
                    cons_expr(v, enclosing.clone(), params, cons, arenas);
                }
            }
            if let Some(b) = base {
                note_store(b, enclosing.clone(), params, cons, arenas);
                cons_expr(b, enclosing.clone(), params, cons, arenas);
            }
        }
        ExprKind::Array(items) | ExprKind::Tuple(items) => {
            for it in items {
                note_store(it, enclosing.clone(), params, cons, arenas);
                cons_expr(it, enclosing.clone(), params, cons, arenas);
            }
        }
        ExprKind::ArrayRepeat { value, count } => {
            note_store(value, enclosing.clone(), params, cons, arenas);
            cons_expr(value, enclosing.clone(), params, cons, arenas);
            cons_expr(count, None, params, cons, arenas);
        }
        ExprKind::Paren(inner) => cons_expr(inner, enclosing, params, cons, arenas),
        ExprKind::Block(b) | ExprKind::Unsafe(b) => {
            cons_block(b, enclosing.clone(), params, cons, arenas)
        }
        // Same reason as in `RegionChk::expr`: an arena block is a block, and a
        // parameter stored into a region from inside one is stored just as much.
        ExprKind::Arena { body, .. } => cons_block(body, enclosing.clone(), params, cons, arenas),
        ExprKind::If(ifx) => {
            cons_expr(&ifx.cond, None, params, cons, arenas);
            cons_block(&ifx.then_branch, enclosing.clone(), params, cons, arenas);
            if let Some(el) = &ifx.else_branch {
                cons_expr(el, enclosing.clone(), params, cons, arenas);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            cons_expr(scrutinee, None, params, cons, arenas);
            for arm in arms {
                cons_expr(&arm.body, enclosing.clone(), params, cons, arenas);
            }
        }
        ExprKind::Unary(_, x)
        | ExprKind::Cast(x, _)
        | ExprKind::Try(x)
        | ExprKind::Field { base: x, .. }
        | ExprKind::Despawn(x) => cons_expr(x, None, params, cons, arenas),
        ExprKind::Assign(_, a, c)
        | ExprKind::Binary(_, a, c)
        | ExprKind::Index { base: a, index: c }
        | ExprKind::Pipe { value: a, func: c } => {
            cons_expr(a, None, params, cons, arenas);
            cons_expr(c, None, params, cons, arenas);
        }
        ExprKind::Call { callee, args, .. } => {
            cons_expr(callee, None, params, cons, arenas);
            for a in args {
                cons_expr(&a.value, None, params, cons, arenas);
            }
        }
        ExprKind::For { iter, body, .. } => {
            cons_expr(iter, None, params, cons, arenas);
            cons_block(body, None, params, cons, arenas);
        }
        ExprKind::While { cond, body } => {
            cons_expr(cond, None, params, cons, arenas);
            cons_block(body, None, params, cons, arenas);
        }
        ExprKind::Loop(b) => cons_block(b, None, params, cons, arenas),
        ExprKind::Closure { body, .. } => cons_expr(body, None, params, cons, arenas),
        ExprKind::Range { start, end, .. } => {
            if let Some(s) = start {
                cons_expr(s, None, params, cons, arenas);
            }
            if let Some(en) = end {
                cons_expr(en, None, params, cons, arenas);
            }
        }
        ExprKind::Return(Some(x)) | ExprKind::Break(Some(x)) => {
            cons_expr(x, None, params, cons, arenas)
        }
        ExprKind::Spawn(args) => {
            for a in args {
                cons_expr(&a.value, None, params, cons, arenas);
            }
        }
        // A `where` filter runs, so a parameter stored into a region inside one
        // is stored just as much.
        ExprKind::Query(q) => {
            if let Some(f) = &q.filter {
                cons_expr(f, None, params, cons, arenas);
            }
        }
        // Leaves: no subexpression, and nothing that can be stored.
        ExprKind::Int(..)
        | ExprKind::Float(..)
        | ExprKind::Str(_)
        | ExprKind::Char(_)
        | ExprKind::Bool(_)
        | ExprKind::Path(_)
        | ExprKind::SelfExpr
        | ExprKind::Dot(_)
        | ExprKind::Continue
        | ExprKind::Return(None)
        | ExprKind::Break(None)
        | ExprKind::Error => {}
    }
}

/// The enclosing region a value is being stored into (region + its span).
type Enclosing = Option<(RegionKind, Span)>;

impl RegionChk<'_> {
    fn fn_body(&mut self, f: &FnDecl) {
        if let Some(body) = &f.body {
            self.block(body, None);
        }
    }

    fn block(&mut self, block: &Block, enclosing: Enclosing) {
        self.scopes.push(std::collections::HashMap::new());
        for stmt in &block.stmts {
            match stmt {
                Stmt::Let(l) => {
                    if let Some(init) = &l.init {
                        self.expr(init, None);
                        // If the initializer is a known region allocation and the
                        // binding is a plain name, remember its region so a later
                        // store of this binding can be checked.
                        if let (Some(reg), PatKind::Binding { name, sub: None }) =
                            (self.region_of(init), &l.pat.kind)
                        {
                            self.scopes
                                .last_mut()
                                .unwrap()
                                .insert(name.name.clone(), reg);
                        }
                    }
                }
                Stmt::Defer(e) | Stmt::Expr(e) => self.expr(e, None),
            }
        }
        // The tail expression is the block's value, so it inherits the storage
        // context.
        if let Some(tail) = &block.tail {
            self.expr(tail, enclosing);
        }
        self.scopes.pop();
    }

    /// The region a binding currently in scope was allocated in, if known.
    fn binding_region(&self, name: &str) -> Option<(RegionKind, Span)> {
        self.scopes.iter().rev().find_map(|s| s.get(name).cloned())
    }

    /// The region of an assignable location (`x`, `x.field`, `x[i]`): the region
    /// of the root binding it reaches into. `None` if not a known region binding.
    fn lvalue_region(&self, e: &Expr) -> Option<(RegionKind, Span)> {
        match &e.kind {
            ExprKind::Path(p) if p.segments.len() == 1 => {
                self.binding_region(&p.segments[0].ident.name)
            }
            ExprKind::Field { base, .. } | ExprKind::Index { base, .. } => self.lvalue_region(base),
            _ => forwarded_values(e).find_map(|f| self.lvalue_region(f)),
        }
    }

    /// Infer the region of an expression that *is* a region value: a region
    /// allocation literal, a parenthesized/block form of one, or a binding
    /// previously bound to such an allocation. `None` if not statically known.
    fn region_of(&self, e: &Expr) -> Option<(RegionKind, Span)> {
        match &e.kind {
            ExprKind::Region { region, .. } => Some((region.clone(), e.span)),
            ExprKind::Path(p) if p.segments.len() == 1 => {
                self.binding_region(&p.segments[0].ident.name)
            }
            // A call carries its callee's inferred return region: either a fixed
            // region, or the region of the corresponding argument.
            ExprKind::Call { callee, args, .. } => {
                let ExprKind::Path(p) = &callee.kind else {
                    return None;
                };
                if p.segments.len() != 1 {
                    return None;
                }
                match self.fn_regions.get(&p.segments[0].ident.name).cloned() {
                    Some(RetRegion::Fixed(r)) => Some((r, e.span)),
                    Some(RetRegion::Param(i)) => {
                        // Inherit the i-th argument's region (recursively).
                        args.get(i).and_then(|a| self.region_of(&a.value))
                    }
                    None => None,
                }
            }
            _ => forwarded_values(e).find_map(|f| self.region_of(f)),
        }
    }

    /// At a call site, reject an argument that doesn't outlive the region the
    /// callee stores it into (region-parameterized signature inference, §8.2).
    fn check_call_args(&mut self, callee: &Expr, args: &[aurora_ast::Arg]) {
        let ExprKind::Path(p) = &callee.kind else {
            return;
        };
        if p.segments.len() != 1 {
            return;
        }
        let Some(cons) = self.fn_param_cons.get(&p.segments[0].ident.name).cloned() else {
            return;
        };
        for (i, a) in args.iter().enumerate() {
            let Some(Some(need)) = cons.get(i).cloned() else {
                continue;
            };
            if let Some((arg_reg, arg_span)) = self.region_of(&a.value) {
                if rank(&arg_reg, &self.arenas) < rank(&need, &self.arenas) {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "{} argument passed where the callee stores it in a longer-lived {} region",
                            region_name(&arg_reg),
                            region_name(&need)
                        ))
                        .with_code("E0410")
                        .primary(a.value.span, "this value does not live long enough")
                        .secondary(arg_span, "allocated in a shorter-lived region here")
                        .note("the called function keeps this parameter in a longer-lived region, so the argument must outlive it (`'perm ⊐ 'level ⊐ 'frame`)"),
                    );
                }
            }
        }
    }

    /// In a storage position, flag a value whose region is shorter-lived than the
    /// destination (`enclosing`). Covers both inline allocations and bindings.
    fn check_store(&mut self, value: &Expr, enclosing: Enclosing) {
        if let (Some((inner, inner_span)), Some((outer, outer_span))) =
            (self.region_of(value), enclosing)
        {
            // Inline `#region { .. }` allocations are reported by `expr` directly;
            // here we catch *bindings* of a shorter-lived region being stored.
            if rank(&inner, &self.arenas) < rank(&outer, &self.arenas)
                && !matches!(value.kind, ExprKind::Region { .. })
            {
                self.diags.push(
                    Diagnostic::error(format!(
                        "{} value stored inside a longer-lived {} allocation",
                        region_name(&inner),
                        region_name(&outer)
                    ))
                    .with_code("E0410")
                    .primary(value.span, "this value does not live long enough")
                    .secondary(inner_span, "allocated in a shorter-lived region here")
                    .secondary(outer_span, "stored into this longer-lived allocation")
                    .note("a value may only be stored where the destination does not outlive it (`'perm ⊐ 'level ⊐ 'frame`)"),
                );
            }
        }
    }

    fn expr(&mut self, e: &Expr, enclosing: Enclosing) {
        match &e.kind {
            ExprKind::Region { region, value } => {
                // If this allocation is being stored into a longer-lived region,
                // it would dangle.
                if let Some((outer, outer_span)) = enclosing {
                    if rank(region, &self.arenas) < rank(&outer, &self.arenas) {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "{} value stored inside a longer-lived {} allocation",
                                region_name(region),
                                region_name(&outer)
                            ))
                            .with_code("E0410")
                            .primary(e.span, "this allocation does not live long enough")
                            .secondary(outer_span, "stored into this longer-lived allocation")
                            .note("a value may only be stored where the destination does not outlive it (`'perm ⊐ 'level ⊐ 'frame`)"),
                        );
                    }
                }
                // The region's own value is stored into the region.
                self.expr(value, Some((region.clone(), e.span)));
            }
            // Storage positions: propagate the enclosing region.
            ExprKind::Struct { fields, base, .. } => {
                for f in fields {
                    if let Some(v) = &f.value {
                        self.check_store(v, enclosing.clone());
                        self.expr(v, enclosing.clone());
                    }
                }
                if let Some(b) = base {
                    self.check_store(b, enclosing.clone());
                    self.expr(b, enclosing.clone());
                }
            }
            ExprKind::Array(items) | ExprKind::Tuple(items) => {
                for it in items {
                    self.check_store(it, enclosing.clone());
                    self.expr(it, enclosing.clone());
                }
            }
            ExprKind::ArrayRepeat { value, count } => {
                self.expr(value, enclosing.clone());
                self.expr(count, None);
            }
            ExprKind::Paren(inner) => self.expr(inner, enclosing.clone()),
            ExprKind::Block(b) | ExprKind::Unsafe(b) => self.block(b, enclosing.clone()),
            // AN ARENA BLOCK IS A BLOCK. Without this arm the whole body was
            // invisible to region checking - measured: `#perm O { inner: #frame 5 }`
            // is E0410 at top level and was accepted verbatim inside
            // `arena tmp { .. }`, which is precisely where region code lives.
            ExprKind::Arena { body, .. } => self.block(body, enclosing.clone()),
            ExprKind::If(ifx) => {
                self.expr(&ifx.cond, None);
                self.block(&ifx.then_branch, enclosing.clone());
                if let Some(else_e) = &ifx.else_branch {
                    self.expr(else_e, enclosing.clone());
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.expr(scrutinee, None);
                for arm in arms {
                    if let Some(g) = &arm.guard {
                        self.expr(g, None);
                    }
                    self.expr(&arm.body, enclosing.clone());
                }
            }
            // Non-storage positions: recurse to find nested regions, but reset
            // the enclosing context (these values aren't stored into it).
            ExprKind::Unary(_, x) | ExprKind::Cast(x, _) | ExprKind::Try(x) => self.expr(x, None),
            ExprKind::Assign(_, lhs, rhs) => {
                // Storing a shorter-lived value into a longer-lived destination
                // (e.g. `perm_thing.field = frame_value`) escapes — this catches
                // loop-carried and closure-captured stores the literal check
                // can't see.
                if let (Some((dst, dst_span)), Some((src, src_span))) =
                    (self.lvalue_region(lhs), self.region_of(rhs))
                {
                    if rank(&src, &self.arenas) < rank(&dst, &self.arenas) {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "{} value assigned into a longer-lived {} location",
                                region_name(&src),
                                region_name(&dst)
                            ))
                            .with_code("E0410")
                            .primary(rhs.span, "this value does not live long enough")
                            .secondary(src_span, "allocated in a shorter-lived region here")
                            .secondary(dst_span, "assigned into this longer-lived location")
                            .note("a value may only be stored where the destination does not outlive it (`'perm ⊐ 'level ⊐ 'frame`)"),
                        );
                    }
                }
                self.expr(lhs, None);
                self.expr(rhs, None);
            }
            ExprKind::Binary(_, a, b) => {
                self.expr(a, None);
                self.expr(b, None);
            }
            ExprKind::Pipe { value, func } => {
                self.expr(value, None);
                self.expr(func, None);
            }
            ExprKind::Call { callee, args, .. } => {
                self.check_call_args(callee, args);
                self.expr(callee, None);
                for a in args {
                    self.expr(&a.value, None);
                }
            }
            ExprKind::Index { base, index } => {
                self.expr(base, None);
                self.expr(index, None);
            }
            ExprKind::Field { base, .. } => self.expr(base, None),
            ExprKind::Range { start, end, .. } => {
                if let Some(s) = start {
                    self.expr(s, None);
                }
                if let Some(en) = end {
                    self.expr(en, None);
                }
            }
            ExprKind::For { iter, body, .. } => {
                self.expr(iter, None);
                self.block(body, None);
            }
            ExprKind::While { cond, body } => {
                self.expr(cond, None);
                self.block(body, None);
            }
            ExprKind::Loop(b) => self.block(b, None),
            ExprKind::Closure { body, .. } => self.expr(body, None),
            ExprKind::Spawn(args) => {
                for a in args {
                    self.expr(&a.value, None);
                }
            }
            ExprKind::Despawn(inner) => self.expr(inner, None),
            ExprKind::Return(opt) | ExprKind::Break(opt) => {
                if let Some(inner) = opt {
                    self.expr(inner, None);
                }
            }
            // A `where` FILTER IS AN EXPRESSION and it was checked by nothing:
            // measured, `#perm Outer { inner: #frame 5 }` is E0410 at top level
            // and was accepted verbatim inside `query<&P> where ..`. It is not a
            // storage position, so the enclosing region resets.
            ExprKind::Query(q) => {
                if let Some(f) = &q.filter {
                    self.expr(f, None);
                }
            }
            // Leaves: no subexpression, and nothing that can be stored.
            ExprKind::Int(..)
            | ExprKind::Float(..)
            | ExprKind::Str(_)
            | ExprKind::Char(_)
            | ExprKind::Bool(_)
            | ExprKind::Path(_)
            | ExprKind::SelfExpr
            | ExprKind::Dot(_)
            | ExprKind::Continue
            | ExprKind::Error => {}
        }
    }
}
