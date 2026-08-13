//! A tree-walking interpreter for Aurora's computational subset (Phase B core).
//!
//! This executes functions, `let` bindings, arithmetic/logic, control flow
//! (`if`/`while`/`loop`/`for` over ranges and arrays), recursion, tuples,
//! arrays, and struct literals — enough to *run* real Aurora programs. The
//! ECS/GPU/region runtime (systems, queries, shaders) is the larger second half
//! of Phase B and is not handled here; encountering those yields a clear runtime
//! error rather than a panic.
//!
//! Output from the `print`/`println` builtins is captured in [`Interp::output`].
//!
//! **Place in the graph.** Sits on `ast`, `parser`, `gfx`. Tooling only.
//!
//! **Never.** Never on the path `aurorac run` takes: Aurora is compiled, and a second execution semantics would be a second set of bugs.

mod value;

use std::collections::{BTreeMap, HashMap, HashSet};

use aurora_ast::{
    AssocKind, BinOp, Block, Expr, ExprKind, FieldAccess, FnDecl, ItemKind, Module, Pat, PatKind,
    QTerm, QueryExpr, Stmt, SystemDecl, TypeKind, UnOp,
};

pub use value::{Payload, Value};

/// A minimal ECS world: entities plus per-component instance storage.
#[derive(Default)]
struct World {
    next_id: u64,
    entities: Vec<u64>,
    /// Membership of `entities`, so `alive` is a lookup rather than a scan.
    ///
    /// Two representations of one fact, maintained by the three methods below
    /// and by nothing else - the same trade the native store makes with `owner`
    /// and `row_of`. `entities` keeps spawn order, which is what makes a query's
    /// match set deterministic; this answers "is it there" without walking it,
    /// which a query loop now asks once per iteration.
    live: HashSet<u64>,
    /// component name -> (entity id -> component value).
    comps: HashMap<String, HashMap<u64, Value>>,
}

impl World {
    fn spawn(&mut self, components: Vec<Value>) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.entities.push(id);
        self.live.insert(id);
        for c in components {
            if let Value::Struct(name, _) = &c {
                self.comps.entry(name.clone()).or_default().insert(id, c);
            }
        }
        id
    }

    /// Give a component to an entity that already exists.
    fn give(&mut self, id: u64, c: Value) {
        if let Value::Struct(name, _) = &c {
            self.comps.entry(name.clone()).or_default().insert(id, c);
        }
    }

    /// And take one off, leaving the entity.
    fn take(&mut self, id: u64, name: &str) {
        if let Some(rows) = self.comps.get_mut(name) {
            rows.remove(&id);
        }
    }

    fn despawn(&mut self, id: u64) {
        self.entities.retain(|&e| e != id);
        self.live.remove(&id);
        for table in self.comps.values_mut() {
            table.remove(&id);
        }
    }

    /// Despawn everything, leaving an empty world.
    ///
    /// Ids keep counting up, matching the compiled runtime: an id held from
    /// before the clear must name nothing rather than name whatever entity later
    /// takes its number.
    fn clear(&mut self) {
        self.entities.clear();
        self.live.clear();
        self.comps.clear();
    }

    /// Is this id still naming an entity? The one place that answers it, so
    /// `entity_alive` and a running query loop cannot come to different
    /// conclusions.
    fn alive(&self, id: u64) -> bool {
        self.live.contains(&id)
    }

    fn has(&self, comp: &str, id: u64) -> bool {
        self.comps.get(comp).is_some_and(|t| t.contains_key(&id))
    }

    fn get(&self, comp: &str, id: u64) -> Option<Value> {
        self.comps.get(comp).and_then(|t| t.get(&id)).cloned()
    }

    fn set(&mut self, comp: &str, id: u64, value: Value) {
        self.comps
            .entry(comp.to_string())
            .or_default()
            .insert(id, value);
    }
}

/// One `&mut T` binding of an open query loop, and the row it stands for.
///
/// Identified by SCOPE DEPTH as well as name: `for p in query<&mut Pos>` whose
/// body opens a block with its own `let p` must not have that inner `p` written
/// into the world. The depth is the scope the loop itself pushed, so a shadowing
/// binding lives in a different one and never matches.
struct CompAlias {
    /// Index into `Interp::scopes` of the scope the loop pushed.
    scope: usize,
    name: String,
    comp: String,
    id: u64,
}

/// Control-flow signals that unwind expression evaluation.
enum Signal {
    Return(Value),
    Break(Value),
    Continue,
    Error(String),
}

type EvalResult = Result<Value, Signal>;

/// Run `entry` (default `main`) in `module`, returning its value and captured
/// output, or a runtime error string.
pub fn run(module: &Module, entry: &str) -> (Result<Value, String>, String) {
    let mut interp = Interp::new(module);
    if let Err(e) = interp.eval_globals() {
        return (Err(e), interp.output);
    }
    let result = match interp.call_named(entry, Vec::new()) {
        Ok(v) => Ok(v),
        Err(Signal::Error(e)) => Err(e),
        Err(Signal::Return(v)) => Ok(v),
        Err(_) => Err("`break`/`continue` outside of a loop".into()),
    };
    (result, interp.output)
}

/// Call a named function with pre-built argument values, returning its result.
/// Each call runs in a fresh world (suitable for pure functions).
pub fn call_fn(module: &Module, name: &str, args: Vec<Value>) -> Result<Value, String> {
    let mut interp = Interp::new(module);
    interp.eval_globals()?;
    match interp.call_named(name, args) {
        Ok(v) | Err(Signal::Return(v)) => Ok(v),
        Err(Signal::Error(e)) => Err(e),
        Err(_) => Err("`break`/`continue` outside of a loop".into()),
    }
}

struct Interp<'a> {
    fns: HashMap<String, &'a FnDecl>,
    /// Systems in declaration order (run by the `run_systems` builtin).
    systems: Vec<&'a SystemDecl>,
    /// Enum name -> set of its variant names (for constructing/matching).
    enums: HashMap<String, HashSet<String>>,
    /// Struct/component name -> its declared field DEFAULTS, in declaration
    /// order. A default is the reason typeck does not raise E0302 for the field
    /// being absent from a literal, so a backend that does not evaluate it turns
    /// `hp: i64 = 100` into "no field `hp`" (here) or a silent zero (natively).
    struct_defaults: HashMap<String, Vec<(String, &'a Expr)>>,
    /// Enum name -> its variants IN DECLARATION ORDER. `?` needs the order:
    /// variant 0 is the success variant, which is the same rule the compiled
    /// backend's `tr_try` applies (tag 0 is `Ok`/`Some`).
    enum_order: HashMap<String, Vec<String>>,
    /// (type name, method name) -> method, from `impl` blocks.
    methods: HashMap<(String, String), &'a FnDecl>,
    consts: Vec<(&'a str, &'a Expr)>,
    globals: HashMap<String, Value>,
    scopes: Vec<HashMap<String, Value>>,
    world: World,
    /// The `&mut` component bindings of every query loop currently RUNNING.
    ///
    /// A compiled `&mut T` binding IS the component's storage - the loop is
    /// handed the row's address - so a write through it is visible immediately,
    /// to the rest of the body, to a nested query over the same component, and
    /// to anything that reads the component back. The interpreter binds a COPY,
    /// so this records which copy aliases which row and `assign` writes through.
    ///
    /// It replaced a write-back after the body, which was wrong three ways: it
    /// re-created components on an entity the body had despawned, an outer
    /// loop's write-back clobbered a nested loop's writes, and a read of the
    /// component inside the body saw the old value. The interpreter is a live
    /// backend through `aurora-net`'s client-side prediction, so each of those
    /// was a way for the prediction and the server to disagree.
    aliases: Vec<CompAlias>,
    /// Software framebuffer for the builtin graphics commands.
    gfx: Option<aurora_gfx::Framebuffer>,
    pub output: String,
}

impl<'a> Interp<'a> {
    fn new(module: &'a Module) -> Interp<'a> {
        let mut fns = HashMap::new();
        let mut systems = Vec::new();
        let mut enums = HashMap::new();
        let mut enum_order: HashMap<String, Vec<String>> = HashMap::new();
        let mut struct_defaults: HashMap<String, Vec<(String, &'a Expr)>> = HashMap::new();
        let mut methods = HashMap::new();
        let mut consts = Vec::new();
        for item in &module.items {
            match &item.kind {
                ItemKind::Fn(f) => {
                    fns.insert(f.name.name.clone(), f);
                }
                ItemKind::System(s) => systems.push(s),
                ItemKind::Struct(st) | ItemKind::Component(st) => {
                    if let aurora_ast::StructBody::Named(fs) = &st.body {
                        let defs: Vec<(String, &'a Expr)> = fs
                            .iter()
                            .filter_map(|f| f.default.as_ref().map(|d| (f.name.name.clone(), d)))
                            .collect();
                        if !defs.is_empty() {
                            struct_defaults.insert(st.name.name.clone(), defs);
                        }
                    }
                }
                ItemKind::Enum(e) => {
                    let ordered: Vec<String> =
                        e.variants.iter().map(|v| v.name.name.clone()).collect();
                    enums.insert(e.name.name.clone(), ordered.iter().cloned().collect());
                    enum_order.insert(e.name.name.clone(), ordered);
                }
                ItemKind::Impl(i) => {
                    if let TypeKind::Path(p) = &i.self_ty.kind {
                        if let Some(seg) = p.segments.last() {
                            let ty = seg.ident.name.clone();
                            for it in &i.items {
                                if let AssocKind::Fn(f) = &it.kind {
                                    methods.insert((ty.clone(), f.name.name.clone()), f);
                                }
                            }
                        }
                    }
                }
                ItemKind::Const(c) => consts.push((c.name.name.as_str(), &c.value)),
                _ => {}
            }
        }
        Interp {
            fns,
            systems,
            enums,
            enum_order,
            struct_defaults,
            methods,
            consts,
            globals: HashMap::new(),
            scopes: Vec::new(),
            world: World::default(),
            aliases: Vec::new(),
            gfx: None,
            output: String::new(),
        }
    }

    fn eval_globals(&mut self) -> Result<(), String> {
        let consts = self.consts.clone();
        for (name, expr) in consts {
            self.scopes.push(HashMap::new());
            let v = self.eval(expr).map_err(signal_to_err)?;
            self.scopes.pop();
            self.globals.insert(name.to_string(), v);
        }
        Ok(())
    }

    // --- function calls ------------------------------------------------------

    /// Run `f` in a fresh call frame: the callee's own scope stack, and none of
    /// the caller's open component aliases.
    ///
    /// ONE place, because the two have to move together. A fresh stack restarts
    /// scope depths at zero, so a caller's `&mut` query binding at depth 3 and a
    /// callee's local at depth 3 are indistinguishable by depth alone - a swap
    /// that moved only the scopes would write the callee's local into the
    /// caller's component row, under its name. A callee cannot legitimately
    /// write through one anyway: an aggregate is a VALUE, so a component handed
    /// to a function is a copy, and the function's own query loops push their
    /// own aliases.
    ///
    /// Four call paths swap a frame - a function, a method, a closure and a
    /// system - and each doing it by hand is four chances to forget the half
    /// that was added last.
    fn in_frame<R>(&mut self, frame: HashMap<String, Value>, f: impl FnOnce(&mut Self) -> R) -> R {
        let saved_scopes = std::mem::replace(&mut self.scopes, vec![frame]);
        let saved_aliases = std::mem::take(&mut self.aliases);
        let r = f(self);
        self.scopes = saved_scopes;
        self.aliases = saved_aliases;
        r
    }

    fn call_named(&mut self, name: &str, args: Vec<Value>) -> EvalResult {
        let f = *self
            .fns
            .get(name)
            .ok_or_else(|| Signal::Error(format!("call to unknown function `{name}`")))?;
        let Some(body) = &f.body else {
            return Err(Signal::Error(format!("`{name}` has no body")));
        };

        // Bind positional params (self/typed params alike, by position).
        let mut frame = HashMap::new();
        let mut ai = args.into_iter();
        for p in &f.params {
            if let aurora_ast::Param::Normal { name, .. } = p {
                let v = ai.next().unwrap_or(Value::Unit);
                frame.insert(name.name.clone(), v);
            }
        }

        // Functions don't close over caller locals; swap in a fresh stack.
        let result = self.in_frame(frame, |me| me.eval_block(body));

        match result {
            Ok(v) => Ok(v),
            Err(Signal::Return(v)) => Ok(v),
            Err(other) => Err(other),
        }
    }

    // --- scopes --------------------------------------------------------------

    fn lookup(&self, name: &str) -> Option<Value> {
        self.scopes
            .iter()
            .rev()
            .find_map(|s| s.get(name).cloned())
            .or_else(|| self.globals.get(name).cloned())
    }

    fn bind(&mut self, name: &str, v: Value) {
        // A NAME REBOUND IS NO LONGER THE ROW'S ALIAS.
        //
        // The body of a query loop gets no scope of its own, so `let a = ..`
        // inside `for a in query<&mut A>` replaces the binding rather than
        // shadowing it in a nested scope - and the local it now names has
        // nothing to do with the component. Writing through it would put an
        // unrelated value into the world. Dropped here, in the one place a name
        // is bound, rather than at each of the places a `let` can appear.
        //
        // The loop itself binds and THEN records the alias, so its own binding
        // is unaffected.
        let depth = self.scopes.len() - 1;
        self.aliases
            .retain(|a| !(a.scope == depth && a.name == name));
        self.scopes.last_mut().unwrap().insert(name.to_string(), v);
    }

    fn var_mut(&mut self, name: &str) -> Result<&mut Value, Signal> {
        for s in self.scopes.iter_mut().rev() {
            if s.contains_key(name) {
                return Ok(s.get_mut(name).unwrap());
            }
        }
        if self.globals.contains_key(name) {
            return Ok(self.globals.get_mut(name).unwrap());
        }
        Err(Signal::Error(format!(
            "assignment to unbound variable `{name}`"
        )))
    }

    // --- blocks & statements -------------------------------------------------

    fn eval_block(&mut self, block: &Block) -> EvalResult {
        self.scopes.push(HashMap::new());
        let r = self.eval_block_inner(block);
        self.scopes.pop();
        r
    }

    fn eval_block_inner(&mut self, block: &Block) -> EvalResult {
        // `defer <expr>` runs when the SCOPE exits, LIFO, on every path out -
        // including a `return`, a `break` and an error. This used to evaluate it
        // where it was WRITTEN, which is what a plain expression statement does
        // and is the one thing `defer` is defined not to be.
        let mut defers: Vec<&Expr> = Vec::new();
        let mut result = self.eval_stmts(block, &mut defers);
        for e in defers.iter().rev() {
            if let Err(sig) = self.eval(e) {
                // A failing cleanup replaces a successful result and never
                // masks a failure that was already on its way out.
                if result.is_ok() {
                    result = Err(sig);
                }
            }
        }
        result
    }

    fn eval_stmts<'b>(&mut self, block: &'b Block, defers: &mut Vec<&'b Expr>) -> EvalResult {
        for stmt in &block.stmts {
            match stmt {
                Stmt::Let(l) => {
                    let v = match &l.init {
                        Some(e) => self.eval(e)?,
                        None => Value::Unit,
                    };
                    self.bind_pat(&l.pat, v)?;
                }
                Stmt::Defer(e) => defers.push(e),
                Stmt::Expr(e) => {
                    self.eval(e)?;
                }
            }
        }
        match &block.tail {
            Some(e) => self.eval(e),
            None => Ok(Value::Unit),
        }
    }

    fn bind_pat(&mut self, pat: &Pat, v: Value) -> Result<(), Signal> {
        match &pat.kind {
            PatKind::Wild => Ok(()),
            PatKind::Binding { name, .. } => {
                self.bind(&name.name, v);
                Ok(())
            }
            PatKind::Tuple(pats) => match v {
                Value::Tuple(vals) if vals.len() == pats.len() => {
                    for (p, val) in pats.iter().zip(vals) {
                        self.bind_pat(p, val)?;
                    }
                    Ok(())
                }
                _ => Err(Signal::Error("tuple pattern does not match value".into())),
            },
            _ => Err(Signal::Error("unsupported pattern in interpreter".into())),
        }
    }

    // --- expressions ---------------------------------------------------------

    fn eval(&mut self, e: &Expr) -> EvalResult {
        match &e.kind {
            ExprKind::Int(n, _) => Ok(Value::Int(*n as i128)),
            ExprKind::Float(x, _) => Ok(Value::Float(*x)),
            ExprKind::Bool(b) => Ok(Value::Bool(*b)),
            ExprKind::Char(c) => Ok(Value::Char(*c)),
            ExprKind::Str(s) => Ok(Value::Str(s.clone())),
            ExprKind::Paren(inner) => self.eval(inner),
            ExprKind::SelfExpr => self
                .lookup("self")
                .ok_or_else(|| Signal::Error("`self` is not bound here".into())),
            ExprKind::Path(p) if p.is_single() => {
                let name = &p.segments[0].ident.name;
                self.lookup(name)
                    .ok_or_else(|| Signal::Error(format!("unknown name `{name}`")))
            }
            ExprKind::Path(p) => {
                // A qualified `Enum::Variant` unit variant.
                if let Some((enm, variant)) = self.enum_variant_of(p) {
                    Ok(Value::Enum {
                        enm,
                        variant,
                        payload: Payload::Unit,
                    })
                } else {
                    Err(Signal::Error("unsupported path expression".into()))
                }
            }
            ExprKind::Unary(op, inner) => {
                let v = self.eval(inner)?;
                self.unary(*op, v)
            }
            ExprKind::Binary(op, a, b) => self.binary(*op, a, b),
            ExprKind::Assign(op, lhs, rhs) => {
                let rv = self.eval(rhs)?;
                let newv = match op {
                    None => rv,
                    Some(binop) => {
                        let cur = self.eval(lhs)?;
                        apply_arith(*binop, cur, rv).map_err(Signal::Error)?
                    }
                };
                self.assign(lhs, newv)?;
                Ok(Value::Unit)
            }
            ExprKind::Block(b) | ExprKind::Unsafe(b) => self.eval_block(b),
            ExprKind::If(ifx) => {
                let cond = self.eval(&ifx.cond)?;
                if self.is_true(cond, &ifx.cond)? {
                    self.eval_block(&ifx.then_branch)
                } else if let Some(else_e) = &ifx.else_branch {
                    self.eval(else_e)
                } else {
                    Ok(Value::Unit)
                }
            }
            ExprKind::While { cond, body } => {
                loop {
                    let c = self.eval(cond)?;
                    if !self.is_true(c, cond)? {
                        break;
                    }
                    match self.eval_block(body) {
                        Ok(_) => {}
                        Err(Signal::Break(_)) => break,
                        Err(Signal::Continue) => continue,
                        Err(other) => return Err(other),
                    }
                }
                Ok(Value::Unit)
            }
            ExprKind::Loop(body) => loop {
                match self.eval_block(body) {
                    Ok(_) => {}
                    Err(Signal::Break(v)) => return Ok(v),
                    Err(Signal::Continue) => continue,
                    Err(other) => return Err(other),
                }
            },
            ExprKind::For { pat, iter, body } => self.eval_for(pat, iter, body),
            ExprKind::Match { scrutinee, arms } => {
                let v = self.eval(scrutinee)?;
                for arm in arms {
                    self.scopes.push(HashMap::new());
                    let matched = self.pat_matches(&arm.pat, &v)?;
                    let guard_ok = if matched {
                        match &arm.guard {
                            Some(g) => self.eval(g)?.truthy().unwrap_or(false),
                            None => true,
                        }
                    } else {
                        false
                    };
                    if guard_ok {
                        let r = self.eval(&arm.body);
                        self.scopes.pop();
                        return r;
                    }
                    self.scopes.pop();
                }
                Err(Signal::Error("no match arm matched the value".into()))
            }
            ExprKind::Call { callee, args, .. } => self.eval_call(callee, args),
            ExprKind::Tuple(items) => {
                let vals: Result<Vec<_>, _> = items.iter().map(|e| self.eval(e)).collect();
                Ok(Value::Tuple(vals?))
            }
            ExprKind::Array(items) => {
                let vals: Result<Vec<_>, _> = items.iter().map(|e| self.eval(e)).collect();
                Ok(Value::Array(vals?))
            }
            ExprKind::ArrayRepeat { value, count } => {
                let v = self.eval(value)?;
                let n = match self.eval(count)? {
                    Value::Int(n) if n >= 0 => n as usize,
                    _ => {
                        return Err(Signal::Error(
                            "array repeat count must be a non-negative int".into(),
                        ))
                    }
                };
                Ok(Value::Array(vec![v; n]))
            }
            ExprKind::Index { base, index } => {
                let b = self.eval(base)?;
                let i = self.eval(index)?;
                index_value(b, i).map_err(Signal::Error)
            }
            ExprKind::Field { base, field } => {
                let b = self.eval(base)?;
                field_value(b, field).map_err(Signal::Error)
            }
            ExprKind::Struct { path, fields, base } => {
                self.eval_struct(path, fields, base.as_deref())
            }
            ExprKind::Return(opt) => {
                let v = match opt {
                    Some(e) => self.eval(e)?,
                    None => Value::Unit,
                };
                Err(Signal::Return(v))
            }
            ExprKind::Break(opt) => {
                let v = match opt {
                    Some(e) => self.eval(e)?,
                    None => Value::Unit,
                };
                Err(Signal::Break(v))
            }
            ExprKind::Continue => Err(Signal::Continue),
            ExprKind::Pipe { value, func } => {
                // `x |> f(a)` == `f(x, a)`; `x |> f` == `f(x)`.
                let piped = self.eval(value)?;
                match &func.kind {
                    ExprKind::Call { callee, args, .. } => {
                        let mut argv = vec![piped];
                        for a in args {
                            argv.push(self.eval(&a.value)?);
                        }
                        self.dispatch_call(callee, argv)
                    }
                    // `x |> f` — f is a callee (fn name or closure expr).
                    _ => self.dispatch_call(func, vec![piped]),
                }
            }
            ExprKind::Closure { params, body } => {
                // Capture the currently-visible bindings by value.
                let mut env = BTreeMap::new();
                for scope in &self.scopes {
                    for (k, v) in scope {
                        env.insert(k.clone(), v.clone());
                    }
                }
                let names = params
                    .iter()
                    .filter_map(|p| match p {
                        aurora_ast::Param::Normal { name, .. } => Some(name.name.clone()),
                        aurora_ast::Param::SelfParam { .. } => None,
                    })
                    .collect();
                Ok(Value::Closure {
                    params: names,
                    body: Box::new((**body).clone()),
                    env,
                })
            }
            ExprKind::Spawn(args) => {
                let mut comps = Vec::with_capacity(args.len());
                for a in args {
                    comps.push(self.eval(&a.value)?);
                }
                Ok(Value::Entity(self.world.spawn(comps)))
            }
            ExprKind::Despawn(inner) => {
                match self.eval(inner)? {
                    Value::Entity(id) => self.world.despawn(id),
                    other => {
                        return Err(Signal::Error(format!(
                            "despawn expects an entity, got {}",
                            other.type_name()
                        )))
                    }
                }
                Ok(Value::Unit)
            }
            // `x as T`. Matches the compiled backend exactly: a float-to-int
            // cast SATURATES (Cranelift's `fcvt_to_sint_sat`) rather than
            // wrapping or trapping, and every integer width is the same i64
            // because neither backend honours narrower ones yet.
            ExprKind::Cast(inner, ty) => {
                let v = self.eval(inner)?;
                let target = type_name_of(&ty.kind);
                Ok(match (target.as_str(), v) {
                    ("f64" | "f32", v) => Value::Float(cast_to_f64(&v)?),
                    ("bool", v) => Value::Bool(cast_to_i64(&v)? != 0),
                    ("char", v) => Value::Char(
                        u32::try_from(cast_to_i64(&v)?)
                            .ok()
                            .and_then(char::from_u32)
                            .unwrap_or('\u{fffd}'),
                    ),
                    ("str" | "String", v) => Value::Str(v.to_string()),
                    (_, v) => Value::Int(cast_to_i64(&v)? as i128),
                })
            }
            // `e?`: the success payload, or an early return of the whole value.
            // Variant index 0 is the success variant, which is the rule the
            // compiled backend's `tr_try` applies to the same enums.
            ExprKind::Try(inner) => {
                let v = self.eval(inner)?;
                let Value::Enum {
                    enm,
                    variant,
                    payload,
                } = v
                else {
                    return Err(Signal::Error(format!(
                        "`?` applies only to enum (Result/Option) values, got {}",
                        v.type_name()
                    )));
                };
                let ok = self
                    .enum_order
                    .get(&enm)
                    .and_then(|vs| vs.first())
                    .map(|first| first == &variant)
                    .ok_or_else(|| Signal::Error(format!("`?` on unknown enum `{enm}`")))?;
                if !ok {
                    return Err(Signal::Return(Value::Enum {
                        enm,
                        variant,
                        payload,
                    }));
                }
                Ok(match payload {
                    Payload::Tuple(mut items) if !items.is_empty() => items.remove(0),
                    Payload::Struct(map) => map.into_values().next().unwrap_or(Value::Unit),
                    _ => Value::Unit,
                })
            }
            other => Err(Signal::Error(format!(
                "unsupported expression: {}",
                describe(other)
            ))),
        }
    }

    fn eval_for(&mut self, pat: &Pat, iter: &Expr, body: &Block) -> EvalResult {
        if let ExprKind::Query(q) = &iter.kind {
            return self.eval_query_loop(pat, q, body);
        }
        let items: Vec<Value> = match &iter.kind {
            ExprKind::Range {
                start,
                end,
                inclusive,
            } => {
                let s = match start.as_ref().map(|e| self.eval(e)).transpose()? {
                    Some(Value::Int(n)) => n,
                    _ => return Err(Signal::Error("range start must be an int".into())),
                };
                let e = match end.as_ref().map(|e| self.eval(e)).transpose()? {
                    Some(Value::Int(n)) => n,
                    _ => return Err(Signal::Error("range end must be an int".into())),
                };
                let hi = if *inclusive { e + 1 } else { e };
                (s..hi).map(Value::Int).collect()
            }
            _ => match self.eval(iter)? {
                Value::Array(items) => items,
                other => {
                    return Err(Signal::Error(format!(
                        "cannot iterate a {} (interpreter supports ranges and arrays)",
                        other.type_name()
                    )))
                }
            },
        };

        for item in items {
            self.scopes.push(HashMap::new());
            let bound = self.bind_pat(pat, item);
            if let Err(e) = bound {
                self.scopes.pop();
                return Err(e);
            }
            let r = self.eval_block_inner(body);
            self.scopes.pop();
            match r {
                Ok(_) => {}
                Err(Signal::Break(_)) => break,
                Err(Signal::Continue) => continue,
                Err(other) => return Err(other),
            }
        }
        Ok(Value::Unit)
    }

    /// Execute a `for <pat> in query<...> { body }` over the world: match
    /// entities holding the required components, bind the pattern, run the body,
    /// then write back any `&mut` components.
    fn eval_query_loop(&mut self, pat: &Pat, q: &QueryExpr, body: &Block) -> EvalResult {
        // Classify terms.
        struct DataTerm {
            comp: Option<String>, // None for Entity
            write: bool,
        }
        let mut required: Vec<String> = Vec::new();
        let mut excluded: Vec<String> = Vec::new();
        let mut data: Vec<DataTerm> = Vec::new();
        for term in &q.terms {
            match term {
                QTerm::Read(p) => {
                    let c = comp_name(p);
                    required.push(c.clone());
                    data.push(DataTerm {
                        comp: Some(c),
                        write: false,
                    });
                }
                QTerm::Write(p) => {
                    let c = comp_name(p);
                    required.push(c.clone());
                    data.push(DataTerm {
                        comp: Some(c),
                        write: true,
                    });
                }
                QTerm::OptRead(p) => data.push(DataTerm {
                    comp: Some(comp_name(p)),
                    write: false,
                }),
                QTerm::OptWrite(p) => data.push(DataTerm {
                    comp: Some(comp_name(p)),
                    write: true,
                }),
                QTerm::Entity => data.push(DataTerm {
                    comp: None,
                    write: false,
                }),
                QTerm::With(p) => required.push(comp_name(p)),
                QTerm::Without(p) => excluded.push(comp_name(p)),
            }
        }

        let bindings = pattern_bindings(pat);

        // `of who` - ONE entity. Read HERE, before the loop opens, because it
        // names an entity in the ENCLOSING scope rather than the row about to be
        // bound. The membership test below is unchanged: a keyed query is the
        // same query, asked about one candidate instead of all of them.
        let keyed: Option<u64> = match &q.key {
            Some(k) => match self.eval(k)? {
                Value::Int(n) => Some(n as u64),
                other => {
                    return Err(Signal::Error(format!(
                        "a query is keyed on an entity, not a {}",
                        other.type_name()
                    )))
                }
            },
            None => None,
        };

        // Snapshot matching entity ids first (body may spawn/despawn).
        let matches: Vec<u64> = self
            .world
            .entities
            .iter()
            .copied()
            .filter(|&id| keyed.map_or(true, |k| k == id))
            .filter(|&id| {
                required.iter().all(|c| self.world.has(c, id))
                    && !excluded.iter().any(|c| self.world.has(c, id))
            })
            .collect();

        let filter = q.filter.clone();
        let alias_base = self.aliases.len();

        for id in matches {
            // AN ENTITY THAT HAS STOPPED QUALIFYING SINCE THE LOOP OPENED IS
            // SKIPPED, exactly as the compiled loop's liveness byte makes it
            // skip.
            //
            // The match set is fixed when the loop opens - that is what makes
            // spawning during iteration harmless - but LOSING qualification is
            // not symmetric. Without this the body's own `despawn(e)` left the
            // loop still visiting the corpse, and the write-back below then
            // re-created its components: an entity that had been killed came
            // back with one component and no others.
            //
            // Three ways to stop qualifying, and all three are checked here
            // because all three are checked natively: the entity is gone, it
            // has lost a required component, or it has GAINED an excluded one.
            if !self.world.alive(id)
                || !required.iter().all(|c| self.world.has(c, id))
                || excluded.iter().any(|c| self.world.has(c, id))
            {
                continue;
            }

            self.scopes.push(HashMap::new());
            let depth = self.scopes.len() - 1;
            // Bind each data term to its pattern position.
            for (i, term) in data.iter().enumerate() {
                let value = match &term.comp {
                    Some(c) => self.world.get(c, id).unwrap_or(Value::Unit),
                    None => Value::Entity(id),
                };
                if let Some(Some(name)) = bindings.get(i) {
                    self.bind(name, value);
                    // A `&mut T` binding stands for the row itself, so every
                    // assignment through it goes into the world as it happens.
                    if term.write {
                        if let Some(c) = &term.comp {
                            self.aliases.push(CompAlias {
                                scope: depth,
                                name: name.clone(),
                                comp: c.clone(),
                                id,
                            });
                        }
                    }
                }
            }

            // Optional `where` filter.
            let run = match &filter {
                Some(f) => match self.eval(f) {
                    Ok(v) => v.truthy().unwrap_or(true),
                    Err(e) => {
                        self.scopes.pop();
                        self.aliases.truncate(alias_base);
                        return Err(e);
                    }
                },
                None => true,
            };

            let mut flow = Ok(Value::Unit);
            if run {
                flow = self.eval_block_inner(body);
            }

            self.scopes.pop();
            // This iteration's aliases die with the scope that held them.
            self.aliases.truncate(alias_base);

            match flow {
                Ok(_) => {}
                Err(Signal::Break(_)) => break,
                Err(Signal::Continue) => continue,
                Err(other) => return Err(other),
            }
        }
        Ok(Value::Unit)
    }

    fn eval_call(&mut self, callee: &Expr, args: &[aurora_ast::Arg]) -> EvalResult {
        // `detach(e, C, ..)` NAMES its components, so they must not be evaluated.
        //
        // Handled here rather than in `dispatch_call`, which receives an
        // already-evaluated argument list: `Shown` as a value is nothing, and
        // evaluating it would fail before the builtin was ever reached. This is
        // the one builtin whose arguments are types.
        if let ExprKind::Path(p) = &callee.kind {
            if p.segments.len() == 1 && p.segments[0].ident.name == "detach" {
                let Some(first) = args.first() else {
                    return Err(Signal::Error("detach needs an entity".into()));
                };
                let Value::Entity(id) = self.eval(&first.value)? else {
                    return Err(Signal::Error("detach expects an entity first".into()));
                };
                for a in &args[1..] {
                    let ExprKind::Path(cp) = &a.value.kind else {
                        return Err(Signal::Error(
                            "detach names a component type, not a value".into(),
                        ));
                    };
                    let Some(seg) = cp.segments.last() else {
                        return Err(Signal::Error("detach was given an empty path".into()));
                    };
                    let name = seg.ident.name.clone();
                    self.world.take(id, &name);
                }
                return Ok(Value::Entity(id));
            }
        }
        let mut argv = Vec::with_capacity(args.len());
        for a in args {
            argv.push(self.eval(&a.value)?);
        }
        self.dispatch_call(callee, argv)
    }

    /// Dispatch a call given an already-evaluated argument list. Shared by
    /// direct calls and the pipe operator.
    fn dispatch_call(&mut self, callee: &Expr, argv: Vec<Value>) -> EvalResult {
        // Method call `recv.method(args)`: resolve against `impl` blocks by the
        // receiver's runtime type; otherwise the field may hold a closure.
        if let ExprKind::Field {
            base,
            field: FieldAccess::Named(m),
        } = &callee.kind
        {
            let recv = self.eval(base)?;
            if let Some(ty) = value_type_name(&recv) {
                if let Some(method) = self.methods.get(&(ty, m.name.clone())).copied() {
                    return self.call_method(method, recv, argv);
                }
            }
            let field = field_value(recv, &FieldAccess::Named(m.clone())).map_err(Signal::Error)?;
            return self.invoke_value(field, argv);
        }

        // A qualified `Enum::Variant(args)` tuple-variant constructor.
        if let ExprKind::Path(p) = &callee.kind {
            if let Some((enm, variant)) = self.enum_variant_of(p) {
                return Ok(Value::Enum {
                    enm,
                    variant,
                    payload: Payload::Tuple(argv),
                });
            }
        }

        // A single-name callee may be a builtin, a top-level fn, or a local
        // binding holding a closure.
        let name = match &callee.kind {
            ExprKind::Path(p) if p.is_single() => Some(p.segments[0].ident.name.clone()),
            _ => None,
        };

        if name.is_none() {
            // Indirect call: the callee expression must evaluate to a closure.
            let v = self.eval(callee)?;
            return self.invoke_value(v, argv);
        }
        let name = name.unwrap();

        match name.as_str() {
            "print" | "println" => {
                let line: Vec<String> = argv.iter().map(|v| v.to_string()).collect();
                self.output.push_str(&line.join(" "));
                if name == "println" {
                    self.output.push('\n');
                }
                Ok(Value::Unit)
            }
            "assert" | "debug_assert" => match argv.first() {
                Some(Value::Bool(true)) => Ok(Value::Unit),
                Some(Value::Bool(false)) => Err(Signal::Error("assertion failed".into())),
                _ => Err(Signal::Error("assert expects a bool".into())),
            },
            // This backend is a tool, not a build: it has no cranelift flags to
            // set and no overflow trapping, so it answers what it actually is.
            "is_debug" => Ok(Value::Bool(false)),
            // ECS builtins. `spawn`/`despawn` are ordinary call syntax in the
            // surface language (not keywords), so they're dispatched here.
            "spawn" => Ok(Value::Entity(self.world.spawn(argv))),
            "attach" => {
                let mut it = argv.into_iter();
                match it.next() {
                    Some(Value::Entity(id)) => {
                        for c in it {
                            self.world.give(id, c);
                        }
                        Ok(Value::Entity(id))
                    }
                    _ => Err(Signal::Error("attach expects an entity first".into())),
                }
            }
            "entity_alive" => match argv.into_iter().next() {
                Some(Value::Entity(id)) => Ok(Value::Int(if self.world.alive(id) { 1 } else { 0 })),
                _ => Err(Signal::Error("entity_alive expects an entity".into())),
            },
            "despawn" => match argv.into_iter().next() {
                Some(Value::Entity(id)) => {
                    self.world.despawn(id);
                    Ok(Value::Unit)
                }
                _ => Err(Signal::Error("despawn expects an entity".into())),
            },
            // The engine loop isn't modelled in the interpreter, so these drive
            // the world manually.
            "run_systems" => {
                let systems: Vec<&SystemDecl> = self.systems.clone();
                for sys in systems {
                    self.run_system(sys)?;
                }
                Ok(Value::Unit)
            }
            // Builtin graphics — an Aurora program drives the CPU rasterizer.
            "framebuffer" => {
                let w = int_arg(&argv, 0).max(0) as u32;
                let h = int_arg(&argv, 1).max(0) as u32;
                self.gfx = Some(aurora_gfx::Framebuffer::new(w, h));
                Ok(Value::Unit)
            }
            "clear" => {
                // `erase`, not `clear`: the builtin means "clear to this colour,
                // TRANSPARENT". That semantic lives on Framebuffer so this back
                // end and the compiled runtime cannot disagree about it - they
                // already had, this one clearing opaque while the runtime erased,
                // so the same program composited a HUD differently depending on
                // which back end ran it.
                let c = color_arg(&argv, 0);
                if let Some(fb) = &mut self.gfx {
                    fb.erase(c);
                }
                Ok(Value::Unit)
            }
            "pixel_alpha" => {
                let (x, y) = (int_arg(&argv, 0) as i32, int_arg(&argv, 1) as i32);
                let c = color_arg(&argv, 2);
                let a = int_arg(&argv, 5).clamp(0, 255) as u8;
                if let Some(fb) = &mut self.gfx {
                    fb.set(x, y, aurora_gfx::Color::rgba(c.r, c.g, c.b, a));
                }
                Ok(Value::Unit)
            }
            "fill_rect_alpha" => {
                let (x, y) = (int_arg(&argv, 0), int_arg(&argv, 1));
                let (w, h) = (int_arg(&argv, 2), int_arg(&argv, 3));
                let c = color_arg(&argv, 4);
                let a = int_arg(&argv, 7).clamp(0, 255) as u8;
                if let Some(fb) = &mut self.gfx {
                    fb.fill_rect(x, y, w, h, aurora_gfx::Color::rgba(c.r, c.g, c.b, a));
                }
                Ok(Value::Unit)
            }
            "pixel" => {
                let (x, y) = (int_arg(&argv, 0) as i32, int_arg(&argv, 1) as i32);
                let c = color_arg(&argv, 2);
                if let Some(fb) = &mut self.gfx {
                    fb.set(x, y, c);
                }
                Ok(Value::Unit)
            }
            "triangle" => {
                let p = [
                    [int_arg(&argv, 0) as f32, int_arg(&argv, 1) as f32],
                    [int_arg(&argv, 2) as f32, int_arg(&argv, 3) as f32],
                    [int_arg(&argv, 4) as f32, int_arg(&argv, 5) as f32],
                ];
                let c = color_arg(&argv, 6);
                if let Some(fb) = &mut self.gfx {
                    fb.triangle(p, [c, c, c]);
                }
                Ok(Value::Unit)
            }
            "fb_get" => {
                // Packed 0xRRGGBB of the pixel — lets programs inspect the image.
                let (x, y) = (int_arg(&argv, 0) as u32, int_arg(&argv, 1) as u32);
                let packed = match &self.gfx {
                    Some(fb) if x < fb.width() && y < fb.height() => {
                        let c = fb.get(x, y);
                        ((c.r as i128) << 16) | ((c.g as i128) << 8) | c.b as i128
                    }
                    _ => 0,
                };
                Ok(Value::Int(packed))
            }
            "save_ppm" => {
                let path = match argv.first() {
                    Some(Value::Str(s)) => s.clone(),
                    _ => return Err(Signal::Error("save_ppm expects a path string".into())),
                };
                match &self.gfx {
                    Some(fb) => std::fs::write(&path, fb.to_ppm())
                        .map(|_| Value::Unit)
                        .map_err(|e| Signal::Error(format!("save_ppm: {e}"))),
                    None => Err(Signal::Error(
                        "no framebuffer; call framebuffer(w, h) first".into(),
                    )),
                }
            }
            // Math builtins (games need real math). Float-returning unless the
            // inputs are all integers for abs/min/max.
            "sqrt" => Ok(Value::Float(f64_arg(&argv, 0).sqrt())),
            "sin" => Ok(Value::Float(f64_arg(&argv, 0).sin())),
            "cos" => Ok(Value::Float(f64_arg(&argv, 0).cos())),
            "tan" => Ok(Value::Float(f64_arg(&argv, 0).tan())),
            "floor" => Ok(Value::Float(f64_arg(&argv, 0).floor())),
            "ceil" => Ok(Value::Float(f64_arg(&argv, 0).ceil())),
            // round-half-to-even, matching the native backend's `nearest`.
            "round" => Ok(Value::Float(f64_arg(&argv, 0).round_ties_even())),
            "pow" => Ok(Value::Float(f64_arg(&argv, 0).powf(f64_arg(&argv, 1)))),
            // Same i64 truncation as `-x`: `abs(i64::MIN)` is i64::MIN.
            "abs" => Ok(match argv.first() {
                Some(Value::Int(n)) => Value::Int((*n as i64).wrapping_abs() as i128),
                v => Value::Float(v.map(|v| as_f64(v).abs()).unwrap_or(0.0)),
            }),
            "min" | "max" => {
                let is_max = name == "max";
                Ok(match (argv.first(), argv.get(1)) {
                    (Some(Value::Int(a)), Some(Value::Int(b))) => {
                        Value::Int(if is_max { *a.max(b) } else { *a.min(b) })
                    }
                    _ => {
                        let (a, b) = (f64_arg(&argv, 0), f64_arg(&argv, 1));
                        Value::Float(if is_max { a.max(b) } else { a.min(b) })
                    }
                })
            }
            // Integral in, integral out - the same rule `min`/`max` follow two
            // arms above. This one asked `f64_arg` for all three and always
            // answered a float, so `clamp(9,0,5)` was 5.0 here and 5 natively.
            "clamp" => Ok(match (argv.first(), argv.get(1), argv.get(2)) {
                (Some(Value::Int(v)), Some(Value::Int(lo)), Some(Value::Int(hi))) => {
                    Value::Int(*v.max(lo).min(hi))
                }
                _ => {
                    let (v, lo, hi) = (f64_arg(&argv, 0), f64_arg(&argv, 1), f64_arg(&argv, 2));
                    Value::Float(v.clamp(lo, hi))
                }
            }),
            // Integer bitwise ops (the native backend has these; the bundled
            // stdlib `rgb`/`red`/... call them, so the interpreter needs them too).
            "band" | "bor" | "bxor" | "shl" | "shr" => {
                let a = int_arg(&argv, 0);
                let b = int_arg(&argv, 1);
                let r = match name.as_str() {
                    "band" => a & b,
                    "bor" => a | b,
                    "bxor" => a ^ b,
                    "shl" => a.wrapping_shl(b as u32),
                    _ => a.wrapping_shr(b as u32),
                };
                Ok(Value::Int(r as i128))
            }
            "bnot" => Ok(Value::Int(!int_arg(&argv, 0) as i128)),
            "str" => Ok(Value::Str(
                argv.first().map(|v| v.to_string()).unwrap_or_default(),
            )),
            // BYTES, not chars. The two backends disagreed (`len("héllo")` was 6
            // natively and 5 here) and the doc row said neither; bytes is what
            // the compiled backend, `json_len` and `char_at`/`substr` all already
            // mean, so it is the one that makes the rest consistent. Now stated
            // in docs/04-stdlib-and-builtins.md.
            "len" => Ok(Value::Int(match argv.first() {
                Some(Value::Array(v)) | Some(Value::Tuple(v)) => v.len() as i128,
                Some(Value::Str(s)) => s.len() as i128,
                _ => 0,
            })),
            // The three string builtins below were table rows with no arm here:
            // `is_builtin("substr")` said yes, codegen lowered it, and this
            // interpreter fell through to `call_named` and reported "call to
            // unknown function" - the same words it uses for a genuine typo.
            //
            // Written from `aurora-runtime`'s versions rather than from the
            // obvious Rust idiom, because the obvious idiom is chars and the
            // compiled backend is BYTES. `len` above already committed to that
            // and says why; these are the two it names.
            //
            // `aurora_str_char_at`: -1 outside the string, else the byte at it.
            "char_at" => Ok(Value::Int(match (argv.first(), argv.get(1)) {
                (Some(Value::Str(s)), Some(Value::Int(i))) => {
                    if *i < 0 || *i >= s.len() as i128 {
                        -1
                    } else {
                        s.as_bytes()[*i as usize] as i128
                    }
                }
                _ => -1,
            })),
            // `aurora_str_substr`: start clamped into the string, end clamped to
            // its length - a range past the end is empty, never a panic.
            //
            // One honest difference: natively the result is raw bytes, so a cut
            // through a multi-byte character yields invalid UTF-8. A `Value::Str`
            // is a Rust `String` and cannot hold that, so the cut is replaced
            // rather than reproduced. Both agree for any ASCII input and for any
            // cut on a character boundary.
            "substr" => Ok(Value::Str(match (argv.first(), argv.get(1), argv.get(2)) {
                (Some(Value::Str(s)), Some(Value::Int(start)), Some(Value::Int(n))) => {
                    let bytes = s.as_bytes();
                    let len = bytes.len() as i128;
                    let start = (*start).clamp(0, len);
                    let end = (start + (*n).max(0)).min(len);
                    String::from_utf8_lossy(&bytes[start as usize..end as usize]).into_owned()
                }
                _ => String::new(),
            })),
            // `aurora_str_starts_with`: a byte-slice prefix test. Rust's
            // `str::starts_with` agrees with it for UTF-8, so either spelling is
            // correct here; the byte one is written to match the runtime.
            "starts_with" => Ok(Value::Int(match (argv.first(), argv.get(1)) {
                (Some(Value::Str(hay)), Some(Value::Str(needle))) => {
                    hay.as_bytes().starts_with(needle.as_bytes()) as i128
                }
                _ => 0,
            })),
            "entity_count" => Ok(Value::Int(self.world.entities.len() as i128)),
            "world_clear" => {
                self.world.clear();
                Ok(Value::Unit)
            }
            _ => {
                // A top-level function, or a local binding holding a closure.
                if self.fns.contains_key(&name) {
                    self.call_named(&name, argv)
                } else if let Some(v @ Value::Closure { .. }) = self.lookup(&name) {
                    self.invoke_value(v, argv)
                } else {
                    self.call_named(&name, argv) // reports "unknown function"
                }
            }
        }
    }

    /// Call an `impl` method with `recv` bound to `self`.
    fn call_method(&mut self, method: &FnDecl, recv: Value, argv: Vec<Value>) -> EvalResult {
        let Some(body) = &method.body else {
            return Err(Signal::Error(format!(
                "method `{}` has no body",
                method.name.name
            )));
        };
        let mut frame = HashMap::new();
        frame.insert("self".to_string(), recv);
        let mut ai = argv.into_iter();
        for p in &method.params {
            if let aurora_ast::Param::Normal { name, .. } = p {
                frame.insert(name.name.clone(), ai.next().unwrap_or(Value::Unit));
            }
        }
        let result = self.in_frame(frame, |me| me.eval_block(body));
        match result {
            Ok(v) | Err(Signal::Return(v)) => Ok(v),
            Err(other) => Err(other),
        }
    }

    /// Invoke a value as a function (it must be a closure).
    fn invoke_value(&mut self, callee: Value, argv: Vec<Value>) -> EvalResult {
        let Value::Closure { params, body, env } = callee else {
            return Err(Signal::Error(format!(
                "value of type {} is not callable",
                callee.type_name()
            )));
        };
        let mut frame: HashMap<String, Value> = env.into_iter().collect();
        for (p, v) in params.iter().zip(argv) {
            frame.insert(p.clone(), v);
        }
        let result = self.in_frame(frame, |me| me.eval(&body));
        match result {
            Ok(v) | Err(Signal::Return(v)) => Ok(v),
            Err(other) => Err(other),
        }
    }

    /// Run one system body once, with its parameters bound to `Unit` (the
    /// interpreter has no resource/time providers yet).
    fn run_system(&mut self, sys: &SystemDecl) -> Result<(), Signal> {
        let mut frame = HashMap::new();
        for p in &sys.params {
            frame.insert(p.name.name.clone(), Value::Unit);
        }
        let result = self.in_frame(frame, |me| me.eval_block(&sys.body));
        match result {
            Ok(_) | Err(Signal::Return(_)) => Ok(()),
            Err(other) => Err(other),
        }
    }

    fn eval_struct(
        &mut self,
        path: &aurora_ast::Path,
        fields: &[aurora_ast::FieldInit],
        base: Option<&Expr>,
    ) -> EvalResult {
        let enum_variant = self.enum_variant_of(path);
        let name = path
            .segments
            .last()
            .map(|s| s.ident.name.clone())
            .unwrap_or_default();
        let mut map = BTreeMap::new();
        if let Some(b) = base {
            if let Value::Struct(_, base_fields) = self.eval(b)? {
                map = base_fields;
            }
        }
        for f in fields {
            let v = match &f.value {
                Some(e) => self.eval(e)?,
                None => self
                    .lookup(&f.name.name)
                    .ok_or_else(|| Signal::Error(format!("unknown name `{}`", f.name.name)))?,
            };
            map.insert(f.name.name.clone(), v);
        }
        // Declared defaults fill whatever is still missing - after the literal's
        // own fields and after `..base`, because both are more specific than a
        // default written on the declaration.
        let defaults = self.struct_defaults.get(&name).cloned().unwrap_or_default();
        for (fname, dexpr) in defaults {
            if let std::collections::btree_map::Entry::Vacant(slot) = map.entry(fname) {
                let v = self.eval(dexpr)?;
                slot.insert(v);
            }
        }
        match enum_variant {
            Some((enm, variant)) => Ok(Value::Enum {
                enm,
                variant,
                payload: Payload::Struct(map),
            }),
            None => Ok(Value::Struct(name, map)),
        }
    }

    /// If `path` is a qualified `Enum::Variant` for a known enum, return the
    /// `(enum, variant)` names.
    fn enum_variant_of(&self, path: &aurora_ast::Path) -> Option<(String, String)> {
        if path.segments.len() == 2 {
            let a = &path.segments[0].ident.name;
            let b = &path.segments[1].ident.name;
            if self.enums.get(a).is_some_and(|vs| vs.contains(b)) {
                return Some((a.clone(), b.clone()));
            }
        }
        None
    }

    /// Try to match `value` against `pat`, binding names into the current scope
    /// on (partial) success. Returns whether the whole pattern matched.
    fn pat_matches(&mut self, pat: &Pat, value: &Value) -> Result<bool, Signal> {
        match &pat.kind {
            PatKind::Wild | PatKind::Rest => Ok(true),
            PatKind::Binding { name, sub } => {
                self.bind(&name.name, value.clone());
                match sub {
                    Some(s) => self.pat_matches(s, value),
                    None => Ok(true),
                }
            }
            PatKind::Lit(expr) => {
                let lit = self.eval(expr)?;
                Ok(&lit == value)
            }
            PatKind::Tuple(pats) => match value {
                Value::Tuple(vals) if vals.len() == pats.len() => {
                    for (p, v) in pats.iter().zip(vals) {
                        if !self.pat_matches(p, v)? {
                            return Ok(false);
                        }
                    }
                    Ok(true)
                }
                _ => Ok(false),
            },
            PatKind::Struct { path, fields, .. } => {
                // Field map of a struct value, or an enum struct-variant payload.
                let ev = self.enum_variant_of(path);
                let map = match (value, &ev) {
                    (Value::Struct(name, map), None)
                        if Some(name.as_str())
                            == path.segments.last().map(|s| s.ident.name.as_str()) =>
                    {
                        map.clone()
                    }
                    (
                        Value::Enum {
                            enm,
                            variant,
                            payload: Payload::Struct(map),
                        },
                        Some((e, v)),
                    ) if enm == e && variant == v => map.clone(),
                    _ => return Ok(false),
                };
                for fp in fields {
                    let Some(fv) = map.get(&fp.name.name) else {
                        return Ok(false);
                    };
                    match &fp.pat {
                        Some(p) => {
                            if !self.pat_matches(p, &fv.clone())? {
                                return Ok(false);
                            }
                        }
                        None => self.bind(&fp.name.name, fv.clone()),
                    }
                }
                Ok(true)
            }
            PatKind::Path(p) => {
                // Qualified unit variant, e.g. `Color::Red`.
                match (self.enum_variant_of(p), value) {
                    (Some((e, v)), Value::Enum { enm, variant, .. }) => {
                        Ok(enm == &e && variant == &v)
                    }
                    _ => Ok(false),
                }
            }
            PatKind::TupleStruct { path, elems } => match (self.enum_variant_of(path), value) {
                (
                    Some((e, v)),
                    Value::Enum {
                        enm,
                        variant,
                        payload: Payload::Tuple(vals),
                    },
                ) if enm == &e && variant == &v && vals.len() == elems.len() => {
                    for (p, val) in elems.iter().zip(vals.clone()) {
                        if !self.pat_matches(p, &val)? {
                            return Ok(false);
                        }
                    }
                    Ok(true)
                }
                _ => Ok(false),
            },
            PatKind::Error => Ok(false),
        }
    }

    // --- assignment ----------------------------------------------------------

    fn assign(&mut self, lhs: &Expr, newv: Value) -> Result<(), Signal> {
        let (root, accessors) = self.place(lhs)?;
        let slot = self.var_mut(&root)?;
        let mut cur = slot;
        for acc in &accessors {
            cur = match (cur, acc) {
                (Value::Struct(_, m), Acc::Field(f)) => m
                    .get_mut(f)
                    .ok_or_else(|| Signal::Error(format!("no field `{f}`")))?,
                (Value::Tuple(items), Acc::Index(i)) | (Value::Array(items), Acc::Index(i)) => {
                    items
                        .get_mut(*i)
                        .ok_or_else(|| Signal::Error("index out of bounds".into()))?
                }
                _ => return Err(Signal::Error("invalid assignment target".into())),
            };
        }
        *cur = newv;
        self.write_through(&root);
        Ok(())
    }

    /// If `root` names a `&mut T` binding of an open query loop, put the value
    /// it now holds back into the component row it stands for.
    ///
    /// The compiled loop needs no such step: its binding IS the row's address.
    /// This is what makes the two backends agree about when a write lands -
    /// immediately, rather than after the body has finished.
    ///
    /// It writes only into a row that still EXISTS. A body that despawns the
    /// entity and then assigns through the binding is writing to storage that
    /// belongs to nobody; natively that lands in a vacated row and is never read
    /// again, and re-creating the component here instead would resurrect part of
    /// an entity the program deliberately killed.
    fn write_through(&mut self, root: &str) {
        // The scope the assignment actually landed in - `var_mut` takes the
        // innermost binding of that name, and so must this.
        let Some(scope) = self.scopes.iter().rposition(|s| s.contains_key(root)) else {
            return;
        };
        let Some(a) = self
            .aliases
            .iter()
            .rev()
            .find(|a| a.scope == scope && a.name == root)
        else {
            return;
        };
        let (comp, id) = (a.comp.clone(), a.id);
        if !self.world.has(&comp, id) {
            return;
        }
        let Some(v) = self.scopes[scope].get(root).cloned() else {
            return;
        };
        self.world.set(&comp, id, v);
    }

    fn place(&mut self, e: &Expr) -> Result<(String, Vec<Acc>), Signal> {
        match &e.kind {
            ExprKind::Path(p) if p.is_single() => {
                Ok((p.segments[0].ident.name.clone(), Vec::new()))
            }
            ExprKind::Field { base, field } => {
                let (root, mut accs) = self.place(base)?;
                accs.push(match field {
                    FieldAccess::Named(id) => Acc::Field(id.name.clone()),
                    FieldAccess::Index(i) => Acc::Index(*i as usize),
                });
                Ok((root, accs))
            }
            ExprKind::Index { base, index } => {
                let idx = match self.eval(index)? {
                    Value::Int(n) if n >= 0 => n as usize,
                    _ => return Err(Signal::Error("index must be a non-negative int".into())),
                };
                let (root, mut accs) = self.place(base)?;
                accs.push(Acc::Index(idx));
                Ok((root, accs))
            }
            _ => Err(Signal::Error("invalid assignment target".into())),
        }
    }

    // --- operators -----------------------------------------------------------

    fn unary(&mut self, op: UnOp, v: Value) -> EvalResult {
        match (op, v) {
            // Wrap at i64, exactly as `apply_arith` does two screens below and
            // as the native backend does. Held as i128, `-i64::MIN` was
            // 9223372036854775808 here and -9223372036854775808 there - a value
            // no i64 can hold, from the same source.
            (UnOp::Neg, Value::Int(n)) => Ok(Value::Int((n as i64).wrapping_neg() as i128)),
            (UnOp::Neg, Value::Float(x)) => Ok(Value::Float(-x)),
            (UnOp::Not, Value::Bool(b)) => Ok(Value::Bool(!b)),
            (op, v) => Err(Signal::Error(format!(
                "cannot apply {op:?} to {}",
                v.type_name()
            ))),
        }
    }

    fn binary(&mut self, op: BinOp, a: &Expr, b: &Expr) -> EvalResult {
        // Short-circuit logical operators.
        if matches!(op, BinOp::And | BinOp::Or) {
            let lv = self.eval(a)?;
            let lb = lv
                .truthy()
                .ok_or_else(|| Signal::Error("logical operator needs a bool".into()))?;
            if op == BinOp::And && !lb {
                return Ok(Value::Bool(false));
            }
            if op == BinOp::Or && lb {
                return Ok(Value::Bool(true));
            }
            let rv = self.eval(b)?;
            let rb = rv
                .truthy()
                .ok_or_else(|| Signal::Error("logical operator needs a bool".into()))?;
            return Ok(Value::Bool(rb));
        }

        let lv = self.eval(a)?;
        let rv = self.eval(b)?;
        match op {
            BinOp::Eq => Ok(Value::Bool(lv == rv)),
            BinOp::Ne => Ok(Value::Bool(lv != rv)),
            BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge => {
                compare(op, lv, rv).map_err(Signal::Error)
            }
            _ => apply_arith(op, lv, rv).map_err(Signal::Error),
        }
    }

    fn is_true(&self, v: Value, _at: &Expr) -> Result<bool, Signal> {
        v.truthy()
            .ok_or_else(|| Signal::Error("condition must be a bool".into()))
    }
}

enum Acc {
    Field(String),
    Index(usize),
}

fn apply_arith(op: BinOp, a: Value, b: Value) -> Result<Value, String> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => {
            // Match the native backend: wrap at i64 (not i128 overflow-panic).
            let (xi, yi) = (x as i64, y as i64);
            let r = match op {
                BinOp::Add => xi.wrapping_add(yi),
                BinOp::Sub => xi.wrapping_sub(yi),
                BinOp::Mul => xi.wrapping_mul(yi),
                BinOp::Div => {
                    if yi == 0 {
                        return Err("division by zero".into());
                    }
                    xi.wrapping_div(yi)
                }
                BinOp::Rem => {
                    if yi == 0 {
                        return Err("remainder by zero".into());
                    }
                    xi.wrapping_rem(yi)
                }
                _ => return Err("not an arithmetic operator".into()),
            };
            Ok(Value::Int(r as i128))
        }
        (Value::Float(x), Value::Float(y)) => Ok(Value::Float(match op {
            BinOp::Add => x + y,
            BinOp::Sub => x - y,
            BinOp::Mul => x * y,
            BinOp::Div => x / y,
            BinOp::Rem => x % y,
            _ => return Err("not an arithmetic operator".into()),
        })),
        (Value::Str(x), Value::Str(y)) if op == BinOp::Add => Ok(Value::Str(x + &y)),
        (a, b) => Err(format!(
            "cannot apply {op:?} to {} and {}",
            a.type_name(),
            b.type_name()
        )),
    }
}

fn compare(op: BinOp, a: Value, b: Value) -> Result<Value, String> {
    let ord = match (&a, &b) {
        (Value::Int(x), Value::Int(y)) => x.partial_cmp(y),
        (Value::Float(x), Value::Float(y)) => x.partial_cmp(y),
        (Value::Char(x), Value::Char(y)) => x.partial_cmp(y),
        (Value::Str(x), Value::Str(y)) => x.partial_cmp(y),
        _ => {
            return Err(format!(
                "cannot compare {} and {}",
                a.type_name(),
                b.type_name()
            ))
        }
    };
    let Some(ord) = ord else {
        return Ok(Value::Bool(false));
    };
    use std::cmp::Ordering::*;
    Ok(Value::Bool(match op {
        BinOp::Lt => ord == Less,
        BinOp::Gt => ord == Greater,
        BinOp::Le => ord != Greater,
        BinOp::Ge => ord != Less,
        _ => false,
    }))
}

fn index_value(base: Value, index: Value) -> Result<Value, String> {
    let i = match index {
        Value::Int(n) if n >= 0 => n as usize,
        _ => return Err("index must be a non-negative int".into()),
    };
    match base {
        Value::Array(items) | Value::Tuple(items) => items
            .into_iter()
            .nth(i)
            .ok_or_else(|| "index out of bounds".into()),
        other => Err(format!("cannot index a {}", other.type_name())),
    }
}

fn field_value(base: Value, field: &FieldAccess) -> Result<Value, String> {
    match (base, field) {
        (Value::Struct(_, fields), FieldAccess::Named(id)) => fields
            .get(&id.name)
            .cloned()
            .ok_or_else(|| format!("no field `{}`", id.name)),
        (Value::Tuple(items), FieldAccess::Index(i)) => items
            .into_iter()
            .nth(*i as usize)
            .ok_or_else(|| "tuple index out of bounds".into()),
        (other, _) => Err(format!("cannot access a field of {}", other.type_name())),
    }
}

/// A numeric value as f64 (0.0 if not numeric).
fn as_f64(v: &Value) -> f64 {
    match v {
        Value::Float(x) => *x,
        Value::Int(n) => *n as f64,
        _ => 0.0,
    }
}

/// Read argument `i` as f64 (0.0 if missing / wrong type).
fn f64_arg(argv: &[Value], i: usize) -> f64 {
    argv.get(i).map(as_f64).unwrap_or(0.0)
}

/// Read argument `i` as an integer (0 if missing / wrong type).
fn int_arg(argv: &[Value], i: usize) -> i64 {
    match argv.get(i) {
        Some(Value::Int(n)) => *n as i64,
        Some(Value::Float(x)) => *x as i64,
        _ => 0,
    }
}

/// Read three consecutive integer args starting at `i` as an RGB color.
fn color_arg(argv: &[Value], i: usize) -> aurora_gfx::Color {
    let ch = |k: usize| int_arg(argv, k).clamp(0, 255) as u8;
    aurora_gfx::Color::rgb(ch(i), ch(i + 1), ch(i + 2))
}

/// The nominal type name of a value, for method resolution.
fn value_type_name(v: &Value) -> Option<String> {
    match v {
        Value::Struct(name, _) => Some(name.clone()),
        Value::Enum { enm, .. } => Some(enm.clone()),
        _ => None,
    }
}

/// The component name a query path refers to (its last segment).
fn comp_name(p: &aurora_ast::Path) -> String {
    p.segments
        .last()
        .map(|s| s.ident.name.clone())
        .unwrap_or_default()
}

/// Positional binding names from a for-loop pattern: `(t, s)` -> [t, s],
/// a single `x` -> [x], `_` -> [None].
fn pattern_bindings(pat: &Pat) -> Vec<Option<String>> {
    match &pat.kind {
        PatKind::Tuple(pats) => pats.iter().map(binding_name).collect(),
        _ => vec![binding_name(pat)],
    }
}

fn binding_name(pat: &Pat) -> Option<String> {
    match &pat.kind {
        PatKind::Binding { name, .. } => Some(name.name.clone()),
        _ => None,
    }
}

fn signal_to_err(s: Signal) -> String {
    match s {
        Signal::Error(e) => e,
        _ => "unexpected control flow at top level".into(),
    }
}

fn describe(kind: &ExprKind) -> &'static str {
    match kind {
        ExprKind::Query(_) => "a bare query (use it as `for .. in query<..>`)",
        ExprKind::Region { .. } => "region allocation (needs the region runtime)",
        ExprKind::Arena { .. } => "an arena block (needs the region runtime)",
        ExprKind::Closure { .. } => "closure",
        ExprKind::Pipe { .. } => "pipe",
        ExprKind::Cast(..) => "cast",
        _ => "this construct",
    }
}

#[cfg(test)]
mod tests;

/// The name a cast's target type is written with (`i64`, `f64`, `bool`, ..).
fn type_name_of(kind: &TypeKind) -> String {
    match kind {
        TypeKind::Path(p) => p
            .segments
            .last()
            .map(|s| s.ident.name.clone())
            .unwrap_or_default(),
        _ => String::new(),
    }
}

/// A cast source as an `i64`, with the compiled backend's saturating
/// float-to-int rule (`fcvt_to_sint_sat`): out-of-range floats clamp to
/// i64::MIN/MAX and NaN becomes 0, rather than wrapping or trapping.
fn cast_to_i64(v: &Value) -> Result<i64, Signal> {
    Ok(match v {
        Value::Int(n) => *n as i64,
        Value::Bool(b) => i64::from(*b),
        Value::Char(c) => *c as u32 as i64,
        Value::Float(x) => {
            if x.is_nan() {
                0
            } else {
                // `as` on f64 -> i64 in Rust is already saturating, which is the
                // same rule Cranelift's `_sat` conversion follows.
                *x as i64
            }
        }
        other => {
            return Err(Signal::Error(format!(
                "cannot cast {} to an integer",
                other.type_name()
            )))
        }
    })
}

/// A cast source as an `f64`.
fn cast_to_f64(v: &Value) -> Result<f64, Signal> {
    Ok(match v {
        Value::Float(x) => *x,
        Value::Int(n) => *n as i64 as f64,
        Value::Bool(b) => f64::from(u8::from(*b)),
        Value::Char(c) => *c as u32 as f64,
        other => {
            return Err(Signal::Error(format!(
                "cannot cast {} to a float",
                other.type_name()
            )))
        }
    })
}
