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
mod exhaustive;

use std::collections::HashMap;

use aurora_ast::{
    AssocKind, BinOp, Block, Expr, ExprKind, ItemKind, Module, Param, Pat, PatKind, QTerm,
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
    /// Generic type-parameter names per struct IN DECLARATION ORDER, so
    /// `Box<i64>`'s argument list can be zipped onto them and substituted into
    /// the field types. The set above answers "is this field generic"; this
    /// answers "which argument is it".
    struct_generic_order: HashMap<String, Vec<String>>,
    /// Every enum the module declares: name -> its variants in declaration
    /// order, with each variant's payload types.
    ///
    /// The checker used to record an enum's NAME and nothing else, which is why
    /// a match arm was compared against `Ty::Error`, a payload bound at a fresh
    /// variable, and `E::A("hello")` on an `A(i64)` variant checked clean and
    /// printed the string's raw pointer back as an integer.
    enums: HashMap<String, EnumDef>,
    /// Variant name -> the enums that declare it, so a pattern or expression
    /// naming a variant can be resolved when the scrutinee's type is known and
    /// reported when it names nothing.
    variant_owner: HashMap<String, Vec<String>>,
    /// `(type name, method name)` -> the method's signature.
    ///
    /// Keyed EXACTLY as `aurora-codegen`'s `env.methods` is - the last path
    /// segment of the impl's self type, plus the method name - so a method the
    /// checker resolves is the method the backend will call. `check` compiling a
    /// different program from `run` is the failure this whole pass exists to
    /// stop.
    methods: HashMap<(String, String), MethodDef>,
    /// The impl self type of the item being checked, so `self` is that type
    /// rather than the opaque nominal name `Self`.
    cur_self_ty: Option<Ty>,
    /// Are we checking a `match` ARM pattern right now?
    ///
    /// A bare single-segment name that happens to be a variant of the
    /// scrutinee's enum is a mis-written variant pattern IN A MATCH ARM, where
    /// it silently becomes a catch-all. In a `let` or a `for`, the same
    /// spelling is an ordinary binding and refusing it would be a false error -
    /// so the check is scoped to the position where the mistake exists.
    in_match_arm: bool,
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
    /// And their TYPES, which is a different job from knowing the name exists.
    ///
    /// Knowing only the name was a hole with no floor to it. `lookup` fails for
    /// a const (it is not a local), `report_unknown_value` correctly suppresses
    /// the diagnostic because the name IS a const - and the expression arm then
    /// yielded `Ty::Error`, which unifies with anything. So every const was
    /// exempt from type checking at every use site: `wants(5)` into
    /// `fn wants(t: Timer)` was caught and `wants(N)` with `const N: i64 = 5`
    /// was not, and the failure surfaced only in the JIT as "binary op needs
    /// matching scalar operands", naming a function rather than a line.
    const_tys: HashMap<String, Ty>,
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

/// One enum declaration, as much of it as typing needs.
#[derive(Clone, Debug)]
struct EnumDef {
    /// Type parameters in declaration order, for `Opt<i64>`-style substitution.
    generics: Vec<String>,
    variants: Vec<VariantDef>,
}

/// One variant, with the shape and types of its payload.
#[derive(Clone, Debug)]
struct VariantDef {
    name: String,
    fields: VariantFields,
}

/// A variant's payload. The three shapes are distinct because a pattern that
/// uses the WRONG one is an error a user makes constantly - `E::Hit(x)` on a
/// struct variant, `E::Miss(x)` on a unit one - and the backend's answer to
/// both is an unbounded load off the value.
#[derive(Clone, Debug)]
enum VariantFields {
    Unit,
    Tuple(Vec<Ty>),
    Named(Vec<(String, Ty)>),
}

impl VariantFields {
    /// How to spell this shape in a diagnostic.
    fn shape(&self) -> &'static str {
        match self {
            VariantFields::Unit => "a unit variant",
            VariantFields::Tuple(_) => "a tuple variant",
            VariantFields::Named(_) => "a struct variant",
        }
    }
}

/// One `impl` method, keyed the way the backend keys it.
#[derive(Clone, Debug)]
struct MethodDef {
    /// Declared parameter types, NOT counting `self`.
    params: Vec<Ty>,
    ret: Ty,
    /// Type parameters of the impl and of the method, in declaration order.
    /// The impl's come first, so `impl<T> Box<T>`'s `T` lines up with the
    /// receiver's argument list.
    generics: Vec<String>,
    /// Does it take a receiver? An associated function (`fn new() -> Self`) is
    /// not callable as `x.new()`.
    takes_self: bool,
    /// Is that receiver `&mut self`? A method that mutates cannot be reached
    /// through a shared reference - see `check_method_through_shared`.
    self_mut: bool,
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
            struct_generic_order: HashMap::new(),
            enums: HashMap::new(),
            variant_owner: HashMap::new(),
            methods: HashMap::new(),
            cur_self_ty: None,
            in_match_arm: false,
            trait_impls: std::collections::HashSet::new(),
            fn_bounds: HashMap::new(),
            user_types: std::collections::HashSet::new(),
            scope_generics: std::collections::HashSet::new(),
            reported_types: std::collections::HashSet::new(),
            consts: std::collections::HashSet::new(),
            const_tys: HashMap::new(),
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
        // CONST TYPES, in their own pass.
        //
        // After the loop above, so `const P: Vec2 = ...` can resolve a user type
        // declared further down the file, and before any body is checked, so a
        // const has a type wherever it is first used rather than wherever it
        // happens to be declared.
        for item in &module.items {
            if let ItemKind::Const(c) = &item.kind {
                if let Some(ann) = &c.ty {
                    let t = self.resolve_ty(ann);
                    self.const_tys.insert(c.name.name.clone(), t);
                }
            }
        }
        // An UN-ANNOTATED const takes the type of its value. `IntLit`/`FloatLit`
        // are unsuffixed-literal types rather than inference variables, so they
        // are concrete enough to refuse a struct compared against a number -
        // which is the whole point, and leaving these out would have left the
        // hole open for exactly the consts nobody thought to annotate.
        //
        // Names are reported leniently here because this pass runs BEFORE the
        // item check that reports them properly; without it an undefined name in
        // a const initialiser is diagnosed twice.
        for item in &module.items {
            if let ItemKind::Const(c) = &item.kind {
                if c.ty.is_none() {
                    self.lenient_names += 1;
                    let t = self.infer(&c.value);
                    self.lenient_names -= 1;
                    if !is_unknown(&t) {
                        self.const_tys.insert(c.name.name.clone(), t);
                    }
                }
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
                            .map(|f| (f.name.name.clone(), self.resolve_ty(&f.ty)))
                            .collect();
                        self.structs.insert(s.name.name.clone(), fs);
                        if !s.generics.is_empty() {
                            self.struct_generics.insert(
                                s.name.name.clone(),
                                s.generics.iter().map(|g| g.name.name.clone()).collect(),
                            );
                            self.struct_generic_order.insert(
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
                ItemKind::Enum(e) => {
                    let gens: Vec<String> =
                        e.generics.iter().map(|g| g.name.name.clone()).collect();
                    let prev = self.enter_generics(gens.iter().cloned());
                    let variants: Vec<VariantDef> = e
                        .variants
                        .iter()
                        .map(|v| VariantDef {
                            name: v.name.name.clone(),
                            fields: match &v.data {
                                aurora_ast::VariantData::Unit => VariantFields::Unit,
                                aurora_ast::VariantData::Tuple(ts) => VariantFields::Tuple(
                                    ts.iter().map(|t| self.resolve_ty(t)).collect(),
                                ),
                                aurora_ast::VariantData::Struct(fs) => VariantFields::Named(
                                    fs.iter()
                                        .map(|f| (f.name.name.clone(), self.resolve_ty(&f.ty)))
                                        .collect(),
                                ),
                            },
                        })
                        .collect();
                    for v in &variants {
                        self.variant_owner
                            .entry(v.name.clone())
                            .or_default()
                            .push(e.name.name.clone());
                    }
                    self.enums.insert(
                        e.name.name.clone(),
                        EnumDef {
                            generics: gens,
                            variants,
                        },
                    );
                    self.scope_generics = prev;
                }
                ItemKind::Impl(i) => {
                    // `impl Trait for Type` registers that Type implements Trait.
                    if let (Some(tr), Some(ty)) = (&i.trait_, type_head_name(&i.self_ty)) {
                        if let Some(tname) = tr.segments.last() {
                            self.trait_impls.insert((ty, tname.ident.name.clone()));
                        }
                    }
                    self.collect_methods(i);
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

    /// Record every method an `impl` block declares.
    ///
    /// The KEY is the last segment of the impl's self type plus the method
    /// name, which is exactly `aurora-codegen`'s `env.methods` key. That is not
    /// a coincidence to be maintained by hand: if the two keyings disagree, the
    /// checker types a call the backend will not compile - and that is the
    /// hole this closes, because `p.no_such_method()` used to check clean and
    /// then fail at run time with "method `P::no_such_method` not compiled".
    fn collect_methods(&mut self, i: &aurora_ast::ImplDecl) {
        let Some(recv) = type_head_name(&i.self_ty) else {
            return;
        };
        // The flattener mangles an item in another module to `mod::Foo`, so the
        // TYPE of a receiver is `Named("mod::Foo")` while the impl's self type
        // is written `Foo`. Registering under both spellings is what stops
        // `s.method()` in a multi-module program - which is how the game on this
        // compiler is written - from being reported as a method that does not
        // exist. Reading a path by its last segment is the recurring defect in
        // this crate; here the fix is to record BOTH keys rather than to pick.
        let joined = match &i.self_ty.kind {
            aurora_ast::TypeKind::Path(p) => p.joined(),
            _ => recv.clone(),
        };
        let keys: Vec<String> = if joined == recv {
            vec![recv.clone()]
        } else {
            vec![recv.clone(), joined]
        };
        let impl_gens: Vec<String> = i.generics.iter().map(|g| g.name.name.clone()).collect();
        let prev = self.enter_generics(impl_gens.iter().cloned());
        let prev_self = self.cur_self_ty.take();
        self.cur_self_ty = Some(self.resolve_ty(&i.self_ty));
        for it in &i.items {
            // AN ASSOCIATED CONST, registered under the same spellings the
            // methods below use and under the name the USE SITE joins to, which
            // is how `P::N` finds it without a table of its own.
            //
            // Annotated or not: an unannotated one takes the type of its value,
            // exactly as a top-level const does, and leaving that case out would
            // have left `P::N` looking like a name that is not there - a false
            // error for the consts nobody thought to annotate.
            if let AssocKind::Const(c) = &it.kind {
                let ty = match &c.ty {
                    Some(ann) => Some(self.resolve_ty(ann)),
                    None => {
                        self.lenient_names += 1;
                        let t = self.infer(&c.value);
                        self.lenient_names -= 1;
                        if is_unknown(&t) {
                            None
                        } else {
                            Some(t)
                        }
                    }
                };
                for k in &keys {
                    let named = format!("{k}::{}", c.name.name);
                    self.consts.insert(named.clone());
                    if let Some(t) = &ty {
                        self.const_tys.insert(named, t.clone());
                    }
                }
                continue;
            }
            let AssocKind::Fn(f) = &it.kind else { continue };
            let fn_gens: Vec<String> = f.generics.iter().map(|g| g.name.name.clone()).collect();
            let inner = self.enter_generics(fn_gens.iter().cloned());
            let takes_self = f
                .params
                .iter()
                .any(|p| matches!(p, Param::SelfParam { .. }));
            let self_mut = f
                .params
                .iter()
                .any(|p| matches!(p, Param::SelfParam { mutable: true, .. }));
            let params: Vec<Ty> = f
                .params
                .iter()
                .filter_map(|p| match p {
                    Param::Normal { ty, .. } => Some(self.resolve_ty(ty)),
                    Param::SelfParam { .. } => None,
                })
                .collect();
            // `-> Self` is the impl's own type, and it is written constantly by
            // constructors. Resolving it here means a `Self` never escapes the
            // collection pass as an opaque nominal name.
            let ret = f
                .ret
                .as_ref()
                .map(|t| self.resolve_ty(t))
                .unwrap_or(Ty::Unit);
            let mut generics = impl_gens.clone();
            generics.extend(fn_gens);
            let def = MethodDef {
                params,
                ret,
                generics,
                takes_self,
                self_mut,
            };
            for k in &keys {
                self.methods
                    .insert((k.clone(), f.name.name.clone()), def.clone());
            }
            self.scope_generics = inner;
        }
        self.scope_generics = prev;
        self.cur_self_ty = prev_self;
    }

    /// Convert a type annotation AND report it if it names nothing.
    ///
    /// Named `resolve_` and not `to_`: reporting is a WRITE, and a `to_`
    /// that takes `&mut self` reads as the cheap pure conversion it is not.
    /// `convert::type_to_ty` is that conversion, and this is the door.
    ///
    /// The single door. Every one of the eleven positions that used to call
    /// `convert::type_to_ty` directly goes through here, so an undefined type
    /// cannot slip in via a position somebody forgot - and a new position added
    /// later gets the check by construction rather than by remembering.
    fn resolve_ty(&mut self, t: &aurora_ast::Type) -> Ty {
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
        // `Self` is the impl's own type. Resolving it HERE, in the one door
        // every annotation goes through, means no later pass has to know about
        // it: a `-> Self` return, a `x: Self` parameter and a `Self` inside a
        // generic argument are all already the concrete type.
        //
        // It used to reach the checker as the opaque nominal name "Self", which
        // resolves to no struct, so `self.anything` was unchecked and
        // `match self { .. }` had no scrutinee type at all.
        match &self.cur_self_ty {
            Some(concrete) => subst_self(&ty, concrete),
            None => ty,
        }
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
                Param::Normal { ty, .. } => Some(self.resolve_ty(ty)),
                Param::SelfParam { .. } => None,
            })
            .collect();
        let ret = f
            .ret
            .as_ref()
            .map(|t| self.resolve_ty(t))
            .unwrap_or(Ty::Unit);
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
            self.check_attrs(&item.attrs);
            // FIELD attributes too. `@noreplicate` and `@quantize` are written on
            // a field, not on the item, so checking only items would leave the
            // typo case - `@noreplicat`, which silently replicates the field -
            // exactly as silent as before.
            if let ItemKind::Struct(sd) | ItemKind::Component(sd) = &item.kind {
                if let aurora_ast::StructBody::Named(fields) = &sd.body {
                    for f in fields {
                        self.check_attrs(&f.attrs);
                    }
                }
            }
            // A shader stage is GPU code lowered to WGSL, so its body may name
            // intrinsics and bound globals that have no CPU declaration.
            self.in_shader = aurora_ast::is_shader_stage(&item.attrs);
            match &item.kind {
                ItemKind::Fn(f) => self.check_fn(f),
                ItemKind::System(s) => self.check_system(&s.body, &s.params),
                ItemKind::Const(c) => {
                    let value_ty = self.infer(&c.value);
                    if let Some(ann) = &c.ty {
                        let ann_ty = self.resolve_ty(ann);
                        self.expect_expr(&c.value, &ann_ty, &value_ty, "constant");
                    }
                }
                ItemKind::Impl(i) => {
                    let prev = self.enter_generics(i.generics.iter().map(|g| g.name.name.clone()));
                    let prev_self = self.cur_self_ty.take();
                    self.cur_self_ty = Some(self.resolve_ty(&i.self_ty));
                    for it in &i.items {
                        // AND ITS ATTRIBUTES. They used to be dropped by the
                        // parser, so `@vertex fn` inside an `impl` was accepted
                        // and ignored - and a typo in a real one was as silent
                        // as an invented one. This is the check that ends that
                        // for associated items; see `AssocItem`.
                        self.check_attrs(&it.attrs);
                        if let AssocKind::Fn(f) = &it.kind {
                            self.check_fn(f);
                        }
                    }
                    self.cur_self_ty = prev_self;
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
                    let t = self.resolve_ty(ty);
                    self.cur_params.insert(name.name.clone(), t.clone());
                    self.bind(&name.name, t);
                }
                // `self` is the impl's own type, not an opaque `Self`. Without
                // this, `match self { .. }` inside an impl had no scrutinee
                // type - so a missing variant was invisible to the
                // exhaustiveness check and `self.nonexistent_field` was
                // unchecked, both of which examples/showcase.aur's shape is.
                Param::SelfParam { by_ref, mutable } => {
                    let t = self
                        .cur_self_ty
                        .clone()
                        .unwrap_or_else(|| Ty::named("Self"));
                    let t = if *by_ref {
                        Ty::reference(*mutable, t)
                    } else {
                        t
                    };
                    self.bind("self", t);
                }
            }
        }
        // Make the declared return type available to `return expr` checks.
        let declared_ret = f.ret.as_ref().map(|ret| self.resolve_ty(ret));
        let prev_ret = self.cur_ret.take();
        self.cur_ret = declared_ret.clone();
        let body_ty = self.check_block_no_scope(body);
        // A function that declares no return type returns UNIT, and unit is a
        // CONSTRAINT rather than the absence of one. This used to enforce the
        // return type only when one was written, so a body's type was compared
        // to nothing at all whenever `-> T` was absent - and the value the block
        // ended on went into the unit return slot regardless of its type.
        //
        // `fn main() { sin(0.0) }` was the cheapest way to see it: the call is
        // the block's value, so an f64 landed in an i64 slot. Cranelift says so
        // itself under `release-test`, where debug-assertions are on -
        // `Aliasing v0 to v4 would change its type i64 to f64` - but
        // `[profile.release]` does not set them, so the SHIPPED compiler built
        // the same program without a word. AUDIT item 65 measured 119 builtin
        // rows reproducing it, every one an f64 return.
        //
        // The context string is separate for the two cases because the
        // diagnostics are read by different people: one wrote a return type and
        // returned something else, the other wrote none and left a value behind.
        let (ret_ty, ctx) = match &declared_ret {
            Some(t) => (t.clone(), "function return value"),
            None => (Ty::Unit, "the value a function with no return type ends on"),
        };
        let span = body.tail.as_ref().map(|e| e.span).unwrap_or(body.span);
        self.expect(span, &ret_ty, &body_ty, ctx);
        self.cur_ret = prev_ret;
        self.pop();
        self.scope_generics = prev_generics;
    }

    fn check_system(&mut self, body: &Block, params: &[aurora_ast::SysParam]) {
        self.push();
        for p in params {
            let t = self.resolve_ty(&p.ty);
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

    /// An assignment may not reach its target THROUGH A SHARED REFERENCE.
    ///
    /// `&T` versus `&mut T` is exactly what §6.2 race freedom is decided on:
    /// two systems are ordered only when one of them declares a WRITE, so two
    /// that both say `query<&T>` are held to be independent and the scheduler
    /// may run them at the same time. Nothing checked that a declared read WAS
    /// one. `system a { for h in query<&Health> { h.hp = h.hp + 1 } }` beside an
    /// identical `b` passed E0202 with no complaint at all - the guarantee was
    /// being enforced against a declaration the compiler never made the code
    /// honour, which is the one kind of guarantee that is worse than none.
    ///
    /// The same hole let a `&T` FUNCTION PARAMETER be written through, and that
    /// is where it had already reached real code: poly-souls' `guard_tick` binds
    /// `&Player` and assigns `p.scramble` twice.
    ///
    /// Only a write THROUGH the reference is refused. Rebinding the local itself
    /// (`h = other`) mutates nobody else's memory, so it is left alone.
    fn check_assign_through_shared(&mut self, place: &Expr) {
        let Some((name, ty)) = self.shared_ref_root(place, true) else {
            return;
        };
        let Ty::Ref {
            mutable: false,
            inner,
        } = self.cx.resolve_deep(&ty)
        else {
            return;
        };
        let what = inner.display();
        self.diags.push(
            Diagnostic::error(format!(
                "cannot assign through `{name}`, which is a shared reference"
            ))
            .with_code("E0331")
            .primary(place.span, "this writes through a `&` binding")
            .note(format!(
                "declare it `&mut {what}` - a shared borrow is what tells the \
                 scheduler that two systems touching `{what}` may run at once"
            )),
        );
    }

    /// The OTHER way a shared reference gets written through: a `&mut self`
    /// method called on it.
    ///
    /// Passing the reference to a `&mut T` parameter is already refused, by the
    /// ordinary argument check - `&Health` does not unify with `&mut Health`.
    /// The method form had no such check, so `o.c.bump()` on a `&Holder` bound
    /// by `query<&Holder>` mutated it in silence, and the whole of E0331 could be
    /// walked around by wrapping the write in a method. That matters here rather
    /// than in theory: this codebase's timers are methods, and `start`,
    /// `cancel` and `start_for` all take `&mut self`.
    fn check_method_through_shared(&mut self, recv: &Expr, method: &str, span: Span) {
        // No field step is required. `o.bump()` on a `&T` binding is the
        // violation by itself, where an assignment needs `o.field = ..` because
        // rebinding `o` mutates nobody.
        let Some((name, ty)) = self.shared_ref_root(recv, false) else {
            return;
        };
        let Ty::Ref {
            mutable: false,
            inner,
        } = self.cx.resolve_deep(&ty)
        else {
            return;
        };
        let what = inner.display();
        self.diags.push(
            Diagnostic::error(format!(
                "cannot call `{method}`, which takes `&mut self`, on `{name}`"
            ))
            .with_code("E0331")
            .primary(span, "this mutates through a `&` binding")
            .note(format!(
                "declare it `&mut {what}` - a shared borrow is what tells the \
                 scheduler that two systems touching `{what}` may run at once"
            )),
        );
    }

    /// The root binding of a place expression, and its type.
    ///
    /// Written as `if let` rather than a `match` on purpose: a new catch-all
    /// match over `ExprKind` is a census violation, and this only cares about
    /// the three ways a place nests. `require_step` asks whether the expression
    /// had to go THROUGH the reference to count.
    fn shared_ref_root(&mut self, place: &Expr, require_step: bool) -> Option<(String, Ty)> {
        let mut cur = place;
        let mut stepped = false;
        loop {
            if let ExprKind::Field { base, .. } = &cur.kind {
                stepped = true;
                cur = base;
            } else if let ExprKind::Index { base, .. } = &cur.kind {
                stepped = true;
                cur = base;
            } else if let ExprKind::Paren(inner) = &cur.kind {
                cur = inner;
            } else {
                break;
            }
        }
        if require_step && !stepped {
            return None;
        }
        let ExprKind::Path(p) = &cur.kind else {
            return None;
        };
        if !p.is_single() {
            return None;
        }
        let name = p.segments[0].ident.name.clone();
        let ty = self.lookup(&name)?;
        Some((name, ty))
    }

    // --- diagnostics ---------------------------------------------------------

    /// Check an expression against a DECLARED type.
    ///
    /// The one door for every position where the program WROTE a type and a
    /// value has to fit it: a `let` annotation, an argument, a struct field, an
    /// enum payload, a `const`. It is `expect` plus the literal range check,
    /// because "does this value fit that type" and "is this the right type" are
    /// the same question asked of the same two things, and having them in two
    /// places is how one of them ends up covering fewer positions.
    fn expect_expr(&mut self, e: &Expr, expected: &Ty, actual: &Ty, ctx: &str) {
        self.check_lit_range(e, expected);
        self.expect(e.span, expected, actual, ctx);
    }

    /// An integer literal must FIT the type it is annotated with.
    ///
    /// `let a: u8 = 300` printed 300, `let b: i8 = 200` printed 200, and
    /// `let b: i32 = 9999999999999` printed 9999999999999 - the annotation was
    /// accepted and then ignored, so the language claimed widths exist while
    /// nothing enforced them.
    ///
    /// THIS IS HALF A FIX AND IT SAYS SO. The other half is not here to be
    /// written: `aurora-codegen` stores every integer in an 8-byte slot, so
    /// `let c: u32 = 0 - 1` still answers -1 and `u8` arithmetic still does not
    /// wrap. That is a REPRESENTATION change (codegen's `Cty`), it belongs to
    /// whoever owns representation, and both backends agree with each other
    /// today - which is exactly why no differential test can see it. A literal
    /// out of range is the part that is decidable from the type alone, and
    /// refusing it is strictly better than accepting a number the program
    /// cannot hold; it is not a claim that widths are honoured.
    fn check_lit_range(&mut self, e: &Expr, expected: &Ty) {
        let Ty::Int(w) = self.cx.resolve_deep(expected) else {
            return;
        };
        let mut lits = Vec::new();
        literal_ints(e, &mut lits);
        let (lo, hi) = int_range(w);
        for (span, v) in lits {
            if v < lo || v > hi {
                self.diags.push(
                    Diagnostic::error(format!(
                        "the literal `{v}` does not fit in `{}`",
                        Ty::Int(w).display()
                    ))
                    .with_code("E0328")
                    .primary(span, format!("valid range is {lo}..={hi}")),
                );
            }
        }
    }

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
        let declared = l.ty.as_ref().map(|t| self.resolve_ty(t));
        let init_ty = l.init.as_ref().map(|e| (e.span, self.infer(e)));

        let bind_ty = match (&declared, &init_ty) {
            (Some(d), Some((_, i))) => {
                let init = l.init.as_ref().expect("init_ty is Some");
                self.expect_expr(init, d, i, "let binding");
                d.clone()
            }
            (Some(d), None) => d.clone(),
            (None, Some((_, i))) => i.clone(),
            (None, None) => self.cx.fresh(),
        };
        self.warn_shadowed_param(&l.pat, &bind_ty);
        // A `let` pattern must be IRREFUTABLE. `let Phase::Idle = p` used to
        // check clean and die in the backend as "unsupported let-pattern in
        // JIT" - a bare string with no line and no column.
        self.check_irrefutable(&l.pat, &bind_ty);
        self.check_pat(&l.pat, &bind_ty);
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
                        // NOT a local. A const answers its DECLARED type here;
                        // answering `Ty::Error` is what exempted every const in
                        // every program from being type-checked at its use.
                        None => match self.const_tys.get(name) {
                            Some(t) => t.clone(),
                            None => {
                                self.report_unknown_value(name, p.span);
                                Ty::Error
                            }
                        },
                    }
                } else if let Some((enum_name, variant)) = self.resolve_variant_path(p) {
                    // A UNIT VARIANT used as a value. It used to answer
                    // `Ty::Error`, which unifies with anything, so `Phase::Idle`
                    // could be assigned or returned anywhere at all.
                    let (ty, _) = self.instantiate_enum(&enum_name);
                    if !matches!(variant.fields, VariantFields::Unit) {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "`{enum_name}::{}` is {} and needs its payload",
                                variant.name,
                                variant.fields.shape()
                            ))
                            .with_code("E0322")
                            .primary(p.span, "missing payload"),
                        );
                    }
                    ty
                } else if let Some(t) = self.const_tys.get(&p.joined()) {
                    // The flattener mangles a module member to `mod::name`, so a
                    // qualified const is one entry in the same table.
                    t.clone()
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
                self.check_assign_through_shared(lhs);
                // Lenient: only flag when both sides are known and incompatible.
                if !is_unknown(&self.cx.resolve_deep(&lt))
                    && !is_unknown(&self.cx.resolve_deep(&rt))
                {
                    self.expect(rhs.span, &lt, &rt, "assignment");
                }
                Ty::Unit
            }
            ExprKind::Cast(inner, ty) => {
                let from = self.infer(inner);
                let to = self.resolve_ty(ty);
                self.check_cast(&from, &to, e.span);
                to
            }
            ExprKind::Call { callee, args, .. } => self.infer_call(callee, args),
            ExprKind::Index { base, index } => {
                let base_ty = self.infer(base);
                let idx_ty = self.infer(index);
                self.infer_index(&base_ty, &idx_ty, base.span, index.span)
            }
            ExprKind::Field { base, field } => {
                // The head of a dotted access USED TO BE UNJUDGED ENTIRELY, on the
                // grounds that it may be a type or module with no CPU declaration.
                // That excused every misspelled local in the language: `nowhere.field`
                // checked clean, and a real refactor wrote `a.state` into four
                // functions that never bound `a` without a word from the compiler.
                //
                // It is not needed. `report_unknown_value` already excludes type
                // names, `const`s, functions, `@extern` and `use` imports and
                // builtins - every legitimate head - and a module-qualified name
                // like `sim::Foo` arrives as a `Path` with segments, never as a
                // `Field`. So the head is judged like any other value.
                let base_ty = self.infer(base);
                match field {
                    aurora_ast::FieldAccess::Named(id) => self.infer_field(&base_ty, id, e.span),
                    aurora_ast::FieldAccess::Index(i) => {
                        self.infer_tuple_field(&base_ty, *i, e.span)
                    }
                }
            }
            ExprKind::Range { start, end, .. } => {
                let elem = self.range_elem_ty(start.as_deref(), end.as_deref());
                Ty::Named("Range".into(), vec![elem])
            }
            // `x |> f(a)` IS `f(x, a)` - docs/01 §5.2 - so it must be checked
            // like the call it is. It used to infer the two halves separately
            // and answer `Ty::Error`, which meant the pipeline form was the one
            // call shape in the language with no argument checking at all; and
            // because `f` alone was inferred as a VALUE, a documented pipeline
            // reported E0312 for passing one argument too few.
            ExprKind::Pipe { value, func } => self.infer_pipe(value, func),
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
            // A `match` used to check NOTHING about its arms. Every pattern was
            // bound against `Ty::Error`, which unifies with anything, so a
            // payload variable had no type; and the match's own type was the
            // LAST arm's, with no unification across arms - so `E::A => true,
            // E::B => 2` in an `-> i64` function passed, while the same two arms
            // in the other order was caught.
            ExprKind::Match { scrutinee, arms } => {
                let scrut = self.infer(scrutinee);
                let scrut = self.cx.resolve_deep(&scrut);
                let mut result: Option<(Span, Ty)> = None;
                for arm in arms {
                    self.push();
                    let prev_arm = self.in_match_arm;
                    self.in_match_arm = true;
                    self.check_pat(&arm.pat, &scrut);
                    self.in_match_arm = prev_arm;
                    if let Some(g) = &arm.guard {
                        self.check_cond(g);
                    }
                    let body_ty = self.infer(&arm.body);
                    self.pop();
                    match &result {
                        // Report on the arm that DISAGREES, not on the last one.
                        Some((_, first)) => {
                            if !is_unknown(&self.cx.resolve_deep(first))
                                && !is_unknown(&self.cx.resolve_deep(&body_ty))
                            {
                                let first = first.clone();
                                self.expect(arm.body.span, &first, &body_ty, "match arms");
                            }
                        }
                        None => result = Some((arm.body.span, body_ty)),
                    }
                }
                self.check_exhaustive(&scrut, arms, e.span);
                result.map(|(_, t)| t).unwrap_or(Ty::Unit)
            }
            ExprKind::For { pat, iter, body } => {
                let elem = self.iter_elem_ty(iter);
                // BEFORE the scope opens: `of who` names an entity the caller
                // already has, not the row this loop is about to bind.
                if let ExprKind::Query(q) = &iter.kind {
                    self.check_query_key(q);
                }
                self.push();
                self.check_pat(pat, &elem);
                // A `where` filter runs once per candidate row WITH THE LOOP
                // BINDING IN SCOPE, so it is checked here - after `check_pat`
                // has bound the pattern, and inside the same scope - and not at
                // the query expression below, where the row has no name yet.
                if let ExprKind::Query(q) = &iter.kind {
                    self.check_query_filter(q);
                }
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
                        let t = self.resolve_ty(ty);
                        self.bind(&name.name, t.clone());
                        param_tys.push(t);
                    }
                }
                let ret = self.infer(body);
                self.pop();
                Ty::Fn(param_tys, Box::new(ret))
            }
            // The `_` that used to be here is why a `where` filter was
            // typechecked by nothing at all: it threw away the whole
            // `QueryExpr`. A query reached in expression position rather than as
            // a `for` iterator still carries a filter, and that filter is still
            // an expression that runs.
            ExprKind::Query(q) => {
                self.check_query_filter(q);
                self.check_query_key(q);
                Ty::named("Query")
            }
            ExprKind::Spawn(args) => {
                for a in args {
                    self.infer(&a.value);
                }
                Ty::named("Entity")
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
            // `expr?` unwraps the success payload. With a nominal type's
            // ARGUMENTS carried, that payload is knowable: `Option<T>` and
            // `Result<T, E>` both yield `T`. It used to be a fresh variable
            // that unified with anything, so `takes_struct(get()?)` on an
            // `Option<i64>` checked clean and segfaulted.
            ExprKind::Try(inner) => {
                let t = self.infer(inner);
                match self.cx.resolve_deep(&t) {
                    Ty::Named(n, args) if (n == "Option" || n == "Result") && !args.is_empty() => {
                        args[0].clone()
                    }
                    // Any other operand is left alone rather than refused: `?`
                    // on a user type the checker has not modelled is not this
                    // pass's business, and refusing it would be a false error.
                    _ => self.cx.fresh(),
                }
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
        // Two numerics of the same KIND must still agree on their WIDTH.
        //
        // This used to return whichever operand happened to be concrete - in
        // practice the left one - and never unify them, so the type of `a + b`
        // depended on the operand ORDER. With `a: f32, b: f64`:
        // `takes_f32(a + b)` checked clean and then failed the codegen verifier
        // (codegen built an f64), while `takes_f64(a + b)` - a correct program -
        // was refused; and writing either as `b + a` swapped both verdicts.
        //
        // One `unify` fixes all three, because all three are the same missing
        // unification. A literal still adapts to a concrete operand, which is
        // what `unify` already says about `IntLit`/`FloatLit`.
        if (is_int_like(a) && is_int_like(b)) || (is_float_like(a) && is_float_like(b)) {
            self.expect(span, a, b, "arithmetic operands");
            return if matches!(a, Ty::Int(_) | Ty::Float(_)) {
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

    /// Typecheck a query's `where` filter.
    ///
    /// A filter is an ordinary expression that RUNS, once per candidate row, and
    /// it must answer `bool` - so it is checked exactly like any other
    /// condition. It reached this crate through neither: the `ExprKind::Query`
    /// arm discarded the whole `QueryExpr`, and `iter_elem_ty` reads the element
    /// type off the syntax and returns before `infer` is ever called on the
    /// query. `grep -rn filter crates/aurora-typeck/src` had zero hits on it.
    ///
    /// aurora-check DID walk the filter the whole time (`walk.rs`, `moves.rs`),
    /// which is why the gap survived: the expression was visited by the borrow
    /// and move checkers and by nothing that judged its TYPE.
    fn check_query_filter(&mut self, q: &QueryExpr) {
        if let Some(f) = &q.filter {
            self.check_cond(f);
        }
    }

    /// `of <expr>` names ONE entity, so it is an `i64` like every other handle.
    ///
    /// Checked separately from the filter because it is checked SOMEWHERE ELSE:
    /// the key is read in the enclosing scope before the loop opens, the filter
    /// inside it with the row bound. Folding them into one method would put the
    /// key where it could resolve against a binding that does not exist yet.
    fn check_query_key(&mut self, q: &QueryExpr) {
        if let Some(k) = &q.key {
            let t = self.infer(k);
            let rt = self.cx.resolve_deep(&t);
            if !is_unknown(&rt) {
                let want = Ty::Int(aurora_lexer::IntTy::I64);
                self.expect(k.span, &want, &rt, "the entity a query is keyed on");
            }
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
        if let ExprKind::Field { base, field } = &callee.kind {
            let arg_tys: Vec<(Span, Ty)> = args
                .iter()
                .map(|a| (a.value.span, self.infer(&a.value)))
                .collect();
            self.lenient_names += 1;
            let recv = self.infer(base);
            self.lenient_names -= 1;
            if let aurora_ast::FieldAccess::Named(m) = field {
                return self.infer_method_call(&recv, base, m, args, &arg_tys, callee.span);
            }
            return Ty::Error;
        }
        let arg_tys: Vec<(Span, Ty)> = args
            .iter()
            .map(|a| (a.value.span, self.infer(&a.value)))
            .collect();

        // `E::A(x)` - ENUM CONSTRUCTION, checked by nothing at all before this.
        // A path callee is not in `self.fns`, so `infer_call` fell straight
        // through: `E::A("hello")` on an `A(i64)` variant ran to completion and
        // printed the string's raw pointer as the payload.
        if let ExprKind::Path(p) = &callee.kind {
            if let Some((enum_name, variant)) = self.resolve_variant_path(p) {
                return self.infer_variant_call(&enum_name, &variant, args, &arg_tys, p.span);
            }
        }

        // `T::f(..)` - AN ASSOCIATED FUNCTION, which is not in `self.fns`:
        // impl items live in `self.methods`, keyed by receiver and name. So this
        // call used to fall through every arm below and take a fresh type
        // variable, which unifies with anything - `let n: i64 = P::make(5)` on a
        // `-> P` associated function reported no errors, and `E::first() as i64`
        // printed the enum's address as a number. That is the same defect the
        // method-call and variant-call arms exist to close, in the one shape the
        // backend could not compile at all until it was taught to.
        if let ExprKind::Path(p) = &callee.kind {
            if let Some((head, tail)) = p.split_tail() {
                if let Some(def) = self.methods.get(&(head.clone(), tail.to_string())).cloned() {
                    if def.takes_self {
                        // The mirror of `x.new()` on an associated function: this
                        // one names a real method and simply has no receiver to
                        // call it on.
                        self.diags.push(
                            Diagnostic::error(format!(
                                "`{head}::{tail}` takes a receiver, so it is called as `x.{tail}(..)`"
                            ))
                            .with_code("E0327")
                            .primary(p.span, "method called without a receiver"),
                        );
                        return Ty::Error;
                    }
                    let subst = self.nominal_subst(&head, &[]);
                    return self.check_impl_call(
                        &head,
                        tail,
                        &def,
                        subst,
                        args,
                        &arg_tys,
                        p.span,
                        "associated function argument",
                    );
                }
            }
        }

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
                        // ARGUMENTS TOO, now. The return type alone left the
                        // other half of every builtin call unchecked, so a
                        // `str`, a float, a bool or a whole STRUCT passed where
                        // an integer belonged - `rand_int("a","b")` ran and
                        // printed a string pointer, and `f32_load(P{..}, 0)`
                        // aborted reading "f32 blob 140298138077232", which is
                        // the struct's address.
                        self.check_builtin_args(b, &arg_tys, p.span);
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
                // (`Opt::Some`), a trait path and an ASSOCIATED FUNCTION are not
                // in `self.fns` and fall through untouched - the associated one
                // is checked by the arm above, which is where this comment used
                // to claim, wrongly, that `self.fns` held it.
                let joined = p.joined();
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
                        for (i, (param, (_, actual))) in params.iter().zip(&arg_tys).enumerate() {
                            self.expect_expr(&args[i].value, param, actual, "function argument");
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
                                if let Ty::Named(ty, _) = self.cx.resolve_deep(tv) {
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
        if self.in_shader || self.lenient_names > 0 || p.segments.len() < 2 {
            return;
        }
        let joined = p.joined();
        if self.consts.contains(&joined)
            || self.fns.contains_key(&joined)
            || self.user_types.contains(&joined)
            || self.imported.contains(&joined)
            || aurora_ast::is_builtin(&joined)
        {
            return;
        }
        let Some((head, tail)) = p.split_tail() else {
            return;
        };

        // THE ENUM CASE, and it is the only one where this pass knows the WHOLE
        // set. A variant list is closed, so a name that is not in it is wrong -
        // there is no third possibility to be lenient about. `Side::Nope` used
        // to reach the backend and die there as an unsupported path.
        if let Some(def) = self.enums.get(&head) {
            // An `impl` may hang associated items off an enum, and `E::first()`
            // is one of those rather than a variant that has gone missing. The
            // methods table holds both kinds under the same key, so this is the
            // whole difference between a typo and a constructor.
            let is_assoc = self.methods.contains_key(&(head.clone(), tail.to_string()));
            if !is_assoc && !def.variants.iter().any(|v| v.name == tail) {
                self.diags.push(
                    Diagnostic::error(format!("enum `{head}` has no variant `{tail}`"))
                        .with_code("E0314")
                        .primary(p.span, "not a variant of that enum"),
                );
            }
            return;
        }

        // AN IMPORTED type's items are declared somewhere this pass cannot see,
        // so they are still left alone.
        if self.imported.contains(&head) || self.imported.contains(&p.segments[0].ident.name) {
            return;
        }

        // A TYPE'S associated item, which this pass CAN judge now. An associated
        // const is in `consts` and was matched by the joined name above; an
        // associated function or a method is in `methods`. A name that is
        // neither is not there - which is what `P::NOPE` was, silently, for as
        // long as this arm returned rather than looked.
        //
        // A trait-qualified path is not caught here and must not be: `user_types`
        // holds structs and enums only, so `Speak::speak` falls past this to the
        // module walk, finds no module, and stays silent.
        if self.user_types.contains(&head) {
            if !self.methods.contains_key(&(head.clone(), tail.to_string())) {
                self.diags.push(
                    Diagnostic::error(format!("type `{head}` has no associated item `{tail}`"))
                        .with_code("E0314")
                        .primary(p.span, "not an associated const or function of that type"),
                );
            }
            return;
        }
        if self.user_types.contains(&p.segments[0].ident.name) {
            return;
        }

        // WHICH MODULE IS THE PATH ACTUALLY IN? The longest prefix something
        // else is qualified with. Flattening has already mangled every module
        // member to `mod::name`, so that is the only evidence a module ever
        // existed, and the segment straight after it is the one that names
        // nothing. Nothing known to be a module means nothing to say.
        for k in (1..p.segments.len()).rev() {
            let prefix = p.segments[..k]
                .iter()
                .map(|s| s.ident.name.as_str())
                .collect::<Vec<_>>()
                .join("::");
            let dots = format!("{prefix}::");
            let inhabited = self.fns.keys().any(|k| k.starts_with(&dots))
                || self.consts.iter().any(|k| k.starts_with(&dots))
                || self.user_types.iter().any(|k| k.starts_with(&dots));
            if !inhabited {
                continue;
            }
            let next = &p.segments[k].ident.name;
            // The last segment is the value being read; anything earlier is a
            // type or a module that would have to exist for the rest of the path
            // to mean anything.
            let (what, note) = if k + 1 == p.segments.len() {
                (
                    format!("module `{prefix}` has no value `{next}`"),
                    "not a const or function in that module",
                )
            } else {
                (
                    format!("module `{prefix}` has no `{next}`"),
                    "nothing of that name in that module",
                )
            };
            self.diags.push(
                Diagnostic::error(what)
                    .with_code("E0314")
                    .primary(p.span, note),
            );
            return;
        }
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
        let joined = path.joined();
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
        let cur = peel(&resolved);
        let Ty::Named(name, args) = cur else {
            return Ty::Error;
        };
        let Some(fields) = self.structs.get(name) else {
            return Ty::Error;
        };
        match fields.iter().find(|(f, _)| f == &field.name) {
            // INSTANTIATED. A field declared `v: T` on `Box<T>`, read off a
            // `Box<i64>`, is an `i64`. Handing back the bare parameter `T` is
            // what made `fn get(b: Box<i64>) -> i64 { b.v }` - a correct
            // program - fail with "expected `i64`, found `T`".
            Some((_, ty)) => {
                let subst = self.nominal_subst(name, args);
                subst_ty(ty, &subst)
            }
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
        // `Ev::Hit { dmg: 9 }` is an ENUM VALUE, not a struct called `Hit`.
        //
        // `declared_name` keeps only the last segment, so a struct variant
        // literal was typed as its own variant name - and a fully correct,
        // fully exhaustive program was REFUSED with
        // "expected `Ev`, found `Hit`" the moment one was passed anywhere.
        if let Some((enum_name, variant)) = self.resolve_variant_path(path) {
            return self.infer_struct_variant(&enum_name, &variant, path, fields);
        }

        let name = self.declared_name(path);
        let known = self.structs.get(&name).cloned();
        // A generic struct literal INFERS its arguments: `Box { v: 3 }` is a
        // `Box<{integer}>`, and unifying that against a `Box<i64>` annotation is
        // what makes `let a: Box<i64> = Box { v: "hello" }` the error it never
        // used to be.
        let gen_order = self
            .struct_generic_order
            .get(&name)
            .cloned()
            .unwrap_or_default();
        let args: Vec<Ty> = gen_order.iter().map(|_| self.cx.fresh()).collect();
        let subst: HashMap<String, Ty> = gen_order
            .iter()
            .cloned()
            .zip(args.iter().cloned())
            .collect();

        for f in fields {
            let value_ty = match &f.value {
                Some(v) => self.infer(v),
                None => self.lookup(&f.name.name).unwrap_or(Ty::Error), // shorthand
            };
            if let Some(decls) = &known {
                match decls.iter().find(|(n, _)| *n == f.name.name) {
                    Some((_, declared)) => {
                        let span = f.value.as_ref().map(|v| v.span).unwrap_or(f.name.span);
                        // A field whose declared type mentions a generic param is
                        // checked against the INSTANTIATED type - a fresh
                        // variable per parameter - so the literal's arguments are
                        // inferred from its values instead of the field being
                        // skipped entirely.
                        let declared = subst_ty(declared, &subst);
                        if let Some(v) = &f.value {
                            self.check_lit_range(v, &declared);
                        }
                        if !is_unknown(&self.cx.resolve_deep(&value_ty)) {
                            self.expect(span, &declared, &value_ty, "struct field");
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
        Ty::Named(name, args)
    }

    // --- iteration & patterns ------------------------------------------------

    /// Element type produced by iterating `iter`.
    ///
    /// This used to answer a FRESH VARIABLE for everything that was not a query,
    /// so `for v in [1,2,3] { takes_struct(v) }` checked clean and segfaulted -
    /// and a range was worse, because `ExprKind::Range` answered `Ty::Error`
    /// outright.
    fn iter_elem_ty(&mut self, iter: &Expr) -> Ty {
        // Two forms are not VALUES anywhere else in the language, so their
        // element type has to be read off the syntax rather than off a type.
        // Written as tests rather than as arms of a `match` over `ExprKind`,
        // because a catch-all arm here would be a standing promise to handle
        // every future expression form by guessing - and everything else IS
        // handled, by its TYPE, three lines down.
        if let ExprKind::Query(q) = &iter.kind {
            return query_elem_ty(q);
        }
        if let ExprKind::Range { start, end, .. } = &iter.kind {
            // The same helper the expression position uses, so the two cannot
            // drift apart.
            return self.range_elem_ty(start.as_deref(), end.as_deref());
        }
        let t = self.infer(iter);
        match peel(&self.cx.resolve_deep(&t)) {
            Ty::Array(elem, _) => (**elem).clone(),
            Ty::Named(n, args) if n == "Range" && !args.is_empty() => args[0].clone(),
            // Anything else the checker does not model iterating stays as
            // lenient as it was.
            _ => self.cx.fresh(),
        }
    }

    /// Bind a pattern's variables at `ty`, and CHECK that the pattern can match
    /// a value of that type at all.
    ///
    /// The two used to be one lenient operation - every payload got a fresh
    /// variable and no pattern was compared to anything - which is why a `f64`
    /// payload bound in an `i64` arm crashed cranelift with no source location,
    /// why a variant pattern with four elements on a one-field variant read 32
    /// KB past the value, and why a pattern naming another enum's variant
    /// matched on tag index alone.
    fn check_pat(&mut self, pat: &Pat, ty: &Ty) {
        let resolved = self.cx.resolve_deep(ty);
        let scrut = peel(&resolved).clone();
        match &pat.kind {
            PatKind::Wild | PatKind::Rest | PatKind::Error => {}
            PatKind::Lit(e) => {
                let lit = self.infer(e);
                if !is_unknown(&scrut) && !is_unknown(&self.cx.resolve_deep(&lit)) {
                    self.expect(pat.span, &scrut, &lit, "pattern");
                }
            }
            // A BARE single-segment name parses as a binding, and an
            // irrefutable binding as the first arm swallows every other arm.
            // `match p { Idle => 1, Ready => 2, Done => 3 }` answered 1 for all
            // three. Aurora has no `use Enum::*`, so a name that IS a variant of
            // the scrutinee's enum can only be a mis-written variant pattern.
            PatKind::Binding { name, sub } => {
                if self.in_match_arm
                    && sub.is_none()
                    && self.binding_shadows_a_variant(&scrut, &name.name)
                {
                    let enum_name = self.enum_name_of(&scrut).unwrap_or_default();
                    self.diags.push(
                        Diagnostic::error(format!(
                            "`{}` is a variant of `{enum_name}`, but this binds a new variable",
                            name.name
                        ))
                        .with_code("E0321")
                        .primary(
                            pat.span,
                            format!("write `{enum_name}::{}` to match the variant", name.name),
                        ),
                    );
                }
                self.bind(&name.name, resolved.clone());
                if let Some(s) = sub {
                    self.check_pat(s, ty);
                }
            }
            PatKind::Path(p) => self.check_variant_pat(p, &scrut, pat.span, None),
            PatKind::Tuple(pats) => {
                if let Ty::Tuple(elems) = &scrut {
                    if elems.len() == pats.len() {
                        for (p, t) in pats.iter().zip(elems.iter()) {
                            self.check_pat(p, t);
                        }
                        return;
                    }
                    self.diags.push(
                        Diagnostic::error(format!(
                            "this pattern has {} element(s), the tuple has {}",
                            pats.len(),
                            elems.len()
                        ))
                        .with_code("E0322")
                        .primary(pat.span, "wrong number of elements"),
                    );
                }
                for p in pats {
                    let fresh = self.cx.fresh();
                    self.check_pat(p, &fresh);
                }
            }
            PatKind::TupleStruct { path, elems } => {
                self.check_variant_pat(path, &scrut, pat.span, Some(elems))
            }
            PatKind::Struct { path, fields, rest } => {
                self.check_struct_pat(path, fields, *rest, &scrut, pat.span)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The positions that used to answer `Ty::Error` or a fresh variable
// ---------------------------------------------------------------------------
//
// Every one of these was the SAME defect wearing a different costume: the type
// was knowable and the checker threw it away, and because `Ty::Error` and an
// unbound `Ty::Var` both unify with anything, the mismatch travelled silently
// to codegen and became a segfault, a verifier error, or a raw pointer printed
// as an integer.
impl Typeck {
    /// `recv.method(args)`.
    ///
    /// A method call's result used to be `Ty::Error` UNCONDITIONALLY, and
    /// `Ty::Error` unifies with anything, so every value derived from a method
    /// was unchecked: `takes_str(p.get())` on an `-> i64` method segfaulted from
    /// source that reported "no errors". A method that did not exist at all also
    /// checked clean, and then `run` refused the program with
    /// "method `P::no_such_method` not compiled" - so `check` was not compiling
    /// the same program `run` does, which is the invariant this pass exists for.
    ///
    /// Deliberately narrow, in the same way field access is: the receiver must
    /// resolve to a struct or enum THIS MODULE DECLARES. A `dyn Trait`, an
    /// engine type (`v.scale(2.0)`), a generic parameter or an unresolved
    /// receiver is exactly as lenient as before - that is the line
    /// `a_method_call_is_not_a_missing_field` defends, and widening past it is
    /// how a checker starts rejecting correct programs.
    fn infer_method_call(
        &mut self,
        recv: &Ty,
        recv_expr: &Expr,
        method: &aurora_ast::Ident,
        args: &[aurora_ast::Arg],
        arg_tys: &[(Span, Ty)],
        span: Span,
    ) -> Ty {
        let resolved = self.cx.resolve_deep(recv);
        let Ty::Named(name, recv_args) = peel(&resolved).clone() else {
            return Ty::Error;
        };
        // Only judge receivers we have a full picture of.
        if !self.structs.contains_key(&name) && !self.enums.contains_key(&name) {
            return Ty::Error;
        }
        let Some(def) = self
            .methods
            .get(&(name.clone(), method.name.clone()))
            .cloned()
        else {
            self.diags.push(
                Diagnostic::error(format!("no method `{}` on `{name}`", method.name))
                    .with_code("E0327")
                    .primary(span, "no such method in any `impl` of this type"),
            );
            return Ty::Error;
        };
        if !def.takes_self {
            self.diags.push(
                Diagnostic::error(format!(
                    "`{name}::{}` is an associated function and takes no receiver",
                    method.name
                ))
                .with_code("E0327")
                .primary(span, "call it as `{name}::{method}(..)`"),
            );
        }
        // A method that takes `&mut self` mutates its receiver, so it is a write
        // and the receiver has to be one you may write through.
        if def.self_mut {
            self.check_method_through_shared(recv_expr, &method.name, span);
        }
        // The impl's parameters come from the RECEIVER's arguments; anything
        // the method declares of its own is fresh per call.
        let subst = self.nominal_subst(&name, &recv_args);
        self.check_impl_call(
            &name,
            &method.name,
            &def,
            subst,
            args,
            arg_tys,
            span,
            "method argument",
        )
    }

    /// Check a call against an impl item's signature, and answer its return type.
    ///
    /// Shared by `x.m(..)` and `T::f(..)`, which differ ONLY in where the impl's
    /// type parameters come from: a receiver supplies them, an associated
    /// function has no receiver to supply them and takes fresh ones. Everything
    /// after that - arity, argument types, the substituted return - is one rule,
    /// and two copies of it would be two rules the day one of them is corrected.
    #[allow(clippy::too_many_arguments)]
    fn check_impl_call(
        &mut self,
        name: &str,
        fname: &str,
        def: &MethodDef,
        mut subst: HashMap<String, Ty>,
        args: &[aurora_ast::Arg],
        arg_tys: &[(Span, Ty)],
        span: Span,
        what: &'static str,
    ) -> Ty {
        for g in &def.generics {
            subst.entry(g.clone()).or_insert_with(|| self.cx.fresh());
        }
        let params: Vec<Ty> = def.params.iter().map(|p| subst_ty(p, &subst)).collect();
        if params.len() == arg_tys.len() {
            for (i, (param, (_, actual))) in params.iter().zip(arg_tys).enumerate() {
                self.expect_expr(&args[i].value, param, actual, what);
            }
        } else {
            self.diags.push(
                Diagnostic::error(format!(
                    "`{name}::{fname}` expects {} argument(s), found {}",
                    params.len(),
                    arg_tys.len()
                ))
                .with_code("E0312")
                .primary(span, "wrong number of arguments"),
            );
        }
        subst_ty(&def.ret, &subst)
    }

    /// `E::A(x, y)` - a tuple-variant constructor call.
    fn infer_variant_call(
        &mut self,
        enum_name: &str,
        variant: &VariantDef,
        args: &[aurora_ast::Arg],
        arg_tys: &[(Span, Ty)],
        span: Span,
    ) -> Ty {
        let (ty, subst) = self.instantiate_enum(enum_name);
        let VariantFields::Tuple(decls) = &variant.fields else {
            self.diags.push(
                Diagnostic::error(format!(
                    "`{enum_name}::{}` is {}, so it is not called",
                    variant.name,
                    variant.fields.shape()
                ))
                .with_code("E0322")
                .primary(span, "wrong variant shape"),
            );
            return ty;
        };
        if decls.len() != arg_tys.len() {
            self.diags.push(
                Diagnostic::error(format!(
                    "`{enum_name}::{}` has {} field(s), found {}",
                    variant.name,
                    decls.len(),
                    arg_tys.len()
                ))
                .with_code("E0322")
                .primary(span, "wrong number of fields"),
            );
        }
        for (i, (declared, (_, actual))) in decls.iter().zip(arg_tys).enumerate() {
            let declared = subst_ty(declared, &subst);
            self.expect_expr(&args[i].value, &declared, actual, "enum payload");
        }
        ty
    }

    /// Check a builtin call's ARGUMENT COUNT and each argument's type.
    ///
    /// The table already models the call shape - `Builtin::arity` says how many
    /// arguments a call site passes and `params` says their types - and the
    /// checker read only the RETURN column off it. So the raw-pointer leak
    /// AUDIT item 8 closed with "there are now no raw pointers in the surface
    /// language" was wide open through every one of these calls.
    ///
    /// Rows whose call shape the table does NOT describe (`arity()` is `None`:
    /// the `inline` rows, which are polymorphic or variadic) are left alone.
    /// A `Ptr` parameter is plumbing the call site does not spell and is
    /// skipped.
    fn check_builtin_args(&mut self, b: &aurora_abi::Builtin, args: &[(Span, Ty)], span: Span) {
        let Some(want) = b.arity() else { return };
        if want != args.len() {
            self.diags.push(
                Diagnostic::error(format!(
                    "`{}` expects {want} argument(s), found {}",
                    b.name,
                    args.len()
                ))
                .with_code("E0312")
                .primary(span, "wrong number of arguments"),
            );
            return;
        }
        // One row parameter, one source argument - `Ptr` slots are not spelled
        // at the call site, so they are skipped on both sides together.
        let spelled = b.params.iter().filter(|t| **t != aurora_abi::Ty::Ptr);
        for (pty, (aspan, actual)) in spelled.zip(args) {
            let Some(want) = abi_param_ty(*pty) else {
                continue;
            };
            let got = self.cx.resolve_deep(actual);
            if is_unknown(&got) {
                continue;
            }
            // An integer parameter accepts any integer width, and a float
            // parameter any float width: the backend coerces both, and refusing
            // `image_width(i)` for an `i32` would be a false error.
            let ok = match &want {
                Ty::Int(_) => is_int_like(&got),
                Ty::Float(_) => is_float_like(&got) || is_int_like(&got),
                // A CONDITION parameter takes a `bool` or an integer. `assert`
                // is documented as "abort if `cond` is 0" (docs/04), so
                // `assert(1)` and `assert(x > 0)` are both idiomatic and
                // refusing either would be a false error. The row saying `Bool`
                // is what buys `assert(x > 0)`; this line is what keeps
                // `assert(1)`.
                Ty::Bool => got == Ty::Bool || is_int_like(&got),
                other => *other == got,
            };
            if !ok {
                self.diags.push(
                    Diagnostic::error(format!(
                        "type mismatch in argument to `{}`: expected `{}`, found `{}`",
                        b.name,
                        want.display(),
                        got.display()
                    ))
                    .with_code("E0300")
                    .primary(
                        *aspan,
                        format!("expected `{}`, found `{}`", want.display(), got.display()),
                    ),
                );
            }
        }
    }

    /// Refuse a REFUTABLE pattern where the language needs an irrefutable one.
    fn check_irrefutable(&mut self, pat: &Pat, ty: &Ty) {
        let refutable = match &pat.kind {
            PatKind::Lit(_) | PatKind::Path(_) | PatKind::TupleStruct { .. } => true,
            PatKind::Struct { path, .. } => self.resolve_variant_path(path).is_some(),
            _ => false,
        };
        if !refutable {
            return;
        }
        let _ = ty;
        self.diags.push(
            Diagnostic::error("refutable pattern in `let`".to_string())
                .with_code("E0323")
                .primary(
                    pat.span,
                    "this pattern does not match every value - use `match`",
                ),
        );
    }

    /// The substitution that instantiates a nominal type's parameters with the
    /// arguments it was written with. Empty for a non-generic type, and empty
    /// when the arity disagrees rather than zipping a wrong pairing.
    fn nominal_subst(&self, name: &str, args: &[Ty]) -> HashMap<String, Ty> {
        let order = self
            .struct_generic_order
            .get(name)
            .or_else(|| self.enums.get(name).map(|e| &e.generics));
        match order {
            Some(order) if order.len() == args.len() => {
                order.iter().cloned().zip(args.iter().cloned()).collect()
            }
            _ => HashMap::new(),
        }
    }

    /// `expr as T`.
    ///
    /// The source type used to be inferred and then DISCARDED, so any value
    /// cast to any type: `p as i64` on a struct handed the program a heap
    /// ADDRESS, and `n as P` on an integer segfaulted. A cast is the one place
    /// the language lets the author overrule the checker, which is exactly why
    /// it has to say what it will and will not convert.
    fn check_cast(&mut self, from: &Ty, to: &Ty, span: Span) {
        let from = self.cx.resolve_deep(from);
        let to = self.cx.resolve_deep(to);
        if is_unknown(&from) || is_unknown(&to) {
            return;
        }
        // Scalars convert to scalars: numeric widths, and bool/char through an
        // integer. Everything else is a reinterpretation of memory that the
        // backend cannot perform and did not refuse.
        if is_castable_scalar(&from) && is_castable_scalar(&to) {
            return;
        }
        // A no-op cast of an aggregate to its own type is harmless and appears
        // in generic code.
        if from == to {
            return;
        }
        // NARROW, in exactly the way field and method resolution are narrow:
        // only refuse when at least one side is a type this module DECLARES to
        // be an aggregate. A generic parameter, an engine type, or anything
        // else the checker has no picture of is left alone.
        //
        // Measured, not reasoned: the first version refused
        // `(self.sum(zero) as f64)` in the standard library's own `List<T>::mean`,
        // because `T` is a `Ty::Named` that is not a scalar - a correct program,
        // in the prelude appended to EVERY Aurora file. The corpus guard caught
        // it before it left this crate.
        if !self.is_declared_aggregate(&from) && !self.is_declared_aggregate(&to) {
            return;
        }
        self.diags.push(
            Diagnostic::error(format!(
                "cannot cast `{}` to `{}`",
                from.display(),
                to.display()
            ))
            .with_code("E0326")
            .primary(span, "`as` converts between scalar types only"),
        );
    }

    /// An attribute the compiler does not act on is a diagnostic, not silence.
    ///
    /// `docs/02` describes a declarative replication surface - `@replicated`,
    /// `@predict`, `@rpc`, `@aos`, `@derive` - that was never built, and a
    /// program written against it compiled to a program with NONE of that
    /// behaviour and no error. `@totally_made_up` was equally silent, which
    /// means a typo in a real attribute was silent too: `@noreplicat` on a field
    /// simply replicated it.
    ///
    /// The list is `aurora_ast::KNOWN_ATTRS`, beside the shader-stage list and
    /// next to the `Attr` node itself, so there is one place a new attribute is
    /// declared rather than a second copy here.
    fn check_attrs(&mut self, attrs: &[aurora_ast::Attr]) {
        for a in attrs {
            if aurora_ast::is_known_attr(&a.name.name) {
                continue;
            }
            self.diags.push(
                Diagnostic::error(format!("unknown attribute `@{}`", a.name.name))
                    .with_code("E0329")
                    .primary(
                        a.span,
                        "the compiler does not act on this - it would be silently ignored",
                    ),
            );
        }
    }

    /// Is this a type the module DECLARES, whose values are aggregates? A
    /// generic parameter and an engine type are `Ty::Named` too, and neither is
    /// something this pass knows the shape of.
    fn is_declared_aggregate(&self, t: &Ty) -> bool {
        match t {
            Ty::Tuple(_)
            | Ty::Array(..)
            | Ty::Fn(..)
            | Ty::Ref { .. }
            | Ty::Owned(_)
            | Ty::Rc(_) => true,
            Ty::Named(n, _) => self.structs.contains_key(n) || self.enums.contains_key(n),
            _ => false,
        }
    }

    /// `base[index]`.
    fn infer_index(&mut self, base_ty: &Ty, idx_ty: &Ty, base_span: Span, idx_span: Span) -> Ty {
        let base = self.cx.resolve_deep(base_ty);
        let base = peel(&base).clone();
        let idx = self.cx.resolve_deep(idx_ty);
        // The SUBSCRIPT must be an integer. `a["two"]` used to compile, run, and
        // panic with "array index 140025387292760 out of bounds" - the string
        // POINTER used as an offset.
        if !is_unknown(&idx) && !is_int_like(&idx) {
            self.diags.push(
                Diagnostic::error(format!(
                    "an array index must be an integer, found `{}`",
                    idx.display()
                ))
                .with_code("E0324")
                .primary(idx_span, "not an integer"),
            );
        }
        match &base {
            Ty::Array(elem, _) => (**elem).clone(),
            // NARROW, like every other check in this crate: refuse only a base
            // whose shape the module DECLARES, plus the primitives. An engine
            // type, a generic parameter or an unresolved receiver is a
            // `Ty::Named` too and indexing one is not this pass's business.
            Ty::Named(n, _) if !self.structs.contains_key(n) && !self.enums.contains_key(n) => {
                self.cx.fresh()
            }
            _ if is_unknown(&base) || is_vectorish(&base) => self.cx.fresh(),
            other => {
                self.diags.push(
                    Diagnostic::error(format!("`{}` cannot be indexed", other.display()))
                        .with_code("E0324")
                        .primary(base_span, "not an array"),
                );
                Ty::Error
            }
        }
    }

    /// `base.0`, `base.1`, ...
    ///
    /// This answered `Ty::Error` unconditionally - even when the base was a
    /// known `Ty::Tuple` - so `let t = (1, "two"); takes_struct(t.0)` checked
    /// clean and segfaulted.
    fn infer_tuple_field(&mut self, base_ty: &Ty, index: u32, span: Span) -> Ty {
        let base = self.cx.resolve_deep(base_ty);
        let base = peel(&base).clone();
        let Ty::Tuple(elems) = &base else {
            // A struct's `.0`, an engine type, an unresolved receiver: left
            // alone, as before.
            return Ty::Error;
        };
        match elems.get(index as usize) {
            Some(t) => t.clone(),
            None => {
                self.diags.push(
                    Diagnostic::error(format!(
                        "`{}` has {} element(s), so `.{index}` does not exist",
                        base.display(),
                        elems.len()
                    ))
                    .with_code("E0325")
                    .primary(span, "tuple index out of range"),
                );
                Ty::Error
            }
        }
    }

    /// The element type of `a..b`: both endpoints must be the same integer.
    fn range_elem_ty(&mut self, start: Option<&Expr>, end: Option<&Expr>) -> Ty {
        let mut elem: Option<(Span, Ty)> = None;
        for e in [start, end].into_iter().flatten() {
            let t = self.infer(e);
            let rt = self.cx.resolve_deep(&t);
            if !is_unknown(&rt) && !is_int_like(&rt) {
                self.diags.push(
                    Diagnostic::error(format!(
                        "a range bound must be an integer, found `{}`",
                        rt.display()
                    ))
                    .with_code("E0324")
                    .primary(e.span, "not an integer"),
                );
                continue;
            }
            match &elem {
                Some((_, first)) => {
                    let first = first.clone();
                    self.expect(e.span, &first, &t, "range bounds");
                }
                None => elem = Some((e.span, t)),
            }
        }
        elem.map(|(_, t)| t)
            .unwrap_or(Ty::Int(aurora_lexer::IntTy::I64))
    }

    /// `value |> func(args)` is `func(value, args)`.
    ///
    /// Checked by re-inferring it AS that call, so the pipeline form and the
    /// direct form cannot disagree about arity or argument types - which they
    /// did: the pipeline form was checked by nothing, and a documented
    /// `x |> f(a)` reported E0312 because `f` was inferred as a bare value.
    fn infer_pipe(&mut self, value: &Expr, func: &Expr) -> Ty {
        // `x |> f(a)`: prepend `x` to the existing argument list.
        if let ExprKind::Call { callee, args, .. } = &func.kind {
            let mut all = vec![aurora_ast::Arg {
                name: None,
                value: value.clone(),
            }];
            all.extend(args.iter().cloned());
            return self.infer_call(callee, &all);
        }
        // `x |> f`: a bare callee taking exactly the piped value.
        let arg = vec![aurora_ast::Arg {
            name: None,
            value: value.clone(),
        }];
        self.infer_call(func, &arg)
    }

    /// The enum a scrutinee type names, if it names one this module declares.
    fn enum_name_of(&self, ty: &Ty) -> Option<String> {
        match peel(ty) {
            Ty::Named(n, _) if self.enums.contains_key(n) => Some(n.clone()),
            _ => None,
        }
    }

    /// Is this bare binding name a variant of the scrutinee's own enum?
    fn binding_shadows_a_variant(&self, scrut: &Ty, name: &str) -> bool {
        let Some(enum_name) = self.enum_name_of(scrut) else {
            return false;
        };
        // A binding that shadows a local is a deliberate rebinding, not a
        // mis-written variant.
        if self.lookup(name).is_some() {
            return false;
        }
        self.enums[&enum_name]
            .variants
            .iter()
            .any(|v| v.name == name)
    }

    /// Resolve `E::Variant` (or `mod::E::Variant`) against the enum table.
    ///
    /// `Path::split_tail`, which `aurora-codegen`'s `Env::enum_variant` also
    /// calls - ONE rule, rather than this doc claiming to be modelled on that
    /// one. It said so and was wrong: it tried a second candidate, the single
    /// segment before the variant, which codegen has never had.
    ///
    /// Removing it is not a tidy-up. An enum's key is its full mangled path, so
    /// the joined prefix matches whenever anything does; the extra candidate
    /// could only ever have fired for a path with two or more segments before
    /// the variant resolving to a BARE key - that is, `a::E::V` binding to a
    /// top-level `E` that the path does not name. Codegen would then refuse the
    /// same program, so the fallback bought a typecheck the backend rejects.
    ///
    /// Measured before removing it: the whole gate, 130 test binaries, hit the
    /// second candidate zero times.
    fn resolve_variant_path(&self, path: &aurora_ast::Path) -> Option<(String, VariantDef)> {
        let (enum_name, variant) = path.split_tail()?;
        let def = self.enums.get(&enum_name)?;
        let v = def.variants.iter().find(|v| v.name == variant)?;
        Some((enum_name, v.clone()))
    }

    /// The enum type a variant of `enum_name` produces, with fresh arguments,
    /// plus the substitution that instantiates its payload types.
    fn instantiate_enum(&mut self, enum_name: &str) -> (Ty, HashMap<String, Ty>) {
        let gens = self
            .enums
            .get(enum_name)
            .map(|e| e.generics.clone())
            .unwrap_or_default();
        let args: Vec<Ty> = gens.iter().map(|_| self.cx.fresh()).collect();
        let subst = gens.into_iter().zip(args.iter().cloned()).collect();
        (Ty::Named(enum_name.to_string(), args), subst)
    }

    /// `Ev::Hit { dmg: 9 }` - a STRUCT VARIANT literal.
    fn infer_struct_variant(
        &mut self,
        enum_name: &str,
        variant: &VariantDef,
        path: &aurora_ast::Path,
        inits: &[aurora_ast::FieldInit],
    ) -> Ty {
        let (ty, subst) = self.instantiate_enum(enum_name);
        let VariantFields::Named(decls) = &variant.fields else {
            for f in inits {
                if let Some(v) = &f.value {
                    self.infer(v);
                }
            }
            self.diags.push(
                Diagnostic::error(format!(
                    "`{enum_name}::{}` is {}, not a struct variant",
                    variant.name,
                    variant.fields.shape()
                ))
                .with_code("E0322")
                .primary(path.span, "wrong variant shape"),
            );
            return ty;
        };
        let decls = decls.clone();
        for f in inits {
            let value_ty = match &f.value {
                Some(v) => self.infer(v),
                None => self.lookup(&f.name.name).unwrap_or(Ty::Error),
            };
            match decls.iter().find(|(n, _)| *n == f.name.name) {
                Some((_, declared)) => {
                    let declared = subst_ty(declared, &subst);
                    let span = f.value.as_ref().map(|v| v.span).unwrap_or(f.name.span);
                    if let Some(v) = &f.value {
                        self.check_lit_range(v, &declared);
                    }
                    if !is_unknown(&self.cx.resolve_deep(&value_ty)) {
                        self.expect(span, &declared, &value_ty, "variant field");
                    }
                }
                None => self.diags.push(
                    Diagnostic::error(format!(
                        "no field `{}` on `{enum_name}::{}`",
                        f.name.name, variant.name
                    ))
                    .with_code("E0322")
                    .primary(f.name.span, "unknown field"),
                ),
            }
        }
        for (n, _) in &decls {
            if !inits.iter().any(|f| &f.name.name == n) {
                self.diags.push(
                    Diagnostic::error(format!(
                        "missing field `{n}` in `{enum_name}::{}`",
                        variant.name
                    ))
                    .with_code("E0322")
                    .primary(path.span, "this field must be set"),
                );
            }
        }
        ty
    }

    /// A `E::Variant` / `E::Variant(a, b)` PATTERN.
    ///
    /// `elems` is `None` for a bare path pattern and `Some(..)` for a tuple
    /// pattern, because the two are different mistakes: `E::Miss(x)` on a unit
    /// variant and `E::Hit` on a tuple one both used to compile, and the backend
    /// answered the second with an unbounded load off the value.
    fn check_variant_pat(
        &mut self,
        path: &aurora_ast::Path,
        scrut: &Ty,
        span: Span,
        elems: Option<&[Pat]>,
    ) {
        let Some((enum_name, variant)) = self.resolve_variant_path(path) else {
            // Not a variant of anything this module declares. If the scrutinee
            // IS one of our enums, the pattern is a typo or another enum's
            // variant - both of which used to match on tag index alone.
            if let Some(scrut_enum) = self.enum_name_of(scrut) {
                let written = path.joined();
                self.diags.push(
                    Diagnostic::error(format!("`{written}` is not a variant of `{scrut_enum}`"))
                        .with_code("E0321")
                        .primary(span, "no such variant"),
                );
            }
            for p in elems.unwrap_or(&[]) {
                let fresh = self.cx.fresh();
                self.check_pat(p, &fresh);
            }
            return;
        };
        // CROSS-ENUM. `Color::Green` in a `match` on a `Phase` compared tag
        // INDEX only, so it swallowed `Phase::Ready`, and the interpreter and
        // the JIT disagreed about the same program.
        let subst = match self.enum_name_of(scrut) {
            Some(s) if s == enum_name => match peel(scrut) {
                Ty::Named(n, args) => self.nominal_subst(n, args),
                _ => HashMap::new(),
            },
            Some(other) => {
                self.diags.push(
                    Diagnostic::error(format!(
                        "`{enum_name}::{}` is not a variant of `{other}`",
                        variant.name
                    ))
                    .with_code("E0321")
                    .primary(span, "this pattern matches a different enum"),
                );
                HashMap::new()
            }
            None => HashMap::new(),
        };
        match (&variant.fields, elems) {
            (VariantFields::Unit, None) => {}
            (VariantFields::Tuple(tys), Some(pats)) => {
                // A pattern longer than the variant used to load past the value
                // - 32 KB past it, in the probe that found this - because the
                // backend's payload loop was bounded by the PATTERN.
                if tys.len() != pats.len() {
                    self.diags.push(
                        Diagnostic::error(format!(
                            "`{enum_name}::{}` has {} field(s), this pattern has {}",
                            variant.name,
                            tys.len(),
                            pats.len()
                        ))
                        .with_code("E0322")
                        .primary(span, "wrong number of fields"),
                    );
                }
                for (p, t) in pats.iter().zip(tys.iter()) {
                    let t = subst_ty(t, &subst);
                    self.check_pat(p, &t);
                }
                for p in pats.iter().skip(tys.len()) {
                    let fresh = self.cx.fresh();
                    self.check_pat(p, &fresh);
                }
            }
            (fields, given) => {
                let wrote = if given.is_some() {
                    "a tuple pattern"
                } else {
                    "a bare path"
                };
                self.diags.push(
                    Diagnostic::error(format!(
                        "`{enum_name}::{}` is {}, matched here with {wrote}",
                        variant.name,
                        fields.shape()
                    ))
                    .with_code("E0322")
                    .primary(span, "wrong pattern shape for this variant"),
                );
                for p in given.unwrap_or(&[]) {
                    let fresh = self.cx.fresh();
                    self.check_pat(p, &fresh);
                }
            }
        }
    }

    /// A `E::Hit { dmg }` / `P { x, y }` pattern.
    fn check_struct_pat(
        &mut self,
        path: &aurora_ast::Path,
        fields: &[aurora_ast::FieldPat],
        rest: bool,
        scrut: &Ty,
        span: Span,
    ) {
        // The declared fields, from the enum variant or the struct.
        let (decls, owner, subst) =
            if let Some((enum_name, variant)) = self.resolve_variant_path(path) {
                if let Some(other) = self.enum_name_of(scrut) {
                    if other != enum_name {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "`{enum_name}::{}` is not a variant of `{other}`",
                                variant.name
                            ))
                            .with_code("E0321")
                            .primary(span, "this pattern matches a different enum"),
                        );
                    }
                }
                let subst = match peel(scrut) {
                    Ty::Named(n, args) if *n == enum_name => self.nominal_subst(n, args),
                    _ => HashMap::new(),
                };
                match &variant.fields {
                    VariantFields::Named(fs) => (
                        Some(fs.clone()),
                        format!("{enum_name}::{}", variant.name),
                        subst,
                    ),
                    other => {
                        self.diags.push(
                            Diagnostic::error(format!(
                                "`{enum_name}::{}` is {}, matched here with a struct pattern",
                                variant.name,
                                other.shape()
                            ))
                            .with_code("E0322")
                            .primary(span, "wrong pattern shape for this variant"),
                        );
                        (None, String::new(), subst)
                    }
                }
            } else {
                let name = self.declared_name(path);
                let subst = match peel(scrut) {
                    Ty::Named(n, args) if *n == name => self.nominal_subst(n, args),
                    _ => HashMap::new(),
                };
                (self.structs.get(&name).cloned(), name, subst)
            };
        for fp in fields {
            let declared = decls.as_ref().and_then(|ds| {
                ds.iter()
                    .find(|(n, _)| *n == fp.name.name)
                    .map(|(_, t)| subst_ty(t, &subst))
            });
            if declared.is_none() && decls.is_some() {
                self.diags.push(
                    Diagnostic::error(format!("no field `{}` on `{owner}`", fp.name.name))
                        .with_code("E0322")
                        .primary(fp.name.span, "unknown field"),
                );
            }
            let t = match declared {
                Some(t) => t,
                None => self.cx.fresh(),
            };
            match &fp.pat {
                Some(p) => self.check_pat(p, &t),
                None => self.bind(&fp.name.name, t),
            }
        }
        // A struct pattern that omits fields without `..` binds nothing for
        // them, which is legal in Aurora; nothing to report.
        let _ = rest;
    }
}

/// The tuple type yielded by iterating a `query<...>` (data terms only).
fn query_elem_ty(q: &QueryExpr) -> Ty {
    let mut parts = Vec::new();
    for term in &q.terms {
        let part = match term {
            QTerm::Read(p) => Ty::reference(false, named(p)),
            QTerm::Write(p) => Ty::reference(true, named(p)),
            QTerm::OptRead(_) | QTerm::OptWrite(_) => Ty::named("Option"),
            QTerm::Entity => Ty::named("Entity"),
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

/// The component a query term names, under the name its DECLARATION carries.
///
/// `query<&mut sim::Body>` binds a `sim::Body`, not a `Body`. This read the last
/// segment only, so every module's `Body` was the same type: poly-souls declares
/// `component Body` in both `bodies` and `sim`, and `query<&sim::Body>` handed
/// back the OTHER one - `b.want_x` then failed to compile as "no field `want_x`
/// on `Body`", naming a type the program never declared. Codegen saw the bare
/// name too, did not find it among the components, and silently emitted no write
/// record for any of them.
fn named(p: &aurora_ast::Path) -> Ty {
    Ty::named(p.joined())
}

/// Look through every wrapper that does not change WHICH type a value has:
/// `&T`, `&mut T`, `~T`, `rc<T>`.
///
/// This peel existed three times - in `infer_field`, and it was needed twice
/// more for a scrutinee and an index base - which is two copies too many for a
/// rule that decides whether a check fires at all. One function now.
fn peel(ty: &Ty) -> &Ty {
    let mut cur = ty;
    loop {
        match cur {
            Ty::Ref { inner, .. } | Ty::Owned(inner) | Ty::Rc(inner) => cur = inner,
            _ => return cur,
        }
    }
}

/// Replace the nominal name `Self` with the impl's concrete type.
fn subst_self(ty: &Ty, concrete: &Ty) -> Ty {
    let mut one = HashMap::new();
    one.insert("Self".to_string(), concrete.clone());
    subst_ty(ty, &one)
}

/// Substitute generic type-parameter names with their instantiated types.
fn subst_ty(ty: &Ty, subst: &HashMap<String, Ty>) -> Ty {
    match ty {
        // A bare parameter (`T`) is replaced; an APPLIED nominal type
        // (`Box<T>`) keeps its head and substitutes into its arguments, which is
        // what makes `impl<T> Box<T> { fn get(self) -> T }` instantiate.
        Ty::Named(n, args) if args.is_empty() => {
            subst.get(n).cloned().unwrap_or_else(|| ty.clone())
        }
        Ty::Named(n, args) => {
            Ty::Named(n.clone(), args.iter().map(|t| subst_ty(t, subst)).collect())
        }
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

/// EVERY integer literal this expression can evaluate to, with where it is
/// written, looking through the forms that merely FORWARD a value.
///
/// A matcher that recognises a SHAPE has to look through everything that only
/// passes a value along, and it has to look through ALL of it. That is the
/// lesson `captures_of` paid for, where one pair of parentheses switched an
/// entire safety pass off - so the list is not hand-rolled here. It is
/// `aurora_ast::visit::forwarded_values`, the one place that fact is written
/// down: parentheses, a block / `unsafe` / `arena` tail, BOTH branches of an
/// `if`, every `match` arm body, a region value and `?`.
///
/// EVERY literal, not the first one: `let a: u8 = if c { 4 } else { 300 }` is
/// out of range on one branch and in range on the other, and a check that
/// stopped at the first would report nothing.
///
/// A unary minus is NOT a forwarding form - it changes the value - so it is
/// handled here, by negating what the operand yields.
fn literal_ints(e: &Expr, out: &mut Vec<(Span, i128)>) {
    if let ExprKind::Int(v, _) = &e.kind {
        out.push((e.span, *v as i128));
        return;
    }
    if let ExprKind::Unary(UnOp::Neg, inner) = &e.kind {
        let from = out.len();
        literal_ints(inner, out);
        for (span, v) in &mut out[from..] {
            *span = e.span;
            *v = -*v;
        }
        return;
    }
    for forwarded in aurora_ast::visit::forwarded_values(e) {
        literal_ints(forwarded, out);
    }
}

/// The inclusive range of an integer width.
fn int_range(w: aurora_lexer::IntTy) -> (i128, i128) {
    use aurora_lexer::IntTy::*;
    match w {
        I8 => (i8::MIN as i128, i8::MAX as i128),
        I16 => (i16::MIN as i128, i16::MAX as i128),
        I32 => (i32::MIN as i128, i32::MAX as i128),
        I64 => (i64::MIN as i128, i64::MAX as i128),
        U8 => (0, u8::MAX as i128),
        U16 => (0, u16::MAX as i128),
        U32 => (0, u32::MAX as i128),
        U64 => (0, u64::MAX as i128),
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

/// May `as` convert to and from this type?
///
/// Numbers, `bool` and `char` are one machine word and the backend can widen,
/// narrow or reinterpret them. An aggregate cannot be: `p as i64` on a struct
/// handed the program a heap ADDRESS and `n as P` on an integer segfaulted, both
/// from source containing no `unsafe`.
fn is_castable_scalar(t: &Ty) -> bool {
    matches!(
        t,
        Ty::Int(_) | Ty::IntLit | Ty::Float(_) | Ty::FloatLit | Ty::Bool | Ty::Char
    )
}

#[cfg(test)]
mod tests;

/// An ABI return type as a checker type, or `None` when the row returns nothing
/// or something the checker does not model.
///
/// `Str` is the two-slot string RESULT convention on a `text` row, which is an
/// Aurora `str` at the source level.
/// An ABI PARAMETER type as a checker type, or `None` for a slot the call site
/// does not spell (`Ptr`) or a shape the checker cannot judge (`Arr`, whose
/// element type the row does not carry).
fn abi_param_ty(t: aurora_abi::Ty) -> Option<Ty> {
    match t {
        aurora_abi::Ty::I64 => Some(Ty::Int(aurora_lexer::IntTy::I64)),
        aurora_abi::Ty::F64 => Some(Ty::Float(aurora_lexer::FloatTy::F64)),
        aurora_abi::Ty::Str => Some(Ty::Str),
        aurora_abi::Ty::Bool => Some(Ty::Bool),
        aurora_abi::Ty::Ptr | aurora_abi::Ty::Arr => None,
    }
}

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
