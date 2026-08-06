//! Type representation and a Hindley-Milner-style unification engine (grammar
//! spec §7). This is the core the bidirectional type checker will drive; it is
//! deliberately independent of the AST so it can be tested in isolation.
//!
//! Inference variables live in [`InferCtx`] as a union-find of substitutions.
//! `unify` makes two types equal (binding variables, occurs-checked), and
//! `resolve_deep` reads back a fully-substituted type once inference settles.
//!
//! Note (current limitation): numeric literals are given concrete default types
//! (`i32`/`f32`) at construction rather than via numeric inference variables, so
//! `let x: u8 = 1` defaulting is not modelled yet — that arrives with the
//! bidirectional checker's literal handling.
//!
//! **Place in the graph.** Sits on `lexer` alone; used by `typeck`.
//!
//! **Never.** Never touches the AST. It knows types and unification, not the program they came from.

use aurora_lexer::{FloatTy, IntTy};

/// A type. `Var` is an inference variable resolved through [`InferCtx`].
#[derive(Clone, Debug, PartialEq)]
pub enum Ty {
    Unit,
    Bool,
    Char,
    Str,
    Int(IntTy),
    Float(FloatTy),
    /// An unsuffixed integer literal — unifies with any concrete integer type
    /// (but not bool/float). Defaults to `i32` if never constrained.
    IntLit,
    /// An unsuffixed float literal — unifies with any concrete float type.
    FloatLit,
    /// `VecN` for N in 2..=4.
    Vec(u8),
    /// Square `MatN`.
    Mat(u8),
    Quat,
    Color,
    /// A nominal type: struct, enum, or component, referenced by name, APPLIED
    /// to its type arguments (empty for a non-generic type).
    ///
    /// The arguments used to be dropped on the floor: `convert` walked
    /// `Option<Foo>`'s argument list purely to report an undefined name inside
    /// it and then returned a bare `Named("Option")`. Two consequences, one in
    /// each direction. `Box<i64>` and `Box<str>` were THE SAME TYPE, so
    /// `let a: Box<i64> = Box { v: "hello" }` checked clean; and a field read
    /// `b.v` on a `Box<i64>` handed back the DECLARED field type - the bare
    /// parameter `T` - so `fn get(b: Box<i64>) -> i64 { b.v }`, a correct
    /// program, was refused with "expected `i64`, found `T`".
    ///
    /// Carrying the arguments fixes both from one place: unification compares
    /// them, and a field/method/variant lookup substitutes them.
    Named(String, Vec<Ty>),
    /// A trait object `dyn Trait`, carrying the trait's name.
    ///
    /// Modelled, not laundered. This used to convert to [`Ty::Error`], which
    /// unifies with everything - so a `dyn Speaker` return accepted a struct
    /// with no `impl Speaker` at all, and the backend then read that struct's
    /// first bytes as a fat pointer and dereferenced them. A trait object
    /// unifies only with the same trait object; going from a concrete type TO
    /// one is a coercion, and which types implement a trait is program
    /// knowledge, so that rule lives in `typeck` (see [`InferCtx::coerce`]).
    Dyn(String),
    Tuple(Vec<Ty>),
    Ref {
        mutable: bool,
        inner: Box<Ty>,
    },
    Owned(Box<Ty>),
    Rc(Box<Ty>),
    Array(Box<Ty>, Option<u64>),
    Fn(Vec<Ty>, Box<Ty>),
    /// Inference variable (index into `InferCtx`).
    Var(u32),
    /// Propagated type error; unifies with anything to avoid error cascades.
    Error,
}

impl Ty {
    pub fn unit() -> Ty {
        Ty::Unit
    }

    /// A nominal type with no type arguments - `Entity`, `Query`, a plain
    /// `struct P`. One constructor rather than `Ty::Named(n, vec![])` spelled at
    /// thirty call sites, so a name is never accidentally given arguments it
    /// does not have.
    pub fn named(name: impl Into<String>) -> Ty {
        Ty::Named(name.into(), Vec::new())
    }
    pub fn reference(mutable: bool, inner: Ty) -> Ty {
        Ty::Ref {
            mutable,
            inner: Box::new(inner),
        }
    }

    /// A short human-facing rendering for diagnostics.
    pub fn display(&self) -> String {
        match self {
            Ty::Unit => "()".into(),
            Ty::Bool => "bool".into(),
            Ty::Char => "char".into(),
            Ty::Str => "str".into(),
            Ty::Int(t) => format!("{t:?}").to_lowercase(),
            Ty::Float(t) => format!("{t:?}").to_lowercase(),
            Ty::IntLit => "{integer}".into(),
            Ty::FloatLit => "{float}".into(),
            Ty::Vec(n) => format!("Vec{n}"),
            Ty::Mat(n) => format!("Mat{n}"),
            Ty::Quat => "Quat".into(),
            Ty::Color => "Color".into(),
            Ty::Named(n, args) if args.is_empty() => n.clone(),
            Ty::Named(n, args) => {
                let inner: Vec<_> = args.iter().map(Ty::display).collect();
                format!("{n}<{}>", inner.join(", "))
            }
            Ty::Dyn(tr) => format!("dyn {tr}"),
            Ty::Tuple(ts) => {
                let inner: Vec<_> = ts.iter().map(Ty::display).collect();
                format!("({})", inner.join(", "))
            }
            Ty::Ref { mutable, inner } => {
                format!("&{}{}", if *mutable { "mut " } else { "" }, inner.display())
            }
            Ty::Owned(t) => format!("~{}", t.display()),
            Ty::Rc(t) => format!("rc<{}>", t.display()),
            Ty::Array(t, Some(n)) => format!("[{}; {n}]", t.display()),
            Ty::Array(t, None) => format!("[{}]", t.display()),
            Ty::Fn(params, ret) => {
                let ps: Vec<_> = params.iter().map(Ty::display).collect();
                format!("fn({}) -> {}", ps.join(", "), ret.display())
            }
            Ty::Var(id) => format!("?{id}"),
            Ty::Error => "<error>".into(),
        }
    }
}

/// A unification failure: the two types could not be made equal.
#[derive(Clone, Debug, PartialEq)]
pub struct TypeError {
    pub expected: String,
    pub found: String,
    pub message: String,
}

/// The inference context: a growable union-find of variable substitutions.
#[derive(Default)]
pub struct InferCtx {
    subst: Vec<Option<Ty>>,
}

impl InferCtx {
    pub fn new() -> InferCtx {
        InferCtx::default()
    }

    /// Allocate a fresh inference variable.
    pub fn fresh(&mut self) -> Ty {
        let id = self.subst.len() as u32;
        self.subst.push(None);
        Ty::Var(id)
    }

    /// Follow variable bindings one level (does not recurse into compounds).
    pub fn resolve_shallow(&self, ty: &Ty) -> Ty {
        let mut cur = ty.clone();
        while let Ty::Var(id) = cur {
            match &self.subst[id as usize] {
                Some(bound) => cur = bound.clone(),
                None => break,
            }
        }
        cur
    }

    /// Fully substitute all variables, recursing into compound types. Remaining
    /// unbound variables are left as `Var`.
    pub fn resolve_deep(&self, ty: &Ty) -> Ty {
        let shallow = self.resolve_shallow(ty);
        match shallow {
            Ty::Tuple(ts) => Ty::Tuple(ts.iter().map(|t| self.resolve_deep(t)).collect()),
            Ty::Ref { mutable, inner } => Ty::Ref {
                mutable,
                inner: Box::new(self.resolve_deep(&inner)),
            },
            Ty::Owned(t) => Ty::Owned(Box::new(self.resolve_deep(&t))),
            Ty::Rc(t) => Ty::Rc(Box::new(self.resolve_deep(&t))),
            Ty::Array(t, n) => Ty::Array(Box::new(self.resolve_deep(&t)), n),
            Ty::Fn(params, ret) => Ty::Fn(
                params.iter().map(|t| self.resolve_deep(t)).collect(),
                Box::new(self.resolve_deep(&ret)),
            ),
            // A nominal type's ARGUMENTS are types and must resolve too, or
            // `Box<?3>` reads back as `Box<?3>` after `?3` is known and every
            // later comparison against it is made against a variable.
            Ty::Named(n, args) => Ty::Named(n, args.iter().map(|t| self.resolve_deep(t)).collect()),
            other => other,
        }
    }

    /// Make `a` and `b` equal, binding inference variables as needed.
    pub fn unify(&mut self, a: &Ty, b: &Ty) -> Result<(), TypeError> {
        let ra = self.resolve_shallow(a);
        let rb = self.resolve_shallow(b);
        match (&ra, &rb) {
            // Errors absorb to prevent cascades.
            (Ty::Error, _) | (_, Ty::Error) => Ok(()),

            (Ty::Var(i), Ty::Var(j)) if i == j => Ok(()),
            (Ty::Var(i), other) | (other, Ty::Var(i)) => self.bind(*i, other),

            (Ty::Unit, Ty::Unit)
            | (Ty::Bool, Ty::Bool)
            | (Ty::Char, Ty::Char)
            | (Ty::Str, Ty::Str)
            | (Ty::Quat, Ty::Quat)
            | (Ty::Color, Ty::Color) => Ok(()),

            (Ty::Int(x), Ty::Int(y)) if x == y => Ok(()),
            (Ty::Float(x), Ty::Float(y)) if x == y => Ok(()),

            // Numeric literals adapt to any concrete numeric type of the right
            // kind (but not across kinds, and not to bool).
            (Ty::IntLit, Ty::IntLit) => Ok(()),
            (Ty::FloatLit, Ty::FloatLit) => Ok(()),
            (Ty::IntLit, Ty::Int(_)) | (Ty::Int(_), Ty::IntLit) => Ok(()),
            (Ty::FloatLit, Ty::Float(_)) | (Ty::Float(_), Ty::FloatLit) => Ok(()),
            (Ty::Vec(x), Ty::Vec(y)) if x == y => Ok(()),
            (Ty::Mat(x), Ty::Mat(y)) if x == y => Ok(()),
            // Same name AND same arguments. `Box<i64>` and `Box<str>` were one
            // type until the arguments were carried; comparing them here is
            // what makes them two.
            (Ty::Named(x, xs), Ty::Named(y, ys)) if x == y && xs.len() == ys.len() => {
                for (a, b) in xs.iter().zip(ys.iter()) {
                    // Report the WHOLE types when an argument disagrees.
                    // "expected `i64`, found `str`" for a `Box<i64>` against a
                    // `Box<str>` names a mismatch the reader cannot see in
                    // their own source.
                    if self.unify(a, b).is_err() {
                        let ra = self.resolve_deep(&ra);
                        let rb = self.resolve_deep(&rb);
                        return Err(TypeError {
                            expected: ra.display(),
                            found: rb.display(),
                            message: format!(
                                "expected `{}`, found `{}`",
                                ra.display(),
                                rb.display()
                            ),
                        });
                    }
                }
                Ok(())
            }
            (Ty::Dyn(x), Ty::Dyn(y)) if x == y => Ok(()),

            (Ty::Tuple(xs), Ty::Tuple(ys)) if xs.len() == ys.len() => {
                for (x, y) in xs.iter().zip(ys.iter()) {
                    self.unify(x, y)?;
                }
                Ok(())
            }
            (
                Ty::Ref {
                    mutable: m1,
                    inner: i1,
                },
                Ty::Ref {
                    mutable: m2,
                    inner: i2,
                },
            ) if m1 == m2 => self.unify(i1, i2),
            (Ty::Owned(x), Ty::Owned(y)) | (Ty::Rc(x), Ty::Rc(y)) => self.unify(x, y),
            (Ty::Array(x, n1), Ty::Array(y, n2)) if n1 == n2 => self.unify(x, y),
            (Ty::Fn(p1, r1), Ty::Fn(p2, r2)) if p1.len() == p2.len() => {
                for (x, y) in p1.iter().zip(p2.iter()) {
                    self.unify(x, y)?;
                }
                self.unify(r1, r2)
            }

            _ => Err(TypeError {
                expected: ra.display(),
                found: rb.display(),
                message: format!("expected `{}`, found `{}`", ra.display(), rb.display()),
            }),
        }
    }

    /// May a value of type `found` be used where `expected` is required?
    ///
    /// `unify` answers "are these the same type". This answers the weaker
    /// question, and it is the ONLY place the language's implicit conversions
    /// are written down. Everything `unify` accepts, this accepts; on top of
    /// that there is exactly one structural rule:
    ///
    /// ```text
    /// [T; N]       ->  [T]          an array is a slice of the whole of itself
    /// &[T; N]      ->  &[T]
    /// &mut [T; N]  ->  &mut [T]
    /// ```
    ///
    /// One direction only. A slice carries its length at runtime and an array
    /// carries it in the type, so a slice may never stand in for an array -
    /// there would be no length to check the indexing against.
    ///
    /// `unify` itself is deliberately NOT changed: a slice and an array must go
    /// on being different types everywhere else (a comparison, an `if`'s two
    /// branches, a generic instantiation), or the distinction that makes the
    /// bounds check meaningful evaporates.
    ///
    /// The other coercion the language has - a concrete type to `dyn Trait` -
    /// needs to know which types implement which trait, which is knowledge
    /// about the PROGRAM rather than about types, so it sits one layer up in
    /// `typeck` and delegates here for everything else.
    pub fn coerce(&mut self, expected: &Ty, found: &Ty) -> Result<(), TypeError> {
        let e = self.resolve_shallow(expected);
        let f = self.resolve_shallow(found);
        match (&e, &f) {
            (Ty::Array(et, None), Ty::Array(ft, Some(_))) => self.unify(et, ft),
            // Under a reference the same rule applies, and mutability must
            // still match exactly - `unify` says so and coercion must not
            // quietly relax it.
            (
                Ty::Ref {
                    mutable: m1,
                    inner: ei,
                },
                Ty::Ref {
                    mutable: m2,
                    inner: fi,
                },
            ) if m1 == m2 => self.coerce(ei, fi),
            _ => self.unify(&e, &f),
        }
    }

    fn bind(&mut self, var: u32, ty: &Ty) -> Result<(), TypeError> {
        if self.occurs(var, ty) {
            return Err(TypeError {
                expected: format!("?{var}"),
                found: ty.display(),
                message: format!("infinite type: `?{var}` occurs in `{}`", ty.display()),
            });
        }
        self.subst[var as usize] = Some(ty.clone());
        Ok(())
    }

    /// Occurs check: does `var` appear anywhere inside `ty` (after resolution)?
    fn occurs(&self, var: u32, ty: &Ty) -> bool {
        match self.resolve_shallow(ty) {
            Ty::Var(id) => id == var,
            Ty::Tuple(ts) => ts.iter().any(|t| self.occurs(var, t)),
            Ty::Ref { inner, .. } | Ty::Owned(inner) | Ty::Rc(inner) | Ty::Array(inner, _) => {
                self.occurs(var, &inner)
            }
            Ty::Fn(params, ret) => {
                params.iter().any(|t| self.occurs(var, t)) || self.occurs(var, &ret)
            }
            Ty::Named(_, args) => args.iter().any(|t| self.occurs(var, t)),
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aurora_lexer::IntTy;

    #[test]
    fn unify_concrete_equal_and_mismatch() {
        let mut cx = InferCtx::new();
        assert!(cx.unify(&Ty::Bool, &Ty::Bool).is_ok());
        assert!(cx.unify(&Ty::Int(IntTy::I32), &Ty::Int(IntTy::I32)).is_ok());
        let err = cx.unify(&Ty::Bool, &Ty::Int(IntTy::I32)).unwrap_err();
        assert_eq!(err.expected, "bool");
        assert_eq!(err.found, "i32");
    }

    #[test]
    fn variable_binds_and_resolves() {
        let mut cx = InferCtx::new();
        let v = cx.fresh();
        cx.unify(&v, &Ty::Vec(3)).unwrap();
        assert_eq!(cx.resolve_deep(&v), Ty::Vec(3));
    }

    #[test]
    fn transitive_variable_unification() {
        let mut cx = InferCtx::new();
        let a = cx.fresh();
        let b = cx.fresh();
        cx.unify(&a, &b).unwrap();
        cx.unify(&b, &Ty::Float(FloatTy::F32)).unwrap();
        assert_eq!(cx.resolve_deep(&a), Ty::Float(FloatTy::F32));
    }

    #[test]
    fn tuple_structural_unification() {
        let mut cx = InferCtx::new();
        let v = cx.fresh();
        let lhs = Ty::Tuple(vec![Ty::Bool, v.clone()]);
        let rhs = Ty::Tuple(vec![Ty::Bool, Ty::Vec(2)]);
        cx.unify(&lhs, &rhs).unwrap();
        assert_eq!(cx.resolve_deep(&v), Ty::Vec(2));
    }

    #[test]
    fn tuple_arity_mismatch_fails() {
        let mut cx = InferCtx::new();
        let lhs = Ty::Tuple(vec![Ty::Bool]);
        let rhs = Ty::Tuple(vec![Ty::Bool, Ty::Bool]);
        assert!(cx.unify(&lhs, &rhs).is_err());
    }

    #[test]
    fn ref_mutability_must_match() {
        let mut cx = InferCtx::new();
        let shared = Ty::reference(false, Ty::Bool);
        let mutable = Ty::reference(true, Ty::Bool);
        assert!(cx.unify(&shared, &mutable).is_err());
    }

    #[test]
    fn occurs_check_prevents_infinite_type() {
        let mut cx = InferCtx::new();
        let v = cx.fresh();
        // v = (v, bool) would be infinite.
        let recursive = Ty::Tuple(vec![v.clone(), Ty::Bool]);
        assert!(cx.unify(&v, &recursive).is_err());
    }

    #[test]
    fn error_absorbs() {
        let mut cx = InferCtx::new();
        assert!(cx.unify(&Ty::Error, &Ty::Bool).is_ok());
        assert!(cx.unify(&Ty::Int(IntTy::I32), &Ty::Error).is_ok());
    }

    // ---- coercion -------------------------------------------------------
    //
    // Each of these states the rule in the vocabulary of the SPEC ("an array
    // may be used where a slice is required, and not the other way round"),
    // never by asking the implementation what it thinks the rule is.

    fn arr(n: u64) -> Ty {
        Ty::Array(Box::new(Ty::Int(IntTy::I64)), Some(n))
    }
    fn slice() -> Ty {
        Ty::Array(Box::new(Ty::Int(IntTy::I64)), None)
    }

    #[test]
    fn array_coerces_to_slice() {
        let mut cx = InferCtx::new();
        cx.coerce(&slice(), &arr(3)).unwrap();
    }

    #[test]
    fn slice_does_not_coerce_to_array() {
        let mut cx = InferCtx::new();
        assert!(cx.coerce(&arr(3), &slice()).is_err());
    }

    #[test]
    fn array_to_slice_still_checks_the_element_type() {
        let mut cx = InferCtx::new();
        let f64_slice = Ty::Array(Box::new(Ty::Float(FloatTy::F64)), None);
        assert!(cx.coerce(&f64_slice, &arr(3)).is_err());
    }

    #[test]
    fn coercion_is_not_unification() {
        // The distinction has to survive OUTSIDE the coercion positions, or
        // the runtime length a slice carries means nothing.
        let mut cx = InferCtx::new();
        assert!(cx.unify(&slice(), &arr(3)).is_err());
    }

    #[test]
    fn array_to_slice_under_a_reference() {
        let mut cx = InferCtx::new();
        cx.coerce(
            &Ty::reference(false, slice()),
            &Ty::reference(false, arr(3)),
        )
        .unwrap();
        cx.coerce(&Ty::reference(true, slice()), &Ty::reference(true, arr(3)))
            .unwrap();
        // Mutability is not relaxed by coercion.
        assert!(cx
            .coerce(&Ty::reference(true, slice()), &Ty::reference(false, arr(3)))
            .is_err());
    }

    #[test]
    fn coerce_falls_back_to_unify() {
        let mut cx = InferCtx::new();
        let v = cx.fresh();
        cx.coerce(&v, &Ty::Bool).unwrap();
        assert_eq!(cx.resolve_deep(&v), Ty::Bool);
        assert!(cx.coerce(&Ty::Bool, &Ty::Int(IntTy::I32)).is_err());
    }

    #[test]
    fn trait_objects_unify_by_trait_name_only() {
        let mut cx = InferCtx::new();
        cx.unify(&Ty::Dyn("Speaker".into()), &Ty::Dyn("Speaker".into()))
            .unwrap();
        assert!(cx
            .unify(&Ty::Dyn("Speaker".into()), &Ty::Dyn("Walker".into()))
            .is_err());
        // A concrete type is NOT a trait object by unification - going from one
        // to the other is a coercion that needs the impl table.
        assert!(cx
            .unify(&Ty::Dyn("Speaker".into()), &Ty::named("Cat"))
            .is_err());
        assert_eq!(Ty::Dyn("Speaker".into()).display(), "dyn Speaker");
    }

    /// `Box<i64>` and `Box<str>` are DIFFERENT types. They were the same one
    /// while the arguments were discarded, which is why
    /// `let a: Box<i64> = Box { v: "hello" }` checked clean.
    #[test]
    fn a_nominal_types_arguments_are_part_of_it() {
        let mut cx = InferCtx::new();
        let boxi = Ty::Named("Box".into(), vec![Ty::Int(IntTy::I64)]);
        let boxs = Ty::Named("Box".into(), vec![Ty::Str]);
        assert!(cx.unify(&boxi, &boxi.clone()).is_ok());
        let err = cx.unify(&boxi, &boxs).unwrap_err();
        assert_eq!(err.expected, "Box<i64>");
        assert_eq!(err.found, "Box<str>");
        // A bare name and an applied one are also different, and the arity is
        // compared before the arguments are.
        assert!(cx.unify(&Ty::named("Box"), &boxi).is_err());
    }

    /// An argument position is a real inference position: unifying through it
    /// must bind the variable, and `resolve_deep` must read it back.
    #[test]
    fn a_nominal_argument_is_an_inference_position() {
        let mut cx = InferCtx::new();
        let v = cx.fresh();
        let hole = Ty::Named("Box".into(), vec![v.clone()]);
        let full = Ty::Named("Box".into(), vec![Ty::Vec(3)]);
        cx.unify(&hole, &full).unwrap();
        assert_eq!(cx.resolve_deep(&v), Ty::Vec(3));
        assert_eq!(cx.resolve_deep(&hole), full);
    }

    /// The occurs check must look inside arguments too, or `?0 = Box<?0>` is
    /// accepted and `resolve_deep` never terminates.
    #[test]
    fn occurs_check_looks_inside_nominal_arguments() {
        let mut cx = InferCtx::new();
        let v = cx.fresh();
        let recursive = Ty::Named("Box".into(), vec![v.clone()]);
        assert!(cx.unify(&v, &recursive).is_err());
    }

    #[test]
    fn fn_type_unification() {
        let mut cx = InferCtx::new();
        let r = cx.fresh();
        let f1 = Ty::Fn(vec![Ty::Int(IntTy::I32)], Box::new(r.clone()));
        let f2 = Ty::Fn(vec![Ty::Int(IntTy::I32)], Box::new(Ty::Bool));
        cx.unify(&f1, &f2).unwrap();
        assert_eq!(cx.resolve_deep(&r), Ty::Bool);
    }
}
