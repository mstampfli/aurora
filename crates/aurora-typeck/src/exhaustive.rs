//! Exhaustiveness and reachability for `match`, by Maranget's usefulness
//! algorithm over a pattern MATRIX.
//!
//! # Why a matrix and not a variant count
//!
//! The obvious implementation - collect the variants the arms name, compare to
//! the enum's variant list - is wrong in a way that is worse than doing nothing,
//! because it reports "exhaustive" for programs that are not:
//!
//! ```text
//! match (a, b) { (A::X, B::P) => .., (A::Y, B::Q) => .. }   two enums, 2 of 4 pairs
//! match e { E::Hit(Dir::N) => .., E::Miss => .. }           nested, N of the directions
//! match p { Phase::Idle if n > 0 => .., .. }                a guard is not coverage
//! ```
//!
//! All three are shapes Aurora already has, and the tuple one dies in the
//! backend today as "unsupported match pattern in JIT" with no line number. One
//! algorithm over a matrix judges every one of them, and hands back the WITNESS
//! (a concrete uncovered value), which is what makes the diagnostic say what to
//! add rather than just that something is missing.
//!
//! # The algorithm
//!
//! `useful(matrix, q)` asks: is there a value matched by `q` and by no row of
//! `matrix`? Exhaustiveness is `useful(all_arms, [_])` - if a wildcard is still
//! useful, some value reaches no arm. Reachability of arm `i` is
//! `useful(arms[..i], arms[i])`. The recursion is Maranget's:
//!
//! * `q` starts with a constructor `c`: specialise the matrix by `c` and recur;
//! * `q` starts with a wildcard, and the head column's constructors are
//!   COMPLETE: recur once per constructor;
//! * `q` starts with a wildcard and the head column is incomplete: take the
//!   default matrix (rows whose head is a wildcard) and recur.
//!
//! A guarded arm never enters the matrix: `Phase::Ready if n > 0` covers
//! `Phase::Ready` only when the guard holds, and nothing here can know that.
//!
//! **Place in the graph.** A private module of `aurora-typeck`; it sees types
//! and patterns, never the backend.

use aurora_ast::{MatchArm, Pat, PatKind};
use aurora_diag::Diagnostic;
use aurora_span::Span;
use aurora_types::Ty;

use crate::{peel, Typeck, VariantFields};

/// A pattern constructor: the head of a pattern, and how many sub-patterns it
/// carries.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Ctor {
    /// An enum variant, by name.
    Variant(String),
    /// `true` / `false`.
    Bool(bool),
    /// A tuple or a struct: one constructor covering a product of fields.
    Single,
    /// A literal from a space no finite enumeration can cover (integers,
    /// floats, strings, chars). Two different literals are two constructors,
    /// and the space is NEVER complete, so only a wildcard closes it.
    Opaque(String),
}

/// The set of constructors a type can be taken apart into, when that set is
/// finite and the checker knows all of it.
enum Space {
    /// Finite and known: matching every member is exhaustive.
    Finite(Vec<Ctor>),
    /// Infinite or unmodelled: only a wildcard or a binding is exhaustive.
    Open,
}

impl Typeck {
    /// Report a non-exhaustive `match`, and any arm that cannot be reached.
    ///
    /// Silent when the scrutinee's type does not resolve to something this
    /// module declares - but "silent when the type is unknown" is the
    /// check-that-skips failure, so `exhaustive_match.rs` has a deliberately
    /// non-exhaustive test for every SHAPE the scrutinee's type can arrive
    /// through (parameter, annotated `let`, struct field, `self` in an impl,
    /// call result, `&T`, array element, `for` binding). If one of those stops
    /// resolving, that test fails rather than passing by not looking.
    pub(crate) fn check_exhaustive(&mut self, scrut: &Ty, arms: &[MatchArm], span: Span) {
        let scrut = self.cx.resolve_deep(scrut);
        let scrut = peel(&scrut).clone();
        if matches!(self.space_of(&scrut), Space::Open) && !matches!(scrut, Ty::Tuple(_)) {
            // Nothing finite to be exhaustive over: `match n { .. }` on an i64
            // needs a wildcard, and that IS judged - `useful` says an open
            // space is only closed by one - but a type the checker does not
            // model at all must not produce a diagnostic.
            if !self.is_modelled(&scrut) {
                return;
            }
        }

        // Only UNGUARDED arms contribute coverage.
        let mut matrix: Vec<Vec<Pat>> = Vec::new();
        for arm in arms {
            let row = vec![arm.pat.clone()];
            if arm.guard.is_none() {
                // Reachability is judged against everything ABOVE this arm,
                // including guarded ones - an arm under `_ =>` is unreachable
                // however the arms above are written.
                if !self.useful(&matrix, &row, std::slice::from_ref(&scrut)) {
                    self.diags.push(
                        Diagnostic::warning("unreachable match arm".to_string())
                            .with_code("E0319")
                            .primary(arm.pat.span, "no value reaches this arm"),
                    );
                }
                matrix.push(row);
            }
        }

        let wildcard = vec![Pat {
            kind: PatKind::Wild,
            span,
        }];
        if self.useful(&matrix, &wildcard, std::slice::from_ref(&scrut)) {
            let witness = self.witness(&matrix, std::slice::from_ref(&scrut));
            self.diags.push(
                Diagnostic::error(format!("non-exhaustive `match` on `{}`", scrut.display()))
                    .with_code("E0318")
                    .primary(
                        span,
                        format!("`{witness}` is not covered - add an arm for it, or `_`"),
                    ),
            );
        }
    }

    /// Does the checker have a full picture of this type's values?
    fn is_modelled(&self, ty: &Ty) -> bool {
        match ty {
            Ty::Bool | Ty::Tuple(_) => true,
            Ty::Named(n, _) => self.enums.contains_key(n) || self.structs.contains_key(n),
            _ => false,
        }
    }

    /// The constructors of a type, when they are finite and fully known.
    fn space_of(&self, ty: &Ty) -> Space {
        match peel(ty) {
            Ty::Bool => Space::Finite(vec![Ctor::Bool(false), Ctor::Bool(true)]),
            Ty::Tuple(_) => Space::Finite(vec![Ctor::Single]),
            Ty::Named(n, _) => match self.enums.get(n) {
                Some(def) => Space::Finite(
                    def.variants
                        .iter()
                        .map(|v| Ctor::Variant(v.name.clone()))
                        .collect(),
                ),
                // A struct is one constructor over its fields; but its fields
                // are not destructured by the arm unless the arm says so, and a
                // struct pattern that omits fields is still total. Treating it
                // as `Single` is right and matches the tuple rule.
                None if self.structs.contains_key(n) => Space::Finite(vec![Ctor::Single]),
                None => Space::Open,
            },
            _ => Space::Open,
        }
    }

    /// The sub-pattern types a constructor exposes, for the given scrutinee
    /// type. `None` when the constructor does not belong to that type at all.
    fn ctor_fields(&self, ctor: &Ctor, ty: &Ty) -> Option<Vec<Ty>> {
        match (ctor, peel(ty)) {
            (Ctor::Bool(_), Ty::Bool) => Some(Vec::new()),
            (Ctor::Opaque(_), _) => Some(Vec::new()),
            (Ctor::Single, Ty::Tuple(elems)) => Some(elems.clone()),
            (Ctor::Single, Ty::Named(n, args)) => {
                let fields = self.structs.get(n)?;
                let subst = self.nominal_subst(n, args);
                Some(
                    fields
                        .iter()
                        .map(|(_, t)| crate::subst_ty(t, &subst))
                        .collect(),
                )
            }
            (Ctor::Variant(v), Ty::Named(n, args)) => {
                let def = self.enums.get(n)?;
                let variant = def.variants.iter().find(|x| &x.name == v)?;
                let subst = self.nominal_subst(n, args);
                Some(match &variant.fields {
                    VariantFields::Unit => Vec::new(),
                    VariantFields::Tuple(ts) => {
                        ts.iter().map(|t| crate::subst_ty(t, &subst)).collect()
                    }
                    VariantFields::Named(fs) => {
                        fs.iter().map(|(_, t)| crate::subst_ty(t, &subst)).collect()
                    }
                })
            }
            _ => None,
        }
    }

    /// The constructor a pattern tests for, or `None` for a wildcard/binding.
    fn ctor_of(&self, pat: &Pat) -> Option<Ctor> {
        match &pat.kind {
            PatKind::Wild | PatKind::Rest | PatKind::Error => None,
            // A binding with a subpattern still tests the subpattern.
            PatKind::Binding { sub: Some(s), .. } => self.ctor_of(s),
            PatKind::Binding { .. } => None,
            PatKind::Lit(e) => Some(match &e.kind {
                aurora_ast::ExprKind::Bool(b) => Ctor::Bool(*b),
                aurora_ast::ExprKind::Int(v, _) => Ctor::Opaque(format!("{v}")),
                aurora_ast::ExprKind::Char(c) => Ctor::Opaque(format!("{c:?}")),
                aurora_ast::ExprKind::Str(s) => Ctor::Opaque(format!("{s:?}")),
                other => Ctor::Opaque(format!("{other:?}")),
            }),
            PatKind::Tuple(_) => Some(Ctor::Single),
            PatKind::Path(p) => self
                .resolve_variant_path(p)
                .map(|(_, v)| Ctor::Variant(v.name)),
            PatKind::TupleStruct { path, .. } => self
                .resolve_variant_path(path)
                .map(|(_, v)| Ctor::Variant(v.name)),
            PatKind::Struct { path, .. } => Some(
                self.resolve_variant_path(path)
                    .map(|(_, v)| Ctor::Variant(v.name))
                    .unwrap_or(Ctor::Single),
            ),
        }
    }

    /// The sub-patterns a pattern exposes under its constructor, padded with
    /// wildcards so a row always has exactly `arity` columns. A struct pattern
    /// names its fields, so it is expanded IN DECLARATION ORDER.
    fn sub_pats(&self, pat: &Pat, ty: &Ty, arity: usize) -> Vec<Pat> {
        let wild = |span: Span| Pat {
            kind: PatKind::Wild,
            span,
        };
        let mut out = match &pat.kind {
            PatKind::Binding { sub: Some(s), .. } => return self.sub_pats(s, ty, arity),
            PatKind::Tuple(ps) => ps.clone(),
            PatKind::TupleStruct { elems, .. } => elems.clone(),
            PatKind::Struct { path, fields, .. } => {
                let order = self.field_order(path, ty);
                order
                    .iter()
                    .map(|name| {
                        fields
                            .iter()
                            .find(|f| &f.name.name == name)
                            .map(|f| f.pat.clone().unwrap_or(wild(f.name.span)))
                            .unwrap_or(wild(pat.span))
                    })
                    .collect()
            }
            _ => Vec::new(),
        };
        out.truncate(arity);
        while out.len() < arity {
            out.push(wild(pat.span));
        }
        out
    }

    /// Field names in declaration order for a struct pattern's path.
    fn field_order(&self, path: &aurora_ast::Path, ty: &Ty) -> Vec<String> {
        if let Some((_, variant)) = self.resolve_variant_path(path) {
            if let VariantFields::Named(fs) = &variant.fields {
                return fs.iter().map(|(n, _)| n.clone()).collect();
            }
            return Vec::new();
        }
        let name = match peel(ty) {
            Ty::Named(n, _) => n.clone(),
            _ => self.declared_name(path),
        };
        self.structs
            .get(&name)
            .map(|fs| fs.iter().map(|(n, _)| n.clone()).collect())
            .unwrap_or_default()
    }

    /// Maranget's `U(P, q)`: is some value matched by `q` and by no row of `P`?
    fn useful(&self, matrix: &[Vec<Pat>], q: &[Pat], tys: &[Ty]) -> bool {
        // No columns left: useful iff no row has already matched everything.
        if tys.is_empty() {
            return matrix.is_empty();
        }
        let head_ty = tys[0].clone();
        match self.ctor_of(&q[0]) {
            Some(c) => self.useful_specialised(matrix, q, tys, &c),
            None => {
                // A wildcard head. If the matrix's head column already names
                // every constructor of the type, the wildcard is only useful
                // where one of those constructors is.
                let used = self.head_ctors(matrix);
                let complete = match self.space_of(&head_ty) {
                    Space::Finite(all) => all.iter().all(|c| used.contains(c)),
                    Space::Open => false,
                };
                if complete {
                    let Space::Finite(all) = self.space_of(&head_ty) else {
                        return true;
                    };
                    return all.iter().any(|c| {
                        let mut q2 = vec![Pat {
                            kind: PatKind::Wild,
                            span: q[0].span,
                        }];
                        q2.extend_from_slice(&q[1..]);
                        self.useful_specialised(matrix, &q2, tys, c)
                    });
                }
                // Otherwise: the default matrix, rows whose head is a wildcard.
                let d: Vec<Vec<Pat>> = matrix
                    .iter()
                    .filter(|row| self.ctor_of(&row[0]).is_none())
                    .map(|row| row[1..].to_vec())
                    .collect();
                self.useful(&d, &q[1..], &tys[1..])
            }
        }
    }

    /// `U(S(c, P), S(c, q))` - specialise both sides by one constructor.
    fn useful_specialised(&self, matrix: &[Vec<Pat>], q: &[Pat], tys: &[Ty], c: &Ctor) -> bool {
        let head_ty = &tys[0];
        // A constructor the type does not have cannot be reached at all; the
        // pattern is already an error (E0321/E0322) and must not also be
        // reported unreachable.
        let Some(fields) = self.ctor_fields(c, head_ty) else {
            return false;
        };
        let arity = fields.len();
        let mut sub_tys = fields;
        sub_tys.extend_from_slice(&tys[1..]);

        let mut sub_matrix = Vec::new();
        for row in matrix {
            match self.ctor_of(&row[0]) {
                Some(rc) if &rc == c => {
                    let mut r = self.sub_pats(&row[0], head_ty, arity);
                    r.extend_from_slice(&row[1..]);
                    sub_matrix.push(r);
                }
                Some(_) => {}
                None => {
                    let mut r = vec![
                        Pat {
                            kind: PatKind::Wild,
                            span: row[0].span,
                        };
                        arity
                    ];
                    r.extend_from_slice(&row[1..]);
                    sub_matrix.push(r);
                }
            }
        }
        let mut sub_q = self.sub_pats(&q[0], head_ty, arity);
        sub_q.extend_from_slice(&q[1..]);
        self.useful(&sub_matrix, &sub_q, &sub_tys)
    }

    /// Which constructors the head column of the matrix names.
    fn head_ctors(&self, matrix: &[Vec<Pat>]) -> Vec<Ctor> {
        let mut out = Vec::new();
        for row in matrix {
            if let Some(c) = self.ctor_of(&row[0]) {
                if !out.contains(&c) {
                    out.push(c);
                }
            }
        }
        out
    }

    /// A concrete value the matrix does not cover, spelled for the diagnostic.
    ///
    /// Found by walking the same recursion the usefulness test does, so the
    /// witness is a value the check actually believes is missing rather than a
    /// guess made afterwards.
    fn witness(&self, matrix: &[Vec<Pat>], tys: &[Ty]) -> String {
        if tys.is_empty() {
            return String::new();
        }
        let head_ty = tys[0].clone();
        let used = self.head_ctors(matrix);
        let candidates = match self.space_of(&head_ty) {
            Space::Finite(all) => all,
            Space::Open => return "_".to_string(),
        };
        for c in &candidates {
            if !used.contains(c) {
                return self.spell(c, &head_ty, &[]);
            }
        }
        // Every top-level constructor is present, so the gap is deeper.
        for c in &candidates {
            let Some(fields) = self.ctor_fields(c, &head_ty) else {
                continue;
            };
            let arity = fields.len();
            let mut sub_tys = fields.clone();
            sub_tys.extend_from_slice(&tys[1..]);
            let mut sub_matrix = Vec::new();
            for row in matrix {
                match self.ctor_of(&row[0]) {
                    Some(rc) if &rc == c => {
                        let mut r = self.sub_pats(&row[0], &head_ty, arity);
                        r.extend_from_slice(&row[1..]);
                        sub_matrix.push(r);
                    }
                    Some(_) => {}
                    None => {
                        let mut r = vec![
                            Pat {
                                kind: PatKind::Wild,
                                span: row[0].span,
                            };
                            arity
                        ];
                        r.extend_from_slice(&row[1..]);
                        sub_matrix.push(r);
                    }
                }
            }
            let q = vec![Pat {
                kind: PatKind::Wild,
                span: aurora_span::Span::new(0, 0),
            }];
            let mut probe = q.clone();
            probe.extend(sub_tys.iter().skip(1).map(|_| Pat {
                kind: PatKind::Wild,
                span: aurora_span::Span::new(0, 0),
            }));
            if !sub_tys.is_empty() && self.useful(&sub_matrix, &probe, &sub_tys) {
                let inner = self.witness(&sub_matrix, &sub_tys);
                let parts: Vec<String> = if arity == 0 { Vec::new() } else { vec![inner] };
                return self.spell(c, &head_ty, &parts);
            }
        }
        "_".to_string()
    }

    /// How a constructor is written in source, for the diagnostic.
    fn spell(&self, c: &Ctor, ty: &Ty, args: &[String]) -> String {
        match c {
            Ctor::Bool(b) => b.to_string(),
            Ctor::Opaque(s) => s.clone(),
            Ctor::Single => match peel(ty) {
                Ty::Tuple(elems) => {
                    let inner: Vec<String> = (0..elems.len())
                        .map(|i| args.get(i).cloned().unwrap_or_else(|| "_".into()))
                        .collect();
                    format!("({})", inner.join(", "))
                }
                other => other.display(),
            },
            Ctor::Variant(v) => {
                let owner = match peel(ty) {
                    Ty::Named(n, _) => n.clone(),
                    _ => String::new(),
                };
                let arity = self.ctor_fields(c, ty).map(|f| f.len()).unwrap_or(0);
                if arity == 0 {
                    format!("{owner}::{v}")
                } else {
                    let inner: Vec<String> = (0..arity)
                        .map(|i| args.get(i).cloned().unwrap_or_else(|| "_".into()))
                        .collect();
                    format!("{owner}::{v}({})", inner.join(", "))
                }
            }
        }
    }
}
