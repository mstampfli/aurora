//! `&T` / `&mut T` is a PARAMETER form. Anywhere else it silently copies.
//!
//! Aurora has one rule for aggregates and it is stated in the grammar spec:
//! an aggregate is a VALUE, and `let`, `=`, a field, an element and a by-value
//! parameter all COPY it. The two constructs that share storage instead are a
//! `&T`/`&mut T` PARAMETER and a method's `self`, and both are written down at
//! the call as well as at the declaration.
//!
//! Outside those positions the marker is accepted by the parser and then means
//! nothing: codegen maps `&T` to `T`'s own representation, so a `-> &mut T`
//! return goes through the sret epilogue as a COPY and a `&mut T` struct field
//! is an inline nested aggregate. The signature promises sharing and the machine
//! performs copying, with nothing at either end to say so. Measured, before this
//! check existed:
//!
//! ```text
//! fn passthru(p: &mut P) -> &mut P { p }
//! let r = passthru(&mut b); r.x = 99;   ->  b.x is 1     (spec: 99)
//!
//! struct Holder { p: &mut P, tag: i64 }
//! let h = Holder { p: &mut a, .. }; h.p.x = 99;
//!                                       ->  a.x is 1     (spec: 99)
//! ```
//!
//! A `&mut` PARAMETER, and a `let` bound directly to `&mut x`, do alias
//! correctly (`poke(&mut a)` then `a.x` reads 42; `let r: &mut P = &mut b`
//! then `r.x = 99` leaves `b.x` at 99), so this refuses exactly the positions
//! that are broken and leaves the ones that work alone. That is also the
//! mechanical answer to the audit's "can a returned `&T` to a local dangle?" -
//! it cannot, because it was never a reference; it was a copy.
//!
//! Verified safe to add before adding it: no `.aur` file in the repository
//! returns a reference or declares one as a field (248 files scanned).

use aurora_ast::{
    visit, AssocKind, FnDecl, ItemKind, Module, StructBody, Type, TypeKind, VariantData, Visitor,
};
use aurora_diag::Diagnostic;
use aurora_span::Span;

pub(crate) fn check_reference_positions(module: &Module, diags: &mut Vec<Diagnostic>) {
    // Under any aggregate type constructor, wherever it is written - including
    // inside a parameter, where `xs: [&P; 3]` is still storage.
    struct Nested<'a> {
        diags: &'a mut Vec<Diagnostic>,
    }
    impl<'ast> Visitor<'ast> for Nested<'_> {
        fn visit_type(&mut self, t: &'ast Type) {
            let mut spans = Vec::new();
            nested_refs(t, &mut spans);
            for s in spans {
                self.diags
                    .push(refused(s, "an element of an array or a tuple"));
            }
            visit::walk_type(self, t);
        }
    }
    {
        let mut v = Nested { diags };
        v.visit_module(module);
    }

    for item in &module.items {
        match &item.kind {
            ItemKind::Fn(f) => ret_of(f, diags),
            ItemKind::Impl(im) => {
                for it in &im.items {
                    if let AssocKind::Fn(f) = &it.kind {
                        ret_of(f, diags);
                    }
                }
            }
            ItemKind::Trait(tr) => {
                for it in &tr.items {
                    if let AssocKind::Fn(f) = &it.kind {
                        ret_of(f, diags);
                    }
                }
            }
            ItemKind::Struct(s) | ItemKind::Component(s) => match &s.body {
                StructBody::Named(fs) => {
                    for f in fs {
                        report(ref_span(&f.ty), "a struct or component field", diags);
                    }
                }
                StructBody::Tuple(ts) => {
                    for t in ts {
                        report(ref_span(t), "a struct or component field", diags);
                    }
                }
                StructBody::Unit => {}
            },
            ItemKind::Enum(e) => {
                for v in &e.variants {
                    match &v.data {
                        VariantData::Unit => {}
                        VariantData::Tuple(ts) => {
                            for t in ts {
                                report(ref_span(t), "an enum variant's field", diags);
                            }
                        }
                        VariantData::Struct(fs) => {
                            for f in fs {
                                report(ref_span(&f.ty), "an enum variant's field", diags);
                            }
                        }
                    }
                }
            }
            ItemKind::Const(c) => {
                if let Some(t) = &c.ty {
                    report(ref_span(t), "the type of a `const`", diags);
                }
            }
            _ => {}
        }
    }
}

fn ret_of(f: &FnDecl, diags: &mut Vec<Diagnostic>) {
    if let Some(r) = &f.ret {
        report(ref_span(r), "a return type", diags);
    }
}

fn report(span: Option<Span>, what: &str, diags: &mut Vec<Diagnostic>) {
    if let Some(s) = span {
        diags.push(refused(s, what));
    }
}

fn refused(span: Span, what: &str) -> Diagnostic {
    Diagnostic::error(format!("`&T` / `&mut T` cannot be {what}"))
        .with_code("E0223")
        .primary(span, "a reference is a parameter form")
        .note(
            "outside a parameter or `self`, a reference silently means \"T, by copy\": \
             the value is copied and writes through it are not seen by the original",
        )
        .note("take the reference as a parameter, or use the value type and accept the copy")
}

/// Is this type itself a reference, once a region annotation is peeled off?
///
/// `#frame &mut T` is a `&mut T` with a region contract attached; the region is
/// checking-only and changes nothing about who owns the storage.
fn ref_span(t: &Type) -> Option<Span> {
    match &t.kind {
        TypeKind::Ref { .. } => Some(t.span),
        TypeKind::Region(_, inner) => ref_span(inner),
        _ => None,
    }
}

/// Every reference written inside an aggregate type constructor, at any depth.
///
/// An array element, a tuple element and a function TYPE's result are all
/// positions this file refuses; a function type's PARAMETERS are parameters, so
/// a `fn(&T) -> i64` value is fine and is looked through rather than at.
fn nested_refs(t: &Type, out: &mut Vec<Span>) {
    match &t.kind {
        TypeKind::Array { elem, .. } => {
            if let Some(s) = ref_span(elem) {
                out.push(s);
            }
            nested_refs(elem, out);
        }
        TypeKind::Tuple(tys) => {
            for ty in tys {
                if let Some(s) = ref_span(ty) {
                    out.push(s);
                }
                nested_refs(ty, out);
            }
        }
        TypeKind::Ref { inner, .. } | TypeKind::Owned(inner) | TypeKind::Region(_, inner) => {
            nested_refs(inner, out)
        }
        TypeKind::Fn { params, ret } => {
            for p in params {
                nested_refs(p, out);
            }
            // A `fn(..) -> &T` value would hand back a copy under a name that
            // says otherwise, exactly like a declared function does.
            if let Some(s) = ref_span(ret) {
                out.push(s);
            }
            nested_refs(ret, out);
        }
        TypeKind::Path(_) | TypeKind::Dyn(_) | TypeKind::Infer | TypeKind::Error => {}
    }
}
