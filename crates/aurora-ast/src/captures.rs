//! Which names a closure body captures from its enclosing scope.
//!
//! Here rather than in the backend because TWO passes need the same answer and
//! they must not each have their own. Codegen builds the captured environment
//! from it; the checker refuses a capturing closure that would outlive the frame
//! that env lives on. A second copy of "what does this closure capture" is a
//! second chance for the two to disagree about which closures are dangerous.

use std::collections::HashSet;

use crate::visit::{walk_expr, Visitor};
use crate::{Expr, ExprKind, MatchArm, Param, Pat, PatKind, Stmt};

/// The binding names a pattern introduces, in order; `None` for a position that
/// binds nothing.
pub fn pattern_names(pat: &Pat) -> Vec<Option<String>> {
    match &pat.kind {
        PatKind::Tuple(pats) => pats
            .iter()
            .map(|p| match &p.kind {
                PatKind::Binding { name, .. } => Some(name.name.clone()),
                _ => None,
            })
            .collect(),
        PatKind::Binding { name, .. } => vec![Some(name.name.clone())],
        _ => vec![None],
    }
}

/// Every name `body` reads that is neither a parameter, a locally bound name,
/// nor in `exclude` (the module's own function and constant names).
pub fn closure_captures(body: &Expr, params: &[String], exclude: &HashSet<String>) -> Vec<String> {
    let mut rb = RefsAndBinds::default();
    rb.visit_expr(body);
    let pset: HashSet<&str> = params.iter().map(|s| s.as_str()).collect();
    let mut caps = Vec::new();
    for r in rb.refs {
        if !pset.contains(r.as_str())
            && !exclude.contains(&r)
            && !rb.bound.contains(&r)
            && !caps.contains(&r)
        {
            caps.push(r);
        }
    }
    caps
}

/// Every single-segment name the body READS, and every name it BINDS.
///
/// It recurses through [`crate::visit::walk_expr`], so it reaches every form the
/// AST has and every form the AST will ever grow. Hand-rolled, it named 23 of 40
/// `ExprKind` variants and ended in `_ => {}`, so a variable referenced only
/// through an `arena` block, a `#region`, `[x; N]`, a range, a nested closure, a
/// query filter or a match guard was neither reported as a capture NOR placed in
/// the environment - and since both consumers read this one answer, they agreed
/// with each other while being wrong together. Measured: `|| arena t { s }`
/// checked clean and then failed at codegen with "unknown variable `secret` in
/// JIT" - accepted by the front end, uncompilable by the back.
///
/// `bound` is deliberately FLAT rather than scoped: a name bound anywhere in the
/// body is not a capture. That over-approximates (a shadowed outer name is missed)
/// in the safe direction for the environment layout, and it is what lets the
/// `where` filter of `for p in query<&P> where p.v > 1` read the loop's own
/// binding without it looking like a capture.
#[derive(Default)]
struct RefsAndBinds {
    refs: Vec<String>,
    bound: HashSet<String>,
}

impl RefsAndBinds {
    fn bind_pat(&mut self, pat: &Pat) {
        collect_bindings(pat, &mut self.bound);
    }
}

/// EVERY name a pattern binds, however deeply nested.
///
/// Not [`pattern_names`], which answers a different question (one slot per
/// top-level position, `None` where nothing is bound) and cannot see through
/// `Some(x)` or `P { v }`. Using it here meant a `match` arm's own binding was
/// reported as a capture of the enclosing frame, and codegen then looked for a
/// variable that does not exist.
fn collect_bindings(pat: &Pat, out: &mut HashSet<String>) {
    match &pat.kind {
        PatKind::Binding { name, sub } => {
            out.insert(name.name.clone());
            if let Some(s) = sub {
                collect_bindings(s, out);
            }
        }
        PatKind::TupleStruct { elems, .. } => {
            for e in elems {
                collect_bindings(e, out);
            }
        }
        PatKind::Struct { fields, .. } => {
            for f in fields {
                match &f.pat {
                    Some(p) => collect_bindings(p, out),
                    // shorthand `P { v }` binds `v`
                    None => {
                        out.insert(f.name.name.clone());
                    }
                }
            }
        }
        PatKind::Tuple(ps) => {
            for p in ps {
                collect_bindings(p, out);
            }
        }
        PatKind::Wild | PatKind::Rest | PatKind::Error | PatKind::Path(_) | PatKind::Lit(_) => {}
    }
}

impl<'ast> Visitor<'ast> for RefsAndBinds {
    fn visit_expr(&mut self, e: &'ast Expr) {
        match &e.kind {
            ExprKind::Path(p) if p.is_single() => {
                self.refs.push(p.segments[0].ident.name.clone());
            }
            ExprKind::For { pat, .. } => self.bind_pat(pat),
            // A NESTED closure's parameters are bound names inside it. Without
            // this, walking into the inner body (which the old walker never did,
            // so an outer local used only there was silently not captured) would
            // report the inner parameters as captures of the outer closure.
            ExprKind::Closure { params, .. } => {
                for p in params {
                    if let Param::Normal { name, .. } = p {
                        self.bound.insert(name.name.clone());
                    }
                }
            }
            _ => {}
        }
        walk_expr(self, e);
    }

    fn visit_stmt(&mut self, s: &'ast Stmt) {
        if let Stmt::Let(le) = s {
            // The initialiser is evaluated BEFORE the binding exists.
            if let Some(e) = &le.init {
                self.visit_expr(e);
            }
            self.bind_pat(&le.pat);
            return;
        }
        crate::visit::walk_stmt(self, s);
    }

    fn visit_arm(&mut self, arm: &'ast MatchArm) {
        self.bind_pat(&arm.pat);
        crate::visit::walk_arm(self, arm);
    }
}
