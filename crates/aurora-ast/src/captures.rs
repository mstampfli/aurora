//! Which names a closure body captures from its enclosing scope.
//!
//! Here rather than in the backend because TWO passes need the same answer and
//! they must not each have their own. Codegen builds the captured environment
//! from it; the checker refuses a capturing closure that would outlive the frame
//! that env lives on. A second copy of "what does this closure capture" is a
//! second chance for the two to disagree about which closures are dangerous.

use std::collections::HashSet;

use crate::visit::{walk_expr, Visitor};
use crate::{Block, Expr, ExprKind, MatchArm, Param, Pat, PatKind, Stmt};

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
    // The closure's own parameters are bound for the whole body.
    for p in params {
        rb.bind(p.clone());
    }
    rb.visit_expr(body);
    let mut caps = Vec::new();
    for r in rb.refs {
        if !exclude.contains(&r) && !caps.contains(&r) {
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
/// Bindings are SCOPED, and that is load-bearing rather than tidy. `bound` used
/// to be one FLAT set of every name the body binds anywhere, filtered against
/// the reads afterwards - so a binding ANYWHERE silenced the capture of the
/// outer name it shadows, and a missed capture is a false ACCEPT: the escaping
/// closure is allowed and keeps a pointer into a frame that is gone. Both of
/// these checked clean and are now E0220:
///
/// ```text
/// fn make(s: i64) -> fn() -> i64 { || { let s = s
///                                       s } }        // shadowing `let`
/// fn make(s: i64) -> fn() -> i64 { || { { let s = 1
///                                         s }
///                                       s } }        // a CLOSED block
/// ```
///
/// The walk order was already right - a `let` visits its initialiser before it
/// binds - and the flat set threw that away after the fact. The decision is made
/// AT THE REFERENCE now: a name is free unless some scope open at that point
/// holds it.
///
/// The one thing the flat set got right is preserved explicitly: the `where`
/// filter of `for p in query<&P> where p.v > 1` runs once per candidate row with
/// the loop binding in scope, so it is visited INSIDE that scope while the
/// iterator expression around it is visited outside.
struct RefsAndBinds {
    /// Names read at a point where no open scope bound them - the free ones.
    refs: Vec<String>,
    /// One set per open scope; a name is bound if ANY of them holds it.
    scopes: Vec<HashSet<String>>,
}

impl Default for RefsAndBinds {
    fn default() -> Self {
        Self {
            refs: Vec::new(),
            scopes: vec![HashSet::new()],
        }
    }
}

impl RefsAndBinds {
    fn is_bound(&self, n: &str) -> bool {
        self.scopes.iter().any(|s| s.contains(n))
    }
    fn bind(&mut self, n: String) {
        if let Some(top) = self.scopes.last_mut() {
            top.insert(n);
        }
    }
    fn bind_pat(&mut self, pat: &Pat) {
        let mut names = HashSet::new();
        collect_bindings(pat, &mut names);
        for n in names {
            self.bind(n);
        }
    }
    fn push(&mut self) {
        self.scopes.push(HashSet::new());
    }
    fn pop(&mut self) {
        self.scopes.pop();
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
                // THE DECISION IS MADE HERE, at the reference, against the
                // scopes open at this point - not afterwards against every name
                // the body binds anywhere.
                let n = &p.segments[0].ident.name;
                if !self.is_bound(n) {
                    self.refs.push(n.clone());
                }
            }
            ExprKind::For { pat, iter, body } => {
                // The ITERATOR is evaluated before the loop variable exists, so
                // it is walked OUTSIDE the binding - except a query's `where`
                // filter, which runs once per candidate row WITH the binding in
                // scope. A query's other half is `terms`, which are component
                // paths rather than value expressions, so skipping them here
                // drops no reference.
                // Written as a TEST rather than a `match` over `ExprKind` with a
                // catch-all: a catch-all here would be a standing promise to
                // handle every future expression form by guessing, and the
                // census in tests/walker_census.rs counts exactly that shape.
                // Everything that is not a query is simply walked.
                let filter = if let ExprKind::Query(q) = &iter.kind {
                    // THE KEY IS OUTER AND THE FILTER IS INNER, which is why it
                    // is visited here rather than below. `of who` names an entity
                    // from the ENCLOSING scope and is read once before the loop
                    // opens; a `where` clause reads the loop's own bindings.
                    // Visiting the key after `bind_pat` would let it resolve
                    // against a binding that does not exist when it is evaluated.
                    if let Some(k) = q.key.as_deref() {
                        self.visit_expr(k);
                    }
                    q.filter.as_deref()
                } else {
                    self.visit_expr(iter);
                    None
                };
                self.push();
                self.bind_pat(pat);
                if let Some(f) = filter {
                    self.visit_expr(f);
                }
                self.visit_block(body);
                self.pop();
                return;
            }
            ExprKind::Closure { params, body } => {
                // A NESTED closure's parameters are bound inside it and nowhere
                // else. Without walking in, an outer local used only there was
                // silently not captured; without the scope, the inner
                // parameters leaked out and masked the outer names they shadow.
                self.push();
                for p in params {
                    if let Param::Normal { name, .. } = p {
                        self.bind(name.name.clone());
                    }
                }
                self.visit_expr(body);
                self.pop();
                return;
            }
            _ => {}
        }
        walk_expr(self, e);
    }

    fn visit_block(&mut self, b: &'ast Block) {
        // A block is a SCOPE. Its bindings stop existing when it ends, so one
        // made in a block that has already closed cannot mask a later read.
        self.push();
        crate::visit::walk_block(self, b);
        self.pop();
    }

    fn visit_stmt(&mut self, s: &'ast Stmt) {
        if let Stmt::Let(le) = s {
            // The initialiser is evaluated BEFORE the binding exists, so
            // `let s = s` reads the OUTER `s`.
            if let Some(e) = &le.init {
                self.visit_expr(e);
            }
            self.bind_pat(&le.pat);
            return;
        }
        crate::visit::walk_stmt(self, s);
    }

    fn visit_arm(&mut self, arm: &'ast MatchArm) {
        // An arm's pattern binds for that arm's guard and body only.
        self.push();
        self.bind_pat(&arm.pat);
        crate::visit::walk_arm(self, arm);
        self.pop();
    }
}
