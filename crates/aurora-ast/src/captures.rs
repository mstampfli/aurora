//! Which names a closure body captures from its enclosing scope.
//!
//! Here rather than in the backend because TWO passes need the same answer and
//! they must not each have their own. Codegen builds the captured environment
//! from it; the checker refuses a capturing closure that would outlive the frame
//! that env lives on. A second copy of "what does this closure capture" is a
//! second chance for the two to disagree about which closures are dangerous.

use std::collections::HashSet;

use crate::{Block, Expr, ExprKind, Pat, PatKind, Stmt};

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
    let mut refs = Vec::new();
    let mut bound = HashSet::new();
    refs_and_binds(body, &mut refs, &mut bound);
    let pset: HashSet<&str> = params.iter().map(|s| s.as_str()).collect();
    let mut caps = Vec::new();
    for r in refs {
        if !pset.contains(r.as_str())
            && !exclude.contains(&r)
            && !bound.contains(&r)
            && !caps.contains(&r)
        {
            caps.push(r);
        }
    }
    caps
}

fn refs_and_binds_block(block: &Block, refs: &mut Vec<String>, bound: &mut HashSet<String>) {
    for stmt in &block.stmts {
        match stmt {
            Stmt::Let(le) => {
                if let Some(e) = &le.init {
                    refs_and_binds(e, refs, bound);
                }
                for n in pattern_names(&le.pat).into_iter().flatten() {
                    bound.insert(n);
                }
            }
            Stmt::Defer(e) | Stmt::Expr(e) => refs_and_binds(e, refs, bound),
        }
    }
    if let Some(t) = &block.tail {
        refs_and_binds(t, refs, bound);
    }
}

fn refs_and_binds(e: &Expr, refs: &mut Vec<String>, bound: &mut HashSet<String>) {
    match &e.kind {
        ExprKind::Path(p) if p.is_single() => refs.push(p.segments[0].ident.name.clone()),
        ExprKind::Paren(x) | ExprKind::Unary(_, x) | ExprKind::Cast(x, _) | ExprKind::Try(x) => {
            refs_and_binds(x, refs, bound)
        }
        ExprKind::Binary(_, a, c) | ExprKind::Assign(_, a, c) => {
            refs_and_binds(a, refs, bound);
            refs_and_binds(c, refs, bound);
        }
        ExprKind::Pipe { value, func } => {
            refs_and_binds(value, refs, bound);
            refs_and_binds(func, refs, bound);
        }
        ExprKind::Call { callee, args, .. } => {
            refs_and_binds(callee, refs, bound);
            for a in args {
                refs_and_binds(&a.value, refs, bound);
            }
        }
        ExprKind::Index { base, index } => {
            refs_and_binds(base, refs, bound);
            refs_and_binds(index, refs, bound);
        }
        ExprKind::Field { base, .. } => refs_and_binds(base, refs, bound),
        ExprKind::Struct { fields, base, .. } => {
            for f in fields {
                if let Some(v) = &f.value {
                    refs_and_binds(v, refs, bound);
                }
            }
            if let Some(bse) = base {
                refs_and_binds(bse, refs, bound);
            }
        }
        ExprKind::Tuple(xs) | ExprKind::Array(xs) => {
            for x in xs {
                refs_and_binds(x, refs, bound);
            }
        }
        ExprKind::If(ifx) => {
            refs_and_binds(&ifx.cond, refs, bound);
            refs_and_binds_block(&ifx.then_branch, refs, bound);
            if let Some(el) = &ifx.else_branch {
                refs_and_binds(el, refs, bound);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            refs_and_binds(scrutinee, refs, bound);
            for arm in arms {
                refs_and_binds(&arm.body, refs, bound);
            }
        }
        ExprKind::For { pat, iter, body } => {
            refs_and_binds(iter, refs, bound);
            for n in pattern_names(pat).into_iter().flatten() {
                bound.insert(n);
            }
            refs_and_binds_block(body, refs, bound);
        }
        ExprKind::While { cond, body } => {
            refs_and_binds(cond, refs, bound);
            refs_and_binds_block(body, refs, bound);
        }
        ExprKind::Loop(b) | ExprKind::Block(b) | ExprKind::Unsafe(b) => {
            refs_and_binds_block(b, refs, bound)
        }
        ExprKind::Return(Some(x)) | ExprKind::Break(Some(x)) => refs_and_binds(x, refs, bound),
        _ => {}
    }
}
