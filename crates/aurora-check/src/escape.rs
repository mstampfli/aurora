//! A capturing closure may not outlive the frame its environment lives on.
//!
//! A closure value is a `[fn_ptr, env_ptr]` pair, and the captured environment
//! is allocated with the lifetime of the CALL that built it. Every other
//! aggregate in Aurora is a value that copies - an array, a struct and a string
//! all survive being returned - and the closure was the one that did not.
//!
//! Measured before this check existed:
//!
//! ```text
//! fn make(secret: i64) -> fn() -> i64 { || secret }
//! ```
//!
//! `make(12345)`, called after one unrelated call had returned, answered
//! `889140` - a read of a dead stack frame, out of source that typechecked. The
//! same happened with the closure stored in a struct field. `net_sim` and
//! `net_serve` keep the raw `env_ptr` and call it later - every tick of a match,
//! and on another thread - which is how this first surfaced, as a segfault on
//! game entry.
//!
//! **Why refuse rather than make it work.** The environment would have to
//! outlive the frame, which needs a free point, and Aurora has no GC and no
//! ownership model. Heap-allocating it instead trades a use-after-free for a
//! leak of one environment per closure built - unbounded inside a loop. Aurora's
//! answer for everything that outlives a frame is a runtime-owned HANDLE with an
//! explicit free; if escaping closures are ever wanted, that is the shape, and
//! it is a feature rather than a bug fix.
//!
//! A closure that captures NOTHING has no environment to dangle, so it escapes
//! freely and this pass says nothing about it.
//!
//! **What counts as escaping.** Being returned, being stored in any aggregate,
//! or being handed to a BUILTIN - only a builtin can keep one past the call.
//! Passing one to a user function is fine: that function's own returns and
//! aggregates are checked by this same pass, so it cannot smuggle it out. A
//! local bound to a capturing closure inherits the restriction, or a `let`
//! defeats the check in one line.

use std::collections::HashSet;

use aurora_ast::{Block, Expr, ExprKind, ItemKind, Module, Stmt};
use aurora_diag::Diagnostic;

pub(crate) fn check_escapes(module: &Module, diags: &mut Vec<Diagnostic>) {
    // Names that are not captures: the module's own functions and constants, and
    // the builtins. Reading one of these inside a closure body is not a capture
    // of the enclosing frame.
    let mut exclude: HashSet<String> = aurora_ast::builtin_names()
        .iter()
        .map(|s| s.to_string())
        .collect();
    for item in &module.items {
        match &item.kind {
            ItemKind::Fn(f) => {
                exclude.insert(f.name.name.clone());
            }
            ItemKind::Const(c) => {
                exclude.insert(c.name.name.clone());
            }
            _ => {}
        }
    }

    for item in &module.items {
        let (body, params) = match &item.kind {
            ItemKind::Fn(f) => match &f.body {
                Some(b) => (b, param_names(&f.params)),
                None => continue,
            },
            ItemKind::System(s) => (
                &s.body,
                s.params.iter().map(|p| p.name.name.clone()).collect(),
            ),
            _ => continue,
        };
        let _ = &params;
        let mut w = Walk {
            exclude: &exclude,
            tainted: HashSet::new(),
            diags,
        };
        w.collect_tainted(body);
        w.block(body, true);
    }
}

fn param_names(params: &[aurora_ast::Param]) -> Vec<String> {
    params
        .iter()
        .filter_map(|p| match p {
            aurora_ast::Param::Normal { name, .. } => Some(name.name.clone()),
            _ => None,
        })
        .collect()
}

struct Walk<'a> {
    exclude: &'a HashSet<String>,
    /// Locals bound directly to a capturing closure.
    tainted: HashSet<String>,
    diags: &'a mut Vec<Diagnostic>,
}

impl Walk<'_> {
    /// Does this expression capture anything - either a capturing closure
    /// written here, or a local holding one?
    fn captures_of(&self, e: &Expr) -> Option<Vec<String>> {
        match &e.kind {
            ExprKind::Closure { params, body } => {
                let pnames = param_names(params);
                // Everything `closure_captures` returns is already a capture of
                // the enclosing frame: it excludes the closure's own parameters,
                // names bound inside its body, and the module's functions and
                // constants.
                let caps = aurora_ast::closure_captures(body, &pnames, self.exclude);
                if caps.is_empty() {
                    None
                } else {
                    Some(caps)
                }
            }
            ExprKind::Path(p) if p.is_single() => {
                let n = &p.segments[0].ident.name;
                if self.tainted.contains(n) {
                    Some(vec![n.clone()])
                } else {
                    None
                }
            }
            // LOOK THROUGH ANYTHING THAT JUST FORWARDS A VALUE.
            //
            // Without this, one pair of parentheses defeated the whole pass.
            // Measured on `fn make(s: i64) -> fn() -> i64`:
            //
            //     || s              CAUGHT      (|| s)            MISSED
            //     return || s       CAUGHT      { || s }          MISSED
            //                                   unsafe { || s }   MISSED
            //                                   return (|| s)     MISSED
            //
            // The closure is the same closure and the frame it captures dies at
            // the same moment; only the syntax around it differed. A safety pass
            // that a wrapper can turn off is not a safety pass.
            ExprKind::Paren(inner) => self.captures_of(inner),
            ExprKind::Block(b) | ExprKind::Unsafe(b) => {
                b.tail.as_ref().and_then(|t| self.captures_of(t))
            }
            ExprKind::Arena { body, .. } => body.tail.as_ref().and_then(|t| self.captures_of(t)),
            // Either arm can be the value that escapes, so either one reporting
            // is enough to refuse the program.
            ExprKind::If(ifx) => ifx
                .then_branch
                .tail
                .as_ref()
                .and_then(|t| self.captures_of(t))
                .or_else(|| ifx.else_branch.as_ref().and_then(|e| self.captures_of(e))),
            ExprKind::Match { arms, .. } => arms.iter().find_map(|a| self.captures_of(&a.body)),
            _ => None,
        }
    }

    /// Locals bound directly to a capturing closure, so a `let` cannot launder
    /// one past this pass.
    fn collect_tainted(&mut self, block: &Block) {
        for stmt in &block.stmts {
            if let Stmt::Let(le) = stmt {
                if let Some(init) = &le.init {
                    if self.captures_of(init).is_some() {
                        for n in aurora_ast::pattern_names(&le.pat).into_iter().flatten() {
                            self.tainted.insert(n);
                        }
                    }
                }
            }
        }
    }

    fn escapes(&mut self, e: &Expr, how: &str) {
        let Some(caps) = self.captures_of(e) else {
            return;
        };
        let names = caps.join("`, `");
        self.diags.push(
            Diagnostic::error(format!(
                "a closure that captures `{names}` cannot {how}"
            ))
            .with_code("E0320")
            .primary(e.span, "this closure captures its enclosing frame")
            .note(
                "a closure's captured environment lives only as long as the call that built it, \
                 so one that outlives the call reads a dead stack frame",
            )
            .note(
                "capture nothing and take the values as parameters, or keep the closure inside \
                 the function that made it",
            ),
        );
    }

    fn block(&mut self, b: &Block, tail_escapes: bool) {
        for stmt in &b.stmts {
            match stmt {
                Stmt::Let(le) => {
                    if let Some(e) = &le.init {
                        self.expr(e);
                    }
                }
                Stmt::Defer(e) | Stmt::Expr(e) => self.expr(e),
            }
        }
        if let Some(t) = &b.tail {
            if tail_escapes {
                self.escapes(t, "be returned");
            }
            self.expr(t);
        }
    }

    fn expr(&mut self, e: &Expr) {
        match &e.kind {
            ExprKind::Return(Some(x)) => {
                self.escapes(x, "be returned");
                self.expr(x);
            }
            // Stored in an aggregate: the aggregate outlives the closure's frame
            // exactly when it is itself returned or stored, and this pass cannot
            // see where it goes - so the storing is the error.
            ExprKind::Struct { fields, .. } => {
                for f in fields {
                    // A shorthand initialiser (`Foo { x }`) has no expression of
                    // its own; the value is the local named by the field.
                    if let Some(v) = &f.value {
                        self.escapes(v, "be stored in a struct");
                        self.expr(v);
                    }
                }
            }
            ExprKind::Array(items) | ExprKind::Tuple(items) => {
                for it in items {
                    self.escapes(it, "be stored in an aggregate");
                    self.expr(it);
                }
            }
            // Only a BUILTIN can keep a closure past the call - `net_sim` holds
            // it for a whole match, `net_serve` hands it to another thread. A
            // user function cannot: its own returns and aggregates are checked
            // here too.
            ExprKind::Call { callee, args, .. } => {
                if let ExprKind::Path(p) = &callee.kind {
                    if p.is_single() && aurora_ast::is_builtin(&p.segments[0].ident.name) {
                        for a in args {
                            self.escapes(&a.value, "be handed to a builtin, which may keep it");
                        }
                    }
                }
                self.expr(callee);
                for a in args {
                    self.expr(&a.value);
                }
            }
            ExprKind::Block(b) | ExprKind::Loop(b) | ExprKind::Unsafe(b) => self.block(b, false),
            // AN ARENA BLOCK IS A BLOCK, and its tail escapes exactly as any
            // other block's does. Without this arm the body was invisible:
            // measured, `fn make(s: i64) -> fn() -> i64 { arena tmp { || s } }`
            // was accepted, so wrapping the use-after-free this pass exists to
            // stop in `arena tmp { }` reopened it.
            ExprKind::Arena { body, .. } => self.block(body, false),
            ExprKind::If(ife) => {
                self.expr(&ife.cond);
                self.block(&ife.then_branch, false);
                if let Some(o) = &ife.else_branch {
                    self.expr(o);
                }
            }
            ExprKind::While { cond, body } => {
                self.expr(cond);
                self.block(body, false);
            }
            ExprKind::For { iter, body, .. } => {
                self.expr(iter);
                self.block(body, false);
            }
            ExprKind::Binary(_, lhs, rhs) => {
                self.expr(lhs);
                self.expr(rhs);
            }
            ExprKind::Unary(_, x) => self.expr(x),
            ExprKind::Field { base, .. } => self.expr(base),
            ExprKind::Assign(_, target, value) => {
                self.escapes(value, "be stored");
                self.expr(target);
                self.expr(value);
            }
            ExprKind::Index { base, index } => {
                self.expr(base);
                self.expr(index);
            }
            _ => {}
        }
    }
}
