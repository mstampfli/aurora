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

use aurora_ast::visit::{walk_expr, Visitor};
use aurora_ast::{forwarded_values, Block, Expr, ExprKind, ItemKind, Module, Stmt};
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
        w.fn_body(body);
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
            //
            // The list of forwarding forms is NOT written here: it is
            // `aurora_ast::forwarded_values`, so that this matcher and every other
            // one in the tree look through exactly the same set. A private copy is
            // how `#perm (|| s)` and `match k { _ => net_sim(|| s) }` stayed
            // accepted after the parenthesis case was "fixed".
            _ => forwarded_values(e).find_map(|f| self.captures_of(f)),
        }
    }

    /// Locals bound directly to a capturing closure, so a `let` cannot launder
    /// one past this pass.
    ///
    /// Every `let` in the function, at any depth - the old version read only the
    /// top-level statement list, so one extra pair of braces around
    /// `let f = || s; net_sim(f)` hid it.
    fn collect_tainted(&mut self, block: &Block) {
        struct Lets<'a>(Vec<&'a aurora_ast::LetStmt>);
        impl<'ast> Visitor<'ast> for Lets<'ast> {
            fn visit_stmt(&mut self, s: &'ast Stmt) {
                if let Stmt::Let(le) = s {
                    self.0.push(le);
                }
                aurora_ast::visit::walk_stmt(self, s);
            }
        }
        let mut lets = Lets(Vec::new());
        lets.visit_block(block);
        // Outer `let`s first, so `let a = || s; let b = a` taints both.
        for le in lets.0 {
            if let Some(init) = &le.init {
                if self.captures_of(init).is_some() {
                    for n in aurora_ast::pattern_names(&le.pat).into_iter().flatten() {
                        self.tainted.insert(n);
                    }
                }
            }
        }
    }

    fn escapes(&mut self, e: &Expr, how: &str) {
        let Some(caps) = self.captures_of(e) else {
            return;
        };
        self.report(e.span, &caps, how);
    }

    fn report(&mut self, span: aurora_span::Span, caps: &[String], how: &str) {
        let names = caps.join("`, `");
        self.diags.push(
            Diagnostic::error(format!(
                "a closure that captures `{names}` cannot {how}"
            ))
            .with_code("E0320")
            .primary(span, "this closure captures its enclosing frame")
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

    /// A function or system body: its TAIL is returned, so it escapes.
    fn fn_body(&mut self, b: &Block) {
        if let Some(t) = &b.tail {
            self.escapes(t, "be returned");
        }
        self.visit_block(b);
    }
}

/// The traversal is [`aurora_ast::visit`]'s, so this pass sees every form the AST
/// has - and every form it grows.
///
/// Hand-rolled it named 17 of 40 variants and ended in `_ => {}`. It never
/// recursed into `(e)`, a `match` arm, `[x; N]`, `#region e`, a closure body, a
/// cast, a pipe, `e?`, a range or a query filter, so E0320 - the check that
/// exists because `fn make(s) -> fn()->i64 { || s }` read a dead stack frame -
/// was switched off by ONE pair of parentheses on the exact `net_sim(|| s)` shape
/// it was written for. Only the arms that ACT are written here now; where to look
/// is no longer this file's decision.
impl<'ast> Visitor<'ast> for Walk<'_> {
    fn visit_expr(&mut self, e: &'ast Expr) {
        match &e.kind {
            ExprKind::Return(Some(x)) => self.escapes(x, "be returned"),
            // Stored in an aggregate: the aggregate outlives the closure's frame
            // exactly when it is itself returned or stored, and this pass cannot
            // see where it goes - so the storing is the error.
            ExprKind::Struct { fields, .. } => {
                for f in fields {
                    match &f.value {
                        Some(v) => self.escapes(v, "be stored in a struct"),
                        // A shorthand initialiser (`Foo { f }`) has no expression
                        // of its own; the value is the local named by the field,
                        // and a local bound to a capturing closure is tainted.
                        None => {
                            if self.tainted.contains(&f.name.name) {
                                let name = f.name.name.clone();
                                self.report(f.name.span, &[name], "be stored in a struct");
                            }
                        }
                    }
                }
            }
            ExprKind::Array(items) | ExprKind::Tuple(items) => {
                for it in items {
                    self.escapes(it, "be stored in an aggregate");
                }
            }
            // `[|| s; 4]` builds four of them and stores them all.
            ExprKind::ArrayRepeat { value, .. } => self.escapes(value, "be stored in an aggregate"),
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
            }
            ExprKind::Assign(_, _, value) => self.escapes(value, "be stored"),
            _ => {}
        }
        walk_expr(self, e);
    }
}
