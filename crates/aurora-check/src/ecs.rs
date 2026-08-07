//! ECS query and scheduler analysis (grammar spec Â§5.4, Â§6.2).

use std::collections::BTreeSet;

use aurora_ast::{Access, Conflict, ItemKind, Module, QTerm, QueryExpr, SysSched, SystemDecl};
use aurora_diag::Diagnostic;
use aurora_span::Span;

struct SysInfo {
    name: String,
    span: Span,
    stage: Option<String>,
    /// Systems named by `after(..)`: each must run strictly before this one.
    after: BTreeSet<String>,
    /// Systems named by `before(..)`: each must run strictly after this one.
    before: BTreeSet<String>,
    access: Access,
}

/// Every query in the module, exactly once, wherever it is written.
///
/// The per-query rules below are properties of a query, not of concurrency: a
/// single query taking `&mut T` and `&T` of the same component hands its body two
/// pointers to one row with one of them mutable, and that is as true in a plain
/// `fn` as in a system. They used to be reached only through
/// `reachable_access(module, &sys.body)`, so a query outside a system was
/// analysed by nothing at all - and one inside a helper that two systems both
/// call was analysed twice and reported twice.
fn check_every_query(module: &Module, diags: &mut Vec<Diagnostic>) {
    fn bodies<'a>(items: &'a [aurora_ast::Item], out: &mut Vec<&'a aurora_ast::Block>) {
        for item in items {
            match &item.kind {
                ItemKind::Fn(f) => out.extend(f.body.as_ref()),
                ItemKind::System(s) => out.push(&s.body),
                ItemKind::Comptime(b) => out.push(b),
                ItemKind::Impl(i) => {
                    for it in &i.items {
                        let aurora_ast::AssocKind::Fn(f) = &it.kind else {
                            continue;
                        };
                        out.extend(f.body.as_ref());
                    }
                }
                ItemKind::Trait(t) => {
                    for it in &t.items {
                        let aurora_ast::AssocKind::Fn(f) = &it.kind else {
                            continue;
                        };
                        out.extend(f.body.as_ref());
                    }
                }
                // A nested module's items are items.
                ItemKind::Mod(_, Some(inner)) => bodies(inner, out),
                _ => {}
            }
        }
    }
    let mut blocks = Vec::new();
    bodies(&module.items, &mut blocks);
    for b in blocks {
        for q in crate::walk::queries_in_block(b) {
            check_query_aliasing(q, diags);
            check_no_optional_terms(q, diags);
        }
    }
}

/// `?&T` compiles to a load from a null column base.
///
/// `query_begin` builds one column per REQUIRED component; codegen emits a load
/// for every bound term, optional ones included; and `query_col` answers 0 for a
/// component the query did not require. The loop then dereferences a small
/// absolute address - measured, a plain SIGSEGV from source that typechecks, and
/// merely BINDING the term is enough because the load happens before any use.
///
/// Refused rather than compiled, because the language has nowhere to go with it
/// yet: typeck already calls the binding's type `Option`, and there is no
/// `Option`, no `match`, and no narrowing anywhere in the AST - so a
/// null-when-absent binding with no presence test would just move the crash from
/// the load to the first field access.
///
/// The two-query form says the same thing and is checkable today, which is why
/// the error names it.
fn check_no_optional_terms(q: &QueryExpr, diags: &mut Vec<Diagnostic>) {
    for term in &q.terms {
        let (QTerm::OptRead(p) | QTerm::OptWrite(p)) = term else {
            continue;
        };
        let name = comp_name(p).unwrap_or_else(|| "T".into());
        diags.push(
            Diagnostic::error(format!("`?{name}` is not implemented"))
                .with_code("E0316")
                .primary(p.span, "optional component term")
                .note(
                    "an optional term binds a component the entity may not carry, and the \
                     language has no way to ask whether it is there",
                )
                .note(format!(
                    "write the two cases as two queries instead: one with `&{name}` and one \
                     with `!{name}`"
                )),
        );
    }
}

/// `run_if(cond)`: what the condition must be, and what it contributes.
///
/// Three rules, all `E0317`, and one fold:
///
/// - it takes NO arguments, because there is nothing to pass it
/// - it returns `bool`, because it answers a question rather than computing one
/// - it may not WRITE. A condition runs while the scheduler is deciding what to
///   run, so one that mutated components would change the answer for the systems
///   after it - and `attach`/`detach` count, since creating or destroying a row
///   changes what every other query matches
///
/// and its READS fold into the system's access set, so the §6.2 proof still
/// covers everything the system can reach.
///
/// A condition that names nothing is left to the resolver, which already reports
/// an unresolvable path - and it must be reported, because a system that
/// silently never runs is the worst possible way to find out about a typo.
fn check_run_condition(
    module: &Module,
    sys: &SystemDecl,
    access: &mut Access,
    diags: &mut Vec<Diagnostic>,
) {
    let Some(name) = aurora_ast::run_condition(sys) else {
        return;
    };
    let span = sys
        .schedule
        .iter()
        .find_map(|s| match s {
            aurora_ast::SysSched::RunIf(p) => Some(p.span),
            _ => None,
        })
        .unwrap_or(sys.name.span);

    fn find<'a>(items: &'a [aurora_ast::Item], name: &str) -> Option<&'a aurora_ast::FnDecl> {
        items.iter().find_map(|it| match &it.kind {
            ItemKind::Fn(f) if f.name.name == name => Some(f),
            ItemKind::Mod(_, Some(inner)) => find(inner, name),
            _ => None,
        })
    }
    let Some(f) = find(&module.items, &name) else {
        // NOT left to the resolver: it only resolves `after`/`before`, which
        // name systems. A condition that names nothing would otherwise be a
        // system that silently never runs, which is the worst possible way to
        // find out about a typo.
        diags.push(
            Diagnostic::error(format!("`run_if({name})` names no function"))
                .with_code("E0317")
                .primary(span, "no function with this name")
                .note("a system whose condition names nothing would never run, silently"),
        );
        return;
    };

    if !f.params.is_empty() {
        diags.push(
            Diagnostic::error(format!("`run_if({name})` takes arguments"))
                .with_code("E0317")
                .primary(span, "a run condition takes no arguments")
                .note("there is nothing for the scheduler to pass it"),
        );
    }

    let returns_bool = matches!(
        f.ret.as_ref().map(|t| &t.kind),
        Some(aurora_ast::TypeKind::Path(p)) if p.segments.len() == 1
            && p.segments[0].ident.name == "bool"
    );
    if !returns_bool {
        diags.push(
            Diagnostic::error(format!("`run_if({name})` does not answer a question"))
                .with_code("E0317")
                .primary(span, "a run condition must return `bool`")
                .note("it decides whether the system runs, so it has to be a predicate"),
        );
    }

    let Some(body) = &f.body else { return };
    // The SAME access set the scheduler proves over, so a condition and a system
    // cannot be judged by two different rules about what a write is.
    let cond_access = aurora_ast::access_of_body(module, body);
    if let Some((builtin, aurora_ast::WorldAccess::Write)) = &cond_access.world {
        diags.push(
            Diagnostic::error(format!("`run_if({name})` reaches `{builtin}`"))
                .with_code("E0317")
                .primary(span, "a run condition may not change the world")
                .note(
                    "it runs while the scheduler is deciding what to run, so destroying \
                     component rows here changes the answer for every system after it",
                ),
        );
    }
    for w in cond_access.writes.iter() {
        diags.push(
            Diagnostic::error(format!("`run_if({name})` writes `{w}`"))
                .with_code("E0317")
                .primary(span, "a run condition may not change the world")
                .note(
                    "it runs while the scheduler is deciding what to run, so a write here \
                     changes the answer for every system after it",
                ),
        );
    }
    // Its reads are the system's reads.
    access.reads.extend(cond_access.reads);
}

/// A system parameter READ in the body - which is a value that is always zero.
///
/// `run_systems()` dispatches a system with NO ARGUMENTS: codegen binds every
/// parameter to the integer 0 and says so at the site ("params bound to 0 - no
/// resource providers yet"). So `system move(dt: Time) { ... dt ... }` compiles,
/// runs, and reads zero, and `system step(s: &mut Session) { s.arena = .. }`
/// passes `check` and then fails codegen with "invalid field access in JIT".
///
/// That is rule 16 - `check` compiles what `run` compiles - and the honest fix
/// while resource providers do not exist is to refuse the USE rather than the
/// declaration. `(dt: Time)` as a marker on a system that never reads it is
/// harmless and widespread; reading one is a value nobody wrote.
fn check_system_params(module: &Module, diags: &mut Vec<Diagnostic>) {
    use aurora_ast::visit::{walk_expr, Visitor};
    struct Find<'a> {
        names: &'a [String],
        hits: Vec<(String, Span)>,
    }
    impl<'ast> Visitor<'ast> for Find<'_> {
        fn visit_expr(&mut self, e: &'ast aurora_ast::Expr) {
            if let aurora_ast::ExprKind::Path(p) = &e.kind {
                if p.segments.len() == 1 {
                    let n = &p.segments[0].ident.name;
                    if self.names.iter().any(|c| c == n) {
                        self.hits.push((n.clone(), e.span));
                    }
                }
            }
            walk_expr(self, e)
        }
    }
    for item in &module.items {
        let ItemKind::System(sys) = &item.kind else {
            continue;
        };
        let names: Vec<String> = sys.params.iter().map(|p| p.name.name.clone()).collect();
        if names.is_empty() {
            continue;
        }
        let mut f = Find {
            names: &names,
            hits: Vec::new(),
        };
        f.visit_block(&sys.body);
        for (name, span) in f.hits {
            diags.push(
                Diagnostic::error(format!(
                    "`{name}` is a system parameter, and a system parameter is always 0"
                ))
                .with_code("E0214")
                .primary(span, "no resource provides this")
                .note(
                    "`run_systems()` dispatches a system with no arguments, so codegen binds                      every parameter to 0 - reading one is a value nobody wrote, and reading a                      FIELD of one does not compile at all",
                )
                .note(
                    "declaring `(dt: Time)` and not reading it is fine; for the tick's length                      use `tick_delta()`, and for the frame's use `frame_dt()`",
                ),
            );
        }
    }
}

pub(crate) fn check_queries_and_schedule(module: &Module, diags: &mut Vec<Diagnostic>) {
    check_every_query(module, diags);
    check_system_params(module, diags);
    let mut systems = Vec::new();

    for item in &module.items {
        let ItemKind::System(sys) = &item.kind else {
            continue;
        };

        // Everything the system can reach, including through the functions it
        // calls. A helper that queries `&mut Player` gives its caller that access
        // just as surely as an inline query would, and attributing it only to the
        // body would let two systems that both reach `Player` through helpers be
        // declared independent - and then run concurrently over it.
        //
        // Built by `aurora_ast::access_of_body`, which is also what
        // `parallel_layers` builds its layers from: the rule that REFUSES a
        // program and the rule that decides which systems run together are one
        // piece of code, so they cannot drift.
        //
        // Intra-query aliasing is checked once per query by `check_every_query`,
        // not here: a helper two systems both call would otherwise be reported
        // twice.
        let mut access = aurora_ast::access_of_body(module, &sys.body);
        // AND THE RUN CONDITION'S READS.
        //
        // A `run_if(cond)` predicate reads components to decide whether this
        // system runs, so those reads are as much part of what the system
        // touches as its body's are. Leaving them out would let a system whose
        // condition reads `Gate` run concurrently with one that writes `Gate` -
        // the §6.2 theorem proved over an access set that omits a real read.
        check_run_condition(module, sys, &mut access, diags);

        // A system may not reach the frontend.
        //
        // Systems in one stage layer run on worker threads. The world and the
        // simulation subsystems are routed to the thread that owns the program,
        // so a worker sees the program's own - but the window, the framebuffer,
        // the font, the audio mixer and the GPU are not, and never will be:
        // sharing a window between threads is not a thing to fix.
        //
        // Refused for EVERY system rather than only for the ones that happen to
        // share a layer today, because "happens to share a layer" is not a
        // property anyone can see. A lone system runs inline and works; add an
        // unrelated second system and the first silently starts drawing into a
        // worker's empty framebuffer. A rule that holds only until the next
        // system is added is a trap, not a rule.
        //
        // The failure this replaces was silent: a worker that cannot see a
        // subsystem reports an empty one, and "nothing there" is a legal answer
        // every caller already handles. A game shipped four iterations of
        // creatures that had navigation and never once used it.
        for call in aurora_ast::reachable_calls(module, &sys.body) {
            if !aurora_abi::is_owner_only(&call) {
                continue;
            }
            diags.push(
                Diagnostic::error(format!(
                    "system `{}` reaches `{call}`, which belongs to the thread that owns the program",
                    sys.name.name
                ))
                .with_code("E0204")
                .primary(sys.name.span, format!("reaches `{call}`"))
                .note(
                    "systems in one stage layer run on worker threads, and the window,                      framebuffer, font, audio mixer and GPU are not shared with them - a call                      from a worker would draw into an empty copy and report success"
                )
                .note(
                    "do it from the frame instead: run_systems() first, then draw what the                      systems decided"
                ),
            );
        }

        systems.push(SysInfo {
            name: sys.name.name.clone(),
            span: sys.name.span,
            stage: stage_of(sys),
            after: directed_of(sys, true),
            before: directed_of(sys, false),
            access,
        });
    }

    check_schedule(&systems, diags);
}

fn stage_of(sys: &SystemDecl) -> Option<String> {
    sys.schedule.iter().find_map(|s| match s {
        SysSched::Stage(id) => Some(id.name.clone()),
        _ => None,
    })
}

/// The systems named by one direction of ordering annotation.
///
/// Kept directional rather than merged into a single "ordered with" set: the
/// direction is what lets the ordering be composed transitively, and a set that
/// has forgotten which way its edges point can only say whether two systems were
/// mentioned together, not which of them runs first.
fn directed_of(sys: &SystemDecl, want_after: bool) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    for s in &sys.schedule {
        let paths = match s {
            SysSched::After(paths) if want_after => paths,
            SysSched::Before(paths) if !want_after => paths,
            _ => continue,
        };
        // Joined, not last-segment: `after(sim::tick)` names the system that
        // module flattening called `sim::tick`, and matching on `tick` alone
        // would miss it, or match a same-named system in another module.
        for p in paths {
            set.insert(
                p.segments
                    .iter()
                    .map(|s| s.ident.name.as_str())
                    .collect::<Vec<_>>()
                    .join("::"),
            );
        }
    }
    set
}

/// The component a query-term path names, in full.
///
/// Joined rather than reduced to the last segment: after module flattening a
/// component is called `sim::Foe`, and two modules may each define a `Foe`.
/// Comparing on `Foe` would treat those as one component and report a conflict
/// between systems that never touch the same data.
fn comp_name(path: &aurora_ast::Path) -> Option<String> {
    if path.segments.is_empty() {
        return None;
    }
    Some(
        path.segments
            .iter()
            .map(|s| s.ident.name.as_str())
            .collect::<Vec<_>>()
            .join("::"),
    )
}

/// A single query may not borrow the same component twice when one borrow is
/// mutable (it would alias mutable state within one iteration).
fn check_query_aliasing(q: &QueryExpr, diags: &mut Vec<Diagnostic>) {
    let mut reads: BTreeSet<String> = BTreeSet::new();
    let mut writes: BTreeSet<String> = BTreeSet::new();
    for term in &q.terms {
        let (set_is_write, path) = match term {
            QTerm::Read(p) | QTerm::OptRead(p) => (false, p),
            QTerm::Write(p) | QTerm::OptWrite(p) => (true, p),
            _ => continue,
        };
        let Some(name) = comp_name(path) else {
            continue;
        };

        let conflict = writes.contains(&name) || (set_is_write && reads.contains(&name));
        if conflict {
            diags.push(
                Diagnostic::error(format!(
                    "component `{name}` is borrowed more than once in a single query"
                ))
                .with_code("E0201")
                .primary(path.span, "conflicting borrow here")
                .note(
                    "a query may have any number of `&T`, or exactly one `&mut T`, per component",
                ),
            );
        }
        if set_is_write {
            writes.insert(name);
        } else {
            reads.insert(name);
        }
    }
}

/// Who must run before whom, transitively, within one stage.
///
/// `precedes[i][j]` is true when system `i` is forced ahead of system `j` by some
/// chain of `after`/`before`. Transitivity is the point: `a after(b)` and
/// `b after(c)` fixes c ahead of a just as firmly as writing `a after(c)` would,
/// and requiring the direct edge as well would be asking the programmer to
/// restate something the annotations already say. Small graphs, so the closure is
/// computed the obvious way.
fn precedes(systems: &[SysInfo], stage: &Option<String>) -> Vec<Vec<bool>> {
    let n = systems.len();
    let mut reach = vec![vec![false; n]; n];
    let at = |name: &str| (0..n).find(|&k| systems[k].name == name && &systems[k].stage == stage);
    for (i, sys) in systems.iter().enumerate() {
        if &sys.stage != stage {
            continue;
        }
        for name in &sys.after {
            if let Some(k) = at(name) {
                reach[k][i] = true;
            }
        }
        for name in &sys.before {
            if let Some(k) = at(name) {
                reach[i][k] = true;
            }
        }
    }
    for k in 0..n {
        for i in 0..n {
            if !reach[i][k] {
                continue;
            }
            // `reach[k]` is read while `reach[i]` is written, and `i` may equal
            // `k`, so the row is copied out rather than borrowed. n is the
            // number of systems in one stage.
            let through_k = reach[k].clone();
            for (j, &kj) in through_k.iter().enumerate() {
                if kj {
                    reach[i][j] = true;
                }
            }
        }
    }
    reach
}

/// Within each stage, any two systems with conflicting access sets must be
/// ordered, so that which of them observes the other's writes is a property of
/// the program rather than of the declaration order they happen to sit in.
/// (Grammar spec Â§6.2.)
///
/// An ordering *cycle* is rejected too: it cannot be satisfied, and left alone it
/// would quietly degrade into "whatever rank the layering fell back to".
fn check_schedule(systems: &[SysInfo], diags: &mut Vec<Diagnostic>) {
    let stages: BTreeSet<Option<String>> = systems.iter().map(|s| s.stage.clone()).collect();
    let mut order: Vec<Vec<bool>> = vec![vec![false; systems.len()]; systems.len()];
    for stage in &stages {
        let reach = precedes(systems, stage);
        for (i, row) in reach.iter().enumerate() {
            for (j, &r) in row.iter().enumerate() {
                if r {
                    order[i][j] = true;
                }
            }
        }
    }

    for (i, sys) in systems.iter().enumerate() {
        if order[i][i] {
            diags.push(
                Diagnostic::error(format!(
                    "system `{}` is ordered before itself through a cycle of `after`/`before`",
                    sys.name
                ))
                .with_code("E0203")
                .primary(sys.span, "this ordering cannot be satisfied")
                .note(
                    "every `after`/`before` chain must run in one direction; \
                     remove one edge of the cycle"
                        .to_string(),
                ),
            );
        }
    }

    for i in 0..systems.len() {
        for j in (i + 1)..systems.len() {
            let (a, b) = (&systems[i], &systems[j]);

            // Systems in different stages run sequentially; never conflict.
            if a.stage != b.stage {
                continue;
            }

            let Some(why) = a.access.conflict(&b.access) else {
                continue;
            };

            if order[i][j] || order[j][i] {
                continue;
            }

            let (what, note) = match &why {
                Conflict::Component(c) => (
                    format!("conflict on component `{c}`"),
                    "one of them writes it while the other reads or writes it".to_string(),
                ),
                Conflict::Whole(builtin, aurora_ast::WorldAccess::Write) => (
                    format!("conflict over the whole world through `{builtin}`"),
                    format!(
                        "`{builtin}` creates or destroys component rows it does not name, so it                          touches every component the other system does"
                    ),
                ),
                Conflict::Whole(builtin, _) => (
                    format!("conflict over the whole world through `{builtin}`"),
                    format!(
                        "`{builtin}` reads every component of every entity, so it sees whatever                          the other system writes"
                    ),
                ),
            };
            diags.push(
                Diagnostic::error(format!(
                    "systems `{}` and `{}` {what} but are not ordered",
                    a.name, b.name
                ))
                .with_code("E0202")
                .primary(b.span, format!("conflicts with `{}`", a.name))
                .secondary(a.span, "the other system")
                .note(note)
                .note(format!(
                    "add `after({})` or `before({})` to one of them to make execution deterministic",
                    a.name, b.name
                )),
            );
        }
    }
}
