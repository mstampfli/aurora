//! The catch-all census: how many `match`es over `ExprKind` can still go blind.
//!
//! **The defect this measures.** Forty-seven `match` blocks over `ExprKind` were
//! counted across the front end; forty-two ended in a catch-all and only four
//! named every variant. A `_ => {}` arm is not a small omission - it is a
//! standing promise that every AST form invented from now on is handled
//! correctly by doing nothing. That promise was broken by `arena { .. }` blocks
//! in three checkers at once, by `?` in move checking, by `where` filters
//! everywhere, and by `Arena` in the module flattener, where it silently called
//! the WRONG FUNCTION.
//!
//! **Why a count and not a ban.** Some catch-alls are correct: a pass that
//! chooses WHERE TO ACT and delegates the recursion to
//! [`aurora_ast::visit::walk_expr`] may honestly ignore the rest, because
//! `walk_expr` is exhaustive and looking is no longer that pass's job. So this
//! test does what `documentation_debt_only_shrinks` does for builtins: it pins
//! the number and lets it go only DOWN. Converting a walker lowers it; adding a
//! new blind `match` raises it and fails.
//!
//! It fails in BOTH directions on purpose. Passing by not looking is the exact
//! failure mode being measured here, so a budget that silently over-states the
//! debt would let the debt grow back into the slack.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The crates whose expression walkers this bound covers.
const CRATES: &[&str] = &[
    "aurora-ast",
    "aurora-check",
    "aurora-typeck",
    "aurora-codegen",
    "aurora-interp",
    "aurora-parser",
];

/// How many `match`es over `ExprKind` may still end in a catch-all, PER FILE.
///
/// Per file, not one total, because a single number lets one person's improvement
/// pay for another's regression: a walker converted in `aurora-ast` and a new
/// blind `match` added in `aurora-typeck` cancel out, the total is unchanged, and
/// the ratchet reports nothing. Measured - that is exactly what happened here.
///
/// LOWER an entry when you convert a walker in that file, and DELETE it when the
/// file reaches zero. Never raise one: a new blind `match` over `ExprKind` is the
/// defect, not the budget.
const CATCH_ALL_BUDGET: &[(&str, usize)] = &[
    ("crates/aurora-ast/src/captures.rs", 1),
    ("crates/aurora-ast/src/constlen.rs", 1),
    ("crates/aurora-ast/src/monomorphize.rs", 3),
    ("crates/aurora-ast/src/schedule.rs", 2),
    ("crates/aurora-check/src/escape.rs", 2),
    ("crates/aurora-check/src/moves.rs", 2),
    ("crates/aurora-check/src/regions.rs", 5),
    ("crates/aurora-check/src/slices.rs", 2),
    ("crates/aurora-codegen/src/lib.rs", 10),
    ("crates/aurora-interp/src/lib.rs", 5),
    ("crates/aurora-parser/src/expr.rs", 1),
    ("crates/aurora-parser/src/flatten.rs", 1),
    ("crates/aurora-parser/src/pat.rs", 1),
];

fn workspace_root() -> PathBuf {
    // crates/aurora-ast -> crates -> <root>
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

fn rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            rs_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

/// Remove `//` comments and string literals so their text cannot be mistaken for
/// code. A doc comment that writes `_ =>` while explaining this very test would
/// otherwise count as a catch-all.
fn strip_noise(src: &str) -> String {
    let b: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            '/' if i + 1 < b.len() && b[i + 1] == '/' => {
                while i < b.len() && b[i] != '\n' {
                    i += 1;
                }
            }
            '"' => {
                out.push(' ');
                i += 1;
                while i < b.len() && b[i] != '"' {
                    if b[i] == '\\' {
                        i += 1;
                    }
                    i += 1;
                }
                i += 1;
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    out
}

/// Is there an arm-level catch-all (`_ =>` or `_ if ..`) in this arm text?
fn has_catch_all(arms: &str) -> bool {
    let b: Vec<char> = arms.chars().collect();
    for (i, c) in b.iter().enumerate() {
        if *c != '_' {
            continue;
        }
        // A bare `_`, not part of an identifier like `foo_bar` or `_name`.
        let before_ok = i == 0 || !(b[i - 1].is_alphanumeric() || b[i - 1] == '_');
        let after = b[i + 1..].iter().position(|x| !x.is_whitespace());
        let Some(off) = after else { continue };
        let j = i + 1 + off;
        let next_is_arrow = b[j] == '=' && j + 1 < b.len() && b[j + 1] == '>';
        let next_is_if = b[j..].starts_with(&['i', 'f'])
            && b.get(j + 2)
                .is_none_or(|c| !c.is_alphanumeric() && *c != '_');
        if before_ok
            && !(b
                .get(i + 1)
                .is_some_and(|c| c.is_alphanumeric() || *c == '_'))
            && (next_is_arrow || next_is_if)
        {
            return true;
        }
    }
    false
}

/// Every `match` block in `src` whose ARM PATTERNS mention `ExprKind::`, as
/// `(line, arm_text)`. Nested matches are found separately, so an inner
/// `match` cannot make its parent look exhaustive or blind.
fn exprkind_matches(src: &str) -> Vec<(usize, String)> {
    let s = strip_noise(src);
    let b: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i + 5 <= b.len() {
        let is_kw = b[i..].starts_with(&['m', 'a', 't', 'c', 'h'])
            && (i == 0 || !(b[i - 1].is_alphanumeric() || b[i - 1] == '_'))
            && b.get(i + 5)
                .is_none_or(|c| !c.is_alphanumeric() && *c != '_');
        if !is_kw {
            i += 1;
            continue;
        }
        // Skip the scrutinee: the first `{` not inside `(..)` or `[..]`.
        let mut j = i + 5;
        let mut paren = 0i32;
        while j < b.len() {
            match b[j] {
                '(' | '[' => paren += 1,
                ')' | ']' => paren -= 1,
                '{' if paren <= 0 => break,
                _ => {}
            }
            j += 1;
        }
        if j >= b.len() {
            break;
        }
        // Collect the text at arm level (brace depth 1).
        let mut depth = 0usize;
        let mut arms = String::new();
        let mut k = j;
        while k < b.len() {
            match b[k] {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                c if depth == 1 => arms.push(c),
                _ => {}
            }
            k += 1;
        }
        if arms.contains("ExprKind::") {
            let line = s[..i.min(s.len())].chars().filter(|c| *c == '\n').count() + 1;
            out.push((line, arms));
        }
        i += 5;
    }
    out
}

#[test]
fn exprkind_catch_alls_only_shrink() {
    let root = workspace_root();
    let mut per_file: BTreeMap<String, usize> = BTreeMap::new();
    let mut total = 0usize;
    let mut blind = 0usize;

    for c in CRATES {
        let mut files = Vec::new();
        rs_files(&root.join("crates").join(c).join("src"), &mut files);
        files.sort();
        for f in files {
            let Ok(src) = std::fs::read_to_string(&f) else {
                continue;
            };
            for (_line, arms) in exprkind_matches(&src) {
                total += 1;
                if has_catch_all(&arms) {
                    blind += 1;
                    *per_file
                        .entry(f.strip_prefix(&root).unwrap_or(&f).display().to_string())
                        .or_default() += 1;
                }
            }
        }
    }

    // A census that finds nothing is broken, not clean: these crates definitely
    // contain matches over ExprKind, so zero means the scanner stopped working
    // and the budget below would pass by not looking.
    assert!(
        total >= 30,
        "the census found only {total} matches over ExprKind - the scanner is broken, \
         not the code"
    );

    let budget: BTreeMap<&str, usize> = CATCH_ALL_BUDGET.iter().copied().collect();
    let mut grew: Vec<String> = Vec::new();
    let mut shrank: Vec<String> = Vec::new();

    for (file, n) in &per_file {
        let allowed = budget.get(file.as_str()).copied();
        match allowed {
            Some(a) if *n > a => grew.push(format!(
                "  {file}: {n} blind match(es), budget {a} - {} new one(s)",
                n - a
            )),
            Some(a) if *n < a => shrank.push(format!("  {file}: {n} (budget says {a})")),
            Some(_) => {}
            None => grew.push(format!(
                "  {file}: {n} blind match(es), and this file had none - it is not in the budget"
            )),
        }
    }
    for (file, a) in &budget {
        if !per_file.contains_key(*file) {
            shrank.push(format!("  {file}: 0 (budget says {a}) - delete the entry"));
        }
    }

    assert!(
        grew.is_empty(),
        "A NEW BLIND `match` OVER ExprKind, in {} file(s). The next AST variant is invisible \n\
         to it by construction - that is how `arena` blocks got past three checkers at once.\n\
         Recurse through `aurora_ast::visit::walk_expr` (implement visit_expr, act on your\n\
         forms, call walk_expr(self, e) for the recursion), or name every variant.\n\
         The budget is PER FILE, so this names whose it is - and it may not be raised.\n{}\n\
         \nfull census ({blind} of {total} blind):\n{}",
        grew.len(),
        grew.join("\n"),
        per_file
            .iter()
            .map(|(f, n)| format!("  {n:3}  {f}"))
            .collect::<Vec<_>>()
            .join("\n")
    );

    assert!(
        shrank.is_empty(),
        "the debt is lower than recorded - lower these entries in CATCH_ALL_BUDGET \n\
         (crates/aurora-ast/tests/walker_census.rs) so it cannot grow back:\n{}",
        shrank.join("\n")
    );
}
