//! The prelude's documentation ratchet.
//!
//! `aurora-abi`'s `documentation_debt_only_shrinks` enforces that every BUILTIN
//! has an entry in `docs/04-stdlib-and-builtins.md`. The prelude is exactly as
//! much of the surface a program sees - `vec2`, `modp`, `List::push` and
//! `Grid::set_wall` are as reachable as `r3d_draw` - and it had no such rule, so
//! 47 of its 87 names were undocumented, including EVERY constructor. A reader
//! could not find out how to build a `Vec2`.
//!
//! Two rules, in the same shape as the builtin ratchet:
//!
//! 1. Every name the prelude defines has an entry in the prelude section of
//!    `docs/04-stdlib-and-builtins.md`, and the `UNDOCUMENTED` list may only ever
//!    shrink - a name that becomes documented must be REMOVED from it, so the debt
//!    cannot grow back under cover of the allowance.
//! 2. The documented argument list agrees with the declaration. This is the
//!    `net_fire` bug, which grew a parameter while its documented call kept six
//!    arguments, transplanted to the prelude: `List::get(i)` documented with two
//!    arguments would be as wrong and as invisible.
//!
//! The extractor is deliberately dumb about the prelude's formatting, so a
//! reformat that made it stop recognising declarations would make this test pass
//! by finding nothing. `the_extractor_still_sees_the_prelude` is what stops that.

use std::collections::{HashMap, HashSet};

const DOC: &str = include_str!("../../../docs/04-stdlib-and-builtins.md");

/// Names that are known to have no entry yet. This list may only SHRINK.
const UNDOCUMENTED: &[&str] = &[];

/// One thing the prelude defines: its documented name and how many arguments a
/// call site passes (`self` excluded, because a call site does not write it).
#[derive(Debug, Clone, PartialEq, Eq)]
struct Decl {
    name: String,
    args: Option<usize>,
}

/// Every function, method, struct and const the prelude defines.
///
/// Line-oriented on purpose: the prelude is Aurora source in a Rust string, and
/// running the real parser here would make this test depend on the crate it is
/// meant to be independent of.
fn declared() -> Vec<Decl> {
    let mut out = Vec::new();
    let mut cur_impl: Option<String> = None;
    for line in aurora_std::PRELUDE.lines() {
        // `impl Vec2 {` / `impl<T> List<T> {` opens a method scope.
        if let Some(rest) = line.strip_prefix("impl") {
            let rest = rest.trim_start();
            // Skip the impl's own generic parameters, `<T>`.
            let rest = if let Some(after) = rest.strip_prefix('<') {
                match after.find('>') {
                    Some(i) => after[i + 1..].trim_start(),
                    None => after,
                }
            } else {
                rest
            };
            let name: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                cur_impl = Some(name);
            }
            continue;
        }
        // A top-level item closes any method scope.
        if line.starts_with("fn ") || line.starts_with("struct ") || line.starts_with("const ") {
            cur_impl = None;
        }

        if let Some(rest) = line.strip_prefix("fn ") {
            out.push(free_fn(rest));
        } else if let Some(rest) = line.strip_prefix("    fn ") {
            if let Some(ty) = &cur_impl {
                let mut d = free_fn(rest);
                // A method's receiver is not written at the call site.
                d.args = d.args.map(|n| n.saturating_sub(1));
                d.name = format!("{ty}::{}", d.name);
                out.push(d);
            }
        } else if let Some(rest) = line.strip_prefix("struct ") {
            out.push(Decl {
                name: rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect(),
                args: None,
            });
        } else if let Some(rest) = line.strip_prefix("const ") {
            out.push(Decl {
                name: rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect(),
                args: None,
            });
        }
    }
    out
}

/// `name(a: T, b: U) -> R ..` from a declaration's tail.
fn free_fn(rest: &str) -> Decl {
    let name: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    let args = rest[name.len()..]
        .strip_prefix('(')
        .and_then(|s| s.split(')').next())
        .map(|inner| {
            if inner.trim().is_empty() {
                0
            } else {
                inner.split(',').count()
            }
        });
    Decl { name, args }
}

/// The prelude section of the reference: from its heading to the next one.
///
/// Scoped, so a name that merely APPEARS elsewhere in the file - `fill_rect_a` is
/// mentioned in the raster table, `min` and `max` are builtins - cannot pass for
/// an entry in the prelude's own reference.
fn prelude_section() -> &'static str {
    let start = DOC
        .find("\n## Standard library prelude")
        .expect("docs/04 has a `## Standard library prelude` heading");
    let rest = &DOC[start + 1..];
    match rest[1..].find("\n## ") {
        Some(i) => &rest[..i + 2],
        None => rest,
    }
}

/// Names documented in that section, and the argument counts given for them.
fn documented() -> (HashSet<String>, HashMap<String, usize>) {
    let mut names = HashSet::new();
    let mut arity: HashMap<String, usize> = HashMap::new();
    for span in code_spans(prelude_section()) {
        let mut rest = span;
        while let Some(start) = rest.find(|c: char| c.is_ascii_alphabetic() || c == '_') {
            let tail = &rest[start..];
            let end = tail
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == ':'))
                .unwrap_or(tail.len());
            let (name, after) = tail.split_at(end);
            let name = name.trim_end_matches(':').to_string();
            if let Some(n) = arg_count(after) {
                arity.insert(name.clone(), n);
            }
            names.insert(name);
            rest = after;
        }
    }
    (names, arity)
}

/// The contents of every `` `..` `` span in `md`.
fn code_spans(md: &str) -> Vec<&str> {
    let mut spans = Vec::new();
    let mut rest = md;
    while let Some(open) = rest.find('`') {
        rest = &rest[open + 1..];
        match rest.find('`') {
            Some(close) => {
                spans.push(&rest[..close]);
                rest = &rest[close + 1..];
            }
            None => break,
        }
    }
    spans
}

/// The number of comma-separated arguments in a leading `(..)`, if `s` starts
/// with one. An empty list is zero; an elided one (`(..)`) is unknown.
fn arg_count(s: &str) -> Option<usize> {
    let inner = s.strip_prefix('(')?.split(')').next()?;
    if inner.contains("..") {
        return None;
    }
    if inner.trim().is_empty() {
        return Some(0);
    }
    Some(inner.split(',').count())
}

#[test]
fn the_extractor_still_sees_the_prelude() {
    let decls = declared();
    // The control for both tests below. If a reformat, or a rename of the impl
    // syntax, stopped this extractor recognising declarations, every other
    // assertion here would pass by having nothing to check.
    assert!(
        decls.len() > 120,
        "the extractor found only {} prelude declarations - it has stopped \
         recognising them, and every other test in this file is now vacuous",
        decls.len()
    );
    for want in [
        "modp",
        "fmodp",
        "angle_delta",
        "vec2",
        "List::push",
        "List::get",
        "Grid::set_wall",
        "Vec2::length",
        "SpriteSheet::src_x",
        "LIST_CAPACITY",
        "Rect",
    ] {
        assert!(
            decls.iter().any(|d| d.name == want),
            "the extractor no longer finds `{want}` in the prelude"
        );
    }
    // And each shape carries its arity, or the arity test is vacuous too.
    let modp = decls.iter().find(|d| d.name == "modp").expect("modp");
    assert_eq!(modp.args, Some(2));
    let get = decls
        .iter()
        .find(|d| d.name == "List::get")
        .expect("List::get");
    assert_eq!(
        get.args,
        Some(1),
        "a method's `self` is not a call argument"
    );
}

#[test]
fn prelude_documentation_debt_only_shrinks() {
    let (documented, _) = documented();
    let decls = declared();
    let missing: Vec<String> = decls
        .iter()
        .filter(|d| !documented.contains(&d.name))
        .map(|d| d.name.clone())
        .collect();
    let allowed: HashSet<&str> = UNDOCUMENTED.iter().copied().collect();

    let new: Vec<&String> = missing
        .iter()
        .filter(|n| !allowed.contains(n.as_str()))
        .collect();
    assert!(
        new.is_empty(),
        "{} prelude name(s) have no entry in the `Standard library prelude` section \
         of docs/04-stdlib-and-builtins.md: {:?}\n\
         Document them WITH THEIR CONTRACT - the capacity, the domain, what happens \
         at the edge - because that is the information whose absence is why a caller \
         finds the bound by aborting.",
        new.len(),
        new
    );

    let missing_set: HashSet<&str> = missing.iter().map(String::as_str).collect();
    let now_documented: Vec<&str> = UNDOCUMENTED
        .iter()
        .copied()
        .filter(|n| !missing_set.contains(n))
        .collect();
    assert!(
        now_documented.is_empty(),
        "{now_documented:?} are documented now - remove them from UNDOCUMENTED so the \
         debt cannot grow back."
    );

    let stale: Vec<&str> = UNDOCUMENTED
        .iter()
        .copied()
        .filter(|n| !decls.iter().any(|d| d.name == *n))
        .collect();
    assert!(
        stale.is_empty(),
        "UNDOCUMENTED names nothing the prelude defines: {stale:?}"
    );
}

#[test]
fn documented_prelude_arity_matches_the_declaration() {
    let (_, doc_arity) = documented();
    let mut wrong = Vec::new();
    let mut checked = 0;
    for d in declared() {
        let (Some(want), Some(&n)) = (d.args, doc_arity.get(&d.name)) else {
            continue;
        };
        checked += 1;
        if n != want {
            wrong.push(format!(
                "{} documented with {n} argument(s), declared with {want}",
                d.name
            ));
        }
    }
    assert!(
        wrong.is_empty(),
        "docs/04-stdlib-and-builtins.md disagrees with the prelude:\n{}",
        wrong.join("\n")
    );
    // A parser that silently stopped matching would pass vacuously.
    assert!(
        checked > 90,
        "only {checked} prelude functions had a documented argument list"
    );
}
