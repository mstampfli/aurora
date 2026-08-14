//! Every Aurora source the repository ships, type-checked.
//!
//! WHY THIS EXISTS. Making a checker stricter is how it starts refusing CORRECT
//! programs, and that failure is invisible from inside the change: the new test
//! is green, the crate's suite is green, and a shipped example silently stops
//! compiling. It has already happened here — typing builtin RETURN values turned
//! `while r3d_present()` into a type error and broke three shipped examples, and
//! nothing in the suite noticed, because nothing in the suite checked the
//! examples.
//!
//! So this is the ratchet: every file listed below must type-check with ZERO
//! errors, and the list is every `.aur` the repo ships. A file may only leave
//! the clean set with a reason recorded here, in the same change.
//!
//! `tools/check-corpus` is the same guard one layer up — it runs the whole front
//! end through the real `aurorac` binary, so it also sees `aurora-check`'s
//! diagnostics and codegen's. This one needs no binary and no other crate to
//! compile, which is what makes it runnable when the tree is mid-change.

use std::path::{Path, PathBuf};

use aurora_parser::parse_str;
use aurora_typeck::check_types;

/// Files that do NOT type-check clean, each with the reason.
///
/// It is EMPTY, and that is the point: every Aurora source the repository ships
/// type-checks with zero errors. An entry here is a debt, and the list may only
/// shrink - a file that leaves the clean set has to be argued for in writing,
/// here, in the change that moves it.
const NOT_CLEAN: &[(&str, &str)] = &[];

fn repo_root() -> PathBuf {
    // CARGO_MANIFEST_DIR is crates/aurora-typeck.
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/<crate> has a grandparent")
        .to_path_buf()
}

/// Every `.aur` the repo ships, excluding build output and the fleet's
/// throwaway probe directories.
fn corpus(root: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for e in entries.flatten() {
            let p = e.path();
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if p.is_dir() {
                if matches!(name, "target" | ".git" | ".fleet" | "qa_tmp" | "scratchpad") {
                    continue;
                }
                walk(&p, out);
            } else if name.ends_with(".aur") {
                out.push(p);
            }
        }
    }
    let mut out = Vec::new();
    walk(root, &mut out);
    out.sort();
    out
}

#[test]
fn every_shipped_aurora_source_type_checks_clean() {
    let root = repo_root();
    let files = corpus(&root);
    // A corpus that silently stopped finding files would pass by not looking.
    assert!(
        files.len() >= 20,
        "found only {} .aur files under {} - the walk is not finding the corpus",
        files.len(),
        root.display()
    );

    let mut bad: Vec<String> = Vec::new();
    let mut unexpectedly_clean: Vec<String> = Vec::new();
    // Files that never reached the type checker at all. See the skip below.
    let mut unparseable: Vec<String> = Vec::new();
    for path in &files {
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        let user_src = std::fs::read_to_string(path).expect("readable");
        // THE PRELUDE IS PART OF EVERY PROGRAM. `aurorac` appends it before
        // checking, so an example that calls `vec3`, `rgb` or `ease_in_out_cubic`
        // is not calling an unknown function - and a corpus that checked the
        // bare file would report a dozen phantom errors per example and be
        // useless as a guard.
        let src = aurora_std::with_std(&user_src);
        let (module, pdiags) = parse_str(&src);
        if pdiags.iter().any(|d| d.is_error()) {
            // A parse error is not this pass's business, and blaming the type
            // checker for one would send the reader to the wrong crate - so it
            // is REPORTED SEPARATELY rather than skipped. It used to be a bare
            // `continue`, which dropped the file out of the set this test says
            // it covers: it was counted as neither bad nor clean, it left the
            // clean set with no reason recorded anywhere, and the test passed.
            // That is the same "pass by not looking" the walk above already
            // guards against, one loop later.
            unparseable.push(format!(
                "{rel}\n    {}",
                pdiags
                    .iter()
                    .filter(|d| d.is_error())
                    .map(|d| d.message.clone())
                    .collect::<Vec<_>>()
                    .join("\n    ")
            ));
            continue;
        }
        let errs: Vec<String> = check_types(&module)
            .iter()
            .filter(|d| d.is_error())
            .map(|d| {
                // WHERE, not just what. The prelude is appended to every file, so
                // a diagnostic inside it repeats once per corpus entry and the
                // message alone gives no way to find it - which cost a real
                // detour the first time this test went red.
                let at = d
                    .labels
                    .iter()
                    .find(|l| l.primary)
                    .or_else(|| d.labels.first())
                    .map(|l| {
                        let off = l.span.lo as usize;
                        let line = src[..off.min(src.len())].matches('\n').count() + 1;
                        let user_lines = user_src.matches('\n').count() + 1;
                        if line > user_lines {
                            format!("prelude+{}", line - user_lines)
                        } else {
                            format!("line {line}")
                        }
                    })
                    .unwrap_or_else(|| "?".into());
                format!("{at} {}: {}", d.code.clone().unwrap_or_default(), d.message)
            })
            // A diagnostic INSIDE the prelude is not this file's fault, and
            // reporting it once per corpus entry would bury the one error that
            // is. The prelude has its own ratchet below.
            .filter(|e| !e.starts_with("prelude+"))
            .collect();
        let excused = NOT_CLEAN.iter().any(|(f, _)| *f == rel);
        match (errs.is_empty(), excused) {
            (false, false) => bad.push(format!("{rel}\n    {}", errs.join("\n    "))),
            (true, true) => unexpectedly_clean.push(rel),
            _ => {}
        }
    }

    assert!(
        unparseable.is_empty(),
        "{} shipped Aurora source(s) no longer PARSE, so they were never type-checked at all.\n\
         This test says it covers every .aur the repo ships, and a file that cannot be parsed\n\
         leaves that set - it may not do so silently. Fix the file, or the parser:\n\n{}",
        unparseable.len(),
        unparseable.join("\n")
    );
    assert!(
        bad.is_empty(),
        "{} shipped Aurora source(s) no longer type-check.\n\
         A checker that refuses correct programs is the failure this test exists for,\n\
         so fix the checker - or, if the program really is wrong, fix the program:\n\n{}",
        bad.len(),
        bad.join("\n")
    );
    assert!(
        unexpectedly_clean.is_empty(),
        "these are listed in NOT_CLEAN but check clean now - remove them so the debt \
         cannot grow back: {unexpectedly_clean:?}"
    );
}

/// Diagnostics the PRELUDE itself still produces, each with its owner.
///
/// It is EMPTY, and this test fails if it stops being. The prelude is appended
/// to every Aurora program, so an error in it is an error in all of them - it
/// gets its own ratchet rather than being reported once per corpus entry, or,
/// worse, filtered away silently.
///
/// It has already earned that: it held the two `mouse_down() == 1` comparisons
/// in `button` for as long as they existed, with the exact edit and the owner
/// named, instead of the corpus test simply being red for every file.
///
/// The prelude is appended to every Aurora program, so an error in it is an
/// error in all of them; it gets its own ratchet rather than being reported 24
/// times above or, worse, filtered away silently.
const PRELUDE_DEBT: &[(&str, &str)] = &[];

/// The standard library is appended to every program, so it is checked FIRST and
/// on its own — an error here is an error in every Aurora file that exists.
#[test]
fn the_prelude_type_checks_clean() {
    let src = aurora_std::with_std("");
    let (module, pdiags) = parse_str(&src);
    assert!(
        !pdiags.iter().any(|d| d.is_error()),
        "the prelude does not parse: {:?}",
        pdiags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    let errs: Vec<String> = check_types(&module)
        .iter()
        .filter(|d| d.is_error())
        .map(|d| {
            let at = d
                .labels
                .iter()
                .find(|l| l.primary)
                .or_else(|| d.labels.first())
                .map(|l| {
                    src[..(l.span.lo as usize).min(src.len())]
                        .matches('\n')
                        .count()
                        + 1
                })
                .unwrap_or(0);
            format!(
                "line {at} | {}: {}",
                d.code.clone().unwrap_or_default(),
                d.message
            )
        })
        .collect();
    let want = PRELUDE_DEBT.len();
    assert_eq!(
        errs.len(),
        want,
        "the prelude has {} type error(s), {want} recorded in PRELUDE_DEBT.\n\
         Fewer: delete the entry, in this change. More: you broke the standard \
         library, and it is appended to EVERY Aurora program.\n{}",
        errs.len(),
        errs.join("\n")
    );
    for (i, e) in errs.iter().enumerate() {
        assert!(
            e.ends_with(PRELUDE_DEBT[i].0),
            "prelude error {i} is not the recorded one.\n  got:  {e}\n  want: {}",
            PRELUDE_DEBT[i].0
        );
    }
}
