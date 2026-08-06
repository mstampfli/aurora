//! Every hand-written builtin arm must return the type its ABI row declares.
//!
//! **The defect this catches.** `aurora-abi` is the single source of truth for
//! what a builtin returns, and the two table-driven paths in `tr_call` honour
//! it: both end in `Term::Val(result, ret.map_or(Cty::I64, abi_cty))`, so a row
//! that says `Bool` produces a `Cty::Bool` and nobody has to remember anything.
//!
//! A HAND-WRITTEN arm - `if name == "entity_alive" { .. }` - spells the `Cty`
//! itself, and can therefore contradict the row. Two did, and both were
//! declared `Bool` in the table while their arm returned `Cty::I64`:
//!
//! ```text
//! is_i64      (table path): true
//! starts_with (hand arm) : 1
//! entity_alive(hand arm) : 0
//! ```
//!
//! Three builtins, one declared type, two vocabularies at the print site. It is
//! the shape rule 11 exists to forbid - a second answer to a question the table
//! already answers - and nothing in the tree could go red on it, because every
//! test that exercised those builtins compared them against `1`, which is what
//! they produced.
//!
//! **Why a source scan.** The disagreement is between a table and the code that
//! is supposed to read it, and it is invisible at runtime: an `i64` 1 and a
//! `Bool` true are the same bits, so only `print` and the type checker can tell
//! them apart. Reading both files is what makes a NEW arm with a wrong `Cty`
//! fail immediately rather than the next time somebody prints one. The
//! precedent for a test that reads the tree is `aurora-ast`'s walker census.

use std::path::PathBuf;

/// One row of the builtin table: `[kind, name, symbol, [args], ret, ..]`.
///
/// Split on commas at bracket depth 0, so the `[I64, F64]` parameter list stays
/// one field instead of becoming several.
fn row_fields(line: &str) -> Option<Vec<String>> {
    let t = line.trim();
    let inner = t.strip_prefix('[')?.strip_suffix(']')?;
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0usize;
    for c in inner.chars() {
        match c {
            '[' => {
                depth += 1;
                cur.push(c);
            }
            ']' => {
                depth = depth.saturating_sub(1);
                cur.push(c);
            }
            ',' if depth == 0 => out.push(std::mem::take(&mut cur).trim().to_string()),
            _ => cur.push(c),
        }
    }
    out.push(cur.trim().to_string());
    if out.len() < 5 {
        return None;
    }
    Some(out)
}

/// The `Cty` an ABI return type must lower to. `Ptr` and `Arr` are addresses and
/// travel as `I64`; `void` has no result and is not compared.
fn expected_cty(ret: &str) -> Option<&'static str> {
    match ret {
        "Bool" => Some("Bool"),
        "F64" => Some("F64"),
        "Str" => Some("Str"),
        "I64" | "Ptr" | "Arr" => Some("I64"),
        _ => None,
    }
}

fn repo_file(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join(rel)
}

#[test]
fn hand_written_arms_agree_with_the_builtin_table() {
    let abi = std::fs::read_to_string(repo_file("crates/aurora-abi/src/lib.rs"))
        .expect("the builtin table must be readable");
    let cg = std::fs::read_to_string(repo_file("crates/aurora-codegen/src/lib.rs"))
        .expect("codegen must be readable");

    // name -> declared return type, from the one table.
    let mut declared: Vec<(String, String)> = Vec::new();
    for line in abi.lines() {
        if let Some(f) = row_fields(line) {
            // A row's name is an identifier and its ret is a bare type word;
            // anything else on a bracketed line is not a row.
            if f[1].chars().all(|c| c.is_ascii_alphanumeric() || c == '_') && !f[1].is_empty() {
                declared.push((f[1].clone(), f[4].clone()));
            }
        }
    }
    assert!(
        declared.len() > 400,
        "only {} rows parsed out of the builtin table - the row format changed \
         and this test would now pass by looking at nothing",
        declared.len()
    );

    // name -> the Cty its hand-written arm returns, if it has one.
    let mut disagreements = Vec::new();
    for (name, ret) in &declared {
        let Some(want) = expected_cty(ret) else {
            continue;
        };
        let guard = format!("if name == \"{name}\"");
        let Some(at) = cg.find(&guard) else {
            continue; // table-driven, correct by construction
        };
        let body = &cg[at..cg.len().min(at + 1200)];
        let Some(v) = body.find("Term::Val(") else {
            continue; // the arm returns something else (a Place, a call, ..)
        };
        let after = &body[v..];
        let Some(c) = after.find("Cty::") else {
            continue;
        };
        let got: String = after[c + 5..]
            .chars()
            .take_while(|ch| ch.is_ascii_alphanumeric())
            .collect();
        if got != want {
            disagreements.push(format!(
                "  {name}: the table says {ret}, the arm returns Cty::{got} (expected Cty::{want})"
            ));
        }
    }

    assert!(
        disagreements.is_empty(),
        "a hand-written builtin arm contradicts the type its ABI row declares:\n{}\n\
         The table is the single source of truth (rule 11). Either spell the row's \
         type in the arm, or delete the arm and let the table-driven path handle it.",
        disagreements.join("\n")
    );
}
