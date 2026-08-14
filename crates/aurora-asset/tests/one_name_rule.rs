//! Bone identity has ONE rule, and this is what makes that a property.
//!
//! `find_name` decides whether two bone names are the same - trimmed,
//! case-insensitive, then the tail after a separator - and its own doc records
//! what happened when it did not: "It used to be three that disagreed ... so a
//! decorated bone silently dropped its channel". Two of those three were brought
//! onto it, and `rebind_skin` was the last, keying a private map on the raw
//! joint name so a part spelled `Armature|Pelvis` was refused by a target
//! spelling it `Pelvis`.
//!
//! THE FIX WAS NOT THE END OF IT. That change was proved single-path by a grep
//! run once, by hand, which stops nothing: the next feature can add a fourth
//! private lookup and the audit will by then read as done. A unification is
//! finished when a second rule FAILS THE BUILD, and in this workspace the gate
//! is the test suite - `cargo gate` is `cargo test --workspace` - so the
//! enforceable form is a test that reads the source.
//!
//! WHAT IT FORBIDS, and why these two shapes: an exact `==` between names is the
//! comparison `names_match` exists to replace, and a string-keyed map built from
//! `joints` is the lookup `index_of` exists to replace. Both were real: the
//! second is exactly what `rebind_skin` held.
//!
//! COMMENTS ARE STRIPPED FIRST, and that is not incidental. `model.rs` now
//! carries a comment spelling `HashMap<&str, usize>` while explaining its
//! removal, and it is the only occurrence of that string left in the crate. A
//! scanner that skipped this step would fail on the sentence describing the rule
//! and teach the next person to delete the explanation.
//!
//! SCOPE: `aurora-asset`, where the skeleton and its name rule live.
//! `aurora-render3d` was checked and already imports `find_name` from
//! `crate::model` - its own string-keyed maps are on asset, material and model
//! names, not bone names - so there is no second instance to cover there today.

use std::path::{Path, PathBuf};

/// The tree to scan; overridable ONLY so this can be watched to fail.
///
/// A guard nobody has seen fire is a guard nobody knows works, and the honest
/// way to see this one fire is to point it at the source that actually violated
/// it - `git show a2f35cc^:crates/aurora-asset/src/model.rs`, which held the
/// private `HashMap<&str, usize>` keyed on the raw joint name. Inventing a
/// mutant to fail against would only prove the scanner matches the mutant.
fn src_dir() -> PathBuf {
    match std::env::var("AURORA_ONE_NAME_RULE_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
    }
}

/// Source with `//` comments removed, so prose about the rule is not the rule.
///
/// Line count is preserved, because a violation's line number is most of what
/// makes the failure actionable.
fn code_of(text: &str) -> Vec<String> {
    text.lines()
        .map(|l| match l.find("//") {
            Some(i) => l[..i].to_string(),
            None => l.to_string(),
        })
        .collect()
}

fn rust_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return out;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(rust_files(&p));
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
    out.sort();
    out
}

#[test]
fn nothing_compares_bone_names_by_bytes() {
    let mut bad = Vec::new();
    for f in rust_files(&src_dir()) {
        let text = std::fs::read_to_string(&f).expect("read source");
        for (i, line) in code_of(&text).iter().enumerate() {
            if line.contains(".name ==") {
                bad.push(format!("{}:{}", f.display(), i + 1));
            }
        }
    }
    assert!(
        bad.is_empty(),
        "a bone name is compared with `==` at {bad:?}. That is the byte-exact \
         rule `names_match` replaced - a decorated or differently-cased name \
         misses, and the miss is silent. Ask `find_name`/`index_of` instead."
    );
}

#[test]
fn nothing_keys_its_own_map_on_a_joint_name() {
    // A window, because the shape spans lines: the map's type is declared, then
    // `.joints` is iterated two lines below. That is precisely how `rebind_skin`
    // wrote it.
    const WINDOW: usize = 4;
    let mut bad = Vec::new();
    for f in rust_files(&src_dir()) {
        let text = std::fs::read_to_string(&f).expect("read source");
        let code = code_of(&text);
        for (i, line) in code.iter().enumerate() {
            let keyed_by_string = line.contains("HashMap<&str") || line.contains("HashMap<String");
            if !keyed_by_string {
                continue;
            }
            let end = (i + WINDOW).min(code.len());
            if code[i..end].iter().any(|l| l.contains(".joints")) {
                bad.push(format!("{}:{}", f.display(), i + 1));
            }
        }
    }
    assert!(
        bad.is_empty(),
        "a map is keyed on a joint name at {bad:?}. `rebind_skin` held one of \
         these and it was blind to the decoration `find_name` sees through, so \
         a valid part was refused at load. If a map is genuinely needed for \
         speed, build it with the SAME rule and say so here."
    );
}
