//! Every shipped example must pass `aurorac check`, and must lower to native
//! code with NO stubbed function.
//!
//! Two properties, two ratchets, because they fail differently. An example that
//! does not TYPE-CHECK is the one a reader copies out of the README and cannot
//! compile; six of the twenty-three were in that state, three of them named in
//! `docs/04` as the reference. An example that does not LOWER is worse and
//! quieter: a body that fails to lower is replaced with a stub returning 0, so it
//! surfaces as a program that runs and computes nothing.
//!
//! Both lists are ratchets in the shape of `documentation_debt_only_shrinks`: a
//! new example is covered automatically, and an example that starts passing fails
//! the test until it is removed from the list, so the debt can only shrink.
//!
//! Neither test ever EXECUTES an example, so nothing can open a window.

use std::path::{Path, PathBuf};

/// Examples that do not pass the static checks yet, and why.
///
/// Do not grow this list. `README.md` points at it rather than restating what is
/// in it, so this is the one place the state of the examples is written down.
///
/// It is EMPTY, and it has been non-empty exactly once: `headless_capture`,
/// `mp_shooter3d` and `shooter3d` all wrote the condition form the reference
/// documents - `while r3d_present() { }` and `if key_down(..)` - which was
/// `E0300: expected bool, found i64` until the predicate rows of the ABI table
/// carried `Ty::Bool`. Three of the twenty-three shipped examples, all three named
/// in `docs/04` as the reference, and nothing ran `aurorac check` over them.
const KNOWN_UNCHECKED: &[(&str, &str)] = &[];

/// Examples with a known-stubbed function, and why. Do not grow this list.
const KNOWN_STUBBED: &[(&str, &str)] = &[];

fn examples_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("examples")
}

/// Every `examples/*.aur`, sorted, with its file name.
fn examples() -> Vec<(String, PathBuf)> {
    let dir = examples_dir();
    let mut sources: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "aur"))
        .collect();
    sources.sort();
    assert!(
        sources.len() > 15,
        "only {} examples found in {} - the sweep has stopped finding them, and \
         both tests in this file would pass by looking at nothing",
        sources.len(),
        dir.display()
    );
    sources
        .into_iter()
        .map(|p| (p.file_name().unwrap().to_string_lossy().into_owned(), p))
        .collect()
}

/// `README.md` says every capability is backed by a runnable example. This is
/// what makes that enforced rather than asserted.
///
/// It runs exactly what `aurorac check` runs - the user's source plus the
/// prelude, through the parser, `aurora-check` and `aurora-typeck` - so an
/// example cannot pass here and fail at the command line.
#[test]
fn every_example_passes_the_static_checks() {
    let mut regressions: Vec<String> = Vec::new();
    for (name, path) in examples() {
        let src = std::fs::read_to_string(&path).expect("read example");
        let (module, mut diags) = aurora_parser::parse_str(&aurora_std::with_std(&src));
        diags.extend(aurora_check::check(&module));
        diags.extend(aurora_typeck::check_types(&module));
        let errors: Vec<String> = diags
            .iter()
            .filter(|d| d.is_error())
            .map(|d| d.message.clone())
            .collect();

        match KNOWN_UNCHECKED.iter().find(|(n, _)| *n == name) {
            Some((_, why)) if errors.is_empty() => regressions.push(format!(
                "{name}: passes `aurorac check` now ({why}) - remove it from KNOWN_UNCHECKED"
            )),
            Some(_) => {}
            None => {
                for e in errors {
                    regressions.push(format!("{name}: {e}"));
                }
            }
        }
    }
    assert!(
        regressions.is_empty(),
        "examples do not pass `aurorac check`:\n  {}",
        regressions.join("\n  ")
    );
}

#[test]
fn every_example_lowers_with_no_stubbed_functions() {
    let mut regressions: Vec<String> = Vec::new();
    for (name, path) in examples() {
        let src = std::fs::read_to_string(&path).expect("read example");
        // The same program the driver compiles: user source plus the prelude.
        let (module, diags) = aurora_parser::parse_str(&aurora_std::with_std(&src));
        assert!(
            !diags.iter().any(|d| d.is_error()),
            "{name}: example does not parse: {diags:?}"
        );
        let known = KNOWN_STUBBED.iter().find(|(n, _)| *n == name);
        let jit = aurora_codegen::build(&module)
            .unwrap_or_else(|e| panic!("{name}: codegen failed outright: {e}"));
        let failed = jit.failures();
        match known {
            Some((_, why)) if failed.is_empty() => regressions.push(format!(
                "{name}: now compiles cleanly ({why} was fixed) - remove it from KNOWN_STUBBED"
            )),
            Some(_) => {}
            None => {
                let mut names: Vec<&String> = failed.keys().collect();
                names.sort();
                for n in names {
                    regressions.push(format!("{name}: `{n}` was stubbed ({})", failed[n]));
                }
            }
        }
    }
    assert!(
        regressions.is_empty(),
        "examples no longer compile cleanly:\n  {}",
        regressions.join("\n  ")
    );
}

/// A GPU shader stage is not CPU code: the native backend must skip it entirely
/// rather than try, fail, and stub it. Without this a program that ships a
/// `@fragment` shader beside its game code could not be run at all once stubbed
/// functions became a hard error.
#[test]
fn shader_stages_are_not_compiled_as_cpu_code() {
    let src = "@fragment fn shade() -> Color { vec4(0.9, 0.2, 0.5, 1.0) }\n\
               fn main() { println(7) }";
    let (module, diags) = aurora_parser::parse_str(src);
    assert!(
        !diags.iter().any(|d| d.is_error()),
        "parse failed: {diags:?}"
    );
    let jit = aurora_codegen::build(&module).expect("codegen failed");
    assert!(
        jit.failures().is_empty(),
        "a shader stage was compiled as CPU code and stubbed: {:?}",
        jit.failures()
    );
    assert!(jit.compiled("main"), "`main` must still compile");
    // The stage is absent from the native module, so calling it from CPU code is
    // a hard error rather than a silent no-op.
    assert!(
        !jit.compiled("shade"),
        "a shader stage must not be a callable CPU function"
    );
}
