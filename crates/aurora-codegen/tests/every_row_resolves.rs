//! Every row in the builtin table must be REACHABLE by the lowering.
//!
//! # The defect this catches
//!
//! `file_exists` and `r3d_capture` were declared `Bool` in the table - which is
//! what they are - and the compiler immediately answered
//!
//! ```text
//! cannot find function `file_exists` (not a user fn, local binding, or builtin)
//! ```
//!
//! for a name that is a row in its own single source of truth. The shared
//! one-string-argument dispatch was guarded on `row.ret == Some(Ty::I64)`, so
//! changing the declared return type dropped those rows out of every arm.
//!
//! That is rule 11's defect wearing different clothes. The rule forbids a second
//! hand-written list of builtin names beside the table; a guard keyed on the
//! return type IS such a list, written as a type test instead of an array of
//! strings, and it fails the same way - silently, for whichever rows fall
//! outside it.
//!
//! It is also rule 16's: `aurorac check` passed the whole of poly-souls at 1279
//! items while codegen could not lower two of the builtins it calls. `check`
//! must compile what `run` compiles, and nothing was asking.
//!
//! # Why this is a second test and not a change to `builtin_arity_guard`
//!
//! That file already generates a call per row off the table, and it deliberately
//! calls them with the WRONG arity to prove a bad call is a diagnostic rather
//! than a compiler abort. A clean `Err` is a PASS there, and "cannot find
//! function" is a clean `Err` - so the corpus existed, the lowering ran, and the
//! question simply was not asked. Two instruments, two questions.
//!
//! This one calls every row CORRECTLY - right arity, a literal of each declared
//! parameter type - and asserts only that the name RESOLVES. Anything else the
//! compiler says is fine: a dummy argument may well be rejected further down,
//! and that is not this test's business.

/// A literal of the declared parameter type. `Ptr`/`Arr` are addresses, and the
/// generated program binds `arr` for them.
fn literal(t: aurora_abi::Ty) -> &'static str {
    match t {
        aurora_abi::Ty::I64 => "0",
        aurora_abi::Ty::F64 => "0.0",
        aurora_abi::Ty::Str => "\"x\"",
        aurora_abi::Ty::Bool => "false",
        aurora_abi::Ty::Ptr | aurora_abi::Ty::Arr => "arr",
    }
}

#[test]
fn every_builtin_row_resolves_when_called_correctly() {
    let mut unresolved = Vec::new();
    let mut panicked: Vec<String> = Vec::new();
    let mut skipped_inline: Vec<String> = Vec::new();
    let mut checked = 0usize;

    for name in aurora_abi::builtin_names() {
        let Some(row) = aurora_abi::lookup(name) else {
            continue;
        };
        // INLINE rows carry no call signature - `inline_rows_declare_no_call`
        // in aurora-abi asserts they declare no parameters - so this instrument
        // cannot build a correct call for them and would report `str()`,
        // `len()` and `sqrt()` as unreachable when the compiler handles all
        // three. Excluded BY KIND and counted below, because a check that skips
        // quietly is the failure this file exists to argue against.
        if row.kind == aurora_abi::Kind::Inline {
            skipped_inline.push(name.to_string());
            continue;
        }
        let call = row
            .params
            .iter()
            .map(|p| literal(*p))
            .collect::<Vec<_>>()
            .join(", ");
        // `arr` is bound whether or not it is used: an unused local is not an
        // error, and binding it unconditionally keeps one program shape.
        // NOT in tail position. A call left last in `main` becomes the block's
        // value, so an `f64`-returning row lands in a unit return slot and trips
        // cranelift's debug assertion (`Aliasing v0 to v4 would change its type
        // i64 to f64`) - which is a real finding about tail expressions, and a
        // different question from the one this file asks.
        let src = format!(
            "fn main() {{\n    let arr = [0.0; 8]\n    let got = {name}({call})\n    let done = 0\n}}\n"
        );

        // THE SAME ASSEMBLY `aurorac` USES: user source PLUS the prelude, then
        // check and typeck. Parsing the bare snippet is a different program from
        // the one the compiler ever sees - measured, it panicked cranelift for 119
        // rows that `aurorac run` compiles without complaint.
        let (module, pdiags) = aurora_parser::parse_str(&aurora_std::with_std(&src));
        if pdiags.iter().any(|d| d.is_error()) {
            // The generated source did not parse - not this test's business,
            // but it must not read as a pass, so it is not counted.
            continue;
        }
        checked += 1;
        let _ = aurora_check::check(&module);
        let _ = aurora_typeck::check_types(&module);
        // A NAME CODEGEN CANNOT FIND DOES NOT PRODUCE AN `Err`. It STUBS the
        // function and returns Ok, recording why in `Jit::failures()` - so
        // checking only the `Err` asks a question the compiler never answers,
        // and passes by not looking. Measured: with the defect deliberately
        // reintroduced, the `Err` form of this test stayed green while
        // `examples_lower` failed on the same tree.
        let outcome =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                || match aurora_codegen::build(&module) {
                    Ok(jit) => jit
                        .failures()
                        .iter()
                        .filter(|(_, why)| why.contains("cannot find function"))
                        .map(|(f, why)| format!("  {name}: `{f}` stubbed - {why}"))
                        .collect::<Vec<_>>(),
                    Err(e) if e.contains("cannot find function") => {
                        vec![format!("  {name}: {e}")]
                    }
                    Err(_) => Vec::new(),
                },
            ));
        match outcome {
            Ok(mut found) => unresolved.append(&mut found),
            Err(_) => panicked.push(name.to_string()),
        }
    }

    println!(
        "rows compiled: {checked}; inline rows excluded (no declared call \
         signature): {}; panics: {}",
        skipped_inline.len(),
        panicked.len()
    );
    // The exclusion may not quietly widen: every skipped row must be inline.
    for n in &skipped_inline {
        let row = aurora_abi::lookup(n).expect("skipped row must exist");
        assert_eq!(
            row.kind,
            aurora_abi::Kind::Inline,
            "`{n}` was skipped but is not an inline row"
        );
    }
    assert!(
        panicked.is_empty(),
        "the lowering PANICKED for {} row(s): {:?}",
        panicked.len(),
        panicked
    );
    assert!(
        checked > 400,
        "only {checked} rows were compiled - the corpus has stopped being \
         generated and this test is vacuous"
    );
    assert!(
        unresolved.is_empty(),
        "{} builtin row(s) are in the table and cannot be found by the lowering:\n{}\n\
         A row the compiler cannot reach is rule 11's defect: the dispatch is \
         keeping its own list of what counts, beside the table that is supposed \
         to be the only one.",
        unresolved.len(),
        unresolved.join("\n")
    );
}
