//! A wrong-arity call to a builtin must not abort the COMPILER.
//!
//! # What was wrong
//!
//! `special` rows index `args[N]` in their own bespoke lowering, and there was
//! no arity check in front of any of them. One generated zero-argument call per
//! Aurora-visible builtin made `aurorac` itself die with
//!
//! ```text
//! panicked at crates/aurora-codegen/src/lib.rs:<line>: index out of bounds
//! ```
//!
//! while `aurorac check` printed "ok: checked 1 item(s), no errors" for the same
//! file - which breaks the invariant `ARCHITECTURE.md` states, that `check`
//! compiles the same program `run` and `build` do.
//!
//! The survey that found it counted 34 sites. MEASURED here, by generating the
//! corpus off the table rather than reading the summary, it was **94 index
//! panics** across the two sweeps (77 programs with no arguments, 84 with one).
//! That gap is the reason this is a test and not a note: a number nothing
//! re-derives goes stale silently.
//!
//! # What is asserted, and what is only RATCHETED
//!
//! Two different things, kept apart on purpose rather than folded into one green
//! tick:
//!
//! * **HARD, and the defect itself**: zero `index out of bounds` panics. Every
//!   argument read in the builtin dispatch goes through `arg_at`, which answers
//!   a diagnostic instead of indexing, so no row can abort the compiler that way
//!   whatever is in front of it. 94 -> 0.
//! * **RATCHETED**: a wrong-arity call to a `special` row can still trip
//!   cranelift's own assertions further down (`Aliasing v3 to v2 would change
//!   its type i64 to f64`, a signature mismatch), because the bespoke lowering
//!   builds an argument vector that no longer matches the declared signature.
//!   The single arity guard in `tr_call` reads the arity OFF THE TABLE and
//!   closes these the day `Builtin::arity` answers for `special` rows - which is
//!   typeck's table sweep, not this file's. Until then the count may only
//!   SHRINK, in the shape of `documentation_debt_only_shrinks`, so the residue
//!   is visible and bounded instead of forgotten.
//!
//! The corpus is generated FROM the ABI table, so a builtin added tomorrow is
//! covered the day its row lands. It states the rule in the spec's vocabulary -
//! "a wrong-arity call is a diagnostic, not a compiler abort" - and never asks
//! the dispatch what it thinks its own arity is, which is the shape that let
//! this sit: every existing test calls each builtin CORRECTLY, so the unguarded
//! index was on a path no test took.

use std::panic::{self, AssertUnwindSafe};

/// Panics still reachable through cranelift's own assertions on a wrong-arity
/// call to a `special` row, measured with the arity guard and `arg_at` in place.
/// These may only go DOWN.
const RESIDUE_NO_ARGS: usize = 40;
const RESIDUE_ONE_ARG: usize = 74;

/// Compile `src` and report how it ended.
enum Outcome {
    /// Codegen produced a value or a proper `Err(String)` - either is fine, the
    /// point is that the compiler survived and said something.
    Answered,
    /// The compiler panicked. `oob` if it was an out-of-bounds index, which is
    /// the defect this file exists for.
    Panicked { msg: String, oob: bool },
    /// The generated source did not parse. Not this test's business.
    Unparsed,
}

fn compile(src: &str) -> Outcome {
    let (module, pdiags) = aurora_parser::parse_str(src);
    if pdiags.iter().any(|d| d.is_error()) {
        return Outcome::Unparsed;
    }
    // The panic HOOK is deliberately left alone. Silencing it would also silence
    // this test's own assertion message - and the sweeps below run concurrently,
    // so a take_hook/set_hook pair in each races on a PROCESS-WIDE slot and
    // loses whichever message mattered. Measured: both sweeps failed and neither
    // printed why, which is the "a check that cannot say why" shape. The noise
    // only appears when this is RED, which is exactly when it is wanted.
    let r = panic::catch_unwind(AssertUnwindSafe(|| {
        let _ = aurora_codegen::build(&module);
    }));
    match r {
        Ok(()) => Outcome::Answered,
        Err(e) => {
            let msg = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_string()))
                .unwrap_or_else(|| "<non-string panic>".to_string());
            let oob = msg.contains("index out of bounds");
            Outcome::Panicked { msg, oob }
        }
    }
}

/// `(out-of-bounds panics, other panics, programs compiled)` over the whole
/// table, calling every builtin with `argc` zeroes.
fn sweep(argc: usize) -> (Vec<(String, String)>, Vec<String>, usize) {
    let mut oob = Vec::new();
    let mut other = Vec::new();
    let mut checked = 0;
    let call = vec!["0"; argc].join(", ");
    for name in aurora_abi::builtin_names() {
        let src = format!("fn main() {{ {name}({call}) }}\n");
        match compile(&src) {
            Outcome::Answered => checked += 1,
            Outcome::Unparsed => {}
            Outcome::Panicked { msg, oob: is_oob } => {
                checked += 1;
                if is_oob {
                    oob.push(((*name).to_string(), msg));
                } else {
                    other.push((*name).to_string());
                }
            }
        }
    }
    (oob, other, checked)
}

fn assert_no_oob(argc: usize, oob: &[(String, String)], checked: usize) {
    // A corpus that generated nothing would pass by not looking.
    assert!(
        checked > 400,
        "only {checked} builtins were compiled with {argc} argument(s) - the corpus \
         is not being generated"
    );
    assert!(
        oob.is_empty(),
        "{} builtin(s) abort the compiler with an out-of-bounds index when called with \
         {argc} argument(s) (it was 94 across both sweeps before `arg_at`):\n{}",
        oob.len(),
        oob.iter()
            .map(|(n, m)| format!("  {n}: {m}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
}

fn assert_residue_only_shrinks(argc: usize, other: &[String], budget: usize) {
    assert!(
        other.len() <= budget,
        "{} builtin(s) abort the compiler on a {argc}-argument call, up from {budget}. \
         A bespoke lowering has been added with no arity guard in front of it:\n  {}",
        other.len(),
        other.join(", ")
    );
    assert_eq!(
        other.len(),
        budget,
        "only {} builtin(s) abort the compiler on a {argc}-argument call now, down from \
         {budget} - lower the constant in this file so the debt cannot grow back",
        other.len()
    );
}

/// Zero is the argument count every row disagrees with, so one generated program
/// per row covers the whole table without knowing any row's real arity.
#[test]
fn no_builtin_aborts_the_compiler_with_an_index_when_called_with_no_arguments() {
    let (oob, other, checked) = sweep(0);
    assert_no_oob(0, &oob, checked);
    assert_residue_only_shrinks(0, &other, RESIDUE_NO_ARGS);
}

/// One argument, for the rows whose unguarded index was `args[1]` or `args[2]`
/// rather than `args[0]`. A zero-argument sweep alone would leave those
/// untested, and "the first index is guarded" is not the rule.
#[test]
fn no_builtin_aborts_the_compiler_with_an_index_when_called_with_one_argument() {
    let (oob, other, checked) = sweep(1);
    assert_no_oob(1, &oob, checked);
    assert_residue_only_shrinks(1, &other, RESIDUE_ONE_ARG);
}

/// The arity guard itself, on a row the table CAN describe today: a `scalar` or
/// `text` builtin called with the wrong number of arguments is a diagnostic that
/// names the builtin, not a fall-through into "cannot find function".
#[test]
fn a_wrong_arity_call_to_a_described_builtin_names_the_builtin() {
    let (module, pdiags) = aurora_parser::parse_str("fn main() { assert(1, 2, 3) }\n");
    assert!(!pdiags.iter().any(|d| d.is_error()));
    // A function that fails to lower is recorded in the Jit's failure map with
    // its reason rather than failing the whole build - that is how `aurorac`
    // reports several bad functions in one run - so the diagnostic is read from
    // there, not from `build`'s own `Err`.
    let jit = aurora_codegen::build(&module).expect("the module itself still builds");
    let err = jit
        .compile_error("main")
        .expect("a three-argument `assert` must not lower");
    assert!(
        err.contains("assert") && err.contains("argument"),
        "the diagnostic does not name the builtin and its arity: {err}"
    );
}

/// THE CONTROL. None of the above may pass because `build` stopped compiling
/// anything: a correctly-called builtin still lowers.
#[test]
fn a_correctly_called_builtin_still_compiles() {
    let (module, pdiags) = aurora_parser::parse_str("fn main() { println(1) }\n");
    assert!(!pdiags.iter().any(|d| d.is_error()));
    aurora_codegen::build(&module).expect("a correct program must still compile");
}

/// THE OTHER CONTROL, for the guard: a USER function may own a builtin's name,
/// and refusing it against the BUILTIN's arity would be a new bug in place of
/// the old one.
#[test]
fn a_user_function_may_shadow_a_builtin_name_with_its_own_arity() {
    let (module, pdiags) = aurora_parser::parse_str(
        "fn assert(a: i64, b: i64) -> i64 { a + b }\nfn main() { println(assert(1, 2)) }\n",
    );
    assert!(!pdiags.iter().any(|d| d.is_error()));
    aurora_codegen::build(&module)
        .expect("a user function that shadows a builtin name must still compile");
}
