//! `@extern` may not re-declare a runtime host function (E0370).
//!
//! The hole this closes was an arbitrary WRITE from ordinary source:
//!
//! ```text
//! @extern("aurora_load_settings") fn poke(addr: i64, n: i64) -> i64
//! fn main() { poke(4096, 4) }
//! ```
//!
//! `aurora_load_settings(*mut f64, i64)` fills the buffer it is given, so this
//! wrote four `f64`s to address 4096 - SIGSEGV, exit 139, core dumped - from a
//! program with no `unsafe`, no pointer type and no region in it. The JIT is
//! handed every builtin's symbol (`register_host_symbols`), so EVERY runtime
//! function was reachable this way, which is why AUDIT item 8's claim that
//! "there are now no raw pointers in the surface language" was false.
//!
//! Both halves are tested: the refusal, AND the `@extern` uses that must keep
//! working. A pass that refuses every `@extern` would satisfy the first half
//! alone, and `@extern` is how Aurora binds libc and the two `linkonly` rows
//! that exist precisely to be bound.

use aurora_check::check;
use aurora_parser::parse_str;

fn errors(src: &str) -> Vec<String> {
    let (module, pdiags) = parse_str(src);
    assert!(
        !pdiags.iter().any(|d| d.is_error()),
        "source failed to parse: {:?}",
        pdiags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    check(&module)
        .into_iter()
        .filter(|d| d.is_error())
        .map(|d| format!("{}: {}", d.code.clone().unwrap_or_default(), d.message))
        .collect()
}

fn assert_code(src: &str, code: &str) {
    let errs = errors(src);
    assert!(
        errs.iter().any(|e| e.starts_with(code)),
        "expected {code}, got {errs:?}"
    );
}

fn assert_clean(src: &str) {
    let errs = errors(src);
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

/// The exact program that wrote to address 4096.
#[test]
fn binding_a_runtime_symbol_that_takes_a_pointer_is_refused() {
    assert_code(
        r#"
@extern("aurora_load_settings")
fn poke(addr: i64, n: i64) -> i64

fn main() {
    poke(4096, 4)
}
"#,
        "E0370",
    );
}

/// Not only the pointer-taking ones. A declaration binding ANY runtime symbol
/// picks its own signature for it, and "this one happens to be safe today" is a
/// property of the runtime function, not of the declaration.
#[test]
fn binding_a_scalar_runtime_symbol_is_refused_too() {
    assert_code(
        r#"
@extern("aurora_assert")
fn my_assert(cond: i64)

fn main() { my_assert(1) }
"#,
        "E0370",
    );
}

/// The default symbol is the function's own name, so the attribute does not
/// have to spell it for the rule to apply.
#[test]
fn a_bare_extern_named_after_a_runtime_symbol_is_refused() {
    assert_code(
        r#"
@extern
fn aurora_region_alloc(r: i64, bytes: i64) -> i64

fn main() { aurora_region_alloc(0, 8) }
"#,
        "E0370",
    );
}

/// The message must name the BUILTIN that owns the symbol, because "use the
/// builtin" is the fix and a diagnostic that does not say which one sends the
/// reader to the ABI table by hand.
#[test]
fn the_diagnostic_names_the_builtin_that_owns_the_symbol() {
    let errs = errors(
        r#"
@extern("aurora_load_settings")
fn poke(addr: i64, n: i64) -> i64

fn main() { poke(4096, 4) }
"#,
    );
    assert!(
        errs.iter().any(|e| e.contains("load_settings")),
        "the error does not name the builtin that owns the symbol: {errs:?}"
    );
}

/// THE CONTROL. An `@extern` binding a symbol the table does not own is the
/// whole point of the feature and must still compile.
#[test]
fn binding_a_foreign_symbol_is_still_allowed() {
    assert_clean(
        r#"
@extern("cos")
fn c_cos(x: f64) -> f64

fn main() { c_cos(0.0) }
"#,
    );
}

/// THE OTHER CONTROL. `linkonly` rows exist so that an `@extern` declaration
/// CAN bind them - they are the runtime's deliberate FFI surface - so the rule
/// must let them through. `aurora_ffi_dot` is one.
#[test]
fn a_linkonly_runtime_symbol_is_still_bindable() {
    assert_clean(
        r#"
@extern("aurora_ffi_dot")
fn dot(a: [f64; 3], b: [f64; 3], n: i64) -> f64

fn main() {
    let x = [1.0, 2.0, 3.0]
    let y = [1.0, 0.0, 0.0]
    println(dot(x, y, 3))
}
"#,
    );
}

/// A function with a BODY named after a runtime symbol is an ordinary function,
/// not an import, and binds nothing.
#[test]
fn an_ordinary_function_is_not_an_extern_declaration() {
    assert_clean(
        r#"
fn aurora_assert(cond: i64) -> i64 { cond }

fn main() { println(aurora_assert(1)) }
"#,
    );
}
