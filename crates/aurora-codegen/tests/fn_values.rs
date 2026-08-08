//! A NAMED function is a value, the same way a closure is.
//!
//! `fn(i64) -> i64` is a real parameter type and a closure passed to one runs, so
//! function values were a working feature - with a hole in it. The named half
//! did not compile:
//!
//!     fn apply(f: fn(i64) -> i64, v: i64) -> i64 { f(v) }
//!     apply(|x| x * 2, 5)   // 10
//!     apply(twice, 5)       // "unknown variable `twice` in JIT"
//!
//! and `let g = twice` failed the same way, as did `cfg::tune`. `check` accepted
//! all of them, correctly - they name something real - so the gap was the
//! backend's.
//!
//! WHY A SHIM AND NOT AN ADDRESS. A closure value is the pair
//! `[fn_ptr, env_ptr]`, and the indirect call passes the environment first and
//! every argument in a raw i64 slot. A top-level function has no environment and
//! a signature of its own declared types, so handing over its address would put
//! two different calling conventions on one call site. The shim translates - it
//! reinterprets each slot, calls the function, and returns the result as bits -
//! which is what lets the call site keep ONE indirect path and never learn which
//! kind of function it is holding.
//!
//! The f64 cases below are the ones that decide whether the marshalling is
//! right: an `f64` crossing a raw i64 slot is only correct if both ends
//! reinterpret rather than convert.

use aurora_parser::parse_str;

const SRC: &str = r#"
mod m {
    fn scale(x: f64) -> f64 { x * 1.5 }
    fn add(a: i64, b: i64) -> i64 { a + b }
}

fn twice(x: i64) -> i64 { x * 2 }

fn apply(f: fn(i64) -> i64, v: i64) -> i64 { f(v) }
fn applyf(f: fn(f64) -> f64, v: f64) -> f64 { f(v) }
fn apply2(f: fn(i64, i64) -> i64, a: i64, b: i64) -> i64 { f(a, b) }

fn named_passed_to_a_fn_param() -> i64 {
    apply(twice, 21)
}

// The half that always worked, so a change to the above cannot quietly break it.
fn closure_passed_to_a_fn_param() -> i64 {
    apply(|x| x * 2, 21)
}

fn a_modules_function_passed() -> i64 {
    apply2(m::add, 20, 22)
}

fn bound_to_a_local_then_called() -> i64 {
    let g = twice
    g(21)
}

// ONE shim per function, however many times it is named.
fn the_same_function_twice() -> i64 {
    apply(twice, 1) + apply(twice, 2)
}

fn floats_survive_the_raw_slot() -> f64 {
    applyf(m::scale, 4.0)
}

fn a_closure_over_floats_still_works() -> f64 {
    applyf(|x| x * 1.5, 4.0)
}

// A LOCAL that shadows a function name is still the local.
fn a_local_shadowing_a_function_wins() -> i64 {
    let twice = 7
    twice
}
"#;

/// Compile once per case on its own thread, matching the other codegen tests:
/// the runtime's world and clocks are per-thread, so no case can be affected by
/// the order the harness picks.
fn build() -> aurora_codegen::Jit {
    let (module, diags) = parse_str(SRC);
    assert!(
        !diags.iter().any(|d| d.is_error()),
        "parse failed: {diags:?}"
    );
    aurora_codegen::build(&module).expect("must compile natively")
}

fn call(f: &'static str) -> i64 {
    std::thread::spawn(move || build().call_i64(f, &[]).expect("run"))
        .join()
        .expect("worker panicked")
}

fn callf(f: &'static str) -> f64 {
    std::thread::spawn(move || build().call_f64(f, &[]).expect("run"))
        .join()
        .expect("worker panicked")
}

#[test]
fn a_named_function_can_be_passed_where_a_closure_can() {
    assert_eq!(
        call("named_passed_to_a_fn_param"),
        42,
        "a named function failed to compile as a value"
    );
    assert_eq!(
        call("closure_passed_to_a_fn_param"),
        42,
        "the closure half must keep working"
    );
    assert_eq!(call("a_modules_function_passed"), 42);
}

#[test]
fn a_named_function_can_be_bound_and_called() {
    assert_eq!(call("bound_to_a_local_then_called"), 42);
}

#[test]
fn one_shim_serves_every_mention_of_a_function() {
    assert_eq!(call("the_same_function_twice"), 6);
}

#[test]
fn a_float_survives_the_closure_abis_raw_slot() {
    // 4.0 * 1.5. Wrong marshalling gives a bit pattern read as a number, or a
    // truncation - both of which are very obviously not 6.0.
    assert_eq!(callf("floats_survive_the_raw_slot"), 6.0);
    assert_eq!(callf("a_closure_over_floats_still_works"), 6.0);
}

#[test]
fn a_local_shadowing_a_function_is_still_the_local() {
    assert_eq!(
        call("a_local_shadowing_a_function_wins"),
        7,
        "the shim hijacked a shadowed name"
    );
}
