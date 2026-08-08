//! A module-qualified call has a TYPE, everywhere a type is read off one.
//!
//! Module flattening mangles a module's function into the SINGLE name `m::half`
//! and `env.fns` is keyed by that. A call lowers by joining every segment of its
//! path, so `m::half(3.0)` finds it - but two places that ask what a call's type
//! IS read only the last segment, found nothing, and fell back to `i64`.
//!
//! The fallback is what makes this worth a test of its own. It is not a missing
//! answer that stops the compile, it is a WRONG answer that runs:
//!
//!   * `let f = |x: f64| m::half(x)` returned 4609434218613702656 for `f(3.0)`,
//!     which is 1.5's bit pattern read as an integer.
//!   * `loop { break m::half(5.0) }` evaluated to 2, which is 2.5 truncated.
//!   * `let g = |n| m::half(n)` typed the unannotated parameter as an integer,
//!     so the argument crossed the boundary reinterpreted.
//!
//! No diagnostic, in `aurorac check` or anywhere else. The same code written
//! with an unqualified name was correct, so the difference between right and
//! wrong answers was whether the callee lived in a module.
//!
//! Every case below has its plain-name twin beside it, because the fix is to
//! join the WHOLE path and a single segment has to keep joining to itself.

use aurora_parser::parse_str;

const SRC: &str = r#"
mod m {
    fn half(x: f64) -> f64 { x * 0.5 }
}

mod outer {
    mod inner {
        fn third(x: f64) -> f64 { x / 3.0 }
    }
}

fn plain_half(x: f64) -> f64 { x * 0.5 }

// --- a closure's RETURN type is inferred from its body ------------------

fn closure_over_a_qualified_call() -> f64 {
    let f = |x: f64| m::half(x)
    f(3.0)
}

fn closure_over_a_nested_qualified_call() -> f64 {
    let f = |x: f64| outer::inner::third(x)
    f(9.0)
}

fn closure_over_a_plain_call() -> f64 {
    let f = |x: f64| plain_half(x)
    f(3.0)
}

// --- a value-bearing `loop` takes its type from the first `break` -------

fn loop_breaking_a_qualified_call() -> f64 {
    loop {
        break m::half(5.0)
    }
}

fn loop_breaking_a_plain_call() -> f64 {
    loop {
        break plain_half(5.0)
    }
}

// --- an unannotated closure PARAMETER is typed by how the body uses it --

fn closure_param_pinned_by_a_qualified_call() -> f64 {
    let g = |n| m::half(n)
    g(9.0)
}

fn closure_param_pinned_by_a_plain_call() -> f64 {
    let g = |n| plain_half(n)
    g(9.0)
}

// --- and the direct call, which never went through any of this ----------

fn called_directly() -> f64 {
    m::half(3.0)
}
"#;

/// Compile once per case on its own thread, matching the other codegen tests:
/// the runtime's world and clocks are per-thread, so no case can be affected by
/// the order the harness picks.
fn call(f: &'static str) -> f64 {
    std::thread::spawn(move || {
        let (module, diags) = parse_str(SRC);
        assert!(
            !diags.iter().any(|d| d.is_error()),
            "parse failed: {diags:?}"
        );
        let jit = aurora_codegen::build(&module).expect("must compile natively");
        jit.call_f64(f, &[]).expect("run")
    })
    .join()
    .expect("worker panicked")
}

#[test]
fn a_direct_call_into_a_module_still_answers() {
    // The control. This path joins the whole path already and always did, so a
    // failure here means the join itself broke rather than the inference.
    assert_eq!(call("called_directly"), 1.5);
}

#[test]
fn a_closure_returning_a_module_qualified_call_keeps_its_type() {
    assert_eq!(
        call("closure_over_a_qualified_call"),
        1.5,
        "returned 1.5's bit pattern as an integer when the lookup used the last \
         path segment"
    );
    assert_eq!(
        call("closure_over_a_nested_qualified_call"),
        3.0,
        "two module segments have to join as well as one"
    );
    assert_eq!(
        call("closure_over_a_plain_call"),
        1.5,
        "a single-segment path must keep joining to itself"
    );
}

#[test]
fn a_loop_breaking_a_module_qualified_call_keeps_its_type() {
    assert_eq!(
        call("loop_breaking_a_qualified_call"),
        2.5,
        "truncated 2.5 to 2 when the loop's value type fell back to i64"
    );
    assert_eq!(call("loop_breaking_a_plain_call"), 2.5);
}

#[test]
fn a_module_qualified_call_pins_an_unannotated_closure_parameter() {
    assert_eq!(
        call("closure_param_pinned_by_a_qualified_call"),
        4.5,
        "the parameter defaulted to i64, so the argument crossed reinterpreted"
    );
    assert_eq!(call("closure_param_pinned_by_a_plain_call"), 4.5);
}
