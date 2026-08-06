//! The harness checking itself, in both directions.
//!
//! Every abort test in this repo now rests on `aborted_with`, so a harness that
//! reported success too easily would turn a whole family of tests green while
//! proving nothing - which is exactly the failure it was built to remove. So the
//! tests here do not only show that a real abort is recognised: they show that
//! each way of NOT aborting is rejected, by catching the assertion.

use std::panic::{catch_unwind, AssertUnwindSafe};

/// Run `f` and return the assertion message it panicked with, or `None` if it
/// did not panic. This is how the RED half is asserted from inside a green test.
fn rejects(f: impl FnOnce()) -> Option<String> {
    let hook = std::panic::take_hook();
    // The panics below are expected, so do not print a backtrace for each.
    std::panic::set_hook(Box::new(|_| {}));
    let out = catch_unwind(AssertUnwindSafe(f)).err();
    std::panic::set_hook(hook);
    out.map(|e| {
        e.downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    })
}

#[test]
fn a_real_fatal_is_recognised_as_an_abort() {
    aurora_fault::run("cases", "fatal")
        .aborted_with("the sky is falling")
        // and the whole diagnostic is available, not just the fragment
        .aborted_with("panic: ");
}

#[test]
fn a_body_that_returns_is_not_an_abort() {
    aurora_fault::run("cases", "returns").returned_normally();

    let why = rejects(|| {
        aurora_fault::run("cases", "returns").aborted_with("the sky is falling");
    })
    .expect("a body that returned must NOT satisfy aborted_with");
    assert!(
        why.contains("should have aborted") && why.contains("Some(0)"),
        "the rejection did not say the case exited cleanly: {why}"
    );
}

/// The trap this harness would otherwise fall into: libtest exits 101 for an
/// ordinary FAILED test, which is the same code `fatal()` uses. Without the
/// `panic: ` prefix and the caller's fragment, an unrelated broken test would
/// read as the fault under test.
#[test]
fn a_rust_panic_is_not_mistaken_for_a_runtime_abort() {
    let why = rejects(|| {
        aurora_fault::run("cases", "rust_panic").aborted_with("the sky is falling");
    })
    .expect("a Rust panic must NOT satisfy aborted_with");
    assert!(
        why.contains("without the runtime's `panic: ` prefix"),
        "the rejection did not name the reason: {why}"
    );
}

/// An abort for the WRONG reason is not this test's abort.
#[test]
fn an_abort_whose_diagnostic_does_not_match_is_rejected() {
    let why = rejects(|| {
        aurora_fault::run("cases", "fatal").aborted_with("something else entirely");
    })
    .expect("a mismatched diagnostic must be rejected");
    assert!(
        why.contains("does not mention"),
        "the rejection did not name the reason: {why}"
    );
}

/// The one that keeps a dispatcher honest: if the case never runs - a renamed
/// case, an environment that did not reach the child, a `return` before the body
/// - the child exits 0 with no marker, and that must fail rather than look like
/// "it simply did not abort".
#[test]
fn a_case_that_never_ran_is_rejected() {
    let why = rejects(|| {
        // `silent` is dispatched by a test that deliberately does nothing.
        aurora_fault::run("does_nothing", "silent").aborted_with("anything");
    })
    .expect("a case that never ran must be rejected");
    assert!(
        why.contains("never ran case"),
        "the rejection did not name the reason: {why}"
    );
}

/// And a case name with no body is loud, not a quiet pass - so renaming a case
/// breaks the test rather than silently stopping it from testing anything.
#[test]
fn an_unknown_case_name_is_loud() {
    let out = aurora_fault::run("cases", "no_such_case");
    assert_ne!(out.code, Some(0), "an unknown case exited cleanly");
    assert!(
        out.stderr.contains("no case named"),
        "an unknown case did not say so: {}",
        out.stderr
    );
}

#[test]
fn cases() {
    aurora_fault::dispatch(&[
        ("fatal", || {
            // What `aurora_runtime::fatal` does: a sentence, then exit 101.
            eprintln!("panic: the sky is falling");
            std::process::exit(101);
        }),
        ("returns", || {}),
        ("rust_panic", || panic!("an ordinary test failure")),
    ]);
}

/// A dispatcher that never runs anything, for `a_case_that_never_ran_is_rejected`.
#[test]
fn does_nothing() {}
