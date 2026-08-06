//! `#frame e` compiles.
//!
//! The region form of a TYPE worked - `fn take(s: #frame i64)` compiled and ran.
//! The region form of an EXPRESSION did not: codegen had no arm for it at all,
//! so `let a = #frame 5` typechecked, passed the region-escape checker, and then
//! died with "unsupported expression in JIT". Two halves of one feature, and only
//! one of them existed.
//!
//! There is nothing for the backend to DO with a region - it is a compile-time
//! contract, and `aurora-check/src/regions.rs` is what enforces it. But "nothing
//! to do" has to be spelled as lowering to the inner value, not as a missing
//! match arm.

use aurora_parser::parse_str;

fn run(src: &str) -> i64 {
    let src = src.to_string();
    std::thread::spawn(move || {
        let (module, diags) = parse_str(&src);
        assert!(
            !diags.iter().any(|d| d.is_error()),
            "source failed to parse: {:?}",
            diags.iter().map(|d| &d.message).collect::<Vec<_>>()
        );
        let jit = aurora_codegen::build(&module).expect("must compile natively");
        jit.call_i64("run", &[]).expect("run")
    })
    .join()
    .expect("worker panicked")
}

#[test]
fn a_region_expression_is_its_value() {
    assert_eq!(run("fn run() -> i64 { #frame 5 }"), 5);
    assert_eq!(run("fn run() -> i64 { #level 6 }"), 6);
    assert_eq!(run("fn run() -> i64 { #perm 7 }"), 7);
}

#[test]
fn a_region_expression_binds_and_computes_like_any_other() {
    let n = run("fn run() -> i64 {
             let a = #frame 5
             let b = #perm 6
             a * 10 + b
         }");
    assert_eq!(n, 56);
}

/// The type form, which already worked - kept so the two halves cannot drift
/// apart again.
#[test]
fn a_region_typed_parameter_still_works() {
    let n = run("fn take(s: #frame i64) -> i64 { s }
         fn run() -> i64 { take(7) }");
    assert_eq!(n, 7);
}

/// A region annotation on an aggregate is still just the aggregate: every
/// binding copies, which is why there is nothing for the backend to do.
#[test]
fn a_region_annotated_struct_is_a_value_like_any_other() {
    let n = run("struct P { x: i64, y: i64 }
         fn run() -> i64 {
             let a = #frame P { x: 3, y: 4 }
             let mut b = a
             b.x = 30
             a.x * 100 + b.x
         }");
    // 3 and 30: `let b = a` copied, exactly as it does without the annotation.
    assert_eq!(n, 330, "a region annotation changed value semantics");
}
