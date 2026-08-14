//! A generic's type argument may arrive in a VARIABLE, and monomorphization has
//! to look it up.
//!
//! `resolve_fn_call` inferred a generic's type argument with
//! `guess_type(&arg.value, gen, &HashMap::new())` - an empty variable map - while
//! its only caller was holding a populated one and handing it to
//! `infer_struct_args` twelve lines below. `guess_type` resolves a bare
//! identifier by looking it up in that map, so with an empty one every identifier
//! argument answered `None`, the `?` bailed, the call kept its generic spelling
//! and codegen could not find it.
//!
//! `rewrite_block` had the matching hole from the other side: it walked
//! `Stmt::Let`, rewrote the initialiser and threw the binding away, so the map it
//! threaded through a body only ever held PARAMETERS. Either hole alone is enough
//! to fail, which is why both cases appear here.
//!
//! Measured on a 23-line probe before the fix - one file, compiled once, the
//! three cases differing only in where the argument's value comes from:
//!
//!     - from_let:   cannot find function `held`
//!     - from_param: cannot find function `held`
//!
//! with `from_literal` absent from the list. That is the same shape
//! `generic_over_array.rs` records: `held([1, 2, 3])` failed while `held(7)`
//! resolved. Each pass that walks values forgets a different way of naming one.
//!
//! This is rule 16 one command over - `aurorac check` passed a tree that
//! `aurorac build` refused - and it is why a check-clean run is not evidence a
//! carrier conversion works.

use aurora_parser::parse_str;

/// Every case reads back THROUGH the generic rather than reporting that it
/// compiled, so a specialization that resolved to the wrong type shows up as a
/// wrong number instead of passing.
const SRC: &str = r#"
struct Box<T> { v: T }

fn boxed<T>(v: T) -> Box<T> { Box { v: v } }

// THE CONTROL: a literal argument. This is the only form that ever worked, and
// it must go on working - if it breaks, the fix widened rather than filled.
fn from_literal() -> i64 {
    let b = boxed(11)
    b.v
}

fn through_param(x: i64) -> i64 {
    let b = boxed(x)
    b.v
}

fn from_param() -> i64 {
    through_param(22)
}

fn from_let() -> i64 {
    let x = 33
    let b = boxed(x)
    b.v
}

// AN ARRAY PARAM HAS A TYPE TOO, and `param_types` records it through a separate
// branch from the bare-path one - so the array spelling has to survive being
// looked up, not just being recorded.
fn through_array_param(x: [i64; 3]) -> i64 {
    let b = boxed(x)
    b.v[1]
}

fn from_array_param() -> i64 {
    through_array_param([1, 44, 3])
}

fn from_array_let() -> i64 {
    let x = [1, 2, 55]
    let b = boxed(x)
    b.v[2]
}

// AN OUTER BINDING IS VISIBLE INSIDE A NESTED BLOCK. A per-block map that did not
// inherit its enclosing scope would answer nothing here.
fn from_enclosing_scope() -> i64 {
    let x = 66
    if true {
        let b = boxed(x)
        b.v
    } else {
        0
    }
}

// A `for` BINDS A NAME TOO. `ExprKind::For` hands its body the ENCLOSING map and
// never records what the loop variable is, which is the same hole as `let` in a
// third spelling.
fn from_for_range() -> i64 {
    for x in 0..1 {
        let b = boxed(x)
        return b.v + 88
    }
    0
}

// AN ARRAY OF ARRAYS YIELDS AN ARRAY. `iter_elem_type` splits `arr$N$ELEM` at the
// FIRST dollar after the count, so iterating `arr$1$arr$2$i64` must name the
// element `arr$2$i64` and not `arr` or `2`. A wrong split here would specialize
// the generic over a type that is not the row.
fn from_nested_array_for() -> i64 {
    for row in [[11, 22]] {
        let b = boxed(row)
        return b.v[1]
    }
    0
}

// A CALL HAS THE TYPE ITS CALLEE RETURNS. `forwarded_values` groups a Call with
// the leaves and forwards nothing, so this answered nothing - and answering
// nothing was RIGHT rather than merely incomplete, because forwarding the
// ARGUMENTS would name the argument's type as the result's. That is correct
// exactly when they coincide and silently wrong otherwise, which is why
// `takes_i64_returns_f64` is here: its parameter and its result differ, so a fix
// that reached through to the argument would specialize over the wrong type and
// this case would catch it.
fn plain_i64() -> i64 {
    111
}

fn takes_i64_returns_f64(n: i64) -> f64 {
    (n as f64) + 0.5
}

fn from_call_directly() -> i64 {
    let b = boxed(plain_i64())
    b.v
}

fn from_let_bound_to_a_call() -> i64 {
    let x = plain_i64()
    let b = boxed(x)
    b.v
}

// A SUM OF TWO CALLS, which is the shape that survived in the real tree:
// `held(boss::body_half(k) + boss::body_radius(k))`.
fn from_a_sum_of_calls() -> i64 {
    let b = boxed(takes_i64_returns_f64(1) + takes_i64_returns_f64(2))
    (b.v * 10.0) as i64
}

// A CLOSURE'S PARAMETERS ARE PARAMETERS, and `ExprKind::Closure` passed its body
// the enclosing map without ever consulting them - the fourth spelling of the
// same hole, and the one where the machinery to name them already existed.
fn from_closure() -> i64 {
    let f = |x: i64| boxed(x).v
    f(99)
}

// TWO BINDINGS OF DIFFERENT TYPES ARE TWO SPECIALIZATIONS. Recording that a
// binding HAS a type is not enough; recording the wrong one would make these
// share storage, and the sum would not be 8.
fn two_types() -> i64 {
    let a = 7
    let f = 1.5
    let b = boxed(a)
    let c = boxed(f)
    b.v + (c.v as i64)
}
"#;

fn call_in(src: &'static str, f: &'static str) -> i64 {
    std::thread::spawn(move || {
        let (module, diags) = parse_str(src);
        assert!(
            !diags.iter().any(|d| d.is_error()),
            "parse failed: {diags:?}"
        );
        let jit = aurora_codegen::build(&module).expect("must compile natively");
        jit.call_i64(f, &[]).expect("run")
    })
    .join()
    .expect("worker panicked")
}

#[test]
fn a_literal_argument_still_resolves() {
    assert_eq!(
        call_in(SRC, "from_literal"),
        11,
        "the control broke: the fix widened instead of filling"
    );
}

#[test]
fn a_parameter_can_be_a_generics_type_argument() {
    assert_eq!(
        call_in(SRC, "from_param"),
        22,
        "`resolve_fn_call` still infers from an empty map"
    );
}

#[test]
fn a_let_binding_can_be_a_generics_type_argument() {
    assert_eq!(
        call_in(SRC, "from_let"),
        33,
        "`rewrite_block` still discards what a `let` binds"
    );
}

#[test]
fn an_array_binding_can_be_a_generics_type_argument() {
    assert_eq!(
        call_in(SRC, "from_array_param"),
        44,
        "an array PARAM was recorded but not looked up"
    );
    assert_eq!(
        call_in(SRC, "from_array_let"),
        55,
        "an array LET was not recorded at all"
    );
}

#[test]
fn a_binding_from_an_enclosing_scope_is_visible() {
    assert_eq!(
        call_in(SRC, "from_enclosing_scope"),
        66,
        "a nested block did not inherit its enclosing scope"
    );
}

#[test]
fn a_for_binding_can_be_a_generics_type_argument() {
    assert_eq!(
        call_in(SRC, "from_for_range"),
        88,
        "`ExprKind::For` still discards what the loop binds"
    );
}

#[test]
fn iterating_an_array_of_arrays_names_the_row() {
    assert_eq!(
        call_in(SRC, "from_nested_array_for"),
        22,
        "`arr$N$ELEM` was split at the wrong dollar, so the row was not the element"
    );
}

#[test]
fn a_call_can_be_a_generics_type_argument() {
    assert_eq!(
        call_in(SRC, "from_call_directly"),
        111,
        "a Call still names nothing, so `boxed(f())` stayed generic"
    );
    assert_eq!(
        call_in(SRC, "from_let_bound_to_a_call"),
        111,
        "a `let` bound to a call could not be named"
    );
}

#[test]
fn a_sum_of_calls_names_the_return_type_not_the_argument_type() {
    // 1.5 + 2.5 = 4.0, times ten. If the inference reached through to the
    // ARGUMENTS it would specialize over i64 and this could not produce 40.
    assert_eq!(
        call_in(SRC, "from_a_sum_of_calls"),
        40,
        "the generic was specialized over the argument type rather than the return type"
    );
}

#[test]
fn a_closure_parameter_can_be_a_generics_type_argument() {
    assert_eq!(
        call_in(SRC, "from_closure"),
        99,
        "`ExprKind::Closure` still ignores its own parameters"
    );
}

#[test]
fn two_bindings_of_different_types_are_two_specializations() {
    assert_eq!(
        call_in(SRC, "two_types"),
        8,
        "`i64` and `f64` bindings shared a specialization"
    );
}
