//! `T::N` - an associated const is an impl item like any other.
//!
//! `impl P { const N: i64 = 41 }` parsed, checked clean, and then died in the
//! backend as "unsupported path expression in JIT" when `P::N` was read. The
//! impl loop only ever matched `AssocKind::Fn`, so the const was dropped on the
//! floor - the same shape the associated FUNCTION had, and found by probing it
//! straight afterwards.
//!
//! IT NEEDED NO TABLE OF ITS OWN AND NO NEW LOWERING, which is the part worth
//! recording. `consts` is keyed by the MANGLED name, and the path arm that reads
//! a const already asks it for `p.joined()`; registering the item under `T::N`
//! is the whole fix. Every way of writing the path arrives at that name: `P::N`
//! at top level, `Q::N` inside Q's own module (which the flattener rewrites to
//! the single segment `m::Q`), and `m::Q::N` from outside.
//!
//! The unannotated case is here because leaving it out would not have failed
//! loudly: a const with no type annotation would simply have had no entry, and
//! the checker would have reported `P::NAMED` as a name that is not there.

use aurora_parser::parse_str;

const SRC: &str = r#"
struct P { x: i64 }

impl P {
    const N: i64 = 41
    const RATE: f64 = 1.5
    const NAMED = 7
    fn scaled() -> f64 { P::RATE * 2.0 }
}

enum E { A, B }

impl E {
    const LIMIT: i64 = 9
}

mod m {
    struct Q { y: i64 }
    impl Q {
        const DEPTH: i64 = 3
    }
    fn inside() -> i64 { Q::DEPTH * 10 }
}

fn annotated() -> i64 {
    P::N + 1
}

fn unannotated() -> i64 {
    P::NAMED
}

// Read from inside the impl that declares it.
fn from_inside_the_impl() -> f64 {
    P::scaled()
}

fn a_float_const() -> f64 {
    P::RATE
}

fn on_an_enum() -> i64 {
    E::LIMIT
}

fn from_inside_its_own_module() -> i64 {
    m::inside()
}

fn from_outside_the_module() -> i64 {
    m::Q::DEPTH
}
"#;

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
fn an_associated_const_can_be_read() {
    assert_eq!(
        call("annotated"),
        42,
        "`P::N` was never registered, so the backend could not lower it"
    );
    assert_eq!(callf("a_float_const"), 1.5);
}

#[test]
fn an_unannotated_associated_const_works_too() {
    assert_eq!(call("unannotated"), 7);
}

#[test]
fn an_associated_const_is_readable_from_its_own_impl() {
    assert_eq!(callf("from_inside_the_impl"), 3.0);
}

#[test]
fn an_associated_const_works_on_an_enum() {
    assert_eq!(call("on_an_enum"), 9);
}

#[test]
fn every_way_of_naming_the_type_reaches_it() {
    assert_eq!(call("from_inside_its_own_module"), 30);
    assert_eq!(call("from_outside_the_module"), 3);
}
