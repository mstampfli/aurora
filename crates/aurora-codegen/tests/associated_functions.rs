//! `T::f(..)` - an associated function is an impl item like any other.
//!
//! The declaration loop skipped every impl item whose first parameter was not
//! `self`, so an associated function was never declared and never compiled. The
//! call then failed in the BACKEND with "cannot find function `P::make` (not a
//! user fn, local binding, or builtin)" for a program `check` had accepted -
//! which is the shape this compiler keeps having to close: one half of it knows
//! about a thing and the other does not.
//!
//! A method and an associated function are the same item with one fewer
//! parameter, so they are declared the same way, under the same `{recv}#{name}`
//! key. What differs is which TABLE they land in, and that decides how each may
//! be called: `x.f()` reaches a method, `T::f()` reaches an associated function,
//! and neither may answer the other's form.
//!
//! THE RECEIVER KEY LINES UP BY ITSELF, which is the part worth stating. It is
//! whatever the impl's self type is called after flattening, and every way of
//! writing the call arrives at exactly that: `P::make` at top level; `Q::make`
//! inside Q's own module, which the flattener rewrites to the single segment
//! `m::Q`; and `m::Q::make` from outside, which joins to the same name.

use aurora_parser::parse_str;

const SRC: &str = r#"
struct P { x: i64 }

impl P {
    fn make(v: i64) -> P { P { x: v } }
    fn zero() -> i64 { 0 }
    fn get(&self) -> i64 { self.x }
}

enum E { A, B }

impl E {
    fn first() -> E { E::A }
}

fn tag(e: E) -> i64 {
    match e {
        E::A => 10,
        E::B => 20,
    }
}

mod m {
    struct Q { y: i64 }
    impl Q {
        fn make(v: i64) -> Q { Q { y: v * 2 } }
    }
    fn inside() -> i64 {
        let q = Q::make(4)
        q.y
    }
}

// An AGGREGATE return, which travels by an sret pointer - the associated
// function goes down the ordinary function path, so it gets that for free.
fn returns_a_struct() -> i64 {
    P::make(5).x
}

fn takes_no_arguments() -> i64 {
    P::zero()
}

// The method half must keep working, and on the same type.
fn a_method_still_works() -> i64 {
    P::make(9).get()
}

fn on_an_enum() -> i64 {
    tag(E::first())
}

fn from_inside_its_own_module() -> i64 {
    m::inside()
}

fn from_outside_the_module() -> i64 {
    m::Q::make(3).y
}
"#;

fn call(f: &'static str) -> i64 {
    std::thread::spawn(move || {
        let (module, diags) = parse_str(SRC);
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
fn an_associated_function_can_be_called() {
    assert_eq!(
        call("returns_a_struct"),
        5,
        "`P::make` was never declared, so the backend could not find it"
    );
    assert_eq!(call("takes_no_arguments"), 0);
}

#[test]
fn a_method_on_the_same_type_still_works() {
    assert_eq!(call("a_method_still_works"), 9);
}

#[test]
fn an_associated_function_works_on_an_enum() {
    assert_eq!(call("on_an_enum"), 10);
}

#[test]
fn every_way_of_naming_the_receiver_reaches_it() {
    // Inside the module the flattener rewrites `Q` to the single segment `m::Q`;
    // from outside, `m::Q::make` joins to the same name. Both must find the one
    // key the impl registered.
    assert_eq!(call("from_inside_its_own_module"), 8);
    assert_eq!(call("from_outside_the_module"), 6);
}
