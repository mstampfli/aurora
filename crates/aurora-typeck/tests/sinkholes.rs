//! The positions where the checker used to answer `Ty::Error` or a fresh
//! inference variable, both of which unify with ANYTHING.
//!
//! Every RED test below is a program `aurorac check` reported "no errors" for.
//! What happened next was one of: SIGSEGV (exit 139), a cranelift verifier
//! error, an abort naming a heap address as a resource handle, or - worst -
//! nothing at all, the program running to completion and printing a raw pointer
//! as an integer.
//!
//! The CONTROL half exists because widening a checker is how it starts refusing
//! CORRECT programs, and this survey found one already: `fn get(b: Box<i64>) ->
//! i64 { b.v }` was rejected with "expected `i64`, found `T`". A pass that
//! refuses everything would satisfy every RED test here.

use aurora_parser::parse_str;
use aurora_typeck::check_types;

fn errors(src: &str) -> Vec<String> {
    let (module, pdiags) = parse_str(src);
    assert!(
        !pdiags.iter().any(|d| d.is_error()),
        "parse error in test source: {:?}",
        pdiags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    check_types(&module)
        .iter()
        .filter(|d| d.is_error())
        .map(|d| format!("{} {}", d.code.clone().unwrap_or_default(), d.message))
        .collect()
}

fn has(errs: &[String], code: &str) -> bool {
    errs.iter().any(|e| e.starts_with(code))
}

const P: &str = "struct P { x: i64 }\nfn takes(p: P) -> i64 { p.x }\n";

// ---------------------------------------------------------------------------
// METHOD CALLS
// ---------------------------------------------------------------------------

/// A method call's return type was ALWAYS `Ty::Error`, so every value derived
/// from a method was unchecked. `takes_str(p.get())` on an `-> i64` method:
/// check "no errors", run Segmentation fault, exit 139.
#[test]
fn a_method_call_has_its_declared_return_type() {
    let errs = errors(
        "struct P { x: i64 }\nimpl P { fn get(self) -> i64 { self.x } }\n\
         fn takes_str(s: str) -> i64 { 0 }\n\
         fn main() { let p = P { x: 1 } \n let n = takes_str(p.get()) }",
    );
    assert!(has(&errs, "E0300"), "got: {errs:?}");
}

/// A method that does not exist checked clean and then `run` refused the
/// program with "method `P::no_such_method` not compiled" - so `check` was not
/// compiling the same program `run` does.
#[test]
fn a_method_that_does_not_exist_is_refused() {
    let errs = errors(
        "struct P { x: i64 }\nimpl P { fn get(self) -> i64 { self.x } }\n\
         fn main() { let p = P { x: 1 } \n let n = p.no_such_method() }",
    );
    assert!(has(&errs, "E0327"), "got: {errs:?}");
}

#[test]
fn a_method_call_checks_its_arguments() {
    let errs = errors(
        "struct P { x: i64 }\nimpl P { fn add(self, n: i64) -> i64 { self.x + n } }\n\
         fn main() { let p = P { x: 1 } \n let n = p.add(\"two\") }",
    );
    assert!(has(&errs, "E0300"), "argument type: {errs:?}");

    let errs = errors(
        "struct P { x: i64 }\nimpl P { fn add(self, n: i64) -> i64 { self.x + n } }\n\
         fn main() { let p = P { x: 1 } \n let n = p.add(1, 2) }",
    );
    assert!(has(&errs, "E0312"), "argument count: {errs:?}");
}

/// The line the old behaviour defended, and it must hold: a receiver the
/// checker has no picture of is left ALONE. `v.scale(2.0)` on an engine type is
/// not a missing method.
#[test]
fn a_method_on_an_unmodelled_receiver_is_left_alone() {
    let errs = errors("fn f(v: Vec3) -> i64 { v.scale(2.0) \n 0 }");
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");

    let errs = errors("fn f(t: Transform) -> i64 { t.translate(1.0, 2.0, 3.0) \n 0 }");
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");
}

/// A method on a GENERIC receiver instantiates: `Box<i64>::get` returns `i64`.
#[test]
fn a_generic_method_instantiates_from_the_receiver() {
    let errs = errors(
        "struct Box<T> { v: T }\nimpl<T> Box<T> { fn get(self) -> T { self.v } }\n\
         fn want_i64(n: i64) -> i64 { n }\n\
         fn f(b: Box<i64>) -> i64 { want_i64(b.get()) }",
    );
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");

    let errs = errors(
        "struct Box<T> { v: T }\nimpl<T> Box<T> { fn get(self) -> T { self.v } }\n\
         fn want_str(s: str) -> i64 { 0 }\n\
         fn f(b: Box<i64>) -> i64 { want_str(b.get()) }",
    );
    assert!(
        has(&errs, "E0300"),
        "an i64 must not pass as a str: {errs:?}"
    );
}

// ---------------------------------------------------------------------------
// INDEXING
// ---------------------------------------------------------------------------

/// `takes(a[0])` where `a = [1,2,3]` and `takes` wants a struct: check "no
/// errors", run SIGSEGV exit 139.
#[test]
fn an_index_has_the_arrays_element_type() {
    let errs = errors(&format!(
        "{P}fn main() {{ let a = [1, 2, 3] \n let n = takes(a[0]) }}"
    ));
    assert!(has(&errs, "E0300"), "got: {errs:?}");

    let errs = errors("fn main() { let a = [1, 2, 3] \n let s: str = a[0] }");
    assert!(has(&errs, "E0300"), "element type vs annotation: {errs:?}");
}

/// `a["two"]` was accepted, ran, and panicked with "array index
/// 140025387292760 out of bounds" - the string POINTER used as a subscript.
#[test]
fn a_non_integer_subscript_is_refused() {
    let errs = errors("fn main() { let a = [1, 2, 3] \n let n = a[\"two\"] }");
    assert!(has(&errs, "E0324"), "got: {errs:?}");
}

/// `n[0]` on an `i64` checked green and the JIT refused it with "indexing a
/// non-array in JIT" - no line, no column.
#[test]
fn indexing_a_non_array_is_refused() {
    let errs = errors("fn main() { let n = 5 \n let x = n[0] }");
    assert!(has(&errs, "E0324"), "got: {errs:?}");
}

#[test]
fn indexing_an_array_correctly_is_accepted() {
    let errs = errors("fn f(a: [i64; 3], i: i64) -> i64 { a[i] }");
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");
}

// ---------------------------------------------------------------------------
// `for` AND RANGES
// ---------------------------------------------------------------------------

/// `for v in [1,2,3] { takes(v) }` where `takes` wants a struct: check "no
/// errors", run SIGSEGV exit 139.
#[test]
fn a_for_binding_has_the_element_type() {
    let errs = errors(&format!(
        "{P}fn main() {{ for v in [1, 2, 3] {{ let n = takes(v) }} }}"
    ));
    assert!(has(&errs, "E0300"), "got: {errs:?}");
}

/// `for i in 0..3 { takes(i) }`: check "no errors", run SIGSEGV exit 139.
/// `ExprKind::Range` answered `Ty::Error` outright.
#[test]
fn a_range_binding_has_the_bound_type() {
    let errs = errors(&format!(
        "{P}fn main() {{ for i in 0..3 {{ let n = takes(i) }} }}"
    ));
    assert!(has(&errs, "E0300"), "got: {errs:?}");
}

#[test]
fn a_correct_loop_is_accepted() {
    let errs = errors("fn main() { let mut s = 0 \n for i in 0..3 { s = s + i } \n println(s) }");
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");

    let errs =
        errors("fn f(a: [i64; 3]) -> i64 { let mut s = 0 \n for v in a { s = s + v } \n s }");
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");
}

// ---------------------------------------------------------------------------
// TUPLE FIELDS AND `?`
// ---------------------------------------------------------------------------

/// `let t = (1, "two"); takes(t.0)`: check "no errors", run SIGSEGV exit 139.
/// The tuple-index arm answered `Ty::Error` even when the base was a known
/// `Ty::Tuple`.
#[test]
fn a_tuple_field_has_its_element_type() {
    let errs = errors(&format!(
        "{P}fn main() {{ let t = (1, \"two\") \n let n = takes(t.0) }}"
    ));
    assert!(has(&errs, "E0300"), "got: {errs:?}");

    let ok = errors("fn f(t: (i64, str)) -> str { t.1 }");
    assert!(ok.is_empty(), "a correct tuple read: {ok:?}");
}

/// `p.9` on a two-field value checked green and the JIT said "invalid field
/// access in JIT".
#[test]
fn a_tuple_index_out_of_range_is_refused() {
    let errs = errors("fn f(t: (i64, str)) -> i64 { t.9 }");
    assert!(has(&errs, "E0325"), "got: {errs:?}");
}

// ---------------------------------------------------------------------------
// `as`
// ---------------------------------------------------------------------------

/// `p as i64` on a struct: check green, run, print 140621853800544 - a heap
/// ADDRESS handed to the program as an integer, from source containing no
/// `unsafe` and no pointer.
#[test]
fn casting_an_aggregate_to_an_integer_is_refused() {
    let errs = errors("struct P { x: i64 }\nfn main() { let p = P { x: 1 } \n let n = p as i64 }");
    assert!(has(&errs, "E0326"), "got: {errs:?}");
}

/// `takes(n as P)` with `n = 12345`: check "no errors", run SIGSEGV exit 139.
#[test]
fn casting_an_integer_to_an_aggregate_is_refused() {
    let errs = errors(&format!(
        "{P}fn main() {{ let n = 12345 \n let x = takes(n as P) }}"
    ));
    assert!(has(&errs, "E0326"), "got: {errs:?}");
}

/// Scalar casts are the whole point of `as` and must all still work - including
/// `(n as f64) / 2.0`, which examples/generic_enum.aur is written with.
#[test]
fn scalar_casts_are_accepted() {
    for src in [
        "fn f(n: i64) -> f64 { n as f64 }",
        "fn f(x: f64) -> i64 { x as i64 }",
        "fn f(n: i64) -> f32 { n as f32 }",
        "fn f(b: bool) -> i64 { b as i64 }",
        "fn f(c: char) -> i64 { c as i64 }",
        "fn f(n: i64) -> f64 { (n as f64) / 2.0 }",
    ] {
        let errs = errors(src);
        assert!(errs.is_empty(), "`{src}` was refused: {errs:?}");
    }
}

// ---------------------------------------------------------------------------
// ARITHMETIC WIDTH
// ---------------------------------------------------------------------------

/// One missing unification caused THREE defects, and this pins all three.
///
/// With `a: f32, b: f64`: `takes_f32(a + b)` checked clean and then failed the
/// codegen verifier (codegen had built an f64); `takes_f64(a + b)` - a CORRECT
/// program - was refused; and writing either as `b + a` SWAPPED the verdicts,
/// because `arith` returned whichever operand happened to be concrete.
#[test]
fn mixed_width_arithmetic_is_refused_in_both_orders() {
    let both = |expr: &str| {
        errors(&format!(
            "fn takes_f32(v: f32) -> i64 {{ 0 }}\n\
             fn f(a: f32, b: f64) -> i64 {{ takes_f32({expr}) }}"
        ))
    };
    assert!(has(&both("a + b"), "E0300"), "f32 + f64");
    assert!(
        has(&both("b + a"), "E0300"),
        "f64 + f32 - the ORDER must not matter"
    );

    let ints = |expr: &str| {
        errors(&format!(
            "fn f(a: i32, b: i64) -> i64 {{ let c = {expr} \n 0 }}"
        ))
    };
    assert!(has(&ints("a + b"), "E0300"), "i32 + i64");
    assert!(
        has(&ints("b + a"), "E0300"),
        "i64 + i32 - the ORDER must not matter"
    );
}

/// A literal must still adapt to a concrete operand, in both positions - this
/// is what stops the fix from becoming a blanket refusal of all arithmetic.
#[test]
fn a_literal_still_adapts_to_its_operand() {
    for src in [
        "fn f(a: f32) -> f32 { a + 1.0 }",
        "fn f(a: f32) -> f32 { 1.0 + a }",
        "fn f(a: i32) -> i32 { a + 1 }",
        "fn f(a: i32) -> i32 { 1 + a }",
        "fn f(a: u8) -> u8 { a * 2 }",
        "fn f(a: f64, b: f64) -> f64 { a * b + 1.0 }",
    ] {
        let errs = errors(src);
        assert!(errs.is_empty(), "`{src}` was refused: {errs:?}");
    }
}

// ---------------------------------------------------------------------------
// BUILTIN ARGUMENTS
// ---------------------------------------------------------------------------

/// `rand_int("a","b")` on a row declared `[I64, I64] -> I64`: check "no
/// errors", RUN, print 140708307998812 - the string pointer passed as an
/// integer. This re-opened the class AUDIT item 8 closed with "there are now no
/// raw pointers in the surface language".
#[test]
fn a_builtin_argument_type_is_checked() {
    let errs = errors("fn main() { let n = rand_int(\"a\", \"b\") }");
    assert!(has(&errs, "E0300"), "got: {errs:?}");

    let errs = errors("fn main() { let n = image_width(\"hello\") }");
    assert!(
        has(&errs, "E0300"),
        "a str where a handle belongs: {errs:?}"
    );

    let errs =
        errors("struct P { a: i64 }\nfn main() { let p = P { a: 1 } \n let v = f32_load(p, 0) }");
    assert!(
        has(&errs, "E0300"),
        "a whole STRUCT into the runtime: {errs:?}"
    );
}

/// One and four arguments to the same two-argument row both checked green, and
/// codegen then said "cannot find function `rand_int` (not a user fn, local
/// binding, or builtin)" - which blames the wrong thing entirely.
#[test]
fn a_builtin_argument_count_is_checked() {
    let errs = errors("fn main() { let n = rand_int(1) }");
    assert!(has(&errs, "E0312"), "too few: {errs:?}");

    let errs = errors("fn main() { let n = rand_int(1, 2, 3, 4) }");
    assert!(has(&errs, "E0312"), "too many: {errs:?}");
}

/// The control that stops the argument check from becoming a blanket refusal.
/// An integer parameter accepts any integer WIDTH and a float parameter accepts
/// an integer too, because the backend coerces both.
#[test]
fn correct_builtin_calls_are_accepted() {
    for src in [
        "fn main() { let n = rand_int(1, 10) }",
        "fn f(w: i32) { let n = rand_int(w, 10) }",
        "fn main() { srand(7) }",
        "fn main() { set_fixed_dt(0.016) }",
        "fn main() { set_fixed_dt(1) }",
        "fn f(img: i64) -> i64 { image_width(img) }",
        "fn f(b: i64) -> f64 { f32_load(b, 3) }",
        "fn main() { println(\"hi\") }",
        "fn main() { println(1) }",
        "fn f(s: str) -> i64 { if starts_with(s, \"a\") { 1 } else { 0 } }",
    ] {
        let errs = errors(src);
        assert!(errs.is_empty(), "`{src}` was refused: {errs:?}");
    }
}

// ---------------------------------------------------------------------------
// GENERIC INSTANTIATION - the FALSE POSITIVE half
// ---------------------------------------------------------------------------

/// A CORRECT program the checker refused: the field's declared type `T` was
/// handed back uninstantiated, so `b.v` on a `Box<i64>` was "expected `i64`,
/// found `T`". Guarding against the opposite failure is half this work.
#[test]
fn a_generic_field_read_is_instantiated() {
    let errs = errors("struct Box<T> { v: T }\nfn get(b: Box<i64>) -> i64 { b.v }");
    assert!(errs.is_empty(), "a correct program was refused: {errs:?}");
}

/// And the FALSE NEGATIVE it shared a cause with: `Box<i64>` and `Box<str>`
/// were the same type, so this checked clean.
#[test]
fn a_generic_struct_literal_checks_its_argument() {
    let errs =
        errors("struct Box<T> { v: T }\nfn main() { let a: Box<i64> = Box { v: \"hello\" } }");
    assert!(has(&errs, "E0300"), "got: {errs:?}");

    let ok = errors("struct Box<T> { v: T }\nfn main() { let a: Box<i64> = Box { v: 7 } }");
    assert!(
        ok.is_empty(),
        "the matching literal must be accepted: {ok:?}"
    );
}

// ---------------------------------------------------------------------------
// ENUM CONSTRUCTION
// ---------------------------------------------------------------------------

/// `E::A("hello")` on an `A(i64)` variant checked clean, RAN to completion, and
/// printed 140068330813536 - the string's raw pointer read back as the payload.
/// No crash, no diagnostic.
#[test]
fn an_enum_payload_type_is_checked() {
    let errs = errors("enum E { A(i64), B }\nfn main() { let e = E::A(\"hello\") }");
    assert!(has(&errs, "E0300"), "got: {errs:?}");

    let errs = errors("enum E { A(i64), B }\nfn main() { let e = E::A(1, 2) }");
    assert!(has(&errs, "E0322"), "arity: {errs:?}");

    let errs = errors("enum E { A(i64), B }\nfn main() { let e = E::A(true) }");
    assert!(has(&errs, "E0300"), "a bool payload: {errs:?}");
}

// ---------------------------------------------------------------------------
// SIZED INTEGER ANNOTATIONS
// ---------------------------------------------------------------------------

/// `let a: u8 = 300` printed 300, `let b: i8 = 200` printed 200, and
/// `let b: i32 = 9999999999999` printed 9999999999999 - the annotation was
/// accepted and then ignored at run time.
///
/// This is the HALF that is decidable from the type alone. The other half -
/// `let c: u32 = 0 - 1` answering -1, and `u8` arithmetic not wrapping - is a
/// representation fact about codegen (every integer is an 8-byte slot) and is
/// NOT fixed by this; both backends agree with each other about it, which is
/// why no differential test can see it either.
#[test]
fn an_integer_literal_must_fit_its_annotation() {
    for (src, what) in [
        ("fn main() { let a: u8 = 300 }", "u8"),
        ("fn main() { let b: i8 = 200 }", "i8"),
        ("fn main() { let c: i32 = 9999999999999 }", "i32"),
        ("fn main() { let d: u8 = -1 }", "unsigned lower bound"),
        ("fn main() { let e: u8 = (300) }", "through parentheses"),
        ("fn main() { let f: i8 = -200 }", "through a unary minus"),
    ] {
        let errs = errors(src);
        assert!(
            has(&errs, "E0328"),
            "{what}: `{src}` was accepted: {errs:?}"
        );
    }
}

/// Every position that checks a value against a DECLARED type goes through the
/// same door, so the range check is not something one of them forgot.
#[test]
fn the_range_check_covers_every_declared_position() {
    for (src, what) in [
        (
            "fn takes(v: u8) -> i64 { 0 }\nfn main() { let n = takes(300) }",
            "argument",
        ),
        (
            "struct S { b: u8 }\nfn main() { let s = S { b: 300 } }",
            "struct field",
        ),
        ("const K: u8 = 300\nfn main() { println(1) }", "const"),
        (
            "enum E { A(u8) }\nfn main() { let e = E::A(300) }",
            "enum payload",
        ),
    ] {
        let errs = errors(src);
        assert!(
            has(&errs, "E0328"),
            "{what}: `{src}` was accepted: {errs:?}"
        );
    }
}

#[test]
fn a_literal_in_range_is_accepted() {
    for src in [
        "fn main() { let a: u8 = 255 }",
        "fn main() { let a: u8 = 0 }",
        "fn main() { let a: i8 = -128 }",
        "fn main() { let a: i32 = 2147483647 }",
        "fn main() { let a: i64 = 9999999999999 }",
        "fn main() { let a: f64 = 300.0 }",
        "fn main() { let a = 300 }",
    ] {
        let errs = errors(src);
        assert!(errs.is_empty(), "`{src}` was refused: {errs:?}");
    }
}

// ---------------------------------------------------------------------------
// THE PIPELINE FORM
// ---------------------------------------------------------------------------

/// `x |> f(a)` IS `f(x, a)` - docs/01 §5.2 - and it was checked by nothing,
/// while a documented pipeline reported E0312 because `f` alone was inferred as
/// a value.
#[test]
fn a_pipeline_is_checked_as_the_call_it_is() {
    let errs = errors("fn add(a: i64, b: i64) -> i64 { a + b }\nfn main() { let n = 1 |> add(2) }");
    assert!(errs.is_empty(), "a correct pipeline was refused: {errs:?}");

    let errs =
        errors("fn add(a: i64, b: i64) -> i64 { a + b }\nfn main() { let n = \"one\" |> add(2) }");
    assert!(
        has(&errs, "E0300"),
        "the piped value must be checked: {errs:?}"
    );
}

// ---------------------------------------------------------------------------
// ATTRIBUTES
// ---------------------------------------------------------------------------

/// An attribute the compiler does not act on used to check clean and then do
/// NOTHING. `docs/02` describes `@replicated`, `@predict`, `@rpc`, `@aos` and
/// `@derive` — a surface that was never built — so a program written against it
/// compiled with none of that behaviour and no diagnostic. The same silence
/// covered a TYPO in a real attribute: `@noreplicat` on a field simply
/// replicated it.
#[test]
fn an_unknown_attribute_is_refused() {
    for src in [
        "@replicated\ncomponent Pos { x: f64 = 0.0 }",
        "@totally_made_up\nfn f() -> i64 { 1 }",
        "@aos\nstruct S { a: i64 = 0 }",
        "@derive(Debug)\nstruct S { a: i64 = 0 }",
        // A typo in a REAL attribute, on a field - the silent case that made
        // the replicator send a field it was told not to.
        "component Pos { @noreplicat x: f64 = 0.0 }",
    ] {
        let errs = errors(src);
        assert!(has(&errs, "E0329"), "`{src}` was accepted: {errs:?}");
    }
}

/// Every attribute the compiler DOES act on must keep working, including the
/// two that live on a field.
#[test]
fn known_attributes_are_accepted() {
    for src in [
        "@extern fn hypot(x: f64, y: f64) -> f64\nfn f() -> f64 { hypot(3.0, 4.0) }",
        "@extern(\"c_name\") fn ext(x: i64) -> i64\nfn f() -> i64 { ext(1) }",
        "@vertex fn vs() -> i64 { 0 }",
        "@fragment fn fs() -> i64 { 0 }",
        "@compute fn cs() -> i64 { 0 }",
        "component Pos { @noreplicate x: f64 = 0.0 }",
        "component Pos { @quantize(0.01) x: f64 = 0.0 }",
    ] {
        let errs = errors(src);
        assert!(errs.is_empty(), "`{src}` was refused: {errs:?}");
    }
}

// ---------------------------------------------------------------------------
// THE CHECKS MUST NOT FIRE ON CORRECT CODE
// ---------------------------------------------------------------------------

/// `assert` is documented as "abort if `cond` is 0", so BOTH spellings are
/// idiomatic and neither may be refused. The row says `Bool` (which is what
/// buys `assert(x > 0)`) and the argument check accepts an integer for a
/// condition parameter (which is what keeps `assert(1)`).
#[test]
fn assert_takes_a_condition_either_way() {
    for src in [
        "fn f(n: i64) { assert(n > 0) }",
        "fn f() { assert(1) }",
        "fn f(n: i64) { assert_msg(n > 0, \"n must be positive\") }",
        "fn f() { assert_msg(1, \"always\") }",
    ] {
        let errs = errors(src);
        assert!(errs.is_empty(), "`{src}` was refused: {errs:?}");
    }
}

/// A method on a struct declared in ANOTHER module. The flattener mangles the
/// declaration to `m::S`, while the `impl` writes `S`, so a method table keyed
/// on one spelling reports every such call as a method that does not exist -
/// and a program where every file is its own module is nearly all such calls.
#[test]
fn a_method_on_a_module_qualified_struct_resolves() {
    let errs = errors(
        "mod m {\n\
           pub struct S { x: i64 }\n\
           impl S { pub fn get(self) -> i64 { self.x } }\n\
         }\n\
         fn f(s: m::S) -> i64 { s.get() }",
    );
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");
}

/// Indexing a type the checker does not model is not this pass's business:
/// refusing it would be a false error on every engine type.
#[test]
fn indexing_an_unmodelled_type_is_left_alone() {
    let errs = errors("fn f(t: Transform) -> i64 { t[0] }");
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");
}

/// The standard library's own `List<T>::mean` casts a generic `T` to `f64`.
/// The first version of the `as` check refused it - a correct program, in the
/// prelude appended to EVERY Aurora file.
#[test]
fn casting_a_generic_parameter_is_left_alone() {
    let errs = errors(
        "struct L<T> { n: i64 }\nimpl<T> L<T> { fn mean(self, v: T) -> f64 { (v as f64) / 2.0 } }",
    );
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");
}

/// The range check must look through every form that merely FORWARDS a value,
/// and must see EVERY literal, not the first one.
///
/// `literal_int` hand-rolled that list (parentheses and a unary minus) and gave
/// up at a catch-all, so `let a: u8 = if c { 4 } else { 300 }` read as no
/// literal at all. It uses `aurora_ast::visit::forwarded_values` now - the one
/// place the list is written down - which is the same fix `captures_of` needed
/// when one pair of parentheses switched the escaping-closure pass off.
#[test]
fn the_range_check_looks_through_every_forwarding_form() {
    for (src, what) in [
        (
            "fn f(c: bool) { let a: u8 = if c { 4 } else { 300 } }",
            "an if's else branch",
        ),
        (
            "fn f(c: bool) { let a: u8 = if c { 300 } else { 4 } }",
            "an if's then branch",
        ),
        ("fn main() { let a: u8 = { 300 } }", "a block tail"),
        (
            "fn main() { let a: u8 = unsafe { 300 } }",
            "an `unsafe` tail",
        ),
        ("fn main() { let a: u8 = ((300)) }", "nested parentheses"),
        (
            "enum E { A, B }\nfn f(e: E) { let a: u8 = match e { E::A => 1, E::B => 300 } }",
            "a match arm body",
        ),
    ] {
        let errs = errors(src);
        assert!(
            has(&errs, "E0328"),
            "{what}: `{src}` was accepted: {errs:?}"
        );
    }

    // And it must not invent one: every branch in range is in range.
    let errs = errors("fn f(c: bool) { let a: u8 = if c { 4 } else { 255 } }");
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");
}

// ---------------------------------------------------------------------------
// CONSTS
// ---------------------------------------------------------------------------
//
// A const is not a local, so `lookup` fails for it; `report_unknown_value` then
// correctly suppresses the "cannot find value" diagnostic BECAUSE the name is a
// known const - and the expression arm went on to answer `Ty::Error` anyway.
// `Ty::Error` unifies with anything, so every const in every program was exempt
// from type checking at every use site.
//
// Measured with the same call written two ways: `wants(5)` into
// `fn wants(t: T)` was refused, and `wants(N)` with `const N: i64 = 5` was
// accepted. The failure appeared only in the JIT as "binary op needs matching
// scalar operands", which names a function and not a line.
//
// Found by migrating a game's countdowns to a struct type: `f.stagger > 0`
// errored and `f.stagger < FLOOR_TICKS` did not.

/// A const passed where a STRUCT is required.
#[test]
fn a_const_is_type_checked_as_an_argument() {
    let errs = errors(&format!(
        "{P}const N: i64 = 5\nfn main() {{ let n = takes(N) }}"
    ));
    assert!(has(&errs, "E0300"), "got: {errs:?}");
}

/// A const COMPARED against a struct. This is the shape that was found in the
/// wild, and the one whose sibling - the same comparison against a literal - was
/// caught all along, which is what made the hole invisible.
#[test]
fn a_const_is_type_checked_in_a_comparison() {
    let errs = errors(&format!(
        "{P}const N: i64 = 5\n\
         fn main() {{ let p = P {{ x: 1 }} \n if p < N {{ }} }}"
    ));
    assert!(has(&errs, "E0300"), "got: {errs:?}");
}

/// A const of one type bound to a local annotated as another.
#[test]
fn a_const_is_type_checked_in_a_let_binding() {
    let errs = errors("const N: i64 = 5\nfn main() { let s: str = N }");
    assert!(has(&errs, "E0300"), "got: {errs:?}");
}

/// An UN-ANNOTATED const takes the type of its value, so it is checked too.
/// Leaving these out would have left the hole open for exactly the consts
/// nobody thought to annotate.
#[test]
fn an_unannotated_const_is_type_checked_too() {
    let errs = errors(&format!("{P}const N = 5\nfn main() {{ let n = takes(N) }}"));
    assert!(has(&errs, "E0300"), "got: {errs:?}");
}

/// CONTROL. Widening a checker is how it starts refusing correct programs, and
/// this file has already caught itself doing that once. A const used at its own
/// type - as an argument, in a comparison, and in an annotated binding - must
/// produce nothing at all.
#[test]
fn a_const_used_at_its_own_type_is_accepted() {
    let errs = errors(
        "const N: i64 = 5\nconst F: f64 = 1.5\nconst U = 7\n\
         fn takes_int(n: i64) -> i64 { n }\n\
         fn main() {\n\
         let a = takes_int(N)\n\
         let b: f64 = F\n\
         let c = takes_int(U)\n\
         if N > 0 { }\n\
         if F > 0.0 { }\n\
         }",
    );
    assert!(errs.is_empty(), "correct program refused: {errs:?}");
}

/// CONTROL. A const of a USER type, used where that type is wanted. The map is
/// filled from the declared annotation, so a nominal type has to survive it.
#[test]
fn a_const_of_a_user_type_is_accepted_at_that_type() {
    let errs = errors(&format!(
        "{P}const ORIGIN: P = P {{ x: 0 }}\nfn main() {{ let n = takes(ORIGIN) }}"
    ));
    assert!(errs.is_empty(), "correct program refused: {errs:?}");
}

// --- a unit function's body type was compared to nothing (item 65) ----------

/// `check` reported no errors for a program whose lowering cranelift itself
/// calls ill-typed: `Aliasing v0 to v4 would change its type i64 to f64`.
///
/// The call is the block's value, so an f64 lands in `main`'s unit return slot.
/// `release-test` has debug-assertions on and catches it; `[profile.release]`
/// does not, so the SHIPPED compiler built the same program without a word.
/// AUDIT item 65 measured 119 builtin rows reproducing it, every one an f64
/// return.
///
/// The cause was that a body's type was compared to the declared return type
/// ONLY when one was written. A function with no `-> T` returns unit, and unit
/// is a constraint rather than the absence of one.
#[test]
fn a_value_left_in_a_unit_functions_tail_is_refused() {
    let errs = errors("fn main() {\n sin(0.0)\n}");
    assert!(
        !errs.is_empty(),
        "an f64 in a unit function's return slot was accepted: this is the \
         program cranelift refuses to lower"
    );
}

/// CONTROL, and the one that decides whether this rule is worth having. The
/// same call, one statement earlier, is a discarded value and must stay legal -
/// a rule that refused it would refuse most programs.
#[test]
fn the_same_call_before_the_tail_is_still_accepted() {
    let errs = errors("fn main() {\n sin(0.0)\n println(1)\n}");
    assert!(errs.is_empty(), "correct program refused: {errs:?}");
}

/// CONTROL. A unit function whose tail really is unit stays legal - `println`
/// returns void, and every shipped example in the corpus ends this way.
#[test]
fn a_unit_tail_in_a_unit_function_is_accepted() {
    let errs = errors("fn main() {\n println(1)\n}");
    assert!(errs.is_empty(), "correct program refused: {errs:?}");
}

/// CONTROL. A function that DECLARES its return type still gets the value it
/// declared, so this change adds a rule rather than moving one.
#[test]
fn a_declared_return_still_accepts_its_own_value() {
    let errs = errors("fn half(x: f64) -> f64 {\n x * 0.5\n}\nfn main() {\n println(half(3.0))\n}");
    assert!(errs.is_empty(), "correct program refused: {errs:?}");
}
