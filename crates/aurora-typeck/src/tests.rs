//! Type-checker tests: catch real mismatches between known types, while staying
//! silent on unresolved external *types* (the leniency contract).
//!
//! Leniency about a type is not leniency about a name: a direct call to a name
//! that is declared nowhere is an error (`E0313`). The tests at the bottom pin
//! both sides of that line, because getting it wrong in either direction is bad
//! a false green hides a whole broken function, and a false error would fire
//! on every one of the several hundred runtime builtins.

use crate::check_types;
use aurora_parser::parse_str;

fn errors(src: &str) -> Vec<String> {
    let (module, pdiags) = parse_str(src);
    assert!(
        !pdiags.iter().any(|d| d.is_error()),
        "source failed to parse: {:?}",
        pdiags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    check_types(&module)
        .into_iter()
        .filter(|d| d.is_error())
        .map(|d| d.message)
        .collect()
}

#[test]
fn let_annotation_mismatch_is_caught() {
    let errs = errors("fn f() { let x: bool = 1 }");
    assert!(
        errs.iter().any(|e| e.contains("let binding")),
        "got {errs:?}"
    );
}

#[test]
fn matching_let_annotation_is_ok() {
    assert!(errors("fn f() { let x: i32 = 1 }").is_empty());
    assert!(errors("fn f() { let x: f32 = 1.0 }").is_empty());
    assert!(errors("fn f() { let ok: bool = true }").is_empty());
}

#[test]
fn wrong_return_type_is_caught() {
    let errs = errors("fn f() -> bool { 1 }");
    assert!(
        errs.iter().any(|e| e.contains("return value")),
        "got {errs:?}"
    );
}

#[test]
fn correct_return_type_is_ok() {
    assert!(errors("fn add(a: i32, b: i32) -> i32 { a + b }").is_empty());
}

#[test]
fn mixed_scalar_arithmetic_is_caught() {
    // i32 + f32 with both operands known is a real error.
    let errs = errors("fn f() { let a: i32 = 1\n let b: f32 = 2.0\n let c = a + b }");
    assert!(
        errs.iter().any(|e| e.contains("arithmetic")),
        "got {errs:?}"
    );
}

#[test]
fn vector_scalar_arithmetic_is_allowed() {
    // Vec3 * f32 is overloaded algebra, not an error.
    let errs = errors("fn f(v: Vec3) { let s: f32 = 2.0\n let r = v * s }");
    assert!(
        errs.is_empty(),
        "vector*scalar should be allowed, got {errs:?}"
    );
}

#[test]
fn unknown_names_do_not_false_positive() {
    // Unresolved method/field accesses (`App.new`, `app.run()`) stay lenient,
    // and a DECLARED `@extern` import is a real name. Neither may error. A call
    // to a name declared nowhere is a different case, covered below.
    let errs = errors(
        "@extern fn load(path: str) -> Handle
         fn main() {
            let app = App.new(\"x\", 1, 2)
            let cube = load(\"c.glb\")
            app.run()
         }",
    );
    assert!(
        errs.is_empty(),
        "externs must not false-positive, got {errs:?}"
    );
}

#[test]
fn function_argument_mismatch_is_caught() {
    let errs = errors(
        "fn takes_int(x: i32) -> i32 { x }
         fn f() { takes_int(true) }",
    );
    assert!(errs.iter().any(|e| e.contains("argument")), "got {errs:?}");
}

#[test]
fn if_branches_must_agree_when_known() {
    let errs = errors("fn f() { let x = if cond() { 1 } else { true } }");
    assert!(
        errs.iter().any(|e| e.contains("if branches")),
        "got {errs:?}"
    );
}

#[test]
fn struct_field_type_checked_for_local_type() {
    let errs = errors(
        "struct P { x: f32, y: f32 }
         fn f() { let p = P { x: true, y: 2.0 } }",
    );
    assert!(
        errs.iter().any(|e| e.contains("struct field")),
        "got {errs:?}"
    );
}

#[test]
fn user_struct_shadows_builtin_name() {
    // A user `struct Vec3` is its own type, not the builtin vector — using it
    // consistently type-checks.
    let errs = errors(
        "struct Vec3 { x: i64, y: i64 }
         fn id(v: Vec3) -> Vec3 { v }
         fn f() { let a = Vec3 { x: 1, y: 2 }\n let b = id(a) }",
    );
    assert!(
        errs.is_empty(),
        "user Vec3 should shadow the builtin, got {errs:?}"
    );
}

#[test]
fn missing_required_field_is_caught() {
    let errs = errors(
        "struct P { x: f32, y: f32 }
         fn f() { let p = P { x: 1.0 } }", // y missing, no default
    );
    assert!(
        errs.iter().any(|e| e.contains("missing field `y`")),
        "got {errs:?}"
    );
}

#[test]
fn field_with_default_may_be_omitted() {
    // `speed` has a default, so omitting it is fine.
    let errs = errors(
        "component Spinner { speed: f32 = 1.0, name: str }
         fn f() { let s = Spinner { name: \"x\" } }",
    );
    assert!(
        errs.is_empty(),
        "defaulted field omission must be ok, got {errs:?}"
    );
}

#[test]
fn base_spread_satisfies_missing_fields() {
    let errs = errors(
        "struct P { x: f32, y: f32 }
         fn f(orig: P) { let p = P { x: 1.0, ..orig } }",
    );
    assert!(
        errs.is_empty(),
        "..base should cover the rest, got {errs:?}"
    );
}

#[test]
fn unknown_struct_field_is_caught() {
    let errs = errors(
        "struct P { x: f32 }
         fn f() { let p = P { x: 1.0, z: 2.0 } }",
    );
    assert!(
        errs.iter().any(|e| e.contains("no field `z`")),
        "got {errs:?}"
    );
}

#[test]
fn generic_function_calls_instantiate_independently() {
    // `pair<A,B>` accepts any types per call; `first<T>` requires both args to
    // unify to the same `T`.
    assert!(errors(
        "fn pair<A, B>(a: A, b: B) -> (A, B) { (a, b) }
         fn first<T>(a: T, b: T) -> T { a }
         fn f() {
             let p = pair(1, true)
             let q = pair(\"x\", 2.0)
             let r = first(10, 20)
         }"
    )
    .is_empty());
}

#[test]
fn generic_same_param_must_unify() {
    // `first<T>(T, T)` called with mismatched arg types is an error.
    let errs = errors("fn first<T>(a: T, b: T) -> T { a }\nfn f() { first(1, true) }");
    assert!(errs.iter().any(|e| e.contains("argument")), "got {errs:?}");
}

#[test]
fn trait_bound_satisfied_is_ok() {
    let errs = errors(
        "trait Speaker { fn speak(self) -> i64 }
         struct Dog { hp: i64 }
         impl Speaker for Dog { fn speak(self) -> i64 { 7 } }
         fn yell<T: Speaker>(x: T) -> i64 { x.speak() }
         fn f() { let n = yell(Dog { hp: 1 }) }",
    );
    assert!(errs.is_empty(), "Dog implements Speaker, got {errs:?}");
}

#[test]
fn unsatisfied_trait_bound_is_caught() {
    let errs = errors(
        "trait Speaker { fn speak(self) -> i64 }
         struct Rock { w: i64 }
         fn yell<T: Speaker>(x: T) -> i64 { x.speak() }
         fn f() { yell(Rock { w: 1 }) }",
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("does not implement trait `Speaker`")),
        "Rock lacks Speaker, got {errs:?}"
    );
}

#[test]
fn condition_must_be_bool_when_known() {
    let errs = errors("fn f() { if 1 { } }");
    assert!(errs.iter().any(|e| e.contains("condition")), "got {errs:?}");
}

// --- callee resolution (E0313) ----------------------------------------------

/// The defect this guards: a call to a function that does not exist used to type
/// check clean, and the backend then replaced the whole enclosing function with
/// a stub returning 0. It has to be an error, wherever it appears.
#[test]
fn unknown_function_is_caught() {
    for src in [
        "fn main() { println(no_such_function_anywhere(1)) }",
        "fn helper() -> i64 { no_such_fn(1) }\nfn main() { println(str(helper())) }",
    ] {
        let errs = errors(src);
        assert!(
            errs.iter().any(|e| e.contains("unknown function")),
            "an undefined callee was accepted in {src:?}, got {errs:?}"
        );
    }
}

/// A near-miss on a real name is the realistic version of the bug: it must not
/// be waved through just because a similarly named function exists.
#[test]
fn a_typo_of_a_real_function_is_caught() {
    let errs = errors("fn tick(dt: f64) -> f64 { dt }\nfn main() { println(str(tikc(1.0))) }");
    assert!(errs.iter().any(|e| e.contains("`tikc`")), "got {errs:?}");
}

/// The leniency that MUST survive: runtime builtins are not `fn` items, and
/// there are several hundred of them. Reporting these would make the compiler
/// unusable, so a sample across the builtin families must stay silent.
#[test]
fn runtime_builtins_are_not_unknown_functions() {
    let errs = errors(
        "fn main() {
            println(str(abs(0 - 3)))
            srand(1)
            let r = rand_int(0, 2)
            r3d_camera(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 60.0)
            phys3d_init(0.0, 0.0 - 9.8, 0.0)
            net_host(45123)
            nav_init(8, 8)
            par_for(r, |i| i)
         }",
    );
    assert!(
        errs.is_empty(),
        "a builtin was reported as unknown, got {errs:?}"
    );
}

/// A bodiless `@extern` import is a declaration, not a definition: it still
/// resolves.
#[test]
fn an_extern_import_resolves() {
    let errs = errors("@extern fn hypot(x: f64, y: f64) -> f64\nfn f() -> f64 { hypot(3.0, 4.0) }");
    assert!(
        errs.is_empty(),
        "an `@extern` import was reported as unknown, got {errs:?}"
    );
}

/// A local holding a closure is a legitimate callee that is not a `fn` item.
#[test]
fn a_local_closure_is_a_legitimate_callee() {
    let errs = errors("fn main() { let f = |x: i64| x + 1\n println(str(f(2))) }");
    assert!(
        errs.is_empty(),
        "calling a local closure was reported, got {errs:?}"
    );
}

/// A shader stage is GPU code: its intrinsics and bound globals have no CPU
/// declaration and must not be resolved against one.
#[test]
fn shader_stage_intrinsics_are_not_unknown_functions() {
    let errs = errors("@fragment fn shade() -> Color { vec4(0.9, 0.2, 0.5, 1.0) }");
    assert!(
        errs.is_empty(),
        "a shader intrinsic was reported as unknown, got {errs:?}"
    );
    // ...and leaving the stage re-arms the check.
    let errs = errors(
        "@fragment fn shade() -> Color { vec4(1.0, 1.0, 1.0, 1.0) }\n\
                       fn main() { println(str(nope(1))) }",
    );
    assert!(
        errs.iter().any(|e| e.contains("`nope`")),
        "the check must resume after a shader stage, got {errs:?}"
    );
}

/// A name brought in by `use` comes from a module we cannot see.
#[test]
fn a_used_import_is_not_an_unknown_function() {
    let errs = errors("use engine::spawn_actor\nfn main() { spawn_actor(1) }");
    assert!(
        errs.is_empty(),
        "a `use`d name was reported as unknown, got {errs:?}"
    );
}

/// A call to a function a MODULE does not have must be caught by the checker.
///
/// Module items are flattened to `module::name`, and only single-segment callees
/// were validated - so `hud::banner()` with no such function passed `check` and
/// failed later in the backend, pointing at a function rather than a line.
#[test]
fn a_missing_module_function_is_caught() {
    let errs = errors(
        "mod hud { fn draw() { } fn label() { } }
         fn main() { hud::banner() }",
    );
    assert!(
        errs.iter().any(|e| e.contains("has no function `banner`")),
        "a missing module fn must be reported, got {errs:?}"
    );
}

/// ...and a call that DOES exist in the module must stay silent.
#[test]
fn a_present_module_function_is_not_reported() {
    let errs = errors(
        "mod hud { fn draw() { } }
         fn main() { hud::draw() }",
    );
    assert!(
        errs.is_empty(),
        "a real module call must not error, got {errs:?}"
    );
}

/// The guard must not fire on qualified paths that are not module calls at all:
/// an enum variant constructor, or an unknown prefix with no module behind it.
#[test]
fn qualified_paths_that_are_not_module_calls_are_left_alone() {
    let errs = errors(
        "enum Opt { Some(i32), None }
         fn main() { let a = Opt::Some(1) }",
    );
    assert!(
        errs.is_empty(),
        "enum variant construction must not error, got {errs:?}"
    );

    // No function anywhere is qualified with `Thing`, so `Thing` is not known to be
    // a module and the checker must stay lenient rather than guess.
    let errs2 = errors("fn main() { let x = Thing::make() }");
    assert!(
        !errs2.iter().any(|e| e.contains("has no function")),
        "an unknown prefix must not be reported as a module, got {errs2:?}"
    );
}

/// A qualified path used as a VALUE had the same hole, and it is the one a
/// rename produces.
///
/// `mod::CONST` where the const does not exist reached the backend and failed
/// there as "unsupported path expression in JIT" - no line, no column, and only
/// if you ran it. Deleting or renaming a const leaves the dangling reference in
/// some OTHER file, one the author was never editing, so nothing prompts them to
/// look, and the one tool whose job is to answer "does this compile" said yes.
#[test]
fn a_missing_module_const_is_caught() {
    let errs = errors(
        "mod cfg { const SPEED: f64 = 3.2 }
         fn main() { println(str(cfg::REACH)) }",
    );
    assert!(
        errs.iter().any(|e| e.contains("has no value `REACH`")),
        "a missing module const must be reported, got {errs:?}"
    );
}

/// ...and every legitimate shape of the same syntax must stay silent. This is
/// the half that decides whether the guard is usable: a compiler that cries wolf
/// on real code gets its check switched off, and then catches nothing at all.
#[test]
fn qualified_values_that_do_exist_are_left_alone() {
    // The const is really there.
    let errs = errors(
        "mod cfg { const SPEED: f64 = 3.2 }
         fn main() { println(str(cfg::SPEED)) }",
    );
    assert!(errs.is_empty(), "a real module const errored, got {errs:?}");

    // A function of that module, named rather than called.
    let errs = errors(
        "mod cfg { fn tune() -> i64 { 1 } }
         fn main() { let f = cfg::tune }",
    );
    assert!(
        errs.is_empty(),
        "a module fn used as a value errored, got {errs:?}"
    );

    // A unit enum variant: a qualified value that is not a module member.
    let errs = errors(
        "enum Side { Left, Right }
         fn main() { let s = Side::Left }",
    );
    assert!(errs.is_empty(), "an enum variant errored, got {errs:?}");

    // A prefix with nothing behind it is not known to be a module, so the
    // checker stays lenient rather than guessing.
    let errs = errors("fn main() { let x = Whatever::THING }");
    assert!(
        !errs.iter().any(|e| e.contains("has no value")),
        "an unknown prefix was reported as a module, got {errs:?}"
    );

    // One module's const read from inside another, which is the whole reason
    // the syntax exists.
    let errs = errors(
        "mod a { const N: i64 = 2 }
         mod b { fn twice() -> i64 { a::N * 2 } }
         fn main() { println(str(b::twice())) }",
    );
    assert!(
        errs.is_empty(),
        "a cross-module const read errored, got {errs:?}"
    );
}

/// The SAME hole, for every qualified shape the two-segment guard could not see.
///
/// `report_unknown_qualified_value` was written for `mod::CONST` and refused to
/// look at anything that was not exactly two segments long, or whose prefix
/// named a type. Five more shapes went straight past it to the backend and died
/// there as "unsupported path expression in JIT" - no line, no column, and only
/// if you ran it, which is the failure the two-segment case was fixed to stop.
///
/// Measured before the fix, all of these reported "no errors" from `check` and
/// then refused to compile:
///
///   * `Side::Nope` - a misspelled variant of a real enum.
///   * `m::E::Nope` - the same, through a module.
///   * `a::Flag::Up` - a path THROUGH a name that is not there.
///   * `a::b::MISSING` - a missing const two modules down.
///
/// A variant list is the one closed set this pass holds, so a name absent from
/// it is wrong with no third possibility; everywhere else the rule is the same
/// one the two-segment case used - complain only about a prefix something else
/// is demonstrably qualified with.
#[test]
fn a_misspelled_variant_is_caught() {
    let errs = errors(
        "enum Side { Left, Right }
         fn main() { let s = Side::Nope }",
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("enum `Side` has no variant `Nope`")),
        "a misspelled variant must be reported, got {errs:?}"
    );

    let errs = errors(
        "mod m { enum E { A, B } }
         fn main() { let x = m::E::Nope }",
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("enum `m::E` has no variant `Nope`")),
        "a misspelled variant of a module's enum must be reported, got {errs:?}"
    );
}

#[test]
fn a_path_through_a_name_that_is_not_there_is_caught() {
    // `Flag` is declared at TOP level, so `a::Flag` names nothing at all - and
    // the message points at the module that does exist rather than at the whole
    // path, because that is where the first missing name is.
    let errs = errors(
        "enum Flag { Up, Down }
         mod a { fn f() -> i64 { 1 } }
         fn main() { let f = a::Flag::Up }",
    );
    assert!(
        errs.iter().any(|e| e.contains("module `a` has no `Flag`")),
        "a path through a missing name must be reported, got {errs:?}"
    );
}

#[test]
fn a_missing_const_two_modules_down_is_caught() {
    let errs = errors(
        "mod a { mod b { const N: i64 = 1 } }
         fn main() { let x = a::b::MISSING }",
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("module `a::b` has no value `MISSING`")),
        "a missing const in a nested module must be reported, got {errs:?}"
    );
}

/// And the deeper shapes that DO exist must stay silent, which is the half that
/// decides whether the rule above is usable at all.
#[test]
fn deeper_qualified_values_that_do_exist_are_left_alone() {
    let errs = errors(
        "mod m { enum E { A, B } }
         fn main() { let x = m::E::A }",
    );
    assert!(
        errs.is_empty(),
        "a real variant of a module's enum errored, got {errs:?}"
    );

    let errs = errors(
        "mod a { mod b { const N: i64 = 1 } }
         fn main() { let x = a::b::N }",
    );
    assert!(
        errs.is_empty(),
        "a real const two modules down errored, got {errs:?}"
    );

    // AN ASSOCIATED ITEM ON A TYPE used to stay silent here, and this comment
    // used to say it was deliberate: the pass held no associated-const table, so
    // it could not tell a missing item from a present one. It holds one now, and
    // `P::NOPE` is reported - see `a_missing_associated_item_is_caught`.
    //
    // What is STILL left alone is an imported type, whose items are declared
    // somewhere this pass cannot see, and a trait-qualified path: `user_types`
    // holds structs and enums only.
    let errs = errors(
        "trait Speak { fn speak(&self) -> i64 }
         struct Dog { n: i64 }
         impl Speak for Dog { fn speak(&self) -> i64 { self.n } }
         fn main() { let f = Speak::speak }",
    );
    assert!(
        !errs.iter().any(|e| e.contains("has no")),
        "a trait-qualified path was read as a missing item, got {errs:?}"
    );
}

/// AN ASSOCIATED CONST is an impl item that parsed, checked clean, and then died
/// in the backend as "unsupported path expression in JIT" - the same shape the
/// associated FUNCTION had, and found by probing it.
///
/// It needs no table of its own in either half: `consts` is keyed by the mangled
/// name and the path arm already asks for `p.joined()`, so registering it under
/// `T::N` is the whole of it. Every way of writing the path arrives there.
#[test]
fn an_associated_const_resolves_and_carries_its_type() {
    let errs = errors(
        "struct P { x: i64 }
         impl P { const N: i64 = 41 }
         fn main() { let n = P::N + 1 }",
    );
    assert!(errs.is_empty(), "a real associated const errored: {errs:?}");

    // And it is TYPED, not merely resolved.
    let errs = errors(
        "struct P { x: i64 }
         impl P { const N: i64 = 41 }
         fn main() { let s: str = P::N }",
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("expected `str`, found `i64`")),
        "an associated const's type must be checked, got {errs:?}"
    );

    // An UNANNOTATED one takes the type of its value, exactly as a top-level
    // const does. Leaving this out would report the consts nobody annotated as
    // names that are not there.
    let errs = errors(
        "struct P { x: i64 }
         impl P { const NAMED = 7 }
         fn main() { let n = P::NAMED }",
    );
    assert!(
        errs.is_empty(),
        "an unannotated associated const errored: {errs:?}"
    );

    // On an ENUM, and through a module from outside it.
    let errs = errors(
        "enum E { A, B }
         impl E { const LIMIT: i64 = 9 }
         mod m { struct Q { y: i64 } impl Q { const DEPTH: i64 = 3 } }
         fn main() { let n = E::LIMIT + m::Q::DEPTH }",
    );
    assert!(
        errs.is_empty(),
        "an associated const on an enum or through a module errored: {errs:?}"
    );
}

/// And the half that closes: a type's associated item that is not there.
#[test]
fn a_missing_associated_item_is_caught() {
    let errs = errors(
        "struct P { x: i64 }
         impl P { const N: i64 = 1 }
         fn main() { let x = P::NOPE }",
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("type `P` has no associated item `NOPE`")),
        "a missing associated item must be reported, got {errs:?}"
    );

    // A type with no impl at all is the same answer.
    let errs = errors(
        "struct P { x: i64 }
         fn main() { let x = P::NOPE }",
    );
    assert!(
        errs.iter().any(|e| e.contains("has no associated item")),
        "a missing item on a type with no impl must be reported, got {errs:?}"
    );
}

/// An ASSOCIATED FUNCTION CALL has a type, and the checker knew it all along.
///
/// `T::f(..)` is not in `self.fns` - impl items live in `self.methods`, keyed by
/// receiver and name - so it fell through every arm of `infer_call` and took a
/// fresh type variable. A fresh variable unifies with anything, which is the
/// same costume the method-call and variant-call holes wore:
///
///     let n: i64 = P::make(5)     // `make` returns P. Reported no errors.
///     takes_int(P::make(1))       // a struct where an integer belongs.
///     E::first() as i64           // printed the enum's ADDRESS as a number,
///                                 // while `E::A as i64` was correctly refused.
///
/// The backend could not compile any of these either, so the hole was invisible
/// until associated functions were made callable at all.
#[test]
fn an_associated_functions_return_type_is_checked() {
    let errs = errors(
        "struct P { x: i64 }
         impl P { fn make(v: i64) -> P { P { x: v } } }
         fn main() { let n: i64 = P::make(5) }",
    );
    assert!(
        errs.iter().any(|e| e.contains("expected `i64`, found `P`")),
        "an associated function's return type must be checked, got {errs:?}"
    );
}

#[test]
fn an_associated_functions_arguments_are_checked() {
    let errs = errors(
        "struct P { x: i64 }
         impl P { fn make(v: i64) -> P { P { x: v } } }
         fn main() { let p = P::make(\"nope\") }",
    );
    assert!(
        !errs.is_empty(),
        "a wrong associated-function argument must be reported"
    );

    let errs = errors(
        "struct P { x: i64 }
         impl P { fn make(v: i64) -> P { P { x: v } } }
         fn main() { let p = P::make(1, 2) }",
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("expects 1 argument(s), found 2")),
        "the arity of an associated function must be checked, got {errs:?}"
    );
}

/// The mirror of calling an associated function with a receiver: a METHOD named
/// without one. It used to check clean and then fail in the backend as "cannot
/// find function `P::get`".
#[test]
fn a_method_called_without_a_receiver_is_reported() {
    let errs = errors(
        "struct P { x: i64 }
         impl P { fn get(&self) -> i64 { self.x } }
         fn main() { let n = P::get() }",
    );
    assert!(
        errs.iter().any(|e| e.contains("takes a receiver")),
        "a method called without a receiver must be reported, got {errs:?}"
    );
}

/// And the shapes that are CORRECT must stay silent - including the one my own
/// missing-variant rule broke the moment associated functions started working:
/// `E::first()` is an item hanging off the enum, not a variant that has gone.
#[test]
fn correct_associated_calls_are_left_alone() {
    let errs = errors(
        "struct P { x: i64 }
         impl P { fn make(v: i64) -> P { P { x: v } } fn get(&self) -> i64 { self.x } }
         fn main() { let n = P::make(5).get() }",
    );
    assert!(
        errs.is_empty(),
        "a correct associated call errored: {errs:?}"
    );

    let errs = errors(
        "enum E { A, B }
         impl E { fn first() -> E { E::A } }
         fn main() { let e = E::first() }",
    );
    assert!(
        errs.is_empty(),
        "an associated function on an enum was read as a missing variant: {errs:?}"
    );

    // And a genuine typo on that same enum is still caught.
    let errs = errors(
        "enum E { A, B }
         impl E { fn first() -> E { E::A } }
         fn main() { let e = E::Nope }",
    );
    assert!(
        errs.iter().any(|e| e.contains("has no variant `Nope`")),
        "a real missing variant stopped being reported, got {errs:?}"
    );
}

/// An undefined variable must be caught by the checker, not by the backend.
///
/// This used to pass `check` and then fail as "unknown variable `x` in JIT" - no
/// line, no column, and only if you ran it. A misspelled or out-of-order local is
/// among the easiest mistakes to make in a large program.
#[test]
fn an_undefined_value_is_caught() {
    let errs = errors("fn main() { let a = 1\n let b = a + nope }");
    assert!(
        errs.iter().any(|e| e.contains("cannot find value `nope`")),
        "an undefined value must be reported, got {errs:?}"
    );
}

/// AND THE SAME NAME AT THE HEAD OF A DOTTED ACCESS.
///
/// `nowhere.field` checked clean for as long as the check existed: the head of a
/// dotted access was excused entirely, because it "may be a type or module". That
/// excused every misspelled local too. Found by a real refactor that wrote
/// `a.state` into four functions which never bound `a`, with no complaint from
/// the compiler.
#[test]
fn an_undefined_head_of_a_field_access_is_caught() {
    let errs = errors("fn main() { let a = 1\n let b = nowhere.field }");
    assert!(
        errs.iter()
            .any(|e| e.contains("cannot find value `nowhere`")),
        "an undefined dotted head must be reported, got {errs:?}"
    );
}

/// THE CONTROL: a head that IS a value must still be read as one, or the fix
/// above would simply ban field access.
#[test]
fn a_defined_head_of_a_field_access_is_left_alone() {
    let errs =
        errors("struct P { x: i64 }\n         fn main() { let p = P { x: 1 }\n let y = p.x }");
    assert!(
        !errs.iter().any(|e| e.contains("cannot find value")),
        "a bound head was reported as unknown: {errs:?}"
    );
}

/// Using a local BEFORE it is declared is the same mistake and must also be caught.
#[test]
fn a_value_used_before_declaration_is_caught() {
    let errs = errors("fn main() { let a = later\n let later = 3 }");
    assert!(
        errs.iter().any(|e| e.contains("cannot find value `later`")),
        "use-before-declaration must be reported, got {errs:?}"
    );
}

/// Everything a bare name may legitimately be must stay silent: a const, a
/// function used as a value, a parameter, a type name, and a declared extern.
#[test]
fn legitimate_bare_names_are_not_reported() {
    let errs = errors(
        "const LIMIT: i32 = 4
         @extern fn ext_thing() -> i32
         fn helper(q: i32) -> i32 { q }
         fn main() {
            let a = LIMIT
            let b = helper
            let c = ext_thing()
            let d = helper(LIMIT)
         }",
    );
    assert!(
        !errs.iter().any(|e| e.contains("cannot find value")),
        "consts, fn values, params and externs must not be reported, got {errs:?}"
    );

    // A closure's parameter and a loop variable are locals too.
    let errs2 = errors("fn main() { let f = |q| q + 1\n for i in 0..3 { let z = i } }");
    assert!(
        !errs2.iter().any(|e| e.contains("cannot find value")),
        "closure params and loop variables must not be reported, got {errs2:?}"
    );
}

/// A local that shadows a PARAMETER of a different type must be warned about.
///
/// This is legal Aurora and usually deliberate, so it is a warning - but the
/// different-type case silently breaks calls. A `let m = h.model[i]` (an i64)
/// inside a function taking `m: Warren` made every later `m` the handle, so a
/// callee expecting a struct pointer received an integer and the program
/// segfaulted with no diagnostic anywhere.
#[test]
fn a_local_shadowing_a_parameter_of_another_type_warns() {
    let src = "struct Warren { n: i32 }
               fn go(m: Warren, i: i32) -> i32 {
                  let m = i
                  m
               }";
    let (module, _) = parse_str(src);
    let diags = check_types(&module);
    assert!(
        diags
            .iter()
            .any(|d| !d.is_error() && d.message.contains("shadows the parameter")),
        "expected a shadowing warning, got {:?}",
        diags.iter().map(|d| d.message.clone()).collect::<Vec<_>>()
    );
    // And it must NOT be an error: shadowing stays legal.
    assert!(
        !diags.iter().any(|d| d.is_error()),
        "shadowing must warn, not fail the build"
    );
}

/// Shadowing with the SAME type is idiomatic and must stay silent.
#[test]
fn shadowing_with_the_same_type_is_silent() {
    let errs = errors("fn go(n: i32) -> i32 { let n = n + 1\n n }");
    assert!(
        errs.is_empty(),
        "same-type shadowing must not complain, got {errs:?}"
    );
}

// --- array length in a diagnostic ---------------------------------------
//
// A length mismatch has to name BOTH lengths. It once said
//
//     expected `[str]`, found `[str; 43]`
//
// which is not a formatting quirk - the expected side had no length because the
// const naming it had not RESOLVED, and an unsized slice is what an unresolved
// length degrades to. So the message that was meant to report a miscount was
// simultaneously the symptom of a compiler bug, and read as neither. Three
// separate passes dropped an array type's length over this project's life; each
// time the report looked like this.
//
// These pin the message rather than the resolution, because the resolution has
// its own tests (`aurora-codegen/tests/const_array_length.rs`) and this is the
// part a human reads.

fn expects_both_lengths(errs: &[String], want: &str, got: &str) {
    assert!(
        errs.iter().any(|e| e.contains(want) && e.contains(got)),
        "the diagnostic must name BOTH lengths - want {want:?} and {got:?}, got {errs:?}"
    );
}

#[test]
fn a_length_mismatch_names_the_literal_length_it_expected() {
    let errs = errors("const T: [i64; 5] = [1, 2, 3]");
    expects_both_lengths(&errs, "[i64; 5]", "; 3]");
}

/// The case that regressed: the length is a CONST, so reporting it at all means
/// the const resolved.
#[test]
fn a_length_mismatch_resolves_a_const_length_before_reporting_it() {
    let errs = errors("const N: i64 = 4\nconst T: [str; N] = [\"a\", \"b\", \"c\"]");
    expects_both_lengths(&errs, "[str; 4]", "[str; 3]");
    assert!(
        !errs.iter().any(|e| e.contains("expected `[str]`")),
        "an unsized `[str]` means the const length was never resolved: {errs:?}"
    );
}

/// And an arithmetic const, which has to be folded first.
#[test]
fn a_length_mismatch_folds_an_arithmetic_const_length() {
    let errs = errors("const N: i64 = 4\nconst W: i64 = N * 2\nconst T: [i64; W] = [1, 2, 3]");
    expects_both_lengths(&errs, "[i64; 8]", "; 3]");
}

/// A correct table is silent, so the tests above are reporting a real mismatch
/// rather than a checker that complains about every array.
#[test]
fn a_correctly_sized_table_is_accepted() {
    assert!(errors("const N: i64 = 3\nconst T: [i64; N] = [1, 2, 3]").is_empty());
}

// --- naming a type that does not exist (E0315) --------------------------------
//
// The leniency contract above is about UNRESOLVED types - a name a module was
// handed by `use` and cannot see the definition of. It was never meant to cover
// a name that resolves to nothing anywhere, and it did: an undefined type became
// an opaque nominal that unified with itself, so `a: Nonexistent` was accepted
// and `fn takes(x: AlsoMissing)` produced no diagnostic at all. The errors that
// did appear read "expected `StillMissing`, found `{integer}`", which asserts
// the missing type exists.
//
// Both sides are pinned here, because a false error would fire on every generic
// parameter and every engine resource.

#[test]
fn an_undefined_type_is_an_error_in_every_position() {
    // One position per line, and each must be reported exactly once.
    for (src, name) in [
        ("struct S { a: Nope }", "Nope"),
        ("fn f(x: Nope) {}", "Nope"),
        ("fn f() -> Nope { 0 }", "Nope"),
        ("fn f() { let x: Nope = 0 }", "Nope"),
        ("struct S { a: [Nope; 4] }", "Nope"),
        ("struct S { a: (Nope, i64) }", "Nope"),
        ("fn f(x: &Nope) {}", "Nope"),
        ("fn f(x: &mut Nope) {}", "Nope"),
        ("struct W<T> { i: T }\nstruct S { a: W<Nope> }", "Nope"),
    ] {
        let errs = errors(src);
        let hits = errs
            .iter()
            .filter(|e| e.contains("unknown type") && e.contains(name))
            .count();
        assert_eq!(
            hits, 1,
            "in `{src}` expected one unknown-type error, got {errs:?}"
        );
    }
}

#[test]
fn a_type_parameter_is_not_an_undefined_type() {
    // The first false positive this produced, and the reason `enter_generics`
    // extends rather than replaces: an impl method has to see the impl's
    // parameter as well as its own.
    for src in [
        "fn id<T>(x: T) -> T { x }",
        "struct Pair<T> { a: T, b: T }",
        "struct P<T> { a: T }\nimpl<T> P<T> { fn first(self) -> T { self.a } }",
        "fn two<A, B>(a: A, b: B) -> A { a }",
    ] {
        let errs = errors(src);
        assert!(
            !errs.iter().any(|e| e.contains("unknown type")),
            "`{src}` reported a declared type parameter as unknown: {errs:?}"
        );
    }
}

#[test]
fn the_engine_s_own_types_are_not_undefined() {
    // These are provided by the language rather than the program, and the list
    // that says so lives in `aurora_ast::is_builtin_type` - one list, read by
    // this pass and by `aurora-check`. It was two, and the second was missing
    // Transform, Handle, Option, Result and Time.
    for name in [
        "i64",
        "f64",
        "str",
        "bool",
        "Vec3",
        "Quat",
        "Color",
        "Mat4",
        "Transform",
        "Time",
        "Tick",
        "Entity",
        "Handle",
    ] {
        let src = format!("fn f(x: {name}) {{}}");
        let errs = errors(&src);
        assert!(
            !errs.iter().any(|e| e.contains("unknown type")),
            "`{name}` is a language-provided type and was reported unknown: {errs:?}"
        );
    }
}

#[test]
fn one_typo_in_one_place_is_one_error() {
    // A struct field's type is converted by the collection pass and again when
    // the struct is used, so the naive version reported the same typo twice at
    // the same span.
    let errs = errors("struct S { a: Nope }\nfn f() { let s = S { a: 0 } }");
    let hits = errs.iter().filter(|e| e.contains("unknown type")).count();
    assert_eq!(hits, 1, "expected one error for one typo, got {errs:?}");
}

// --- reading a field that is not there (E0301) --------------------------------
//
// `ExprKind::Field` answered `Ty::Error` unconditionally with a note that field
// resolution would come later, so nothing about a dotted access was checked at
// all: `s.nonexistent` type-checked green and failed in the backend as "no field
// `nonexistent` in JIT" - no line, no column, and only if you ran it.

#[test]
fn reading_a_field_that_does_not_exist_is_an_error() {
    let errs = errors("struct S { a: i64 }\nfn f() { let s = S { a: 1 }\n println(str(s.b)) }");
    assert!(
        errs.iter().any(|e| e.contains("no field `b`")),
        "expected a missing-field error, got {errs:?}"
    );
}

#[test]
fn reading_a_field_through_a_reference_still_resolves() {
    // The game passes `&mut Session` everywhere, so a checker that only looked
    // at bare struct types would go quiet on nearly every real access.
    let errs = errors("struct S { a: i64 }\nfn f(s: &mut S) { println(str(s.b)) }");
    assert!(
        errs.iter().any(|e| e.contains("no field `b`")),
        "a field read through &mut was not checked: {errs:?}"
    );
}

#[test]
fn a_field_that_exists_is_not_reported_and_carries_its_type() {
    // Both halves: no false positive, and the field's TYPE flows out - a bool
    // field assigned to an i64 has to be caught by the mismatch, which only
    // works if the access answers something better than `Error`.
    let errs = errors("struct S { a: bool }\nfn f(s: &S) { let x: i64 = s.a }");
    assert!(
        !errs.iter().any(|e| e.contains("no field")),
        "a real field was reported missing: {errs:?}"
    );
    assert!(
        errs.iter().any(|e| e.contains("type mismatch")),
        "the field's type did not reach the let annotation: {errs:?}"
    );
}

#[test]
fn a_qualified_struct_literal_checks_its_fields() {
    // The fourth place that read a path by its last segment only. The flattener
    // mangles another module's struct to `m::S`, so `m::S { bogus: 1 }` missed
    // the table entirely and was accepted, while the identical same-module
    // literal was rejected.
    let errs = errors("mod m { struct S { a: i64 } }\nfn f() { let s = m::S { a: 1, bogus: 2 } }");
    assert!(
        errs.iter().any(|e| e.contains("no field `bogus`")),
        "a qualified struct literal went unchecked: {errs:?}"
    );
}

#[test]
fn a_tuple_index_is_left_alone() {
    // `.0` is a different lookup; judging it with the struct-field table would
    // reject every tuple in the language.
    let errs = errors("fn f() { let t = (1, 2)\n println(str(t.0)) }");
    assert!(
        !errs.iter().any(|e| e.contains("no field")),
        "tuple access was judged as a struct field: {errs:?}"
    );
}

#[test]
fn a_method_call_is_not_a_missing_field() {
    // `a.b(c)` is a Call whose callee is a Field. Judging that Field as a struct
    // member reports every method in the language as missing, which is exactly
    // what happened: the prelude's own examples lit up with `no field `scale` on
    // `Vec2``, `no field `intersects` on `Rect``, `no field `step` on
    // `Particle`` the moment field checking was switched on.
    let errs = errors(
        "struct S { a: i64 }\nimpl S { fn twice(self) -> i64 { self.a * 2 } }\n\
         fn f(s: &S) { println(str(s.twice())) }",
    );
    assert!(
        !errs.iter().any(|e| e.contains("no field")),
        "a method call was judged as a field read: {errs:?}"
    );
}

/// An inline builtin's RETURN TYPE is checked, because the table now carries it.
///
/// `char_at` answers the byte as an `i64`. The ABI declared every inline builtin
/// with `void` and no parameters, so the checker had no type for the call, and
/// `s + char_at(s, 0)` - a `str` plus an `i64` - type-checked leniently and
/// reached codegen, which emitted a pointer dereference of an integer. That is a
/// SEGFAULT from a program the compiler accepted, which is the class of bug the
/// one-builtin-table exists to make unspeakable.
#[test]
fn an_inline_builtin_result_is_typed() {
    let errs = errors("fn f(s: str) -> str { s + char_at(s, 0) }");
    assert!(
        errs.iter().any(|e| e.contains("str")),
        "concatenating a str with char_at's i64 must not check, got {errs:?}"
    );

    // The other direction, which matters as much: the ones that DO line up must
    // still be silent, or typing the table would have cost more than it bought.
    let ok = errors(
        "fn g(s: str) -> str {
            let n = len(s)
            let c = char_at(s, 0)
            let t = substr(s, 0, 1)
            let d = sqrt(4.0)
            if starts_with(s, \"x\") { }
            t + str(n) + str(c) + str(d)
         }",
    );
    assert!(ok.is_empty(), "correct uses must still check, got {ok:?}");
}

/// A `where` filter is an expression that RUNS, once per candidate row, and
/// until this test it was typechecked by NOTHING: `ExprKind::Query(_)` threw the
/// whole `QueryExpr` away, so no pass in this crate ever saw the filter.
///
/// It cost nothing while codegen also ignored the filter - an unchecked
/// expression that is never lowered is inert. Once codegen started lowering it,
/// the same expression went straight into the JIT unchecked, and
/// `for p in query<&Pos> where totally_undefined_fn(p.x) {}` made `aurorac
/// check` exit 0 with "no errors" and `aurorac run` exit 1 with "cannot find
/// function ... run `aurorac check` for the source location" - the compiler
/// telling the user to run the tool that had just approved the program. That is
/// the sentence rule 16 exists to make unspeakable.
#[test]
fn a_where_filter_is_typechecked() {
    let errs = errors(
        "component Pos { x: i64 }\nfn main() { for p in query<&Pos> where totally_undefined_fn(p.x) { } }",
    );
    assert!(
        errs.iter().any(|e| e.contains("totally_undefined_fn")),
        "a `where` filter was not typechecked at all; got {errs:?}"
    );
}
