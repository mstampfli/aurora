//! A generic's type argument may be an ARRAY, and monomorphization has to name it.
//!
//! Monomorphization keys every specialization on a type-argument NAME STRING -
//! `Inst`, `Wanted` and `mangle` all speak in strings - and `type_head` answered
//! `None` for any type that is not a path. An array argument was therefore never
//! named, never specialized and never emitted, so:
//!
//!   * `held([1, 2, 3])` failed with "cannot find function `held`" on a program
//!     `aurorac check` had just passed. The checker resolves the generic fine;
//!     only the monomorphizer could not name the type.
//!   * Naming the type was HALF the fix. With `type_head` naming arrays, the
//!     call specialized to `held$arr$3$i64` and then failed one step further
//!     along with "unknown struct `Held` in JIT", because the specialized body
//!     `Held { v: v }` asks `param_types` what `v` is and an array param was not
//!     recorded there either.
//!
//! Three places had to learn the same thing - `type_head`, `guess_type` (for a
//! call with no annotation) and `param_types` - which is the shape this file
//! shares with `const_array_length.rs`: an array's type is an expression hiding
//! inside a type, and each pass that walks types forgets it separately.
//!
//! The module's own doc comment had carried the admission from the start:
//! "Traits and array-of-`T` fields remain future work."

use aurora_parser::parse_str;

/// A user generic and the prelude's `Held`, each instantiated over an array.
///
/// `sum`/`first` read THROUGH the generic rather than reporting a length, so a
/// specialization that compiled but carried the wrong element type shows up as a
/// wrong number instead of passing.
const SRC: &str = r#"
struct Box<T> { v: T }

fn boxed<T>(v: T) -> Box<T> { Box { v: v } }

fn user_first() -> i64 {
    let b = boxed([11, 22, 33])
    b.v[0]
}

fn user_sum() -> i64 {
    let b = boxed([11, 22, 33])
    b.v[0] + b.v[1] + b.v[2]
}

// A nested array, so the recursive spelling is exercised: `[[i64; 2]; 2]` must
// not collide with `[i64; 2]`.
fn nested() -> i64 {
    let b = boxed([[1, 2], [3, 4]])
    b.v[1][0]
}

// Two DIFFERENT lengths of the same element type are two different types, and
// each needs its own specialization. One name for both would mean one of these
// reads the other's storage.
fn two_lengths() -> i64 {
    let a = boxed([1, 2])
    let b = boxed([5, 6, 7])
    a.v[1] + b.v[2]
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
fn a_user_generic_takes_an_array() {
    assert_eq!(
        call_in(SRC, "user_first"),
        11,
        "`Box<[i64; 3]>` lost its head"
    );
    assert_eq!(call_in(SRC, "user_sum"), 66, "its contents did not survive");
}

// THE PRELUDE'S `Held<[i64; 3]>` IS NOT TESTED HERE, and that is not a gap:
// `parse_str` compiles the source it is given and nothing else, so `held` is
// genuinely not defined in this harness - the first cut of this file asserted it
// anyway and failed with the very error the fix removes, which would have read
// as the fix not working. It is covered in `aurorac`'s `stdlib_behaviour.rs`,
// which exists to run the prelude through the real driver.

#[test]
fn an_array_of_arrays_is_its_own_type() {
    assert_eq!(
        call_in(SRC, "nested"),
        3,
        "`[[i64; 2]; 2]` collided with `[i64; 2]`"
    );
}

#[test]
fn two_lengths_are_two_specializations() {
    assert_eq!(
        call_in(SRC, "two_lengths"),
        9,
        "`[i64; 2]` and `[i64; 3]` shared a specialization"
    );
}
