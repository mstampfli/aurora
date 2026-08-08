//! A path that reaches THROUGH a submodule keeps the name hanging off the item.
//!
//! Flattening rewrites a path that reaches into a submodule so it matches the
//! mangled definition: inside `outer`, `inner::score` names `outer::inner::score`.
//! It did that by joining every segment and truncating the path to one, which is
//! right for a function and destroys anything named THROUGH an item:
//!
//!     mod outer {
//!         mod inner { enum Deep { Near, Far } fn score(d: Deep) -> i64 { .. } }
//!         fn call() -> i64 { inner::score(inner::Deep::Near) }
//!     }
//!
//! `inner::Deep::Near` collapsed into the single identifier
//! `outer::inner::Deep::Near`, so the variant stopped being a variant and the
//! checker reported it as an undefined bare name - "not a local, parameter,
//! const, or import". The definition is mangled to `outer::inner::Deep`, and the
//! variant has to stay a segment of its own.
//!
//! What made it hard to see from the outside: `inner::score(..)` beside it
//! compiled, and so did the very same enum named in full from outside the module
//! (`outer::inner::Deep::Far`), because a path written at the top level is never
//! rewritten at all. Only reaching a variant DOWN into a submodule was broken.
//!
//! The sibling-item branch of the same function already had this right, and its
//! comment says why: "the definition was mangled to `prefix::E`, so only the
//! first segment moves; the rest stays a separate segment". Two rules for
//! reading one path, in one function, ten lines apart.

use aurora_parser::parse_str;

const SRC: &str = r#"
mod outer {
    mod inner {
        enum Deep { Near, Far }

        fn score(d: Deep) -> i64 {
            match d {
                Deep::Near => 3,
                Deep::Far => 7,
            }
        }

        fn near() -> Deep { Deep::Near }
    }

    mod mid {
        mod bottom {
            enum Two { A, B }

            fn pick(t: Two) -> i64 {
                match t {
                    Two::A => 11,
                    Two::B => 13,
                }
            }
        }
    }

    // A sibling enum, reached without going through a module at all. This branch
    // was always right; it is here so a fix to the one below cannot break it.
    enum Near { Yes, No }

    fn sibling(n: Near) -> i64 {
        match n {
            Near::Yes => 1,
            Near::No => 0,
        }
    }

    // THE REPRO: a variant reached through a submodule.
    fn variant_through_a_submodule() -> i64 {
        inner::score(inner::Deep::Near)
    }

    // A FUNCTION reached through a submodule, which always worked.
    fn function_through_a_submodule() -> i64 {
        inner::score(inner::near())
    }

    // Two modules down, so the walk has to keep going while the segments are
    // modules and stop at the item.
    fn variant_two_modules_down() -> i64 {
        mid::bottom::pick(mid::bottom::Two::B)
    }

    fn sibling_variant() -> i64 {
        sibling(Near::Yes)
    }
}

// The same enums named in FULL from outside, which is the path a top-level item
// writes and the flattener never touches.
fn from_outside() -> i64 {
    outer::inner::score(outer::inner::Deep::Far)
}

fn from_outside_two_down() -> i64 {
    outer::mid::bottom::pick(outer::mid::bottom::Two::A)
}

fn variant_through_a_submodule() -> i64 {
    outer::variant_through_a_submodule()
}

fn function_through_a_submodule() -> i64 {
    outer::function_through_a_submodule()
}

fn variant_two_modules_down() -> i64 {
    outer::variant_two_modules_down()
}

fn sibling_variant() -> i64 {
    outer::sibling_variant()
}
"#;

/// Compile once per case on its own thread, matching the other codegen tests:
/// the runtime's world and clocks are per-thread, so no case can be affected by
/// the order the harness picks.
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
fn a_variant_reached_through_a_submodule_is_still_a_variant() {
    assert_eq!(
        call("variant_through_a_submodule"),
        3,
        "`inner::Deep::Near` collapsed into one identifier and stopped resolving"
    );
    assert_eq!(
        call("variant_two_modules_down"),
        13,
        "the walk has to consume every leading segment that names a module"
    );
}

#[test]
fn a_function_reached_through_a_submodule_still_resolves() {
    // The half that always worked, and the half a fix to the above could break:
    // for a function there is nothing after the item, so the whole path is the
    // name.
    assert_eq!(call("function_through_a_submodule"), 3);
}

#[test]
fn a_sibling_enums_variant_still_resolves() {
    assert_eq!(call("sibling_variant"), 1);
}

#[test]
fn the_same_variants_named_in_full_from_outside_still_resolve() {
    assert_eq!(call("from_outside"), 7);
    assert_eq!(call("from_outside_two_down"), 11);
}
