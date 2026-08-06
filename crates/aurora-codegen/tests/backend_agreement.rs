//! Does the compiled backend compute what every other tool says it computes?
//!
//! Aurora has two execution engines. `aurora-codegen` is the one that ships, and
//! `aurora-interp` is a tool - but not only a tool: `aurora-net`'s client-side
//! prediction runs a game's step function through it while the server runs the
//! compiled one, so a disagreement between them is a game where the client and
//! the server see different worlds.
//!
//! There WAS a test claiming to compare them. It was
//! `recursion_fibonacci_matches_interpreter`, and it read:
//!
//! ```ignore
//! let interp = match aurora_interp_eval(&module, 20) { Some(v) => v, None => native };
//! assert_eq!(native, interp);
//! ```
//!
//! with `aurora_interp_eval` returning `None` unconditionally. The whole
//! assertion was `assert_eq!(native, native)` and could never have failed. It is
//! deleted; this replaces it.
//!
//! # Two properties this table must have, both learned the hard way here
//!
//! 1. **A snippet that does not PARSE fails.** Never skipped, never "no cases
//!    ran". A check that passes by not looking is the failure mode this repo has
//!    paid for twice.
//! 2. **Every case asserts a CONCRETE expected string**, not merely that the two
//!    agree. Two backends that are wrong together pass an agreement-only test -
//!    which is exactly how `i32`/`f32` width hides today, where both answer
//!    `2147483647 + 1 == 2147483648` and no differential test can see it.

use aurora_codegen::{build, BuildOpts, Profile};
use aurora_parser::parse_str;

/// One program, and the exact bytes it must print. `expect` is written in the
/// vocabulary of the LANGUAGE, not of either backend, so neither can define
/// itself correct.
struct Case {
    name: &'static str,
    src: &'static str,
    expect: &'static str,
}

/// Every construct the two backends were measured to disagree about, plus the
/// controls that prove each case is looking at the thing it names.
const CASES: &[Case] = &[
    // --- `..base` struct spread: the compiled backend silently zeroed every
    // field the literal did not write, so `Cfg { hp: 900, ..base }` came back
    // with dmg = 0 from a compiled program and dmg = 12 from every other tool.
    Case {
        name: "struct_base_spread",
        src: "struct Cfg { hp: i64, dmg: i64, speed: i64 }\n\
              fn main() {\n\
              \x20 let base = Cfg { hp: 100, dmg: 12, speed: 7 }\n\
              \x20 let boss = Cfg { hp: 900, ..base }\n\
              \x20 println(boss.hp)\n\
              \x20 println(boss.dmg)\n\
              \x20 println(boss.speed)\n\
              }",
        expect: "900\n12\n7\n",
    },
    // The control: with no `..base` and every field written, the same struct
    // still builds correctly. Without this the case above could pass by
    // copying the base over everything.
    Case {
        name: "struct_base_spread_control",
        src: "struct Cfg { hp: i64, dmg: i64, speed: i64 }\n\
              fn main() {\n\
              \x20 let base = Cfg { hp: 100, dmg: 12, speed: 7 }\n\
              \x20 let boss = Cfg { hp: 900, dmg: 1, speed: 2 }\n\
              \x20 println(boss.hp)\n\
              \x20 println(boss.dmg)\n\
              \x20 println(boss.speed)\n\
              \x20 println(base.dmg)\n\
              }",
        expect: "900\n1\n2\n12\n",
    },
    // A spread over a struct with an AGGREGATE field: the field is copied, not
    // aliased, so writing through one afterwards must not move the other.
    Case {
        name: "struct_base_spread_nested",
        src: "struct Inner { a: i64, b: i64 }\n\
              struct Outer { tag: i64, inner: Inner }\n\
              fn main() {\n\
              \x20 let base = Outer { tag: 1, inner: Inner { a: 5, b: 6 } }\n\
              \x20 let mut copy = Outer { tag: 2, ..base }\n\
              \x20 copy.inner.a = 99\n\
              \x20 println(copy.tag)\n\
              \x20 println(copy.inner.a)\n\
              \x20 println(base.inner.a)\n\
              }",
        expect: "2\n99\n5\n",
    },
    // --- declared field defaults. Their only effect used to be turning typeck's
    // E0302 "missing field" into a silent zero.
    Case {
        name: "struct_field_defaults",
        src: "struct Cfg { hp: i64 = 100, dmg: i64 = 12 }\n\
              fn main() {\n\
              \x20 let a = Cfg { hp: 900 }\n\
              \x20 println(a.hp)\n\
              \x20 println(a.dmg)\n\
              }",
        expect: "900\n12\n",
    },
    // --- `break <expr>` yielded a hardcoded 0 in compiled code.
    Case {
        name: "break_with_value",
        src: "fn main() {\n\
              \x20 let mut i = 0\n\
              \x20 let v = loop {\n\
              \x20   i += 1\n\
              \x20   if i == 3 { break 77 }\n\
              \x20 }\n\
              \x20 println(i)\n\
              \x20 println(v)\n\
              }",
        expect: "3\n77\n",
    },
    // The control: a `loop` whose `break` carries nothing still yields nothing,
    // and the loop still ran.
    Case {
        name: "break_without_value",
        src: "fn main() {\n\
              \x20 let mut i = 0\n\
              \x20 loop {\n\
              \x20   i += 1\n\
              \x20   if i == 4 { break }\n\
              \x20 }\n\
              \x20 println(i)\n\
              }",
        expect: "4\n",
    },
    // --- `unsafe { }` did not compile at all, in either position, although
    // every other walker in the tree has an arm for it.
    Case {
        name: "unsafe_block_value",
        src: "fn main() {\n let x = unsafe { 7 }\n println(x + 1)\n}",
        expect: "8\n",
    },
    Case {
        name: "unsafe_block_stmt",
        src: "fn main() {\n let mut x = 1\n unsafe { x = 7 }\n println(x)\n}",
        expect: "7\n",
    },
    // --- `bool`. The compiled backend printed 1/0 because `aurora-abi`, the
    // single source of truth, had no `print_bool` row and codegen lowered a
    // bool through `print_i64`.
    Case {
        name: "bool_print",
        src: "fn main() {\n\
              \x20 println(true)\n\
              \x20 println(false)\n\
              \x20 println(1 == 1)\n\
              \x20 println(1 == 2)\n\
              \x20 println(2 > 1)\n\
              }",
        expect: "true\nfalse\ntrue\nfalse\ntrue\n",
    },
    Case {
        name: "bool_to_string",
        src: "fn main() {\n println(str(1 == 1))\n println(len(str(1 == 1)))\n}",
        expect: "true\n4\n",
    },
    // --- `char` did not compile at all: literal, comparison, printing.
    Case {
        name: "char_print",
        src: "fn main() {\n let c = 'a'\n println(c)\n}",
        expect: "a\n",
    },
    Case {
        name: "char_compare",
        src: "fn main() {\n println('a' == 'a')\n println('a' == 'b')\n println('a' < 'b')\n}",
        expect: "true\nfalse\ntrue\n",
    },
    // --- aggregate equality typechecked, ran in the interpreter and refused to
    // compile in the JIT.
    Case {
        name: "struct_equality",
        src: "struct P { x: i64, y: i64 }\n\
              fn main() {\n\
              \x20 let a = P { x: 1, y: 2 }\n\
              \x20 let b = P { x: 1, y: 2 }\n\
              \x20 let c = P { x: 1, y: 3 }\n\
              \x20 println(a == b)\n\
              \x20 println(a == c)\n\
              \x20 println(a != c)\n\
              }",
        expect: "true\nfalse\ntrue\n",
    },
    Case {
        name: "tuple_equality",
        src: "fn main() {\n println((1, 2) == (1, 2))\n println((1, 2) == (1, 3))\n}",
        expect: "true\nfalse\n",
    },
    Case {
        name: "array_equality",
        src: "fn main() {\n\
              \x20 let a = [1, 2, 3]\n\
              \x20 let b = [1, 2, 3]\n\
              \x20 let c = [1, 2, 4]\n\
              \x20 println(a == b)\n\
              \x20 println(a == c)\n\
              }",
        expect: "true\nfalse\n",
    },
    // Enums compare per VARIANT: a narrow variant must never be compared on
    // payload slots it never wrote.
    Case {
        name: "enum_equality",
        src: "enum E { A, B(i64) }\n\
              fn main() {\n\
              \x20 println(E::A == E::A)\n\
              \x20 println(E::B(1) == E::B(1))\n\
              \x20 println(E::B(1) == E::B(2))\n\
              \x20 println(E::A == E::B(1))\n\
              }",
        expect: "true\ntrue\nfalse\nfalse\n",
    },
    // --- string ordering typechecked, ran in the interpreter, refused in the JIT.
    Case {
        name: "string_ordering",
        src: "fn main() {\n\
              \x20 println(\"abc\" < \"abd\")\n\
              \x20 println(\"abd\" < \"abc\")\n\
              \x20 println(\"abc\" <= \"abc\")\n\
              \x20 println(\"b\" > \"a\")\n\
              }",
        expect: "true\nfalse\ntrue\ntrue\n",
    },
    // --- `as` casts: no interpreter arm at all, so every cast was
    // "unsupported expression: cast" while the JIT compiled them.
    Case {
        name: "cast_float_to_int",
        src: "fn main() {\n println(3.7 as i64)\n println(-3.7 as i64)\n}",
        expect: "3\n-3\n",
    },
    Case {
        name: "cast_int_to_float",
        src: "fn main() { println(300 as f64) }",
        expect: "300.0\n",
    },
    // Saturating, not wrapping, not trapping: the rule Cranelift's
    // `fcvt_to_sint_sat` follows, now written down for both backends.
    Case {
        name: "cast_float_to_int_saturates",
        src: "fn main() { println(1.0e30 as i64) }",
        expect: "9223372036854775807\n",
    },
    Case {
        name: "cast_bool_to_int",
        src: "fn main() {\n println(true as i64)\n println(false as i64)\n}",
        expect: "1\n0\n",
    },
    // --- unary negation and `abs` at i64::MIN. The interpreter holds i128 and
    // answered a value no i64 can hold.
    Case {
        name: "negate_i64_min",
        src: "fn main() {\n let n = -9223372036854775807 - 1\n println(-n)\n}",
        expect: "-9223372036854775808\n",
    },
    Case {
        name: "abs_i64_min",
        src: "fn main() {\n let n = -9223372036854775807 - 1\n println(abs(n))\n}",
        expect: "-9223372036854775808\n",
    },
    // --- `clamp` on integers returned a float in the interpreter and an integer
    // in the JIT, while `min`/`max` in the same match agreed.
    Case {
        name: "clamp_integers",
        src: "fn main() {\n\
              \x20 println(clamp(9, 0, 5))\n\
              \x20 println(clamp(-9, 0, 5))\n\
              \x20 println(clamp(3, 0, 5))\n\
              \x20 println(min(9, 5))\n\
              \x20 println(max(9, 5))\n\
              }",
        expect: "5\n0\n3\n5\n9\n",
    },
    // --- `len` of a string: bytes in the JIT, chars in the interpreter, and the
    // doc row said neither. BYTES is the decision, because that is what the
    // compiled backend, `json_len`, `char_at` and `substr` already mean.
    Case {
        name: "len_of_a_string_is_bytes",
        src: "fn main() {\n\
              \x20 println(len(\"abc\"))\n\
              \x20 println(len(\"héllo\"))\n\
              \x20 println(len(\"日本\"))\n\
              }",
        expect: "3\n6\n6\n",
    },
    // --- `defer` was a hard backend error, so a keyword with its own grammar
    // production could not appear in any compiled program.
    Case {
        name: "defer_runs_at_scope_exit_lifo",
        src: "fn main() {\n\
              \x20 defer println(1)\n\
              \x20 defer println(2)\n\
              \x20 println(3)\n\
              }",
        expect: "3\n2\n1\n",
    },
    // --- `?` had no interpreter arm.
    Case {
        name: "try_propagates",
        src: "enum R { Ok(i64), Err(i64) }\n\
              fn half(n: i64) -> R { if n == 0 { R::Err(9) } else { R::Ok(n / 2) } }\n\
              fn twice(n: i64) -> R {\n\
              \x20 let a = half(n)?\n\
              \x20 R::Ok(a * 2)\n\
              }\n\
              fn main() {\n\
              \x20 match twice(10) { R::Ok(v) => println(v), R::Err(e) => println(e) }\n\
              \x20 match twice(0) { R::Ok(v) => println(v), R::Err(e) => println(e) }\n\
              }",
        expect: "10\n9\n",
    },
];

// --- the harness ----------------------------------------------------------

/// Compiled-program output is captured at the ONE place every byte of it goes
/// through - the runtime's print functions - because redirecting fd 1 would be
/// process-global and would eat the other tests in this binary as well. The
/// capture is global, so the two backends' runs are serialized against it.
fn capture_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn parsed(case: &Case) -> aurora_parser::ast::Module {
    let (module, diags) = parse_str(case.src);
    // A snippet that does not PARSE FAILS. It is never skipped and never
    // silently counted as agreement.
    assert!(
        !diags.iter().any(|d| d.is_error()),
        "case `{}` does not parse:\n{}\n{:?}",
        case.name,
        case.src,
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    module
}

/// Run `main` through the compiled backend and return everything it printed.
fn jit_output(case: &Case, module: &aurora_parser::ast::Module, opts: &BuildOpts) -> String {
    let _g = capture_lock();
    let jit = build_or_fail(case, module, opts);
    assert!(
        jit.failures().is_empty(),
        "case `{}`: the compiled backend refused to lower {:?}",
        case.name,
        jit.failures()
    );
    assert!(
        jit.compiled("main"),
        "case `{}`: `main` did not compile to native code: {:?}",
        case.name,
        jit.compile_error("main")
    );
    assert!(
        aurora_runtime::capture_start(),
        "another capture was already running"
    );
    let called = jit.call_i64("main", &[]);
    let out = aurora_runtime::capture_take().expect("a capture was started");
    called.unwrap_or_else(|e| panic!("case `{}`: native error: {e}", case.name));
    out
}

fn build_or_fail(
    case: &Case,
    module: &aurora_parser::ast::Module,
    opts: &BuildOpts,
) -> aurora_codegen::Jit {
    aurora_codegen::build_with(module, opts)
        .unwrap_or_else(|e| panic!("case `{}`: codegen failed: {e}", case.name))
}

/// Run `main` through the tree-walking backend and return everything it printed.
fn interp_output(case: &Case, module: &aurora_parser::ast::Module) -> String {
    let (result, out) = aurora_interp::run(module, "main");
    result.unwrap_or_else(|e| panic!("case `{}`: interpreter error: {e}", case.name));
    out
}

#[test]
fn the_two_backends_agree_and_both_are_right() {
    assert!(!CASES.is_empty(), "the agreement table is empty");
    let mut failures = Vec::new();
    for case in CASES {
        let module = parsed(case);
        let jit = jit_output(case, &module, &BuildOpts::release());
        let interp = interp_output(case, &module);
        if jit != case.expect {
            failures.push(format!(
                "{}: the COMPILED backend printed {jit:?}, the language says {:?}",
                case.name, case.expect
            ));
        }
        if interp != case.expect {
            failures.push(format!(
                "{}: the INTERPRETER printed {interp:?}, the language says {:?}",
                case.name, case.expect
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} backend disagreement(s):\n  {}",
        failures.len(),
        failures.join("\n  ")
    );
}

/// The same table under a Debug build. A profile changes COST, never MEANING,
/// and this is the check that says so: every case must print exactly the same
/// bytes with `opt_level = none` and Cranelift's verifier on.
///
/// It also runs the verifier over every lowering in the table, which is how a
/// malformed block or an undominated value gets caught here rather than as a
/// wrong answer somewhere else.
#[test]
fn a_debug_build_computes_exactly_what_a_release_build_computes() {
    for case in CASES {
        let module = parsed(case);
        let release = jit_output(case, &module, &BuildOpts::release());
        let debug = jit_output(case, &module, &BuildOpts::debug());
        assert_eq!(
            release, debug,
            "case `{}`: a Debug build printed {debug:?} and a Release build {release:?}. \
             A profile changes COST, never MEANING.",
            case.name
        );
        assert_eq!(release, case.expect, "case `{}`", case.name);
    }
}

/// `is_debug()` folds at compile time, and `debug_assert(cond)` does not even
/// EVALUATE its argument in a Release build.
///
/// The second half is what makes `debug_assert` different from `assert`, and it
/// is stated in a vocabulary the backend does not own: the argument is a call
/// that PRINTS, so "was it evaluated" is observable from the output.
#[test]
fn the_profile_is_visible_to_the_program_and_debug_assert_is_free() {
    let src = "fn loud() -> bool {\n println(\"evaluated\")\n true\n}\n\
               fn main() {\n println(is_debug())\n debug_assert(loud())\n}";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()), "the probe must parse");
    let case = Case {
        name: "profile_surface",
        src,
        expect: "",
    };
    let release = jit_output(&case, &module, &BuildOpts::release());
    assert_eq!(
        release, "false\n",
        "a Release build must answer is_debug() = false AND must not evaluate \
         debug_assert's argument (which prints when it runs)"
    );
    let debug = jit_output(&case, &module, &BuildOpts::debug());
    assert_eq!(
        debug, "true\nevaluated\n",
        "a Debug build must answer is_debug() = true and must evaluate the assertion"
    );
}

/// The one thing about a profile that IS allowed to differ: signed overflow.
///
/// Release wraps, which is the documented two's-complement semantics; Debug
/// aborts. The wrapping half runs in-process; the aborting half cannot, because
/// `fatal()` exits 101 and would take this binary with it, so it runs in a child
/// through `aurora-fault`.
#[test]
fn release_wraps_on_overflow() {
    let src = "fn main() {\n let n = 9223372036854775807\n println(n + 1)\n}";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()), "the probe must parse");
    let case = Case {
        name: "overflow_wraps",
        src,
        expect: "-9223372036854775808\n",
    };
    let out = jit_output(&case, &module, &BuildOpts::release());
    assert_eq!(out, "-9223372036854775808\n");
}

#[test]
fn a_debug_build_aborts_on_signed_overflow() {
    aurora_fault::run("backend_agreement_faults", "debug_overflow").aborted_with("overflow");
}

/// A `match` that matches nothing must ABORT.
///
/// It used to fall through silently in compiled code with the result defined as
/// zero, and the program CARRIED ON - the dangerous half of the missing
/// exhaustiveness check, and the half the interpreter never had (it raised "no
/// match arm matched the value").
#[test]
fn a_match_that_matches_nothing_aborts_instead_of_continuing() {
    aurora_fault::run("backend_agreement_faults", "non_exhaustive_match").aborted_with("match");
}

/// The child side of the two aborting cases above.
#[test]
fn backend_agreement_faults() {
    aurora_fault::dispatch(&[
        ("debug_overflow", || {
            let src = "fn main() {\n let n = 9223372036854775807\n println(n + 1)\n}";
            let (module, _) = parse_str(src);
            let jit = aurora_codegen::build_with(&module, &BuildOpts::debug()).expect("codegen");
            let _ = jit.call_i64("main", &[]);
        }),
        ("non_exhaustive_match", || {
            let src = "enum E { A, B }\n\
                       fn pick(e: E) -> i64 { match e { E::A => 1 } }\n\
                       fn main() { println(pick(E::B))  println(999) }";
            let (module, _) = parse_str(src);
            let jit = build(&module).expect("codegen");
            let _ = jit.call_i64("main", &[]);
        }),
    ]);
}

/// An entity handle prints as its handle, not as a decorated name: the JIT
/// printed `0` and the interpreter `Entity#0` for the same program.
///
/// Not in the table above, and for a reason worth stating: the world is global
/// and this binary runs many programs, so WHICH handle a spawn returns depends
/// on how many entities were spawned before it. The assertion is therefore about
/// the FORM - a bare integer - which `Entity#0` fails, plus agreement between the
/// two backends on the same run. It cannot pass by not looking: `parse::<i64>()`
/// rejects the old rendering outright.
#[test]
fn an_entity_prints_as_its_handle_not_a_decorated_name() {
    let case = Case {
        name: "entity_print",
        src: "component Pos { x: i64 }\n\
              fn main() {\n\
              \x20 let e = spawn(Pos { x: 1 })\n\
              \x20 println(e)\n\
              }",
        expect: "",
    };
    let module = parsed(&case);
    let jit = jit_output(&case, &module, &BuildOpts::release());
    let interp = interp_output(&case, &module);
    assert!(
        jit.trim().parse::<i64>().is_ok(),
        "the compiled backend must print a bare handle, got {jit:?}"
    );
    assert!(
        interp.trim().parse::<i64>().is_ok(),
        "the interpreter must print a bare handle, not a decorated name, got {interp:?}"
    );
    assert_eq!(jit, interp, "the two backends must print the same handle");
}

/// A default `BuildOpts` is a Release build. Stated as a test because the
/// default is what `aurorac run`, every other crate's `build()` call and every
/// test in this repo gets, and a silent change of it would change what ships.
#[test]
fn the_default_profile_is_release() {
    assert_eq!(BuildOpts::default().profile, Profile::Release);
    assert!(!BuildOpts::default().is_debug());
    assert!(BuildOpts::debug().is_debug());
}
