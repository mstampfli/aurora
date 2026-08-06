//! `match` must cover every case, name real variants, and bind payloads at
//! their declared types.
//!
//! Every RED test here is a program that `aurorac check` reported "no errors"
//! for, and that then did one of these at run time: answered 0 for the missing
//! case, did NOTHING at all in statement position, matched a different enum's
//! variant on tag index alone, read 32 KB past the value, or crashed cranelift
//! with no source location.
//!
//! The CONTROL half is not decoration. Widening a checker is how it starts
//! refusing correct programs, and this pass could pass every RED test by
//! refusing every `match` in the language - so the shapes that must STILL check
//! clean are tested at least as carefully as the ones that must not.

use aurora_parser::parse_str;
use aurora_typeck::check_types;

fn diags(src: &str) -> Vec<String> {
    let (module, pdiags) = parse_str(src);
    assert!(
        !pdiags.iter().any(|d| d.is_error()),
        "parse error in test source: {:?}",
        pdiags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    check_types(&module)
        .iter()
        .map(|d| {
            let labels: Vec<&str> = d.labels.iter().map(|l| l.message.as_str()).collect();
            format!(
                "{} {} | {}",
                d.code.clone().unwrap_or_default(),
                d.message,
                labels.join("; ")
            )
        })
        .collect()
}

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
        .map(|d| {
            let labels: Vec<&str> = d.labels.iter().map(|l| l.message.as_str()).collect();
            format!(
                "{} {} | {}",
                d.code.clone().unwrap_or_default(),
                d.message,
                labels.join("; ")
            )
        })
        .collect()
}

fn has(errs: &[String], code: &str) -> bool {
    errs.iter().any(|e| e.starts_with(code))
}

const PHASE: &str = "enum Phase { Idle, Ready, Done }\n";

// ---------------------------------------------------------------------------
// RED: what used to check clean
// ---------------------------------------------------------------------------

/// The item AUDIT 13 names. `match p { Phase::Idle => 1, Phase::Done => 3 }`
/// checked clean and answered 1 / 0 / 3 - the missing variant silently became a
/// zero, because codegen's `tr_match` defines its result to `zero_scalar` when
/// nothing matched.
#[test]
fn a_missing_variant_is_refused() {
    let errs = errors(&format!(
        "{PHASE}fn label(p: Phase) -> i64 {{ match p {{ Phase::Idle => 1, Phase::Done => 3 }} }}"
    ));
    assert!(has(&errs, "E0318"), "got: {errs:?}");
    assert!(
        errs.iter().any(|e| e.contains("Phase")),
        "the diagnostic must name the type: {errs:?}"
    );
}

/// The witness has to say WHICH case, or the message is "something is missing"
/// and the author has to work it out.
#[test]
fn the_diagnostic_names_the_uncovered_value() {
    let (module, _) = parse_str(&format!(
        "{PHASE}fn label(p: Phase) -> i64 {{ match p {{ Phase::Idle => 1, Phase::Done => 3 }} }}"
    ));
    let labels: Vec<String> = check_types(&module)
        .iter()
        .flat_map(|d| d.labels.iter().map(|l| l.message.clone()))
        .collect();
    assert!(
        labels.iter().any(|l| l.contains("Phase::Ready")),
        "no witness naming Phase::Ready: {labels:?}"
    );
}

/// In STATEMENT position the missing variant is not even a wrong number: the
/// phase silently does nothing. This is the poly-souls phase model the audit
/// item names, so it gets its own test rather than being assumed to follow.
#[test]
fn a_missing_variant_in_statement_position_is_refused() {
    let errs = errors(&format!(
        "{PHASE}fn go(p: Phase) {{ match p {{ Phase::Idle => println(\"idle\"), Phase::Done => println(\"done\") }} }}"
    ));
    assert!(has(&errs, "E0318"), "got: {errs:?}");
}

/// A pattern naming ANOTHER enum's variant compiled and MATCHED, because the
/// backend compared tag INDEX only: `Color::Green` (index 1) swallowed
/// `Phase::Ready`. The interpreter compares the enum too, so the two backends
/// disagreed about the same program.
#[test]
fn a_cross_enum_arm_is_refused() {
    let errs = errors(&format!(
        "{PHASE}enum Color {{ Red, Green, Blue }}\n\
         fn label(p: Phase) -> i64 {{ match p {{ Color::Green => 111, Phase::Idle => 1, Phase::Ready => 2, Phase::Done => 3 }} }}"
    ));
    assert!(has(&errs, "E0321"), "got: {errs:?}");
}

/// A typo'd variant reached the backend and died there as "non-enum variant
/// pattern in JIT" - a bare string with no line and no column.
#[test]
fn a_typod_variant_is_refused() {
    let errs = errors(&format!(
        "{PHASE}fn label(p: Phase) -> i64 {{ match p {{ Phase::Redy => 2, _ => 0 }} }}"
    ));
    assert!(has(&errs, "E0321"), "got: {errs:?}");
}

/// A variant pattern with more elements than the variant has fields emitted an
/// UNBOUNDED out-of-bounds read: `E::One(a,b,c,d)` on a one-field variant
/// printed a different number every run, and 4096 elements still checked clean.
#[test]
fn a_pattern_longer_than_its_variant_is_refused() {
    let errs = errors(
        "enum E { One(i64), Zero }\n\
         fn f(e: E) -> i64 { match e { E::One(a, b, c, d) => a + b + c + d, E::Zero => 0 } }",
    );
    assert!(has(&errs, "E0322"), "got: {errs:?}");
}

/// The opposite shape error: a bare path where the variant has a payload, and a
/// tuple pattern where it has none.
#[test]
fn a_pattern_of_the_wrong_shape_is_refused() {
    let errs = errors(
        "enum E { One(i64), Zero }\nfn f(e: E) -> i64 { match e { E::One => 1, E::Zero => 0 } }",
    );
    assert!(
        has(&errs, "E0322"),
        "bare path on a tuple variant: {errs:?}"
    );

    let errs = errors(
        "enum E { One(i64), Zero }\n\
         fn f(e: E) -> i64 { match e { E::One(a) => a, E::Zero(x) => x } }",
    );
    assert!(
        has(&errs, "E0322"),
        "tuple pattern on a unit variant: {errs:?}"
    );
}

/// A bare single-segment arm parses as an irrefutable BINDING, so the first arm
/// swallows every variant: `match p { Idle => 1, Ready => 2, Done => 3 }` answered
/// 1 for `Phase::Done`. It reads as a variant pattern and behaves as `_`.
#[test]
fn a_bare_name_that_is_a_variant_is_refused() {
    let errs = errors(&format!(
        "{PHASE}fn label(p: Phase) -> i64 {{ match p {{ Idle => 1, Ready => 2, Done => 3 }} }}"
    ));
    assert!(has(&errs, "E0321"), "got: {errs:?}");
    assert!(
        errs.iter().any(|e| e.contains("Phase::Idle")),
        "the diagnostic must show the qualified form to write: {errs:?}"
    );
}

/// A payload bound at the WRONG type crashed cranelift with
/// "declared type of variable var2 doesn't match type of value v13" and no
/// source location, because typeck gave every payload a fresh variable.
#[test]
fn a_payload_is_bound_at_its_declared_type() {
    let errs = errors(
        "enum Val { F(f64), I(i64) }\n\
         fn f(v: Val) -> i64 { match v { Val::F(x) => x, Val::I(y) => y } }",
    );
    assert!(
        !errs.is_empty(),
        "an f64 payload returned as i64 must be an error"
    );
}

/// `match (a, b)` over two enums is a MATRIX question. A flat variant-set check
/// would call this exhaustive - both enums' variants all appear - and the
/// program then dies in the JIT as "unsupported match pattern".
#[test]
fn a_tuple_of_enums_is_judged_pairwise() {
    let src = "enum A { X, Y }\nenum B { P, Q }\n\
        fn f(a: A, b: B) -> i64 { match (a, b) { (A::X, B::P) => 1, (A::Y, B::Q) => 2 } }";
    let errs = errors(src);
    assert!(has(&errs, "E0318"), "got: {errs:?}");

    // All four pairs present: exhaustive, and it must NOT be reported.
    let ok = errors(
        "enum A { X, Y }\nenum B { P, Q }\n\
         fn f(a: A, b: B) -> i64 { match (a, b) { (A::X, B::P) => 1, (A::X, B::Q) => 2, (A::Y, B::P) => 3, (A::Y, B::Q) => 4 } }",
    );
    assert!(
        ok.is_empty(),
        "a complete pair matrix must be accepted: {ok:?}"
    );
}

/// A NESTED variant pattern: the outer variants are all present, the gap is one
/// level down. A top-level count cannot see this.
#[test]
fn a_nested_variant_gap_is_found() {
    let src = "enum Dir { N, S }\nenum Ev { Hit(Dir), Miss }\n\
        fn f(e: Ev) -> i64 { match e { Ev::Hit(Dir::N) => 1, Ev::Miss => 0 } }";
    let errs = errors(src);
    assert!(has(&errs, "E0318"), "got: {errs:?}");
}

/// `match b { true => 1 }` fell through to 0.
#[test]
fn a_bool_match_must_cover_both() {
    let errs = errors("fn f(b: bool) -> i64 { match b { true => 1 } }");
    assert!(has(&errs, "E0318"), "got: {errs:?}");

    let ok = errors("fn f(b: bool) -> i64 { match b { true => 1, false => 0 } }");
    assert!(ok.is_empty(), "both arms present: {ok:?}");
}

/// A GUARDED arm never contributes coverage: every variant was present, each
/// with `if n > 0`, and `label(Phase::Ready, -5)` answered 0.
#[test]
fn a_guarded_arm_does_not_count_as_coverage() {
    let errs = errors(&format!(
        "{PHASE}fn label(p: Phase, n: i64) -> i64 {{ match p {{ Phase::Idle if n > 0 => 1, Phase::Ready if n > 0 => 2, Phase::Done if n > 0 => 3 }} }}"
    ));
    assert!(has(&errs, "E0318"), "got: {errs:?}");

    // The same arms plus an unguarded catch-all ARE exhaustive.
    let ok = errors(&format!(
        "{PHASE}fn label(p: Phase, n: i64) -> i64 {{ match p {{ Phase::Idle if n > 0 => 1, _ => 0 }} }}"
    ));
    assert!(ok.is_empty(), "a guard plus a catch-all: {ok:?}");
}

/// An unreachable arm: a duplicate, and one placed after a wildcard.
#[test]
fn an_unreachable_arm_is_reported() {
    let ds = diags(&format!(
        "{PHASE}fn label(p: Phase) -> i64 {{ match p {{ Phase::Idle => 1, Phase::Idle => 99, Phase::Ready => 2, Phase::Done => 3 }} }}"
    ));
    assert!(has(&ds, "E0319"), "duplicate arm: {ds:?}");

    let ds = diags(&format!(
        "{PHASE}fn label(p: Phase) -> i64 {{ match p {{ _ => 0, Phase::Idle => 1 }} }}"
    ));
    assert!(has(&ds, "E0319"), "arm after a wildcard: {ds:?}");
}

/// `let Phase::Idle = p` checked clean and died as "unsupported let-pattern in
/// JIT".
#[test]
fn a_refutable_let_is_refused() {
    let errs = errors(&format!("{PHASE}fn f(p: Phase) {{ let Phase::Idle = p }}"));
    assert!(has(&errs, "E0323"), "got: {errs:?}");
}

// ---------------------------------------------------------------------------
// THE CHECK MUST NOT PASS BY NOT LOOKING
// ---------------------------------------------------------------------------
//
// The check fires only when the scrutinee's type resolves. "Silent when the
// type is unknown" is exactly the check-that-skips failure, so every SHAPE the
// type can arrive through gets a deliberately non-exhaustive match. If one of
// these stops resolving, this test fails rather than the check quietly
// covering less.

#[test]
fn every_scrutinee_shape_resolves() {
    let cases: &[(&str, &str)] = &[
        ("parameter", "fn f(p: Phase) -> i64 { match p { Phase::Idle => 1 } }"),
        (
            "annotated let",
            "fn mk() -> Phase { Phase::Idle }\nfn f() -> i64 { let p: Phase = mk() \n match p { Phase::Idle => 1 } }",
        ),
        (
            "call result",
            "fn mk() -> Phase { Phase::Idle }\nfn f() -> i64 { match mk() { Phase::Idle => 1 } }",
        ),
        (
            "struct field",
            "struct S { p: Phase }\nfn f(s: S) -> i64 { match s.p { Phase::Idle => 1 } }",
        ),
        (
            "self in an impl",
            "impl Phase { fn n(self) -> i64 { match self { Phase::Idle => 1 } } }",
        ),
        ("shared reference", "fn f(p: &Phase) -> i64 { match p { Phase::Idle => 1 } }"),
        (
            "array element",
            "fn f(a: [Phase; 3]) -> i64 { match a[0] { Phase::Idle => 1 } }",
        ),
        (
            "for binding",
            "fn f(a: [Phase; 3]) { for p in a { match p { Phase::Idle => 1 } } }",
        ),
        (
            "enum payload",
            "enum Box2 { Of(Phase) }\nfn f(b: Box2) -> i64 { match b { Box2::Of(p) => match p { Phase::Idle => 1 } } }",
        ),
    ];
    for (what, body) in cases {
        let errs = errors(&format!("{PHASE}{body}"));
        assert!(
            has(&errs, "E0318"),
            "the scrutinee arriving through a {what} did not resolve, so the check silently \
             covered nothing there: {errs:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// CONTROL: correct programs that must still check clean
// ---------------------------------------------------------------------------

#[test]
fn an_exhaustive_match_over_every_variant_shape_is_accepted() {
    let errs = errors(
        "enum Ev { Hit { dmg: i64 }, Shot(i64, i64), Miss }\n\
         fn f(e: Ev) -> i64 { match e { Ev::Hit { dmg } => dmg, Ev::Shot(a, b) => a + b, Ev::Miss => 0 } }",
    );
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");
}

/// A fully correct, fully exhaustive program was REFUSED because a struct
/// variant literal was typed as its own VARIANT name rather than as the enum:
/// "expected `Ev`, found `Hit`".
#[test]
fn a_struct_variant_literal_has_the_enums_type() {
    let errs = errors(
        "enum Ev { Hit { dmg: i64 }, Miss }\n\
         fn take(e: Ev) -> i64 { match e { Ev::Hit { dmg } => dmg, Ev::Miss => 0 } }\n\
         fn main() { let n = take(Ev::Hit { dmg: 9 }) }",
    );
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");
}

#[test]
fn a_wildcard_or_binding_arm_closes_any_match() {
    let errs = errors(&format!(
        "{PHASE}fn f(p: Phase) -> i64 {{ match p {{ Phase::Idle => 1, _ => 0 }} }}"
    ));
    assert!(errs.is_empty(), "wildcard: {errs:?}");

    let errs = errors("fn f(n: i64) -> i64 { match n { 0 => 1, other => other } }");
    assert!(errs.is_empty(), "binding over an open space: {errs:?}");
}

/// A generic enum at two instantiations - examples/generic_enum.aur's shape.
#[test]
fn a_generic_enum_is_exhaustive_at_each_instantiation() {
    let errs = errors(
        "enum Opt<T> { Some(T), None }\n\
         fn first_even(n: i64) -> Opt<i64> { if n - (n / 2) * 2 == 0 { Opt::Some(n) } else { Opt::None } }\n\
         fn half(n: i64) -> Opt<f64> { if n > 0 { Opt::Some((n as f64) / 2.0) } else { Opt::None } }\n\
         fn main() {\n\
           let a: Opt<i64> = first_even(8)\n\
           let b: Opt<f64> = half(7)\n\
           match a { Opt::Some(x) => println(x), Opt::None => println(-1) }\n\
           match b { Opt::Some(y) => println(y), Opt::None => println(-1.0) }\n\
         }",
    );
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");
}

/// `match self` inside an impl - examples/showcase.aur's shape. Without `Self`
/// resolution the scrutinee has no type and the whole pass is silent here.
#[test]
fn match_self_in_an_impl_is_accepted_when_exhaustive() {
    let errs = errors(
        "enum Shape { Circle(i64), Rect(i64, i64) }\n\
         impl Shape { fn area(self) -> i64 { match self { Shape::Circle(r) => 3 * r * r, Shape::Rect(w, h) => w * h } } }",
    );
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");
}

/// A `match` on a type the checker does not model must produce NOTHING - that
/// is the leniency the crate's whole strategy rests on.
#[test]
fn an_unmodelled_scrutinee_is_left_alone() {
    let errs = errors("fn f(t: Transform) -> i64 { match t { _ => 0 } }");
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");
}
