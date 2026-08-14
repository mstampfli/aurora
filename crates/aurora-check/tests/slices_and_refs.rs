//! A `[T]` slice and a `&T` reference both name storage they do not own, so
//! both are refused where the storage cannot follow them.
//!
//! Every test here states the rule in the SPEC's vocabulary - "a slice borrows",
//! "a reference is a parameter form" - and never asks the implementation what it
//! thinks the rule is. Each refusal is paired with the closest ACCEPTED program,
//! so the pass cannot pass by refusing everything, which is the failure a
//! one-sided test suite invites.

use aurora_check::check;
use aurora_parser::parse_str;

fn errors(src: &str) -> Vec<String> {
    let (module, pdiags) = parse_str(src);
    assert!(
        !pdiags.iter().any(|d| d.is_error()),
        "source failed to parse: {:?}",
        pdiags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    check(&module)
        .into_iter()
        .filter(|d| d.is_error())
        .map(|d| format!("{}: {}", d.code.clone().unwrap_or_default(), d.message))
        .collect()
}

fn assert_code(src: &str, code: &str) {
    let errs = errors(src);
    assert!(
        errs.iter().any(|e| e.starts_with(code)),
        "expected {code}, got {errs:?}"
    );
}

fn assert_clean(src: &str) {
    let errs = errors(src);
    assert!(errs.is_empty(), "expected no errors, got {errs:?}");
}

// ---------------------------------------------------------------------------
// E0221 - a slice may not be stored
// ---------------------------------------------------------------------------

#[test]
fn slice_struct_field_is_refused() {
    assert_code("struct S { xs: [i64], n: i64 }", "E0221");
}

#[test]
fn slice_component_field_is_refused() {
    assert_code("component C { xs: [f64] }", "E0221");
}

#[test]
fn slice_enum_variant_field_is_refused() {
    assert_code("enum E { A([i64]), B }", "E0221");
    assert_code("enum E { A { xs: [i64] }, B }", "E0221");
}

#[test]
fn slice_array_element_is_refused() {
    assert_code("fn f(xss: [[i64]; 4]) -> i64 { 0 }", "E0221");
}

#[test]
fn slice_tuple_element_is_refused() {
    assert_code("fn f(p: ([i64], i64)) -> i64 { 0 }", "E0221");
}

#[test]
fn slice_const_type_is_refused() {
    assert_code("const C: [i64] = 0", "E0221");
}

#[test]
fn a_slice_behind_a_reference_is_still_a_slice() {
    // `&[T]` and `~[T]` are the same two-slot borrow with a marker in front, so
    // the storage rule may not be dodged by writing one.
    assert_code("struct S { xs: &[i64] }", "E0221");
    assert_code("struct S { xs: ~[i64] }", "E0221");
}

#[test]
fn a_fixed_array_field_is_fine() {
    // The control. If this ever goes red the rule has stopped being about
    // slices and started being about square brackets.
    assert_clean("struct S { xs: [i64; 4], n: i64 }");
    assert_clean("component C { xs: [f64; 3] }");
    assert_clean("enum E { A([i64; 2]), B }");
    assert_clean("const C: [i64; 2] = 0");
}

// ---------------------------------------------------------------------------
// E0222 - a returned slice must borrow the caller's array
// ---------------------------------------------------------------------------

#[test]
fn returning_a_slice_of_a_local_is_refused() {
    assert_code("fn make() -> [i64] { let a = [1, 2, 3]; a }", "E0222");
    assert_code(
        "fn make() -> [i64] { let a = [1, 2, 3]; return a }",
        "E0222",
    );
}

#[test]
fn returning_a_slice_of_a_by_value_array_parameter_is_refused() {
    // The trap the whole rule exists for: a by-value aggregate parameter is
    // COPIED into the callee's own frame at the top of the body, so it dies
    // with the callee exactly as a local does.
    assert_code("fn head(a: [i64; 3]) -> [i64] { a }", "E0222");
}

#[test]
fn returning_a_slice_parameter_is_allowed() {
    assert_clean("fn head(xs: [i64]) -> [i64] { xs }");
}

#[test]
fn returning_a_slice_of_a_reference_parameter_is_allowed() {
    assert_clean("fn head(a: &[i64; 3]) -> [i64] { a }");
    assert_clean("fn head(a: &mut [i64; 3]) -> [i64] { a }");
}

#[test]
fn a_sub_slice_borrows_what_its_base_borrows() {
    assert_clean("fn mid(xs: [i64]) -> [i64] { xs[1..2] }");
    assert_code("fn mid() -> [i64] { let a = [1, 2, 3]; a[1..2] }", "E0222");
}

#[test]
fn a_wrapper_does_not_switch_the_check_off() {
    // E0220 was defeated by one pair of parentheses. Every forwarding form is
    // tested here, with the BARE form above as the control that proves the test
    // can fail at all.
    for wrap in [
        "(a)",
        "{ a }",
        "unsafe { a }",
        "arena t { a }",
        "if 1 == 1 { a } else { a }",
        "match 1 { _ => a }",
        "#frame a",
        "return (a)",
        "return { a }",
        "return if 1 == 1 { a } else { a }",
    ] {
        let src = format!("fn make() -> [i64] {{ let a = [1, 2, 3]; {wrap} }}");
        assert_code(&src, "E0222");
    }
}

#[test]
fn one_bad_branch_is_enough() {
    // The value is whichever branch ran, so BOTH must be safe - a check that
    // asked "is one of them safe" would pass this.
    assert_code(
        "fn pick(xs: [i64], c: i64) -> [i64] { let a = [1, 2, 3]; if c == 0 { xs } else { a } }",
        "E0222",
    );
    assert_clean("fn pick(xs: [i64], ys: [i64], c: i64) -> [i64] { if c == 0 { xs } else { ys } }");
}

#[test]
fn a_binding_carries_the_permission_and_a_rebinding_revokes_it() {
    assert_clean("fn head(xs: [i64]) -> [i64] { let ys = xs; ys }");
    assert_clean("fn head(xs: [i64]) -> [i64] { let ys = (xs); { let zs = ys; zs } }");
    // Shadowing a slice parameter with a local array must REVOKE, not inherit.
    assert_code(
        "fn head(xs: [i64]) -> [i64] { let xs = [1, 2, 3]; xs }",
        "E0222",
    );
}

#[test]
fn a_call_may_only_forward_what_it_was_lent() {
    assert_clean("fn id(xs: [i64]) -> [i64] { xs } fn go(ys: [i64]) -> [i64] { id(ys) }");
    // `id` hands back a slice of ITS argument, and here that argument is a
    // local of `go`. The slice therefore dies with `go`'s frame.
    assert_code(
        "fn id(xs: [i64]) -> [i64] { xs } fn go() -> [i64] { let a = [1, 2, 3]; id(a) }",
        "E0222",
    );
}

#[test]
fn a_function_that_returns_no_slice_is_not_touched() {
    assert_clean("fn total(xs: [i64]) -> i64 { 0 }");
    assert_clean("fn make() -> [i64; 3] { [1, 2, 3] }");
}

// ---------------------------------------------------------------------------
// E0223 - a reference is a parameter form
// ---------------------------------------------------------------------------

#[test]
fn returning_a_reference_is_refused() {
    // Measured before the check existed: this compiled and `b.x` stayed 1 after
    // a write through the returned "reference", because the sret epilogue
    // copied it.
    assert_code(
        "struct P { x: i64 } fn passthru(p: &mut P) -> &mut P { p }",
        "E0223",
    );
    assert_code("struct P { x: i64 } fn get(p: &P) -> &P { p }", "E0223");
}

#[test]
fn a_reference_field_is_refused() {
    assert_code(
        "struct P { x: i64 } struct Holder { p: &mut P, tag: i64 }",
        "E0223",
    );
    assert_code("struct P { x: i64 } component C { p: &P }", "E0223");
    assert_code("struct P { x: i64 } enum E { A(&P), B }", "E0223");
}

#[test]
fn a_reference_element_is_refused() {
    assert_code(
        "struct P { x: i64 } fn f(ps: [&P; 3]) -> i64 { 0 }",
        "E0223",
    );
    assert_code(
        "struct P { x: i64 } fn f(p: (&P, i64)) -> i64 { 0 }",
        "E0223",
    );
}

#[test]
fn a_reference_const_is_refused() {
    assert_code("struct P { x: i64 } const C: &P = 0", "E0223");
}

#[test]
fn the_positions_that_actually_share_are_left_alone() {
    // A `&mut` PARAMETER aliases correctly today - `poke(&mut a)` then `a.x`
    // reads the written value - and so does a `let` bound straight to `&mut x`.
    // Refusing those would break working programs, which is the opposite
    // failure and just as bad.
    assert_clean("struct P { x: i64 } fn poke(p: &mut P) { p.x = 42 }");
    assert_clean(
        "struct P { x: i64 }
         fn main() { let mut b = P { x: 1 }; let r: &mut P = &mut b; r.x = 99 }",
    );
    assert_clean("struct P { x: i64 } impl P { fn bump(&mut self) { self.x = self.x + 1 } }");
    assert_clean("struct P { x: i64 } fn f(g: fn(&P) -> i64) -> i64 { 0 }");
    assert_clean("system audio(res: &mut i64) stage(Update) { }");
}

#[test]
fn every_example_is_still_accepted() {
    // Three new refusals were added on the strength of "nothing in the tree
    // does this". That claim is worth exactly as much as a check of it, so this
    // is the check: every `examples/*.aur` must be free of E0221, E0222 and
    // E0223. A refusal that fires on working code is the opposite failure, and
    // no amount of correctly-refused bad programs makes up for it.
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples")
        .canonicalize()
        .expect("examples/ must exist");
    let mut seen = 0usize;
    let mut bad: Vec<String> = Vec::new();
    // Examples that never reached the check. See the skip below.
    let mut unparseable: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(&dir).expect("read examples/") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("aur") {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("read example");
        let (module, pdiags) = parse_str(&src);
        if pdiags.iter().any(|d| d.is_error()) {
            // A parse error is somebody else's problem, and skipping it here
            // would be this file passing by not looking - so it is recorded
            // rather than ignored, and it still counts as a file seen.
            //
            // It said that before it did it. The count was kept and the file
            // was never recorded anywhere, so `seen >= 20` still fired if the
            // corpus vanished, but ONE example that stopped parsing slipped
            // through the E0221/E0222/E0223 check in silence - under this
            // comment.
            seen += 1;
            unparseable.push(format!(
                "{}: {}",
                path.display(),
                pdiags
                    .iter()
                    .filter(|d| d.is_error())
                    .map(|d| d.message.clone())
                    .collect::<Vec<_>>()
                    .join("; ")
            ));
            continue;
        }
        seen += 1;
        for d in check(&module) {
            let code = d.code.clone().unwrap_or_default();
            if matches!(code.as_str(), "E0221" | "E0222" | "E0223") {
                bad.push(format!("{}: {code} {}", path.display(), d.message));
            }
        }
    }
    // If the glob ever finds nothing, this test would pass by looking at zero
    // files. Fail instead.
    assert!(
        seen >= 20,
        "expected the examples corpus, found {seen} file(s)"
    );
    assert!(
        unparseable.is_empty(),
        "example(s) no longer parse, so this check never saw them: {unparseable:#?}"
    );
    assert!(bad.is_empty(), "a working example is now refused: {bad:#?}");
}

// The other half of "this does not break working programs" - that the whole
// standard prelude still checks clean - is `aurora-std`'s own
// `prelude_parses_and_checks_clean`, which already runs `aurora_check::check`
// over it. Copying it here would be a second copy of one fact, and a
// dev-dependency cycle besides. Run `cargo test -p aurora-std` beside this file.
