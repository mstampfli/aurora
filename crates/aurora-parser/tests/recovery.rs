//! What the parser does with input that is WRONG.
//!
//! Every test here carries both halves: the broken form that must be reported,
//! and the control - either the same program with the mistake removed, or the
//! sibling form that already behaved - so none of them can pass by not looking.
//!
//! The rule they all serve: a mistake costs the programmer ONE diagnostic at the
//! place they made it. It may not delete code, it may not truncate the enclosing
//! function, and it may not spin the compiler.

use aurora_ast::*;
use aurora_parser::parse_str;

fn errors(src: &str) -> Vec<String> {
    parse_str(src)
        .1
        .iter()
        .filter(|d| d.is_error())
        .map(|d| d.message.clone())
        .collect()
}

fn items(src: &str) -> Vec<Item> {
    parse_str(src).0.items
}

fn fn_named<'a>(items: &'a [Item], name: &str) -> Option<&'a FnDecl> {
    items.iter().find_map(|i| match &i.kind {
        ItemKind::Fn(f) if f.name.name == name => Some(f),
        _ => None,
    })
}

/// Count `Call` nodes anywhere under an item - "did the rest of the function
/// survive?" in a vocabulary the parser does not own.
fn calls_in(item: &Item) -> usize {
    struct Count(usize);
    impl<'a> visit::Visitor<'a> for Count {
        fn visit_expr(&mut self, e: &'a Expr) {
            if matches!(e.kind, ExprKind::Call { .. }) {
                self.0 += 1;
            }
            visit::walk_expr(self, e);
        }
    }
    let mut c = Count(0);
    visit::Visitor::visit_item(&mut c, item);
    c.0
}

// ---------------------------------------------------------------------------
// No loop may spin
// ---------------------------------------------------------------------------

/// The repro that killed the SHIPPING compiler.
///
/// `parse_match`'s arm loop had no forward-progress guard and `parse_unary`'s
/// depth cap returned an `Error` node WITHOUT consuming a token, so at 100
/// levels of nesting the loop made no progress and pushed a diagnostic forever.
/// Measured on the release binary under `ulimit -v 2000000`: exit 134, "memory
/// allocation of 771751936 bytes failed", core dumped. The threshold was exact
/// and deterministic - 98 nested calls exited 0 with three diagnostics, 99
/// aborted - so this is reachable from a 99-character file.
///
/// If this regresses, this test does not fail: it hangs and then dies, which is
/// the point.
#[test]
fn a_capped_expression_inside_a_broken_match_terminates() {
    for n in [96usize, 97, 98, 99, 120, 400] {
        let src = format!(
            "fn id(x: i64) -> i64 {{ x }}\nfn main() {{ let x = {}99 match 1 {{ + }} {} }}",
            "id(".repeat(n),
            ")".repeat(n)
        );
        let (module, diags) = parse_str(&src);
        assert!(
            diags.iter().any(|d| d.is_error()),
            "n={n}: a malformed match arm produced no error at all"
        );
        // Bounded, not merely finite: an unguarded loop emits one per turn.
        assert!(
            diags.len() < 500,
            "n={n}: {} diagnostics - the loop is spinning",
            diags.len()
        );
        assert!(!module.items.is_empty(), "n={n}: the whole file was lost");
    }
}

/// Deep nesting on its own is a diagnostic, not a crash, and only ONE.
#[test]
fn deep_nesting_reports_once() {
    let n = 400;
    let src = format!("fn main() {{ let x = {}1{} }}", "-".repeat(n), "");
    let diags = parse_str(&src).1;
    let deep: Vec<_> = diags
        .iter()
        .filter(|d| d.message.contains("nests too deeply"))
        .collect();
    assert_eq!(
        deep.len(),
        1,
        "the depth cap reported {} times, not once: {:?}",
        deep.len(),
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
}

// ---------------------------------------------------------------------------
// A list error may not escape its brackets
// ---------------------------------------------------------------------------

/// One missing comma in a struct literal used to destroy the rest of the
/// function.
///
/// `parse_struct_literal` broke out of its loop and then `expect(RBrace)` failed
/// WITHOUT advancing, so the parser unwound out of the block and `fn main` was
/// closed at the literal's `}`. Measured: three `println` statements in the
/// source, ZERO `Call` nodes in the tree. The struct DECLARATION with the same
/// mistake cost one error and nothing else, because the declaration-side list
/// looped to its closing brace - the same production, implemented two ways.
#[test]
fn a_missing_comma_in_a_struct_literal_costs_one_error_and_nothing_else() {
    let good = "struct S { a: i64, b: i64 }\n\
                fn main() {\n  let s = S { a: 1, b: 2 }\n  println(1)\n  println(2)\n  println(3)\n}";
    let bad = "struct S { a: i64, b: i64 }\n\
               fn main() {\n  let s = S { a: 1\n b: 2 }\n  println(1)\n  println(2)\n  println(3)\n}";

    let good_items = items(good);
    let main_good = good_items
        .iter()
        .find(|i| matches!(&i.kind, ItemKind::Fn(f) if f.name.name == "main"))
        .expect("control lost `main`");
    assert_eq!(errors(good).len(), 0, "the control must parse clean");
    assert_eq!(calls_in(main_good), 3, "control: 3 println calls");

    let bad_items = items(bad);
    let main_bad = bad_items
        .iter()
        .find(|i| matches!(&i.kind, ItemKind::Fn(f) if f.name.name == "main"))
        .expect("one missing comma deleted `fn main` entirely");
    // A newline separates struct fields in a DECLARATION, so it does here too -
    // this exact source is legal, and either way the statements must survive.
    assert_eq!(
        calls_in(main_bad),
        3,
        "one missing comma swallowed the rest of the function: {:?}",
        errors(bad)
    );
}

/// Same rule with the comma genuinely absent on ONE line, where it IS an error.
#[test]
fn a_same_line_missing_comma_reports_once_and_keeps_the_function() {
    let bad = "struct S { a: i64, b: i64 }\n\
               fn main() {\n  let s = S { a: 1 b: 2 }\n  println(1)\n  println(2)\n  println(3)\n}";
    let errs = errors(bad);
    assert_eq!(
        errs.len(),
        1,
        "expected exactly one diagnostic, got {errs:?}"
    );
    let bad_items = items(bad);
    let main_bad = bad_items
        .iter()
        .find(|i| matches!(&i.kind, ItemKind::Fn(f) if f.name.name == "main"))
        .expect("`fn main` was deleted");
    assert_eq!(
        calls_in(main_bad),
        3,
        "the three statements after the literal were lost"
    );
}

// ---------------------------------------------------------------------------
// Recovery may not delete items, and may not do it silently
// ---------------------------------------------------------------------------

/// `starts_item` was a second hand-written list beside `parse_item`'s dispatch,
/// and it omitted `const` and the contextual `arena`. Measured: `fn good1() {}`
/// then `%` then `const GOOD2: i64 = 2` then `fn good3() {}` parsed to exactly
/// TWO items with exactly ONE diagnostic - the const was gone and nothing said
/// so. The
/// `struct`, `use` and `pub const` forms survived, which is what made it look
/// like recovery worked.
#[test]
fn recovery_does_not_delete_the_item_after_the_error() {
    for survivor in [
        "struct GOOD2 { x: i64 }",  // control: this one already survived
        "use foo::bar",             // control
        "pub const GOOD2: i64 = 2", // control (`pub` was in the old list)
        "const GOOD2: i64 = 2",     // was DELETED
        "arena GOOD2 : #level",     // was DELETED
    ] {
        let src = format!("fn good1() {{}}\n%\n{survivor}\nfn good3() {{}}\n");
        let its = items(&src);
        assert!(
            fn_named(&its, "good1").is_some() && fn_named(&its, "good3").is_some(),
            "`{survivor}`: recovery lost a surrounding function"
        );
        let real: Vec<&Item> = its
            .iter()
            .filter(|i| !matches!(i.kind, ItemKind::Error))
            .collect();
        assert_eq!(
            real.len(),
            3,
            "`{survivor}`: recovery deleted it - {} item(s) survived",
            real.len()
        );
    }
}

/// And when it DOES discard text, it says so.
#[test]
fn recovery_reports_what_it_discarded() {
    let (_, diags) = parse_str("fn good1() {}\n% & % &\nfn good3() {}\n");
    assert!(
        diags.iter().any(|d| d.message.contains("skipped")),
        "tokens were discarded with no note saying so: {:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
}

// ---------------------------------------------------------------------------
// Statement separation
// ---------------------------------------------------------------------------

/// An `arena` block ends in `}` like every other block form.
///
/// Measured: `arena tmp { g() } println(2)` reported "expected `;` or a newline
/// between statements, found identifier `println`" and then swallowed the
/// `println`; the identical line with `unsafe { g() }` was clean.
#[test]
fn a_block_form_needs_no_separator_after_it() {
    for form in [
        "unsafe { g() }", // control: already worked
        "if true { g() }",
        "{ g() }",
        "arena tmp { g() }",
    ] {
        let src = format!("fn g() -> i64 {{ 1 }}\nfn main() {{ {form} println(2) }}");
        assert_eq!(
            errors(&src),
            Vec::<String>::new(),
            "`{form}` was treated as needing a `;`"
        );
        let its = items(&src);
        let main = its
            .iter()
            .find(|i| matches!(&i.kind, ItemKind::Fn(f) if f.name.name == "main"))
            .unwrap();
        assert!(
            calls_in(main) >= 2,
            "`{form}`: the following statement was swallowed"
        );
    }
}

/// `return`, `break` and a range end may not reach across a newline.
///
/// Grammar spec s3.3: a newline ends the statement unless the next token
/// continues it. `parse_postfix` already honoured that for `(` and `[`; the
/// optional-operand positions did not. Measured: `fn f() -> i64 { return
/// <newline> 7 }` parsed with ZERO diagnostics and RAN, returning 7.
#[test]
fn an_optional_operand_does_not_cross_a_newline() {
    let m = parse_str("fn f() -> i64 {\n  return\n  7\n}").0;
    let ItemKind::Fn(f) = &m.items[0].kind else {
        panic!("expected fn")
    };
    let body = f.body.as_ref().unwrap();
    let returned_nothing = body.stmts.iter().any(|s| {
        matches!(
            s,
            Stmt::Expr(Expr {
                kind: ExprKind::Return(None),
                ..
            })
        )
    });
    assert!(
        returned_nothing,
        "`return` on its own line swallowed the next line: {:?}",
        body.stmts
    );

    // Control: on the SAME line it is still the return's value. Without this
    // half, the test would pass just as well if `return` stopped taking a value
    // at all.
    let m = parse_str("fn f() -> i64 {\n  return 7\n}").0;
    let ItemKind::Fn(f) = &m.items[0].kind else {
        panic!("expected fn")
    };
    let saw = format!("{:?}", f.body);
    assert!(
        saw.contains("Return(Some"),
        "`return 7` on one line lost its value: {saw}"
    );

    // Same rule for a range end.
    let m = parse_str("fn f() {\n  let r = 0..\n  println(1)\n}").0;
    let ItemKind::Fn(f) = &m.items[0].kind else {
        panic!("expected fn")
    };
    let saw = format!("{:?}", f.body);
    assert!(
        saw.contains("end: None"),
        "a range end reached across a newline: {saw}"
    );
}

// ---------------------------------------------------------------------------
// Forms the grammar has and the parser did not
// ---------------------------------------------------------------------------

/// A top-level `fn` must have a body (grammar spec s3.2).
///
/// A signature-only one parsed with zero diagnostics, `aurorac check` said
/// nothing, and `aurorac run` then failed with "cannot find function `ghost` ...
/// run `aurorac check` for the source location" - pointing at the tool that had
/// declined to look.
#[test]
fn a_top_level_fn_must_have_a_body() {
    assert!(
        !errors("fn ghost() -> i64\nfn main() { println(ghost()) }").is_empty(),
        "a body-less top-level fn parsed clean"
    );
    // A trait method signature is still allowed - that is the whole reason the
    // body was optional.
    assert_eq!(
        errors("trait T {\n  fn m(&self) -> i64\n}"),
        Vec::<String>::new(),
        "a trait method signature must stay legal"
    );
    // And so is `@extern`, where having NO body is the whole declaration: it names
    // a symbol linked from outside, with a region contract the checker enforces at
    // every call site. Demanding a body here refused a form the language relies on
    // - found by running the check suite, not by reasoning about it.
    assert_eq!(
        errors("struct Thing { x: i64 }\n@extern fn ffi_keep(t: #perm Thing)\n"),
        Vec::<String>::new(),
        "an @extern declaration must stay legal without a body"
    );
    assert_eq!(
        errors("@extern fn ffi_get() -> i64\nfn main() { println(ffi_get()) }"),
        Vec::<String>::new(),
        "an @extern declaration must stay legal without a body"
    );
}

/// `!x` is the operator table's spelling of logical not; only `not x` parsed, so
/// `UnOp::Not` was unreachable from it.
#[test]
fn prefix_bang_is_logical_not() {
    for src in ["not x", "!x"] {
        let m = parse_str(&format!("fn f(x: bool) -> bool {{ {src} }}")).0;
        let ItemKind::Fn(f) = &m.items[0].kind else {
            panic!("expected fn")
        };
        let tail = f.body.as_ref().unwrap().tail.as_ref().expect("no tail");
        assert!(
            matches!(tail.kind, ExprKind::Unary(UnOp::Not, _)),
            "`{src}` did not parse as logical not: {:?}",
            tail.kind
        );
    }
}

/// A `match` arm whose body ends in `}` needs no comma after it - the same rule
/// `is_block_expr` gives statements.
///
/// Moving the arm loop onto `sep_list` put every arm under one separator rule,
/// and a block-bodied arm on the same line as the next one would then have been
/// reported for a comma nobody writes.
#[test]
fn a_block_bodied_match_arm_needs_no_comma() {
    for src in [
        "match k { 0 => { 1 } 1 => { 2 } _ => 0 }",
        "match k { 0 => { 1 }, 1 => { 2 }, _ => 0 }", // control: with commas
        "match k { 0 => if true { 1 } else { 2 } _ => 0 }",
        "match k {\n  0 => 1\n  _ => 0\n}", // control: newline separated
    ] {
        assert_eq!(
            errors(&format!("fn f(k: i64) -> i64 {{ {src} }}")),
            Vec::<String>::new(),
            "`{src}` was reported for a missing separator"
        );
    }
}

/// EVERY example in `examples/` still parses clean.
///
/// The changes above tightened four separate rules - a top-level `fn` needs a
/// body, an optional operand may not cross a newline, a list reports a missing
/// separator instead of abandoning itself, and `match` arms went onto the shared
/// separated-list parser. Each of those can refuse a program that used to work,
/// which is the opposite failure and just as bad: measured, the body rule broke
/// `@extern fn ffi_keep(t: #perm Thing)` - a form with no body BY DESIGN - and the
/// arm rule broke `match k { 0 => { 1 } 1 => { 2 } }`. Neither was caught by
/// reasoning about the change; both were caught by running real source through it.
///
/// So this is the check: the whole example corpus, parsed, zero errors.
#[test]
fn every_example_still_parses() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples")
        .canonicalize()
        .expect("examples/ must exist");
    let mut seen = 0usize;
    let mut bad: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(&dir).expect("read examples/") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("aur") {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("read example");
        seen += 1;
        for e in errors(&src) {
            bad.push(format!(
                "{}: {e}",
                path.file_name().unwrap().to_string_lossy()
            ));
        }
    }
    assert!(seen > 0, "no examples found - this test cannot fail");
    assert!(bad.is_empty(), "{} parse error(s): {bad:#?}", bad.len());
}
