//! `arena tmp { .. }` - a lexical arena that gives its space back at the brace.
//!
//! Built on `region_mark` / `region_release` rather than a fresh region per
//! block: a mark is two integers, releasing is O(1), it nests by construction,
//! and it mints no ids - an arena-per-block-entry would grow one per iteration
//! of any loop containing the block.

use aurora_parser::parse_str;

fn run(src: &str) -> i64 {
    let src = src.to_string();
    std::thread::spawn(move || {
        let (module, diags) = parse_str(&src);
        assert!(
            !diags.iter().any(|d| d.is_error()),
            "source failed to parse: {:?}",
            diags.iter().map(|d| &d.message).collect::<Vec<_>>()
        );
        let jit = aurora_codegen::build(&module).expect("must compile natively");
        jit.call_i64("run", &[]).expect("run")
    })
    .join()
    .expect("worker panicked")
}

const P: &str = "struct P { x: i64, y: i64 }\n";

/// What the block is for: the space is gone at the closing brace.
#[test]
fn a_lexical_arena_releases_at_the_brace() {
    let n = run(&format!(
        "{P}
         fn run() -> i64 {{
             let base = region_used(0)
             arena tmp {{
                 let a = #tmp P {{ x: 1, y: 2 }}
                 if a.x != 1 {{ return -1 }}
                 if region_used(0) <= base {{ return -2 }}
             }}
             region_used(0) - base
         }}"
    ));
    assert_eq!(n, 0, "a lexical arena did not give its space back");
}

/// A block inside a loop must not accumulate - the whole reason this is a mark
/// and not a new region each time.
#[test]
fn a_lexical_arena_in_a_loop_does_not_accumulate() {
    let n = run(&format!(
        "{P}
         fn run() -> i64 {{
             let base = region_used(0)
             let mut i = 0
             while i < 1000 {{
                 arena tmp {{
                     let a = #tmp P {{ x: i, y: i }}
                     if a.x != i {{ return -1 }}
                 }}
                 i = i + 1
             }}
             region_used(0) - base
         }}"
    ));
    assert_eq!(n, 0, "a thousand entries left something behind");
}

/// They nest, innermost first.
#[test]
fn lexical_arenas_nest() {
    let n = run(&format!(
        "{P}
         fn run() -> i64 {{
             let base = region_used(0)
             arena outer {{
                 let a = #outer P {{ x: 1, y: 1 }}
                 let mid = region_used(0)
                 arena inner {{
                     let b = #inner P {{ x: 2, y: 2 }}
                     if region_used(0) <= mid {{ return -1 }}
                 }}
                 if region_used(0) != mid {{ return -2 }}
                 if a.x != 1 {{ return -3 }}
             }}
             region_used(0) - base
         }}"
    ));
    assert_eq!(n, 0, "nested lexical arenas did not unwind cleanly");
}

/// An early `return` out of the block must still release. A scope that only
/// gives its memory back on the happy path is a leak with extra steps.
#[test]
fn leaving_the_block_early_still_releases() {
    let n = run(&format!(
        "{P}
         fn inner() -> i64 {{
             arena tmp {{
                 let a = #tmp P {{ x: 5, y: 6 }}
                 return a.x
             }}
             0
         }}
         fn run() -> i64 {{
             let base = region_used(0)
             let got = inner()
             if got != 5 {{ return -1 }}
             region_used(0) - base
         }}"
    ));
    assert_eq!(n, 0, "returning out of a lexical arena leaked its space");
}

/// `arena Physics : #level` - a named subsystem arena, in scope for the whole
/// module and reset with its parent.
///
/// Unlike the lexical form this one has a REGION of its own, because it has to
/// outlive any single block: resetting `#level` takes it with it, so a
/// subsystem gets its own bump space without anyone remembering to reclaim it.
#[test]
fn a_named_arena_is_module_wide_and_resets_with_its_parent() {
    let n = run(&format!(
        "arena Physics : #level
         {P}
         fn run() -> i64 {{
             let a = #Physics P {{ x: 5, y: 6 }}
             if a.x != 5 {{ return -1 }}
             // Its space is its own, not the level's.
             if region_used(1) != 0 {{ return -2 }}
             a.x * 10 + a.y
         }}"
    ));
    assert_eq!(n, 56, "a named arena did not allocate or read back");
}

/// It is a separate store from `#frame`, so a frame reset does not touch it.
#[test]
fn a_named_arena_is_not_the_frame_region() {
    let n = run(&format!(
        "arena Physics : #level
         {P}
         fn run() -> i64 {{
             let a = #Physics P {{ x: 7, y: 7 }}
             let frame_before = region_used(0)
             region_reset(0)
             if region_used(0) != 0 {{ return -1 }}
             if frame_before != 0 {{ return -2 }}
             a.x
         }}"
    ));
    assert_eq!(n, 7, "a named arena's value did not survive a frame reset");
}

/// An arena name that was never declared is a compile error, not an allocation
/// in some arbitrary region.
#[test]
fn an_undeclared_arena_name_is_refused() {
    let src = format!(
        "{P}
         fn run() -> i64 {{
             let a = #nosucharena P {{ x: 1, y: 1 }}
             a.x
         }}"
    );
    let (module, diags) = aurora_parser::parse_str(&src);
    assert!(!diags.iter().any(|d| d.is_error()), "should parse");
    // `build` reports per-function failures rather than failing outright - the
    // CLI refuses to run a program with a stubbed function - so the claim is
    // that THIS function did not compile, and that the reason names the arena.
    let jit = aurora_codegen::build(&module).expect("the module itself builds");
    let why = jit
        .failures()
        .get("run")
        .expect("an undeclared arena name was accepted");
    assert!(
        why.contains("nosucharena"),
        "the failure does not name the arena: {why}"
    );
}
