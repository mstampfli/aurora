//! `#R e` allocates, and the region is where the value LIVES.
//!
//! The expression form used to have no codegen arm at all: it typechecked,
//! passed region-escape checking, and then died with "unsupported expression in
//! JIT", while the type form (`fn take(s: #frame i64)`) compiled and ran. The
//! first answer to that was to delete the arena, which was wrong - a documented
//! capability that does not work is a thing to build, not to remove.
//!
//! These are the observable claims: an allocation actually consumes region
//! space, the value is readable through the pointer it returns, the regions are
//! independent of each other, and a reset gives one back without touching the
//! others.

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

/// A struct in a region costs region space. Two `i64` fields, so 16 bytes - and
/// a pass-through implementation costs zero, which is what this catches.
#[test]
fn allocating_a_struct_consumes_region_space() {
    let n = run(&format!(
        "{P}
         fn run() -> i64 {{
             let before = region_used(0)
             let a = #frame P {{ x: 3, y: 4 }}
             let after = region_used(0)
             if a.x != 3 {{ return -1 }}
             after - before
         }}"
    ));
    assert_eq!(n, 16, "a region allocation did not consume region space");
}

/// And the value is readable through the pointer that comes back.
#[test]
fn a_region_value_reads_back() {
    let n = run(&format!(
        "{P}
         fn run() -> i64 {{
             let a = #frame P {{ x: 3, y: 4 }}
             a.x * 100 + a.y
         }}"
    ));
    assert_eq!(n, 304);
}

/// `#frame [T; n]` allocates the array: four `i64`s is 32 bytes.
#[test]
fn allocating_an_array_consumes_its_whole_size() {
    let n = run("fn run() -> i64 {
             let before = region_used(0)
             let a = #frame [7; 4]
             let after = region_used(0)
             if a[0] != 7 { return -1 }
             if a[3] != 7 { return -2 }
             after - before
         }");
    assert_eq!(n, 32, "an array was not allocated at its full size");
}

/// The three regions are separate stores, not one with three names.
#[test]
fn the_regions_are_independent() {
    let n = run(&format!(
        "{P}
         fn run() -> i64 {{
             let a = #frame P {{ x: 1, y: 1 }}
             let b = #level P {{ x: 2, y: 2 }}
             let c = #perm P {{ x: 3, y: 3 }}
             if a.x != 1 {{ return -1 }}
             if b.x != 2 {{ return -2 }}
             if c.x != 3 {{ return -3 }}
             let f = region_used(0)
             let l = region_used(1)
             let p = region_used(2)
             if f == 0 {{ return -4 }}
             if l == 0 {{ return -5 }}
             if p == 0 {{ return -6 }}
             1
         }}"
    ));
    assert_eq!(n, 1, "the three regions are not independent stores");
}

/// A reset gives one region back and leaves the others alone. This is the whole
/// point of regions: reclamation is per-region and O(1).
#[test]
fn a_reset_frees_one_region_and_spares_the_others() {
    let n = run(&format!(
        "{P}
         fn run() -> i64 {{
             let a = #frame P {{ x: 1, y: 1 }}
             let b = #perm P {{ x: 9, y: 9 }}
             let perm_before = region_used(2)
             region_reset(0)
             if region_used(0) != 0 {{ return -1 }}
             if region_used(2) != perm_before {{ return -2 }}
             b.x
         }}"
    ));
    assert_eq!(n, 9, "a reset took more than its own region");
}

/// A named arena resets with its parent, so a subsystem gets its own space and
/// its own reclamation without having to remember to do it.
#[test]
fn a_named_arena_resets_with_its_parent() {
    let n = run("fn run() -> i64 {
             let physics = region_new(1)
             let p = region_alloc(physics, 64)
             if p == 0 { return -1 }
             if region_used(physics) == 0 { return -2 }
             region_reset(1)
             region_used(physics)
         }");
    assert_eq!(n, 0, "a named arena survived its parent's reset");
}

/// A mark and release is what a lexical arena scope rewinds with: O(1), and it
/// nests.
#[test]
fn a_mark_and_release_gives_back_exactly_what_came_after_it() {
    let n = run("fn run() -> i64 {
             let base = region_used(0)
             let m = region_mark(0)
             let p = region_alloc(0, 128)
             if p == 0 { return -1 }
             if region_used(0) <= base { return -2 }
             region_release(0, m)
             region_used(0) - base
         }");
    assert_eq!(
        n, 0,
        "release did not give back what was taken after the mark"
    );
}
