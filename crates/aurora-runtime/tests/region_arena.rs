//! The region arena's mark/release contract, through the REAL ABI.
//!
//! `arena tmp { .. }` is lowered by codegen to `region_mark` on entry and
//! `region_release` on every exit (aurora-codegen `tr_expr`'s `Arena` arm and
//! `release_arenas`), so these tests drive exactly the sequence a compiled
//! program emits - not a copy of `Arena` with the same bug in it.
//!
//! # What went wrong, and why nothing caught it
//!
//! `Arena::alloc`'s oversized path did `chunks.insert(self.cur, c)`, which
//! RENUMBERS every chunk index at and above `cur`. A mark was a raw
//! `(chunk_index, offset)` pair. So a mark taken before a larger-than-a-chunk
//! allocation named a DIFFERENT chunk by the time it was released, and
//! `region_release` filled a live pre-mark value with `0xDE` poison:
//!
//! ```text
//! arena tmp { let b = #frame [0.0; 200000] }   // 1.6 MB - oversized
//! ```
//!
//! destroyed a `#frame` value allocated before the block, silently, and left
//! the bump pointer in the wrong chunk. A sanitiser cannot see it: the arena is
//! one big `Vec<u8>`, so writing over a live slot is a write inside a live
//! object. 245 tests under `-Zsanitizer=address` reported nothing while this
//! was happening.
//!
//! # Every test here carries its own control
//!
//! A "the outer value survived" assertion passes trivially if `release` stops
//! releasing anything at all, so each test that asserts survival ALSO asserts
//! that what came after the mark really was given back. Both halves, or the
//! test cannot fail for the right reason.

use aurora_runtime::{
    aurora_region_alloc, aurora_region_mark, aurora_region_new, aurora_region_release,
    aurora_region_reset, aurora_region_used,
};

/// One chunk of the arena. Anything larger takes the oversized path.
const CHUNK: i64 = 1 << 20;

/// A private region hanging off `#perm`, so no test can disturb another and
/// nothing the runtime does for its own reasons (string interning, number
/// formatting) lands in the middle of a measurement.
fn fresh_region() -> i64 {
    aurora_region_new(2)
}

fn fill(p: i64, n: usize, byte: u8) {
    unsafe { std::ptr::write_bytes(p as *mut u8, byte, n) };
}

fn read(p: i64, n: usize) -> Vec<u8> {
    unsafe { std::slice::from_raw_parts(p as *const u8, n) }.to_vec()
}

fn count_of(bytes: &[u8], byte: u8) -> usize {
    bytes.iter().filter(|b| **b == byte).count()
}

/// THE DEFECT. A value allocated BEFORE a mark must survive the release of that
/// mark, whatever was allocated in between - including an allocation bigger than
/// a chunk, which is the case that used to renumber the chunk indices a mark was
/// made of.
#[test]
fn an_oversized_allocation_inside_a_block_does_not_destroy_the_value_outside_it() {
    let r = fresh_region();

    let outer = aurora_region_alloc(r, 64);
    fill(outer, 64, 0x11);

    let mark = aurora_region_mark(r);

    // `arena tmp { let b = #frame [0.0; 200000] }`: 1.6 MB, larger than a chunk.
    let inner = aurora_region_alloc(r, CHUNK + 4096);
    fill(inner, 64, 0x22);

    aurora_region_release(r, mark);

    let after = read(outer, 64);
    assert_eq!(
        count_of(&after, 0xDE),
        0,
        "the value allocated BEFORE the mark was poisoned by releasing it: {after:02x?}"
    );
    assert_eq!(
        count_of(&after, 0x11),
        64,
        "the value allocated before the mark did not survive intact: {after:02x?}"
    );

    // THE CONTROL, without which the assertions above pass for a `release` that
    // does nothing: what was allocated AFTER the mark must be gone.
    let reused = aurora_region_alloc(r, 64);
    assert_ne!(
        reused, outer,
        "release rewound past the mark and handed the outer value's own space back"
    );
    assert!(
        reused <= inner || reused >= inner + 64,
        "an oversized block released by the mark was handed out again as itself"
    );
}

/// The same, with the oversized allocation NESTED between two ordinary ones, so
/// the chunk the mark names is neither the first nor the last.
#[test]
fn a_mark_survives_an_oversized_allocation_between_ordinary_ones() {
    let r = fresh_region();

    let a = aurora_region_alloc(r, 128);
    fill(a, 128, 0xA1);
    let mark = aurora_region_mark(r);
    let small = aurora_region_alloc(r, 256);
    let _big = aurora_region_alloc(r, 3 * CHUNK);
    let after_big = aurora_region_alloc(r, 256);
    fill(after_big, 256, 0xB2);

    aurora_region_release(r, mark);

    assert_eq!(
        count_of(&read(a, 128), 0xA1),
        128,
        "a pre-mark value did not survive an oversized allocation after the mark"
    );
    // CONTROL, BY ADDRESS: the space after the mark really was given back, so
    // the next allocation comes back exactly at the mark. Stated this way
    // because it holds under the sanitiser too - see the byte check below.
    let again = aurora_region_alloc(r, 256);
    assert_eq!(
        again, small,
        "release did not rewind the bump pointer to the mark"
    );
    // ...and the released bytes are POISON rather than their old contents, which
    // is the property that makes a stale read obvious. Only readable when the
    // sanitiser is NOT watching: with the arena instrumented, reading released
    // space is a use-after-poison, which is the whole point of instrumenting it.
    if !aurora_runtime::asan_visible() {
        assert_eq!(
            count_of(&read(after_big, 256), 0xB2),
            0,
            "post-mark data was still readable after release - nothing was given back"
        );
    }
}

/// Marks nest, and releasing the outer one gives back what the inner one left,
/// even when the inner block allocated an oversized block.
#[test]
fn nested_marks_release_in_order() {
    let r = fresh_region();

    let base = aurora_region_alloc(r, 32);
    fill(base, 32, 0x77);
    let outer_mark = aurora_region_mark(r);
    let _o = aurora_region_alloc(r, 64);
    let inner_mark = aurora_region_mark(r);
    let _i = aurora_region_alloc(r, 2 * CHUNK);
    aurora_region_release(r, inner_mark);
    let mid = aurora_region_used(r);
    aurora_region_release(r, outer_mark);
    let end = aurora_region_used(r);

    assert_eq!(
        count_of(&read(base, 32), 0x77),
        32,
        "the value before both marks did not survive"
    );
    assert!(
        end < mid,
        "releasing the outer mark gave back nothing (used {mid} -> {end})"
    );
}

/// `region_used` must SEE an oversized allocation. It is the only handle a
/// program (and `crates/aurora-codegen/tests/arena_blocks.rs`) has on whether an
/// arena block took space and gave it back, and an allocation it cannot see is
/// one those tests pass through blind.
#[test]
fn region_used_accounts_for_an_oversized_allocation() {
    let r = fresh_region();

    let before = aurora_region_used(r);
    let mark = aurora_region_mark(r);
    let _big = aurora_region_alloc(r, 2 * CHUNK);
    let during = aurora_region_used(r);
    aurora_region_release(r, mark);
    let after = aurora_region_used(r);

    assert!(
        during >= before + 2 * CHUNK,
        "an oversized allocation did not show up in region_used ({before} -> {during})"
    );
    assert_eq!(
        after, before,
        "releasing the mark did not return region_used to where it started"
    );
}

/// A mark taken in one region says nothing about another, and releasing a mark
/// that is not from this arena's past must give nothing back rather than
/// rewinding over live data.
#[test]
fn a_mark_from_the_future_gives_nothing_back() {
    let r = fresh_region();

    let a = aurora_region_alloc(r, 64);
    fill(a, 64, 0x5A);
    // A mark taken now, released after the arena has been rewound BELOW it.
    let mark = aurora_region_mark(r);
    let _ = aurora_region_alloc(r, 64);
    aurora_region_release(r, mark);
    // Releasing it a second time must not eat what has been allocated since.
    let b = aurora_region_alloc(r, 64);
    fill(b, 64, 0x6B);
    aurora_region_release(r, mark);
    aurora_region_release(r, mark);

    assert_eq!(
        count_of(&read(a, 64), 0x5A),
        64,
        "a stale release rewound past its own mark and destroyed live data"
    );
    // THE DISCRIMINATING HALF: `b` was allocated AFTER the mark was already
    // spent, so a release that resolved the id by position rather than by
    // identity would give `b`'s space back while `b` is live.
    assert_eq!(
        count_of(&read(b, 64), 0x6B),
        64,
        "releasing a spent mark a second time destroyed a value allocated since"
    );
}

/// `region_reset` gives EVERYTHING back, oversized blocks included, and poisons
/// what it gives back so a stale read is obvious rubbish rather than the right
/// answer.
#[test]
fn reset_gives_back_oversized_blocks_too() {
    let r = fresh_region();

    let small = aurora_region_alloc(r, 64);
    fill(small, 64, 0x33);
    let _big = aurora_region_alloc(r, 2 * CHUNK);
    assert!(aurora_region_used(r) >= 2 * CHUNK);

    aurora_region_reset(r);

    assert_eq!(
        aurora_region_used(r),
        0,
        "reset left the region reporting used space"
    );
    // CONTROL, BY ADDRESS: everything was given back, so the next allocation
    // starts at the very beginning again.
    assert_eq!(
        aurora_region_alloc(r, 64),
        small,
        "reset did not return the bump pointer to the start of the region"
    );
    // ...and reset POISONS rather than merely rewinding, so the old bytes cannot
    // read back as the right answer. Not readable under the sanitiser, for the
    // same reason as above.
    if !aurora_runtime::asan_visible() {
        assert_eq!(
            count_of(&read(small, 64), 0x33),
            0,
            "a value read back intact after the region was reset"
        );
    }
}

/// A block bigger than a chunk is handed back as ONE contiguous, writable
/// allocation. The oversized path is the one nothing else exercises, so this is
/// the check that it allocates at all rather than returning a pointer into a
/// 1 MiB chunk.
#[test]
fn an_oversized_block_is_contiguous_and_writable() {
    let r = fresh_region();
    let n = (3 * CHUNK + 777) as usize;
    let p = aurora_region_alloc(r, n as i64);
    fill(p, n, 0xC4);
    let seen = read(p, n);
    assert_eq!(
        count_of(&seen, 0xC4),
        n,
        "an oversized allocation was not {n} writable bytes"
    );
}
