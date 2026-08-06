//! A float blob is a handle, not an address.
//!
//! It used to be a raw pointer handed to the program as an `i64`, and
//! `f32_load`/`f32_store` dereferenced it with a bare `.add(i)`. Measured, from
//! source with no `unsafe` in it anywhere:
//!
//! ```text
//! f32_load(b, 1000000)  on a 4-float blob    ->  SIGSEGV
//! f32_load(4096, 0)     on a made-up handle  ->  SIGSEGV
//! ```
//!
//! `f32_store` is the same shape, which makes both an arbitrary memory WRITE.
//! Every access is checked now, and the checks are what these tests hold.
//!
//! The faults abort the process, so they are asserted from a CHILD process:
//! `aurora_fault::run` re-executes this binary filtered to `blob_faults` with one
//! case selected, and reads back the exit code and the diagnostic. Before that
//! existed, every abort path here was checked only by "the legal input did not
//! abort", which is a check that passes by not looking.

use aurora_runtime::{
    aurora_f32_blob, aurora_f32_blob_alive, aurora_f32_blob_free, aurora_f32_blob_len,
    aurora_f32_blob_of, aurora_f32_copy, aurora_f32_fill, aurora_f32_load, aurora_f32_read,
    aurora_f32_store, aurora_f32_write,
};

fn on_a_fresh_thread<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::spawn(f).join().expect("worker panicked")
}

#[test]
fn a_blob_holds_what_was_written_to_it() {
    on_a_fresh_thread(|| {
        let b = aurora_f32_blob(4);
        aurora_f32_store(b, 0, 1.5);
        aurora_f32_store(b, 3, -2.25);
        assert_eq!(aurora_f32_load(b, 0), 1.5);
        assert_eq!(aurora_f32_load(b, 1), 0.0, "a fresh blob is zeroed");
        assert_eq!(aurora_f32_load(b, 3), -2.25);
    });
}

#[test]
fn the_length_is_the_blobs_own_and_not_the_callers_to_remember() {
    on_a_fresh_thread(|| {
        let b = aurora_f32_blob(7);
        assert_eq!(aurora_f32_blob_len(b), 7);
        // `free` used to require this number back from the caller, and a wrong
        // one corrupted the allocator. Now nothing has to remember it.
        aurora_f32_blob_free(b);
        assert_eq!(aurora_f32_blob_len(b), -1, "a freed blob has no length");
    });
}

#[test]
fn a_freed_handle_stops_naming_a_blob() {
    on_a_fresh_thread(|| {
        let b = aurora_f32_blob(4);
        assert_eq!(aurora_f32_blob_alive(b), 1);
        aurora_f32_blob_free(b);
        assert_eq!(aurora_f32_blob_alive(b), 0);
    });
}

/// The failure the whole change is for: a slot reused by a NEW blob must not
/// answer to the OLD handle.
#[test]
fn a_reused_slot_does_not_answer_to_the_old_handle() {
    on_a_fresh_thread(|| {
        let first = aurora_f32_blob(4);
        aurora_f32_store(first, 0, 11.0);
        aurora_f32_blob_free(first);
        let second = aurora_f32_blob(4);
        assert_ne!(
            first, second,
            "a reused slot handed back the same handle, so the two are indistinguishable"
        );
        assert_eq!(aurora_f32_blob_alive(first), 0, "the old handle is dead");
        assert_eq!(aurora_f32_blob_alive(second), 1, "the new one is live");
        assert_eq!(
            aurora_f32_load(second, 0),
            0.0,
            "a reused slot must not show the previous tenant's floats"
        );
    });
}

#[test]
fn a_handle_that_was_never_issued_names_nothing() {
    on_a_fresh_thread(|| {
        // A bare small integer is exactly what a raw-pointer blob looked like,
        // and what `f32_load` used to dereference.
        for made_up in [0i64, 1, 4096, -1, i64::MAX] {
            assert_eq!(
                aurora_f32_blob_alive(made_up),
                0,
                "{made_up} was treated as a live blob"
            );
            assert_eq!(aurora_f32_blob_len(made_up), -1);
        }
    });
}

#[test]
fn freeing_something_that_is_not_a_blob_is_not_a_crash() {
    on_a_fresh_thread(|| {
        aurora_f32_blob_free(-1);
        aurora_f32_blob_free(0);
        aurora_f32_blob_free(4096);
        let b = aurora_f32_blob(2);
        aurora_f32_blob_free(b);
        aurora_f32_blob_free(b); // and twice
        assert_eq!(aurora_f32_blob_alive(b), 0);
    });
}

#[test]
fn a_zero_length_blob_is_a_blob_with_no_room_in_it() {
    on_a_fresh_thread(|| {
        let b = aurora_f32_blob(0);
        assert_eq!(aurora_f32_blob_alive(b), 1, "it exists");
        assert_eq!(aurora_f32_blob_len(b), 0, "and holds nothing");
    });
}

/// Blobs are per-thread, like every other runtime table. A handle minted on one
/// thread must not resolve on another - the server thread and the client thread
/// each have their own.
#[test]
fn a_handle_does_not_cross_threads() {
    let b = on_a_fresh_thread(|| aurora_f32_blob(4));
    on_a_fresh_thread(move || {
        assert_eq!(
            aurora_f32_blob_alive(b),
            0,
            "a handle from another thread resolved here"
        );
    });
}

// --- bulk access -------------------------------------------------------------
//
// A blob was reachable one float at a time and nothing else, so every caller who
// wanted a whole state wrote the loop by hand - and a hand-written loop is where
// an off-by-one or a clamped index does its damage. These are that loop, once,
// with the bounds rule of `blob_span` behind all of them.

/// Read a whole blob back as `f64`s, for comparing against a reference.
fn floats(b: i64) -> Vec<f64> {
    (0..aurora_f32_blob_len(b))
        .map(|i| aurora_f32_load(b, i))
        .collect()
}

#[test]
fn a_fill_writes_exactly_its_span_and_nothing_around_it() {
    on_a_fresh_thread(|| {
        let b = aurora_f32_blob(6);
        for i in 0..6 {
            aurora_f32_store(b, i, 9.0);
        }
        assert_eq!(
            aurora_f32_fill(b, 2, 3, -1.5),
            3,
            "it answers what it wrote"
        );
        assert_eq!(
            floats(b),
            vec![9.0, 9.0, -1.5, -1.5, -1.5, 9.0],
            "a fill that touched a float outside its span would show here"
        );
    });
}

#[test]
fn a_copy_moves_floats_between_two_blobs() {
    on_a_fresh_thread(|| {
        let src = aurora_f32_blob(4);
        for i in 0..4 {
            aurora_f32_store(src, i, (i + 1) as f64);
        }
        let dst = aurora_f32_blob(6);
        assert_eq!(aurora_f32_copy(dst, 1, src, 0, 4), 4);
        assert_eq!(floats(dst), vec![0.0, 1.0, 2.0, 3.0, 4.0, 0.0]);
        assert_eq!(
            floats(src),
            vec![1.0, 2.0, 3.0, 4.0],
            "the source is untouched"
        );
    });
}

/// The case a loop of `f32_load`/`f32_store` gets WRONG unless it knows which way
/// to walk, and the reason this is one host call: two `&mut` into one `Vec`
/// cannot be expressed safely, and an overlapping move is exactly what shifting a
/// ring buffer or scrolling a history window does.
#[test]
fn an_overlapping_copy_inside_one_blob_is_a_move_in_both_directions() {
    on_a_fresh_thread(|| {
        for (dst_at, src_at) in [(2i64, 0i64), (0, 2)] {
            let b = aurora_f32_blob(8);
            for i in 0..8 {
                aurora_f32_store(b, i, i as f64);
            }
            // What a correct memmove must produce, computed independently.
            let mut want: Vec<f64> = (0..8).map(|i| i as f64).collect();
            let taken: Vec<f64> = (0..5).map(|k| want[(src_at + k) as usize]).collect();
            for (k, v) in taken.iter().enumerate() {
                want[dst_at as usize + k] = *v;
            }

            assert_eq!(aurora_f32_copy(b, dst_at, b, src_at, 5), 5);
            assert_eq!(
                floats(b),
                want,
                "overlapping copy dst_at={dst_at} src_at={src_at} smeared instead of moving"
            );
        }
    });
}

#[test]
fn a_whole_span_round_trips_through_an_array() {
    on_a_fresh_thread(|| {
        let b = aurora_f32_blob(8);
        let src = [1.5f64, -2.25, 0.0, 1024.0];
        assert_eq!(unsafe { aurora_f32_write(b, 3, src.as_ptr(), 4) }, 4);
        assert_eq!(
            floats(b),
            vec![0.0, 0.0, 0.0, 1.5, -2.25, 0.0, 1024.0, 0.0],
            "the write landed somewhere other than [3, 7)"
        );

        let mut out = [0.0f64; 4];
        assert_eq!(unsafe { aurora_f32_read(b, 3, out.as_mut_ptr(), 4) }, 4);
        assert_eq!(out, src, "what went in as f32 did not come back");

        // And the read wrote exactly four: a fifth slot must be untouched.
        let mut out5 = [7.0f64; 5];
        assert_eq!(unsafe { aurora_f32_read(b, 3, out5.as_mut_ptr(), 4) }, 4);
        assert_eq!(out5[4], 7.0, "the read ran past the end of the destination");
    });
}

#[test]
fn f32_blob_of_allocates_and_initializes_in_one_call() {
    on_a_fresh_thread(|| {
        let src = [3.0f64, 1.0, 4.0, 1.0, 5.0];
        let b = unsafe { aurora_f32_blob_of(src.as_ptr(), 5) };
        assert_eq!(aurora_f32_blob_alive(b), 1);
        assert_eq!(aurora_f32_blob_len(b), 5, "its length is the array's");
        assert_eq!(floats(b), src.to_vec());
    });
}

/// An empty move is a no-op, not an error - including at the very end of a blob,
/// so a loop whose last iteration has nothing left to copy needs no special case.
#[test]
fn an_empty_span_is_legal_everywhere_including_the_end() {
    on_a_fresh_thread(|| {
        let b = aurora_f32_blob(4);
        assert_eq!(aurora_f32_fill(b, 4, 0, 1.0), 0, "at the very end");
        assert_eq!(aurora_f32_fill(b, 0, 0, 1.0), 0, "at the start");
        assert_eq!(aurora_f32_copy(b, 4, b, 4, 0), 0);
        assert_eq!(floats(b), vec![0.0; 4], "an empty span wrote something");

        let empty = aurora_f32_blob(0);
        assert_eq!(
            aurora_f32_fill(empty, 0, 0, 1.0),
            0,
            "in a zero-length blob"
        );
    });
}

// --- the faults, from a child process ----------------------------------------
//
// NOTHING CLAMPS AND NOTHING TRUNCATES. The netcode's own per-float accessors
// clamped a negative index with `.max(0) as usize`, so a write to index -1 landed
// on element 0 - the two halves of one job disagreeing about the same input. And
// a range past the end is refused rather than shortened, because a short read
// that answers fewer floats reports success either way, which is how a game reads
// half a state and believes it.

fn blob_fault(case: &str) -> aurora_fault::Outcome {
    aurora_fault::run("blob_faults", case)
}

#[test]
fn a_negative_index_is_refused_and_not_clamped_to_zero() {
    blob_fault("load_negative").aborted_with("index -1");
    blob_fault("store_negative").aborted_with("index -1");
    blob_fault("fill_negative_at").aborted_with("floats -1..2");
    blob_fault("fill_negative_n").aborted_with("floats 0..-3");
}

#[test]
fn a_range_past_the_end_is_refused_and_not_truncated() {
    blob_fault("fill_past_end").aborted_with("floats 2..6");
    blob_fault("read_past_end").aborted_with("floats 0..5");
    blob_fault("write_past_end").aborted_with("floats 0..5");
    blob_fault("copy_dst_past_end").aborted_with("copying into");
    // An empty span one PAST the end is still out of range: `at` itself has to
    // be inside or exactly at the length.
    blob_fault("empty_span_past_end").aborted_with("floats 5..5");
}

#[test]
fn a_freed_handle_is_refused_by_every_bulk_builtin_too() {
    for case in ["fill_freed", "copy_freed_src", "read_freed", "write_freed"] {
        blob_fault(case).aborted_with("f32 blob");
    }
}

/// The AUDIT item 10 repro, in the one place still breaking its rule: this used
/// to be `vec![0.0f32; n]`, which PANICS on capacity overflow - and a panic
/// cannot cross `extern "C"`, so it aborted with SIGABRT, a core dump and a Rust
/// backtrace naming `raw_vec/mod.rs` instead of naming the program's own call.
#[test]
fn a_length_this_machine_cannot_hold_is_a_diagnostic_and_not_a_core_dump() {
    blob_fault("blob_capacity_overflow")
        .aborted_with("could not be allocated")
        .aborted_with("bytes");
    blob_fault("blob_negative_len").aborted_with("negative number of floats");
}

/// The control. Without it, a harness that reported EVERY case as an abort would
/// leave all four tests above green while proving nothing.
#[test]
fn the_fault_harness_can_tell_a_legal_call_apart_from_an_aborting_one() {
    blob_fault("all_legal").returned_normally();
}

/// The child side. Each body is one illegal call; the parent above says what its
/// diagnostic must contain.
#[test]
fn blob_faults() {
    aurora_fault::dispatch(&[
        ("load_negative", || {
            let b = aurora_f32_blob(4);
            aurora_f32_load(b, -1);
        }),
        ("store_negative", || {
            let b = aurora_f32_blob(4);
            aurora_f32_store(b, -1, 1.0);
        }),
        ("fill_negative_at", || {
            let b = aurora_f32_blob(4);
            aurora_f32_fill(b, -1, 3, 1.0);
        }),
        ("fill_negative_n", || {
            let b = aurora_f32_blob(4);
            aurora_f32_fill(b, 0, -3, 1.0);
        }),
        ("fill_past_end", || {
            let b = aurora_f32_blob(4);
            aurora_f32_fill(b, 2, 4, 1.0);
        }),
        ("read_past_end", || {
            let b = aurora_f32_blob(4);
            let mut out = [0.0f64; 5];
            unsafe { aurora_f32_read(b, 0, out.as_mut_ptr(), 5) };
        }),
        ("write_past_end", || {
            let b = aurora_f32_blob(4);
            let src = [0.0f64; 5];
            unsafe { aurora_f32_write(b, 0, src.as_ptr(), 5) };
        }),
        ("copy_dst_past_end", || {
            let src = aurora_f32_blob(8);
            let dst = aurora_f32_blob(4);
            aurora_f32_copy(dst, 0, src, 0, 8);
        }),
        ("empty_span_past_end", || {
            let b = aurora_f32_blob(4);
            aurora_f32_fill(b, 5, 0, 1.0);
        }),
        ("fill_freed", || {
            let b = aurora_f32_blob(4);
            aurora_f32_blob_free(b);
            aurora_f32_fill(b, 0, 4, 1.0);
        }),
        ("copy_freed_src", || {
            let src = aurora_f32_blob(4);
            let dst = aurora_f32_blob(4);
            aurora_f32_blob_free(src);
            aurora_f32_copy(dst, 0, src, 0, 4);
        }),
        ("read_freed", || {
            let b = aurora_f32_blob(4);
            aurora_f32_blob_free(b);
            let mut out = [0.0f64; 4];
            unsafe { aurora_f32_read(b, 0, out.as_mut_ptr(), 4) };
        }),
        ("write_freed", || {
            let b = aurora_f32_blob(4);
            aurora_f32_blob_free(b);
            let src = [0.0f64; 4];
            unsafe { aurora_f32_write(b, 0, src.as_ptr(), 4) };
        }),
        ("blob_capacity_overflow", || {
            aurora_f32_blob(i64::MAX);
        }),
        ("blob_negative_len", || {
            aurora_f32_blob(-1);
        }),
        ("all_legal", || {
            let b = aurora_f32_blob(4);
            aurora_f32_fill(b, 0, 4, 2.0);
            aurora_f32_copy(b, 0, b, 0, 4);
            let mut out = [0.0f64; 4];
            unsafe { aurora_f32_read(b, 0, out.as_mut_ptr(), 4) };
            assert_eq!(out, [2.0; 4]);
            aurora_f32_blob_free(b);
        }),
    ]);
}
