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
//! The faults themselves abort the process, so they cannot be asserted from
//! inside a test - what is asserted here is that the checks ACCEPT what is legal
//! and that the queries report exactly what is true, which is the same
//! information from the side a test can observe.

use aurora_runtime::{
    aurora_f32_blob, aurora_f32_blob_alive, aurora_f32_blob_free, aurora_f32_blob_len,
    aurora_f32_load, aurora_f32_store,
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
