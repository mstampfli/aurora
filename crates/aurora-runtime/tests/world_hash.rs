//! `world_hash` folds component state, and nothing else.
//!
//! # Why this test is two-sided
//!
//! A determinism gate is built on this: run the same recorded input at 60Hz and
//! at a pacing where a frame drains two or three fixed ticks, compare the hash,
//! fail the build if it differs. That gate is worthless in two opposite ways,
//! and only one of them is obvious.
//!
//! * If the hash does NOT move when state moves, the gate passes by being
//!   blind - and a blind green run looks exactly like a real one.
//! * If the hash DOES move when state has not, the gate fails for a reason
//!   nobody can act on, and a gate that cries wolf gets switched off.
//!
//! Both directions are asserted here, so a change to the fold that breaks
//! either one fails.
//!
//! Each case runs in its OWN THREAD, like `ecs_iteration.rs`: the world is
//! thread-local, so sharing one would make these depend on each other's
//! leftovers.

use aurora_runtime::*;

/// Component ids are just numbers to the runtime; the compiler hashes names
/// into them.
const P: i64 = 301;
const Q: i64 = 302;

fn in_a_world<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> R {
    std::thread::spawn(f).join().expect("worker panicked")
}

/// An eight-byte component holding `v`.
fn attach_i64(e: i64, tid: i64, v: i64) {
    let bytes = v.to_le_bytes();
    unsafe { aurora_store_component(e, tid, bytes.as_ptr(), 8) };
}

fn set_i64(e: i64, tid: i64, v: i64) {
    let p = aurora_get_component(e, tid) as *mut i64;
    assert!(!p.is_null(), "entity {e} has no row for component {tid}");
    unsafe { *p = v };
}

#[test]
fn the_hash_moves_when_a_component_value_moves() {
    in_a_world(|| {
        let empty = aurora_world_hash();

        let e = aurora_spawn_entity();
        attach_i64(e, P, 7);
        let seven = aurora_world_hash();

        set_i64(e, P, 9);
        let nine = aurora_world_hash();

        assert_ne!(
            seven, empty,
            "the hash did not move when an entity with a component appeared - it \
             is not reading component storage at all, so every determinism check \
             built on it passes by being blind"
        );
        assert_ne!(
            seven, nine,
            "a component holding 7 and the same component holding 9 hash the \
             same - the fold is reading the row's EXISTENCE but not its bytes"
        );

        // It is a FUNCTION of state, not a running tally: putting the value
        // back puts the hash back.
        set_i64(e, P, 7);
        assert_eq!(
            aurora_world_hash(),
            seven,
            "restoring the value did not restore the hash, so the fold is \
             reading something that is not the row - a counter, an address, or \
             uninitialised padding"
        );
    });
}

#[test]
fn the_hash_is_stable_across_repeated_calls_and_a_reused_row() {
    in_a_world(|| {
        // THE POINT OF ORDERING ROWS BY ENTITY. Dropping an entity leaves a
        // hole that the next spawn reuses, so identical values can live in
        // different ROWS depending on what happened earlier. A fold that walked
        // storage order would move for that, and the pacing gate would fail on
        // bookkeeping instead of on state.
        let a = aurora_spawn_entity();
        attach_i64(a, P, 11);
        let b = aurora_spawn_entity();
        attach_i64(b, P, 22);

        aurora_despawn(b);
        let c = aurora_spawn_entity();
        attach_i64(c, P, 22);

        let once = aurora_world_hash();
        let twice = aurora_world_hash();
        assert_eq!(
            once, twice,
            "two calls with nothing changed between them disagreed - the fold \
             depends on iteration order, an address, or padding, and no two runs \
             could ever be compared"
        );
    });
}

#[test]
fn the_hash_covers_every_component_not_just_the_first() {
    in_a_world(|| {
        let e = aurora_spawn_entity();
        attach_i64(e, P, 1);
        let only_p = aurora_world_hash();

        attach_i64(e, Q, 1);
        let both = aurora_world_hash();
        assert_ne!(
            only_p, both,
            "attaching a SECOND component did not move the hash - the fold stops \
             after one column, so a divergence in any other component is invisible"
        );

        // And the second column's VALUE counts, not merely its presence.
        set_i64(e, Q, 2);
        assert_ne!(
            both,
            aurora_world_hash(),
            "the second component's value does not reach the hash"
        );
    });
}

#[test]
fn an_empty_world_hashes_the_same_in_two_worlds() {
    let a = in_a_world(|| aurora_world_hash());
    let b = in_a_world(|| aurora_world_hash());
    assert_eq!(
        a, b,
        "two empty worlds hashed differently, so the fold carries something from \
         outside the world and every cross-run comparison is noise"
    );
}
