//! WHAT AN `on_enter` SYSTEM IS ALLOWED TO SEE.
//!
//! `on_enter(Phase::Active)` narrows a system's queries to the entities that
//! entered that state THIS TICK. These drive the runtime's own host functions,
//! because the restriction IS the contract between the scheduler and
//! `query_begin`: the scheduler sets it around one system, and every query that
//! system opens is answered from the entered set instead of from the world. A
//! test through compiled Aurora would be testing codegen's use of it as well and
//! could not say which half was wrong.
//!
//! Each case runs in its OWN THREAD: the world and the entered sets are
//! thread-local, so sharing one would make these depend on each other's
//! leftovers.

use aurora_runtime::*;

/// Component ids are just numbers to the runtime; the compiler hashes names into
/// them. So is a state key - `comp_id("Phase::Active")` on the real path.
const A: i64 = 201;
const OTHER: i64 = 202;
const ACTIVE: i64 = 9001;
const READY: i64 = 9002;

fn in_a_world<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> R {
    std::thread::spawn(f).join().expect("worker panicked")
}

fn attach(e: i64, tid: i64) {
    let byte = [1u8];
    unsafe { aurora_store_component(e, tid, byte.as_ptr(), 1) };
}

fn begin(required: &[i64], excluded: &[i64]) -> i64 {
    unsafe {
        aurora_query_begin(
            required.as_ptr(),
            required.len() as i64,
            excluded.as_ptr(),
            excluded.len() as i64,
        )
    }
}

fn spawn_with_a() -> i64 {
    let e = aurora_spawn_entity();
    attach(e, A);
    e
}

#[test]
fn a_restricted_query_sees_only_what_entered() {
    in_a_world(|| {
        let ents: Vec<i64> = (0..5).map(|_| spawn_with_a()).collect();
        unsafe { aurora_note_enter(ACTIVE, ents[1]) };
        unsafe { aurora_note_enter(ACTIVE, ents[3]) };

        // THE CONTROL, first: unrestricted, the query still selects all five.
        // Without it, a restriction that broke querying outright would pass the
        // assertion below by returning nothing for the right reason.
        assert_eq!(begin(&[A], &[]), 5, "unrestricted, every entity matches");
        aurora_query_end();

        unsafe { aurora_restrict_enter(ACTIVE) };
        let n = begin(&[A], &[]);
        aurora_query_end();
        unsafe { aurora_restrict_clear() };
        assert_eq!(n, 2, "only the two that entered Active are visited");
    })
}

#[test]
fn a_restricted_query_still_applies_its_component_filters() {
    // The system's query is still its query. An entity that entered the state
    // but does not carry what the loop selects on is not a match, or `on_enter`
    // would smuggle entities past a filter the author wrote.
    in_a_world(|| {
        let with_a = spawn_with_a();
        let without_a = aurora_spawn_entity();
        attach(without_a, OTHER);
        unsafe { aurora_note_enter(ACTIVE, with_a) };
        unsafe { aurora_note_enter(ACTIVE, without_a) };

        unsafe { aurora_restrict_enter(ACTIVE) };
        let n = begin(&[A], &[]);
        aurora_query_end();
        unsafe { aurora_restrict_clear() };
        assert_eq!(n, 1, "the entity that entered but lacks `A` is not a match");
    })
}

#[test]
fn an_excluded_component_still_excludes_under_a_restriction() {
    in_a_world(|| {
        let plain = spawn_with_a();
        let excluded = spawn_with_a();
        attach(excluded, OTHER);
        unsafe { aurora_note_enter(ACTIVE, plain) };
        unsafe { aurora_note_enter(ACTIVE, excluded) };

        unsafe { aurora_restrict_enter(ACTIVE) };
        let n = begin(&[A], &[OTHER]);
        aurora_query_end();
        unsafe { aurora_restrict_clear() };
        assert_eq!(n, 1, "`!OTHER` still excludes an entity that entered");
    })
}

#[test]
fn entering_twice_in_one_tick_is_entered_once() {
    // A machine that leaves a state and re-enters it inside one tick has entered
    // it once as far as anything observable goes. Dispatching twice would run an
    // effect twice from one tick's worth of cause.
    in_a_world(|| {
        let e = spawn_with_a();
        unsafe { aurora_note_enter(ACTIVE, e) };
        unsafe { aurora_note_enter(ACTIVE, e) };

        unsafe { aurora_restrict_enter(ACTIVE) };
        let n = begin(&[A], &[]);
        aurora_query_end();
        unsafe { aurora_restrict_clear() };
        assert_eq!(
            n, 1,
            "one entity entered, however many times it was recorded"
        );
    })
}

#[test]
fn states_do_not_leak_into_each_other() {
    in_a_world(|| {
        let a = spawn_with_a();
        let b = spawn_with_a();
        unsafe { aurora_note_enter(ACTIVE, a) };
        unsafe { aurora_note_enter(READY, b) };

        unsafe { aurora_restrict_enter(ACTIVE) };
        let n = begin(&[A], &[]);
        aurora_query_end();
        unsafe { aurora_restrict_clear() };
        assert_eq!(
            n, 1,
            "a restriction to Active does not see what entered Ready"
        );
    })
}

#[test]
fn an_entity_that_died_after_entering_is_not_visited() {
    in_a_world(|| {
        let e = spawn_with_a();
        unsafe { aurora_note_enter(ACTIVE, e) };
        aurora_despawn(e);

        unsafe { aurora_restrict_enter(ACTIVE) };
        let n = begin(&[A], &[]);
        aurora_query_end();
        unsafe { aurora_restrict_clear() };
        assert_eq!(n, 0, "a dead entity is not a target, whatever it entered");
    })
}

/// THE CACHE IS THE DANGEROUS PART, in both directions.
///
/// `QCACHE` is keyed on (world, structure version, required, excluded) and a
/// restriction appears in none of those. A restricted frame left in the cache
/// would be handed to an ordinary query, which would then silently see only the
/// entities that happened to change state - a wrong answer that looks like a
/// working program.
#[test]
fn a_restricted_frame_is_never_served_to_an_ordinary_query() {
    in_a_world(|| {
        let ents: Vec<i64> = (0..4).map(|_| spawn_with_a()).collect();
        unsafe { aurora_note_enter(ACTIVE, ents[0]) };

        unsafe { aurora_restrict_enter(ACTIVE) };
        assert_eq!(begin(&[A], &[]), 1, "restricted: only the one that entered");
        aurora_query_end();
        unsafe { aurora_restrict_clear() };

        // Same shape, no restriction, no structural change in between - which is
        // exactly when the cache would hand back the frame it just retired.
        assert_eq!(
            begin(&[A], &[]),
            4,
            "an ordinary query must see all four, not the restricted frame"
        );
        aurora_query_end();
    })
}

/// And the other direction: an ordinary frame in the cache must not be handed to
/// a restricted query, which would make `on_enter` see the whole world.
#[test]
fn an_ordinary_frame_is_never_served_to_a_restricted_query() {
    in_a_world(|| {
        let ents: Vec<i64> = (0..4).map(|_| spawn_with_a()).collect();
        unsafe { aurora_note_enter(ACTIVE, ents[0]) };

        assert_eq!(begin(&[A], &[]), 4, "ordinary first, so the cache is warm");
        aurora_query_end();

        unsafe { aurora_restrict_enter(ACTIVE) };
        let n = begin(&[A], &[]);
        aurora_query_end();
        unsafe { aurora_restrict_clear() };
        assert_eq!(
            n, 1,
            "the restricted query must not get the cached full frame"
        );
    })
}
