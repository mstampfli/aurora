//! What an OPEN query loop is allowed to see.
//!
//! A query's match set is decided when the loop opens, and that is what makes
//! spawning during iteration harmless. Losing qualification is NOT symmetric: an
//! entity that stops being a legitimate target of a running loop has to stop
//! being visited, and the compiled loop learns that from one byte per match that
//! the runtime clears.
//!
//! These drive the runtime's own host functions, because the byte IS the
//! contract between the runtime and the compiled loop: `query_live()` hands the
//! loop the base of the array and the loop branches on it per iteration. A test
//! that went through compiled Aurora would be testing codegen's use of the byte
//! as well, and could not tell which half was wrong.
//!
//! Each case runs in its OWN THREAD: the world is thread-local, so sharing one
//! would make these depend on each other's leftovers.

use aurora_runtime::*;

/// Component ids are just numbers to the runtime; the compiler hashes names into
/// them. Distinct constants are all this needs.
const A: i64 = 101;
const DEAD: i64 = 102;

fn in_a_world<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> R {
    std::thread::spawn(f).join().expect("worker panicked")
}

/// Attach a one-byte component. The value is irrelevant to matching; what
/// matters is that the row exists.
fn attach(e: i64, tid: i64) {
    let byte = [1u8];
    unsafe { aurora_store_component(e, tid, byte.as_ptr(), 1) };
}

/// The liveness byte for match `i` of the innermost open loop.
fn live_byte(i: usize) -> u8 {
    let base = aurora_query_live() as *const u8;
    assert!(!base.is_null(), "no query is open");
    unsafe { *base.add(i) }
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

/// GAINING an excluded component disqualifies an entity from a running loop.
///
/// The symmetric case - losing a REQUIRED component - was handled, and the
/// design note claimed "only loss of qualification needs handling". Gaining an
/// excluded component IS loss of qualification, and it was not handled: five
/// entities matched `!Dead`, the body attached `Dead` to four of them, and the
/// loop went on visiting all five.
#[test]
fn gaining_an_excluded_component_stops_an_open_loop_visiting_it() {
    in_a_world(|| {
        let mut ents = Vec::new();
        for _ in 0..5 {
            let e = aurora_spawn_entity();
            attach(e, A);
            ents.push(e);
        }
        let n = begin(&[A], &[DEAD]);
        assert_eq!(n, 5, "all five carry A and none carries Dead");
        for i in 0..5 {
            assert_eq!(live_byte(i), 1, "match {i} starts live");
        }

        // What the body does: mark the other four dead.
        for &e in &ents[1..] {
            attach(e, DEAD);
        }

        assert_eq!(
            live_byte(0),
            1,
            "the entity that stayed alive is still live"
        );
        for i in 1..5 {
            assert_eq!(
                live_byte(i),
                0,
                "match {i} gained `Dead`, which this loop excludes, so it must \
                 not be visited again"
            );
        }
        aurora_query_end();
    });
}

/// And a component the loop does NOT exclude changes nothing.
///
/// The rule is about the query's own shape. A blanket "any attach kills every
/// match" would pass the test above and would stop loops that have no business
/// stopping.
#[test]
fn gaining_an_unrelated_component_leaves_the_loop_alone() {
    in_a_world(|| {
        let e = aurora_spawn_entity();
        attach(e, A);
        let n = begin(&[A], &[]);
        assert_eq!(n, 1);
        attach(e, DEAD);
        assert_eq!(
            live_byte(0),
            1,
            "this loop excluded nothing, so `Dead` is not its business"
        );
        aurora_query_end();
    });
}

/// Re-attaching a component the entity already has is not a change of
/// membership, and must not disqualify it.
#[test]
fn overwriting_a_component_is_not_a_loss_of_qualification() {
    in_a_world(|| {
        let e = aurora_spawn_entity();
        attach(e, A);
        attach(e, DEAD);
        // A loop that requires A and excludes nothing: writing DEAD again is a
        // value overwrite, not a new row.
        let n = begin(&[A], &[DEAD]);
        assert_eq!(n, 0, "it already carries Dead, so it never matched");
        aurora_query_end();

        let n = begin(&[A], &[]);
        assert_eq!(n, 1);
        attach(e, DEAD);
        assert_eq!(live_byte(0), 1);
        aurora_query_end();
    });
}

// --- destroying the world under an open loop -------------------------------
//
// `world_clear` and `scene_load` both drop every component column. A loop that
// is running holds one pointer per match into those columns, so both have to
// stop it before the storage goes away - and they are one operation with two
// callers, which is why both now go through `replace_world`.

/// The path a scene file is written to for one test.
fn scratch(name: &str) -> String {
    // Through `aurora_fault`, so the process id that keeps parallel tests off
    // each other's files is written down once. This file already had it;
    // `image_measure` did not, and went red twice in a day under the full suite
    // for exactly that.
    aurora_fault::scratch_file(&format!("ecs-iteration-{name}"), "scn")
        .to_string_lossy()
        .into_owned()
}

fn save(path: &str) -> i64 {
    unsafe { aurora_scene_save(path.as_ptr(), path.len() as i64) }
}
fn load(path: &str) -> i64 {
    unsafe { aurora_scene_load(path.as_ptr(), path.len() as i64) }
}

/// Saving a world that has ever despawned anything must WORK.
///
/// `scene_save` walked the component column's `owner` array without skipping the
/// holes `despawn` leaves, and looked up `gen[u32::MAX]`. Three lines - spawn,
/// despawn, save - aborted the process with `index out of bounds: the len is 2
/// but the index is 4294967295`, and because a panic cannot cross `extern "C"`
/// the message the user got was `failed to initiate panic, error 5, aborting`.
///
/// Its RED is the whole process dying, which is the severity of the defect: a
/// save button that kills the game.
#[test]
fn saving_a_world_that_has_despawned_something_works() {
    in_a_world(|| {
        let keep = aurora_spawn_entity();
        attach(keep, A);
        let kill = aurora_spawn_entity();
        attach(kill, A);
        aurora_despawn(kill);

        let path = scratch("save-after-despawn");
        assert_eq!(save(&path), 1, "the save must succeed");

        // And what came back names only the survivor.
        aurora_world_clear();
        assert_eq!(load(&path), 1, "the scene must load");
        assert_eq!(aurora_entity_count(), 1, "one entity survived the despawn");
        assert_eq!(
            aurora_entity_alive(keep),
            1,
            "and it is the one that was not killed, with its generation intact"
        );
        let _ = std::fs::remove_file(&path);
    });
}

/// `scene_load` from inside a running loop stops it, rather than dropping the
/// storage it is reading.
///
/// `world_clear` marked every open match dead and dropped the retired frames;
/// its sibling did neither, and replacing the world under an open loop was a
/// use-after-free - 3 runs of 3 aborted with "corrupted double-linked list", one
/// after printing a sum read out of freed chunks.
#[test]
fn scene_load_under_an_open_loop_ends_it() {
    in_a_world(|| {
        let path = scratch("load-under-loop");
        // A scene with one entity, saved from a world we then refill.
        let e = aurora_spawn_entity();
        attach(e, A);
        assert_eq!(save(&path), 1);
        aurora_world_clear();

        for _ in 0..4 {
            let e = aurora_spawn_entity();
            attach(e, A);
        }
        let n = begin(&[A], &[]);
        assert_eq!(n, 4);
        assert_eq!(live_byte(0), 1);

        assert_eq!(load(&path), 1, "the scene must load");
        for i in 0..4 {
            assert_eq!(
                live_byte(i),
                0,
                "match {i} names a row in a column `scene_load` has just dropped"
            );
        }
        aurora_query_end();
        let _ = std::fs::remove_file(&path);
    });
}

/// The same, for the sibling that already did it. A regression guard: the two
/// now share one primitive, and this says the shared one still does what the
/// original did.
#[test]
fn world_clear_under_an_open_loop_ends_it() {
    in_a_world(|| {
        for _ in 0..3 {
            let e = aurora_spawn_entity();
            attach(e, A);
        }
        let n = begin(&[A], &[]);
        assert_eq!(n, 3);
        aurora_world_clear();
        for i in 0..3 {
            assert_eq!(live_byte(i), 0, "match {i} must not be visited again");
        }
        aurora_query_end();
    });
}

/// A scene file that fails to parse must leave the world it could not replace
/// intact - including the loop that is running over it.
#[test]
fn a_scene_that_does_not_load_changes_nothing() {
    in_a_world(|| {
        let e = aurora_spawn_entity();
        attach(e, A);
        let n = begin(&[A], &[]);
        assert_eq!(n, 1);

        let path = scratch("not-a-scene");
        std::fs::write(&path, b"NOPE not a scene at all").expect("write");
        assert_eq!(load(&path), 0, "a file without the magic must be refused");

        assert_eq!(
            live_byte(0),
            1,
            "nothing was replaced, so the loop is still looking at its own world"
        );
        assert_eq!(aurora_entity_count(), 1);
        aurora_query_end();
        let _ = std::fs::remove_file(&path);
    });
}

/// The REST OF THE CURRENT ITERATION still runs after the world is replaced, and
/// it still holds the row's address.
///
/// The compiled loop tests the liveness byte ONCE, at the top of the body. So
/// marking every match dead stops the next iteration and cannot stop this one:
/// `for p in query<&mut Pos> { scene_load(..); p.x += 1 }` writes through a
/// pointer into a chunk the load has freed. Measured with 20000 entities: glibc
/// "corrupted double-linked list" in 3 runs of 5, and a sum read out of freed
/// storage in the other 2 - WITH the liveness bytes already zeroed.
///
/// So the columns outlive the loop. This test does what the compiled loop does -
/// takes the column base, replaces the world, then writes through it - and is
/// therefore meaningful only under a sanitiser or an allocator that notices. It
/// is written for `tools/asan.sh`, where a use-after-free here is a report.
#[test]
fn a_write_through_a_binding_after_the_world_is_replaced_lands_somewhere_alive() {
    in_a_world(|| {
        let path = scratch("write-after-replace");
        let e = aurora_spawn_entity();
        attach(e, A);
        assert_eq!(save(&path), 1);

        let n = begin(&[A], &[]);
        assert_eq!(n, 1);
        // What the compiled loop holds for the whole body: one pointer per match.
        let col = aurora_query_col(A) as *const i64;
        assert!(!col.is_null(), "the query must have a column for A");
        let row = unsafe { *col } as *mut u8;
        assert!(!row.is_null(), "and a row pointer for the one match");

        assert_eq!(load(&path), 1, "the scene must load");
        assert_eq!(live_byte(0), 0, "the next iteration must skip");

        // THIS iteration does not skip - it is already inside the body.
        unsafe { row.write(0xAB) };
        assert_eq!(unsafe { row.read() }, 0xAB, "the storage is still there");

        aurora_query_end();
        let _ = std::fs::remove_file(&path);
    });
}
