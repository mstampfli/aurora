//! `scene_save` must survive a despawn.
//!
//! # What was wrong
//!
//! AUDIT item 23 made `Store::remove` vacate a row IN PLACE rather than
//! swap-remove it, because a swap-remove moved a live entity's row out from
//! under an open query loop. A vacated row's owner is `NO_OWNER == u32::MAX`.
//! `scene_save` still walked every row of `st.owner` and evaluated
//! `w.gen[idx as usize]`, so:
//!
//! ```text
//! panicked at crates/aurora-runtime/src/lib.rs:3231:48:
//!             index out of bounds: the len is 1 but the index is 4294967295
//! ```
//!
//! and, because a `panic!` cannot cross `extern "C"`, exit 134 with a core dump
//! and no message. `spawn` + `despawn` + `scene_save` is three lines, and it is
//! what a save button does. The control - the byte-identical program without the
//! `despawn` line - exited 0.
//!
//! # What is checked
//!
//! Both halves. That the save SUCCEEDS after a despawn, and - the part a "did
//! not crash" test would miss - that the hole is not WRITTEN: a vacated row
//! names an entity that is not in the file's own live list, so saving it would
//! be a second defect quietly taking the first one's place.

use std::path::{Path, PathBuf};

/// A component id, the way codegen makes one (FNV-1a of the name); any stable
/// number will do here.
const TID: i64 = 0x0BAD_F00D;

fn scene_path(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("aurora-scene-{name}-{}.ascn", std::process::id()));
    p
}

fn save(path: &Path) -> i64 {
    let s = path.to_string_lossy().into_owned();
    unsafe { aurora_runtime::aurora_scene_save(s.as_ptr(), s.len() as i64) }
}

fn spawn_with_component(value: i64) -> i64 {
    let e = aurora_runtime::aurora_spawn_entity();
    let bytes = value.to_le_bytes();
    unsafe { aurora_runtime::aurora_store_component(e, TID, bytes.as_ptr(), 8) };
    e
}

/// THE REPRO. One despawn used to turn exit 0 into exit 134.
#[test]
fn saving_after_a_despawn_does_not_abort() {
    aurora_runtime::aurora_world_clear();
    let dead = spawn_with_component(1);
    let live = spawn_with_component(2);
    aurora_runtime::aurora_despawn(dead);

    let path = scene_path("after-despawn");
    let rc = save(&path);
    assert_eq!(rc, 1, "scene_save failed after a despawn");
    assert!(
        aurora_runtime::aurora_entity_alive(live) != 0,
        "the surviving entity should still be alive"
    );
    let _ = std::fs::remove_file(&path);
}

/// THE CONTROL. The byte-identical program without the despawn - so the test
/// above cannot pass because `scene_save` stopped saving anything.
#[test]
fn saving_without_a_despawn_still_works() {
    aurora_runtime::aurora_world_clear();
    spawn_with_component(1);
    spawn_with_component(2);

    let path = scene_path("no-despawn");
    assert_eq!(save(&path), 1, "scene_save failed on a world with no holes");
    let n = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    assert!(n > 0, "scene_save wrote an empty file");
    let _ = std::fs::remove_file(&path);
}

/// The hole must not be WRITTEN. A saved row whose owner is `NO_OWNER` would be
/// a triple naming an entity the file's own live list does not contain, which is
/// the wrong answer quietly replacing the crash.
#[test]
fn a_vacated_row_is_not_written_to_the_file() {
    aurora_runtime::aurora_world_clear();
    let a = spawn_with_component(1);
    let b = spawn_with_component(2);
    let c = spawn_with_component(3);

    let both = scene_path("three");
    assert_eq!(save(&both), 1);
    let three = std::fs::metadata(&both).map(|m| m.len()).unwrap_or(0);

    aurora_runtime::aurora_despawn(b);
    let after = scene_path("two");
    assert_eq!(save(&after), 1);
    let two = std::fs::metadata(&after).map(|m| m.len()).unwrap_or(0);

    assert!(
        two < three,
        "despawning an entity did not shrink the saved scene ({three} -> {two}); \
         the vacated row is still being written"
    );
    assert!(
        aurora_runtime::aurora_entity_alive(a) != 0 && aurora_runtime::aurora_entity_alive(c) != 0,
        "the entities that were not despawned must still be alive"
    );
    let _ = std::fs::remove_file(&both);
    let _ = std::fs::remove_file(&after);
}
