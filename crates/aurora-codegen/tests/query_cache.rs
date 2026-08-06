//! A query whose answer cannot have changed is not recomputed - and one whose
//! answer CAN have changed always is.
//!
//! `query_begin` walked its driving column, built one pointer per match per
//! component and built the reverse index, every frame, even when nothing
//! structural had happened. For a system that queries the same components every
//! tick that is the same answer recomputed sixty times a second.
//!
//! The cache is keyed on the query's shape plus `World::structure`, which counts
//! MEMBERSHIP changes only. These tests are the other half of that claim: every
//! event that can change a match set must invalidate, and a plain component write
//! - which is what systems mostly do - must not.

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

const C: &str = "component Mark { v: i64 }\ncomponent Tag { }\n";

/// The case the cache exists for: same query, no membership change between them.
#[test]
fn the_same_query_twice_gives_the_same_answer() {
    let n = run(&format!(
        "{C}
         fn run() -> i64 {{
             spawn(Mark {{ v: 1 }})
             spawn(Mark {{ v: 2 }})
             let mut a = 0
             for m in query<&Mark> {{ a = a + m.v }}
             let mut b = 0
             for m in query<&Mark> {{ b = b + m.v }}
             a * 100 + b
         }}"
    ));
    assert_eq!(n, 303, "the second pass over an unchanged world disagreed");
}

/// A WRITE must be seen through the cached pointers. This is the whole bet: if
/// writing a component had to invalidate, the cache would never hit in a real
/// game, because writing components is what systems do.
#[test]
fn a_component_write_is_visible_to_the_next_pass() {
    let n = run(&format!(
        "{C}
         fn run() -> i64 {{
             spawn(Mark {{ v: 1 }})
             spawn(Mark {{ v: 2 }})
             for m in query<&mut Mark> {{ m.v = m.v * 10 }}
             let mut total = 0
             for m in query<&Mark> {{ total = total + m.v }}
             total
         }}"
    ));
    assert_eq!(n, 30, "a cached query served stale component values");
}

/// A spawn between two identical queries must be seen by the second.
#[test]
fn a_spawn_invalidates() {
    let n = run(&format!(
        "{C}
         fn run() -> i64 {{
             spawn(Mark {{ v: 1 }})
             let mut a = 0
             for m in query<&Mark> {{ a = a + m.v }}
             spawn(Mark {{ v: 2 }})
             let mut b = 0
             for m in query<&Mark> {{ b = b + m.v }}
             a * 100 + b
         }}"
    ));
    assert_eq!(n, 103, "a spawn was invisible to the next query");
}

/// And a despawn.
#[test]
fn a_despawn_invalidates() {
    let n = run(&format!(
        "{C}
         fn run() -> i64 {{
             spawn(Mark {{ v: 1 }})
             let doomed = spawn(Mark {{ v: 2 }})
             let mut a = 0
             for m in query<&Mark> {{ a = a + m.v }}
             despawn(doomed)
             let mut b = 0
             for m in query<&Mark> {{ b = b + m.v }}
             a * 100 + b
         }}"
    ));
    assert_eq!(n, 301, "a despawned entity survived in a cached query");
}

/// An attach changes which queries an entity matches, so it must invalidate the
/// ones that filter on what was attached.
#[test]
fn an_attach_invalidates() {
    let n = run(&format!(
        "{C}
         fn run() -> i64 {{
             let e = spawn(Mark {{ v: 1 }})
             spawn(Mark {{ v: 2 }}, Tag {{ }})
             let mut a = 0
             for m in query<&Mark, +Tag> {{ a = a + m.v }}
             attach(e, Tag {{ }})
             let mut b = 0
             for m in query<&Mark, +Tag> {{ b = b + m.v }}
             a * 100 + b
         }}"
    ));
    assert_eq!(n, 203, "an attach was invisible to the next query");
}

/// And a detach.
#[test]
fn a_detach_invalidates() {
    let n = run(&format!(
        "{C}
         fn run() -> i64 {{
             let e = spawn(Mark {{ v: 1 }}, Tag {{ }})
             spawn(Mark {{ v: 2 }}, Tag {{ }})
             let mut a = 0
             for m in query<&Mark, +Tag> {{ a = a + m.v }}
             detach(e, Tag)
             let mut b = 0
             for m in query<&Mark, +Tag> {{ b = b + m.v }}
             a * 100 + b
         }}"
    ));
    assert_eq!(n, 302, "a detached entity survived in a cached query");
}

/// Two queries that require the same component but exclude different ones are
/// different queries, and a cache keyed only on the required set would hand the
/// second one the first one's answer.
#[test]
fn the_excluded_set_is_part_of_the_key() {
    let n = run(&format!(
        "{C}
         fn run() -> i64 {{
             spawn(Mark {{ v: 1 }})
             spawn(Mark {{ v: 2 }}, Tag {{ }})
             let mut all = 0
             for m in query<&Mark> {{ all = all + m.v }}
             let mut untagged = 0
             for m in query<&Mark, !Tag> {{ untagged = untagged + m.v }}
             all * 100 + untagged
         }}"
    ));
    assert_eq!(
        n, 301,
        "two queries with different filters shared one answer"
    );
}

/// `world_clear` drops the storage a retired frame points into, so no frame may
/// survive it.
#[test]
fn clearing_the_world_invalidates_everything() {
    let n = run(&format!(
        "{C}
         fn run() -> i64 {{
             spawn(Mark {{ v: 1 }})
             spawn(Mark {{ v: 2 }})
             let mut a = 0
             for m in query<&Mark> {{ a = a + m.v }}
             world_clear()
             spawn(Mark {{ v: 4 }})
             let mut b = 0
             for m in query<&Mark> {{ b = b + m.v }}
             a * 100 + b
         }}"
    ));
    assert_eq!(n, 304, "a query survived the world it was computed against");
}

/// The same shape open twice at once. The inner loop cannot be handed the frame
/// the outer one is using, so it rebuilds - and both must still be right.
#[test]
fn a_query_nested_inside_itself_is_correct() {
    let n = run(&format!(
        "{C}
         fn run() -> i64 {{
             spawn(Mark {{ v: 1 }})
             spawn(Mark {{ v: 2 }})
             spawn(Mark {{ v: 4 }})
             let mut pairs = 0
             for a in query<&Mark> {{
                 for b in query<&Mark> {{ pairs = pairs + 1 }}
             }}
             pairs
         }}"
    ));
    assert_eq!(n, 9, "a query nested inside itself did not see every pair");
}

/// A loop that despawns must not leave a frame in the pool describing the world
/// as it was before - the liveness bytes it cleared are part of that frame.
#[test]
fn a_frame_that_did_not_survive_its_own_body_is_not_reused() {
    let n = run(&format!(
        "{C}
         fn run() -> i64 {{
             spawn(Mark {{ v: 1 }})
             spawn(Mark {{ v: 2 }})
             spawn(Mark {{ v: 4 }})
             for (e, m) in query<Entity, &mut Mark> {{
                 if m.v == 2 {{ despawn(e) }}
             }}
             let mut total = 0
             for m in query<&Mark> {{ total = total + m.v }}
             total
         }}"
    ));
    assert_eq!(n, 5, "a frame from before the despawn was handed back out");
}
