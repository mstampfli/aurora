//! Killing an entity while a loop is looking at it.
//!
//! `query_begin` hands the compiled loop one pointer per match per component,
//! computed ONCE, and the loop reads them for the whole body. That is what made
//! a query fast. It is also a promise that a row's ADDRESS does not move while
//! the loop holds it - and `Store::remove` was a swap-remove, which moves the
//! last row into the hole.
//!
//! So `despawn(e)` inside `for (e, m) in query<Entity, &mut M>` moved some other
//! entity's bytes under a pointer the loop was still going to use. The loop then
//! read and wrote the WRONG entity's component, silently: no null, no abort, no
//! wrong-looking number, just an entity that quietly did not get its update and
//! another one written past the end of the live rows.
//!
//! "Kill it when its hp reaches zero" is the most ordinary line in a game.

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

const MARK: &str = "component Mark { v: i64 }\ncomponent Tag { }\n";

/// Four entities carrying distinct powers of two, so the total says exactly
/// WHICH ones were updated rather than how many.
///
/// The first entity is despawned from inside the loop; the other three must each
/// get their value multiplied by ten. 20 + 40 + 80 = 140.
///
/// With a swap-remove this answered 68: removing row 0 moved the LAST entity's
/// bytes into it, so the pointer the loop held for that last entity addressed a
/// row that no longer belonged to anybody. It read the stale copy left behind,
/// multiplied that, and stored the result past the end of the live rows - while
/// the entity itself kept its original 8.
#[test]
fn despawning_inside_a_loop_does_not_move_another_entity_under_it() {
    let n = run(&format!(
        "{MARK}
         fn run() -> i64 {{
             spawn(Mark {{ v: 1 }})
             spawn(Mark {{ v: 2 }})
             spawn(Mark {{ v: 4 }})
             spawn(Mark {{ v: 8 }})
             for (e, m) in query<Entity, &mut Mark> {{
                 if m.v == 1 {{ despawn(e) }} else {{ m.v = m.v * 10 }}
             }}
             let mut total = 0
             for m in query<&Mark> {{ total = total + m.v }}
             total
         }}"
    ));
    assert_eq!(
        n, 140,
        "an entity was moved under the loop's pointers by a despawn"
    );
}

/// The same defect reached through `detach`, which removes a row without
/// removing the entity. 20 + 40 + 80 = 140 again, with the detached entity gone
/// from the Mark column entirely.
#[test]
fn detaching_inside_a_loop_does_not_move_another_entity_under_it() {
    let n = run(&format!(
        "{MARK}
         fn run() -> i64 {{
             spawn(Mark {{ v: 1 }})
             spawn(Mark {{ v: 2 }})
             spawn(Mark {{ v: 4 }})
             spawn(Mark {{ v: 8 }})
             for (e, m) in query<Entity, &mut Mark> {{
                 if m.v == 1 {{ detach(e, Mark) }} else {{ m.v = m.v * 10 }}
             }}
             let mut total = 0
             for m in query<&Mark> {{ total = total + m.v }}
             total
         }}"
    ));
    assert_eq!(
        n, 140,
        "an entity was moved under the loop's pointers by a detach"
    );
}

/// A despawned entity must not be VISITED by the loop that despawned it either.
///
/// Iteration order is insertion order, so the first entity kills the last one -
/// which the loop has not reached yet. Its component pointer was computed before
/// it died; acting on it afterwards is acting on a corpse, and the sum says
/// whether that happened: only the two survivors may be counted.
#[test]
fn a_loop_does_not_visit_an_entity_that_died_earlier_in_the_same_loop() {
    let n = run(&format!(
        "{MARK}
         fn run() -> i64 {{
             spawn(Mark {{ v: 1 }})
             spawn(Mark {{ v: 2 }})
             spawn(Mark {{ v: 4 }})
             let last = spawn(Mark {{ v: 8 }})
             let mut seen = 0
             for (e, m) in query<Entity, &mut Mark> {{
                 if m.v == 1 {{ despawn(last) }}
                 seen = seen + m.v
             }}
             seen
         }}"
    ));
    // 1 + 2 + 4. The 8 must not appear: that entity was dead before the loop
    // reached it.
    assert_eq!(
        n, 7,
        "the loop visited an entity that had already been killed"
    );
}

/// `world_clear()` from inside a loop ends it, without freeing what the loop is
/// reading.
///
/// It used to DROP the open query frames - correct for the design it was written
/// for, where the loop asked the runtime for entity `i` each iteration and got
/// -1 once the set was empty. Since the matches became arrays the compiled loop
/// indexes directly, dropping them freed memory the loop still held pointers
/// into, on the one builtin whose entire job is a level transition.
#[test]
fn clearing_the_world_inside_a_loop_ends_it_instead_of_freeing_it() {
    let n = run(&format!(
        "{MARK}
         fn run() -> i64 {{
             spawn(Mark {{ v: 1 }})
             spawn(Mark {{ v: 2 }})
             spawn(Mark {{ v: 4 }})
             spawn(Mark {{ v: 8 }})
             let mut seen = 0
             for m in query<&mut Mark> {{
                 seen = seen + m.v
                 if m.v == 2 {{ world_clear() }}
             }}
             seen
         }}"
    ));
    // 1 + 2, and then nothing: the world is empty, so no further entity is a
    // legitimate target. 15 would mean the loop kept reading freed rows.
    assert_eq!(n, 3, "the loop went on reading after the world was cleared");
}

/// Spawning during a loop must not disturb it either - the case that already
/// worked, kept so a fix for removal cannot quietly break insertion.
#[test]
fn spawning_inside_a_loop_leaves_the_open_loop_alone() {
    let n = run(&format!(
        "{MARK}
         fn run() -> i64 {{
             spawn(Mark {{ v: 1 }})
             spawn(Mark {{ v: 2 }})
             let mut seen = 0
             for m in query<&mut Mark> {{
                 seen = seen + m.v
                 if m.v < 3 {{ spawn(Mark {{ v: 100 }}) }}
             }}
             seen
         }}"
    ));
    // The loop's match set was fixed when it opened: 1 + 2, never the new ones.
    assert_eq!(n, 3, "a spawn changed a query that was already open");
}
