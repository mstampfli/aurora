//! `+T` and `!T` select on what an entity HAS, through the compiled path.
//!
//! Exercised natively rather than through the interpreter, because that is the
//! one games run - and because the two disagreed. `QTerm::Without` reached
//! codegen as an empty match arm, so every compiled `!T` matched as though it
//! had not been written: `query<&Body, !Flight>` returned the fliers too. The
//! interpreter implemented it correctly the whole time, and only the interpreter
//! had a test, so a filter that silently selected everything looked covered.
//!
//! Each case gets its own thread: the world is per-thread, so sharing one would
//! make these depend on each other.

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

const COMPONENTS: &str = "component Mover { v: i64 }\ncomponent Flight { }\n";

/// Counts as `with * 100 + without`, so one call reports both halves and a
/// filter that matches everything cannot hide behind the other one being right.
const COUNT: &str = "
    let mut with = 0
    for x in query<&Mover, +Flight> {
        with = with + 1
    }
    let mut without = 0
    for x in query<&Mover, !Flight> {
        without = without + 1
    }
    with * 100 + without";

#[test]
fn without_excludes_what_with_selects() {
    let n = run(&format!(
        "{COMPONENTS}
         fn run() -> i64 {{
             spawn(Mover {{ v: 1 }})
             spawn(Mover {{ v: 2 }}, Flight {{ }})
             spawn(Mover {{ v: 3 }})
             {COUNT}
         }}"
    ));
    // One flier, two without. Before the fix this was 103: `!Flight` matched all
    // THREE, so the two halves summed to more entities than the world held -
    // which is the shape of the bug, and is why both halves are counted here
    // rather than just the excluded one.
    assert_eq!(n, 102, "expected 1 with and 2 without, got {n}");
}

#[test]
fn nothing_carries_the_component() {
    let n = run(&format!(
        "{COMPONENTS}
         fn run() -> i64 {{
             spawn(Mover {{ v: 1 }})
             spawn(Mover {{ v: 2 }})
             {COUNT}
         }}"
    ));
    assert_eq!(n, 2, "expected 0 with and 2 without, got {n}");
}

#[test]
fn everything_carries_the_component() {
    let n = run(&format!(
        "{COMPONENTS}
         fn run() -> i64 {{
             spawn(Mover {{ v: 1 }}, Flight {{ }})
             spawn(Mover {{ v: 2 }}, Flight {{ }})
             {COUNT}
         }}"
    ));
    assert_eq!(n, 200, "expected 2 with and 0 without, got {n}");
}

#[test]
fn attach_and_detach_move_an_entity_between_the_two() {
    // The pair together: a capability granted after the entity exists moves it
    // from one side of the filter to the other, and taking it back moves it
    // home. Without runtime attach, `+T`/`!T` could only ever describe what an
    // entity was born with.
    let n = run(&format!(
        "{COMPONENTS}
         fn run() -> i64 {{
             let a = spawn(Mover {{ v: 1 }})
             let b = spawn(Mover {{ v: 2 }})
             attach(b, Flight {{ }})
             let mut mid = 0
             for x in query<&Mover, +Flight> {{
                 mid = mid + 1
             }}
             detach(b, Flight)
             let mut back = 0
             for x in query<&Mover, !Flight> {{
                 back = back + 1
             }}
             mid * 100 + back
         }}"
    ));
    assert_eq!(n, 102, "expected 1 flier then 2 walkers, got {n}");
}

// --- the `where` filter ----------------------------------------------------
//
// `QueryExpr::filter` is in the grammar (docs/01 §365), parsed, name-resolved,
// and honoured by the interpreter - and codegen never read it. Every compiled
// program iterated the UNFILTERED match set, so a `where` clause was a comment.
// The same class and the same function as `!T` above, found the same way.

const POS: &str = "component Pos { x: i64 }\n";

/// The filter runs per entity, over that entity's own bindings.
#[test]
fn a_where_clause_selects_entities() {
    let n = run(&format!(
        "{POS}
         fn run() -> i64 {{
             spawn(Pos {{ x: 1 }})
             spawn(Pos {{ x: 2 }})
             spawn(Pos {{ x: 3 }})
             let mut n = 0
             for p in query<&Pos> where p.x > 2 {{ n = n + 1 }}
             n
         }}"
    ));
    // One entity has x > 2. Before the fix this was 3: the clause was ignored.
    assert_eq!(n, 1);
}

/// A filter that is false for EVERY entity runs the body no times - the case a
/// "select everything" bug passes and a "select nothing" bug fails.
#[test]
fn a_where_clause_that_matches_nothing_runs_the_body_no_times() {
    let n = run(&format!(
        "{POS}
         fn run() -> i64 {{
             spawn(Pos {{ x: 1 }})
             spawn(Pos {{ x: 2 }})
             let mut n = 0
             for p in query<&Pos> where p.x > 100 {{ n = n + 1 }}
             n
         }}"
    ));
    assert_eq!(n, 0);
}

/// And no filter still visits everything, so the guard cannot have been wired in
/// as "skip unless proven otherwise".
#[test]
fn a_query_without_a_where_clause_still_visits_every_match() {
    let n = run(&format!(
        "{POS}
         fn run() -> i64 {{
             spawn(Pos {{ x: 1 }})
             spawn(Pos {{ x: 2 }})
             spawn(Pos {{ x: 3 }})
             let mut n = 0
             for p in query<&Pos> {{ n = n + 1 }}
             n
         }}"
    ));
    assert_eq!(n, 3);
}

/// A skipped entity must not be MUTATED either - the filter guards the whole
/// body, not just a counter in it.
#[test]
fn a_where_clause_guards_a_mutating_body() {
    let n = run(&format!(
        "{POS}
         fn run() -> i64 {{
             spawn(Pos {{ x: 1 }})
             spawn(Pos {{ x: 50 }})
             for p in query<&mut Pos> where p.x > 10 {{ p.x = p.x + 1000 }}
             let mut total = 0
             for p in query<&Pos> {{ total = total + p.x }}
             total
         }}"
    ));
    // 1 untouched, 50 bumped: 1 + 1050.
    assert_eq!(n, 1051);
}

/// The filter is a full expression, and `continue`/`break` in the BODY still
/// reach this loop with a filter in front of them - the guard is emitted after
/// the loop frame is pushed, so it shares the same `step` block.
#[test]
fn a_where_clause_composes_with_break_in_the_body() {
    let n = run(&format!(
        "{POS}
         fn run() -> i64 {{
             spawn(Pos {{ x: 1 }})
             spawn(Pos {{ x: 20 }})
             spawn(Pos {{ x: 30 }})
             let mut n = 0
             for p in query<&Pos> where p.x > 10 {{
                 n = n + 1
                 if n == 1 {{ break }}
             }}
             n
         }}"
    ));
    assert_eq!(n, 1);
}
