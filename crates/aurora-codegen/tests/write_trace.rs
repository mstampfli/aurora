//! Every component field write is recorded, and only when asked for.
//!
//! # Why this exists at all
//!
//! "For a given tick and entity: every component written, by which system, in
//! schedule order, with before and after values." That is the one thing a
//! conversion of this size cannot be done without - it is how you answer "which
//! system moved this" without guessing.
//!
//! # Why it is a CODEGEN feature and not a runtime one
//!
//! The ECS deliberately never sees a component write. `aurora_query_begin`
//! hands the compiled loop ONE POINTER PER MATCH, once, and the body stores
//! straight through it; the host call that would otherwise happen per access
//! was measured at ~21ns against 7ns for the iteration itself, and avoiding it
//! is why the component store is chunked and uses holes rather than
//! swap-remove. There is no hook site in the runtime. The record has to be
//! emitted by the compiler, at the store, or not at all.
//!
//! # What this asserts, and what would have caught a mistake
//!
//! Three things, each of which fails on its own:
//!
//! * a write inside a system IS recorded, with the before and after values
//! * a write to a plain STRUCT is NOT recorded - the trace answers a question
//!   about components, and a hook that cannot tell the two apart fires on every
//!   local in the program
//! * nothing at all is recorded with the flag off, because the whole point of
//!   it being a flag is that a build without it pays nothing

use aurora_codegen::BuildOpts;

/// Compile and run `src`, with the write trace on or off.
fn run(src: &str, trace: bool) -> Result<(), String> {
    // The WORLD is thread-local and outlives one compiled program, so two runs
    // in one test share entities. Measured the hard way: the first run left a
    // `Mark { v: 9 }` behind, the second run's query matched it FIRST, and the
    // trace's first record read `before = 9` for a component spawned with 7.
    // The trace was right and the harness was dirty.
    aurora_runtime::aurora_world_clear();
    let (module, diags) = aurora_parser::parse_str(&aurora_std::with_std(src));
    assert!(
        !diags.iter().any(|d| d.is_error()),
        "test program does not parse: {diags:?}"
    );
    let mut opts = BuildOpts::release();
    if trace {
        opts = opts.with_trace();
    }
    let jit = aurora_codegen::build_with(&module, &opts)?;
    assert!(
        jit.failures().is_empty(),
        "test program did not lower: {:?}",
        jit.failures()
    );
    jit.call_i64("main", &[])
        .map_err(|e| format!("main failed: {e}"))?;
    Ok(())
}

/// A component written once by one system, with values chosen so a confusion
/// between `before` and `after` cannot pass: 7 -> 9.
const WRITES_A_COMPONENT: &str = r#"
component Mark { v: i64 }

system bump() stage(FixedUpdate) {
    for m in query<&mut Mark> {
        m.v = 9
    }
}

fn main() {
    let e = spawn(Mark { v: 7 })
    trace_begin()
    run_systems()
    trace_end()
    println("records=" + str(trace_len()))
}
"#;

#[test]
fn a_component_write_is_recorded_only_when_the_trace_is_on() {
    // With the flag OFF, the program must behave as if the feature does not
    // exist - `trace_len()` is 0 because no call was ever emitted.
    run(WRITES_A_COMPONENT, false).expect("compiles without the trace");
    let off = aurora_runtime::aurora_trace_len();
    assert_eq!(
        off, 0,
        "the trace recorded {off} writes with the flag OFF - the call is being \
         emitted unconditionally, so every release build pays for it"
    );

    // With the flag ON, the one write must be there.
    run(WRITES_A_COMPONENT, true).expect("compiles with the trace");
    // NOT a count. `run_systems` drains however many fixed ticks the
    // accumulator owes, so the number of records is a fact about PACING, and an
    // assertion on it would be measuring the clock rather than the trace.
    // Measured: 2 here. What must hold is the CONTENT.
    let on = aurora_runtime::aurora_trace_len();
    assert!(
        on >= 1,
        "no write was recorded with the trace ON - the hook is not being emitted"
    );
    // Fields: 0 tick, 1 system, 2 component, 3 entity, 4 before, 5 after,
    // 6 field.
    assert_eq!(
        aurora_runtime::aurora_trace_at(0, 4),
        7,
        "first record's `before` is not the 7 the component was spawned with"
    );
    assert_eq!(
        aurora_runtime::aurora_trace_at(0, 5),
        9,
        "first record's `after` is not the 9 the system assigned"
    );
    assert_ne!(
        aurora_runtime::aurora_trace_at(0, 1),
        0,
        "the record names no system"
    );
    // THE WRITER IS NEVER THE EMPTY STRING. It was, for every write outside a
    // `stage(..)` system - which is most writes in a real game - and the field
    // looked answered because it held `comp_id("")`, a number like any other.
    const EMPTY_ID: i64 = -3750763034362895579;
    assert_ne!(
        aurora_runtime::aurora_trace_at(0, 1),
        EMPTY_ID,
        "the writer is `comp_id(\"\")` - the trace is recording an empty name, so \
         `which system wrote this` cannot be answered for any frame-side write"
    );
    // THE WRITER IS THE SYSTEM THAT WROTE IT, by name.
    //
    // Spelled as the EXPECTED HASH rather than compared against something the
    // compiler hands back, because a check whose expected value comes from the
    // thing under test cannot see that thing being wrong. These are FNV-1a
    // 64-bit over the name, offset 0xcbf29ce484222325, prime 0x100000001b3,
    // read as a signed i64 - the same `comp_id` codegen uses, restated here
    // rather than shared, so a change to that function has to be deliberate.
    const BUMP: i64 = -14119258795989899; // comp_id("bump")
    const V: i64 = -5808540380479486455; // comp_id("v")
    assert_eq!(
        aurora_runtime::aurora_trace_at(0, 1),
        BUMP,
        "the writer is not the system `bump` that made the write"
    );
    // AND IT NAMES THE FIELD. Without this a fold keyed on (component, entity)
    // collapses every field into whichever was written last, and two runs that
    // disagree about a position read as agreeing - which is exactly the false
    // result this field was added to prevent.
    assert_eq!(
        aurora_runtime::aurora_trace_at(0, 6),
        V,
        "the record does not name field `v` as the one that moved"
    );
    // NOT a second record: `run_systems` drains however many ticks the
    // accumulator owes, so how many records exist is a fact about PACING. The
    // first version of this assertion compared record 0 against record 1 and
    // failed because only one existed - the same mistake this file's own
    // comment on the COUNT warns about.
    assert_eq!(
        aurora_runtime::aurora_trace_at(9999, 0),
        -1,
        "an index past the end must answer -1, not a stale record"
    );
    assert_eq!(
        aurora_runtime::aurora_trace_overflowed(),
        0,
        "the trace reported dropping records for a single write"
    );
}

/// The same shape, but the thing written is a plain struct rather than a
/// component. A hook that keys on "is this a field store" instead of "is this a
/// COMPONENT field store" records this one too.
const WRITES_A_PLAIN_STRUCT: &str = r#"
struct Local { v: i64 }
component Mark { v: i64 }

system bump() stage(FixedUpdate) {
    let mut s = Local { v: 7 }
    s.v = 9
    println("s=" + str(s.v))
}

fn main() {
    let e = spawn(Mark { v: 0 })
    trace_begin()
    run_systems()
    trace_end()
}
"#;

#[test]
fn a_plain_struct_write_is_not_recorded() {
    run(WRITES_A_PLAIN_STRUCT, true).expect("compiles with the trace");
    let n = aurora_runtime::aurora_trace_len();
    assert_eq!(
        n, 0,
        "a write to a plain struct was recorded ({n}) - the hook is keying on \
         `is this a field store` rather than `is this a COMPONENT field store`, \
         so it fires on every local in the program"
    );
}

/// EVERY WAY A COMPONENT CAN BE WRITTEN SHOWS UP, not just the scalar field
/// store.
///
/// The trace started with only `ExprKind::Field` on a scalar, and each missing
/// path cost the same way: a fold over traced writes reported two runs as
/// AGREEING about a region it had never inspected. Aggregate fields returned
/// early through `copy_agg`, array elements went through the index arm, and
/// spawn/attach are written by the runtime with no assignment at all.
///
/// Counting by FIELD id rather than asserting a total, because how many times
/// each runs is a fact about pacing - the same reason this file does not assert
/// the record count.
const WRITES_EVERY_SHAPE: &str = r#"
component Bag { n: i64, xs: [i64; 3], h: Held<f64> }

system touch() stage(FixedUpdate) {
    for g in query<&mut Bag> {
        g.n = 5
        g.xs = [7, 8, 9]
        g.xs[1] = 4
        g.h.set(2.5)
    }
}

fn main() {
    trace_begin()
    let e = spawn(Bag { n: 1, xs: [0, 0, 0], h: held(0.0) })
    run_systems()
    trace_end()
    println("records=" + str(trace_len()))
}
"#;

#[test]
fn every_component_write_path_is_recorded() {
    run(WRITES_EVERY_SHAPE, true).expect("compiles with the trace");
    let n = aurora_runtime::aurora_trace_len();
    assert!(n > 0, "nothing was recorded at all");

    // comp_id of each name, derived here rather than asked of the compiler.
    const N: i64 = -5808549176572512143; // comp_id("n")
    const XS: i64 = 644372121103751708; // comp_id("xs")
    const XS_ELEM: i64 = -236742082439186584; // comp_id("xs[]")
    const ROW: i64 = -4776338828997371603; // comp_id("<row>")
    const H: i64 = -5808546977549255721; // comp_id("h")

    let mut seen = std::collections::HashSet::new();
    for i in 0..n {
        seen.insert(aurora_runtime::aurora_trace_at(i, 6));
    }
    for (id, what) in [
        (N, "a scalar field (`g.n = 5`)"),
        (
            XS,
            "a whole aggregate field (`g.xs = [..]`) - the `copy_agg` path",
        ),
        (XS_ELEM, "an array element (`g.xs[1] = 4`) - the index path"),
        (
            ROW,
            "spawn/attach - written by the runtime, with no assignment",
        ),
        (
            H,
            "a MAILBOX post (`g.h.set(2.5)`) - the method path. The store is \
             inside `Held::set`, through a `self` pointer where neither the \
             component nor the entity is in scope, so it is recorded at the CALL \
             SITE from the bytes either side of the call. This case is the reason \
             the list above was four entries long while the test was called \
             `every_component_write_path_is_recorded`: `Held` and `Impulse` are \
             the whole frame-to-tick handoff, and every post to one was invisible",
        ),
    ] {
        assert!(
            seen.contains(&id),
            "no record for {what}. That write path emits nothing, so a fold over \
             the trace will report two runs as agreeing about it having never \
             looked - which is the exact failure this trace exists to prevent. \
             Field ids seen: {seen:?}"
        );
    }
}
