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
    // Fields: 0 tick, 1 system, 2 component, 3 entity, 4 before, 5 after.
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
