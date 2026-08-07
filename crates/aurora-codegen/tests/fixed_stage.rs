//! `stage(FixedUpdate)` systems run on the simulation clock, not the frame.
//!
//! The whole point is that a rule written in ticks means the same thing however
//! long frames take, so these drive `run_systems()` at different frame times and
//! compare the two counts, rather than checking that a system ran at all.

use aurora_parser::parse_str;

/// A fixed system and a frame system counting into separate components, so one
/// program reports both clocks. `dt` is baked in because the JIT entry points
/// used here take only integers.
fn program(dt: &str) -> String {
    format!(
        r#"
component Sim {{ n: i64 }}
component Frame {{ n: i64 }}

system step_sim() stage(FixedUpdate) {{
    for s in query<&mut Sim> {{ s.n += 1 }}
}}

system step_frame() stage(Update) {{
    for f in query<&mut Frame> {{ f.n += 1 }}
}}

// Returns sim_ticks * 1000 + frames, so one call reports both clocks.
fn run(frames: i64) -> i64 {{
    spawn(Sim {{ n: 0 }}, Frame {{ n: 0 }})
    set_tick_rate(60.0)
    set_fixed_dt({dt})
    let mut i = 0
    while i < frames {{ run_systems(); i = i + 1 }}
    let mut sim = 0
    for s in query<&Sim> {{ sim = s.n }}
    let mut fr = 0
    for f in query<&Frame> {{ fr = f.n }}
    sim * 1000 + fr
}}
"#
    )
}

/// Compile and run on a dedicated thread: the simulation clock is per-thread,
/// so each case starts from zero without depending on test ordering.
fn counts(dt: &'static str, frames: i64) -> (i64, i64) {
    std::thread::spawn(move || {
        let src = program(dt);
        let (module, diags) = parse_str(&src);
        assert!(!diags.iter().any(|d| d.is_error()), "parse failed");
        let jit = aurora_codegen::build(&module).expect("must compile natively");
        let packed = jit.call_i64("run", &[frames]).expect("run");
        (packed / 1000, packed % 1000)
    })
    .join()
    .expect("worker panicked")
}

#[test]
fn a_fixed_system_ticks_by_time_and_a_frame_system_by_frame() {
    // Sixty frames of exactly one step each: both clocks agree.
    let (sim, frame) = counts("0.016666666666666666", 60);
    assert_eq!(frame, 60, "the frame system runs once per frame");
    assert_eq!(sim, 60, "one step per frame at the tick rate");
}

#[test]
fn a_slow_frame_runs_the_fixed_schedule_more_than_once() {
    // Ten frames at four steps each. The frame system runs ten times; the
    // simulation still advances forty ticks, which is what keeps a rule written
    // in ticks meaning the same thing on a slower machine.
    let (sim, frame) = counts("0.06666666666666667", 10);
    assert_eq!(frame, 10);
    assert_eq!(sim, 40);
}

#[test]
fn a_fast_frame_does_not_run_the_fixed_schedule_every_time() {
    // Twelve frames at a third of a step: four whole steps come due over the
    // run, so the simulation advances four times while the frame system runs
    // twelve. Sub-step time is banked, not discarded.
    let (sim, frame) = counts("0.005555555555555556", 12);
    assert_eq!(frame, 12);
    assert_eq!(sim, 4);
}

#[test]
fn a_program_with_no_fixed_systems_still_runs_its_frame_schedule() {
    // The fixed dispatch must be inert when nothing declares the stage, rather
    // than costing a call or, worse, swallowing the frame schedule.
    let src = r#"
component Frame { n: i64 }
system step_frame() { for f in query<&mut Frame> { f.n += 1 } }
fn run(frames: i64) -> i64 {
    spawn(Frame { n: 0 })
    let mut i = 0
    while i < frames { run_systems(); i = i + 1 }
    let mut fr = 0
    for f in query<&Frame> { fr = f.n }
    fr
}
"#;
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()), "parse failed");
    let jit = aurora_codegen::build(&module).expect("must compile natively");
    assert_eq!(jit.call_i64("run", &[7]).expect("run"), 7);
}

/// THE CLOCK RUNS IN A PROGRAM THAT HAS NO FIXED SYSTEM.
///
/// `run_systems()` used to emit the `run_fixed` call only when the schedule had
/// at least one `stage(FixedUpdate)` system, which reads as an obvious economy -
/// nothing to run, so do not call. But that host call is also the only thing that
/// advances the fixed clock, so a program without a fixed system had no clock:
/// `tick_count()` answered 0 forever while remaining callable and documented as
/// "fixed ticks simulated since the program started".
///
/// Nothing warned, and every existing test here declares a fixed system, so the
/// whole suite agreed with the bug. It surfaced from the other side - a prelude
/// `Stopwatch`, whose reading is `tick_count()` minus its origin, read 0 in a
/// program that had simply not registered anything to run on the tick.
///
/// The expected value comes from the FRAME COUNT and the pinned dt, not from
/// another clock reading: sixty frames of exactly one step each is sixty ticks.
#[test]
fn the_clock_advances_with_no_fixed_system_at_all() {
    let ticks = std::thread::spawn(|| {
        let src = r#"
component Frame { n: i64 }

system step_frame() stage(Update) {
    for f in query<&mut Frame> { f.n += 1 }
}

fn run(frames: i64) -> i64 {
    spawn(Frame { n: 0 })
    set_tick_rate(60.0)
    set_fixed_dt(0.016666666666666666)
    let mut i = 0
    while i < frames { run_systems(); i = i + 1 }
    tick_count()
}
"#;
        let (module, diags) = parse_str(src);
        assert!(!diags.iter().any(|d| d.is_error()), "parse failed");
        let jit = aurora_codegen::build(&module).expect("must compile natively");
        jit.call_i64("run", &[60]).expect("run")
    })
    .join()
    .expect("worker panicked");

    assert_eq!(
        ticks, 60,
        "sixty frames at a pinned one-step dt advanced the clock {ticks} ticks. A \
         program with no stage(FixedUpdate) system still has time passing in it, \
         and tick_count() is documented as answering about the world rather than \
         about what the schedule happens to contain."
    );
}

/// `tick_count()` INSIDE a fixed system is the tick being simulated, not the one
/// the frame will end on.
///
/// The counter used to advance by the whole frame's worth before any step ran, so
/// every step of a frame observed the same value. Measured at three ticks per
/// frame, six steps read 3, 3, 3, 6, 6, 6.
///
/// That is the entire point of a fixed stage inverted: a rule comparing
/// `tick_count()` against a deadline fired up to a frame's worth of ticks early
/// or late depending on the frame rate, and any ORIGIN captured from it - a
/// stopwatch's zero, a cooldown's start - was quantised to a frame boundary.
///
/// The expected sequence is stated as 1..=6 in Rust, from the frame count and the
/// pinned dt, never by asking the clock what it thinks it did.
#[test]
fn tick_count_advances_once_per_step_not_once_per_frame() {
    let seen = std::thread::spawn(|| {
        // Three ticks per frame, two frames: six steps. The defect is invisible
        // at one tick per frame, which is why nothing here caught it.
        let src = r#"
component Log { n: i64, seen: [i64; 8] }

system record() stage(FixedUpdate) {
    for l in query<&mut Log> {
        l.seen[l.n] = tick_count()
        l.n = l.n + 1
    }
}

fn at(i: i64) -> i64 {
    let mut v = 0 - 1
    for l in query<&Log> { v = l.seen[i] }
    v
}

fn run(frames: i64) -> i64 {
    spawn(Log { n: 0, seen: [0; 8] })
    set_tick_rate(60.0)
    set_fixed_dt(3.0 / 60.0)
    let mut i = 0
    while i < frames { run_systems(); i = i + 1 }
    // Six readings packed one decimal digit each: they are 1..6.
    at(0) * 100000 + at(1) * 10000 + at(2) * 1000 + at(3) * 100 + at(4) * 10 + at(5)
}
"#;
        let (module, diags) = parse_str(src);
        assert!(!diags.iter().any(|d| d.is_error()), "parse failed");
        let jit = aurora_codegen::build(&module).expect("must compile natively");
        jit.call_i64("run", &[2]).expect("run")
    })
    .join()
    .expect("worker panicked");

    let digits: Vec<i64> = format!("{seen:06}")
        .chars()
        .map(|c| i64::from(c.to_digit(10).expect("digit")))
        .collect();
    assert_eq!(
        digits,
        vec![1, 2, 3, 4, 5, 6],
        "six fixed steps observed tick_count() as {digits:?}, not 1..6. A repeated \
         value means the counter advances once per FRAME, so every step of a frame \
         sees the tick the frame will END on - which makes tick_count() \
         frame-quantised in the one place rules must not be."
    );
}
