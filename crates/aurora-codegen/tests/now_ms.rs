//! An Aurora program can time itself.
//!
//! It could not. Every measurement in the memory-safety audit had to be taken
//! from the shell around a whole process, with a control program subtracted to
//! remove startup - fine for a benchmark, useless for a game that wants to know
//! how long its own frame took.

use aurora_parser::parse_str;

fn run_f64(src: &str) -> f64 {
    let src = src.to_string();
    std::thread::spawn(move || {
        let (module, diags) = parse_str(&src);
        assert!(
            !diags.iter().any(|d| d.is_error()),
            "source failed to parse: {:?}",
            diags.iter().map(|d| &d.message).collect::<Vec<_>>()
        );
        let jit = aurora_codegen::build(&module).expect("must compile natively");
        jit.call_f64("run", &[]).expect("run")
    })
    .join()
    .expect("worker panicked")
}

/// Time passes, and the program can see that it did.
///
/// The work between the two readings is a loop the optimiser cannot remove,
/// because the answer depends on it - a benchmark that measures nothing is the
/// failure this whole builtin exists to make impossible.
#[test]
fn time_advances_between_two_readings() {
    let d = run_f64(
        "fn run() -> f64 {
             let t0 = now_ms()
             let mut acc = 0
             let mut i = 0
             while i < 4000000 { acc = acc + i
                 i = i + 1 }
             let t1 = now_ms()
             if acc == 0 { return -1.0 }
             t1 - t0
         }",
    );
    assert!(
        d > 0.0,
        "no time passed across four million iterations: {d}"
    );
    assert!(d < 60_000.0, "implausible duration: {d}");
}

/// MONOTONIC. Two readings with nothing between them may be equal, but the
/// second may never be smaller - a duration that can come out negative is a
/// stopwatch nobody can use.
#[test]
fn time_never_runs_backwards() {
    let worst = run_f64(
        "fn run() -> f64 {
             let mut worst = 0.0
             let mut last = now_ms()
             let mut i = 0
             while i < 20000 {
                 let t = now_ms()
                 let d = t - last
                 if d < worst { worst = d }
                 last = t
                 i = i + 1
             }
             worst
         }",
    );
    assert_eq!(
        worst, 0.0,
        "a later reading was smaller than an earlier one"
    );
}

/// It measures from a fixed origin, so a reading is a small number of
/// milliseconds into the run rather than a Unix timestamp.
#[test]
fn the_origin_is_the_start_of_the_program_not_the_epoch() {
    let t = run_f64("fn run() -> f64 { now_ms() }");
    assert!(
        (0.0..60_000.0).contains(&t),
        "reading is not milliseconds since program start: {t}"
    );
}
