//! A system running in a parallel layer can still see the runtime.
//!
//! Systems in one layer run on worker threads. Those threads route the ECS
//! WORLD through `PAR_WORLD`, so components work - and nothing else does,
//! because every other subsystem the runtime owns lives in its own
//! `thread_local!` and a freshly spawned worker's copy is empty.
//!
//! So a system that pathfinds gets "no route" from a grid the main thread built
//! and filled. A system that raycasts gets "nothing there" from a world full of
//! colliders. Not an error, not a crash: the answer a caller gets when the thing
//! genuinely is not there, which is the worst possible failure mode because
//! every caller already handles it.
//!
//! Found from a game, four iterations after the feature was written. Creatures
//! were given navigation and never used it once: `nav_next` called from ordinary
//! code returned a correct route round an obstacle, and the identical call
//! inside a system returned the fallback, in the same run, microseconds apart.
//! The fights all passed, because none of them was fought along a line with
//! anything on it.
//!
//! The tests need TWO systems in the layer. One runs inline on the owning
//! thread - `aurora_run_parallel` says so in as many words - so a single-system
//! layer sees the runtime perfectly and proves nothing.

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

/// Same, but with the WRITE TRACE switched on.
fn run_traced(src: &str) -> i64 {
    let src = src.to_string();
    std::thread::spawn(move || {
        let (module, diags) = parse_str(&src);
        assert!(
            !diags.iter().any(|d| d.is_error()),
            "source failed to parse: {:?}",
            diags.iter().map(|d| &d.message).collect::<Vec<_>>()
        );
        let opts = aurora_codegen::BuildOpts {
            trace: true,
            ..aurora_codegen::BuildOpts::release()
        };
        let jit = aurora_codegen::build_with(&module, &opts).expect("must compile natively");
        jit.call_i64("run", &[]).expect("run")
    })
    .join()
    .expect("worker panicked")
}

/// A write made by a system in a PARALLEL layer reaches the write trace.
///
/// The trace's state was the one routed subsystem that was not routed, so
/// `trace_begin()` armed recording on the main thread and a system on a worker
/// read its own `on: false` and threw the record away. `trace_len()` then
/// answered truthfully about a buffer nothing had written, which reads exactly
/// like "that system performed no writes".
///
/// Measured on poly-souls before the fix: 7682 of 8487 component writes
/// discarded - every one made by a concurrently scheduled system, including all
/// 1329 to `sim::Body`, whose motion the sweep was trying to explain.
///
/// TWO systems, because a single-system layer runs inline on the owning thread
/// and would pass while routed to nothing.
#[test]
fn a_system_in_a_parallel_layer_reaches_the_write_trace() {
    let n = run_traced(
        "
         component Ask { v: i64 }
         component Other { v: i64 }

         system writer() stage(Update) {
             for a in query<&mut Ask> { a.v = 7 }
         }
         system alongside() stage(Update) {
             for o in query<&mut Other> { o.v = 1 }
         }

         fn run() -> i64 {
             spawn(Ask { v: 0 })
             spawn(Other { v: 0 })
             trace_begin()
             run_systems()
             trace_end()
             trace_len()
         }",
    );
    assert_eq!(
        n, 2,
        "two systems each wrote one component and the trace holds {n} records: \
         a worker thread is recording into a buffer of its own"
    );
}

/// A grid built on the main thread is the same grid a system searches.
///
/// Four open cells in a row: a search across them is a path of four. A worker
/// with its own empty `NAV` answers -1, which is the same -1 a caller gets for
/// "there is no way through" - so the creature that asked shrugs and walks
/// straight at the wall.
#[test]
fn a_system_pathfinds_on_the_grid_the_program_built() {
    let n = run("
         component Ask { v: i64 }
         component Other { v: i64 }

         system search() stage(Update) {
             for a in query<&mut Ask> { a.v = nav_find(0, 0, 3, 0) }
         }
         system alongside() stage(Update) {
             for o in query<&mut Other> { o.v = 1 }
         }

         fn run() -> i64 {
             nav_init(4, 1)
             spawn(Ask { v: 0 })
             spawn(Other { v: 0 })
             run_systems()
             let mut r = 0
             for a in query<&Ask> { r = a.v }
             r
         }");
    assert_eq!(
        n, 4,
        "a system searching a four-cell grid got {n}: the worker thread has its own empty NAV"
    );
}

/// The same, for the physics world: a collider the program added is a collider
/// a system can see.
///
/// Overlap rather than a raycast, because it answers with a body handle and a
/// missing world answers -1 just the same.
#[test]
fn a_system_queries_the_physics_world_the_program_built() {
    let n = run("
         component Ask { v: i64 }
         component Other { v: i64 }

         system probe() stage(Update) {
             for a in query<&mut Ask> {
                 a.v = phys3d_overlap_sphere(0.0, 0.0, 0.0, 1.0)
             }
         }
         system alongside() stage(Update) {
             for o in query<&mut Other> { o.v = 1 }
         }

         fn run() -> i64 {
             phys3d_init(0.0, 0.0, 0.0)
             let b = phys3d_add_box(0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0)
             phys3d_step(0.016)
             spawn(Ask { v: 0 - 2 })
             spawn(Other { v: 0 })
             run_systems()
             let mut r = 0
             for a in query<&Ask> { r = a.v }
             // The handle it should have found, or the -1 of an empty world.
             if r == b { return 1 }
             r
         }");
    assert_eq!(
        n, 1,
        "a system probing for a box it can see got {n}: the worker thread has its own empty PHYS3"
    );
}

/// The 2D physics world, which has the same shape and the same hole.
#[test]
fn a_system_queries_the_2d_physics_world() {
    let n = run("
         component Ask { v: i64 }
         component Other { v: i64 }

         system probe() stage(Update) {
             for a in query<&mut Ask> { a.v = phys_raycast(0.0, 5.0, 0.0, 0.0 - 1.0, 20.0) as i64 }
         }
         system alongside() stage(Update) {
             for o in query<&mut Other> { o.v = 1 }
         }

         fn run() -> i64 {
             phys_init(0.0, 0.0)
             phys_add(0.0, 0.0, 2.0, 0.5, 0)
             phys_step(0.016)
             spawn(Ask { v: 0 - 2 })
             spawn(Other { v: 0 })
             run_systems()
             let mut r = 0
             for a in query<&Ask> { r = a.v }
             r
         }");
    assert!(
        n >= 0,
        "a system raycasting at a floor it can see got {n}: the worker has its own empty PHYS"
    );
}

/// The voxel grid.
#[test]
fn a_system_searches_the_voxel_grid() {
    let n = run("
         component Ask { v: i64 }
         component Other { v: i64 }

         system search() stage(Update) {
             for a in query<&mut Ask> { a.v = nav3d_find(0, 0, 0, 3, 0, 0) }
         }
         system alongside() stage(Update) {
             for o in query<&mut Other> { o.v = 1 }
         }

         fn run() -> i64 {
             nav3d_init(4, 1, 1)
             spawn(Ask { v: 0 })
             spawn(Other { v: 0 })
             run_systems()
             let mut r = 0
             for a in query<&Ask> { r = a.v }
             r
         }");
    assert_eq!(n, 4, "a system searching a four-cell voxel grid got {n}");
}

/// The random stream, where the failure is worse than an empty world.
///
/// A worker does not get an empty RNG - it gets a fresh one seeded identically.
/// So every worker draws the SAME numbers and the owner's stream never advances,
/// which for a runtime whose peers replay each other's rules is silent
/// divergence rather than a missing answer.
///
/// Written wrong the first time, and the wrongness is worth keeping: it asserted
/// that the system's draw DIFFERED from one this thread had taken, which is true
/// whether the worker continues the stream or restarts it. The test passed
/// without the routing it existed to check. A comparison has to name the number
/// it expects, not merely rule one out.
#[test]
fn a_system_draws_from_the_program_s_random_stream() {
    let n = run("
         component Ask { v: i64 }
         component Other { v: i64 }

         system draw() stage(Update) {
             for a in query<&mut Ask> { a.v = rand_int(0, 1000000) }
         }
         system alongside() stage(Update) {
             for o in query<&mut Other> { o.v = 1 }
         }

         fn run() -> i64 {
             // What the sixth draw of this seed is.
             srand(4242)
             let mut i = 0
             while i < 5 { rand_int(0, 1000000); i = i + 1 }
             let sixth = rand_int(0, 1000000)

             // Wind the same seed to just before it, and let a SYSTEM take it.
             srand(4242)
             i = 0
             while i < 5 { rand_int(0, 1000000); i = i + 1 }
             spawn(Ask { v: 0 - 1 })
             spawn(Other { v: 0 })
             run_systems()
             let mut got = 0
             for a in query<&Ask> { got = a.v }
             if got == sixth { return 1 }
             // Not the sixth: the worker restarted the sequence from its own
             // fresh seed and gave the first.
             0
         }");
    assert_eq!(
        n, 1,
        "a system's draw was not the next number in the program's stream: the worker has its own"
    );
}

/// The pinned timestep, where the wrong answer is a plausible one.
///
/// A worker with its own clock sees no fixed step, so `frame_dt` falls through
/// to the wall clock and returns 1/60 - a perfectly reasonable number, on a run
/// the program pinned to something else precisely so it would be reproducible.
/// Determinism under a fixed step is what the replay tape and the netcode are
/// both built on.
#[test]
fn a_system_reads_the_timestep_the_program_pinned() {
    let n = run("
         component Ask { v: i64 }
         component Other { v: i64 }

         system tick() stage(Update) {
             // A step nothing would arrive at by accident: 1/8 of a second,
             // scaled up so an integer carries it.
             for a in query<&mut Ask> { a.v = (frame_dt() * 1000000.0) as i64 }
         }
         system alongside() stage(Update) {
             for o in query<&mut Other> { o.v = 1 }
         }

         fn run() -> i64 {
             set_fixed_dt(0.125)
             spawn(Ask { v: 0 })
             spawn(Other { v: 0 })
             run_systems()
             let mut r = 0
             for a in query<&Ask> { r = a.v }
             r
         }");
    assert_eq!(
        n, 125000,
        "a system under a pinned 0.125s step saw {n}/1000000s: the worker has its own clock"
    );
}

/// The tick count, which is a thing a system may reasonably ask.
///
/// Its state was NOT routed while the ABI table called it shared - and a shared
/// builtin whose state is not routed is exactly the silent bug the column exists
/// to prevent. Either it is routed or it is owner-only; it may not be neither.
///
/// Fixed-stage systems, so the clock is the one `run_systems` is driving. A
/// worker with its own reads zero for ever, however long the program has run.
#[test]
fn a_system_reads_the_clock_the_program_is_running_on() {
    let n = run("
         component Ask { v: i64 }
         component Other { v: i64 }

         system look() stage(FixedUpdate) {
             for a in query<&mut Ask> { a.v = tick_count() }
         }
         system alongside() stage(FixedUpdate) {
             for o in query<&mut Other> { o.v = 1 }
         }

         fn run() -> i64 {
             set_fixed_dt(0.01)
             set_tick_rate(100.0)
             spawn(Ask { v: 0 - 1 })
             spawn(Other { v: 0 })
             let mut i = 0
             while i < 8 { run_systems(); i = i + 1 }
             let mut got = 0
             for a in query<&Ask> { got = a.v }
             got
         }");
    assert!(
        n > 0,
        "a system read tick {n} after the program had run several: the worker has its own clock"
    );
}

/// And a layer of ONE still works, which is what made this invisible: every
/// hand-written test of a runtime call from a system had a single system in it.
#[test]
fn a_lone_system_sees_the_runtime_too() {
    let n = run("
         component Ask { v: i64 }

         system search() stage(Update) {
             for a in query<&mut Ask> { a.v = nav_find(0, 0, 3, 0) }
         }

         fn run() -> i64 {
             nav_init(4, 1)
             spawn(Ask { v: 0 })
             run_systems()
             let mut r = 0
             for a in query<&Ask> { r = a.v }
             r
         }");
    assert_eq!(n, 4, "a lone system runs inline and must see everything");
}
