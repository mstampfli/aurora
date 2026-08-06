//! `run_if(cond)` - a system that only runs when something is true.
//!
//! `SysSched` was `After | Before | Stage`, so ordering could depend on other
//! systems and on nothing else. A pause, a menu, a boss phase that disables a
//! stage - none of it was expressible, and the only way to write it was an `if`
//! at the top of every system body, which is a branch on global state inside a
//! system rather than a property of the schedule.
//!
//! The condition is a zero-argument function returning `bool`. It is READ-ONLY
//! by rule: a condition that wrote components would mutate the world while the
//! scheduler was deciding what to run, and its reads fold into the system's
//! access set so the section 6.2 proof still covers everything the system can
//! touch.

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

const C: &str = "component Tick { n: i64 }\ncomponent Gate { on: i64 }\n";

/// A false condition means the body does not run at all.
#[test]
fn a_system_does_not_run_while_its_condition_is_false() {
    let n = run(&format!(
        "{C}
         fn is_open() -> bool {{
             let mut open = false
             for g in query<&Gate> {{ if g.on == 1 {{ open = true }} }}
             open
         }}
         system count() stage(Update) run_if(is_open) {{
             for t in query<&mut Tick> {{ t.n = t.n + 1 }}
         }}
         fn run() -> i64 {{
             spawn(Tick {{ n: 0 }})
             spawn(Gate {{ on: 0 }})
             run_systems()
             run_systems()
             let mut got = 0
             for t in query<&Tick> {{ got = t.n }}
             got
         }}"
    ));
    assert_eq!(n, 0, "a system ran while its condition was false");
}

/// And a true one means it does.
#[test]
fn a_system_runs_while_its_condition_is_true() {
    let n = run(&format!(
        "{C}
         fn is_open() -> bool {{
             let mut open = false
             for g in query<&Gate> {{ if g.on == 1 {{ open = true }} }}
             open
         }}
         system count() stage(Update) run_if(is_open) {{
             for t in query<&mut Tick> {{ t.n = t.n + 1 }}
         }}
         fn run() -> i64 {{
             spawn(Tick {{ n: 0 }})
             spawn(Gate {{ on: 1 }})
             run_systems()
             run_systems()
             let mut got = 0
             for t in query<&Tick> {{ got = t.n }}
             got
         }}"
    ));
    assert_eq!(n, 2, "a system did not run while its condition was true");
}

/// The condition is re-evaluated EVERY dispatch, not once. A pause that can only
/// be entered and never left is not a pause.
#[test]
fn the_condition_is_reevaluated_every_time() {
    let n = run(&format!(
        "{C}
         fn is_open() -> bool {{
             let mut open = false
             for g in query<&Gate> {{ if g.on == 1 {{ open = true }} }}
             open
         }}
         system count() stage(Update) run_if(is_open) {{
             for t in query<&mut Tick> {{ t.n = t.n + 1 }}
         }}
         fn set_gate(v: i64) {{
             for g in query<&mut Gate> {{ g.on = v }}
         }}
         fn run() -> i64 {{
             spawn(Tick {{ n: 0 }})
             spawn(Gate {{ on: 1 }})
             run_systems()
             set_gate(0)
             run_systems()
             run_systems()
             set_gate(1)
             run_systems()
             let mut got = 0
             for t in query<&Tick> {{ got = t.n }}
             got
         }}"
    ));
    assert_eq!(n, 2, "the condition was not re-read between dispatches");
}

/// A system with no condition is unaffected.
#[test]
fn a_system_without_a_condition_always_runs() {
    let n = run(&format!(
        "{C}
         system count() stage(Update) {{
             for t in query<&mut Tick> {{ t.n = t.n + 1 }}
         }}
         fn run() -> i64 {{
             spawn(Tick {{ n: 0 }})
             run_systems()
             run_systems()
             let mut got = 0
             for t in query<&Tick> {{ got = t.n }}
             got
         }}"
    ));
    assert_eq!(n, 2);
}

/// It works on the fixed clock too, where the condition has to be read once per
/// SIMULATION STEP rather than once per frame.
#[test]
fn a_fixed_stage_system_is_gated_per_step() {
    let n = run(&format!(
        "{C}
         fn closed() -> bool {{ false }}
         system count() stage(FixedUpdate) run_if(closed) {{
             for t in query<&mut Tick> {{ t.n = t.n + 1 }}
         }}
         fn run() -> i64 {{
             spawn(Tick {{ n: 0 }})
             let mut f = 0
             while f < 10 {{ run_systems()
                 f = f + 1 }}
             let mut got = 0
             for t in query<&Tick> {{ got = t.n }}
             got
         }}"
    ));
    assert_eq!(
        n, 0,
        "a fixed-stage system ran while its condition was false"
    );
}
