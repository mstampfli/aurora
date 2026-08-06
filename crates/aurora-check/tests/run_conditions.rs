//! What `run_if` refuses.
//!
//! The behavioural half of this feature lives in
//! `aurora-codegen/tests/run_conditions.rs`; these are the rules the checker
//! enforces, and they live here because only this crate can see the checker.

use aurora_parser::parse_str;

fn errors(src: &str) -> Vec<String> {
    let (module, diags) = parse_str(src);
    assert!(
        !diags.iter().any(|d| d.is_error()),
        "source failed to parse: {:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    aurora_check::check(&module)
        .iter()
        .filter(|d| d.is_error())
        .map(|d| format!("{} {}", d.code.clone().unwrap_or_default(), d.message))
        .collect()
}

const C: &str = "component Tick { n: i64 }\ncomponent Gate { on: i64 }\n";

/// A condition that WRITES would mutate the world while the scheduler is
/// deciding what to run.
#[test]
fn a_condition_that_writes_components_is_refused() {
    let e = errors(&format!(
        "{C}
         fn bad() -> bool {{
             for g in query<&mut Gate> {{ g.on = 1 }}
             true
         }}
         system s() stage(Update) run_if(bad) {{
             for t in query<&mut Tick> {{ t.n = t.n + 1 }}
         }}"
    ));
    assert!(
        e.iter().any(|m| m.starts_with("E0317")),
        "a writing condition was accepted: {e:?}"
    );
}

/// A condition that names nothing is a typo, and silently never running is the
/// worst possible way to find that out.
#[test]
fn a_condition_that_does_not_exist_is_refused() {
    let e = errors(&format!(
        "{C}
         system s() stage(Update) run_if(no_such_thing) {{
             for t in query<&mut Tick> {{ t.n = t.n + 1 }}
         }}"
    ));
    assert!(!e.is_empty(), "an unresolvable condition was accepted");
}

/// It has to answer a question, not compute a number.
#[test]
fn a_condition_that_is_not_a_predicate_is_refused() {
    let e = errors(&format!(
        "{C}
         fn how_many() -> i64 {{ 3 }}
         system s() stage(Update) run_if(how_many) {{
             for t in query<&mut Tick> {{ t.n = t.n + 1 }}
         }}"
    ));
    assert!(
        e.iter().any(|m| m.starts_with("E0317")),
        "a non-bool condition was accepted: {e:?}"
    );
}

/// And it must take no arguments - there is nothing to pass it.
#[test]
fn a_condition_that_takes_arguments_is_refused() {
    let e = errors(&format!(
        "{C}
         fn with_arg(n: i64) -> bool {{ n > 0 }}
         system s() stage(Update) run_if(with_arg) {{
             for t in query<&mut Tick> {{ t.n = t.n + 1 }}
         }}"
    ));
    assert!(
        e.iter().any(|m| m.starts_with("E0317")),
        "a condition taking arguments was accepted: {e:?}"
    );
}

/// The condition's READS are part of the system's access set. Two systems that
/// look independent by their bodies, but whose conditions read what the other
/// writes, must not be declared unordered.
#[test]
fn a_conditions_reads_count_as_the_systems_reads() {
    let e = errors(&format!(
        "{C}
         fn gate_open() -> bool {{
             let mut open = false
             for g in query<&Gate> {{ if g.on == 1 {{ open = true }} }}
             open
         }}
         system reader() stage(Update) run_if(gate_open) {{
             for t in query<&mut Tick> {{ t.n = t.n + 1 }}
         }}
         system writer() stage(Update) {{
             for g in query<&mut Gate> {{ g.on = 0 }}
         }}"
    ));
    assert!(
        e.iter().any(|m| m.contains("Gate")),
        "a condition's reads were invisible to the schedule proof: {e:?}"
    );
}
