//! Per-query rules hold wherever the query is written, not only in a system.
//!
//! `check_queries_and_schedule` walked `module.items`, skipped everything that
//! was not a `System`, and only then reached the aliasing check. A query in a
//! plain `fn` was analysed by nothing - and the same walk is what an optional
//! term has to be refused by, so both live on one module-wide pass now.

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

const COMPONENTS: &str = "component Pos { x: i64 }\ncomponent Vel { x: i64 }\n";

/// The defect this pass existed to catch, in the place it was never looked for.
#[test]
fn aliasing_is_refused_in_a_plain_function_too() {
    let e = errors(&format!(
        "{COMPONENTS}
         fn run() {{
             for (a, b) in query<&mut Pos, &Pos> {{ a.x = b.x }}
         }}"
    ));
    assert!(
        e.iter().any(|m| m.contains("Pos")),
        "a query outside a system was not analysed at all: {e:?}"
    );
}

/// And still in a system, where it always was.
#[test]
fn aliasing_is_still_refused_in_a_system() {
    let e = errors(&format!(
        "{COMPONENTS}
         system s() stage(Update) {{
             for (a, b) in query<&mut Pos, &Pos> {{ a.x = b.x }}
         }}"
    ));
    assert!(
        e.iter().any(|m| m.contains("Pos")),
        "the system case regressed: {e:?}"
    );
}

/// Reported ONCE. A helper two systems both call used to be walked once per
/// system, so its one query produced two identical errors.
#[test]
fn a_helper_two_systems_call_reports_its_query_once() {
    let e = errors(&format!(
        "{COMPONENTS}
         fn helper() {{
             for (a, b) in query<&mut Pos, &Pos> {{ a.x = b.x }}
         }}
         system one() stage(Update) {{ helper() }}
         system two() stage(Update) {{ helper() }}"
    ));
    // E0201 only: the two systems also conflict on `Pos` without an ordering,
    // which is a different and entirely correct complaint (E0202).
    let n = e.iter().filter(|m| m.starts_with("E0201")).count();
    assert_eq!(n, 1, "the same query was reported more than once: {e:?}");
}

/// `?&T` compiled to a load from a null column base and segfaulted. Refused now,
/// with the form that says the same thing and works.
#[test]
fn an_optional_term_is_refused_rather_than_compiled() {
    let e = errors(&format!(
        "{COMPONENTS}
         fn run() {{
             for (a, b) in query<&Pos, ?&Vel> {{ a.x = a.x }}
         }}"
    ));
    assert!(
        e.iter().any(|m| m.starts_with("E0316")),
        "an optional term was accepted: {e:?}"
    );
}

/// Including the `?&mut T` spelling.
#[test]
fn an_optional_write_term_is_refused_too() {
    let e = errors(&format!(
        "{COMPONENTS}
         system s() stage(Update) {{
             for (a, b) in query<&Pos, ?&mut Vel> {{ a.x = a.x }}
         }}"
    ));
    assert!(
        e.iter().any(|m| m.starts_with("E0316")),
        "an optional write term was accepted: {e:?}"
    );
}

/// The two-query form the error points at must actually pass, or the advice is
/// worse than none.
#[test]
fn the_two_query_form_the_error_recommends_is_accepted() {
    let e = errors(&format!(
        "{COMPONENTS}
         fn run() {{
             for (a, v) in query<&mut Pos, &Vel> {{ a.x = a.x + v.x }}
             for a in query<&mut Pos, !Vel> {{ a.x = a.x + 1 }}
         }}"
    ));
    assert!(e.is_empty(), "the recommended form does not check: {e:?}");
}
