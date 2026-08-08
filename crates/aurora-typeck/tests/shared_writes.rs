//! A `&T` must not be written through (E0331).
//!
//! This is the declaration §6.2 race freedom is decided on. Two systems are
//! ordered only when one of them declares a WRITE, so two that both say
//! `query<&T>` are held to be independent and the scheduler may run them at the
//! same time. Nothing checked that a declared read WAS one, so the pair in
//! `two_readers_that_both_write` passed E0202 with no complaint at all - the
//! guarantee was enforced against a promise the compiler never made the code
//! keep.
//!
//! The CONTROL half is the point of the exercise: a pass that refuses every
//! write would satisfy the RED half completely.

use aurora_parser::parse_str;
use aurora_typeck::check_types;

fn errors(src: &str) -> Vec<String> {
    let (module, pdiags) = parse_str(src);
    assert!(
        !pdiags.iter().any(|d| d.is_error()),
        "parse error in test source: {:?}",
        pdiags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    check_types(&module)
        .iter()
        .filter(|d| d.is_error())
        .map(|d| format!("{} {}", d.code.clone().unwrap_or_default(), d.message))
        .collect()
}

fn has(errs: &[String], code: &str) -> bool {
    errs.iter().any(|e| e.starts_with(code))
}

const C: &str = "component Health { hp: i64, arr: [i64; 2] }\n";

// ---------------------------------------------------------------------------
// RED - each of these checked clean before E0331
// ---------------------------------------------------------------------------

#[test]
fn write_through_shared_param() {
    let errs = errors(&format!("{C}fn f(h: &Health) {{ h.hp = 1 }}\n"));
    assert!(has(&errs, "E0331"), "{errs:?}");
}

#[test]
fn write_through_shared_param_compound() {
    let errs = errors(&format!("{C}fn f(h: &Health) {{ h.hp = h.hp + 1 }}\n"));
    assert!(has(&errs, "E0331"), "{errs:?}");
}

/// The index step must be walked through, not just the field step.
#[test]
fn write_through_shared_param_index() {
    let errs = errors(&format!("{C}fn f(h: &Health) {{ h.arr[0] = 5 }}\n"));
    assert!(has(&errs, "E0331"), "{errs:?}");
}

#[test]
fn write_through_shared_query_binding() {
    let errs = errors(&format!(
        "{C}system s() stage(FixedUpdate) {{ for h in query<&Health> {{ h.hp = 1 }} }}\n"
    ));
    assert!(has(&errs, "E0331"), "{errs:?}");
}

/// The whole reason the rule exists. Both systems declare a READ, so E0202 sees
/// no conflict and permits them to run at once; both then write `Health`.
#[test]
fn two_readers_that_both_write() {
    let errs = errors(&format!(
        "{C}system a() stage(FixedUpdate) {{ for h in query<&Health> {{ h.hp = h.hp + 1 }} }}\n\
         system b() stage(FixedUpdate) {{ for h in query<&Health> {{ h.hp = h.hp * 2 }} }}\n"
    ));
    assert!(has(&errs, "E0331"), "{errs:?}");
}

// ---------------------------------------------------------------------------
// RED - the same write, wrapped in a method
//
// Passing the reference to a `&mut T` PARAMETER is already refused by the
// ordinary argument check (`&Health` does not unify with `&mut Health`). The
// method form was the way around all of it.
// ---------------------------------------------------------------------------

const M: &str = "struct Ctr { n: i64 }\n\
                 impl Ctr {\n\
                   fn bump(&mut self) { self.n = self.n + 1 }\n\
                   fn read(&self) -> i64 { self.n }\n\
                 }\n\
                 component Holder { c: Ctr }\n";

#[test]
fn mut_method_on_shared_param() {
    let errs = errors(&format!("{M}fn f(o: &Holder) {{ o.c.bump() }}\n"));
    assert!(has(&errs, "E0331"), "{errs:?}");
}

#[test]
fn mut_method_on_shared_query_binding() {
    let errs = errors(&format!(
        "{M}system s() stage(FixedUpdate) {{ for o in query<&Holder> {{ o.c.bump() }} }}\n"
    ));
    assert!(has(&errs, "E0331"), "{errs:?}");
}

/// Directly on the binding, with no field step - `o.bump()` is the violation by
/// itself, where an assignment needs `o.field = ..`.
#[test]
fn mut_method_directly_on_shared_binding() {
    let errs = errors(
        "struct Ctr { n: i64 }\n\
         impl Ctr { fn bump(&mut self) { self.n = self.n + 1 } }\n\
         fn f(c: &Ctr) { c.bump() }\n",
    );
    assert!(has(&errs, "E0331"), "{errs:?}");
}

// ---------------------------------------------------------------------------
// CONTROL - a checker that refused every write would pass the RED half
// ---------------------------------------------------------------------------

/// A `&self` method reads. Refusing this would make shared references useless.
#[test]
fn shared_method_on_shared_binding_is_fine() {
    let errs = errors(&format!("{M}fn f(o: &Holder) -> i64 {{ o.c.read() }}\n"));
    assert!(!has(&errs, "E0331"), "{errs:?}");
}

#[test]
fn mut_method_on_mut_binding_is_fine() {
    let errs = errors(&format!("{M}fn f(o: &mut Holder) {{ o.c.bump() }}\n"));
    assert!(!has(&errs, "E0331"), "{errs:?}");
}

#[test]
fn mut_method_on_owned_local_is_fine() {
    let errs = errors(&format!(
        "{M}fn f() {{ let mut o = Holder {{ c: Ctr {{ n: 0 }} }}\n o.c.bump() }}\n"
    ));
    assert!(!has(&errs, "E0331"), "{errs:?}");
}

#[test]
fn mut_param_still_writes() {
    let errs = errors(&format!("{C}fn f(h: &mut Health) {{ h.hp = 1 }}\n"));
    assert!(!has(&errs, "E0331"), "{errs:?}");
}

#[test]
fn mut_param_index_still_writes() {
    let errs = errors(&format!("{C}fn f(h: &mut Health) {{ h.arr[0] = 5 }}\n"));
    assert!(!has(&errs, "E0331"), "{errs:?}");
}

#[test]
fn mut_query_binding_still_writes() {
    let errs = errors(&format!(
        "{C}system s() stage(FixedUpdate) {{ for h in query<&mut Health> {{ h.hp = 1 }} }}\n"
    ));
    assert!(!has(&errs, "E0331"), "{errs:?}");
}

/// Reading through a shared reference is the entire point of having one.
#[test]
fn reading_through_shared_is_fine() {
    let errs = errors(&format!(
        "{C}fn f(h: &Health) -> i64 {{ h.hp + h.arr[0] }}\n"
    ));
    assert!(!has(&errs, "E0331"), "{errs:?}");
}

/// An owned local is not a reference, however many fields are written.
#[test]
fn owned_local_still_writes() {
    let errs = errors(&format!(
        "{C}fn f() {{ let mut h = Health {{ hp: 0, arr: [0, 0] }}\n h.hp = 1 }}\n"
    ));
    assert!(!has(&errs, "E0331"), "{errs:?}");
}

/// Rebinding the reference itself borrows nobody's memory. Only a write THROUGH
/// it is refused, and a rule that caught this too would be refusing correct code.
#[test]
fn rebinding_the_reference_is_fine() {
    let errs = errors(&format!(
        "{C}fn f(a: &Health, b: &Health) {{ let mut h = a\n h = b }}\n"
    ));
    assert!(!has(&errs, "E0331"), "{errs:?}");
}
