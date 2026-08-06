//! The escape rule: a shorter-lived value may not be stored in a longer-lived
//! place.
//!
//! This is what makes an O(1) bulk reset safe. `region_reset(#frame)` gives the
//! whole frame arena back at once, so anything reachable afterwards that points
//! into it is a dangling read - and the only thing standing between the program
//! and that is the compiler refusing the nesting in the first place.
//!
//! `'perm ⊐ 'level ⊐ 'frame`: a `#frame` value inside a `#perm` allocation is
//! the clear violation, because the `#perm` data outlives the frame.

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

const S: &str = "struct Holder { v: i64 }\nstruct Outer { inner: i64 }\n";

/// The clear violation: frame data nested inside a perm allocation.
#[test]
fn a_frame_value_may_not_be_stored_in_a_perm_one() {
    let e = errors(&format!(
        "{S}
         fn run() {{
             let bad = #perm Outer {{ inner: #frame 5 }}
         }}"
    ));
    assert!(
        e.iter().any(|m| m.starts_with("E0410")),
        "a frame value was accepted inside a perm allocation: {e:?}"
    );
}

/// And inside a level allocation, which also outlives the frame.
#[test]
fn a_frame_value_may_not_be_stored_in_a_level_one() {
    let e = errors(&format!(
        "{S}
         fn run() {{
             let bad = #level Outer {{ inner: #frame 5 }}
         }}"
    ));
    assert!(
        e.iter().any(|m| m.starts_with("E0410")),
        "a frame value was accepted inside a level allocation: {e:?}"
    );
}

/// The other direction is fine: longer-lived data inside shorter-lived storage
/// cannot dangle, because the inner value outlives the outer one.
#[test]
fn a_perm_value_inside_a_frame_one_is_allowed() {
    let e = errors(&format!(
        "{S}
         fn run() {{
             let ok = #frame Outer {{ inner: #perm 5 }}
         }}"
    ));
    assert!(
        e.is_empty(),
        "storing long-lived data in short-lived storage was refused: {e:?}"
    );
}

/// Same region on both sides is fine.
#[test]
fn the_same_region_on_both_sides_is_allowed() {
    let e = errors(&format!(
        "{S}
         fn run() {{
             let ok = #frame Outer {{ inner: #frame 5 }}
         }}"
    ));
    assert!(e.is_empty(), "same-region nesting was refused: {e:?}");
}

/// Region-free code is never affected - the overwhelming majority of a game.
#[test]
fn code_without_regions_is_untouched() {
    let e = errors(&format!(
        "{S}
         fn run() {{
             let a = Outer {{ inner: 5 }}
             let b = Holder {{ v: a.inner }}
         }}"
    ));
    assert!(e.is_empty(), "region-free code was flagged: {e:?}");
}
