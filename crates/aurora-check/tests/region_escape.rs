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

/// A named arena ranks where its PARENT sits, so a value in an arena under
/// `#frame` may not be stored in a `#perm` allocation either. Without the arena
/// table the checker has no lifetime for the name at all.
#[test]
fn a_value_in_a_frame_arena_may_not_be_stored_in_a_perm_one() {
    let e = errors(&format!(
        "arena scratch : #frame
         {S}
         fn run() {{
             let bad = #perm Outer {{ inner: #scratch 5 }}
         }}"
    ));
    assert!(
        e.iter().any(|m| m.starts_with("E0410")),
        "an arena under #frame was accepted inside a #perm allocation: {e:?}"
    );
}

/// And one under `#perm` may be stored anywhere, because it outlives everything.
#[test]
fn a_value_in_a_perm_arena_may_be_stored_anywhere() {
    let e = errors(&format!(
        "arena forever : #perm
         {S}
         fn run() {{
             let ok = #frame Outer {{ inner: #forever 5 }}
         }}"
    ));
    assert!(e.is_empty(), "an arena under #perm was refused: {e:?}");
}

/// A lexical arena is ranked the same way - it is a mark on its parent, so its
/// values live exactly as long as that parent's.
#[test]
fn a_lexical_arenas_values_rank_at_its_parent() {
    let e = errors(&format!(
        "{S}
         fn run() {{
             arena tmp {{
                 let bad = #perm Outer {{ inner: #tmp 5 }}
             }}
         }}"
    ));
    assert!(
        e.iter().any(|m| m.starts_with("E0410")),
        "a lexical arena's value was accepted in a #perm allocation: {e:?}"
    );
}

/// A violation INSIDE an arena block is caught exactly as one outside it is.
///
/// It was not. `RegionChk::expr` had no arm for `ExprKind::Arena`, so the whole
/// body of an `arena tmp { .. }` was invisible to region checking - and that
/// block is precisely where region code lives, which made the hole worse than
/// having no arena syntax at all. Measured:
///
/// ```text
/// outside an arena block:  E0410 #frame value stored inside a longer-lived #perm allocation
/// inside  an arena block:  []
/// ```
///
/// The control half matters as much as the claim: if the violation stopped being
/// an error for some unrelated reason, an "inside" test alone would pass by not
/// looking.
#[test]
fn a_violation_inside_an_arena_block_is_caught_like_any_other() {
    let src = |wrap: bool| {
        let body = "let bad = #perm Outer { inner: #frame 5 }";
        if wrap {
            format!("{S}\nfn run() {{ arena tmp {{ {body} }} }}")
        } else {
            format!("{S}\nfn run() {{ {body} }}")
        }
    };
    let outside = errors(&src(false));
    assert!(
        outside.iter().any(|m| m.starts_with("E0410")),
        "control: the violation is not caught even outside an arena: {outside:?}"
    );
    let inside = errors(&src(true));
    assert!(
        inside.iter().any(|m| m.starts_with("E0410")),
        "the same violation inside an arena block was invisible: {inside:?}"
    );
}

/// The region of a value produced BY an arena block is the arena's, so storing
/// that block's result in a longer-lived place is refused too.
///
/// `region_of` and `fixed_region_of` look through parentheses and block tails to
/// find where a value was allocated; without an arena arm an arena block's tail
/// had no known region at all, so nothing could be said about it.
#[test]
fn the_region_of_an_arena_blocks_result_is_known() {
    let e = errors(&format!(
        "{S}
         fn run() {{
             let bad = #perm Outer {{ inner: {{ #frame 5 }} }}
         }}"
    ));
    assert!(
        e.iter().any(|m| m.starts_with("E0410")),
        "control: a block tail's region is not tracked at all: {e:?}"
    );
}
