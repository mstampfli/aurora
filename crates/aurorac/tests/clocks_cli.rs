//! `aurorac clocks` - the report has to be able to FIND something, and to say so.
//!
//! The subcommand had no tests at all. Two of its tiers reported zero on the game
//! it was written for, and a tier that has never been seen to fire is
//! indistinguishable from one that cannot: zero is only evidence once the check
//! has been shown a program it must catch.
//!
//! Both do fire, which is what the first two cases pin. The third is the reason
//! this file exists at all - the report printed a section about the user's own
//! code and then ended with "nothing to report", because `rmw` and the
//! unreached-name list were the only sections that never counted toward the
//! verdict. On the game, that meant hundreds of names printed under a heading
//! calling them dead code, followed by the report calling itself empty. Both
//! halves of that were wrong and both are fixed: the count, and the claim.

mod harness;
use harness::{aurorac, program};

/// A component a FIXED system writes is simulation state; a frame-reached
/// function that counts it down is a quantity measured in frames, so it happens
/// twice as often at 120fps as at 60.
const FRAME_DRIVEN: &str = "component Rope { pull: i64 }\n\
     system tick_rope() stage(FixedUpdate) { for r in query<&mut Rope> { r.pull = 0 } }\n\
     system draw_rope() { bleed() }\n\
     fn bleed() { for r in query<&mut Rope> { r.pull = r.pull - 1 } }\n\
     fn main() { spawn(Rope { pull: 10 })\n run_systems() }";

/// The same shape spread over two queries, so no single statement is an
/// accumulation for the tier above to catch. This is the coarse one, listed for
/// a person rather than decided.
const READ_MODIFY_WRITE: &str = "component Rope { pull: i64 }\n\
     system tick_rope() stage(FixedUpdate) { for r in query<&mut Rope> { r.pull = 0 } }\n\
     system draw_rope() { drift() }\n\
     fn drift() {\n\
       let mut n = 0\n\
       for r in query<&Rope> { n = r.pull }\n\
       for r in query<&mut Rope> { r.pull = n + 1 }\n\
     }\n\
     fn main() { spawn(Rope { pull: 10 })\n run_systems() }";

/// Nothing frame-driven, nothing unreached, nothing to say. The negative control:
/// without it, making every section count would "pass" both cases above by
/// simply never reporting nothing.
const CLEAN: &str = "component Rope { pull: i64 }\n\
     system tick_rope() stage(FixedUpdate) { for r in query<&mut Rope> { r.pull = r.pull - 1 } }\n\
     fn main() { spawn(Rope { pull: 10 })\n run_systems() }";

fn clocks(tag: &str, src: &str) -> String {
    let entry = program(tag, &[("main.aur", src)]);
    let out = aurorac("clocks", &entry);
    let mut s = String::from_utf8_lossy(&out.stdout).into_owned();
    s.push_str(&String::from_utf8_lossy(&out.stderr));
    s
}

#[test]
fn a_frame_driven_write_to_simulation_state_is_reported() {
    let out = clocks("clocks_driven", FRAME_DRIVEN);
    assert!(
        out.contains("FRAME-DRIVEN SIMULATION"),
        "the tier did not fire on a program written to trip it:\n{out}"
    );
    assert!(
        out.contains("bleed") && out.contains("Rope"),
        "the report must name the function and the component:\n{out}"
    );
}

#[test]
fn a_read_modify_write_across_functions_is_reported() {
    let out = clocks("clocks_rmw", READ_MODIFY_WRITE);
    assert!(
        out.contains("READ-MODIFY-WRITE ACROSS FUNCTIONS"),
        "the tier did not fire on a program written to trip it:\n{out}"
    );
    assert!(
        out.contains("drift"),
        "the report must name the function:\n{out}"
    );
}

#[test]
fn a_report_that_found_something_does_not_call_itself_empty() {
    // The bug this file was written for. `rmw` printed its section and left
    // `shown` at zero, so the run ended by announcing it had found nothing.
    let out = clocks("clocks_contradiction", READ_MODIFY_WRITE);
    assert!(
        out.contains("READ-MODIFY-WRITE ACROSS FUNCTIONS"),
        "precondition: the tier must fire for this case to mean anything:\n{out}"
    );
    assert!(
        !out.contains("nothing to report"),
        "the report listed a finding and then said it had nothing to report:\n{out}"
    );
}

/// A name this program does not call. In one file that really is unused - but the
/// pass cannot tell it from a module tree's worth of functions another script
/// uses, because it only ever sees one program.
const UNCALLED: &str = "component Rope { pull: i64 }\n\
     fn used() { for r in query<&mut Rope> { r.pull = r.pull + 1 } }\n\
     fn spare() { for r in query<&mut Rope> { r.pull = 0 } }\n\
     fn main() { spawn(Rope { pull: 0 })\n used() }";

/// The report must not state a verdict it cannot support.
///
/// This list was headed "dead code, or an entry point nothing declares", which
/// its own field doc contradicts in as many words: "not an error ... the set the
/// rule is BLIND to".
///
/// Measured on the game this was written for: `mod` compiles a whole module tree,
/// so a 60-line script importing two modules put 452 names here - among them the
/// function that advances every animation clock, which another script calls on
/// every frame and which that project's gate proves has a caller.
#[test]
fn the_blind_spot_list_is_not_called_dead_code() {
    let out = clocks("clocks_uncalled", UNCALLED);
    assert!(
        out.contains("spare"),
        "precondition: an uncalled name must land in the blind-spot list:\n{out}"
    );
    assert!(
        !out.contains("dead code"),
        "the report stated a verdict it cannot support from one program:\n{out}"
    );
}

#[test]
fn a_clean_program_still_reports_nothing() {
    let out = clocks("clocks_clean", CLEAN);
    assert!(
        !out.contains("FRAME-DRIVEN SIMULATION"),
        "a clean program was reported as frame-driven:\n{out}"
    );
    assert!(
        out.contains("nothing to report"),
        "a clean program must still be able to say so, or the check above passes \
         by never being silent:\n{out}"
    );
}
