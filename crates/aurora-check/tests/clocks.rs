//! WHICH CLOCK A FUNCTION RUNS ON (`clocks`, E0205-E0208).
//!
//! Every RED case here is paired with a CONTROL that differs in one property,
//! because a rule that fires is worth nothing until something very close to it
//! is shown NOT to fire. The first version of this pass answered "clean" for a
//! game with several real findings, and a test that only checked the error case
//! would have agreed with it.

use aurora_check::check;
use aurora_parser::parse_str;

/// `tick_count` is a builtin in a real program. These fragments are checked
/// WITHOUT the prelude, so it is declared here for the resolver's benefit; the
/// clock check matches the name, which is what a real program presents too.
const CLOCK: &str = "@extern(\"test_tick_count\") fn tick_count() -> i64\n";

/// The parsed fragment, refusing one that does not parse.
///
/// THE CONTROLS IN THIS FILE CANNOT WORK WITHOUT THIS. A control asserts that a
/// report field stays EMPTY, and a fragment that fails to parse yields a partial
/// module whose report is empty too - so the assertion is satisfied either way
/// and the test reports that the rule correctly stayed silent when the rule
/// never saw the program. Measured, before this existed: putting a stray `@`
/// into the fragment in `an_idempotent_frame_only_writer_is_not_reported` left
/// it passing, `test result: ok. 1 passed`.
///
/// This assertion was already here, inside `errors`. The tests that ask
/// `clocks::report` directly needed the module rather than the error list and
/// reached for `parse_str`, which was the shortest way to get one and dropped
/// the diagnostics on the floor.
fn module_of(src: &str) -> aurora_parser::ast::Module {
    let (module, pdiags) = parse_str(src);
    assert!(
        !pdiags.iter().any(|d| d.is_error()),
        "source failed to parse: {:?}",
        pdiags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    module
}

fn errors(src: &str) -> Vec<String> {
    check(&module_of(src))
        .into_iter()
        .filter(|d| d.is_error())
        .map(|d| d.message)
        .collect()
}

/// The one finding, asserting there is exactly one.
fn only(src: &str) -> String {
    let e = errors(src);
    assert_eq!(e.len(), 1, "expected exactly one error, got {e:?}");
    e.into_iter().next().unwrap()
}

// ---------------------------------------------------------------------------
// The inferred rule: reached from both clocks AND touches the world
// ---------------------------------------------------------------------------

#[test]
fn accumulating_writer_reached_from_both_clocks_is_refused() {
    // THE SHAPE THAT CAUSED A REAL DEFECT. `owed_x = owed_x + ox` banked once
    // per FRAME and spent once per TICK made a game's movement frame-rate
    // dependent, and it never touched a clock.
    let e = only(
        "component Body { x: f32 }
         fn owe(d: f32) { for b in query<&mut Body> { b.x = b.x + d } }
         system physics(dt: Time) stage(FixedUpdate) { owe(1.0) }
         fn main() { owe(2.0) }",
    );
    assert!(e.contains("`owe`"), "{e}");
    assert!(e.contains("reached from both clocks"), "{e}");
}

#[test]
fn spawning_from_both_clocks_is_refused() {
    // Spawning is frequency-dependent BY CONSTRUCTION and reads no clock: once
    // per frame instead of once per tick is a different number of entities.
    let e = only(
        "component Spark { x: f32 }
         fn emit() { spawn(Spark { x: 1.0 }) }
         system burn(dt: Time) stage(FixedUpdate) { emit() }
         fn main() { emit() }",
    );
    assert!(e.contains("`emit`"), "{e}");
    assert!(e.contains("spawns or attaches"), "{e}");
}

#[test]
fn the_message_names_the_route_from_each_clock() {
    // "reached from both" is not actionable; the ROUTE is. This is the property
    // that makes an ambiguous finding decidable by a person.
    // ONE copy of the program, asked twice. It used to be written out in full for
    // each call, so editing one copy would have left this asserting a route
    // through one program while claiming exactly one error in another, with both
    // assertions still passing. The other two tests here that need both answers
    // already bound the source to a local; this one now does too.
    let src = "component Body { x: f32 }
         fn owe(d: f32) { for b in query<&mut Body> { b.x = b.x + d } }
         fn steer() { owe(1.0) }
         system physics(dt: Time) stage(FixedUpdate) { owe(1.0) }
         fn main() { steer() }";
    let e = errors(src);
    // Rendered notes are not in `message`, so ask the report directly.
    let module = module_of(src);
    let r = aurora_check::clocks::report(&module);
    let f = r
        .findings
        .iter()
        .find(|f| f.name == "owe")
        .expect("owe should be a finding");
    assert_eq!(f.tick_path, vec!["physics", "owe"], "{:?}", f.tick_path);
    // BREADTH FIRST, so this is the SHORTEST route and not whichever one the
    // walk happened to take first.
    assert_eq!(
        f.frame_path,
        vec!["main", "steer", "owe"],
        "{:?}",
        f.frame_path
    );
    assert_eq!(e.len(), 1, "{e:?}");
}

#[test]
fn a_pure_helper_reached_from_both_clocks_is_fine() {
    // CONTROL, and the one that decides whether the rule survives contact with a
    // real program: refusing every dual-clock function flags 78 in one game, of
    // which ~70 are this. If this test ever goes red the rule has become the
    // thing that gets deleted.
    let e = errors(
        "fn twice(x: i64) -> i64 { x * 2 }
         system physics(dt: Time) stage(FixedUpdate) { let a = twice(1) }
         fn main() { let b = twice(2) }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn a_writer_reached_from_one_clock_only_is_fine() {
    // CONTROL: writing is not the offence. Being reached from BOTH is.
    let e = errors(
        "component Body { x: f32 }
         fn owe(d: f32) { for b in query<&mut Body> { b.x = b.x + d } }
         system physics(dt: Time) stage(FixedUpdate) { owe(1.0) }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn two_frame_systems_are_one_clock() {
    // CONTROL: "two callers" is not the offence either - two systems in the same
    // non-fixed stage share a clock, and nothing about the call differs.
    let e = errors(
        "component Body { x: f32 }
         fn owe(d: f32) { for b in query<&mut Body> { b.x = b.x + d } }
         system a(dt: Time) stage(Update) before(b) { owe(1.0) }
         system b(dt: Time) stage(Update) { owe(2.0) }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

// ---------------------------------------------------------------------------
// The graph follows methods
// ---------------------------------------------------------------------------

#[test]
fn a_method_that_writes_off_both_clocks_is_refused() {
    // The call walker recorded only PATH callees, so a method was outside the
    // call graph entirely: this program checked clean, and so did a `Timer`
    // armed from a frame.
    let e = only(
        "component Body { x: f32 }
         struct Placer { n: i64 }
         impl Placer {
             fn place(self) { for b in query<&mut Body> { b.x = b.x + 1.0 } }
         }
         fn make() -> Placer { Placer { n: 0 } }
         system physics(dt: Time) stage(FixedUpdate) { let p = make(); p.place() }
         fn main() { let p = make(); p.place() }",
    );
    assert!(e.contains("`.place`"), "{e}");
}

#[test]
fn a_clock_read_through_a_method_is_reported_as_the_reason() {
    // The `why` note has to see through a method too: `t.start_for(6)` reads the
    // clock inside the prelude, and the caller shows nothing.
    let module = module_of(&format!(
        "{CLOCK}
         component Body {{ x: f32 }}
         struct Timer {{ at: i64 }}
         impl Timer {{
             fn arm(self) {{ self.at = tick_count() }}
         }}
         fn hit(t: Timer) {{ t.arm(); for b in query<&mut Body> {{ b.x = 1.0 }} }}
         system physics(dt: Time) stage(FixedUpdate) {{ let t = Timer {{ at: 0 }}; hit(t) }}
         fn main() {{ let t = Timer {{ at: 0 }}; hit(t) }}"
    ));
    let r = aurora_check::clocks::report(&module);
    let f = r
        .findings
        .iter()
        .find(|f| f.name == "hit")
        .expect("hit should be a finding");
    let why = f.why.expect("a clock read should be named as the reason");
    assert!(why.contains("reads the clock"), "{why}");
}

// ---------------------------------------------------------------------------
// `@anyclock` - the opt-out
// ---------------------------------------------------------------------------

#[test]
fn anyclock_excuses_a_dual_clock_writer() {
    let e = errors(
        "component Body { x: f32 }
         @anyclock fn place(v: f32) { for b in query<&mut Body> { b.x = v } }
         system physics(dt: Time) stage(FixedUpdate) { place(1.0) }
         fn main() { place(2.0) }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn anyclock_on_a_method_excuses_it_too() {
    // Attributes on associated items were parsed and DISCARDED, so this was
    // unspellable: a method could be flagged and had no way to be marked.
    let e = errors(
        "component Body { x: f32 }
         struct Placer { n: i64 }
         impl Placer {
             @anyclock fn place(self) { for b in query<&mut Body> { b.x = 1.0 } }
         }
         fn make() -> Placer { Placer { n: 0 } }
         system physics(dt: Time) stage(FixedUpdate) { let p = make(); p.place() }
         fn main() { let p = make(); p.place() }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn anyclock_on_a_clock_reader_is_a_contradiction() {
    // The one part of the opt-out that IS checkable. `@anyclock` asserts the
    // clock cannot change what this does; reading the clock is asking which one
    // you are on. An opt-out nobody can check is an opt-out that rots.
    let e = only(&format!(
        "{CLOCK}
         component Body {{ x: f32 }}
         @anyclock fn place() {{ for b in query<&mut Body> {{ b.x = tick_count() as f32 }} }}
         system physics(dt: Time) stage(FixedUpdate) {{ place() }}
         fn main() {{ place() }}"
    ));
    assert!(e.contains("`@anyclock`"), "{e}");
    assert!(e.contains("reads the clock"), "{e}");
}

// ---------------------------------------------------------------------------
// `@tick` / `@frame` - declarations, checked against the call graph
// ---------------------------------------------------------------------------

#[test]
fn a_tick_function_reached_from_a_frame_is_refused_even_when_pure() {
    // THE POINT OF DECLARING. There is nothing in a pure body to give it away,
    // so inference can never catch this one - only the author knows `nav_wx` is
    // meant for the tick.
    let e = only(
        "@tick fn nav_wx(i: i64) -> i64 { i * 2 }
         system physics(dt: Time) stage(FixedUpdate) { let a = nav_wx(1) }
         fn main() { let b = nav_wx(2) }",
    );
    assert!(e.contains("`nav_wx`"), "{e}");
    assert!(e.contains("declared `@tick`"), "{e}");
}

#[test]
fn a_tick_function_reached_only_from_the_tick_is_fine() {
    // CONTROL for the above: the declaration agrees with the call graph.
    let e = errors(
        "@tick fn nav_wx(i: i64) -> i64 { i * 2 }
         system physics(dt: Time) stage(FixedUpdate) { let a = nav_wx(1) }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn a_frame_function_reached_from_the_tick_is_refused() {
    let e = only(
        "@frame fn hud(i: i64) -> i64 { i + 1 }
         system draw(dt: Time) stage(Update) { let a = hud(1) }
         system physics(dt: Time) stage(FixedUpdate) { let b = hud(2) }",
    );
    assert!(e.contains("`hud`"), "{e}");
    assert!(e.contains("declared `@frame`"), "{e}");
}

#[test]
fn a_declaration_is_a_wall_and_reports_once() {
    // Colour stops at the declaration, so the author gets ONE error at the
    // boundary they drew rather than one for every function behind it - `deep`
    // writes off what would otherwise be both clocks.
    let e = errors(
        "component Body { x: f32 }
         fn deep(v: f32) { for b in query<&mut Body> { b.x = b.x + v } }
         @tick fn gate(v: f32) { deep(v) }
         system physics(dt: Time) stage(FixedUpdate) { gate(1.0) }
         fn main() { gate(2.0) }",
    );
    assert_eq!(e.len(), 1, "expected only the boundary error, got {e:?}");
    assert!(e[0].contains("`gate`"), "{:?}", e[0]);
}

#[test]
fn a_clock_attribute_on_a_system_is_refused() {
    // A system's stage already says. Two declarations are one that can disagree.
    let e = only("@tick system physics(dt: Time) stage(FixedUpdate) { let a = 1 }");
    assert!(e.contains("already declares its clock"), "{e}");
}

#[test]
fn two_clock_attributes_at_once_are_refused() {
    let e = only(
        "@tick @frame fn both(i: i64) -> i64 { i }
         system physics(dt: Time) stage(FixedUpdate) { let a = both(1) }",
    );
    assert!(e.contains("ONE clock"), "{e}");
}

// ---------------------------------------------------------------------------
// The third tier: reported, never refused
// ---------------------------------------------------------------------------

#[test]
fn a_dual_clock_clock_reader_that_touches_nothing_is_ambiguous_not_an_error() {
    // Reading the clock from a frame is legitimate - the HUD does it to draw,
    // and the answer differing by when you asked is inherent. Refusing these
    // took a real game from 8 findings to 11 and the extra three were all
    // readers. They belong in `aurorac clocks`, for a person.
    let src = format!(
        "{CLOCK}
         fn age() -> i64 {{ tick_count() }}
         system physics(dt: Time) stage(FixedUpdate) {{ let a = age() }}
         fn main() {{ let b = age() }}"
    );
    let e = errors(&src);
    assert!(e.is_empty(), "must not be an error, got {e:?}");

    let module = module_of(&src);
    let r = aurora_check::clocks::report(&module);
    let f = r
        .findings
        .iter()
        .find(|f| f.name == "age")
        .expect("age should still be REPORTED");
    assert!(
        matches!(f.verdict, aurora_check::clocks::Verdict::Ambiguous(_)),
        "{:?}",
        f.verdict
    );
}

#[test]
fn a_function_no_clock_reaches_is_counted_as_a_blind_spot() {
    // Not an error - a helper nothing calls yet is legitimate - but it is the
    // set the rule cannot see, and a rule's blind spot should be countable
    // rather than invisible.
    let module = module_of(
        "fn orphan(i: i64) -> i64 { i }
         system physics(dt: Time) stage(FixedUpdate) { let a = 1 }",
    );
    let r = aurora_check::clocks::report(&module);
    assert!(
        r.unreached.iter().any(|(n, _)| n == "orphan"),
        "{:?}",
        r.unreached.iter().map(|(n, _)| n).collect::<Vec<_>>()
    );
}

#[test]
fn an_anyclock_that_silences_nothing_is_reported_as_idle() {
    // Debt that has already been paid, or a mark in the wrong place. Not an
    // error: adding a frame caller tomorrow makes it load-bearing again.
    let module = module_of(
        "component Body { x: f32 }
         @anyclock fn place(v: f32) { for b in query<&mut Body> { b.x = v } }
         system physics(dt: Time) stage(FixedUpdate) { place(1.0) }",
    );
    let r = aurora_check::clocks::report(&module);
    assert!(
        r.idle_marks.iter().any(|(n, _)| n == "place"),
        "{:?}",
        r.idle_marks.iter().map(|(n, _)| n).collect::<Vec<_>>()
    );
}

// ---------------------------------------------------------------------------
// `@tick fn main` - a deterministic driver, not a render loop
// ---------------------------------------------------------------------------

#[test]
fn a_tick_main_colours_its_reach_as_the_tick() {
    // A HEADLESS CHECK SCRIPT. It drives the rules directly, which is the one
    // thing a self-check is for, and without this it trips the dual-clock rule
    // for doing its job. `@anyclock` would be a lie - it asserts idempotence,
    // and taking a hit is not idempotent.
    let e = errors(
        "component Foe { hp: f32 }
         fn hurt(d: f32) { for f in query<&mut Foe> { f.hp = f.hp - d } }
         system strike(dt: Time) stage(FixedUpdate) { hurt(1.0) }
         @tick fn main() { hurt(2.0) }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn a_plain_main_driving_the_rules_is_still_refused() {
    // THE CONTROL, and the one that keeps the marker honest: the same program
    // without the declaration is exactly the case the rule exists to find.
    let e = only(
        "component Foe { hp: f32 }
         fn hurt(d: f32) { for f in query<&mut Foe> { f.hp = f.hp - d } }
         system strike(dt: Time) stage(FixedUpdate) { hurt(1.0) }
         fn main() { hurt(2.0) }",
    );
    assert!(e.contains("`hurt`"), "{e}");
}

#[test]
fn a_tick_main_that_reaches_frame_only_code_is_refused() {
    // The declaration is CHECKED, so a real frame loop cannot quietly claim to
    // be a deterministic driver: `frame_dt()` is how long the current frame was,
    // and a driver with no frames has none.
    let e = only(
        "@extern(\"test_frame_dt\") fn frame_dt() -> f64
         @tick fn main() { let a = frame_dt() }",
    );
    assert!(e.contains("frame_dt"), "{e}");
}

// ---------------------------------------------------------------------------
// Frame-only builtins on the tick (E0208) - one caller is enough
// ---------------------------------------------------------------------------

#[test]
fn frame_dt_reached_from_a_fixed_system_is_refused() {
    // THE BUG THIS EXISTS FOR: scaling a simulation by `frame_dt()` made one
    // game's player step frame-sized while the boss it was fighting used the
    // tick's, so the two disagreed about distance at every frame rate but one.
    // No second caller needed - the builtin itself is the evidence.
    let e = only(
        "component Body { x: f32 }
         fn advance() { for b in query<&mut Body> { b.x = b.x + (frame_dt() as f32) } }
         system physics(dt: Time) stage(FixedUpdate) { advance() }",
    );
    assert!(e.contains("frame_dt"), "{e}");
}

#[test]
fn frame_dt_on_the_frame_is_fine() {
    // CONTROL: `frame_dt()` is what frame code is SUPPOSED to use.
    let e = errors(
        "component Body { x: f32 }
         fn advance() { for b in query<&mut Body> { b.x = b.x + (frame_dt() as f32) } }
         fn main() { advance() }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn tick_delta_on_the_tick_is_fine() {
    // CONTROL, and the one that stopped a wrong classification shipping:
    // `tick_delta()` LOOKS tick-only and returns the configured step, the same
    // answer from anywhere. Calling it frame-only would refuse correct code.
    let e = errors(
        "component Body { x: f32 }
         fn advance() { for b in query<&mut Body> { b.x = b.x + (tick_delta() as f32) } }
         system physics(dt: Time) stage(FixedUpdate) { advance() }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

// ---------------------------------------------------------------------------
// Accumulation through a temporary, and effects no write set records
// ---------------------------------------------------------------------------

#[test]
fn accumulating_through_a_local_is_still_accumulating() {
    // `let t = b.x; b.x = t + d` is `b.x = b.x + d` over two statements, and a
    // matcher that only looked for the field on both sides walked past it.
    let src = "component Body { x: f32 }
         fn owe(d: f32) { for b in query<&mut Body> { let t = b.x; b.x = t + d } }
         system physics(dt: Time) stage(FixedUpdate) { owe(1.0) }
         fn main() { owe(2.0) }";
    let e = only(src);
    assert!(e.contains("`owe`"), "{e}");
    let module = module_of(src);
    let r = aurora_check::clocks::report(&module);
    let f = r.findings.iter().find(|f| f.name == "owe").unwrap();
    assert!(
        f.why.is_some_and(|w| w.contains("ACCUMULATES")),
        "{:?}",
        f.why
    );
}

#[test]
fn drawing_from_rand_off_both_clocks_is_refused() {
    // `rand()` advances a SHARED STREAM, so drawing three times per tick instead
    // of once changes every later number - an effect with no component write to
    // show for it, which is the whole set the write filter cannot see.
    let e = only(
        "fn pick() -> f64 { rand() }
         system physics(dt: Time) stage(FixedUpdate) { let a = pick() }
         fn main() { let b = pick() }",
    );
    assert!(e.contains("`pick`"), "{e}");
}

// ---------------------------------------------------------------------------
// The blind spots, reported rather than hidden
// ---------------------------------------------------------------------------

#[test]
fn a_call_through_a_value_is_reported_as_unfollowable() {
    // The graph stops at an indirect call, so every conclusion about the body
    // making one is drawn from an incomplete graph. That is not "clean", and a
    // rule that cannot see must say so.
    let module = module_of(
        "fn run(f: fn() -> i64) -> i64 { f() }
         system physics(dt: Time) stage(FixedUpdate) { let a = 1 }",
    );
    let r = aurora_check::clocks::report(&module);
    assert!(
        r.opaque.iter().any(|(n, c, _)| n == "run" && c == "f"),
        "{:?}",
        r.opaque
    );
}

#[test]
fn an_accumulating_frame_only_writer_of_sim_state_is_reported() {
    // `sim::grapple_tick` decremented `Player.grapple` once per FRAME while
    // driving vertical velocity, so a rope pull lasted twice as long at 30fps as
    // at 60. Only ONE clock reaches it, so the dual-clock rule is blind to it -
    // and that is worse, not better.
    let module = module_of(
        "component Player { grapple: i64 }
         fn tick_pull() { for p in query<&mut Player> { p.grapple = p.grapple - 1 } }
         system rules(dt: Time) stage(FixedUpdate) { for p in query<&mut Player> { p.grapple = 0 } }
         fn main() { tick_pull() }",
    );
    let r = aurora_check::clocks::report(&module);
    assert!(
        r.frame_driven_sim
            .iter()
            .any(|(n, _, _, _)| n == "tick_pull"),
        "{:?}",
        r.frame_driven_sim
            .iter()
            .map(|(n, _, _, _)| n)
            .collect::<Vec<_>>()
    );
}

#[test]
fn an_idempotent_frame_only_writer_is_not_reported() {
    // CONTROL, and the measurement that shaped the rule: 32 frame-only writers
    // of simulation state in one game, of which only the ACCUMULATING ones are
    // defects. `set_intent` writing `Intent` from the frame is the mailbox
    // between the clocks working exactly as designed.
    let module = module_of(
        "component Intent { drive: f32 }
         fn set_drive(v: f32) { for i in query<&mut Intent> { i.drive = v } }
         system rules(dt: Time) stage(FixedUpdate) { for i in query<&mut Intent> { i.drive = 0.0 } }
         fn main() { set_drive(1.0) }",
    );
    let r = aurora_check::clocks::report(&module);
    assert!(
        r.frame_driven_sim.is_empty(),
        "{:?}",
        r.frame_driven_sim
            .iter()
            .map(|(n, _, _, _)| n)
            .collect::<Vec<_>>()
    );
}

// ---------------------------------------------------------------------------
// Every accumulation shape, measured rather than assumed
// ---------------------------------------------------------------------------

/// The names `frame_driven_sim` reports - where `accumulates` is the GATE
/// rather than a note, so a miss here is a defect that goes unreported.
fn driven(src: &str) -> Vec<String> {
    let m = module_of(src);
    aurora_check::clocks::report(&m)
        .frame_driven_sim
        .into_iter()
        .map(|(n, _, _, _)| n)
        .collect()
}

/// A frame-only writer of simulation state, wrapped around one statement.
fn frame_writer(field: &str, body: &str) -> String {
    format!(
        "component B {{ {field} }}
         fn owe(d: i64, i: i64) {{ for b in query<&mut B> {{ {body} }} }}
         system p(dt: Time) stage(FixedUpdate) {{ for b in query<&mut B> {{ b.x = 0 }} }}
         fn main() {{ owe(2, 0) }}"
    )
}

#[test]
fn accumulation_is_caught_in_every_shape_it_is_written_in() {
    // MEASURED, and two of these were caught=false when first run. A rule that
    // only recognises the shape somebody happened to write first is a rule that
    // reports the tidy half of a codebase.
    for (what, field, body) in [
        ("direct", "x: i64", "b.x = b.x + d"),
        // Peeling the index: a tally kept in an array accumulates too.
        (
            "array element",
            "x: i64, xs: [i64; 4]",
            "b.xs[i] = b.xs[i] + d",
        ),
        // Through a temporary, and through a temporary OF a temporary.
        ("one local", "x: i64", "let t = b.x; b.x = t + d"),
        (
            "two locals",
            "x: i64",
            "let t = b.x; let u = t + d; b.x = u",
        ),
        // Compound assignment, and the value laundered through a helper.
        ("compound", "x: i64", "b.x += d"),
        ("via helper", "x: i64", "b.x = b.x + (d * 2)"),
    ] {
        let found = driven(&frame_writer(field, body));
        assert_eq!(found, vec!["owe".to_string()], "MISSED {what}: `{body}`");
    }
}

#[test]
fn an_idempotent_write_is_caught_in_none_of_them() {
    // THE CONTROL for the above, and the one that keeps the rule usable: 32
    // frame-only writers of simulation state in one real game, of which only the
    // accumulating ones are defects. Widening `accumulates` until this goes red
    // has widened it into uselessness.
    for (what, field, body) in [
        ("assign arg", "x: i64", "b.x = d"),
        ("assign const", "x: i64", "b.x = 7"),
        ("array assign", "x: i64, xs: [i64; 4]", "b.xs[i] = d"),
        ("from another field", "x: i64, y: i64", "b.x = b.y"),
    ] {
        let found = driven(&frame_writer(field, body));
        assert!(
            found.is_empty(),
            "FALSE POSITIVE {what}: `{body}` -> {found:?}"
        );
    }
}

#[test]
fn read_modify_write_across_functions_is_reported() {
    // THE SHAPE NOTHING ELSE HERE CAN SEE. `owe` does not name the field and
    // performs no write; `set_x` writes but is a plain setter; `get_x` only
    // reads. Each half looks innocent, and this codebase is written in exactly
    // that style - so the coarse fact is reported instead of nothing.
    let m = module_of(
        "component B { x: i64 }
         fn get_x() -> i64 { let mut v = 0; for b in query<&B> { v = b.x } v }
         fn set_x(v: i64) { for b in query<&mut B> { b.x = v } }
         fn owe(d: i64) { set_x(get_x() + d) }
         system p(dt: Time) stage(FixedUpdate) { set_x(0) }
         fn main() { owe(2) }",
    );
    let r = aurora_check::clocks::report(&m);
    assert!(
        r.rmw.iter().any(|(n, c, _, _)| n == "owe" && c == "B"),
        "{:?}",
        r.rmw.iter().map(|(n, _, _, _)| n).collect::<Vec<_>>()
    );
}

#[test]
fn a_plain_setter_is_not_a_read_modify_write() {
    // THE CONTROL, and the reason the tier is worth having rather than "every
    // frame writer": a setter reads nothing, so it cannot be modifying anything.
    let m = module_of(
        "component B { x: i64 }
         fn set_x(v: i64) { for b in query<&mut B> { b.x = v } }
         fn place(d: i64) { set_x(d) }
         system p(dt: Time) stage(FixedUpdate) { set_x(0) }
         fn main() { place(2) }",
    );
    let r = aurora_check::clocks::report(&m);
    assert!(
        r.rmw.is_empty(),
        "{:?}",
        r.rmw.iter().map(|(n, _, _, _)| n).collect::<Vec<_>>()
    );
}

#[test]
fn a_harness_main_is_not_one_of_the_programs_clocks() {
    // A check that applies a stimulus directly - "take 40 damage, now assert the
    // flask" - is testing a rule in isolation, and it usually drives frames too.
    // That makes it dual-clock by construction while the GAME's path is not.
    // Marking the FUNCTION `@anyclock` would be a lie and would silence it in
    // the game as well, so the declaration goes on the entry point.
    let e = errors(
        "component Foe { hp: f32 }
         fn hurt(d: f32) { for f in query<&mut Foe> { f.hp = f.hp - d } }
         system strike(dt: Time) stage(FixedUpdate) { hurt(1.0) }
         @harness fn main() { hurt(2.0) }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn without_the_declaration_the_same_harness_is_refused() {
    // THE CONTROL. `@harness` is a declaration somebody makes, not a hole the
    // rule has - the identical program without it is exactly the case E0205
    // exists to find.
    let e = only(
        "component Foe { hp: f32 }
         fn hurt(d: f32) { for f in query<&mut Foe> { f.hp = f.hp - d } }
         system strike(dt: Time) stage(FixedUpdate) { hurt(1.0) }
         fn main() { hurt(2.0) }",
    );
    assert!(e.contains("`hurt`"), "{e}");
}
