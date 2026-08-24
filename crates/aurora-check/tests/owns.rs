//! ONE WRITER PER COMPONENT (`owns`, E0209/E0210).
//!
//! Every RED case is paired with a CONTROL that differs in one property. The
//! point of the declaration is that it replaces a judgement nothing could make,
//! so the tests that matter most are the ones the judgement got wrong.

use aurora_check::check;
use aurora_parser::parse_str;

fn errors(src: &str) -> Vec<String> {
    let (module, pdiags) = parse_str(src);
    assert!(
        !pdiags.iter().any(|d| d.is_error()),
        "source failed to parse: {:?}",
        pdiags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    check(&module)
        .into_iter()
        .filter(|d| d.is_error())
        .map(|d| d.message)
        .collect()
}

#[test]
fn the_frame_may_not_write_what_the_simulation_owns() {
    let e = errors(
        "component Body { x: i64 }
         fn shove(d: i64) { for b in query<&mut Body> { b.x = d } }
         system physics(dt: Time) stage(FixedUpdate) owns(Body) {
             for b in query<&mut Body> { b.x = 0 }
         }
         fn main() { shove(2) }",
    );
    assert_eq!(e.len(), 1, "{e:?}");
    assert!(e[0].contains("`shove` writes `Body`"), "{}", e[0]);
    assert!(e[0].contains("`physics` owns"), "{}", e[0]);
}

#[test]
fn the_owners_own_helpers_may_write_it() {
    // CONTROL. Ownership is about the WRITE, and a system that writes through
    // three functions still wrote it - reachability from the owner is what
    // tells its helpers apart from a stranger.
    let e = errors(
        "component Body { x: i64 }
         fn place(d: i64) { for b in query<&mut Body> { b.x = d } }
         system physics(dt: Time) stage(FixedUpdate) owns(Body) { place(1) }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn a_read_modify_write_across_functions_is_refused_without_any_judgement() {
    // THE CASE THE HEURISTIC STRUCTURALLY COULD NOT SEE. `owe` never names the
    // field and performs no write; `set_x` writes but is a plain setter; `get_x`
    // only reads. Idempotence analysis had nothing to bite on. Ownership does
    // not care: `set_x` is not the owner, so the write is refused, and no
    // judgement about what the value MEANS is required.
    let e = errors(
        "component B { x: i64 }
         fn get_x() -> i64 { let mut v = 0; for b in query<&B> { v = b.x } v }
         fn set_x(v: i64) { for b in query<&mut B> { b.x = v } }
         fn owe(d: i64) { set_x(get_x() + d) }
         system rules(dt: Time) stage(FixedUpdate) owns(B) { for b in query<&mut B> { b.x = 0 } }
         fn main() { owe(2) }",
    );
    assert_eq!(e.len(), 1, "{e:?}");
    assert!(e[0].contains("`set_x` writes `B`"), "{}", e[0]);
}

#[test]
fn one_defect_is_reported_once_not_once_per_caller() {
    // The heuristic reported a read-modify-write against every ancestor on the
    // path, because "reads and writes the same component" is true of all of
    // them. Only the function that DIRECTLY writes is named here.
    let e = errors(
        "component B { x: i64 }
         fn deep(d: i64) { for b in query<&mut B> { b.x = d } }
         fn middle(d: i64) { deep(d) }
         fn outer(d: i64) { middle(d) }
         system rules(dt: Time) stage(FixedUpdate) owns(B) { for b in query<&mut B> { b.x = 0 } }
         fn main() { outer(2) }",
    );
    assert_eq!(e.len(), 1, "expected exactly one, got {e:?}");
    assert!(e[0].contains("`deep`"), "{}", e[0]);
}

#[test]
fn another_system_may_not_write_it_either() {
    // Not a frame rule - an OWNERSHIP rule. Â§6.2 would let these two coexist
    // with an ordering declared; `owns` says there is one writer.
    let e = errors(
        "component B { x: i64 }
         system a(dt: Time) stage(FixedUpdate) owns(B) { for b in query<&mut B> { b.x = 0 } }
         system b(dt: Time) stage(FixedUpdate) after(a) { for b in query<&mut B> { b.x = 1 } }",
    );
    assert!(e.iter().any(|m| m.contains("`b` writes `B`")), "{e:?}");
}

#[test]
fn two_owners_are_refused() {
    let e = errors(
        "component B { x: i64 }
         system a(dt: Time) stage(FixedUpdate) owns(B) { for b in query<&mut B> { b.x = 0 } }
         system c(dt: Time) stage(FixedUpdate) owns(B) after(a) { for b in query<&mut B> { b.x = 1 } }",
    );
    assert!(e.iter().any(|m| m.contains("owned by both")), "{e:?}");
}

#[test]
fn a_reader_is_never_refused() {
    // CONTROL: ownership constrains WRITES. Everybody may read.
    let e = errors(
        "component B { x: i64 }
         fn peek() -> i64 { let mut v = 0; for b in query<&B> { v = b.x } v }
         system rules(dt: Time) stage(FixedUpdate) owns(B) { for b in query<&mut B> { b.x = 0 } }
         fn main() { let v = peek() }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn declaring_nothing_changes_nothing() {
    // CONTROL: the rule is opt-in per component. A program with no `owns` is
    // governed by Â§6.2 exactly as before.
    let e = errors(
        "component B { x: i64 }
         fn shove(d: i64) { for b in query<&mut B> { b.x = d } }
         system rules(dt: Time) stage(FixedUpdate) { for b in query<&mut B> { b.x = 0 } }
         fn main() { shove(2) }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn spawning_a_component_is_not_writing_it() {
    // CREATING a row is not mutating one. Requiring the owner to also be the
    // spawner would force every spawn through the system that runs the thing -
    // and "which components is this entity born with" is `A requires B`'s
    // question, not ownership's. Measured on a real game: this is the difference
    // between a 5-item worklist and a 4-item one, and the dropped entry was
    // `spawn_player`, which is correct as written.
    let e = errors(
        "component B { x: i64 }
         fn make() { spawn(B { x: 0 }) }
         system rules(dt: Time) stage(FixedUpdate) owns(B) { for b in query<&mut B> { b.x = 1 } }
         fn main() { make() }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn spawning_does_not_excuse_a_later_write() {
    // THE CONTROL for the exemption: a function may create the row AND still be
    // refused for mutating one, otherwise "spawn it, then write it" would be the
    // way around ownership.
    let e = errors(
        "component B { x: i64 }
         fn make() {
             spawn(B { x: 0 })
             for b in query<&mut B> { b.x = 9 }
         }
         system rules(dt: Time) stage(FixedUpdate) owns(B) { for b in query<&mut B> { b.x = 1 } }
         fn main() { make() }",
    );
    assert!(e.iter().any(|m| m.contains("`make` writes `B`")), "{e:?}");
}

#[test]
fn posting_to_a_held_or_impulse_is_not_writing_the_component() {
    // `Held` and `Impulse` exist to carry a value from the FRAME to the TICK -
    // the prelude's own words: a Held is "true until restated ... never
    // consumed", an Impulse "must reach EXACTLY ONE tick". Writing one from the
    // frame is the supported way to hand the owner an input, not a second writer
    // competing with it.
    //
    // Measured: without this, `owns(Body)` refused `steer_body` (`want_x.set`)
    // and `shove` (`shove_x.add`) in a real game - two false errors out of four,
    // and "fixing" them would have meant deleting the mechanism the prelude
    // provides for exactly this.
    let e = errors(
        "component Body { x: f64, want: Held<f64>, push: Impulse }
         fn steer(v: f64) { for b in query<&mut Body> { b.want.set(v) } }
         fn shove(d: f64) { for b in query<&mut Body> { b.push.add(d) } }
         system move(dt: Time) stage(FixedUpdate) owns(Body) {
             for b in query<&mut Body> { b.x = b.want.get() }
         }
         fn main() { steer(1.0); shove(2.0) }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn a_last_wins_carrier_may_have_only_one_poster() {
    // "POSTING IS NOT WRITING" IS TRUE OF A CARRIER THAT COMPOSES AND FALSE OF
    // ONE THAT OVERWRITES, and this list treated all four alike.
    //
    // `Impulse.add` is `self.v = self.v + d` and survives any number of posters.
    // `Held.set` is `self.v = v` - the second poster silently discards the
    // first, which is the two-writers defect `owns` exists to refuse, spelled
    // with a method call instead of an assignment.
    //
    // Measured in a shipped tree: poly-souls' `GuardWish.up` is a `Once` posted
    // from two sites reachable on one path, the later one dropped the earlier,
    // and a creature's guard recovery changed by a tick. The checker passed it.
    //
    // There is no correct composition to give these: two contradictory
    // statements of a level cannot be merged the way two contributions can. So
    // the author is left three answers - one poster, or it was an `Impulse` all
    // along, or it is owned state - and this refuses the case that is none of
    // them.
    let e = errors(
        "component Body { want: Held<f64> }
         fn steer(v: f64) { for b in query<&mut Body> { b.want.set(v) } }
         fn stop() { for b in query<&mut Body> { b.want.set(0.0) } }
         system move(dt: Time) stage(FixedUpdate) owns(Body) {
             for b in query<&mut Body> { b.want.get() }
         }
         fn main() { steer(1.0); stop() }",
    );
    assert!(
        e.iter().any(|m| m.contains("want")),
        "a Held posted from two functions should be refused, got {e:?}"
    );
}

#[test]
fn one_poster_of_a_last_wins_carrier_is_still_fine() {
    // THE CONTROL THAT KEEPS THE CARRIERS USABLE. A capsule handle stated once
    // when a room loads and read by every tick after has no second writer to
    // compete with, and nothing about it needs an owner.
    let e = errors(
        "component Body { want: Held<f64> }
         fn steer(v: f64) { for b in query<&mut Body> { b.want.set(v) } }
         system move(dt: Time) stage(FixedUpdate) owns(Body) {
             for b in query<&mut Body> { b.want.get() }
         }
         fn main() { steer(1.0) }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn a_composing_carrier_may_have_as_many_posters_as_it_likes() {
    // THE CONTROL THAT STOPS THIS WIDENING BACK INTO "CARRIERS ARE WRITERS".
    // An `Impulse` accumulates, so two shoves in one frame are two shoves and
    // neither is lost - exactly the case the exemption exists for. If this ever
    // goes red the rule has stopped distinguishing the two kinds and is refusing
    // every correct conversion in the tree.
    let e = errors(
        "component Body { push: Impulse }
         fn shove(d: f64) { for b in query<&mut Body> { b.push.add(d) } }
         fn nudge() { for b in query<&mut Body> { b.push.add(0.5) } }
         system move(dt: Time) stage(FixedUpdate) owns(Body) {
             for b in query<&mut Body> { b.push.take() }
         }
         fn main() { shove(1.0); nudge() }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn posting_an_ask_is_not_writing_the_component() {
    // THE FOURTH CARRIER. The prelude provides `Held`, `Impulse`, `Once` and
    // `Asks`, and this list knew three of them. `Asks` is the EVENT carrier - a
    // press is posted by whoever notices it and SPENT by the rule that acts on
    // it - so an `ask` is a message to the owner, not a second writer competing
    // with it, which is the same argument the three already here rest on.
    //
    // Measured in poly-souls: three sites touch nothing but `i.asks`, and while
    // this list was three names long each of them read as a writer of `Intent`,
    // so the component could not be given the owner it plainly has.
    let e = errors(
        "component Intent { block: bool, asks: Asks }
         fn want(k: i64) { for i in query<&mut Intent> { i.asks.ask(k, 12) } }
         fn forget(k: i64) { for i in query<&mut Intent> { i.asks.drop_ask(k) } }
         system input(dt: Time) stage(FixedUpdate) owns(Intent) {
             for i in query<&mut Intent> { i.block = true }
         }
         fn main() { want(1); forget(1) }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn a_plain_field_beside_an_ask_is_still_owned() {
    // THE CONTROL, and the reason the exemption above is not a hole: carrying an
    // `Asks` does not make the rest of the component writable from anywhere.
    // `block` is plain state and stays the owner's.
    let e = errors(
        "component Intent { block: bool, asks: Asks }
         fn cheat() { for i in query<&mut Intent> { i.block = true } }
         system input(dt: Time) stage(FixedUpdate) owns(Intent) {
             for i in query<&mut Intent> { i.block = false }
         }
         fn main() { cheat() }",
    );
    assert!(
        e.iter().any(|m| m.contains("`cheat` writes `Intent`")),
        "{e:?}"
    );
}

#[test]
fn a_plain_field_beside_a_mailbox_is_still_owned() {
    // THE CONTROL, and the one that keeps the exemption honest: a component with
    // a mailbox field does not become writable everywhere. `face` is plain state
    // and stays the owner's.
    let e = errors(
        "component Body { face: f64, want: Held<f64> }
         fn aim(f: f64) { for b in query<&mut Body> { b.face = f } }
         system move(dt: Time) stage(FixedUpdate) owns(Body) {
             for b in query<&mut Body> { b.face = 0.0 }
         }
         fn main() { aim(1.0) }",
    );
    assert!(e.iter().any(|m| m.contains("`aim` writes `Body`")), "{e:?}");
}

// ---------------------------------------------------------------------------
// `@places(C)` - AN AUTHORISED PLACEMENT
// ---------------------------------------------------------------------------

#[test]
fn a_declared_placement_may_write_a_component_it_does_not_own() {
    // A placement is not a step. A room standing up, a script staging a fight
    // and a load restoring a save all need the body to BE somewhere before the
    // next frame draws it, and a mailbox cannot say that - it says it NEXT TICK,
    // which draws one frame at the old position.
    let e = errors(
        "component Body { x: i64 }
         @places(Body)
         fn put_body(d: i64) { for b in query<&mut Body> { b.x = d } }
         system physics(dt: Time) stage(FixedUpdate) owns(Body) {
             for b in query<&mut Body> { b.x = 0 }
         }
         fn main() { put_body(2) }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn the_same_write_without_the_declaration_is_still_refused() {
    // THE PAIR. Identical source but for the attribute, so what the test proves
    // is that the DECLARATION is doing the work - not that the check quietly
    // stopped looking at functions shaped like this one.
    let e = errors(
        "component Body { x: i64 }
         fn put_body(d: i64) { for b in query<&mut Body> { b.x = d } }
         system physics(dt: Time) stage(FixedUpdate) owns(Body) {
             for b in query<&mut Body> { b.x = 0 }
         }
         fn main() { put_body(2) }",
    );
    assert_eq!(e.len(), 1, "{e:?}");
    assert!(e[0].contains("`put_body` writes `Body`"), "{}", e[0]);
}

#[test]
fn a_placement_is_authorised_for_the_component_it_names_and_no_other() {
    // NOT A HOLE. The exemption is keyed by COMPONENT, so a function that
    // declares it places `Body` and then also writes `Health` is refused for
    // `Health` exactly as before. An exemption keyed by FUNCTION would have made
    // one honest placement a licence to write anything.
    let e = errors(
        "component Body { x: i64 }
         component Health { hp: i64 }
         @places(Body)
         fn put_body(d: i64) {
             for b in query<&mut Body> { b.x = d }
             for h in query<&mut Health> { h.hp = 0 }
         }
         system physics(dt: Time) stage(FixedUpdate) owns(Body) {
             for b in query<&mut Body> { b.x = 0 }
         }
         system heal(dt: Time) stage(FixedUpdate) owns(Health) {
             for h in query<&mut Health> { h.hp = 1 }
         }
         fn main() { put_body(2) }",
    );
    assert_eq!(e.len(), 1, "{e:?}");
    assert!(e[0].contains("`put_body` writes `Health`"), "{}", e[0]);
}

#[test]
fn declaring_a_placement_of_an_unowned_component_says_nothing() {
    // CONTROL. `@places` grants nothing that was not already allowed: with no
    // owner there is no rule to be exempt from, so this is neither an error nor
    // a way to acquire one.
    let e = errors(
        "component Body { x: i64 }
         @places(Body)
         fn put_body(d: i64) { for b in query<&mut Body> { b.x = d } }
         fn main() { put_body(2) }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn a_placement_declared_in_a_module_names_that_modules_component() {
    // THE CASE NO SINGLE-MODULE TEST CAN SEE. Flattening rewrites `owns(Body)`
    // to `owns(sim::Body)` and the `query<&mut Body>` with it, so an attribute
    // argument left alone names `Body` while everything it must match against
    // names `sim::Body`. The attribute parsed, the name was known, the component
    // existed - and the exemption silently never fired.
    let e = errors(
        "mod sim {
             component Body { x: i64 }
             @places(Body)
             fn put_body(d: i64) { for b in query<&mut Body> { b.x = d } }
             system physics(dt: Time) stage(FixedUpdate) owns(Body) {
                 for b in query<&mut Body> { b.x = 0 }
             }
         }
         fn main() { sim::put_body(2) }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn a_placement_in_one_module_does_not_authorise_another_modules_component() {
    // AND THE COLLISION THAT MAKES THE QUALIFIED NAME NECESSARY. Two modules
    // each declaring `Body` are two components; `sim`'s placement says nothing
    // about `net`'s, and matching on the last segment would have fused them.
    let e = errors(
        "mod sim {
             component Body { x: i64 }
             @places(Body)
             fn put_body(d: i64) { for b in query<&mut Body> { b.x = d } }
             system physics(dt: Time) stage(FixedUpdate) owns(Body) {
                 for b in query<&mut Body> { b.x = 0 }
             }
         }
         mod net {
             component Body { x: i64 }
             system replicate(dt: Time) stage(FixedUpdate) owns(Body) {
                 for b in query<&mut Body> { b.x = 0 }
             }
         }
         fn shove(d: i64) { for b in query<&mut net::Body> { b.x = d } }
         fn main() {
             sim::put_body(2)
             shove(1)
         }",
    );
    assert_eq!(e.len(), 1, "{e:?}");
    assert!(e[0].contains("`shove` writes `net::Body`"), "{}", e[0]);
}

#[test]
fn posting_to_a_mailbox_while_writing_another_component_is_still_posting() {
    // THE CASE THAT MADE THE MAILBOX ROUTE UNUSABLE. A function that hands the
    // owner an input almost always does something else too - sets its own `Act`
    // state, bumps a counter - and the exemption asked only whether the body
    // assigned any field whose NAME was not one of this component's mailboxes.
    // `state` is not a mailbox of `Body`, so a function posting to `Body.push`
    // and setting `Act.state` was refused for writing `Body`, which it never
    // touched.
    //
    // Measured on a real game: four functions converted correctly from direct
    // writes to posts were all still refused, and the only way out was to declare
    // them `@places` - turning the narrow escape hatch into the normal route.
    let e = errors(
        "component Body { x: i64, push: Impulse }
         component Act { state: i64 }
         fn shove(d: f64) {
             for (b, a) in query<&mut Body, &mut Act> {
                 b.push.add(d)
                 a.state = 1
             }
         }
         system physics(dt: Time) stage(FixedUpdate) owns(Body) {
             for b in query<&mut Body> { b.x = 0 }
         }
         fn main() { shove(2.0) }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn writing_the_owned_component_s_own_plain_field_is_still_refused() {
    // THE CONTROL, and the reason the fix cannot simply drop the check: the same
    // function shape, but it assigns `Body`'s OWN plain state beside the post.
    let e = errors(
        "component Body { x: i64, push: Impulse }
         component Act { state: i64 }
         fn shove(d: f64) {
             for (b, a) in query<&mut Body, &mut Act> {
                 b.push.add(d)
                 b.x = 9
                 a.state = 1
             }
         }
         system physics(dt: Time) stage(FixedUpdate) owns(Body) {
             for b in query<&mut Body> { b.x = 0 }
         }
         fn main() { shove(2.0) }",
    );
    assert_eq!(e.len(), 1, "{e:?}");
    assert!(e[0].contains("`shove` writes `Body`"), "{}", e[0]);
}

#[test]
fn a_post_through_a_helper_is_still_a_post() {
    // THE CASE THE RULE WAS BUILT FOR, and the first version could not see it.
    //
    // poly-souls posts every guard wish through ONE helper, `guard_ask(w, ..)`,
    // whose `w` is a PARAMETER rather than a query binding - so a scan that only
    // pairs bindings to query terms finds nothing in the callers and nothing in
    // the helper, and reports a clean tree for the exact defect that motivated
    // it. Measured: zero flags on a tree whose `GuardWish.up` is posted from
    // three sites across two functions.
    //
    // A chokepoint helper is not a single poster. Three callers of one `set` are
    // three posts, and the last one before the read is still the only survivor.
    let e = errors(
        "component Body { want: Held<f64> }
         fn state_it(b: &mut Body, v: f64) { b.want.set(v) }
         fn steer(v: f64) { for b in query<&mut Body> { state_it(b, v) } }
         fn stop() { for b in query<&mut Body> { state_it(b, 0.0) } }
         system move(dt: Time) stage(FixedUpdate) owns(Body) {
             for b in query<&mut Body> { b.want.get() }
         }
         fn main() { steer(1.0); stop() }",
    );
    assert!(
        e.iter().any(|m| m.contains("want")),
        "a Held posted through a shared helper from two callers should be refused, got {e:?}"
    );
}

#[test]
fn two_posts_in_one_function_are_one_poster() {
    // THIS ASSERTED THE OPPOSITE AND WAS WRONG, and aurorac's own stdlib test is
    // what refuted it. `once_mailbox` posts twice on consecutive lines -
    // `p.spot.put([3.0, 2.0])` then `p.spot.put([9.0, 6.0])` - with the comment
    // "TWO statements before any tick. The LAST is the true one; an Impulse
    // would have summed them to 12 8". That is the SPECIFICATION of last-wins,
    // and counting sites refused it.
    //
    // A restatement inside one body is the author's business: both lines are in
    // front of them and the later is meant to win. The loss this rule exists for
    // is two FUNCTIONS posting, neither able to see the other.
    let e = errors(
        "component Body { want: Held<f64> }
         fn both(v: f64) {
             for b in query<&mut Body> {
                 b.want.set(v)
                 b.want.set(0.0)
             }
         }
         system move(dt: Time) stage(FixedUpdate) owns(Body) {
             for b in query<&mut Body> { b.want.get() }
         }
         fn main() { both(1.0) }",
    );
    assert!(
        e.is_empty(),
        "one function restating its own post is not two posters, got {e:?}"
    );
}

#[test]
fn one_post_in_one_function_is_still_one() {
    // THE CONTROL FOR THE COUNT. Moving from functions to sites must not make a
    // single post look like several - if this reddens, the rule is counting
    // something other than posts.
    let e = errors(
        "component Body { want: Held<f64> }
         fn once_only(v: f64) {
             for b in query<&mut Body> {
                 b.want.set(v)
             }
         }
         system move(dt: Time) stage(FixedUpdate) owns(Body) {
             for b in query<&mut Body> { b.want.get() }
         }
         fn main() { once_only(1.0) }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn two_systems_that_cannot_meet_are_not_two_posters() {
    // THE FALSE POSITIVE THIS ANSWERS. Two systems posting to a last-wins field
    // are only in conflict if they can reach the SAME ENTITY. In poly-souls the
    // player's `guard_tick` requires `Intent` and a creature's `boss_tick`
    // requires `Boss`; `Intent` is spawned only in `spawn_player`, `Boss` only in
    // `spawn_boss_at`, and no entity carries both. They post to different rows of
    // the same column, which is not last-wins at all - and the check flagged it.
    //
    // The spec calls this the partition test: analysis over declared filters.
    let e = errors(
        "component Mark { want: Held<f64> }
         component Alpha { n: i64 }
         component Beta { n: i64 }
         fn one(v: f64) { for m in query<&mut Mark, &Alpha> { m.want.set(v) } }
         fn two(v: f64) { for m in query<&mut Mark, &Beta> { m.want.set(v) } }
         system step(dt: Time) stage(FixedUpdate) owns(Mark) {
             for m in query<&mut Mark> { m.want.get() }
         }
         fn main() {
             spawn(Mark { want: held(0.0) }, Alpha { n: 1 })
             spawn(Mark { want: held(0.0) }, Beta { n: 2 })
             one(1.0)
             two(2.0)
         }",
    );
    assert!(
        e.is_empty(),
        "queries that cannot select one entity are not rivals, got {e:?}"
    );
}

#[test]
fn two_systems_that_can_meet_are_still_two_posters() {
    // THE CONTROL, and the one that matters most: an analysis that answered
    // "disjoint" for everything would pass the test above and silently destroy
    // the rule. Here both posters can reach the same entity - one filters on
    // Alpha and the other filters on nothing - and a single spawn carries both,
    // so the hazard is real and must still be refused.
    let e = errors(
        "component Mark { want: Held<f64> }
         component Alpha { n: i64 }
         fn one(v: f64) { for m in query<&mut Mark, &Alpha> { m.want.set(v) } }
         fn two(v: f64) { for m in query<&mut Mark> { m.want.set(v) } }
         system step(dt: Time) stage(FixedUpdate) owns(Mark) {
             for m in query<&mut Mark> { m.want.get() }
         }
         fn main() {
             spawn(Mark { want: held(0.0) }, Alpha { n: 1 })
             one(1.0)
             two(2.0)
         }",
    );
    assert!(
        e.iter().any(|m| m.contains("want")),
        "overlapping queries are still rivals, got {e:?}"
    );
}

#[test]
fn a_carrier_spent_from_two_places_is_refused() {
    // A MESSAGE HAS ONE READER. `take` empties the box, so `steal` and `move`
    // cannot both have the shove: whichever runs second gets nothing and neither
    // author can see the other.
    //
    // This is the mirror of the poster rule. Posting can be safe for many
    // callers - an Impulse accumulates - but spending never is, for any carrier.
    let e = errors(
        "component Body { push: Impulse }
         fn shove(d: f64) { for b in query<&mut Body> { b.push.add(d) } }
         fn steal() { for b in query<&mut Body> { b.push.take() } }
         system move(dt: Time) stage(FixedUpdate) owns(Body) {
             for b in query<&mut Body> { b.push.take() }
         }
         fn main() { shove(1.0); steal() }",
    );
    assert!(
        e.iter()
            .any(|m| m.contains("spent by") && m.contains("push")),
        "two consumers of one carrier must be refused, got {e:?}"
    );
}

#[test]
fn one_consumer_and_many_posters_is_exactly_the_design() {
    // THE CONTROL THAT KEEPS THE CARRIERS USABLE. Many things post, one thing
    // spends - that is what a mailbox IS. If this goes red the rule has widened
    // into refusing the mechanism it protects.
    let e = errors(
        "component Body { push: Impulse }
         fn shove(d: f64) { for b in query<&mut Body> { b.push.add(d) } }
         fn nudge() { for b in query<&mut Body> { b.push.add(0.5) } }
         system move(dt: Time) stage(FixedUpdate) owns(Body) {
             for b in query<&mut Body> { b.push.take() }
         }
         fn main() { shove(1.0); nudge() }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn reading_a_carrier_is_not_spending_it() {
    // `peek`, `pending` and `live` observe without emptying the box, which is
    // why those methods exist: a projection may be told what the consumer is
    // about to act on. Only the spending methods are exclusive.
    let e = errors(
        "component Body { push: Impulse, asks: Asks }
         fn watch() -> f64 { for b in query<&mut Body> { return b.push.peek() } return 0.0 }
         fn waiting() -> i64 { for b in query<&mut Body> { return b.asks.live(0) } return 0 }
         system move(dt: Time) stage(FixedUpdate) owns(Body) {
             for b in query<&mut Body> { b.push.take() }
         }
         fn main() { watch(); waiting() }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn a_channel_may_run_from_the_tick_to_the_frame() {
    // THE CONTROL THAT DECIDES THE RULE'S SHAPE, and the one an earlier version
    // got wrong. Nothing declares a mailbox's DIRECTION. poly-souls posts
    // `Player.impact` from the owning tick and spends it in the frame, to drive
    // hitstop - the mirror of the documented frame-to-tick flow and perfectly
    // correct.
    //
    // A rule that assumed the owner is always the consumer refused this as a
    // foreign write. Exclusivity is the property that holds in both directions,
    // so exclusivity is what is checked and WHO consumes is not this rule's
    // business.
    let e = errors(
        "component Player { impact: Once<i64> }
         fn take_impact() -> i64 {
             for p in query<&mut Player> { if p.impact.pending() == 1 { return p.impact.take() } }
             return 0
         }
         system player_tick(dt: Time) stage(FixedUpdate) owns(Player) {
             for p in query<&mut Player> { p.impact.put(3) }
         }
         fn main() { take_impact() }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn spending_through_a_helper_is_still_the_callers_spend() {
    // A CHOKEPOINT HELPER IS NOT ONE CONSUMER. Two callers of one `drain` are
    // two spends, and the second still gets nothing - the same argument the
    // poster rule's `via` map rests on, which is why both scans are built from
    // one function rather than two that can drift.
    let e = errors(
        "component Body { push: Impulse }
         fn drain(b: &mut Body) -> f64 { b.push.take() }
         fn one() { for b in query<&mut Body> { drain(b) } }
         fn two() { for b in query<&mut Body> { drain(b) } }
         fn main() { one(); two() }",
    );
    assert!(
        e.iter().any(|m| m.contains("spent by")),
        "two callers of one draining helper are two consumers, got {e:?}"
    );
}

#[test]
fn a_declared_placement_may_drain_what_it_places() {
    // DISCARDING IS PART OF PLACING. A reset that establishes state and leaves
    // the pending posts alone applies them on top of what it just set - measured
    // in poly-souls as a full-heal followed, one tick later, by the blow that
    // had just killed the body.
    //
    // So `@places(C)`, which already authorises writing C's plain state, also
    // authorises clearing C's carriers. It stays a DECLARATION for the reason it
    // was one to begin with: greppable and countable, and a fourth drainer in a
    // diff is visible in review.
    let e = errors(
        "component Vitals { damage: Impulse }
         @places(Vitals)
         fn fill_to_full() { for v in query<&mut Vitals> { v.damage.take() } }
         system vitals_tick(dt: Time) stage(FixedUpdate) owns(Vitals) {
             for v in query<&mut Vitals> { v.damage.take() }
         }
         fn main() { fill_to_full() }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}

#[test]
fn a_placement_does_not_excuse_a_second_real_consumer() {
    // THE CONTROL THAT STOPS THE EXEMPTION SWALLOWING THE RULE. The placement is
    // set aside; the two ordinary consumers behind it are still two readers of
    // one message, and the second still gets nothing.
    let e = errors(
        "component Vitals { damage: Impulse }
         @places(Vitals)
         fn fill_to_full() { for v in query<&mut Vitals> { v.damage.take() } }
         fn audit() { for v in query<&mut Vitals> { v.damage.take() } }
         system vitals_tick(dt: Time) stage(FixedUpdate) owns(Vitals) {
             for v in query<&mut Vitals> { v.damage.take() }
         }
         fn main() { fill_to_full(); audit() }",
    );
    assert!(
        e.iter().any(|m| m.contains("spent by")),
        "two ordinary consumers behind a placement must still be refused, got {e:?}"
    );
}

#[test]
fn a_mailbox_field_does_not_buy_immunity_for_writes_through_a_helper() {
    // THE HOLE A CARRIER USED TO OPEN. The mailbox exemption asks whether THIS
    // body assigns a plain field. A body that hands the binding to a helper
    // assigns nothing, so it answered no and was excused - and the write happened
    // anyway, one call away.
    //
    // Measured: with `Body { x: i64 }` this is refused. Adding `push: Impulse`
    // and changing nothing else made it clean. Every component that carries a
    // carrier - which in poly-souls is most of the interesting ones - switched
    // ownership enforcement off for anything routed through a helper.
    let e = errors(
        "component Body { x: i64, push: Impulse }
         fn poke(b: &mut Body) { b.x = 1 }
         fn stranger() { for b in query<&mut Body> { poke(b) } }
         system physics(dt: Time) stage(FixedUpdate) owns(Body) {
             for b in query<&mut Body> { b.x = 0 }
         }
         fn main() { stranger() }",
    );
    assert!(
        e.iter()
            .any(|m| m.contains("stranger") && m.contains("Body")),
        "a plain write moved into a helper is still a plain write, got {e:?}"
    );
}

#[test]
fn posting_through_a_helper_is_still_only_posting() {
    // THE CONTROL. A helper that touches nothing but the mailbox is the
    // chokepoint shape the carriers are FOR - poly-souls posts every guard wish
    // through one - and closing the hole above must not refuse it.
    let e = errors(
        "component Body { x: i64, push: Impulse }
         fn shove(b: &mut Body, d: f64) { b.push.add(d) }
         fn stranger() { for b in query<&mut Body> { shove(b, 1.0) } }
         system physics(dt: Time) stage(FixedUpdate) owns(Body) {
             for b in query<&mut Body> { b.x = 0 }
         }
         fn main() { stranger() }",
    );
    assert!(e.is_empty(), "expected clean, got {e:?}");
}
