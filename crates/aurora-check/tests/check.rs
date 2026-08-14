//! Tests for the AST-level checks: duplicate definitions, intra-query
//! aliasing, and — the headline feature — ECS scheduler conflict detection.

use aurora_check::check;
use aurora_parser::parse_str;

/// Parse `src` (asserting it parses without error) and return check diagnostics.
fn check_src(src: &str) -> Vec<String> {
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
fn clean_program_has_no_errors() {
    let errs = check_src(
        "component Transform { x: f32 }
         component Spinner { s: f32 }
         system spin(dt: Time) stage(Update) {
             for (t, s) in query<&mut Transform, &Spinner> { t.x = s.s }
         }",
    );
    assert!(errs.is_empty(), "expected clean, got {errs:?}");
}

#[test]
fn unordered_conflicting_systems_error() {
    // Both write Transform in the same stage, with no ordering: a data race.
    let errs = check_src(
        "component Transform { x: f32 }
         system a(dt: Time) stage(Update) {
             for t in query<&mut Transform> { t.x = 1 }
         }
         system b(dt: Time) stage(Update) {
             for t in query<&mut Transform> { t.x = 2 }
         }",
    );
    assert_eq!(errs.len(), 1, "got {errs:?}");
    assert!(errs[0].contains("conflict on component `Transform`"));
}

#[test]
fn unordered_attach_conflicts_with_a_reader() {
    // THE PART OF `attach` THAT IS NOT BOOKKEEPING.
    //
    // Access sets are derived from QUERIES, and the Â§6.2 data-race-freedom proof
    // rests on them. `attach` writes a component row without naming it in any
    // query, so a system that attaches `Tag` beside one that reads it would be
    // proved safe while racing - a compiler asserting the race is impossible
    // while emitting it.
    let errs = check_src(
        "component Transform { x: f32 }
         component Tag { v: i32 }
         system giver(dt: Time) stage(Update) {
             for (e, t) in query<Entity, &Transform> { attach(e, Tag { v: 1 }) }
         }
         system reader(dt: Time) stage(Update) {
             for t in query<&Tag> { let v = t.v }
         }",
    );
    assert_eq!(errs.len(), 1, "got {errs:?}");
    assert!(
        errs[0].contains("conflict on component `Tag`"),
        "got {errs:?}"
    );
}

#[test]
fn unordered_detach_conflicts_with_a_reader() {
    // The same, the other way round: `detach` removes a row out from under a
    // concurrent reader, which is a write however it is spelled.
    let errs = check_src(
        "component Transform { x: f32 }
         component Tag { v: i32 }
         system taker(dt: Time) stage(Update) {
             for (e, t) in query<Entity, &Transform> { detach(e, Tag) }
         }
         system reader(dt: Time) stage(Update) {
             for t in query<&Tag> { let v = t.v }
         }",
    );
    assert_eq!(errs.len(), 1, "got {errs:?}");
    assert!(
        errs[0].contains("conflict on component `Tag`"),
        "got {errs:?}"
    );
}

#[test]
fn attach_through_a_helper_still_conflicts() {
    // Attributed through the CALL GRAPH, exactly as a query is. A helper that
    // attaches gives its caller that access just as surely as an inline attach,
    // and attributing it only to the body would let two systems that both reach
    // `Tag` through helpers be declared independent - and then run concurrently
    // over it.
    let errs = check_src(
        "component Transform { x: f32 }
         component Tag { v: i32 }
         fn mark(e: Entity) { attach(e, Tag { v: 1 }) }
         system giver(dt: Time) stage(Update) {
             for (e, t) in query<Entity, &Transform> { mark(e) }
         }
         system reader(dt: Time) stage(Update) {
             for t in query<&Tag> { let v = t.v }
         }",
    );
    assert_eq!(errs.len(), 1, "got {errs:?}");
    assert!(
        errs[0].contains("conflict on component `Tag`"),
        "got {errs:?}"
    );
}

#[test]
fn ordered_attach_is_fine() {
    // And the ordering resolves it, the same way it does for `&mut`.
    let errs = check_src(
        "component Transform { x: f32 }
         component Tag { v: i32 }
         system giver(dt: Time) stage(Update) {
             for (e, t) in query<Entity, &Transform> { attach(e, Tag { v: 1 }) }
         }
         system reader(dt: Time) stage(Update) after(giver) {
             for t in query<&Tag> { let v = t.v }
         }",
    );
    assert!(errs.is_empty(), "expected clean, got {errs:?}");
}

#[test]
fn ordering_resolves_conflict() {
    // The same two systems, but `b after(a)` makes the schedule deterministic.
    let errs = check_src(
        "component Transform { x: f32 }
         system a(dt: Time) stage(Update) {
             for t in query<&mut Transform> { t.x = 1 }
         }
         system b(dt: Time) stage(Update) after(a) {
             for t in query<&mut Transform> { t.x = 2 }
         }",
    );
    assert!(
        errs.is_empty(),
        "ordering should resolve conflict, got {errs:?}"
    );
}

#[test]
fn read_read_does_not_conflict() {
    // Two systems that only read the same component can run in parallel safely.
    let errs = check_src(
        "component Transform { x: f32 }
         system a(dt: Time) stage(Update) {
             for t in query<&Transform> { read(t) }
         }
         system b(dt: Time) stage(Update) {
             for t in query<&Transform> { read(t) }
         }",
    );
    assert!(errs.is_empty(), "read/read must not conflict, got {errs:?}");
}

#[test]
fn different_stages_never_conflict() {
    let errs = check_src(
        "component Transform { x: f32 }
         system a(dt: Time) stage(Update) {
             for t in query<&mut Transform> { t.x = 1 }
         }
         system b(dt: Time) stage(Render) {
             for t in query<&mut Transform> { t.x = 2 }
         }",
    );
    assert!(
        errs.is_empty(),
        "different stages run sequentially, got {errs:?}"
    );
}

#[test]
fn write_read_conflict_detected() {
    // a writes Transform, b reads it: still a race without ordering.
    let errs = check_src(
        "component Transform { x: f32 }
         system a(dt: Time) stage(Update) {
             for t in query<&mut Transform> { t.x = 1 }
         }
         system b(dt: Time) stage(Update) {
             for t in query<&Transform> { read(t) }
         }",
    );
    assert_eq!(errs.len(), 1, "got {errs:?}");
    assert!(errs[0].contains("Transform"));
}

#[test]
fn intra_query_aliasing_error() {
    // Same component borrowed mutably twice in one query.
    let errs = check_src(
        "component T { x: f32 }
         system s(dt: Time) {
             for (a, b) in query<&mut T, &mut T> { use2(a, b) }
         }",
    );
    assert!(
        errs.iter().any(|e| e.contains("borrowed more than once")),
        "got {errs:?}"
    );
}

#[test]
fn duplicate_component_error() {
    let errs = check_src("component A { x: f32 }\ncomponent A { y: f32 }");
    assert!(
        errs.iter().any(|e| e.contains("duplicate component `A`")),
        "got {errs:?}"
    );
}

#[test]
fn fn_and_struct_may_share_name() {
    // Different namespaces: no error.
    let errs = check_src("struct Mesh { n: i32 }\nfn Mesh() {}");
    assert!(
        errs.is_empty(),
        "type and value namespaces are separate, got {errs:?}"
    );
}

#[test]
fn query_on_struct_is_rejected() {
    // Querying a `struct` (not a `component`) is a resolution error.
    let errs = check_src(
        "struct NotAComp { x: f32 }
         system s(dt: Time) { for n in query<&NotAComp> { use1(n) } }",
    );
    assert!(
        errs.iter().any(|e| e.contains("not a component")),
        "got {errs:?}"
    );
}

#[test]
fn query_on_unknown_component_is_rejected() {
    let errs = check_src("system s(dt: Time) { for n in query<&Ghost> { use1(n) } }");
    assert!(
        errs.iter().any(|e| e.contains("unknown component `Ghost`")),
        "got {errs:?}"
    );
}

#[test]
fn query_on_builtin_and_imported_is_accepted() {
    // `Transform` is a builtin; `Foo` is imported — both accepted without a
    // local `component` declaration.
    let errs = check_src(
        "use engine::{Foo}
         system s(dt: Time) { for (t, f) in query<&mut Transform, &Foo> { go(t, f) } }",
    );
    assert!(
        errs.is_empty(),
        "builtin/imported components should resolve, got {errs:?}"
    );
}

// --- region escape checking ----------------------------------------------

#[test]
fn frame_inside_perm_is_rejected() {
    // Storing a `#frame` allocation in a field of a `#perm` allocation: the
    // perm data outlives the frame, so the pointer would dangle.
    let errs = check_src(
        "fn f() {
             let cache = #perm Holder { inner: #frame Thing { x: 1 } }
         }",
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("stored inside a longer-lived")),
        "got {errs:?}"
    );
}

#[test]
fn longer_inside_shorter_is_fine() {
    // A `#perm` value stored inside a `#frame` allocation is fine (perm
    // outlives frame).
    let errs = check_src(
        "fn f() {
             let tmp = #frame Holder { inner: #perm Thing { x: 1 } }
         }",
    );
    assert!(
        errs.is_empty(),
        "longer-lived inside shorter-lived is ok, got {errs:?}"
    );
}

#[test]
fn frame_passed_to_call_in_perm_is_not_flagged() {
    // A `#frame` value merely passed to a call (not stored) inside a `#perm`
    // expression must not false-positive.
    let errs = check_src(
        "fn f() {
             let x = #perm build(#frame Thing { x: 1 })
         }",
    );
    assert!(
        errs.is_empty(),
        "transient frame arg must not be flagged, got {errs:?}"
    );
}

#[test]
fn frame_binding_stored_in_perm_is_rejected() {
    // The region flows through a `let`: `tmp` is a `#frame` allocation, then it
    // is stored into a `#perm` allocation. The escape must be caught even though
    // the allocation isn't written inline at the storage site.
    let errs = check_src(
        "fn f() {
             let tmp = #frame Thing { x: 1 }
             let cache = #perm Holder { inner: tmp }
         }",
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("stored inside a longer-lived")),
        "a frame-region binding stored into perm should be flagged, got {errs:?}"
    );
}

#[test]
fn perm_binding_stored_in_frame_is_fine() {
    // The symmetric legal case through a binding must not false-positive.
    let errs = check_src(
        "fn f() {
             let keep = #perm Thing { x: 1 }
             let tmp = #frame Holder { inner: keep }
         }",
    );
    assert!(
        errs.is_empty(),
        "perm binding inside frame is ok, got {errs:?}"
    );
}

#[test]
fn frame_returning_call_stored_in_perm_is_rejected() {
    // The region crosses a function boundary: `make_frame` returns a `#frame`
    // allocation, and its result is stored into a `#perm` allocation. Inferring
    // the callee's return region catches the escape.
    let errs = check_src(
        "fn make_frame() -> Thing { #frame Thing { x: 1 } }
         fn f() { let cache = #perm Holder { inner: make_frame() } }",
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("stored inside a longer-lived")),
        "a frame-returning call stored into perm should be flagged, got {errs:?}"
    );
}

#[test]
fn perm_returning_call_in_frame_is_fine() {
    // Symmetric legal case across a call boundary must not false-positive.
    let errs = check_src(
        "fn make_perm() -> Thing { #perm Thing { x: 1 } }
         fn f() { let tmp = #frame Holder { inner: make_perm() } }",
    );
    assert!(
        errs.is_empty(),
        "perm-returning call inside frame is ok, got {errs:?}"
    );
}

#[test]
fn region_polymorphic_passthrough_propagates_arg_region() {
    // `id` returns its argument, so it inherits the argument's region. Passing a
    // `#frame` allocation through `id` and storing the result in `#perm` must
    // still be caught — region flows through the polymorphic signature.
    let errs = check_src(
        "fn id(x: Thing) -> Thing { x }
         fn f() {
             let tmp = #frame Thing { x: 1 }
             let cache = #perm Holder { inner: id(tmp) }
         }",
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("stored inside a longer-lived")),
        "region must flow through a passthrough fn, got {errs:?}"
    );
}

#[test]
fn assignment_of_frame_into_perm_field_is_rejected() {
    // A store via assignment (not a struct literal) into a longer-lived field —
    // the kind of escape that happens inside loops.
    let errs = check_src(
        "fn f() {
             let cache = #perm Holder { x: 0 }
             let tmp = #frame Thing { x: 1 }
             cache.inner = tmp
         }",
    );
    assert!(
        errs.iter().any(|e| e.contains("longer-lived")),
        "assigning a frame value into a perm field should be flagged, got {errs:?}"
    );
}

#[test]
fn loop_carried_frame_store_into_perm_is_rejected() {
    // The escape is inside a loop body; the destination outlives the loop.
    let errs = check_src(
        "fn f() {
             let cache = #perm Holder { x: 0 }
             for i in 0..3 {
                 let tmp = #frame Thing { x: 1 }
                 cache.slot = tmp
             }
         }",
    );
    assert!(
        errs.iter().any(|e| e.contains("longer-lived")),
        "a loop-carried frame store should be flagged, got {errs:?}"
    );
}

#[test]
fn assignment_of_perm_into_frame_field_is_fine() {
    let errs = check_src(
        "fn f() {
             let tmp = #frame Holder { x: 0 }
             let keep = #perm Thing { x: 1 }
             tmp.inner = keep
         }",
    );
    assert!(errs.is_empty(), "perm into frame field is ok, got {errs:?}");
}

#[test]
fn region_polymorphic_passthrough_legal_case_is_fine() {
    // The reverse (perm through id, stored in frame) is legal.
    let errs = check_src(
        "fn id(x: Thing) -> Thing { x }
         fn f() {
             let keep = #perm Thing { x: 1 }
             let tmp = #frame Holder { inner: id(keep) }
         }",
    );
    assert!(
        errs.is_empty(),
        "perm through id inside frame is ok, got {errs:?}"
    );
}

#[test]
fn call_with_unknown_region_is_not_flagged() {
    // A call whose return region can't be inferred makes no assumption.
    let errs = check_src("fn f() { let cache = #perm Holder { inner: build() } }");
    assert!(
        errs.is_empty(),
        "unknown call region must not be flagged, got {errs:?}"
    );
}

#[test]
fn non_region_binding_in_perm_is_not_flagged() {
    // An ordinary (non-region) binding stored into a `#perm` allocation must not
    // be flagged — we only constrain values with a known shorter-lived region.
    let errs = check_src(
        "fn f() {
             let v = Thing { x: 1 }
             let cache = #perm Holder { inner: v }
         }",
    );
    assert!(
        errs.is_empty(),
        "plain binding must not be flagged, got {errs:?}"
    );
}

// --- move checking (owned `~T`) ------------------------------------------

#[test]
fn use_after_move_is_caught() {
    let errs = check_src(
        "fn consume(x: ~Mesh) {}
         fn f(m: ~Mesh) {
             consume(m)
             consume(m)
         }",
    );
    assert!(
        errs.iter().any(|e| e.contains("use of moved value `m`")),
        "got {errs:?}"
    );
}

#[test]
fn borrow_does_not_move() {
    let errs = check_src(
        "fn peek(x: &Mesh) {}
         fn consume(x: ~Mesh) {}
         fn f(m: ~Mesh) {
             peek(&m)
             consume(m)
         }",
    );
    assert!(errs.is_empty(), "borrowing must not move, got {errs:?}");
}

#[test]
fn reassignment_revives_a_moved_binding() {
    let errs = check_src(
        "fn consume(x: ~Mesh) {}
         fn make() -> ~Mesh { make() }
         fn f() {
             let mut m: ~Mesh = make()
             consume(m)
             m = make()
             consume(m)
         }",
    );
    assert!(errs.is_empty(), "reassignment should revive, got {errs:?}");
}

#[test]
fn move_in_loop_is_caught() {
    let errs = check_src(
        "fn consume(x: ~Mesh) {}
         fn f(m: ~Mesh) {
             while true { consume(m) }
         }",
    );
    assert!(
        errs.iter().any(|e| e.contains("moved inside a loop")),
        "got {errs:?}"
    );
}

#[test]
fn move_in_one_if_branch_only_is_ok_after() {
    // Moving in a branch then using only within that branch is fine; the binding
    // is used before the move on the else path.
    let errs = check_src(
        "fn consume(x: ~Mesh) {}
         fn f(m: ~Mesh, cond: bool) {
             if cond { consume(m) } else { consume(m) }
         }",
    );
    assert!(
        errs.is_empty(),
        "mutually-exclusive branch moves are fine, got {errs:?}"
    );
}

#[test]
fn non_owned_values_are_never_move_checked() {
    // `Mesh` (not `~Mesh`) is a plain value; using it twice is fine here.
    let errs = check_src(
        "fn consume(x: Mesh) {}
         fn f(m: Mesh) {
             consume(m)
             consume(m)
         }",
    );
    assert!(errs.is_empty(), "only ~T is move-tracked, got {errs:?}");
}

#[test]
fn after_unknown_system_is_rejected() {
    let errs = check_src(
        "component T { x: f32 }
         system a(dt: Time) stage(Update) after(ghost) {
             for t in query<&mut T> { t.x = 1 }
         }",
    );
    assert!(
        errs.iter().any(|e| e.contains("unknown system `ghost`")),
        "got {errs:?}"
    );
}

#[test]
fn frame_arg_into_perm_storing_callee_is_rejected() {
    // Region-parameterized inference: `keep` stores its parameter in `#perm`, so
    // passing it a `#frame` value would dangle — caught at the call site.
    let errs = check_src(
        "struct Box { v: Thing }
         struct Thing { x: i64 }
         fn keep(t: Thing) { let cache = #perm Box { v: t } }
         fn use_it() { keep(#frame Thing { x: 1 }) }",
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("longer-lived") && e.contains("#perm")),
        "expected a cross-call region-escape error, got {errs:?}"
    );
}

#[test]
fn perm_arg_into_perm_storing_callee_is_fine() {
    // Passing a `#perm` argument to the same function is sound — no false positive.
    let errs = check_src(
        "struct Box { v: Thing }
         struct Thing { x: i64 }
         fn keep(t: Thing) { let cache = #perm Box { v: t } }
         fn use_it() { keep(#perm Thing { x: 1 }) }",
    );
    assert!(errs.is_empty(), "perm arg must be allowed, got {errs:?}");
}

#[test]
fn extern_region_param_annotation_is_enforced() {
    // A bodiless `@extern` declares its parameter's region with `#perm`; the
    // contract is enforced at call sites even though there's no body to infer
    // from. `#frame` is rejected; `#perm` is accepted.
    let bad = check_src(
        "struct Thing { x: i64 }
         @extern fn ffi_keep(t: #perm Thing)
         fn use_it() { ffi_keep(#frame Thing { x: 1 }) }",
    );
    assert!(
        bad.iter()
            .any(|e| e.contains("longer-lived") && e.contains("#perm")),
        "expected a region-contract error, got {bad:?}"
    );
    let ok = check_src(
        "struct Thing { x: i64 }
         @extern fn ffi_keep(t: #perm Thing)
         fn use_it() { ffi_keep(#perm Thing { x: 1 }) }",
    );
    assert!(ok.is_empty(), "perm arg satisfies the contract, got {ok:?}");
}

#[test]
fn extern_region_return_annotation_is_enforced() {
    // A `-> #frame` return annotation makes the result short-lived, so storing
    // it in a `#perm` allocation is rejected — across a bodiless boundary.
    let errs = check_src(
        "struct Thing { x: i64 }
         struct Holder { inner: Thing }
         @extern fn ffi_tmp() -> #frame Thing
         fn use_it() { let c = #perm Holder { inner: ffi_tmp() } }",
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("stored inside a longer-lived")),
        "expected a return-region escape error, got {errs:?}"
    );
}

// --- transitive ordering (§6.2) --------------------------------------------
//
// `after`/`before` compose. Demanding a direct edge between every conflicting
// pair would mean restating an order the annotations already fix, and the
// restatement is the kind that rots: the chain gets rearranged and the redundant
// edge is left behind, now saying something different from the chain.

/// Three systems in a chain, all writing the same component. `a -> b -> c` fixes
/// a ahead of c, so nothing here is ambiguous and nothing should be reported.
#[test]
fn a_transitive_chain_orders_the_ends() {
    let errs = check_src(
        "component P { x: f32 }
         system a() stage(Update) { for p in query<&mut P> { p.x = 1.0 } }
         system b() stage(Update) after(a) { for p in query<&mut P> { p.x = 2.0 } }
         system c() stage(Update) after(b) { for p in query<&mut P> { p.x = 3.0 } }",
    );
    assert!(
        errs.is_empty(),
        "a and c are ordered through b; requiring the direct edge too is noise: {errs:?}"
    );
}

/// The same chain built from `before` instead, and one built from both. Direction
/// has to survive being written from either end or the closure is only half right.
#[test]
fn a_chain_composes_from_either_direction() {
    for chain in [
        "system a() stage(Update) before(b) { for p in query<&mut P> { p.x = 1.0 } }
         system b() stage(Update) before(c) { for p in query<&mut P> { p.x = 2.0 } }
         system c() stage(Update) { for p in query<&mut P> { p.x = 3.0 } }",
        "system a() stage(Update) before(b) { for p in query<&mut P> { p.x = 1.0 } }
         system b() stage(Update) { for p in query<&mut P> { p.x = 2.0 } }
         system c() stage(Update) after(b) { for p in query<&mut P> { p.x = 3.0 } }",
    ] {
        let errs = check_src(&format!("component P {{ x: f32 }}\n{chain}"));
        assert!(
            errs.is_empty(),
            "chain should order a and c: {errs:?}\n{chain}"
        );
    }
}

/// The relaxation must not swallow the case it exists to catch: two conflicting
/// systems with no chain between them at all are still an error. Without this the
/// transitive test above would pass just as well against a checker that reported
/// nothing.
#[test]
fn an_unordered_conflicting_pair_is_still_rejected() {
    let errs = check_src(
        "component P { x: f32 }
         system a() stage(Update) { for p in query<&mut P> { p.x = 1.0 } }
         system b() stage(Update) { for p in query<&mut P> { p.x = 2.0 } }",
    );
    assert_eq!(errs.len(), 1, "expected exactly one conflict: {errs:?}");
    assert!(errs[0].contains("not ordered"), "{errs:?}");
}

/// A chain that reaches a third system does not order the two ends of a *different*
/// branch. `b after(a)` and `c after(a)` leaves b and c siblings, still ambiguous.
#[test]
fn siblings_of_a_common_predecessor_are_not_ordered() {
    let errs = check_src(
        "component P { x: f32 }
         system a() stage(Update) { for p in query<&mut P> { p.x = 1.0 } }
         system b() stage(Update) after(a) { for p in query<&mut P> { p.x = 2.0 } }
         system c() stage(Update) after(a) { for p in query<&mut P> { p.x = 3.0 } }",
    );
    assert_eq!(errs.len(), 1, "b and c are siblings, not ordered: {errs:?}");
    assert!(
        errs[0].contains("`b`") && errs[0].contains("`c`"),
        "{errs:?}"
    );
}

/// A chain does not leak across a stage boundary. Stages already run in sequence,
/// so an edge between them cannot be honoured, and treating it as ordering would
/// let a conflicting same-stage pair through on the strength of it.
#[test]
fn ordering_does_not_compose_across_stages() {
    let errs = check_src(
        "component P { x: f32 }
         system a() stage(Update) { for p in query<&mut P> { p.x = 1.0 } }
         system mid() stage(FixedUpdate) after(a) { for p in query<&mut P> { p.x = 9.0 } }
         system c() stage(Update) after(mid) { for p in query<&mut P> { p.x = 3.0 } }",
    );
    assert!(
        errs.iter().any(|e| e.contains("not ordered")),
        "a and c are both in Update with only a cross-stage hop between them: {errs:?}"
    );
}

/// An ordering cycle cannot be satisfied. Previously it was accepted and then
/// quietly resolved to whatever the layering fell back to.
#[test]
fn an_ordering_cycle_is_rejected() {
    let errs = check_src(
        "component P { x: f32 }
         system a() stage(Update) after(c) { for p in query<&mut P> { p.x = 1.0 } }
         system b() stage(Update) after(a) { for p in query<&mut P> { p.x = 2.0 } }
         system c() stage(Update) after(b) { for p in query<&mut P> { p.x = 3.0 } }",
    );
    assert!(
        errs.iter().any(|e| e.contains("cycle")),
        "a -> b -> c -> a is unsatisfiable: {errs:?}"
    );
}

/// A system ordered against itself is the degenerate cycle, and is caught too.
#[test]
fn a_self_ordering_is_rejected() {
    let errs = check_src(
        "component P { x: f32 }
         system a() stage(Update) after(a) { for p in query<&mut P> { p.x = 1.0 } }",
    );
    assert!(errs.iter().any(|e| e.contains("cycle")), "{errs:?}");
}

// --- access through called functions (§6.2) ---------------------------------
//
// A system's component access is what it *reaches*, not what it spells out. The
// analysis used to read only the system body, so moving a query into a helper
// hid it from the race-freedom proof: two systems that both wrote `Player`
// through helpers were declared independent and handed to the thread pool
// together. The escape hatch was a refactor away, and refactors are exactly when
// nobody re-reads the scheduler.

#[test]
fn a_query_inside_a_called_function_still_counts_as_access() {
    let errs = check_src(
        "component P { x: f32 }
         fn bump() { for p in query<&mut P> { p.x = 1.0 } }
         system a() stage(Update) { bump() }
         system b() stage(Update) { for p in query<&mut P> { p.x = 2.0 } }",
    );
    assert_eq!(
        errs.len(),
        1,
        "`a` writes P through `bump`; hiding a query in a helper must not hide the conflict: {errs:?}"
    );
    assert!(errs[0].contains("not ordered"), "{errs:?}");
}

#[test]
fn access_is_followed_through_a_chain_of_calls() {
    let errs = check_src(
        "component P { x: f32 }
         fn inner() { for p in query<&mut P> { p.x = 1.0 } }
         fn outer() { inner() }
         system a() stage(Update) { outer() }
         system b() stage(Update) { for p in query<&mut P> { p.x = 2.0 } }",
    );
    assert_eq!(
        errs.len(),
        1,
        "access must follow the whole call chain: {errs:?}"
    );
}

#[test]
fn both_systems_reaching_a_component_only_through_helpers_conflict() {
    let errs = check_src(
        "component P { x: f32 }
         fn write_it() { for p in query<&mut P> { p.x = 1.0 } }
         fn read_it() -> f32 { let mut v = 0.0; for p in query<&P> { v = p.x } v }
         system a() stage(Update) { write_it() }
         system b() stage(Update) { let v = read_it() }",
    );
    assert_eq!(
        errs.len(),
        1,
        "neither body names a query, but both reach P: {errs:?}"
    );
}

/// Ordering the pair resolves it, exactly as it would for inline queries -
/// the new analysis must not become impossible to satisfy.
#[test]
fn ordering_resolves_a_conflict_reached_through_a_call() {
    let errs = check_src(
        "component P { x: f32 }
         fn bump() { for p in query<&mut P> { p.x = 1.0 } }
         system a() stage(Update) { bump() }
         system b() stage(Update) after(a) { for p in query<&mut P> { p.x = 2.0 } }",
    );
    assert!(errs.is_empty(), "{errs:?}");
}

/// Recursion must terminate rather than chase itself forever.
#[test]
fn a_recursive_helper_terminates() {
    let errs = check_src(
        "component P { x: f32 }
         fn spin(n: i64) { if n > 0 { spin(n - 1) } for p in query<&mut P> { p.x = 1.0 } }
         system a() stage(Update) { spin(3) }
         system b() stage(Update) { for p in query<&mut P> { p.x = 2.0 } }",
    );
    assert_eq!(errs.len(), 1, "{errs:?}");
}

/// Mutually recursive helpers likewise.
#[test]
fn mutually_recursive_helpers_terminate() {
    let errs = check_src(
        "component P { x: f32 }
         fn ping(n: i64) { if n > 0 { pong(n - 1) } }
         fn pong(n: i64) { for p in query<&mut P> { p.x = 1.0 } if n > 0 { ping(n - 1) } }
         system a() stage(Update) { ping(3) }
         system b() stage(Update) { for p in query<&mut P> { p.x = 2.0 } }",
    );
    assert_eq!(errs.len(), 1, "{errs:?}");
}

/// A helper that touches a *different* component is not a conflict. Without this
/// the analysis could pass every test above by simply reporting everything.
#[test]
fn a_helper_touching_another_component_is_not_a_conflict() {
    let errs = check_src(
        "component P { x: f32 }
         component Q { y: f32 }
         fn bump_q() { for q in query<&mut Q> { q.y = 1.0 } }
         system a() stage(Update) { bump_q() }
         system b() stage(Update) { for p in query<&mut P> { p.x = 2.0 } }",
    );
    assert!(errs.is_empty(), "P and Q are independent: {errs:?}");
}

// --- escaping closures (E0220) ---------------------------------------------
//
// A closure's captured environment is allocated with the lifetime of the CALL
// that made it. Every other aggregate in Aurora is a value that copies - arrays,
// structs and strings all survive their frame - and the closure was the one that
// did not: it is a `[fn_ptr, env_ptr]` pair pointing into the creating frame.
//
// Measured before this check existed:
//
//     fn make(secret: i64) -> fn() -> i64 { || secret }
//     make(12345) called after one other call returned 889140
//
// which is a read of a dead stack frame, from source that typechecked. The same
// happened through a struct field. `net_sim` and `net_serve` store the raw
// `env_ptr` and call it later - every tick of a match, and on another thread -
// which is how it first showed up as a segfault on game entry.
//
// Making the env outlive the frame needs an ownership story Aurora deliberately
// does not have: no GC, no refcount, and a closure built in a loop would leak
// one env per iteration. Aurora's answer for everything that outlives a frame is
// a runtime-owned HANDLE. So a capturing closure may not escape, and that is a
// compile error rather than a segfault.
//
// A closure that captures NOTHING has no env to dangle and escapes freely.

#[test]
fn returning_a_capturing_closure_is_refused() {
    let errs = check_src(
        "fn make(secret: i64) -> fn() -> i64 {
             || secret
         }",
    );
    assert_eq!(errs.len(), 1, "got {errs:?}");
    assert!(errs[0].contains("captures"), "got {errs:?}");
}

#[test]
fn returning_a_capturing_closure_through_a_local_is_refused() {
    // The same escape one step removed: the local inherits the restriction, or
    // the check is trivially defeated by a `let`.
    let errs = check_src(
        "fn make(secret: i64) -> fn() -> i64 {
             let f = || secret
             f
         }",
    );
    assert_eq!(errs.len(), 1, "got {errs:?}");
    assert!(errs[0].contains("captures"), "got {errs:?}");
}

#[test]
fn storing_a_capturing_closure_in_a_struct_is_refused() {
    // Measured dangling through this route too, so it is the same defect and
    // not a second one.
    let errs = check_src(
        "struct Holder { f: fn() -> i64 }
         fn make(secret: i64) -> Holder {
             Holder { f: || secret }
         }",
    );
    assert_eq!(errs.len(), 1, "got {errs:?}");
    assert!(errs[0].contains("captures"), "got {errs:?}");
}

#[test]
fn a_non_capturing_closure_may_escape() {
    // Nothing to dangle: the env is unused, so returning it is safe and stays
    // legal. A rule that refused these would be banning a working feature.
    let errs = check_src(
        "fn make() -> fn() -> i64 {
             || 7
         }",
    );
    assert!(errs.is_empty(), "expected clean, got {errs:?}");
}

#[test]
fn a_capturing_closure_may_be_called_where_it_is_made() {
    // The common, safe case: the env outlives every use because the frame does.
    let errs = check_src(
        "fn use_it(n: i64) -> i64 {
             let f = || n + 1
             f() + f()
         }",
    );
    assert!(errs.is_empty(), "expected clean, got {errs:?}");
}

/// A WRAPPER MUST NOT LAUNDER AN ESCAPING CLOSURE.
///
/// `captures_of` matched the closure syntactically and ended in `_ => None`, so
/// anything that merely forwards the value turned the check off. Measured on
/// `fn make(s: i64) -> fn() -> i64`:
///
/// ```text
///     || s              CAUGHT      (|| s)            MISSED
///     return || s       CAUGHT      { || s }          MISSED
///                                   unsafe { || s }   MISSED
///                                   return (|| s)     MISSED
/// ```
///
/// One pair of parentheses defeated the whole pass. It is the same closure and
/// the frame it captures dies at the same moment; only the syntax around it
/// differed - and a safety pass a wrapper can switch off is not a safety pass.
///
/// The bare and `return` forms are here as the control: if E0220 stopped firing
/// for an unrelated reason, testing only the wrapped shapes would pass by not
/// looking.
#[test]
fn no_wrapper_lets_a_capturing_closure_escape() {
    for form in [
        "|| s",
        "(|| s)",
        "{ || s }",
        "unsafe { || s }",
        "arena tmp { || s }",
        "return || s",
        "return (|| s)",
        "if true { || s } else { || s }",
    ] {
        let errs = check_src(&format!("fn make(s: i64) -> fn() -> i64 {{ {form} }}"));
        assert!(
            errs.iter().any(|e| e.contains("cannot be returned")),
            "`{form}` let a capturing closure escape: {errs:?}"
        );
    }
}

/// And a closure that captures nothing still escapes freely through every one of
/// them - the fix must not have turned the wrappers into a blanket refusal.
#[test]
fn wrappers_do_not_refuse_a_non_capturing_closure() {
    for form in [
        "|| 7",
        "(|| 7)",
        "{ || 7 }",
        "unsafe { || 7 }",
        "arena tmp { || 7 }",
        "return || 7",
    ] {
        let errs = check_src(&format!("fn make() -> fn() -> i64 {{ {form} }}"));
        assert!(
            !errs.iter().any(|e| e.contains("cannot be returned")),
            "`{form}` refused a closure that captures nothing: {errs:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// E0220 through every wrapper, on every escape route
// ---------------------------------------------------------------------------
//
// `no_wrapper_lets_a_capturing_closure_escape` above covered ONE route -
// returning - and the fix that made it pass matched the closure syntactically in
// `captures_of` while leaving the TRAVERSAL one level up at 17 of 40 ExprKind
// variants. So the other two routes stayed open on the exact real-world shape
// this pass was written for: `net_sim` keeps the closure for a whole match and
// calls it on another thread. Measured before the traversal was fixed:
//
//     net_sim(|| s)                   E0220       (net_sim(|| s))                 accepted
//     Holder { f: || s }              E0220       match k { _ => Holder { .. } }  accepted
//     [|| s, || s]                    E0220       [|| s; 4]                       accepted
//
// Each test below carries BOTH halves - the control that already errored and the
// wrapped forms that must error too - so none of them can pass by not looking.

/// Handing a capturing closure to a builtin, through any wrapper.
#[test]
fn no_wrapper_hides_a_closure_handed_to_a_builtin() {
    for form in [
        "net_sim(|| s)",
        "(net_sim(|| s))",
        "{ net_sim(|| s) }",
        "unsafe { net_sim(|| s) }",
        "arena tmp { net_sim(|| s) }",
        "match s { _ => net_sim(|| s) }",
        "if true { net_sim(|| s) } else { }",
        "for i in 0..1 { net_sim(|| s) }",
        "net_sim((|| s))",
    ] {
        let errs = check_src(&format!("fn go(s: i64) {{ {form} }}"));
        assert!(
            errs.iter().any(|e| e.contains("be handed to a builtin")),
            "`{form}` let a capturing closure reach a builtin: {errs:?}"
        );
    }
}

/// Storing a capturing closure in an aggregate, through any wrapper.
#[test]
fn no_wrapper_hides_a_closure_stored_in_an_aggregate() {
    for form in [
        "Holder { f: || s }",
        "(Holder { f: || s })",
        "{ Holder { f: || s } }",
        "match s { _ => Holder { f: || s } }",
        "#perm Holder { f: || s }",
        "arena tmp { Holder { f: || s } }",
        "[|| s, || s]",
        "[|| s; 4]",
        "(|| s, 1)",
    ] {
        let errs = check_src(&format!(
            "struct Holder {{ f: fn() -> i64 }}\n\
             fn go(s: i64) {{ let h = {form} }}"
        ));
        assert!(
            errs.iter().any(|e| e.contains("be stored")),
            "`{form}` let a capturing closure be stored: {errs:?}"
        );
    }
}

/// A variable reachable ONLY through a form the capture collector used to drop.
///
/// `closure_captures` is the single source of truth that E0220 and the codegen
/// environment layout BOTH read, so a name it misses is neither refused here nor
/// placed in the environment. Measured: `|| arena t { s }` checked clean and then
/// died in codegen with "unknown variable `secret` in JIT" - accepted by the
/// front end, uncompilable by the back end.
#[test]
fn a_capture_reachable_only_through_a_wrapper_is_still_a_capture() {
    for body in [
        "s", // control: the plain form already worked
        "arena t { s }",
        "[s; 4][0]",
        "match 1 { _ => s }",
        "match 1 { _ if s > 0 => 1, _ => 2 }",
        "(0..s).len()",
        "#frame s",
        "(|| s)()",
    ] {
        let errs = check_src(&format!("fn make(s: i64) -> fn() -> i64 {{ || {body} }}"));
        assert!(
            errs.iter().any(|e| e.contains("cannot be returned")),
            "`|| {body}` did not count `s` as a capture: {errs:?}"
        );
    }
}

/// The other half: none of that may fire when there is nothing to capture.
///
/// A name BOUND inside the closure - by a `let`, a `for` pattern, a `match` arm
/// or a nested closure's parameter - is not a capture, and reporting it would be
/// both a false refusal and a request for an environment slot that does not
/// exist.
#[test]
fn a_name_bound_inside_the_closure_is_not_a_capture() {
    for body in [
        "{ let a = 1 \n a }",
        "match 1 { n => n }",
        "match 1 { n if n > 0 => n, _ => 0 }",
        "arena t { let a = 1 \n a }",
        "{ let f = |x: i64| x \n f(1) }",
        "{ let mut t = 0 \n for i in 0..3 { t = t + i } \n t }",
    ] {
        let errs = check_src(&format!("fn make() -> fn() -> i64 {{ || {body} }}"));
        assert!(
            !errs.iter().any(|e| e.contains("cannot be returned")),
            "`|| {body}` invented a capture: {errs:?}"
        );
    }

    // A name bound by DESTRUCTURING, which `pattern_names` cannot see: it answers
    // one slot per top-level position and returns `None` for anything that is not
    // a bare binding, so `Wrap { v } => v` and `Pair(a, b) => a + b` looked like
    // reads of an enclosing `v` / `a` / `b` that do not exist. The closure was
    // then refused AND given environment slots for names with no storage.
    for body in [
        "match w { Wrap { v } => v }",
        "match p { Pair(a, b) => a + b }",
        "match w { Wrap { v: n } => n }",
        "match q { k @ 1 => k, _ => 0 }",
    ] {
        let errs = check_src(&format!(
            "struct Wrap {{ v: i64 }}\n\
             struct Pair(i64, i64)\n\
             fn make(w: Wrap, p: Pair, q: i64) -> fn() -> i64 {{ || {body} }}"
        ));
        // The SCRUTINEE (`w`, `p`, `q`) is a real capture and must still be
        // reported - that is the control. What must NOT appear is a name the
        // pattern itself binds.
        for invented in ["`v`", "`a`", "`b`", "`n`", "`k`"] {
            assert!(
                !errs.iter().any(|e| e.contains(invented)),
                "`|| {body}` invented a capture of {invented}: {errs:?}"
            );
        }
        assert!(
            !errs.is_empty(),
            "`|| {body}` stopped reporting the scrutinee it really does capture"
        );
    }
}

/// `?` does not hide a move.
///
/// `MoveChk::expr` had no `ExprKind::Try` arm and ended in `_ => {}`, so the whole
/// subtree of `e?` was invisible. Measured: `consume(m)` twice was E0400, and
/// `consume(m)?` then `consume(m)` was "no errors" - the identical pair with two
/// characters added.
#[test]
fn a_wrapper_does_not_hide_a_move() {
    for first in [
        "consume(m)", // control: this one already errored
        "consume(m)?",
        "(consume(m))?",
        "{ consume(m) }",
        "match 1 { _ => consume(m) }",
        "if true { consume(m) } else { }",
        "arena t { consume(m) }",
    ] {
        let errs = check_src(&format!(
            "fn consume(x: ~Mesh) {{}}\n\
             fn f(m: ~Mesh) {{\n  {first}\n  consume(m)\n}}"
        ));
        assert!(
            errs.iter().any(|e| e.contains("use of moved value `m`")),
            "`{first}` hid the move: {errs:?}"
        );
    }
}

/// And a `let` bound through a wrapper is still an OWNED binding.
///
/// `produces_owned` named two forwarding forms of the eight, so `let a = { ~x }`
/// produced a binding this pass believed was not owned - and an unowned binding
/// is never move-checked at all, so every later use of it was unchecked.
#[test]
fn a_let_bound_through_a_wrapper_is_still_owned() {
    for form in [
        "m", // control
        "(m)",
        "{ m }",
        "unsafe { m }",
        "arena t { m }",
        "if true { m } else { m }",
        "match 1 { _ => m }",
        "#perm m",
    ] {
        let errs = check_src(&format!(
            "fn consume(x: ~Mesh) {{}}\n\
             fn f(m: ~Mesh) {{\n  let a = {form}\n  consume(a)\n  consume(a)\n}}"
        ));
        assert!(
            errs.iter().any(|e| e.contains("use of moved value `a`")),
            "`let a = {form}` produced a binding that is not move-checked: {errs:?}"
        );
    }
}

// --- E0204: a system may not reach the thread that owns the program ----------
//
// This check had NO test anywhere in the repo. It is the only consumer of the
// `Home` column, so the column and the refusal were each resting on the other,
// and the failure both exist to prevent is silent: a worker that cannot see a
// subsystem does not error, it reports an empty one, and "nothing there" is a
// legal answer every caller already handles.
//
// Four audio rows were declared `shared` while every one of them reaches a
// `thread_local!` nothing routes. Measured before the fix: a system calling
// `play_music(bed, 100)` left the owner's `music_now()` at -1 and
// `music_starts()` at 0, and reported success. The rows are `owner` now, and
// these tests are what says the refusal actually happens.

#[test]
fn a_system_may_not_reach_the_owning_threads_state() {
    // Named individually rather than looped over the table, so the test states
    // the SPEC ("a system must not load a sound") in a vocabulary the table does
    // not own - a loop over `is_owner_only` would agree with the table whatever
    // the table said.
    for (call, name) in [
        ("load_sound(\"a.wav\")", "load_sound"),
        ("play_music(0, 100)", "play_music"),
        ("play_ambience(0, 100)", "play_ambience"),
        ("music_stop()", "music_stop"),
        ("play_sound_handle(0, 100)", "play_sound_handle"),
        ("image_width(0)", "image_width"),
    ] {
        let errs = check_src(&format!(
            "component Transform {{ x: f32 }}
             system s(dt: Time) stage(Update) {{
                 for t in query<&mut Transform> {{ t.x = 1 }}
                 {call}
             }}"
        ));
        assert!(
            errs.iter()
                .any(|e| e.contains(name)
                    && e.contains("belongs to the thread that owns the program")),
            "a system calling `{name}` was accepted; errors were {errs:?}"
        );
    }
}

/// Transitively, because a system almost never calls the builtin directly - it
/// calls its own helper. `reachable_calls` is what makes that hold, and a check
/// that only looked at the system's own body would pass every real program.
#[test]
fn reaching_the_owning_thread_through_a_helper_is_refused_too() {
    let errs = check_src(
        "component Transform { x: f32 }
         fn bank() -> i64 { load_sound(\"a.wav\") }
         fn preload() -> i64 { bank() }
         system s(dt: Time) stage(Update) {
             for t in query<&mut Transform> { t.x = 1 }
             let h = preload()
         }",
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("load_sound") && e.contains("belongs to the thread")),
        "a system reaching `load_sound` two calls down was accepted; errors were {errs:?}"
    );
}

/// The control, and it is not decoration: a refusal that fired for everything
/// would leave both tests above green while making the language unusable. These
/// four reach only the process-global mixer or the shared simulation, and a
/// system must still be allowed to call them.
#[test]
fn a_system_may_still_reach_what_the_batch_really_shares() {
    for call in [
        "music_volume(50)",
        "ambience_volume(50)",
        "ambience_stop()",
        "let b = f32_blob(4)",
    ] {
        let errs = check_src(&format!(
            "component Transform {{ x: f32 }}
             system s(dt: Time) stage(Update) {{
                 for t in query<&mut Transform> {{ t.x = 1 }}
                 {call}
             }}"
        ));
        assert!(
            errs.is_empty(),
            "`{call}` was refused inside a system; errors were {errs:?}"
        );
    }
}

/// A closure that escapes its frame is E0220. The capture analysis behind it
/// filtered every name the body READS against a FLAT set of every name the body
/// BINDS, so a binding anywhere silenced the capture of the outer name it
/// shadows - and a missed capture is a false ACCEPT, which is the unsafe
/// direction: the escaping closure is allowed and holds a dangling frame.
///
/// The walk order was already right (`let` visits its initialiser before
/// binding); the flat set threw that away afterwards.
#[test]
fn a_shadowing_let_does_not_hide_a_capture() {
    let ctl = check_src("fn make(s: i64) -> fn() -> i64 { || s }");
    assert!(
        ctl.iter().any(|e| e.contains("cannot be returned")),
        "control did not fire, so this test proves nothing: {ctl:?}"
    );
    let errs = check_src("fn make(s: i64) -> fn() -> i64 { || { let s = s \n s } }");
    assert!(
        errs.iter().any(|e| e.contains("cannot be returned")),
        "a shadowing `let` hid the capture of `s`: {errs:?}"
    );
}

/// The same hole reached through a CLOSED block rather than a shadowing `let`:
/// `s` is bound inside an inner block that has already ended, so it cannot
/// possibly shadow the read that follows it - but a flat set does not know that
/// a scope ever closes.
#[test]
fn a_binding_in_a_closed_block_does_not_hide_a_later_capture() {
    let errs = check_src("fn make(s: i64) -> fn() -> i64 { || { { let s = 1 \n s } \n s } }");
    assert!(
        errs.iter().any(|e| e.contains("cannot be returned")),
        "a binding in a CLOSED block hid the capture of `s`: {errs:?}"
    );
}

/// The THIRD program AUDIT item 1 recorded, and the one that had no test: a
/// `for` binding shadowing the very name its own ITERATOR reads.
///
/// It fails through DIFFERENT code from the two above, which is why one of them
/// cannot stand for it. Theirs rests on `visit_stmt` walking a `let`'s
/// initialiser before `bind_pat`; this one rests on `visit_expr` walking a
/// `For`'s iterator before `push()`. Either ordering can be reversed without
/// touching the other, and reversing this one is a one-line edit that hands the
/// escaping closure a dangling frame again.
#[test]
fn a_for_binding_does_not_hide_the_capture_its_iterator_reads() {
    let ctl = check_src("fn make(s: i64) -> fn() -> i64 { || s }");
    assert!(
        ctl.iter().any(|e| e.contains("cannot be returned")),
        "control did not fire, so this test proves nothing: {ctl:?}"
    );
    let errs = check_src(
        "fn make(s: i64) -> fn() -> i64 { || { let t = 0 \n for s in 0..s { t = t + s } \n t } }",
    );
    assert!(
        errs.iter().any(|e| e.contains("cannot be returned")),
        "a `for` binding hid the capture of the `s` its own iterator reads: {errs:?}"
    );
}

// --- system parameters are always 0 (E0214) ---------------------------------

#[test]
fn reading_a_system_parameter_is_refused() {
    // `run_systems()` dispatches with NO ARGUMENTS - codegen binds every system
    // parameter to 0 and says so at the site. So reading one is a value nobody
    // wrote, and reading a FIELD of one does not compile at all: `system
    // step(s: &mut Session) { s.arena = .. }` passed `check` and then failed
    // codegen with "invalid field access in JIT", which is rule 16 exactly.
    let errs = check_src(
        "struct Session { arena: i64 }
         system step(s: &mut Session) stage(Update) { let a = s.arena }",
    );
    assert!(
        errs.iter().any(|e| e.contains("always 0")),
        "reading a system parameter must be refused while no resource provides it: {errs:?}"
    );
}

#[test]
fn declaring_a_system_parameter_without_reading_it_is_fine() {
    // THE CONTROL, and the reason this refuses the USE and not the declaration:
    // `(dt: Time)` as a marker on a system that never reads it is harmless and
    // widespread - every system in Aurora's own tests is written that way.
    let errs = check_src("system step(dt: Time) stage(Update) { let a = 1 }");
    assert!(errs.is_empty(), "expected clean, got {errs:?}");
}
