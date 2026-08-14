# Aurora memory-safety and performance audit

Everything found in the sweep of 2026-08-06, with the evidence for each. A line
moves to FIXED only when a repro that failed before now passes, or a check that
would have caught it is RED before it is GREEN.

Nothing here is a debt list to live with. It is the work.

The section headings below record where each item was FOUND; this table records
where it stands. When the two disagree, this table is right.

**Numbering.** One number, one defect, for the whole file: a row here, a `### N.`
heading in the section that found it, and nothing else may use that number. Take
the next free one - the table is contiguous from 1, so that is the last row plus
one - and put your row IN THIS TABLE, not under a later heading. Two areas both
started at 28 once, so "item 33" named a leaked character recipe AND a weapon
chosen by the attacker at the same time, in a table whose whole authority is that
it is the one place a number means something.
`crates/aurora-abi`'s `the_audit_status_table_is_one_numbered_table` fails the
build on a duplicate, a gap, or a row outside the table.

| # | what | state |
|---|---|---|
| 1 | an escaping closure was a use-after-free | FIXED, and the REOPENED shadowing hole with it: `RefsAndBinds` carries scoped binding sets and decides at the reference. All three recorded programs are refused, one test each |
| 2 | `f32_blob` had no deallocator | FIXED, superseded by 8 |
| 3 | the frame arena was never framed | FIXED; the reset is explicit now (25) |
| 4 | ECS storage and generational entity handles | FIXED |
| 5 | resource handles are not generational | FIXED, and the claim corrected - see the item |
| 6 | handles are untyped `i64` in the surface language | OPEN |
| 7 | strings were raw arena pointers | FIXED |
| 8 | a float blob was a raw pointer | FIXED; its "no raw pointers in the surface language" claim was FALSE via `@extern` - now E0370 |
| 9 | refs to locals | ANSWERED - a `&T` cannot dangle because it was never a reference; the dangle is `dyn Trait`. Half FIXED (E0323), half OPEN - see the item |
| 10 | `panic!` cannot cross `extern "C"` | FIXED at the 3 sites it named; ITS SURVEY WAS WRONG (grepped for the word `panic!`) - see the item |
| 11 | the `unsafe extern "C"` surface is unaudited | REWORDED - the pointers are sound; the SCALARS beside them and the two non-codegen pointer paths are not |
| 12 | nothing has run under a sanitiser | `tools/asan.sh` is the repeatable gate; the three bump allocators are being made visible to it |
| 13 | exhaustive `match` is absent | FIXED - `exhaustive.rs` reports E0318 naming the uncovered variant; 22 tests, controls both ways |
| 14 | `get_component` per entity per component | FIXED |
| 15 | `query_entity` per entity | FIXED |
| 16 | `image_pixel` per pixel | OPEN - the headline number was wrong; see the item |
| 17 | joint reads per joint per axis | FIXED - the cost model was wrong by ~500x; see the item |
| 18 | `f32_load` / `f32_store` per float | OPEN - the blob half is done, netgame.rs is not |
| 19 | every query allocates | FIXED |
| 20 | run conditions | FIXED |
| 21 | no debug/release distinction | FIXED - `--debug`/`--release` and `is_debug()`; verified by running both |
| 22 | no wall-clock builtin | FIXED |
| 23 | a removal moved a row out from under an open loop | FIXED |
| 24 | `?&T` dereferences null | FIXED |
| 25 | `#frame e` did not compile; regions did not allocate | FIXED - real arenas, real allocation, lexical + named |
| 26 | query checks ran only inside systems | FIXED |
| 27 | no dynamic array, so no `Vec<T>` | OPEN - step 1 (`[T]` a real slice) is HALF done: the coercion rule and both escape refusals are in, the runtime representation is not - see the item |
| 28 | a client accepted datagrams from any source address | FIXED |
| 29 | identity was a source address, with no handshake | FIXED |
| 30 | a duplicated input datagram was simulated twice, and input rate was movement rate | FIXED |
| 31 | one absurd sequence number froze a client's body forever | FIXED |
| 32 | a server-forced respawn or blast impulse was discarded on a frame with no input | FIXED |
| 33 | the attacker chose the weapon: reach and arc came off the wire | FIXED |
| 34 | a shot's origin was never compared with the host's copy of the shooter, and the rewind was clamped only from above | FIXED |
| 35 | every encoder but the world one could exceed the receive buffer, silently | FIXED |
| 36 | lag compensation depended on the host's frame rate | FIXED |
| 37 | 83 netcode builtins clamped a negative index to element 0 | FIXED |
| 38 | three netcode suspicions measured and found NOT to be defects | NOT A DEFECT - recorded so nobody re-chases them |
| 39 | a clip index that names nothing played the REST POSE, and -1 played clip 0 | FIXED |
| 40 | a capture composited NO post-process, and permanently resized the scene | FIXED |
| 41 | `r3d_screen_x`/`_y` used -1.0 for "not visible", which is a real coordinate | FIXED |
| 42 | a handle that is not a model answered clip 0 at speed 1.0 | FIXED |
| 43 | fixed-size buffers dropped the 9th pose override and the 65th joint | FIXED |
| 44 | the character recipe leaked across an unrelated `r3d_load_model` | FIXED |
| 45 | an unplugged gamepad froze at its last state and walked the character forever | FIXED |
| 46 | held keys and mouse buttons were never released on focus loss | FIXED |
| 47 | the typed-character queue was unbounded at one writer and never expired | FIXED |
| 48 | two input implementations, and only the dead one had unit tests | FIXED |
| 49 | the prelude was never executed by anything | FIXED |
| 50 | the reference described a language Aurora is not | FIXED |
| 51 | structural component access was not in the section 6.2 access set | FIXED |
| 52 | `!T` was not enforced during iteration: gaining an excluded component did not stop the loop | FIXED |
| 53 | `scene_load` under an open query loop was a use-after-free | FIXED |
| 54 | `scene_save` aborted after any despawn, with the message thrown away | FIXED |
| 55 | a parallel layer was 76x SLOWER than the same systems run sequentially | FIXED - a persistent worker pool; the numbers need re-measuring on a green tree |
| 56 | input was not routed to a worker: `input_binding` answered -1 and `input_down` answered 0 | FIXED |
| 57 | the interpreter's query loop had no liveness concept and wrote `&mut` bindings back after the body | FIXED |
| 58 | the query `where` filter is parsed, resolved and honoured by the interpreter, and codegen never reads it | FIXED |
| 59 | `aurorac check` answers differently depending on which file is the entry point | OPEN |
| 60 | six predicates were declared `I64` and are booleans wearing an integer | FIXED |
| 61 | one declared `Bool` printed in two vocabularies | FIXED |
| 62 | a query's `where` clause was typechecked by NOTHING | FIXED |
| 63 | the builtin table has a consumer no grep can find | OPEN |
| 64 | a call-site dispatch keyed on the RETURN TYPE made rows in the table unfindable | FIXED |
| 65 | a non-unit tail expression in a unit `fn` aliases an f64 into an i64 return slot | OPEN |

### 59. `check` answers differently depending on which file is the entry point

`aurorac check` on the whole poly-souls program is clean - 1277 items, no errors.
`aurorac check` on `game/src/bodies.aur` ALONE reports:

```
error[E0200]: duplicate type `Body`
      --> game/src/bodies.aur:16573:8
  173 | component Body {
      |           ---- first defined here
```

There are genuinely two `Body` components - `sim.aur`'s (the player's, carrying
`owed_x`/`owed_z`) and `bodies.aur`'s (a creature's, carrying `who`/`handle`) -
and they coexist correctly when the program is rooted at `main.aur`. Rooted at
`bodies.aur` they collide.

So the module that a check STARTS from changes whether two module-scoped types
are the same type. That is the shape rule 16 exists to forbid: `check` must
compile what `run` compiles, and by extension the same source must mean the same
thing however it is reached. Seven of poly-souls' modules fail standalone this
way, which also means a per-module check cannot be used as a fast pre-flight -
its failures are indistinguishable from real ones.

Found while eliminating suspects for a movement regression, not by looking for
it. Not yet diagnosed: whether the flattener is folding imports into the root's
namespace, or the duplicate-type check is running before module qualification.

**DIAGNOSED, and it is NEITHER of those.** The collision is with the PRELUDE,
and modules have nothing to do with it.

Reduce it and the diagnostic names its own answer. Three files - a `main.aur`
declaring two modules, each declaring `component Body` - check clean rooted at
`main.aur` and fail rooted at `bodies.aur`, but the second definition the error
points at is `struct Body { x: f64, y: f64, w: f64, h: f64, vx: f64, vy: f64 }`,
which is the prelude's, at `crates/aurora-std/src/lib.rs:1195`. Not the other
module's.

Then the case that settles it: a SINGLE file containing only
`component Body { b: i64 }` and `fn main() { }`, with no `mod` declaration
anywhere, fails identically. Nothing is flattened in that program, so neither
imports being folded into the root namespace nor an ordering problem between the
duplicate check and module qualification can produce it. A control differing
only in the name, `component Widget`, passes.

The mechanism, in two halves that are each correct on their own:

- `aurorac` appends the prelude to every program, so the prelude's declarations
  occupy the ROOT namespace, and `check_duplicates` in
  `crates/aurora-check/src/symbols.rs` compares bare `ident.name`. A root-level
  user type with a prelude type's name is therefore a redefinition.
- Only the ENTRY file's items are at root. `load_file_modules_mapped`
  (`crates/aurora-parser/src/modload.rs:95`) pre-inserts the entry's own file
  stem into `loaded`, so the entry is the program's root module and keeps its
  bare names, while the same file reached as `mod bodies` has its items mangled
  to `bodies::Body` by `mangle_item` (`flatten.rs:216`).

So the entry-point dependence is a consequence, not the defect: the collision is
always with the prelude, and only the entry file's names are in the prelude's
namespace. The flattener is working correctly.

SCALE. 119 root-level names are reserved from every Aurora program with nothing
announcing it: 16 types - `Vec2 Vec3 Time Stopwatch Timer Asks Held Impulse Once
List Rect SpriteSheet Particle Body Grid Button` - and 103 functions. It is not
confined to the type namespace either: a root-level `fn rgb(r: i64)` gives
`duplicate function rgb`. `Body`, `Particle`, `Grid`, `Button`, `Rect`, `Timer`
and `List` are ordinary game vocabulary, which is why seven of poly-souls'
modules fail standalone rather than this being a curiosity.

THE FIX IS A LANGUAGE DECISION AND IS NOT TAKEN HERE. Either a user definition
shadows the prelude's - probably what most people expect, and it lets a program
quietly replace a type the prelude's own functions are typed against - or the
prelude stops occupying the root namespace, which changes how every unqualified
`Vec2` and `Time` in every shipped program resolves. Both are decisions about
what an Aurora program MEANS, so they belong to whoever owns the language rather
than to whoever found the diagnostic.

### 60. Six predicates were declared `I64` and are booleans wearing an integer - FIXED

`file_exists`, `write_file`, `json_write`, `r3d_capture` and `audio_capture_save`
all return success/failure and all declare `I64`. Their documentation has to
spell the return type `-> 1|0`, which is the tell: prose is carrying a fact the
table should state. `is_i64`, `is_f64`, `entity_alive` and `starts_with` are the
same shape and DO declare `Bool`, so the table is inconsistent with itself.

Making them `Bool` is the correct design and the change is safe to make loudly:
every `if file_exists(p) == 1` becomes a type error rather than silently
continuing to work, so the compiler enumerates the call sites instead of a grep.
It also changes what `print` writes for them (`1` becomes `true`), which is a
surface change and the reason it is recorded here rather than done in passing
while an unrelated gate was running.

Found while fixing the two hand-written codegen arms that contradicted their
`Bool` rows - the same question asked one level up: not "does codegen agree with
the table", but "does the table agree with itself".

### 61. One declared `Bool` printed in two vocabularies - FIXED

Found by the VERIFIER of backends. Reproduced here on the shipped binary, which
prints `1true` for this:

```
let e = spawn(Pos { x: 1 })
print(entity_alive(e))     // 1      <- a `special` row
print(is_i64("12"))        // true   <- a `text` row
```

Both are declared `Bool` in the one builtin table - `aurora-abi/src/lib.rs:383`
and `:408` - and typeck maps ABI `Bool` to `Ty::Bool`, so the LANGUAGE says both
are booleans. Only the lowering kind differs.

The generic host-import path derives the result type from the row:

```rust
Some(t) => Term::Val(b.inst_results(call)[0], abi_cty(t)),
```

while every hand-written `special` arm invents its own:

```rust
if name == "entity_alive" {
    ...
    return Ok(Term::Val(n, Cty::I64));    // the row says Bool
}
```

That is a second source of truth standing beside the table, which is the thing
rule 11 exists to forbid - just not in the shape the rule names. The table stops
a second LIST of builtin NAMES; it did not stop a second opinion about a
builtin's declared TYPE. `key_down` and `starts_with` print `0`/`1` for the same
reason.

Two things follow, and the second is why it survived:

  * the comment at the print site says "One ABI row decides this for every
    backend and every tool", which is untrue as written, and
    `docs/04-stdlib-and-builtins.md:177` still says `entity_alive(e) -> i64`
    while line 111 of the same file says a bool renders `true`/`false`.
  * NOTHING IN THE TREE GOES RED ON IT. The backend-agreement `CASES` table has
    no bool-returning-BUILTIN row, and `abi_tests.rs` was weakened to compare
    machine types only. A table that covers exactly what its author fixed cannot
    fail on what he missed.

The fix is not to edit each `special` arm - the next one added would be free to
be wrong again. The result type must be derived from the ABI row at the single
point where a special's `Term` is finalised, and `CASES` must gain a
bool-returning builtin so the harness can go red.

### 62. A `where` clause was typechecked by NOTHING - FIXED

Found by the VERIFIER of ecs-semantics, not its author, and it is a rule 16
violation: `check` must compile what `run` compiles.

`grep -rn filter crates/aurora-typeck/src` has zero hits on `QueryExpr.filter`.
Codegen used to IGNORE the filter, so an unchecked expression there was inert and
the gap cost nothing. The `where` fix landed this run made codegen LOWER it - so
the same unchecked expression now goes straight into the JIT.

```
for p in query<&Pos> where totally_undefined_fn(p.x) { .. }
```

`aurorac check` exits 0 with "ok: checked 2 item(s), no errors".
`aurorac run` exits 1 with "cannot find function `totally_undefined_fn` ... run
`aurorac check` for the source location" - the compiler telling the user to run
the tool that just told them the program was fine. That is the exact sentence
rule 16 was written to make unspeakable, and this is the second time this session
a bodiless or unchecked form has produced it.

The fix is not a special case for filters: typeck must reach the filter through
`aurora_ast::visit`, which is the one exhaustive traversal built this same run
precisely so a subexpression cannot be invisible to a pass. `QueryExpr.filter` is
one of the two subexpressions walkers measured hand-written arms routinely
dropping. Repro at `.fleet/scratch/verify-ecs-semantics/p/w_undef.aur`.

## Item 1 REOPENED: shadowing defeats `closure_captures` - NOW CLOSED

**Closed.** The fix is the one prescribed below, scoped binding sets rather than a
bigger filter: `RefsAndBinds` in `aurora-ast/src/captures.rs` carries
`scopes: Vec<HashSet<String>>`, pushed and popped per block, `match` arm and
nested closure, and decides AT THE REFERENCE (`if !self.is_bound(n)`) instead of
filtering afterwards against every name the body binds anywhere.

All three programs listed below are refused, and each has its own test in
`crates/aurora-check/tests/check.rs`:

- the shadowing `let` - `a_shadowing_let_does_not_hide_a_capture`
- the closed block - `a_binding_in_a_closed_block_does_not_hide_a_later_capture`
- the `for` binding shadowing its own iterator -
  `a_for_binding_does_not_hide_the_capture_its_iterator_reads`

The third was the last one without a test, and it fails through different code
from the other two: theirs depends on `visit_stmt` walking a `let`'s initialiser
before `bind_pat`, this one on `visit_expr` walking a `For`'s iterator before
`push()`. Either ordering can be reversed without touching the other.

The status above said REOPENED after the fix had landed, which cost a later
reader a full investigation before finding the hole was already closed. That is
the reason to record a closure in the same change that makes it.

The original entry follows, unchanged, because it states the defect and the
reasoning that closed it.

Found by the VERIFIER of walkers' change, not by its author - which is the whole
reason the verify phase refutes rather than reviews.

```
fn make(s: i64) -> fn() -> i64 { || s }                     // refused, correctly
fn make(s: i64) -> fn() -> i64 { || { let s = s
                                      s } }                 // ACCEPTED, no errors
|| { let mut t = 0
     for s in 0..s { t = t + s }
     t }                                                    // ACCEPTED, no errors
```

Both closures really do read the enclosing `s`, so this is item 1 - an escaping
closure holding a dangling frame - reachable through a single `let`.

Cause: `closure_captures` filters every name bound ANYWHERE in the body against one
FLAT set, so a binding that SHADOWS an outer name erases the capture of the outer
name too. The fix is scoped binding sets, not a bigger filter.

It is pre-existing at HEAD - the verifier checked HEAD's `captures.rs` and got the
same result - so walkers did not introduce it. Two things it did do, and both are
the shape this repo has rules about:

  * the rewritten function documents the flat set as over-approximating "in the
    safe direction". It is the UNSAFE direction: it produces a false ACCEPT. A
    comment asserting something untrue is worse than none, because it is trusted.
  * `a_name_bound_inside_the_closure_is_not_a_capture` asserts the permissive half
    and never covers shadowing - a test that passes by not looking.

Repro on the board as a verifier offering:
`.fleet/scratch/verify-walkers/chkmut/crates/aurora-check/tests/zz_shadow_probe.rs`

Separately, the verifier noted `target/release/aurorac` is older than every source
change, so no end-to-end number may be taken from it until it is rebuilt.

### 63. The builtin table has a consumer no grep can find

Rule 11 says `aurora-abi` is the single source of truth and that there must never be
a second list of builtin names beside it. There is something subtler: a consumer that
reads the table without ever naming its type.

typeck's sweep converting 23 predicate rows to `Ty::Bool` broke the build on a FOURTH
consumer - the raw-token macro `cl_ty!` at `crates/aurora-codegen/src/lib.rs:763`,
which pattern-matches the table's tokens and never mentions `aurora_abi::Ty`. No
search for that type could have found it. typeck had journalled "NO backend change
needed", which was wrong, and said so itself afterwards.

The rule as written stops a second LIST. It does not stop an invisible READER, and an
invisible reader fails the same way: the table changes and something that depends on
it does not. The consumers of the table should be enumerable - a test that fails when
a new one appears without registering, or `cl_ty!` naming the type it destructures so
that ordinary search finds it.

Recorded, not fixed: it needs `aurora-codegen/src/lib.rs`, held all run.

## AUDIT 6 (typed handles) needs a source-breaking migration, not a smaller design

typeck built the foundation - `Ty::Named(String, Vec<Ty>)` now keeps the generic
arguments `convert.rs` was already computing and discarding - and then stopped at the
real obstacle, correctly: typed `Handle<T>` in the surface language breaks every
existing `let img = image_open(..)`, in-tree AND in poly-souls, because they all hold
an `i64` today. Landing it means breaking source and migrating every example in the
SAME change, or the 24-ok corpus ratchet it just landed goes red.

That is not a reason to prefer the smaller design. The standing directive on this
repo is that effort and blast radius never shape the decision, so the answer is the
migration, done in one commit with the examples. The coordinator owns it.

### 64. A dispatch keyed on the RETURN TYPE made rows in the table unfindable - FIXED

Six predicates were re-declared `Bool` (item 60), and two of them immediately
became unfindable:

```text
cannot find function `file_exists` (not a user fn, local binding, or builtin)
```

for a name that is a row in the table rule 11 exists to make the only place a
builtin is defined. The shared one-string-argument arm in `tr_call` was guarded
on `row.params == [Str] && row.ret == Some(Ty::I64)`, so a row that changed its
declared return type fell out of every arm and reached the user-function
fallback.

The comment directly above that guard describes the same defect in its earlier
form: two hand-written lists of builtin names, and a builtin absent from both
was a row the compiler answered "cannot find function" for. A guard keyed on the
return type is that list again, written as a type test rather than an array of
strings, and it fails the same way - silently, for whichever rows fall outside
it.

Fixed in `22382a8`: the guard takes `Some(I64 | Bool)` and returns
`abi_cty(row.ret)`, so the lowering follows the row. `F64` is deliberately not
swept in, because the no-argument fallback beside it produces an i64 zero.

Guarded by `crates/aurora-codegen/tests/every_row_resolves.rs`, which calls all
514 non-inline rows correctly and asserts each one RESOLVES. It was shown RED
naming `file_exists`, `audio_capture_save` and `r3d_capture` before it was
trusted. Note what it had to ask: an unfindable name does NOT return `Err` -
codegen STUBS the function, returns Ok, and records why in `Jit::failures()`.
The obvious version of that test, checking the error, stayed green while
`examples_lower` failed on the same tree.

### 65. A non-unit tail expression in a unit `fn` aliases an f64 into an i64 slot

```text
fn main() {
    sin(0.0)
}
```

The call is the block's value, so an `f64` lands in `main`'s unit return slot.
Under `release-test` cranelift's own assertion catches it -

```text
Aliasing v0 to v4 would change its type i64 to f64
```

- and `[profile.release]` does NOT set `debug-assertions`, so the SHIPPED
`aurorac` compiles the same program without a word. Measured across the builtin
table: 119 rows reproduce it, every one of them an `f64` return.

Two candidate fixes, and they are not exclusive. Typeck should reject a non-unit
tail expression in a function that returns nothing, which is where the program
is still legible; and codegen should refuse to alias values of different types
rather than emit IR it believes is ill-typed.

**The typeck half is DONE. The codegen half is still open.**

`check_fn` compared a body's type to the declared return type ONLY when one was
written, so a function with no `-> T` had its body type discarded unexamined. A
function that declares no return type returns unit, and unit is a CONSTRAINT
rather than the absence of one, so it is now checked against `Ty::Unit` with its
own context string. Tests in `crates/aurora-typeck/tests/sinkholes.rs`: the
item's own program is refused, and three CONTROLS keep the rule from being
satisfied by refusing everything - the same call one statement earlier, a unit
tail, and a function that declares its return type.

Blast radius, measured before claiming it: all 24 shipped Aurora sources and the
prelude still type-check clean. Exactly one thing in the workspace changed, a
unit test whose scaffolding wrote `fn f() { yell(..) }` where `yell` returns
i64 - a real instance of this defect in its quiet form. An i64 in a unit slot
does not trip cranelift's aliasing assertion, both slots being i64, which is why
that half is invisible to the backend and the checker is the only thing that can
catch it. That is also the argument for still doing the codegen half: it catches
what differs in TYPE, and typeck catches what differs in MEANING.

Found while building the item 64 guard, from its false positives - the sweep put
its generated call last in `main` and 119 rows "failed" until the call was bound
and a statement put after it.

## NOT A DEFECT - process: two agents were killed by a suspend, and what that costs

`fix:docs-and-stdlib` and `verify:typeck` both died with "API Error: Connection
closed mid-response" at the same instant, when the machine was suspended. Neither
returned a result and neither can be resumed - they died before registering a
transcript, so the work is only what reached the disk.

Two concrete gaps, both the coordinator's:

  * **typeck's change is UNVERIFIED.** `Ty::Named(String, Vec<Ty>)` keeping generic
    arguments, eleven closed sinkholes with E0322/E0324-E0329, the new
    `exhaustive.rs` Maranget matrix, and 23 ABI predicate rows turned `Ty::Bool` -
    none of it has faced a refutation pass. Its own numbers (corpus 24 ok / 0 ERR
    from 18/6; reverting gave exhaustive_match 5/22 and sinkholes 6/29) are
    self-reported. Worth attacking specifically: whether the corpus binary was
    genuinely newer than every source change, whether exhaustiveness is sound in
    BOTH directions, and whether the closed sinkholes now reject programs that
    should still be accepted - a rising corpus count cannot show that.
  * **docs-and-stdlib's mutation proof never finished.** Its behaviour suite is
    green (15/15) and its journal records two defects the suite caught in its own
    work, but the revert-one-fix-and-watch-exactly-one-test-go-red proof for the
    nine prelude fixes was still running when it died. Green without that is a
    claim, not evidence.

Worth keeping regardless of who finishes it - a language fact the prelude had
recorded backwards: **Aurora's `%` works on f64 and is an exact fmod.** The old
comment "(Aurora `%` is integer-only)" was false. `fmodp` built on `floor` lost the
value entirely at large magnitudes - `fmodp(-1e30, 7.0)` answered 0.0 where the
remainder is 2.0, because `a - floor(a/m)*m` is catastrophic cancellation once
`a/m` passes 2^53. In range and wrong is harder to see than visibly out of range.

## NOT A DEFECT - worklist: blocked on an atomic multi-crate edit, the coordinator owns these

Three fixes are known, shaped and NOT done, and none of them is blocked on
difficulty. Each needs one edit landed across files owned by different agents at
the same instant, and the fleet's lock is per FILE: an agent can hold every file
it edits, but it cannot hold four files across four owners for long enough to make
a change that leaves the tree uncompilable in between. Four attempts each, all
BLOCKED. Landing them partially breaks five crates, so they were correctly never
started.

That is a limit of the tool, not of the work, and it is the honest reason these
are open. They land when the fleet is finished and the locks are free.

- **Delete `ExprKind::Spawn` / `ExprKind::Despawn`.** Nothing constructs them -
  `spawn(..)` parses as an ordinary Call - and nine walkers carry dead arms for
  them. Touches `aurora-ast/src/schedule.rs` (ecs-semantics),
  `aurora-codegen/src/lib.rs` and `aurora-interp/src/lib.rs` (backends), and
  `aurora-typeck/src/lib.rs` (typeck). `aurora-ast/src/visit.rs` carries two arms
  marked DEAD pending exactly this.
- **`infer_cty` / `cc_expr` in aurora-codegen carry f64 bits as `i64`.** The
  corruption is real and the fix shape is recorded in walkers' journal;
  `aurora-codegen/src/lib.rs` was held by backends for the whole run.
- **render3d's builtins: `r3d_screen_ok`, `r3d_joint_count`, `r3d_recipe_clear`, and
  the NaN glue for `r3d_screen_x/_y`.** The Rust side exists and is re-exported and
  tested; what remains is runtime shims plus 3 ABI rows plus 3 doc rows, and it must
  land as ONE commit or the builtin table names a symbol that does not exist.
  `aurora-runtime/src/lib.rs` was held continuously by ecs-semantics and
  runtime-safety. The exact diff is in render3d's journal. render3d refused to land
  its half separately, which was the right call.
- **The array-out batch builtins** wait on codegen-values' `arr_arg`. Scene API is
  done and tested; 4 ABI rows and 4 shims when it lands.
- **`r3d_root_dx/dy/dz` answer 0.0 for a stale handle**, where every other reader now
  answers NaN. render3d flagged rather than silently decided it: root motion is
  integrated into position every frame, so a NaN would poison the position
  permanently instead of surfacing at the use site. Needs a decision, not a default.

- **`0..=4` as a match pattern.** Needs a new `PatKind::Range` that typeck, codegen
  and interp must all handle. Parsing it alone would give a pattern that silently
  never matches, which is worse than not having it at all.

Per-frame ECS cost for 5000 entities carrying two components, which is the one
number this whole performance thread moves:

```
original (hash storage, per-entity host calls)   265 us
dense chunked columns, batched pointers        60-80 us
+ liveness bytes and the reverse index             85 us
+ the query cache (19)                             15 us
```

The other measurable claim, regions (25), where the number IS the point - a
pass-through implementation costs zero and that is exactly what it did:

```
#frame P { x, y }        16 bytes of #frame
#frame [7; 4]            32 bytes
arena tmp { .. }         taken at the brace, 0 left after
arena tmp in a loop      0 after a thousand entries
```

---

## FIXED

### 1. An escaping closure was a use-after-free
`3acea88`. A closure value is `[fn_ptr, env_ptr]` and the environment is
allocated with the lifetime of the CALL that built it.

```
fn make(secret: i64) -> fn() -> i64 { || secret }
```

`make(12345)`, called after one unrelated call returned, answered **889140** - a
read of that call's local array, from source that typechecked. Same through a
struct field. `net_sim` and `net_serve` store the raw `env_ptr` and call it
later, every tick of a match and on another thread.

Now `E0320` at compile time. Non-capturing closures escape freely - no
environment to dangle. Five tests, three RED first.

**AND IT WAS DEFEATED BY ONE PAIR OF PARENTHESES.** Found while auditing the
arena syntax for the same class of hole. `captures_of` matched the closure
SYNTACTICALLY and ended in `_ => None`, so anything that merely forwards the
value turned the check off:

```
|| s              CAUGHT      (|| s)            MISSED
return || s       CAUGHT      { || s }          MISSED
                              unsafe { || s }   MISSED
                              arena tmp { || s} MISSED
                              return (|| s)     MISSED
```

It is the same closure, and the frame it captures dies at the same moment; only
the syntax around it differed. A safety pass a wrapper can switch off is not a
safety pass - and this one was written for a defect that had already reached
`net_sim` and shown up as a segfault on game entry.

`captures_of` looks through every value-forwarding form now: parentheses, block
and `unsafe` tails, arena tails, both branches of an `if`, and every arm of a
`match`. Two tests, one for each direction: eight shapes that must be refused
(with the bare and `return` forms as the control, so the test cannot pass by not
looking), and six that must still be ALLOWED for a closure capturing nothing -
the fix must not have turned the wrappers into a blanket refusal. Proven by
mutation.

### 2. `f32_blob` had no deallocator
`3acea88`. The only resource in the builtin table with no release, beside
`image_free`, `json_free` and `r3d_free_model`. A game allocating one per entity
had an unbounded leak and no way to stop it. `f32_blob_free` added, both
documented, undocumented-builtin debt shrank by one.

### 3. The frame arena was never framed
`3acea88`. Strings come from an arena called `#frame`; `frame_reset` was called
by Aurora's own tests and nothing else. poly-souls formats one HUD timer string
per frame: ~320 bytes/frame, **69 MB/hour**, against a project whose bar is
"playable for hours". Measured 43.6 MB vs a 13.6 MB baseline for 400k strings;
14.1 MB after.

Reset at `r3d_begin`, not `r3d_present` - the start of a frame is when the
previous one is finished, whereas presenting still needs this frame's text. The
arena is POISONED on reset so a stale read is obviously wrong every time rather
than right until something reallocates.

### 7. Strings were raw arena pointers
A string is `[ptr, len]`, and the bytes came from the `#frame` arena - so
`let a = b` copied a POINTER and the reset left it pointing at freed space. The
closure defect again, in a different costume.

Proven both ways, on binaries checked newer than their source:

```
                     built string after 40 resets     blendwalk
arena                <0xDE repeated>  DIED            RED
interned             A_Walk_F_Masc    SURVIVED        PASS
```

It fires on entirely ordinary code: `locomotion_clip` returns
`stem + LOCO_STEM[i]`, and `blendwalk` holds that name across forty frames
before looking the clip up. Before the arena reset existed it read stale but
PLAUSIBLE text, which is worse than poison.

Interned: the bytes outlive every frame, a string can never dangle, memory is
bounded by DISTINCT content rather than by how many strings a program builds,
and equality becomes a pointer compare.

The tests moved once, and the reason matters. They proved it by calling
`frame_reset()` between building a string and reading it, which returned poison
on the arena build. Removing the arena (25) removed that mechanism - and with it
the only thing that made a BEHAVIOURAL test here discriminating, because an arena
that is never reset never reuses memory, which is exactly why this bug lay
dormant for so long. Churning strings in place of the reset would pass on both
implementations and prove nothing.

So the check that can still fail is on the pointers, in `aurora-runtime`'s
`identical_bytes_intern_to_one_allocation`: any implementation that allocates per
call hands back two addresses for the same text and fails it. The behavioural
tests keep the `locomotion_clip` shape - built in a function, returned, held -
and say plainly that they are the behavioural half.

Both gates green on the interned build: 910 Aurora tests across 86 binaries with
`cargo fmt --check` clean, and 99/99 GREEN in the poly-souls gate.

Still to do: interning costs 271 MB against the arena's 43 MB for 400k UNIQUE
strings, because every distinct string gets its own `Box` plus a `HashMap`
entry - about 135 bytes to hold 20 bytes of text. Keep the dedup, put the bytes
in a bump arena that is never reset, and that goes back to near arena density.

**It took three wrong conclusions to establish this, all the same mistake:
measuring a build other than the one under test.** PATH's `aurorac` is a symlink
to a June DEBUG binary; a probe run with the fix applied measures the fixed
state; a probe started before its build finishes races it. Every probe now
asserts the binary is newer than the source before it runs.

### 8. A float blob was a raw pointer
A blob came back from `f32_blob` as an ADDRESS, and `f32_load`/`f32_store`
dereferenced it with a bare `.add(i)`. Measured, from source with no `unsafe`
anywhere in it:

```
f32_load(b, 1000000)   on a 4-float blob    ->  SIGSEGV
f32_load(4096, 0)      on a made-up handle  ->  SIGSEGV
f32_load(b, i)         after f32_blob_free  ->  freed memory
```

`f32_store` is the same code shape, so the first two are an arbitrary memory
WRITE. And `f32_blob_free(ptr, len)` required the caller to hand back the length
it had allocated with - an obligation nothing checked, whose failure mode is a
corrupted allocator rather than a diagnostic.

A blob is a generational handle into a slot map now, like an entity, a body or a
model. Every access checks that the slot is current AND that the index is inside
the length, and aborts naming both when it is not. `f32_blob_free(b)` takes only
the handle; `f32_blob_len(b)` answers the question the old design could not
answer at all; `f32_blob_alive(b)` is the escape hatch, matching `entity_alive`.

`net_sim` was the reason `f32_load` had to accept a bare address: its closure was
handed raw pointers to the netcode's state and input buffers. Those are lent as
real blobs for the duration of the call and taken back afterwards, so both sides
are the same checked handle and a handle kept past the call names nothing rather
than a buffer that has moved on.

**"There are now no raw pointers in the surface language" was FALSE when this was
written, and `@extern` was the hole.** The JIT is handed the address of every
builtin (`register_host_symbols`), and `@extern("symbol")` binds a bodiless
Aurora `fn` to a bare symbol with a signature of the declaration's own choosing.
Nothing reconciled the two, so

```
@extern("aurora_load_settings") fn poke(addr: i64, n: i64) -> i64
fn main() { poke(4096, 4) }
```

typechecked, compiled, and wrote four `f64`s to address 4096: SIGSEGV, exit 139,
core dumped, from a program with no `unsafe`, no pointer type and no region in
it. That defeats the handle checks of items 4, 5 and this one at once. A
mismatched signature was caught only by accident, and then as a raw cranelift
"signature is incompatible with previous declaration" dump rather than a
diagnostic.

`E0370` refuses it now, naming the builtin that owns the symbol, checked against
the ABI table itself (`aurora_abi::builtin_owning_symbol`) so it is complete by
construction rather than a list somebody maintains. `linkonly` rows are the
deliberate exception - they exist so that an `@extern` declaration CAN bind them -
and they are excluded at the table rather than in the pass. The rule lives in
`aurora-check` so `aurorac check`, `run` and `build` agree about the same
program. 7 tests (`crates/aurora-check/tests/extern_symbols.rs`), 4 refusals and
3 controls - a foreign symbol, a `linkonly` row, and an ordinary bodied function
named after a runtime symbol - so the pass cannot pass by refusing everything.
Proven by mutation: removing the call leaves the 4 refusals RED and the 3
controls GREEN.

With that closed, the claim holds: there are now no raw pointers in the surface
language.

8 tests, including that a reused slot refuses the old handle and that a handle
does not resolve on another thread.

Two more out-of-bounds reads fell out of the same change. `net_set_bot_input` and
`net_set_bot_state` took the blob as a raw pointer and read `INPUT_MAX` /
`STATE_MAX` floats from it REGARDLESS of how long it actually was, so a game
passing a blob shorter than the netcode's own buffer had the remainder of the
read come from whatever followed it in the heap. Bounded by the blob's own length
now.

The netcode's own test sims had to change with it: seven hand-written `extern "C"`
stand-ins for a game's sim cast their two arguments straight back to raw
pointers. They go through `f32_load`/`f32_store` like the compiled Aurora code
they stand in for, which also means they now exercise the checked path. The suite
caught every one of them.

### 10. `panic!` cannot cross `extern "C"`
A panic crossing that boundary is `panic_cannot_unwind`: the process aborts with
a Rust backtrace, and the one sentence saying what the program did wrong is
exactly what gets buried.

There is already a house answer - `fatal()`, which flushes stdout (buffered,
where stderr is not, so the message would otherwise arrive before the output it
refers to), prints, and exits 101. Its own doc says "there is one way to die, and
it is this".

Three places were not using it. Surveyed with two independent instruments -
brace-depth tracking and nearest-enclosing-fn - which agreed:

- `query_end`'s `assert!`, the site this item named
- `stale()`, which printed and then `abort()`ed: no stdout flush, and a core dump
  where an exit code was wanted
- `blob_fault`, which I had just written the same wrong way

All three go through `fatal` now. Everything else the survey turned up was the
word `panic!` inside a doc comment explaining why not to use it.

**AND THE SURVEY WAS THE WRONG INSTRUMENT.** Both of its "independent"
instruments were text searches for the WORDS `panic!` and `assert!`, so they
agreed with each other and missed every abort that panics through slice
indexing, `.clamp`, or an allocation - which is most of them. Reproduced
afterwards, all `exit 134` with `failed to initiate panic, error 5` and no
message: `navmesh_build` and `phys3d_add_trimesh` on an out-of-range triangle
index, `scene_save` after any despawn, `f32_blob` and `region_named` on a large
argument, and 34 codegen `special` rows on a short call.

Replaced with a BEHAVIOURAL instrument, generated from the ABI table so a new
builtin is covered the day its row lands rather than the day somebody remembers:

- `crates/aurora-codegen/tests/builtin_arity_guard.rs` - every Aurora-visible
  builtin called with zero and with one argument; the compiler must answer, never
  panic. Started at 34 panics.
- `crates/aurora-runtime/tests/host_bounds.rs` - the hostile-argument half at the
  runtime boundary, asserting exit 101 WITH the `panic: ` prefix and the wording
  of the diagnostic, so a SIGABRT cannot satisfy it.

Also added, because `assert(cond)` can only ever say "assertion failed" and a
library needs to name the value that broke the invariant: `assert_msg(cond, msg)`
and `fatal(msg)` as ABI rows, both going out through `fatal()`.

---

## IN FLIGHT
### 4. ECS storage and generational entity handles
`HashMap<(entity, component), Box<[u8]>>` - one heap allocation per component per
entity, one hash lookup per component per entity per query - replaced with dense
CHUNKED columns and a `Vec`-indexed entity->row map. Chunked so an address handed
out earlier is never moved by a later insert.

Entity ids are `(generation << 32) | index`:

- slot reuse yields a different id (`first = 0`, `second = 4294967296`) - proven
- stale use ABORTS with a diagnostic naming index and generation - proven
- `entity_alive(e)` is the escape hatch, deliberately a question you must ask
- slots RETIRE at the end of the generation counter instead of recycling, so
  reuse detection is exact rather than astronomically probable. One leaked slot
  per four billion reuses, traded for an unbounded class of silent corruption
- `world_clear` BUMPS generations rather than resetting, preserving the existing
  promise that an id held across a clear names nothing - proven

Perf so far: 265 -> 205 us/frame for 5000 entities x 2 components. **A 23%
improvement, not the 10x predicted** - because the storage was never the cost.
See 15.

---

## OPEN - correctness

### 5. Resource handles are not generational - MOSTLY WRONG AS WRITTEN
The claim was "only ENTITIES are generational; free an image, allocate another,
and the old handle silently names the new one - same for physics bodies, models,
audio". Read the tables instead of the note and most of that is not true:

```
resource     generational  typed key         has a free
entity            yes      -                    yes
json              yes      SlotMap<JNode>       yes
phys2d body       yes      Body2                yes
phys3d body       yes      Body3                yes
model             yes      ItemId               yes
image             NO       raw i64              yes
sound             NO       raw i64              none
f32_blob      raw POINTER  raw i64              yes
```

`aurora_slot::SlotMap` already exists and already does (index, generation) with a
typed key; five of the eight use it. What is actually left:

- **`f32_blob` is a raw pointer with a deallocator**, so it is the one genuine
  dangling-handle defect on the list. That is 8, and it is the sharp one.
- **image** never REUSES a slot - `image_open` always pushes - so a stale image
  handle cannot name a different live image. It reads a 0x0 tombstone and answers
  `-1`, silently, where an entity would abort with a diagnostic. Wrong in the
  loud-versus-silent way, not in the wrong-object way.
- **sound** has no deallocator at all, so nothing can go stale; it leaks instead.

The remaining work is therefore SMALLER and different in kind from what this item
said: give `f32_blob` a real generational key, make a stale image handle loud
rather than `-1`, and give sounds a deallocator. Not "point everything at one new
slot map" - that map exists and is already used.

**All three are done now.** `f32_blob` became a generational key under item 8;
images and sounds are `SlotMap`s here, modelled on it.

What the re-read of the tables did NOT find, and a probe did, is worse than the
original claim:

**A ZEROED `i64` WAS A VALID IMAGE HANDLE AND A VALID SOUND HANDLE.** Both tables
were push-only `Vec`s, so the first image opened was handle 0 and the first sound
loaded was handle 0 - and any uninitialized or default-zero field therefore named
it. Measured: `image_open(...)` printed 0 and `image_width(0)` printed 320, the
real width; `load_sound(...)` printed 0 and `play_sound_handle(0, 100)` played it.
`aurora_slot::Key::from_i64` rejects generation 0 for exactly this reason, and a
raw `Vec` index cannot.

**The image side: loud instead of `-1`, and the leak that bought it.** A freed
image answered -1 from every accessor and the program ran on - measured, after
`image_free(a)` returned 1, `image_width(a)` and `image_pixel(a, 0, 0)` were both
-1 and the process exited 0; the same mistake on an entity aborts with a
diagnostic and exits 101. Every accessor aborts now through `image_fault`, and
`image_alive` is the escape hatch. A question about the PICTURE - a point outside
it, a region that does not fit - still answers -1, because that is a real question
with a real answer, and the reject-rather-than-clamp contract is untouched.

Liveness also stopped being encoded as `width > 0`. The old table never reused a
slot, which is how it kept a stale handle from naming a live image - at the cost
of a 0x0 tombstone per free, measured at ~26 bytes per open/free cycle over 20,000
cycles, growing without bound. A generation keeps the promise and reuses the slot,
and the test asserts it exactly rather than by watching RSS: a handle packs
`(generation << 32) | index`, so 200 open/free cycles must leave the low 32 bits
unchanged and must never reissue a handle.

**The sound side: a release, and counters that stop agreeing with the bug.**
`load_sound` had no deallocator at all and never deduped - measured at 85.8 KB per
load of one 44 KB wav, exactly linear over 1 / 400 / 1200 loads, and 54.1 MB per
reload of a real 34-file bank. It is reached by ordinary game code every frame.
`sound_free` and `sound_alive` exist now; `-1` stays the single documented silent
no-op and every other unresolvable handle aborts.

And the audio counters were measuring the wrong thing. `record_sound_play` ran
BEFORE the handle was resolved, so `play_sound_handle(9999, 100)` took
`audio_plays()` from 1 to 2 and `audio_last_sound()` to 9999; `play_music(4242,
100)` gave `music_now() = 4242` and `music_starts() = 1` for a bed that was never
loaded. Those queries exist to tell "the fight played twenty-six sounds" from "the
assets were never staged and the game ran in silence" - so a check built on them
agreed with the exact failure it was written to catch. Every one of them moves
only after the engine has the samples. Freeing the current bed clears
`music_now()`, or it would keep naming a handle that resolves to nothing.

**The `Home` column, which is how a system reached any of this in the first
place.** `load_sound`, `play_music`, `play_ambience` and `music_stop` were
declared `Home::Shared` while every one of them reaches a `thread_local!` that no
`ParWorld` cell routes, so `E0204` let a system call them from a worker. Measured:
main loaded a wav and got handle 0, a system in a two-system parallel layer loaded
the SAME wav and also got 0 - two different sounds both called 0, the worker's copy
unreachable and unfreeable; and a system calling `play_music(bed, 100)` left the
owner's `music_now()` at -1 and `music_starts()` at 0, reporting success. All four
are `owner` now. `aurora-abi`'s `HOME_REASONS` pins the `Home` of every audio and
image row together with WHICH STATE it reaches, and a new row in those families
with no entry fails the test - which is how the four got there.

STILL OPEN, found while writing that pin and not this item's to fix: **`Home` has
two variants and there are three categories.** `ParWorld`'s own comment names them
- routed simulation, frontend (`owner`), and "per-thread ON PURPOSE" (the query
stack, the frame arena). The six `f32_*` blob rows are the third kind: the netcode
legitimately calls `f32_load` from the NET thread on its own lent blobs, and
`crates/aurora-runtime/tests/f32_blob.rs` already pins that a handle does not cross
threads. So they are neither honestly `shared` (the batch does not share `BLOBS`
with its workers) nor honestly `owner` (the net thread is not the owner).
Consequence today: a system calling `f32_blob()` on a worker silently gets a
private, unreachable, unfreeable table - the `load_sound` failure again. A READ of
somebody else's handle now faults loudly through `blob_span`, so only the allocate
case is silent, and no shipped `.aur` does it (`examples/netcode.aur` and
`examples/mp_shooter3d.aur` use blobs in plain functions passed to `net_sim`). The
fix is a third `Home` variant that `is_owner_only` also refuses - NOT a `ParWorld`
cell, because routing blobs would let two workers write one blob and the section
6.2 access-set theorem covers components, not blobs.

### 6. Handles are untyped `i64`
Measured:

```
image_width(a physics body handle) = -1     // compiles, runs
body handle + 1000 = 4294968296             // arithmetic on a handle
```

`-1` is a LEGAL answer every caller already handles - the same silent shape as
the boss that had no collider for the life of the process. Generations say "this
slot is current"; they never say "this is the right kind of thing". Needs
distinct types with no arithmetic and no int cast.

This one stands. The Rust side already has typed keys (`Body2`, `Body3`,
`ItemId`, `Key<JNode>`); the SURFACE LANGUAGE flattens every one of them to `i64`
the moment it crosses the ABI, which is where the confusion becomes possible. The
type has to exist in Aurora, not only in the host.

### 9. Refs to locals - ANSWERED, and it was the wrong suspect
Three attempts to break a returned `&T` to a local failed, using the method that
reliably corrupts a closure. That was an absence of evidence; here is the
evidence of absence, and the thing the item was actually looking for.

**A returned `&T` cannot dangle, because it was never a reference.** `ty_to_cty`
maps `&T` and `&mut T` to `T`'s own representation, so outside a parameter the
marker means nothing at all: a `-> &mut T` return goes through the sret epilogue
as a COPY and a `&mut T` struct field is an inline nested aggregate. Measured on
`target/release/aurorac`:

```
fn passthru(p: &mut P) -> &mut P { p }
let r = passthru(&mut b); r.x = 99      ->  b.x is 1     (spec: 99)

struct Holder { p: &mut P, tag: i64 }
let h = Holder { p: &mut a, .. }; h.p.x = 99
                                        ->  a.x is 1     (spec: 99)
```

The signature promised sharing and the machine performed copying, with nothing
at either end to say so. That is a wrong answer in its own right, so it is not
"safe" - it is a different bug wearing the first one's clothes.

**FIXED: `E0323`.** `&T`/`&mut T` outside a parameter or `self` is now a compile
error - a return type, a struct/component field, an enum variant's field, an
array or tuple element, a `fn(..) -> &T` type, and a `const`. The two positions
that DO share are left alone and have their own accept-side tests: a `&mut`
parameter aliases correctly (`poke(&mut a)` then `a.x` reads 42), and so does a
`let` bound straight to `&mut x` (`let r: &mut P = &mut b; r.x = 99` leaves `b.x`
at 99). Verified safe to add before adding it: no `.aur` file in the repository
returns a reference or declares one as a field, and
`every_example_is_still_accepted` now checks that on every run.
`crates/aurora-check/src/refs.rs`, tests in
`crates/aurora-check/tests/slices_and_refs.rs`. Proven by mutation: refusing a
`&mut` PARAMETER too turns two accept-side tests red and nothing else.

**OPEN: the real "ref to a local" is `dyn Trait`,** and it is item 1's escaping
closure in a third costume. `Cty::Dyn` is a 16-byte `[data_ptr, type_id]` fat
pointer whose data_ptr names a caller-frame aggregate, and the sret epilogue
copies the PAIR verbatim, so the pointer outlives what it points at. Measured,
`.fleet/scratch/codegen-values/dyn2.aur`:

```
let s = make(54321)      // returns dyn Speaker built from a local Cat
let _ = scribble()       // one unrelated call
s.speak()                ->  140121409812528      (spec: 54321)
```

And `coerce_to_dyn` is applied at exactly ONE syntactic position - call
arguments - so a return, a struct field, an array element or an annotated `let`
reinterprets the concrete value's first 16 bytes AS a fat pointer:
`fn forge(a: i64) -> dyn Speaker { let c = Cat { hp: a, tag: 99 }; c }` answers
`0` (dyn3.aur), `struct Party { one: dyn Speaker }` answers `0` instead of `777`
(dyn7.aur), and with a tag matching a real impl the same shape SIGSEGVs on the
address it was handed. `aurorac check` says "no errors" on all of them, because
`TypeKind::Dyn` converted to `Ty::Error`, which unifies with anything.

Half of that is now closed: `Ty::Dyn(String)` is modelled in `aurora-types` and
unifies only with the same trait object. The rest is one file and is written up
in full in the codegen-values journal: make a trait object a VALUE - tag slot
plus inline payload sized to the largest impl, exactly `Cty::Enum`'s layout - so
every existing copy path carries it and there is no pointer left to dangle;
coerce at EVERY position; and make `tr_dyn_call`'s unmatched-tag arm die through
`fatal()` instead of inventing a zero.

**The enumeration, so the next auditor does not re-run these three attempts.**
Every value shape that can carry a pointer: `str` (interned, immortal, safe),
a closure (E0320), an aggregate (copied at every binding, carries no outside
pointer), `&T`/`&mut T` (E0323 - a parameter form), `[T]` (E0321/E0322 - item 27),
and `dyn Trait` (open, above).

### 11. The scalars beside the pointers, and the two paths that supply a pointer
**This item was pointed at the wrong thing.** It read "host functions take raw
pointers from codegen, not systematically checked", and a survey of all 537
`extern "C"` functions in `aurora-runtime` says the pointers are the sound part:
89 of them take a pointer parameter, all 89 are `unsafe`, all 89 carry a
`# Safety` section, zero exceptions, and the six families are sound BY
CONSTRUCTION -

- **A** (59) `(*const u8, len)` = an Aurora `str`. Codegen's `str_arg` refuses
  anything that is not `Cty::Str`, and since item 7 the bytes are interned and
  immortal, so the pointer is live and the length is non-negative by
  construction.
- **B** (16) `out: *mut i64`. Every site is `alloc(b, env, 2)`, a two-slot stack
  slot generated by the `text` dispatch from the table rather than by hand.
- **C** (7) numeric array `(data, n)`. `n` is the array TYPE's element count and
  every Aurora slot is 8 bytes, so `n*8` cannot exceed the buffer.
- **D** (3) codegen-built address tables (`query_begin`, `run_parallel`,
  `run_fixed`) - `internal` rows source cannot reach.
- **E** (2) a closure `[fn, env]` stored past the call (`net_sim`, `net_serve`) -
  enforced by E0320, re-proved live.
- **F** (1) `store_component(e, tid, ptr, size)`, consistent within a process.

What is unchecked is **the SCALARS travelling beside those pointers** - indices,
lengths and sizes, which come from Aurora source and were used to index host
buffers with nothing looking at them - and **the two paths that let something
other than codegen supply a pointer at all: a FILE (`scene_load`) and a
DECLARATION (`@extern`)**. Reworded here rather than left as it was, because as
written it sends the next reader to audit the pointers again and find nothing.

Closed so far, each with a repro that failed first:

- `navmesh_build` and `phys3d_add_trimesh` never compared a triangle index
  against `vcount`. Nine vertex floats and `[0, 1, 999]`, ordinary Aurora with no
  `unsafe`, aborted with `failed to initiate panic, error 5` and no message.
  One shared primitive (`aurora-runtime/src/bounds.rs`) validates the whole index
  buffer before a vertex is read and goes through `fatal()` naming the triangle,
  the corner, the index and the vertex count. Both `# Safety` sections corrected
  in the same change - they promised only pointer validity while the body used
  caller-supplied values as INDICES.
  `crates/aurora-runtime/tests/host_bounds.rs`, each refusal paired with the
  legal-mesh control.
- `@extern` could re-declare any runtime symbol: see item 8.

### 12. Nothing had run under a sanitiser
valgrind is not installed on this box; nightly IS, so ASan and LSan are
available. There are two halves to this and the second is the one that matters.

**The gate**: `tools/asan.sh` runs `aurora-runtime` and `aurora-codegen` under
`-Zsanitizer=address` in **its own `CARGO_TARGET_DIR`** - never `target/`,
because `-Zsanitizer` is a `RUSTFLAG` and setting it in the shared directory
changes every crate's fingerprint and makes the next ordinary `cargo test`
rebuild the world. Two passes (errors, then leaks), symbolizer wired, non-zero
exit on any report or any binary exiting non-zero, and nothing whose status
matters is piped. Documented in `CONTRIBUTING.md`.

**Why a green run would have been a lie without the second half**: 245 tests
across 26 binaries produced ZERO reports at the same time as the region arena was
measurably filling a live `#frame` value with `0xDE` (item 25's arena, see
below). A sanitiser cannot see inside a bump allocator - the region `Arena`, the
`VStack` and the ECS `Store`'s chunked columns are each one large `Vec<u8>`, so
an overrun from one slot into the next, or a read of space `region_release` gave
back, is an access INSIDE a live object. All three therefore poison and unpoison
their own ranges through one shared primitive,
`crates/aurora-runtime/src/asan.rs`, which compiles to nothing without the flag.
"ASan was clean" is a proxy for proof until that instrumentation exists.

**And the instrument was proved by being RED first, on its own author.** The
very first `tools/asan.sh -k region_arena` after the instrumentation landed
reported

```
ERROR: AddressSanitizer: use-after-poison   READ of size 256
  crates/aurora-runtime/tests/region_arena.rs:126
```

a read of arena space `region_release` had just given back - in the region test's
own control, which proved the release by looking for `0xDE` in the released
bytes. Nothing could see that read before, because the arena is one live
`Vec<u8>`. A control may not read released memory once the allocator is
instrumented, so both such controls now prove the release BY ADDRESS (the next
allocation comes back exactly at the mark), which is stronger and holds either
way; the byte check is kept for uninstrumented builds behind
`aurora_runtime::asan_visible()`. Second run: 0 reports, both passes,
`asan.sh: GREEN`. A gate that has been seen red for a real reason and then green
is the thing item 12 asked for; "245 tests, 0 reports" was not.

One thing still blocks full coverage and is recorded rather than glossed:

- the JIT emits 32-bit PC-relative calls and cranelift `unwrap()`s the `i32`
  conversion, so under ASan `examples_lower` dies with
  `TryFromIntError(NegOverflow)` 3/3 while the non-ASan binary passes 2/2. It is
  a latent layout dependency, not a live crash, and while it stands no sanitiser
  can see the codegen path at all. The fix is a `JITMemoryProvider` that maps
  code within +/-2 GiB of the runtime's own text by construction, plus a
  `ModuleError` in place of cranelift's `unwrap`. NOT DONE.

The `JITModule` leak that stood beside it has a FIX LANDED BUT UNPROVEN, and the
earlier wording here ("IS fixed") was an overclaim - corrected after a verifier
went looking for the evidence and found none. `Jit` owns the module and frees it
in `Drop` via `JITModule::free_memory`, and `entry_ptr` now returns a borrowed
`Entry<'jit>` so "no function address may outlive the Jit" is a type rule rather
than a comment. What does NOT exist: any test naming `free_memory` or the module
leak (grep of `crates/aurora-codegen/tests/*.rs` and `src/tests.rs` finds
nothing), any post-fix LSan number, and any mutation. Only the BEFORE number
survives - LSan named `build_inner` in 169 leak stacks, 1.9 MB, in
aurora-codegen's own lib test binary.

The AFTER number cannot be produced right now either, because aurora-codegen
dies under ASan (item 12's own remaining work), so the leak check has nothing to
run in. A fix with a before-number, no after-number and no test is exactly the
shape this file exists to refuse, and it stays written down that way until one
of the two arrives.

Beside it, `Entry<'jit>` does not fully carry the Drop's stated obligation: the
runtime deliberately keeps calling compiled functions through paths the lifetime
does not reach, so "no compiled function is called afterwards" is enforced by
convention there, not by the type.

### 13. Exhaustive `match` is absent - FIXED
`EnumDecl` exists; typeck infers arm types and nothing errors on a missing
variant. "A match that forgets `Ready` does not compile" is not true today, and
the phase model in the poly-souls spec depends on it.

**It is true today.** A `match` covering two of three variants is refused:

```text
error[E0318]: non-exhaustive `match` on `Phase`
3 |     match p {
  |     ^^^^^^^^^ `Phase::Done` is not covered - add an arm for it, or `_`
```

The diagnostic names the uncovered variant and both ways to satisfy it, and both
work: covering all three arms checks clean, and so does the `_` it suggests. That
control is the point rather than decoration - a pass that had simply broken
`match` would also refuse the two-arm program.

Enforced by `crates/aurora-typeck/src/exhaustive.rs`, with 22 tests in
`crates/aurora-typeck/tests/exhaustive_match.rs` whose header holds the same
line: "The CONTROL half is not decoration. Widening a checker is how it starts
refusing correct programs, and this pass could pass every RED test by refusing
every `match` in the language".

Unlike item 1, this entry made ONE claim rather than listing several programs, so
there was no untested half hiding behind the stale status. Checked, because item
1's stale status was hiding exactly that.

Still open: exhaustiveness for nested patterns, tuple payloads and guards was not
probed here - the suite's breadth suggests it is covered, but that is the suite's
claim rather than a measurement made when this status was corrected.

---

## OPEN - performance: per-item where a batch belongs

A host call costs **~21 ns**, measured. Iteration alone is 7 ns/entity; each
component access adds 21 ns. So any loop doing N per-item host calls costs N x
21 ns, and every one of these is a batch form that has not been written.

The precedent is already in the table and already documented as the right
instinct: `fill_rect_alpha` is a span fill rather than a prelude loop over
`pixel_alpha`, because "a full-width HUD plate is tens of thousands of pixels
EVERY FRAME". `image_mean_luma` and `image_diff` are batch reductions.

### 14. `get_component` per entity per component - FIXED
### 15. `query_entity` per entity - FIXED
`query_begin` now builds the entity list AND one pointer per match per required
component in a single pass; `query_entities` / `query_col` hand the compiled loop
those array bases, and the body does two loads. Per-frame host calls for a
two-component query went from 15,000 to three.

Measured, 5000 entities:

```
                     before      after
iterate only          35us       20us
+ 1 component        140us       20us
+ 2 components       265us    60-80us
```

Correctness re-verified after the rewrite: `!T` filtering, `attach`/`detach`, and
NESTED queries (the real risk with cached pointers - an inner frame must not
disturb the outer loop's arrays).

Safe against growth mid-loop because the columns are chunked: an insert can never
move a row whose address was handed out.

**That last sentence was true and it was not enough, which is what made it
dangerous.** Growth was safe; SHRINKING was not, and "attach/detach verified"
meant verified between loops, never during one. See 23.

### 16. `image_pixel(img, x, y)` per pixel

**THE HEADLINE NUMBER ABOVE WAS A PROJECTION AND IT IS WRONG.** It assumed the
generic ~21 ns host call. Measured, on `target/release/aurorac` (asserted newer
than the runtime and the ABI table), three runs each:

```
                                        release            debug
921,600 image_pixel calls       4.57 / 4.31 / 7.81 ms   43.2 / 41.1 ms
the same loop, no host call     0.24 / 0.23 / 0.82 ms    0.29 / 0.28 ms
192,000 samples (stride 2)      1.21 / 1.22 / 1.98 ms
```

So a release host call is 4.4-7.6 ns and a debug one is 44 ns, and the gate runs
the RELEASE binary. The real cost of a full-frame scan is 4.3-7.8 ms, not 19, and
of the sampling set a game actually uses, 1.2-2.0 ms. The saving is real but it is
about 3 ms, not 19 - said here so the next change is not justified by a number
that does not survive measurement.

**The argument that does survive is the DEFECT one.** A hand-rolled counting loop
answers 0 for a box that is wholly off the frame, which is indistinguishable from
"the thing I was looking for is not there". A game's marker check read exactly
that and concluded the marker had not been drawn; its sibling loop, doing the same
job twenty lines away, guarded the case. Two copies of one job, one of them
guarded.

So the fix is one general batch reduction, not a faster loop:

* `image_samples(img, x, y, w, h, step)` - the size of the clipped sampled set,
  O(1). This IS the guard the loop forgot, and it is the denominator that makes
  "found none" different from "looked at nothing".
* `image_count_where(img, x, y, w, h, step, planes)` - `planes` is a flat array of
  `(wr, wg, wb, t)` quads and a pixel counts when `wr*r + wg*g + wb*b > t` for
  every quad. One data-driven predicate rather than a named counter per question:
  measured at 0.148 ms against 0.146 ms for a hand-specialised counter at the same
  stride, so the general form is free and the predicate becomes DATA.

Three rules, each measured rather than assumed:

* **counts CLIP, means REJECT.** A marker box hangs off the frame edge on purpose
  and the loop counts the part that is on - measured, 625 of the 2401 samples a
  49x49 box centred at the corner visits. `image_mean_luma` and `image_diff` still
  refuse, because a mean over a clipped rectangle is a mean with a silently
  different denominator.
* **the clip preserves sample PHASE** (`x0 + k*step`). Snapping the origin to 0
  would sample a different set and move every threshold already tuned against a
  hand-written loop.
* `-1` is "I could not answer", `0` is "I looked and found none".

`image_mean_luma` and `image_diff` are re-expressed on the same traversal with
their signatures unchanged - a superset, not a fork, so the region rule and the
stride rule are one fact instead of three copies.

NOT DONE, and said plainly: **no rayon and no SIMD.** The real sampling set costs
0.19 ms scalar. And row-slicing over indexed access measured 0.754 ms against
0.768 ms over 921,600 pixels, so the bounds check is predicted away and that
micro-optimisation is not where the win is - the win is removing the FFI crossing.

Side finding for item 21: every batch reduction in the runtime is a plain
per-pixel loop compiled at opt-level 0 in a debug build, so it loses almost all of
its advantage exactly where the advantage is claimed. `image_diff` over a full
frame costs 38.8-41.6 ms in debug, against 43.2 ms for the per-pixel loop it
replaces; in release the same two are 1.9-2.6 ms and 4.3-7.8 ms. There is no
`[profile.dev]` override, so the `image` crate is opt-level 0 too.

### 17. `r3d_clip_joint_world` / `r3d_joint_world` per joint per axis
`pose.aur` sweeps 80 joints x 3 axes x 2 clips per comparison. 13 call sites for
`r3d_joint_world`, 7 for `r3d_clip_joint_world`.

**THE COST MODEL THIS ITEM WAS FILED WITH WAS WRONG BY ABOUT 500x, AND IT ARGUED
FOR THE WRONG FIX.** It was taken from `clip_joint_global`'s own doc comment:

> Only the chain from the root to `joint` is resolved, so the cost is the depth
> of that chain and not the size of the skeleton.

That sentence was never true of the function it sat on. `sample_locals` walks
every channel of the clip and builds an n-element pose BEFORE anything is
resolved, so a 70-bone rig paid for 70 joints whichever one was asked about; the
chain-only resolve saved a fraction of the smaller half. A per-joint-per-axis
sweep was therefore not "N cheap chain walks" - it was **one full pose evaluation
of the entire skeleton per FLOAT returned**. Reading a 70-bone rig's positions
completely cost 210 whole-skeleton poses to produce 210 numbers, and its
orientations 630 more. The doc is corrected where it lived, and this is recorded
here because the number in an audit item is what the next person plans against.

**FIXED.** Four things, and none of them is a micro-optimisation:

1. **ONE whole-skeleton resolve.** It was written four times - `clip_joint_global`,
   `Anim::joint_global`, `locals_to_skin` in the renderer, and `Skeleton::globals`
   with its own `resolve_pose` in `aurora-asset`. Everything goes through the
   asset one now. That is also a memory-safety fix: the renderer's `resolve_global`
   was RECURSIVE and its only cycle guard was `Some(p) if p != i`, so a joint
   parented to itself was handled and a two-joint cycle `i -> j -> i` recursed
   until the stack ran out - a malformed asset could take the process down from
   three call sites, with no diagnostic. The asset resolve is iterative and guards
   with `chain.contains(&i)`. Pinned by
   `a_cycle_in_the_parent_chain_resolves_instead_of_overflowing`.

2. **Batch readers.** `Scene::joint_worlds` / `clip_joint_worlds` /
   `joint_bases` / `clip_joint_bases` answer about the WHOLE rig from ONE pose.
   The bases ship in the same change as the positions on purpose: batching
   positions and leaving orientations per-component would still re-pose the
   skeleton once per number for every caller that needs to know which way a socket
   points, which is every caller that places a weapon - and half a unification
   reads as done to whoever comes next.

3. **The `axis` parameter is GONE from the batch form**, which makes the axis-clamp
   defect beside it unspeakable rather than merely fixed. `(axis.max(0) as usize)
   .min(2)` answered about X for axis -1 and about Z for axis 7.

4. **A short `out` is `Err(needed)` and NOTHING is written** - never a prefix,
   because a prefix of a skeleton is indistinguishable from a shorter skeleton.
   `crates/aurora-render3d/tests/joint_batch.rs`, 5 tests, proves the batch agrees
   with the per-joint readers joint by joint and axis by axis, and proves the
   refusal (RED by mutation: making `write_worlds` truncate instead of refusing
   gives 4 passed / 1 FAILED).

**WHAT IS NOT DONE, and why.** The four BUILTINS that would expose the batch
readers to an Aurora program - `r3d_joint_worlds`, `r3d_clip_joint_worlds`,
`r3d_joint_bases`, `r3d_clip_joint_bases` - return arrays, and the shared
array-argument helper (`arr_arg`, item 27's work) is not landed yet. Writing a
fourth hand-rolled array block beside it would be the duplication this whole item
is about, so they wait. The Rust API, the shared resolve and the tests are done
and green; wiring is four `aurora-abi` rows and four `extern "C"` functions.

`r3d_joint_count` - the bound every joint index is checked against, and the one
fact about a rig a program could not previously ask for - is a plain scalar and
needs none of that. It exists as `Scene::joint_count` and
`aurora_window::imm_r3d_joint_count`; the builtin row is blocked only by
`aurora-runtime/src/lib.rs` being held elsewhere at every attempt.

### 18. `f32_load` / `f32_store` per float
The netcode sim-state blobs are read and written one float at a time.

**The performance premise as filed is weaker than it reads, and the API gap is
the sharp part.** Measured by DOUBLING the calls in an otherwise identical loop,
so loop overhead cancels rather than being estimated from a different control
loop, n = 5,000,000, three runs: `f32_load` 3.57 / 3.76 / 3.68 ns per call,
`f32_store` 3.67 / 3.50 / 3.84 ns. On a real hosted session a per-float pass over
a full 15,360-float world channel is 45 us to write and 33 us to read, against
0.98 us for a memcpy of the same floats and 6.66 us for a widening copy - so
33-45x on that channel, and about 4x on a 32-float state read. But a 32-actor
60 Hz host spends only 83 us per SECOND in these calls. Throughput is the second
reason here, not the first.

The first reason is that the two halves of one job did not compose: the netcode's
input builtin takes an ARRAY, its bot-state builtins take a BLOB, and nothing
converted between them, so every game wrote a per-float loop by hand - which is
exactly the loop a clamped negative index is dangerous inside.

**The blob half is done.** `blob_span(h, at, n, what)` is now THE one
resolution-and-bounds point for every blob access, single or bulk; `f32_load` and
`f32_store` are a span of 1 through it, so a single access and a bulk one cannot
disagree about a bound or about what the diagnostic says. On top of it:
`f32_fill`, `f32_copy` (the same blob allowed, overlap-safe in both directions),
`f32_read` / `f32_write` (the count comes from the ARRAY's type, so a caller
cannot ask for more floats than the destination holds) and `f32_blob_of`.

Nothing clamps and nothing truncates. A negative `at` or `n` is refused; a range
past the end is refused rather than shortened, because a short read that answers
fewer floats reports success either way, and that is how a game reads half a state
and believes it.

And `f32_blob(n)` goes through `fatal()` now. It was `vec![0.0f32; n]`, which
panics on capacity overflow - and a panic cannot cross `extern "C"`, so
`f32_blob(9223372036854775807)` died with SIGABRT, a core dump and a Rust
backtrace naming `raw_vec/mod.rs`. That is the class item 10 closed, and this was
the one place still breaking it. `try_reserve_exact` reports both capacity
overflow and a failed allocation as a value, so the runtime's one way to die
handles them; a negative length is refused rather than quietly yielding an empty
blob.

**REFUTED, recorded so nobody chases it again:** `Blob::parts` minting a
`*mut f32` from `Vec::as_ptr()` behind a SHARED `RefCell` borrow, and then writing
through it in `f32_store`, is NOT undefined behaviour. The identical pattern
(thread_local `RefCell`, shared borrow, `as_ptr() as *mut`, write through it) was
extracted and run under `cargo +nightly miri` with default Stacked Borrows and
again with `-Zmiri-tree-borrows -Zmiri-strict-provenance`; both printed the value
back with no diagnostic. The `Vec`'s buffer is a separate allocation reached
through a raw pointer, so the shared borrow does not cover it.

STILL OPEN, and not this item's owner's to take: `crates/aurora-runtime/src/netgame.rs`
clamps a negative index with `.max(0) as usize` at 71 sites, so a write to
`net_set_world(0, -1, 999.0)` lands on element 0 and a read of index -2 answers
element 0 - measured on a hosted session, against the same binary where
`f32_load(b, -1)` exits 101 with a diagnostic. The bulk `net_*_into` / `net_*_from`
builtins that would remove the hand-rolled loops belong there too, on top of
`blob_span`.

### 19. Every query allocates, and now builds pointer arrays too - FIXED
`query_begin` built a fresh `Vec<i64>` of matches per query per frame - and since
14/15, one pointer array per required component as well, plus the reverse index
24 needs. For 5000 entities with two components that is 10,000 pointer
computations and three allocations, EVERY query, EVERY frame, even when nothing
structural had changed.

A frame is retired into a pool on `query_end` and handed back out on the next
`query_begin` of the same SHAPE, provided `World::structure` has not moved.

What makes it worth doing is what that counter does NOT count. It counts
membership changes - spawn, despawn, clear, restore, a component row created or
destroyed - and a plain component WRITE moves no row and changes no match, so it
does not bump. Writing components is what systems mostly do, so the common frame
is a hit.

The invariant the whole thing rests on: a cached pointer is valid exactly while
`structure` is unchanged. Every path that creates or destroys a row bumps it
(`put` reports whether it created, `remove` whether it removed), rows never move
once created, and chunked columns mean growth moves nothing either. `world_clear`
empties the pool outright, because a level transition is precisely when holding
dead addresses buys nothing.

The frame is MOVED out and moved back rather than shared: the liveness bytes are
written during the loop, so exactly one owner is the honest model. The same shape
open twice at once - a query nested inside itself - simply misses and rebuilds.
And a frame that did NOT survive its own body (a loop that despawned something)
is dropped rather than pooled, because the world it describes is gone and the
liveness bytes it cleared went with it.

Ten tests: the invalidating events one at a time (spawn, despawn, attach, detach,
clear), the write that must NOT invalidate, the excluded set being part of the
key, a query nested inside itself, and a loop that despawns.

## OPEN - engine features the above needs

### 20. Run conditions - FIXED
`SysSched` was `After | Before | Stage`, so ordering could depend on other systems
and on nothing else. A pause, a menu, or a boss phase that disables a stage was
not expressible, and the only way to write one was an `if` at the top of every
system body - a branch on global state INSIDE a system, which is the shape the
purist-ECS spec bans.

`system s() stage(Update) run_if(cond)`. The condition is a zero-argument
function returning `bool`, re-read every time the system would be dispatched:
once per frame for a frame stage, once per simulation STEP for `FixedUpdate`,
because a pause that can only be entered and never left is not a pause.

Three rules, all `E0317`: no arguments, returns `bool`, and may not WRITE -
component writes, `attach` and `detach` all refused, because a condition runs
while the scheduler is deciding what to run and one that mutated the world would
change the answer for every system after it. A condition that names no function
is refused too, rather than left to the resolver, which only resolves
`after`/`before`: a system whose condition is a typo would otherwise never run,
silently.

Its READS fold into the system's access set, so the §6.2 proof still covers
everything the system can reach - a system whose condition reads what another
writes is ordered against it exactly as if its body had done the reading.

Conditions are evaluated on the thread dispatching the layer, BEFORE anything
reaches a worker: they are read-only by rule, so running them serially costs a
call each and keeps them out of the parallel section entirely. A lone conditional
system compiles to a branch rather than a one-element array. A zero address means
"no condition", so an unconditional system costs one compare.

Ten tests: five behavioural (does not run / runs / re-evaluated between
dispatches / unconditional systems unaffected / gated per fixed step) and five
refusals.

### 21. No debug/release distinction - FIXED

So "checked continuously in debug builds" had nothing to hang on, and
co-requirement checks had to happen at spawn.

FIXED, and this row was stale rather than the fix being new: `aurorac run` and
`aurorac build` take `--debug|--release`, `--release` is the default and wraps
arithmetic while `--debug` is unoptimized, verified, and aborts on overflow, and
`is_debug()` is a `Bool` row folded at compile time so `if is_debug() { .. }`
costs nothing in release.

The repro that failed before and passes now:

```text
$ aurorac run --debug   dbg.aur   ->  is_debug=true
$ aurorac run --release dbg.aur   ->  is_debug=false
```

Found while checking a spec that cited this row as its reason for checking
co-requirements at spawn rather than continuously. That reason no longer holds -
which is the cost of a status line going stale: it is read as a constraint by
somebody planning around it.

### 22. No wall-clock builtin - FIXED
An Aurora program could not time itself, so every benchmark in this audit had to
be taken from the shell around a whole process with a control program subtracted
to remove startup - which works for a benchmark and is useless for a game that
wants to know how long its own frame took.

`now_ms() -> f64`, monotonic from a single reading fixed at first use, so it never
goes backwards and a duration from two readings is never negative. `f64` because a
60Hz frame is 16.67ms and a system taking a tenth of that has to be measurable.

Documented as WALL CLOCK, which nothing replicated may depend on: two peers read
different numbers, and the netcode's determinism is what lets a client predict.
Time a frame with it, drive a simulation with the tick.

Three tests, including that twenty thousand consecutive readings never decrease.

---

## Found by auditing the fix for 14/15

### 23. A removal moved a row out from under an open loop - FIXED
The batched columns hand the compiled loop one pointer per match, computed once,
and the loop uses them for the whole body. `Store::remove` was a SWAP-REMOVE: it
copied the last row into the hole to keep the column dense. So any removal during
iteration moved a live entity's bytes under a pointer the loop was still going to
use.

`despawn(e)` inside `for (e, m) in query<Entity, &mut M>` is the most ordinary
line in a game. Measured, four entities holding 1, 2, 4, 8, the first killed from
inside the loop and the rest multiplied by ten:

```
                                        got   want
despawn inside the loop                  68    140
detach inside the loop                   68    140
a loop visiting an entity it killed      15      7
spawn inside the loop                    ok     ok
```

68, not 140, because the last entity's bytes were moved into the dead row: it
kept its 8, and the ten-times value was written past the end of the live rows.
Silent - no null, no abort, no implausible number.

Two things were wrong and both are fixed:

- **Rows now stay put.** `remove` vacates in place and pushes the row on a free
  list that `put` reuses before the column grows. An address handed out is never
  invalidated by another row's removal, which is what the design already claimed
  and only half delivered.
- **A dead entity is not visited.** Each open query frame carries one liveness
  byte per match; `despawn` and `detach` clear it, in O(1) through a reverse
  index, for every open loop that selected on what was lost. The compiled loop
  loads the byte and skips - no host call, because a host call per entity is
  exactly the cost `query_col` removed.

Nothing is ever ADDED to an open frame: a match set is decided when the loop
opens, which is what makes spawning during iteration harmless, and only loss of
qualification needs handling.

**`world_clear()` was the same defect wearing the comment of the design before
it.** It DROPPED the open query frames, which was right when the loop asked
`query_entity(i)` per iteration and got -1 once the set was empty. Since the
matches became arrays the loop indexes directly, dropping them freed memory the
compiled loop still held pointers into - a use-after-free in the one builtin
whose entire job is a level transition. The frames stay now and every match in
them is marked dead, so the loop skips out, which is what the old comment
promised and is now what happens. Proven both ways: 5 tests pass, and putting
`q.clear()` back kills the process with SIGABRT.

Also fixed here, found while auditing what a cached query would need: `structure`
was bumped by spawn, despawn and clear, but NOT by `restore`, nor by a component
row being created or removed - though its own comment claimed it was. A query
cache keyed on that counter would have served stale match sets. Attach and detach
bump it now, and a plain component WRITE still does not, because it moves no row.

### 24. `?&T` in a compiled query dereferences null - FIXED
`query_begin` builds a column per REQUIRED component; codegen emits a load for
every bound term including optional ones, and `query_col` answers 0 for a
component the query did not require. The loop then loads from a small absolute
address.

```
for (a, b) in query<&A, ?&B> { ... }    ->  SIGSEGV
```

The interpreter binds unit when the component is absent and runs it correctly, so
this is the third place the two backends disagree and only the interpreter was
right - after `!T` and `attach`.

REFUSED at check time with `E0316`, and that is the answer rather than a holding
position. Building optional columns would stop the load from faulting and move
the crash to the first field access, because there is nowhere for the program to
go: typeck already calls the binding's type `Option`, and the AST has no
`Option`, no `match` and no narrowing to give it one. The error names the form
that says the same thing and is checkable today - one query with `&T`, one with
`!T` - which is also the shape the purist-ECS spec prescribes, since branching
inside a system on what an entity happens to carry is the thing that spec bans.

If optionals do arrive, they arrive with 13 (exhaustive `match`), and then this
error is what points at them. Nothing in the tree used `?&T`: one parser test,
which parses without checking.

### 25. `#frame e` was documented as allocating, and did not compile at all - FIXED
Found because interning left `frame_alloc` and `Arena::alloc` dead: after 7, the
`#frame` arena had no producer. Then the probe found something worse than a stale
doc - the two halves of the feature disagreed:

```
fn take(s: #frame i64) -> i64 { s }   ->  compiles, runs, answers 7
let a = #frame 5                      ->  "unsupported expression in JIT"
```

Codegen had no case for `ExprKind::Region` at all, so the expression form
typechecked, PASSED region-escape checking, and then failed in the backend.

**My first answer was to delete the arena and rewrite the docs to say regions
were checking-only. That was wrong, and the user said so.** "It has no producer"
is a reason to build the producer; deleting a documented language feature because
it did not work is the lazy answer wearing a principle's clothes, and it is
exactly what rule 12 - a missing engine capability is a task, not a constraint -
exists to stop.

What is there now:

- **`#R e` is a real allocation.** The value is built and copied into that
  region's chunked bump arena, and what comes back points there. For an aggregate
  that is the whole story, since an aggregate is already held by pointer: the
  annotation changes where it LIVES, from a stack slot that dies with the call to
  storage that lives until the region is reset.
- **`#R T` is the type of that pointer**, and which region it belongs to is a
  fact about the type - `aurora-check/src/regions.rs` enforces the outlives
  lattice on it, so the backend only has to put the bytes in the right arena.
- **`#frame [T; n]`** allocates the array; measured at 32 bytes for four `i64`s,
  indexed and read back.
- **Named arenas.** A region may have a parent, so `region_reset` on the parent
  takes its children with it - a subsystem gets its own bump space and its own
  reclamation without having to remember to do it.
- **`region_mark` / `region_release`** for lexical scopes: O(1), nests by
  construction, and mints no ids, where an arena-per-block-entry would grow one
  per iteration of any loop containing it.
- **Reset is EXPLICIT.** `region_reset(r)` replaces the invisible `frame_reset()`
  at `r3d_begin`. A program can now say when its frame data dies, and a hidden
  reset is how a dangling read becomes a mystery instead of a diagnostic.
  Released storage is poisoned, not merely rewound.

Measured end to end: `region_used(#frame)` goes 0 -> 16 for a two-field struct,
field access through the pointer answers 3 and 4, `#perm` allocates separately,
`region_reset(#frame)` returns it to 0, and the `#perm` value survives that.

**Lexical arenas.** `arena tmp { .. }` is a MARK on its parent region and a
rewind at the closing brace - two integers per entry, nesting by construction,
and a block inside a loop does not accumulate (measured: a thousand entries leave
nothing behind). It is released on every path out, including a `return` from
inside it, using the same unwind machinery an open query loop uses.

The first version gave each lexical arena a region of its OWN, which made
`region_used(#frame)` blind to it - the tests said so immediately, and a private
region also hides the space from the program that is paying for it.

**Named arenas.** `arena Physics : #level` is an item, in scope for the module,
and it DOES get a region of its own, because it has to outlive any one block. Its
reset follows its parent's. An arena name that is not in scope is a compile
error, not an allocation in some arbitrary region.

That found one more bug, in the reset cascade I had just written: it reset any
region whose parent happened to be EMPTY, so `region_reset(#frame)` wiped an
arena hanging off `#level`, and reading through a handle into it returned `0xDE`
poison. The test caught it as `-2387225703656530210`, which is exactly
`0xDEDEDEDEDEDEDEDE` - the poison earning its keep. It is a transitive
reachability walk now.

**And the arena syntax opened a hole in the checker that the arena tests could
not see.** `RegionChk::expr` had no arm for `ExprKind::Arena`, so the entire body
of an `arena tmp { .. }` was invisible to region checking:

```
outside an arena block:  E0410 #frame value stored inside a longer-lived #perm allocation
inside  an arena block:  []
```

That is worse than having no arena syntax at all, because the block is precisely
where region code lives - a program would have written its regions inside arenas
and been checked by nothing. Two arms (`RegionChk::expr` and `cons_expr`) fix it,
and the probe that found it is a permanent test with BOTH halves: if the
violation stopped being an error for an unrelated reason, an "inside" test alone
would pass by not looking. Proven by mutation: removing the arms fails exactly
those two tests.

The lesson is the one worth keeping. Every test written for arenas was about
whether the ARENA worked - allocation, release, nesting, early exit - and all of
them passed while the checker was silent inside one. A new syntax needs a test
that the EXISTING rules still apply inside it.

So every other `ExprKind` walker was audited for the same shape, by asking which
ones have a block-carrying arm and no `Arena` one:

```
regions.rs   RegionChk::expr, cons_expr   BLIND  -> fixed
escape.rs    E0320 escaping closures      BLIND  -> fixed, and much worse (see 1)
moves.rs     move checking                BLIND  -> fixed
walk.rs      query collection             already had one
typeck       already had one
interp       loud: "unsupported expression", which is honest - it does not
             implement regions at all, and says so rather than guessing
```

### 27. No dynamic array, so no `Vec<T>` - OPEN
The last item of the region directive is "`Vec<T>` allocatable in a region", and
it is two features with the region half being the easy one. Measured, not
assumed:

```
let n = 4; let a = [7; n]     ->  "array-repeat count must be a compile-time integer"
fn total(xs: [i64]) ; total([1,2,3])
                              ->  E0300 expected `[i64]`, found `[{integer}; 3]`
```

So: array lengths are compile-time only, and the SLICE type `[T]` parses and
typechecks as a distinct type that nothing can be converted INTO - which makes it
unusable rather than merely limited. `List<T>` in the stdlib is the workaround
standing in for both: a generic struct with a fixed `[T; 32]` and a length, so
monomorphisation works and growth does not.

The order is forced by that: a dynamic array needs a runtime-length allocation
and a fat `[ptr, len]` value with array-to-slice coercion, and `Vec<T>` is that
plus capacity and a growth policy. Region backing then falls out - the buffer
comes from `region_alloc`, so `#frame Vec<T>` dies with the frame reset, and
growth in a bump arena is allocate-new-and-copy, which is amortised O(1) in time
and wasteful in space in exactly the region that gets reset wholesale anyway.

**Step 1 - `[T]` as a real slice - is HALF DONE, and the halves are named here so
nobody assumes either one.**

*In, green, proven by mutation:*
- `InferCtx::coerce` in `aurora-types`, beside `unify` and the ONE place an
  implicit conversion is written down: `[T; N] -> [T]`, also under `&`/`&mut`,
  one direction only, everything else delegating to `unify`. `unify` itself is
  unchanged, so a slice and an array stay different types everywhere that is not
  a coercion position - which is what keeps the runtime length meaningful.
  16/16 green; deleting the array arm turns exactly 2 red.
  THE RULE IS IN; NOTHING CALLS IT YET. `coerce` has no callers outside its own
  tests - the checker reaches `unify` at one site, `expect()` - so no coercion
  position actually coerces today. Measured with the release binary, three of
  the four positions in the spec's §8.5 are refused with `E0300`: a function
  argument, a `let`, and a return from a `&[T; N]` parameter. That is the
  correct behaviour while the runtime representation is missing, because
  accepting them would type-check a program the backend cannot lower; it is
  recorded here because the bullet above says the rule is in, which is true of
  the RULE and reads like a claim about the conversion. §8.5 now says so too.
- The escape rules, `crates/aurora-check/src/slices.rs`. `E0321`: a slice may not
  be a struct/component field, an enum variant's field, an array or tuple
  ELEMENT, or a `const`. `E0322`: a returned slice must derive from a `[T]`
  parameter or a `&`/`&mut [T; N]` parameter. That second list is the part worth
  writing down - a BY-VALUE `[T; N]` parameter is not a safe source, because a
  parameter is a value and `compile_body` copies it into the callee's own frame,
  so a slice of it dangles at the return exactly like a slice of a local. And
  `str` is not a precedent for storing one: its bytes are interned, which is a
  property of the bytes, not of the two-slot shape.
  The pass looks through every value-forwarding form via
  `aurora_ast::forwarded_values` rather than keeping an eighth private copy of
  that list, and there is a test for each - `(a)`, `{ a }`, `unsafe { a }`,
  `arena t { a }`, both `if` branches, every `match` arm, `#frame a`, and the
  `return` forms - because E0320 was defeated by one pair of parentheses.
- `docs/01-grammar-and-types.md` §8.5.

*Not in, and it is all one file (`crates/aurora-codegen/src/lib.rs`):* the
runtime representation. `[T]` still lowers to `Cty::Array(elem, 0)`, so
`len(xs)` answers 0, `for x in xs` runs no iterations, and `xs[0]` aborts against
a bound of 0. `Cty::Slice(Box<Cty>)` as a 16-byte `[data_ptr, len]`, one
`ty_to_cty` arm, `emit_bounds_check` taking a `Value` length so array and slice
cannot drift apart, `arr_arg()` mirroring `str_arg()` so no builtin keeps a
private length rule, and sub-slicing `xs[a..b]` (which parses and typechecks
today and is then "unsupported expression in JIT"). The full design is in
`.fleet/journals/codegen-values.md`, and the permanent tests are written and
waiting at `.fleet/scratch/codegen-values/pending-tests-slices.rs`.

One thing to decide BEFORE writing it rather than after: an aggregate is a VALUE
(repo rule 15), so `let b = a` copies a `Vec`'s three slots and both then
describe the same buffer. That is either an aliasing footgun or a deliberate
`~T`-style ownership decision, and it is not something to discover from a test.

 That
is two features and the second is the easy half - Aurora has fixed arrays and NO
dynamic array type at all, so `Vec<T>` has to exist first.

### 26. Query checks run only inside systems - FIXED
`check_queries_and_schedule` walks `module.items`, skips everything that is not a
`System`, and only then reaches `check_query_aliasing`. A query written in a
plain `fn` is analysed by nothing.

The aliasing rule it enforces - a single query may not take `&mut T` and `&T` of
the same component, because that hands the body two pointers to one row with one
of them mutable - is not a statement about concurrency. It is true wherever the
query is written. So is the `?&T` refusal in 24, which needs the same walk.

One module-wide query walk, both checks hanging off it. It also fixes a smaller
thing in the same place: a query inside a helper that two systems both call was
walked once per system, so its one error was reported twice.

Proven by mutation: without the module-wide walk, 5 of the 6 tests fail; with the
old per-system call restored alongside it, only the duplicate-report one does.

## NOT A DEFECT - note: how this file nearly lost three of its own entries

Items 1's laundering hole, the walker audit and 27 were written, and then
destroyed by `git checkout -- AUDIT.md` run to clean up a one-line test edit in
the same file. No receipt, no error, 92 lines gone - while building the tool
whose entire purpose is that class of accident.

They came back from a `refs/fleet/snap` snapshot that `tools/fleet/guard.sh` had
taken minutes earlier, recovered out of `git fsck --lost-found` after the ref
itself was deleted. Both halves of the rule earned their place: back it up BEFORE
you revert, and never trust a command that prints nothing.

## NOT A DEFECT - note: the gate rule this class needs

A loop whose body is a single per-item builtin call is a batch form that has not
been written. Greppable, and it turns "we should batch that" into a property.

---

## The netcode against a hostile or lossy peer (28-38)

`crates/aurora-runtime/src/netgame.rs` and `crates/aurora-net/src/lagcomp.rs`.
Eleven findings, every one of them measured against a real host and a real
client over loopback before anything was changed. The permanent tests are
`crates/aurora-runtime/tests/net_hostile_peer.rs`, which forge datagrams BY HAND
rather than through the module's own encoders - a check that shares the bug's
source cannot see the bug.

They are ONE security model, not eleven patches, and half of it would have been
worse than none: a game that believes the host validates shots because the origin
is checked, while the reach still comes off the wire, is in a worse position than
one that knows nothing is checked.

### 28. A client accepted datagrams from any source address - FIXED
`Session::update` read `from` from `recv_from` and then called
`on_client_packet(&pkt)` without it; that function had no `from` parameter at
all, and `Session::join` never called `sock.connect(addr)`, so the socket was
unconnected and the kernel filtered nothing. Any machine that could reach a
client's ephemeral port was authoritative over its position, metadata, world
array, objects, kills and hit confirmations.

```
PROBE1 attacker=127.0.0.1:40129 client=127.0.0.1:50988
       before=2.3333330154418945  after=999  meta0=7.5
```

One hand-forged `TAG_SNAPSHOT` from an unrelated socket. Now `join` connects the
socket, so the kernel drops a foreign datagram before this process sees it - safe
by construction, since a future packet handler cannot forget it - AND
`on_client_packet` takes `from` and checks it, so the rule is readable as well as
enforced. `connect` surfaces ICMP port-unreachable as a recv error, so the recv
loop special-cases `ConnectionRefused` as `continue`: without that, a host that
blips would make the client abandon every datagram queued behind the notification.

### 29. Identity was a source address, with no handshake - FIXED
`ensure_client` admitted a new client on the first `TAG_INPUT` from an unseen
address and allocated a lobby slot immediately. Four symptoms, one root:

```
PROBE8  after 8 stray datagrams the host holds 9 players
PROBE8  real player rejected=true my_id=0        (an 8-slot lobby, locked out)
PROBE11 the same human is id 1 then id 2; the host now lists 3 players,
        with the ghost still at x=2.499999523162842
```

and, unmeasured but plain in the code, `TAG_LEAVE` and `TAG_INPUT` keyed on
`c.addr == from`, so a forged source address kicked or steered another player.

Identity is a 64-bit join TOKEN now. A datagram whose token is unknown must carry
a cookie the host can recompute for that address - SipHash keyed from the OS at
session start, so the host holds NO state for a joiner until the joiner has
proved it can receive where it claims to send from. A slot therefore costs a
completed round trip. A player whose NAT mapping moves keeps its id, its body and
its lag-comp ring, because the address follows the token rather than the other
way round.

The honest limit, stated because a security claim that overreaches is worse than
none: the token is sent in the clear. It stops an OFF-PATH attacker. An attacker
who can READ the traffic sees the token, and defending against that is a
transport's job (DTLS), not this module's.

### 30. A duplicated datagram was simulated twice, and input rate was movement rate - FIXED
`update` drained a client's whole inbox each tick, and the only dedupe was
`seq > acked_seq` - the APPLIED high-water mark, which only moves at drain. So
every copy arriving between two host frames was queued and simulated.

```
PROBE3 honest travelled 1.000 m, 10x-input client travelled 10.000 m
PROBE4 30 inputs of 6 m/s x 0.01667s -> host moved the client 6.0000 m,
       expected 3.0000                          (a duplicating link, no attacker)
```

Exactly 10x and exactly 2x. Two mechanisms replace it, both in one place:

* `InputQueue`, ONE primitive used by networked clients AND by bots, which dedupes
  against the sequence it last ENQUEUED, bounds itself with drop-oldest, compares
  sequences wrap-safely, and resyncs on an implausible leap.
* a token bucket for the drain. With `net_dt_input_slot` declared the unit is
  SECONDS of simulated time and the refill is the time that really passed, so a
  client may not spend more simulated time than has elapsed however many datagrams
  it sends - and an honest client at any frame rate still has every input applied.
  Undeclared, the unit is steps, which still bounds the amplification.

### 31. One absurd sequence number froze a client forever - FIXED
`acked_seq` was a high-water mark and the guard was `seq > acked_seq`, so once it
reached `u32::MAX` every later honest input was discarded for the life of the
session. Reachable by a reordered or corrupt packet, and - given 29 - by a forged
one aimed at a victim.

```
PROBE15 20 inputs moved the client 2.0000 m
        180 MORE inputs after one seq=u32::MAX packet moved it
        0.0000 m further (total 2.0000)
```

`seq_delta` compares on the circle the counter actually lives on, and a leap past
`SEQ_JUMP_MAX` resyncs - drops what is queued and re-marks from the new sequence -
rather than refusing forever or applying the gap.

### 32. A forced respawn or blast impulse was discarded on a silent frame - FIXED
`update` consumed `c.impulse` and `c.respawn_pending` into locals BEFORE the
drain loop; if no input arrived that tick the loop body never ran and the
authority's decision was gone. One lost datagram was enough, and
`net_force_respawn`'s own doc calls itself "the authority that actually lands it".

```
PROBE6 forced respawn to (50,60,70); host has the client at (2, 0)
```

They are consumed by `apply_overrides`, called only from a step that actually
runs, and a tick with an empty inbox steps from that client's LAST input - which
is what every server-authoritative shooter does with a lost input, and is also
the only moment at which those two fields can honestly be cleared.

### 33. The attacker chose the weapon - FIXED
`decode_melee` read `reach` and `arc` off the wire and `on_server_packet` passed
them unclamped into `melee_at_tick`, which clamps the arc to a 180-degree
half-angle and has no bound on reach at all. The weapon class was client-chosen
too, so the damage the host's game applied was the attacker's choice as well.

```
PROBE2 honest swing (reach=2.0, arc=90) queued 1 hits
PROBE2 reach=1e9 arc=360           queued 2: [0, 2]
```

Authoritative damage against the host (id 0) and against a player 304 m away. The
wire carries a weapon id and an aim and nothing else now; `net_weapon` registers
the host-side table, and the host's own swings resolve through the same table, so
a weapon has one reach on every path. An unregistered id gets a bounded default
rather than an unbounded one.

### 34. The shot origin was never checked, and the rewind had no floor - FIXED
The `TAG_FIRE` arm took `o` and `d` verbatim and never compared `o` with
`lag.position_at_tick(shooter, tick)`. `vt` was clamped only from above, so a
client could name any moment in the whole retained window and pick the most
favourable.

```
PROBE13b host has A at x=2.00, B at x=64.00
         shooter A is at x=2.00; the shot it sent starts at x=61.00: 1 hits [2]
```

(The first attempt at this probe PASSED, because B was moving at 300 m/s and the
rewind put it behind the ray origin. The geometry above is the corrected one -
recorded because a passing probe is exactly what a wrong measurement looks like.)

`origin_is_plausible` compares the reported origin with the host's own rewound
copy of the shooter; `view_time` clamps at both ends and collapses a non-finite
claim to now; and shots, swings and launches all spend a per-client action token.

### 35. Every encoder but one could exceed the receive buffer, silently - FIXED
`buf` was 2048 bytes in one place and `WORLD_CHUNK` was 240 entries in another,
written down independently. `encode_objects` was unchunked (`3 + n*72`),
`encode_snapshot` unsplit (`20 + n*(32 + (slen+24)*4)`), and `encode_fx`,
`encode_shots` and `encode_booms` had the same cliff. Every decoder turned
truncation into a silent `break` rather than a rejection.

```
PROBE5  host published 40 objects; client sees 28, last x=0     (3 + 29*72 = 2091)
PROBE9b state_len=4:  snapshot for 9 actors is 1316 bytes; client ids=10,
        bot x = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
PROBE9b state_len=32: snapshot for 9 actors is 2324 bytes; client ids=8,
        bot x = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 0.0, 0.0]
```

The `state_len=4` case is the control, and it is what makes the other
discriminating: two actors vanish from every snapshot when only the width changes.

ONE `MAX_DATAGRAM = 1200`, from which the receive buffer, the chunk size and
every split point are derived. The world arrays, the object list and the fx list
share ONE chunked-array framing with one staging rule (published whole or not at
all); snapshots, shots and booms split; the receiver's own snapshot entry is kept
in the first datagram so a reconcile never waits on somebody else's row. Every
decoder rejects a claim its bytes do not support instead of stopping early, the
receive buffer is one byte longer than legal so an oversize datagram is refused
rather than truncated, and both send paths carry a debug assertion.

### 36. Lag compensation depended on the host's frame rate - FIXED
`INTERP_DELAY` was 0.05 SECONDS, but the rewind was `last_server_tick -
INTERP_TICKS` with `INTERP_TICKS` derived from a hardcoded `SERVER_HZ = 60.0`
that nothing enforced: `server_tick += 1` happened once per `update()` call, at
the caller's frame rate.

```
PROBE7  60Hz host: rendered z=29.000 live z=29.667 hit=2
PROBE7 240Hz host: rendered z=29.000 live z=29.917 hit=-1
```

Same aim, same speeds: a hit at 60 Hz and a miss at 240 Hz, because three ticks
is 50 ms at one rate and 12.5 ms at the other and the rewound capsule lands
0.67 m from the aim point against a 0.6 m radius.

`LagComp` is keyed on SECONDS and its methods are renamed `record` /
`position_at_time` / `raycast_at_time` / `melee_at_time`, so a caller that still
thinks in ticks fails to compile rather than silently rewinding to the wrong
moment. `INTERP_TICKS`, `SERVER_HZ`, `server_tick` and the snapshot's tick field
are all DELETED: there is one clock, `Session::tick`, in seconds, and the leave
timeout, the remote timeout and the keyframe cadence are on it too.

### 37. 83 netcode builtins clamped a negative index to element 0 - FIXED
`i.max(0) as usize`, at every accessor and every setter. A negative index - an
underflowed counter, a `-1` that meant "none" - silently became element 0, so a
read answered about the wrong object and a WRITE corrupted it. The blob
accessors on the same machine abort on that exact input, so two halves of one job
disagreed about whether a negative index is a bug.

They abort now, through `net_fault`, with the same shape of message
`blob_fault` gives - naming the builtin, the argument and what a negative one
usually comes from. `u8arg` also refuses an out-of-range weapon or kind id, which
`.max(0) as u8` turned into a DIFFERENT weapon rather than an error.

### 38. Three suspicions measured and found NOT to be defects
Recorded so nobody spends an hour re-chasing them.

1. A forged NaN `tick` does not permanently disconnect a client:
   `PROBE10 after one NaN tick: connected=true` - it recovers after two
   snapshots, because `last_snap_tick` re-syncs.
2. An unvalidated `u16` player count in a 20-byte snapshot
   (`Vec::with_capacity(65535)` before the length is checked) is not a meaningful
   amplification DoS: `2000 x 20-byte packets claiming 65535 players took
   27.295312ms against 23.430935ms claiming 0` - 1.17x. (It is checked now
   anyway, as part of 35, because a decoder that sizes from an unchecked claim is
   wrong even when it is cheap.)
3. The unbounded recv loop is not by itself a frame-budget hazard at realistic
   burst sizes: `idle host frame 11us; one frame after a 50k-packet burst
   512.38us` against a 16.6 ms budget at 60 Hz. It mattered only through 30.

---

## The renderer and the window answered with the most plausible number (39-48)

One rule, applied across `aurora-render3d` and `aurora-window`: **an index or a
handle that names nothing is REFUSED - loudly, or with a sentinel that cannot be
a real answer - never with the most plausible number available.**

Everything below was found by probing the live builtins headless
(`.fleet/scratch/render3d/`), and every fix has a permanent test that was seen
RED by mutation before it was trusted GREEN.

### 39. A clip index that names nothing played the REST POSE

`clip.max(0) as usize` at eleven call sites, on two independent paths - the live
animation calls in `scene.rs` and the asset-side `clip_joint_*` readers. Two
things went wrong and they compounded:

- **An out-of-range index** reached `Skeleton::sample(None, t)`, which is the rest
  pose. Every reader then agreed the animation was running: `anim_clip` echoed the
  bad index back, so a state machine's "am I already playing this?" answered yes
  about a clip that does not exist; `anim_done` never became 1, so a one-shot never
  completed; the clock ran unbounded. Measured on a one-clip model: joint 40's y
  was `0.8185455203056335` at t=0.2 and the identical value at t=1.7 - a pose that
  does not move is not an animation - with `done = 0` still at t = 61.7.
- **A NEGATIVE index became clip 0.** `r3d_clip_index` answers -1 for a name the
  model does not have, so a typo'd or re-exported clip NAME animated the character
  with a real, plausible, entirely different move. Measured: `r3d_anim_play(m, -1)`
  gave `anim_clip = 0` and joint 40 y = `0.7092581391334534`, bit-identical to the
  clip-0 control in the same run.

`r3d_clip_joint_ok` - the escape hatch `docs/04` prescribes for exactly this -
answered 1 for a clip that does not exist, because it went through the same clamp.

**FIXED** by ONE validator, `Scene::clip_of(handle, clip) -> Option<usize>`,
checked against that model's own clip list, plus `Scene::joint_of` for joint
indices. Two validators would have been two rules that must agree to be correct.
Refusals are counted (`Scene::refusals()`, so a test can assert a rejection
without parsing stderr) and reported once per distinct message, because these are
called from frame loops and a diagnostic printed sixty times a second drowns the
log it is meant to stand out in.

`clip_duration` used 0.0 for a stale handle, for an index the model does not have
AND for a legitimate single-frame clip - it was the only number a program could
have used to validate an index, and it could not distinguish the three. It answers
**-1.0** for "no such clip" now; a duration is never negative.

### 40. A capture composited NO post-process, and permanently resized the scene

The live window applied a blur, speed lines, a damage vignette, a directional hit
glow and the overclock dim; `render_offscreen_with_hud` knew about none of them,
and its own doc claimed the opposite ("a capture is the frame the game draws
rather than a second compositor's opinion of it"). **Measured: the same scene
captured with every overlay at full strength and with every overlay off gave
`image_diff = 0.0` exactly.** Every capture-based check downstream was
structurally blind to the whole overlay layer - a regression that pinned the
damage vignette on, or off, would have passed all of them.

And `r3d_capture_size` called `scene.resize` and left it there, so taking a
screenshot silently changed every projection the program made afterwards while
`surface_w`/`surface_h` went on reporting the window size. Measured on a 320x180
window: the world origin at z = -10 projected to (160.0, 90.0), and after one
1280x720 capture the identical point projected to (640.0, 360.0). An instrument
that changes what it measures is not an instrument.

**FIXED** by moving ONE `PostFx` pass DOWN into `aurora-render3d`, used by both
`Gfx::present_scene` and the capture. Dependencies point down, so the overlay
parameters moved onto the `Scene`. A per-capture copy of the shaders would have
been the second implementation `r3d_capture`'s own comment says was already
removed once. `Scene::render_composited` is the only presentation path now and
`Scene::capture` restores the scene's size and camera aspect.

### 41. `-1.0` for "not visible" is a legal projected coordinate

`r3d_screen_x`/`_y` answered -1.0 for "not visible". Bisected on a 320x180
surface: world x = `-10.32815408706665` projects to `-0.9999847412109375` and
x = `-10.328154087066652` projects to `-1.0000038146972656`, so the sentinel is
straddled by ordinary answers. An off-screen point was also reported VISIBLE -
`world_to_screen` only rejected `clip.w <= 0.0001` - contradicting the builtin's
own doc, so an enemy directly behind the player and one a pixel off the left edge
produced the same number and an off-screen indicator pointed the wrong way.

**FIXED IN THE RENDERER AND THE WINDOW**: NaN where there is no answer, and a
real frustum test for visibility. `Scene::project` answers x, y and visibility
from ONE projection, memoized on `(view_proj, point, size)` - several questions
about one point cost one matrix multiply between them, and the memo cannot go
stale because it is keyed on the inputs rather than on a "camera moved" flag.
`Scene::world_to_screen` is `None` only where there is no coordinate;
`Scene::on_screen` is the frustum test.

**NOT DONE AT THE BUILTIN, AND SAID SO RATHER THAN CLAIMED.** `r3d_screen_x`/`_y`
still answer -1.0 for "not visible", because the `-1.0` is a literal in
`aurora-runtime/src/lib.rs`, which was held by another agent at every one of ten
attempts across about forty minutes. What IS in place is everything below it plus
`aurora_window::imm_r3d_screen_ok`, so the remaining work is:

- `aurora_r3d_screen_x`/`_y` return the projected coordinate unconditionally (it
  is already NaN behind the camera, and a real negative number off the left edge,
  which is what an off-screen indicator wants and what the -1.0 mapping destroys);
- one `aurora_r3d_screen_ok` calling `imm_r3d_screen_ok`;
- an `aurora-abi` row, a name in `aurora-interp`'s `NO_INTERPRETER_ARM`, a
  `docs/04` row.

`imm_r3d_world_to_screen`'s third element was deliberately left as "is there a
coordinate" rather than widened to the frustum test, precisely so that landing the
renderer half could not make the CURRENT builtin worse: with the frustum test in
that slot, the existing `if vis { x } else { -1.0 }` would have started throwing
away the real coordinate of every off-screen point.

### 42. A handle that is not a model answered clip 0 at speed 1.0

`Scene::items` is ONE `SlotMap` holding loaded models and code-built primitives
together, so a primitive's handle is live, current, and carries a default
`AnimPlayer`. Generations structurally cannot separate them. Every reader that
stopped at `Scene::item` therefore answered about a cube as if it were a
character: `r3d_anim_clip` = 0 and `r3d_anim_speed` = 1.0 - not sentinels, the
most plausible animation state there is - while both doc comments promised -1, and
`anim_speed`'s argued at length that a sentinel colliding with a real answer is
one a caller cannot act on.

**FIXED**: every animation reader goes through `Scene::player_of`, which asks
whether the item HAS a model rather than whether the handle is live.
`r3d_model_extent` and `r3d_model_centre` answer NaN for a bad handle for the same
reason - 0.0 is a real half-extent and a real centre.

### 43. Fixed-size buffers that dropped what did not fit

- `AnimPlayer::set_pose` was `[(u32, Quat); 8]` with `if pose_n < pose.len()` and
  no `else`, so the NINTH distinct joint a game posed was dropped with no
  diagnostic. The character came out posed WRONG rather than not posed, which is
  the harder failure to see.
- `r3d_hide_joint` was a `u64` mask with `if (0..64).contains(&joint)` and no
  `else`, so joint 64 and up could not be hidden on any rig with more than 64
  bones - and Mixamo's rig with full fingers is 65, the rig this engine is most
  often pointed at.

**FIXED**: the pose list is unbounded (a pose is as wide as its author made it),
and `JointMask` is a growable bitset. A joint the rig does NOT have is refused.

### 44. The character recipe leaked across an unrelated load

`r3d_clip_rig` / `r3d_clip_add` / `r3d_part_add` accumulate into a thread-local
that only `r3d_load_character` and `r3d_load_assembly` consume, so any
`r3d_load_model` in between left the gathered clips to attach silently to the NEXT
character - which then carried a move it never asked for, with every clip INDEX
after it shifted under any index-addressed caller. `imm.rs`'s doc stated the
opposite: "The recipe is cleared afterwards, so one character's moveset cannot
leak into the next character loaded." Measured: `r3d_clip_rig` + one
`r3d_clip_add`, then `r3d_load_model` (which reported 1 clip - the gathered one
went nowhere), then `r3d_load_character` on a one-clip file reported 2.

The same hole ran the other way: parts gathered with `r3d_part_add` were discarded
without a word by `r3d_load_character`, which takes no parts.

**FIXED**: `r3d_load_model` REFUSES with -1 while a recipe is pending, naming what
is pending, and `r3d_load_character` refuses gathered parts instead of dropping
them. The deliberate way out - `aurora_window::imm::r3d_recipe_clear`, so that
refusing cannot dead-end a program that gathered a moveset and changed its mind -
is written and exported but is NOT a builtin yet: the row needs
`aurora-runtime/src/lib.rs`, which was held by another agent at every attempt.
Until it is wired, abandoning a recipe means consuming it with a load.

Related, found in the same sweep: a clip-only FBX loaded with `r3d_load_model`
animates into a two-millimetre point - the clip carries zeroed translation
channels and the file has no rest pose, so playing it collapses the whole upper
body onto the hip, and every joint builtin then answers plausible finite
coordinates about it. Measured: joints 4 through 41 (Spine_03, Neck, Head, both
clavicles, shoulders, elbows and hands, all twenty fingers, both prop sockets)
every one read exactly `(-0.1420970857143402, 0.7104693055152893,
-0.11180800199508667)` while `r3d_joint_dump` showed the hierarchy intact. The
load now says so, once, with the numbers, and points at `r3d_clip_add`.

### 45. An unplugged gamepad walked the character forever

`pad::poll` cleared the BACKEND slot for a device that was no longer live and then
hit `let Some(fresh) = fresh else { continue }` - which is the branch an unplugged
pad takes - so `PADS[i]` kept the last state the device gave. `pad_connected` went
on answering 1 and the stick went on answering whatever it was giving when the
cable came out. `release_hardware`, twenty lines above, did the same transition
correctly.

**FIXED**: `apply_presence(fresh, departed)` is the one forget-a-slot rule and
both paths call it. The same change added the seam the parallel scheduler needs
(`pad::own_cell` / `pad::route`, and a private `pads()` shim EVERY access goes
through): `PADS` is thread-local and absent from `routed_cells`, so a system in a
parallel layer sees no gamepad at all and every reader answers a legal value.
`aurora-window` sits below `aurora-runtime` and cannot ask the scheduler which
cell to use, so the scheduler has to hand it one - that half is `routed_cells`'
owner's, and it is one `CELL_PADS` entry plus one guard in the worker body. It is pure over the pad state, which is what makes the
transition testable on a machine with no gamepad - and this box has none (nothing
under `/dev/input/js*`, nothing matching joystick/gamepad/controller in
`/proc/bus/input/devices`), so the hardware unplug was NOT produced by a device.
Stated plainly rather than claimed as measured.

### 46. Held keys and mouse buttons survived focus loss

The press arrives while focused; the matching release goes to whatever window took
focus and never reaches this one. Alt-tab while holding W and the character runs
forever. `WindowEvent::Focused(on) => self.focused = on` was the whole handler.
The gamepad path handles exactly this and documents why at length; its stated
reason for not doing the same for the keyboard - "winit only delivers them to the
focused window, so they need no such flag" - is precisely what makes a HELD key
stick.

**FIXED**: losing focus releases every held key and all five mouse buttons.

### 47. The typed-character queue was unbounded, and never expired

The 256-entry cap lived ONLY in the winit `KeyboardInput` arm. `inject_char` -
which the whole test harness uses, and whose own comment says it writes "the SAME
state real events write" - appended with no cap at all: 5000 injected characters
queued 5000 entries. And nothing expired them at a frame boundary, so every
printable key pressed during ordinary play accumulated and the first text field
the player opened was prefilled with their movement keys. Measured: 30 presents
with 2 characters a frame and nothing reading them left 60 queued, first = 119
(`'w'`).

**FIXED**: one writer (`push_typed`), so the bound is a property of the queue
rather than of the caller that remembered; a `VecDeque`, because `Vec::remove(0)`
made both the drain and the cap O(n); and frame-stamped expiry, so a character
lives for exactly one frame body. Stamped rather than blanket-cleared because
`inject_char` is called from the frame body while a real key arrives during the
pump - a blanket clear at the top of `present` would have thrown every scripted
keystroke away, silently, in every test.

### 48. Two input implementations, and only the dead one had unit tests

`aurora-window` shipped a `run(title, w, h, |input, dt, fb|)` callback loop with
its own `App`, its own winit event handler and its own `Input`/`Key` types, beside
the live immediate-mode `ImmApp`. Nothing an Aurora program could do went through
it - it existed for `aurorac window` alone. Its input core WAS unit-tested and the
live one was not, so the crate header's claim "the input/timing core lives in
`input` and is unit-tested without a window" was true of the copy nobody ran and
read as a statement about the input a game actually gets.

**FIXED**: `src/input.rs` and the whole second path are deleted, `demo()` is
rebuilt on the real `imm` path (so `aurorac window` is unchanged and now exercises
the system it is a smoke test for), and the edges of THAT path have tests.

## The prelude was never executed, and the reference described a different language (49-50)

### 49. The prelude was never executed by anything - FIXED

`crates/aurora-std` is 617 lines of Aurora appended to every program. Its only
test parsed it and type-checked it. Nothing in the tree ever CALLED a function in
it, and the whole class below is that one fact:

```
modp(-1, 5)                 1                4
modp(-3, 5)                 3                2
modp(i64::MIN, 5)          -3                2       a NEGATIVE positive-remainder
fmodp(1e30, 1.0)            9.99999999990776e29      must be in [0, 1)
angle_delta(0, 1e18)        never returns    0.0..pi
angle_delta(0, 1e9)         317 ms                   twenty frames, in a camera helper
isqrt(i64::MAX)            -4611686018427387904      a negative square root
factorial(21)              -4249290049419214848
ipow(2, 64)                 0
list.get(1) on 1 element    0                        abort naming index and length
grid(8,8).set_wall(20,0,1)  writes cell (4,2)        abort naming the coordinate
grid(40, 40)                accepted, aborts later   refused at construction
circles_hit(.., ar=-100)    1                        abort: a negative radius
sheet(16,..).src_x(-1)     -16                       abort: a negative frame index
str_repeat(s, 4000)         6.9 ms, quadratic        O(log n) intermediates
```

Not one of those is a type error, which is exactly why a test that type-checks the
prelude found none of them. `modp` is the worst of them, because it exists BECAUSE
two modules of a game each wrote a positive remainder and neither could import the
other - the function written to stop the duplication was the broken one, and
`wrapi` and `fmodp` beside it in the same file were correct.

**The duplication was the other half.** `min`/`max`/`abs`/`clamp` are polymorphic
builtins the backend lowers INLINE, over both `i64` and `f64`; the prelude
hand-rolled seven of them, measured at 6.4-8.3 ms of marginal work over 20M
iterations against 2.2-2.9 ms for the inline form. There were five spellings of the
2D length, three rectangle hit tests, two names for `lerp`, a `tau` literal beside
a `pi` literal, hand-typed degree conversion constants, and three list types with
the same bounds bug in each.

**FIXED.** One integer remainder, one float remainder built on `floor`, an O(1)
`angle_delta` on it, a checked-multiply layer (`imul_would_overflow` / `imul`) with
`ipow` on binary exponentiation, real bounds checks against LEN with
`capacity()`/`full()`/`in_bounds()` so a caller can ask before it aborts, `grid`
and `sheet` refusing at construction, and every duplicate collapsed onto one
implementation - `IntList` and `F64List` included, into a `List<T>` whose
reductions are generic because the caller names the identity.

Proven by RUNNING it: `crates/aurorac/tests/stdlib_behaviour.rs` compiles the
prelude through the real native backend and asserts what came out, with each case
stating its specification in a vocabulary the prelude does not own - `modp` is
checked as "0 <= r < m and m divides v - r" in `i128` over a literal table, never
against `wrapi`. Every abort case asserts exit 101, the runtime's `panic: ` line,
and that the message NAMES the offending value, and every one has a control that
must still succeed.

**And a codegen defect found while proving it, which would have shipped a prelude
that does not lower.** An `if` STATEMENT both of whose arms diverge is "diverging
branch where a value is required (JIT)": it passes `aurorac check` and the backend
then refuses the whole function.

```
if a == 0 - 1 { if b == 5 { return 1 } else { return 0 } }   refused
if a == 0 - 1 { if b == 5 { return 1 }  return 0 }           compiles
```

### 50. The reference described a language Aurora is not - FIXED

Twenty-five claims in `README.md` and `docs/*.md` checked against the release
binary, and the normative reference was wrong about the numeric defaults, the ECS
storage, whether structural changes are buffered, and which of its own surfaces
exist. Two documents disagreed with each other about `?T`. `docs/03`'s progress log
named five crates that never existed and asked for work that had shipped. `docs/02`
described a declarative replication surface, all of which is silently accepted and
does nothing. Six of the twenty-three shipped examples failed `aurorac check`,
including the one README's own CLI line invokes and the two the roadmap called
"type-check clean" - and README's own "A taste" snippet was a program that CANNOT
compile, because it draws from a system, which is `E0204`.

A reference is trusted, so being wrong in it is more expensive than being silent.

**FIXED**, and the fixes split three ways, which is the point of the item:

- **The doc was wrong**: the numeric defaults (`f64`/`i64`, and a sized annotation
  is a measured no-op), the SoA/archetype paragraph (dense chunked columns), s6.3's
  buffering claim (`despawn` is immediate; iteration is safe because rows never
  move and each open frame carries a liveness byte), `?T` in the query vocabulary
  (refused, `E0316`), the crate count, the gate command, two test names that name no
  test, and a dead link.
- **The surface does not exist**: `~T` as a value, `rc<T>`/`weak<T>`/`.share()`,
  `defer`, swizzles, `x |> f(a)` with arguments, `Option` constructors, `Handle<T>`
  as a producible value, and the whole of `docs/02`. Each is marked NOT IMPLEMENTED
  **at the point it is written**, with the diagnostic it produces, rather than in a
  footnote. And the opposite failure is corrected too: `trait`/`dyn`, `pipeline`,
  `comptime` and system parameters all work, and the spec now says so.
- **The example was wrong**: `game.aur` drew from a system; `spinner.aur` and
  `netcode.aur` were the two spec examples transcribed literally, in a language
  that does not exist. All three are rewritten and RUN.

Ratcheted, so it cannot come back: `every_builtin_call_in_the_docs_passes_the_right_arguments`
reads FENCED blocks in README, ARCHITECTURE, CONTRIBUTING and every `docs/*.md`,
which is where README's four-argument `r3d_anim_play` lived for the whole life of
the inline-span checker that was supposed to catch it;
`crates/aurora-std/tests/documented.rs` holds all 150 prelude names to an entry
WITH ITS CONTRACT in `docs/04`, with an empty allow-list; and
`every_example_passes_the_static_checks` puts every `examples/*.aur` through the
same pipeline `aurorac check` runs, with a list of the failures that may only
shrink.

### 51. Structural component access was not in the section 6.2 access set

The race-freedom theorem is proved over what a system TOUCHES, and a query
declares its own access - so `&mut Pos` was never the problem. Everything that
creates or destroys rows WITHOUT naming a component in a query was invisible to
it: `spawn`, `despawn`, `world_clear`, `scene_load`, `scene_save`. Only
`attach`/`detach` were counted.

Measured, on the compiled backend, before the fix: `{reaper despawns, spawner
spawns Pos, mover writes Pos}` share one parallel layer.
`.fleet/scratch/ecs-semantics/h2c_silent_loop.aur` spawns every entity with
`x: 0` and never writes 7 to a live one - and 940, 1122, 729, 4799, 1171 and
2697 of them (six consecutive runs, of ~1100-4800 alive) read back 7. That is
another system's write, through a pointer into a row a concurrent `despawn`
vacated and a concurrent `spawn` reused. No crash and no diagnostic, every run.
`aurorac check` accepted `spawn` / `despawn` / `world_clear` / `scene_load` in a
shared layer and refused only `detach` (E0202) - see the `acc_*.aur` probes.

FIXED, for the half that names its components. `spawn(Pos { .. })` is a write of
`Pos` exactly as `attach` is: it creates a row in a column another system is
iterating, and whether the new entity is in that system's match set this frame or
the next was decided by which thread got there first. `spawn` had been left out
on the grounds that it mints an id no other system can be holding, which is true
of the id and false of the component. `crates/aurora-check/tests/structural_access.rs`
is the check: 8 cases, unordered REFUSED and the same program ACCEPTED once
ordered, plus `spawn(Pos)` not conflicting with a reader of `Vel` so it is a rule
rather than a blanket ban. RED before the walker change: 3 of the 8 failed.

AND FIXED for the universal half. `despawn`, `world_clear` and `scene_load` write
EVERY component - which components an entity carries is not known statically - so
they conflict with any system that touches any; `scene_save` reads every
component, so it conflicts with any system that writes one. It is a `world`
column on `aurora-abi`'s builtin table (`WorldAccess::{None, Read, Write}`, one
value on every one of its 586 rows) feeding `Access::conflict`, rather than a
name list beside the analysis - the same reason `home` is a column, and the same
guarantee: a builtin added without a thought about what it does to the world does
not compile. RED by mutation: with `world_access` answering `None` for every
name, 6 of the 16 cases in `structural_access.rs` fail and 10 pass; with the
column read, 16 pass. `docs/01-grammar-and-types.md` §6.2 documents the rule.

AND THE TWO RULES BECAME ONE PIECE OF CODE. `aurora-check` and
`aurora-ast::schedule` each had their own `Access` struct, their own accumulate
and their own conflict test - one deciding whether to REFUSE a program, the other
deciding which systems to fuse into a concurrent layer. They had already drifted:
`attach`/`detach` were a write to the checker and nothing to the scheduler. There
is now one `aurora_ast::Access` with one `conflict()`, built by one
`access_of_body()`, over one call-graph walk (`reachable`, which used to be three
walks).

### 52. `!T` was not enforced during iteration

A query's match set is fixed when the loop opens - that is what makes spawning
during iteration harmless - and losing qualification is handled by clearing one
liveness byte per match. "Losing qualification" was read as "losing a component",
and it is not: an entity that GAINS a component the loop wrote `!T` about has
stopped qualifying just as completely.

Measured: `.fleet/scratch/ecs-semantics/h1_exclude.aur`, five entities with `A`,
`for (e, a) in query<Entity, &A, !Dead>` attaching `Dead` to the other four from
the first iteration - visits 5, want 1. The control, `h1b_detach.aur`, detaches
the REQUIRED component instead and correctly visits 1, so exactly the half nobody
had written a test for was the half that was missing.

FIXED. `query_forget` now takes a `Disqualified` reason - `Despawned`,
`LostRequired(t)`, `GainedExcluded(t)` - and `aurora_store_component` calls it
with `GainedExcluded` when a row was CREATED (an overwrite changes no
membership). Both backends: `crates/aurora-runtime/tests/ecs_iteration.rs` and
`crates/aurora-interp/src/tests.rs`.

### 53. `scene_load` under an open query loop was a use-after-free

Item 23 gave `world_clear` the rule: a builtin that drops every component column
has to stop every OPEN loop first, because the loop holds one pointer per match
into those columns. Its sibling never got it. `scene_load` did
`with_world(|world| *world = w)`, dropping every column, and neither zeroed the
open frames' liveness bytes nor dropped `QCACHE`.

Measured: `.fleet/scratch/ecs-semantics/p8_scene_load_in_loop.aur`, 3 runs of 3
abort with glibc "corrupted double-linked list", rc=134; run 1 first printed
`5879324815283500`, a sum read out of freed chunks.

FIXED, and fixed as ONE thing: `replace_world(destroy)` zeroes every open frame's
liveness bytes, drops `QCACHE`, and only then lets the old world be dropped.
`aurora_world_clear` and `aurora_scene_load` both go through it, so the rule
cannot be present in one and missing in the other.

### 54. `scene_save` aborted after any despawn

`remove` vacates a component row IN PLACE and marks it `NO_OWNER` (`u32::MAX`),
because moving a row moves it out from under a pointer an open loop is holding.
Every walk of `owner` therefore has to skip the holes. `scene_save` did not, and
looked up `gen[4294967295]`.

Measured: `.fleet/scratch/ecs-semantics/p7_scene_save.aur` - spawn 2, despawn 1,
save - `index out of bounds: the len is 2 but the index is 4294967295`, followed
by `fatal runtime error: failed to initiate panic, error 5, aborting`, because a
panic cannot cross `extern "C"` and the message is lost. A save button that kills
the game, in any world that has ever killed an entity.

FIXED with `Store::live_rows()`, the one walk that knows `owner` has holes; both
`scene_save` and `query_begin`'s driver walk use it. A row owned by an index the
world has no generation for is now `fatal()` with a sentence, rather than an
index panic that prints nothing or a silent `continue` that would drop the row.

### 55. A parallel layer was 76x slower than running the same systems in sequence

Four disjoint systems, 5000 entities, 600 frames, us/frame, measured with
`now_ms()` by `.fleet/scratch/ecs-semantics/bench_*.aur` against
`target/release/aurorac`:

| shape | us/frame |
|---|---|
| ONE parallel layer of 4 | 809 |
| four sequential layers of 1 | 10.6 |
| 4 no-op systems in one layer (thread lifecycle only) | 68 |
| sequential, cache forced cold by a spawn+despawn each frame | 109 |
| 4 read-only queries in one layer | 720 |

and parallel lost at every size: N=100, 84.6 vs 0.46; N=1000, 96.3 vs 6.8.

Two causes. `run_batch` spawned fresh OS threads per layer per frame, so a
worker's `thread_local` `QCACHE` was empty EVERY frame - a query in a parallel
layer did the whole match walk and pointer build sixty times a second while the
same query on the owner thread did it once. And the thread lifecycle itself was
68 us.

FIXED with a worker pool that outlives the batch: threads created once for the
process, one queue per worker, and a system dispatched BY ITS SLOT in the layer
so it keeps the same worker - and therefore its warm cache frames - from frame to
frame. A `Latch` counts the layer's jobs down; a batch dispatched from inside a
batch runs inline rather than queueing behind workers that are all inside it; a
system that panics is `fatal()` rather than leaving the layer wedged in `wait`.

RE-MEASURED after the fix, same probes, same method, on a `target/release/aurorac`
asserted NEWER than `crates/aurora-runtime/src/lib.rs`:

| probe | before | after |
|---|---|---|
| one parallel layer of 4, N=5000 | 809 | 22.4 |
| 4 no-op systems in one layer | 68 | 11.6 |
| 4 read-only queries in one layer | 720 | 18.7 |
| parallel, N=100 | 84.6 | 8.2 |
| parallel, N=1000 | 96.3 | 13.2 |

The headline pair repeated three times: parallel 22.4 / 23.5 / 22.2, sequential
15.5 / 12.2 / 12.9. So the 76x regression is gone - the same layer is 36x faster
than it was.

AND WHAT IS STILL TRUE, stated because it would be easy not to: parallel is still
SLOWER than sequential for these four systems (22.4 vs ~12.5 at N=5000, 8.2 vs
0.54 at N=100). What is left is dispatch - a channel send and a condvar wait per
layer - against systems that only do about 3 us of work each, so there is nothing
for the parallelism to win back yet. The pathology was the per-frame thread
spawn and the cold cache; the remaining gap is a fixed cost per layer, and it is
the next thing to measure, not a thing to leave unsaid. (Measured while ~20 other
agents were building, so the absolute numbers are noisy; the ratios are not.)

### 56. Input was not routed to a worker

`routed_cells`' own comment says a subsystem missing from it "answers nothing
there to every system in a parallel layer". `BINDINGS`, `INPUT_SUPPRESS`,
`INPUT_PREV` and `aurora-window`'s `PADS` were all missing from it.

Measured on a worker thread: `input_binding(action)` answers -1 and
`input_down(action)` answers 0, for an action that IS bound and IS held. Both are
legal values every caller already handles - "nothing bound to that action" and
"not pressed" - so a system that read input inside a parallel layer read a dead
controller and nothing said so.

FIXED: `CELL_BINDINGS`, `CELL_INPUT_SUPPRESS`, `CELL_INPUT_PREV` and `CELL_PADS`
are in `routed_cells()`, each reached through a shim with `LocalKey`'s shape so
every call site is unchanged. The pool installs the pad routing per job and tears
it down before releasing the latch.

### 57. The interpreter's query loop had no liveness concept

It snapshotted the matches, ran the body for every id whatever happened to it,
and then wrote every `&mut` binding back with `world.set` AFTER the body,
unconditionally. Three consequences, and the interpreter is a LIVE backend
through `aurora-net`'s client-side prediction, so each was a way for the
prediction and the server to disagree:

- an entity the body despawned was still visited, and the write-back re-created
  its components;
- an outer loop's write-back clobbered a nested query's writes (natively both
  bindings are the same row address);
- a read of the component inside the same body saw the old value.

FIXED. Every iteration now skips an entity that has been despawned, has lost a
required component, or has gained an excluded one - the same three the compiled
loop's liveness byte covers. `&mut` bindings WRITE THROUGH to the row as the
assignment happens, which is what the compiled backend does by construction, and
the write-back is gone. 7 new cases in `crates/aurora-interp/src/tests.rs`, each
stating the answer `aurorac run` gives for the same program; RED 44 passed /
7 failed, GREEN 51 passed / 0 failed.

### 58. The `where` filter is never lowered

`QueryExpr::filter` is in the grammar (`docs/01-grammar-and-types.md:365`),
parsed (`crates/aurora-parser/src/expr.rs:754`), name-resolved, and implemented
by the interpreter (`crates/aurora-interp/src/lib.rs`). `grep -n filter
crates/aurora-codegen/src/lib.rs` has no hit anywhere in the query lowering, so
every COMPILED program silently iterates the unfiltered match set.

Measured: `.fleet/scratch/ecs-semantics/p6_where.aur`, entities with x = 1, 2, 3
and `for p in query<&Pos> where p.x > 2 { n += 1 }` prints 3, want 1. Same inside
a system (`q_where_in_system.aur`): an entity with `v = 1` is bumped by a body
guarded by `where a.v > 100`.

FIXED with a guard in `tr_query_loop`, emitted AFTER the bindings are bound and
after the loop frame is pushed, branching to the existing `step` block exactly
where `continue` goes. Deliberately NOT a match-set filter at `query_begin`: the
filter is a language expression over the loop's own bindings, so it cannot be
evaluated before they exist, and moving it into the runtime would put an
arbitrary expression into the query cache's key.

5 cases in `crates/aurora-codegen/tests/query_filters.rs`, including the two a
"select everything" bug passes - a filter that matches NOTHING, and a query with
no filter that must still visit every match - and one that checks the body is not
MUTATED for a skipped entity. RED by mutation (guard deleted): 6 passed, 3
FAILED. GREEN: 9 passed.
