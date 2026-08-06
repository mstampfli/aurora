# Aurora memory-safety and performance audit

Everything found in the sweep of 2026-08-06, with the evidence for each. A line
moves to FIXED only when a repro that failed before now passes, or a check that
would have caught it is RED before it is GREEN.

Nothing here is a debt list to live with. It is the work.

The section headings below record where each item was FOUND; this table records
where it stands. When the two disagree, this table is right.

| # | what | state |
|---|---|---|
| 1 | an escaping closure was a use-after-free | FIXED |
| 2 | `f32_blob` had no deallocator | FIXED, superseded by 8 |
| 3 | the frame arena was never framed | FIXED; the reset is explicit now (25) |
| 4 | ECS storage and generational entity handles | FIXED |
| 5 | resource handles are not generational | MOSTLY WRONG AS WRITTEN - see the item |
| 6 | handles are untyped `i64` in the surface language | OPEN |
| 7 | strings were raw arena pointers | FIXED |
| 8 | a float blob was a raw pointer | FIXED |
| 9 | refs to locals | UNPROVEN either way |
| 10 | `panic!` cannot cross `extern "C"` | FIXED |
| 11 | the `unsafe extern "C"` surface is unaudited | OPEN |
| 12 | nothing has run under a sanitiser | OPEN - nightly IS installed, so ASan is available |
| 13 | exhaustive `match` is absent | OPEN - the spec's phase model needs it |
| 14 | `get_component` per entity per component | FIXED |
| 15 | `query_entity` per entity | FIXED |
| 16 | `image_pixel` per pixel | OPEN |
| 17 | joint reads per joint per axis | OPEN |
| 18 | `f32_load` / `f32_store` per float | OPEN |
| 19 | every query allocates | FIXED |
| 20 | run conditions | FIXED |
| 21 | no debug/release distinction | OPEN |
| 22 | no wall-clock builtin | FIXED |
| 23 | a removal moved a row out from under an open loop | FIXED |
| 24 | `?&T` dereferences null | FIXED |
| 25 | `#frame e` did not compile; regions did not allocate | FIXED - real arenas, real allocation, lexical + named |
| 26 | query checks ran only inside systems | FIXED |
| 27 | no dynamic array, so no `Vec<T>` | OPEN - the last region item |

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
than a buffer that has moved on. There are now no raw pointers in the surface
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

### 9. Refs to locals - unproven either way
Three attempts to break a returned `&T` to a local failed, using the method that
reliably corrupts a closure. That is an absence of evidence, not evidence of
absence.

### 11. The `unsafe extern "C"` surface is unaudited
Host functions take raw pointers from codegen. Not systematically checked.

### 12. No ASan / valgrind run
valgrind is not installed on this box. Nothing has run under a sanitiser.

### 13. Exhaustive `match` is absent
`EnumDecl` exists; typeck infers arm types and nothing errors on a missing
variant. "A match that forgets `Ready` does not compile" is not true today, and
the phase model in the poly-souls spec depends on it.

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
`hitflash.aur` scans every pixel of a capture. At 1280x720 that is 921,600 calls
~ **19 ms per scan**, and it slows every capture-based check in the poly-souls
gate.

### 17. `r3d_clip_joint_world` / `r3d_joint_world` per joint per axis
`pose.aur` sweeps 80 joints x 3 axes x 2 clips per comparison. 13 call sites for
`r3d_joint_world`, 7 for `r3d_clip_joint_world`.

### 18. `f32_load` / `f32_store` per float
The netcode sim-state blobs are read and written one float at a time.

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

### 21. No debug/release distinction
So "checked continuously in debug builds" has nothing to hang on, and
co-requirement checks have to happen at spawn.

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

## A note on how this file nearly lost three of its own entries

Items 1's laundering hole, the walker audit and 27 were written, and then
destroyed by `git checkout -- AUDIT.md` run to clean up a one-line test edit in
the same file. No receipt, no error, 92 lines gone - while building the tool
whose entire purpose is that class of accident.

They came back from a `refs/fleet/snap` snapshot that `tools/fleet/guard.sh` had
taken minutes earlier, recovered out of `git fsck --lost-found` after the ref
itself was deleted. Both halves of the rule earned their place: back it up BEFORE
you revert, and never trust a command that prints nothing.

## The gate rule this class needs

A loop whose body is a single per-item builtin call is a batch form that has not
been written. Greppable, and it turns "we should batch that" into a property.
