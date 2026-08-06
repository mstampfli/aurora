# Aurora memory-safety and performance audit

Everything found in the sweep of 2026-08-06, with the evidence for each. A line
moves to FIXED only when a repro that failed before now passes, or a check that
would have caught it is RED before it is GREEN.

Nothing here is a debt list to live with. It is the work.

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
and equality becomes a pointer compare. Three tests in
`crates/aurora-codegen/tests/string_lifetime.rs` hold it, including the exact
`locomotion_clip` shape - and swapping `write_str` back to `frame_alloc` fails
two of them while the dedup test correctly still passes.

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

### 8. `f32_load` / `f32_store` on a freed blob
A hazard **introduced by fixing 2**: while nothing could be freed, nothing could
dangle. Raw pointer, no validity check.

### 9. Refs to locals - unproven either way
Three attempts to break a returned `&T` to a local failed, using the method that
reliably corrupts a closure. That is an absence of evidence, not evidence of
absence.

### 10. `panic!` cannot cross `extern "C"`
It becomes `panic_cannot_unwind` and aborts with a Rust backtrace, burying the
one sentence that says what went wrong. Fixed in `stale()`; the same shape is
still in `query_end`'s assert and anywhere else a host function panics.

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

### 14. `get_component` per entity per component - FIXED pending gate
### 15. `query_entity` per entity - FIXED pending gate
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

### 19. Every query allocates, and now builds pointer arrays too
`query_begin` builds a fresh `Vec<i64>` of matches per query per frame - and
since 14/15, one pointer array per required component as well. For 5000 entities
with two components that is 10,000 pointer computations and three allocations,
EVERY query, EVERY frame, even when nothing structural changed.

This is now the dominant ECS cost: ~14ns an entity for a body that does two loads
and four float adds should be 2-3ns. It is why the win stopped at ~4x rather than
the ~30x a dense design gives.

The fix is a structural-change counter: bump it on spawn, despawn, attach and
detach, and let a query whose (required, excluded, version) triple is unchanged
reuse its previous frame. A system querying the same components every tick then
pays the walk once, not once per tick.

---

## OPEN - engine features the above needs

### 20. Run conditions
`SysSched` is `After | Before | Stage`; there is no `run_if` / `RunCondition` /
`enabled` anywhere in the AST or checker. Ordering that depends on runtime state
- pause, menus, a boss phase disabling a stage - is not expressible.

### 21. No debug/release distinction
So "checked continuously in debug builds" has nothing to hang on, and
co-requirement checks have to happen at spawn.

### 22. No wall-clock builtin
There is no `now_ms`. An Aurora program cannot time itself, so every benchmark
here had to be measured from the shell with a control subtracted.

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

### 25. `#frame e` is documented as allocating and does not - OPEN
Found because interning left `frame_alloc` and `Arena::alloc` dead: after 7, the
`#frame` arena has NO producer at all.

`README.md` and `docs/01-grammar-and-types.md` both say `#frame e` "allocates in
the per-frame bump arena; reset to zero cost each frame". Codegen treats
`ExprKind::Region` as a pass-through - the AST's own note says the region is
"checking-only; the value's representation is inner's" - so the two disagree, and
the docs are the ones making a promise.

Both readings are defensible and one of them has to be written down. Regions as a
CHECKING contract is coherent on its own: `aurora-check/src/regions.rs` does sound
escape analysis, values copy, aggregates are values, and strings now intern - so
there is nothing left that needs a bump arena. If that is the answer, the arena
and the two dead functions go and the docs are corrected. If `#frame e` really
should allocate, it gets wired to `frame_alloc` and the arena earns its reset.

The dead-code warnings are deliberately left standing until this is decided: they
are the marker, and `#[allow(dead_code)]` would delete the evidence rather than
the problem.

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

## The gate rule this class needs

A loop whose body is a single per-item builtin call is a batch form that has not
been written. Greppable, and it turns "we should batch that" into a property.
