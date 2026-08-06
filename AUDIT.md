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

### 5. Resource handles are not generational
Only ENTITIES are. Free an image, allocate another, and the old handle silently
names the new one. Same for physics bodies, models, audio. This is the most
dangerous handle failure - it addresses the wrong LIVE object - and it is unfixed
everywhere except entities.

Decided: extract ONE generational slot map ((index, generation), retire at
wraparound, alive, loud on stale) and point the entity world and every resource
table at it. Not entities-for-everything: the ECS has no destructor hooks, so
`despawn(image)` would leak the texture, and `world_clear` frees no GPU or
physics resources today, which is correct for a level transition.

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

## The gate rule this class needs

A loop whose body is a single per-item builtin call is a batch form that has not
been written. Greppable, and it turns "we should batch that" into a property.
