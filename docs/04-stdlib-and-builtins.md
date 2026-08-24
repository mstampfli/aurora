# Aurora - Builtins & Standard Library Reference

This is the practical reference for writing Aurora programs: the **builtins**
(functions the compiler lowers to native runtime calls) and the **standard
library prelude** (Aurora source auto-included in every program). For the
grammar and type system see [`01-grammar-and-types.md`](01-grammar-and-types.md).

```sh
aurorac run    game.aur              # compile main to native code & run (JIT)
aurorac build  game.aur -o game.exe  # standalone optimized native executable
aurorac check  game.aur              # type + safety checks only
```

`main` is the entry point. Top-level `fn`, `struct`, `component`, `system`,
`enum`, `trait`, `impl`, `const`, and `mod` are all items; statements end at a
newline or `;` (block-form `if`/`while`/`for`/`match` need no separator).

Split a program across files with `mod NAME;`, which loads `NAME.aur` from the
declaring file's directory and namespaces its items as `NAME::item`. Only the entry
file is passed to `aurorac`; see
[`01-grammar-and-types.md`](01-grammar-and-types.md) Â§3.1 for the full rule.

### Compilation failures are never silent

A call to a name that is not a function, a builtin, an `@extern` import, a local
holding a closure, or a `use`d name is a hard error (`E0313`) - a typo in a call
does not compile. A name used as a VALUE that resolves to nothing is `E0314`,
including a qualified one: `cfg::REACH` where module `cfg` has no such const is
rejected with a source span, not left to fail in the backend. That is the shape
a rename produces - the dangling reference is in a file you were not editing -
so it is the one most likely to be missed. `check`, `run`, and `build` all check
the same program (your source, its dependencies, and the prelude), so they agree.

A TYPE annotation that names nothing is `E0315`, in every position one can be
written: a struct field, a function parameter or return, a `let` annotation, an
array element, a tuple member, a reference, and a generic argument. It was
accepted - an undefined name became an opaque nominal type that unified with
itself and nothing else, so `struct S { a: Nonexistent }` passed and
`fn takes(x: AlsoMissing)` produced no diagnostic at all. Worse, a mismatch
against one printed `expected \`StillMissing\`, found \`{integer}\``, which asserts
the missing type exists and sends the reader looking for a conversion.

The names that are real without being declared - the primitives, the math types,
`Transform`, `Time`, `Tick`, `Entity`, `Handle`, `Option`, `Result`, `rc`,
`weak`, and `Self` - are one list, `aurora_ast::is_builtin_type`, read by both
front-end passes. A type PARAMETER is in scope for the item that declares it,
including an `impl`'s parameters inside its methods, so `impl<T> List<T>` is
written with the `<T>`: the bare `impl List<T>` form does not declare one.

Both qualified guards are deliberately narrow: they fire only when the prefix
demonstrably IS a module, because something else in the program is already
qualified with it. An enum variant, an associated function or const on a type,
and a trait path are never at risk.

An uploaded mesh is SHARED between every handle that loaded the same file, and
the cache key includes how many times the material table has changed. So
`r3d_material_texture` only counts as a change when it actually changes
something: rebinding a material to the texture it already has is a no-op.
Without that guard, binding an atlas before loading art - the same atlas for
every mesh in a pack, which is the ordinary way to do it - threw away every
uploaded mesh, and a game that re-staged a room re-read and re-uploaded all of it
each time. The symptom is `Device::create_texture` failing with "Not enough
memory left" while system RAM is untouched, because what ran out is the GPU.

Physics handles fail loudly too, in the two ways they can be wrong. Building a
body before `phys3d_init` used to answer `-1` and carry on - and `-1` is also the
runtime's "no body" sentinel, so every accessor read it as nothing to do and the
body simply never existed. `phys3d_add_box` / `_box_rot` / `_sphere` / `_capsule`
/ `_character` / `_model_collider` now stop the program instead. Using a handle
issued before an `init` stops it as well, because `init` destroys the world and
every handle into it. Removing a body yourself and then reading it back stays
quiet, which is ordinary; `phys3d_alive(h)` is the supported way to ask, and it
answers rather than stops.

If a function still fails to lower to native code, `run` and `build` both refuse
and name every failing function and the reason. Neither falls back to running it:
a function that failed to compile is otherwise replaced with a stub returning 0,
and the program runs with that behaviour silently missing.

A `@vertex` / `@fragment` / `@compute` function is GPU code lowered to WGSL, so
it is exempt: it is not compiled as CPU code, and its intrinsics are not resolved
against CPU declarations.

### Where builtins come from

Every builtin below is one row of a single table, `for_each_builtin!` in
`crates/aurora-abi/src/lib.rs`: its Aurora name, the `aurora_*` runtime symbol
that implements it, and its parameter/return types. The front end's name list,
the backend's JIT symbol table, host imports and call-site signatures, and the
AOT link keeper are all generated from that one table, so they cannot drift
apart, and a row that names a runtime function that does not exist - or gives it
a signature it does not have - fails to compile.

Adding a builtin is therefore: write the `aurora_<name>` function in
`aurora-runtime`, add one row, and document it here. A test fails if a new row
is left undocumented, and another checks the argument list written here against
the table for every builtin whose arguments are plain numbers.

---

## Core builtins

| Builtin | Signature | Notes |
|---|---|---|
| `print` / `println` | `(value)` | print a scalar/string (with/without newline) |
| `assert` | `(cond)` | abort if `cond` is 0 (`panic: assertion failed`, exit 101). Always, in every build |
| `debug_assert` | `(cond)` | the same check, in a **Debug** build only. In a Release build it emits nothing at all - not even the evaluation of `cond` - so an expensive invariant check costs exactly zero in what ships. That is the whole difference from `assert`: `assert` for what must hold in production, `debug_assert` for what you want checked while you develop |
| `is_debug` | `() -> bool` | is this a Debug build (`aurorac run --debug`, `aurorac build --debug`)? Folded at compile time, so `if is_debug() { .. }` costs nothing in Release. A profile changes COST, never MEANING - the one deliberate exception being that signed `+`, `-` and `*` abort on overflow in Debug and wrap in Release |
| `assert_msg` | `(cond, msg)` | abort if `cond` is 0, printing `panic: <msg>` instead of `assertion failed`. `msg` is any `str`, so it can carry the value that broke the invariant - which is the difference between a diagnostic and a stack trace. **`msg` is evaluated whether or not `cond` holds**, like every other argument in this language, so on a hot path write `if bad { fatal(..) }` rather than `assert_msg(ok, ..)`: the second form builds and interns a string on every PASSING call |
| `fatal` | `(msg)` | stop the program now with `panic: <msg>` and exit 101, unconditionally. The one way to die: it flushes stdout first, so the message arrives after the output it refers to rather than before it. A library that has detected a caller error - an index past the end, a handle that is not a handle - calls this rather than reading past the end and returning a plausible number |
| `str` | `(int\|float\|bool\|char) -> str` | format a value. A `bool` is `"true"`/`"false"` and a `char` is the character, matching what `println` prints - they are different types from `i64`, not `i64` with a small range, and rendering one as a number is how `println(1 == 1)` said `1` in a compiled program and `true` everywhere else |
| `len` | `(str\|array) -> i64` | number of ELEMENTS for an array, **bytes** for a `str`. Bytes, not characters: `len("héllo")` is 6 and `len("日本")` is 6, because `char_at`, `substr` and `json_len` are all byte-indexed and a length in a different unit from every index that uses it is a bug waiting to be written. The two backends disagreed about this (6 vs 5) and this row said neither |
| `char_at` / `substr` / `starts_with` | string ops | |
| `abs`/`min`/`max`/`clamp`/`sqrt`/`sin`/`cos`/`tan`/`floor`/`ceil`/`round`/`pow` | math | float-typed |
| `acos`/`asin` | `(f64) -> f64` | inverse sine/cosine, radians. **The argument is clamped to `[-1, 1]` before the call**, so a dot product of two unit vectors that lands on `1.0000000001` through float error returns `0.0` rather than NaN. This is deliberate and is the only rounding any math builtin does; every other out-of-domain input is your problem |
| `atan` | `(f64) -> f64` | inverse tangent of a ratio, radians, range `(-PI/2, PI/2)` |
| `atan2` | `(y, x) -> f64` | inverse tangent of `y/x` keeping the quadrant, range `(-PI, PI]`. Prefer this over `atan` for a heading: `atan2(dz, dx)` is correct in all four quadrants and at `x == 0`, where `atan(dz/dx)` divides by zero |
| `band`/`bor`/`bxor`/`shl`/`shr`/`bnot` | `(i64, i64) -> i64` | integer bitwise (`&`/`\|` are taken by refs/closures) |

Arrays are fixed-size (`[T; N]`) and **bounds-checked** - an out-of-range or
negative index panics with `array index N out of bounds (length L)`.

## ECS (the language)

`component Position { x: f64 }` declares storage; `spawn(Position { .. }, ..)`
creates an entity; `system move() { for (p, v) in query<&mut Position, &Velocity> { .. } }`
defines behaviour. `run_systems()` runs them - **independent systems in a stage
run in parallel** (the Â§6.2 checker proves they can't race). `despawn(e)`,
`entity_count()`, `world_clear()`.

`world_hash()` folds every component of every live entity into one `i64`, so two
runs can be compared for having reached the same state rather than for agreeing
on some quantity a subsystem computed. Components are visited in sorted key
order and rows in ENTITY order, because a `HashMap`'s iteration order is not
stable and a row index is a function of allocation history - a hash that moved
for either reason would fail for something that is not a state difference. It
covers component storage only: anything kept outside the world is invisible to
it.

`world_hash_of(tid)` is the same fold over ONE component, for when `world_hash`
says two runs disagree and every component is still a suspect. A tid the world
has never held hashes to the empty fold rather than erroring, so asking about a
component this world never had is a legal question with a boring answer.

It also answers what the write trace cannot. That records only SCALAR field
stores inside a query loop: an aggregate field goes through `copy_agg` and an
array element through the index path, and both return before the trace call. A
fold over traced writes therefore reports two runs as agreeing about a region it
never inspected, which is worse than having no instrument at all.

`attach(e, C { .. }, ..)` gives a component to an entity that already exists, and
`detach(e, C, ..)` takes one off and leaves the entity. Storage is a **dense
chunked column per component type**, with a free list for vacated rows and a
direct index from an entity back to its row, so both are an index rather than a
lookup and an entity is simply whichever columns hold a row for it. (This said
"keyed by `(entity, component)`, so both are one map operation". It was, once:
`HashMap<(entity, component), Box<[u8]>>` cost one heap allocation per component
per entity and a hash lookup per component per entity per query, which measured
265 us a frame for 5000 entities with two components. See `AUDIT.md` items 4, 19
and 23.)

They are what makes a component a **capability** rather than a birthright. A query
speaks `&T`, `&mut T`, `+T`, `!T` and `Entity` - so "everyone who can fly" is
`query<&mut Body, +Flight>`; without a way to grant
`Flight` after a spawn, that filter can only ever describe what an entity was born
with, and every later difference has to become a branch on what the entity IS.

`detach` names its components rather than building them - `detach(e, Shown)`, not
`detach(e, Shown { .. })` - because there is no value to take apart. It is the one
builtin whose arguments are types.

The OPTIONAL term `?T` is **not** in that vocabulary. It parses and is then
refused with `E0316`, because it would bind a component the entity may not carry
and the language has no way to ask whether it is there - no `Option`, no
narrowing. Write the two cases as two queries, one with `&T` and one with `!T`.
`docs/01` §5.4 has always said so; this file used to list `?T` beside the others,
and two documents that must agree to be correct are one document that has not
been written yet.

Both count as component WRITES in the Â§6.2 scheduling analysis: `attach`
overwrites a row a concurrent system may be iterating and `detach` removes one out
from under it. Two systems that attach the same component are ordered exactly as
two that take `&mut` of it. (`spawn` is not a write - it mints an id no other
system can be holding.)

An entity id carries a **generation**: `(generation << 32) | index`. A slot is
recycled after `despawn`, and the generation is bumped, so a handle held across a
despawn no longer names the entity that took the slot - it names nothing, and
saying so is the point. Using a stale handle is LOUD: reading, attaching or
detaching a component on one panics rather than answering about whichever entity
now occupies that index.

At the end of the generation counter the slot is **retired** instead of recycled,
so detection is exact rather than merely astronomically likely. The cost is one
leaked slot per four billion reuses of it.

`entity_alive(e) -> bool` is the escape hatch, and it is deliberately a question
you have to ask: code that holds a handle across a despawn is doing something it
should say out loud.

`world_clear()` despawns every entity and drops all component storage - what a
level transition needs, and what a test suite needs between cases. Entity ids
keep counting up rather than restarting, so an id held from before the clear
names nothing instead of silently naming whatever entity later takes its number.

A system's access set is what it **reaches**, not what its body spells out:
queries inside the functions it calls count as its own, transitively. Ordering
with `after`/`before` is transitive and independent of declaration order (Â§6.2).

### The write trace

`trace_begin()` / `trace_end()` / `trace_len() -> i64` /
`trace_at(index, field) -> i64` / `trace_overflowed() -> bool`.

`trace_at`'s fields are 0 tick, 1 system, 2 component, 3 entity, 4 before,
5 after, 6 field, and `-1` for an index or field that does not exist. Integers
rather than a formatted line, so the caller decides what to render and when -
nothing is built during the fixed step.

`system` is the enclosing SYSTEM, or the enclosing FUNCTION when the write did
not happen in one; it is never empty. `field` says WHICH field of the component
moved - without it a fold keyed on component and entity collapses every field
into whichever was written last, and two runs that disagree about a position
read as agreeing.

Between `trace_begin` and `trace_end`, every write to a COMPONENT field is
recorded as seven integers - tick, system, component, field, entity, before,
after -
by code the compiler emits at the store. Plain struct fields are not traced;
only components, because the question the trace answers is which system wrote
which component when.

It is a **debug-build feature**. `is_debug()` folds at compile time, so a release
build emits neither the call nor a branch. That is not a convenience: the ECS
hands a compiled query loop one pointer per match precisely so a component
access costs no host call, and a call per write would undo the storage design
that exists for it.

`before` and `after` are the raw slot bits. An `f64` field round-trips exactly
rather than through a decimal rendering that loses the last place.

`trace_len` is the trace's own cost in the units everything else is measured in.
`trace_overflowed` is separate from it on purpose: once the cap is reached, a
full trace and a complete one have the same length, and only this tells them
apart. A trace that silently stopped recording is worse than an absent one,
because the gap reads as "no writes happened" - which is the answer somebody is
using it to check.

## Graphics, window, input

| Builtin | Signature |
|---|---|
| `framebuffer(w, h)` / `clear(r,g,b)` | create / clear the CPU framebuffer. `clear` writes alpha 0 - it ERASES, so a HUD clear does not paint over the 3D scene |
| `pixel(x,y,r,g,b)` / `triangle(x0,y0,x1,y1,x2,y2,r,g,b)` | draw, fully opaque |
| `pixel_alpha(x,y,r,g,b,a)` | draw with explicit coverage: `a` 0 invisible, 255 opaque |
| `fill_rect_alpha(x,y,w,h,r,g,b,a)` | fill a clipped rectangle with coverage. A builtin, not a loop over `pixel_alpha`, because a full-width HUD plate is tens of thousands of pixels every frame. `w`/`h` <= 0 draw nothing. The prelude wraps it as `fill_rect_a` |
| `fb_get(x,y) -> i64` | read a packed `0xRRGGBB` pixel |
| `fb_width() / fb_height() -> i64` | the framebuffer's size, 0 if there is none - a HUD cannot lay itself out without them |
| `save_ppm(path)` | write the framebuffer to a PPM |
| `window_open(w,h)` / `window_present() -> i64` | real-time window (1=open) |
| `key_down(code) -> i64` | keyboard (see `key_*` helpers) |
| `mouse_x()` / `mouse_y()` / `mouse_down() -> i64` | mouse |
| `gpu_render("<wgsl>", time_ms)` / `gpu_compute(...)` | run shaders on the GPU |

## Assets & text

| Builtin | Signature | Backed by |
|---|---|---|
| `load_ppm(path) -> i64` | PPM â†’ framebuffer | built-in |
| `load_image(path) -> i64` | **PNG/JPEG** â†’ framebuffer (REPLACES it - see below) | `image` crate |
| `image_open(path) -> i64` | **PNG/JPEG** â†’ a handle to measure, -1 on failure | `image` crate |
| `image_width(img)` / `image_height(img) -> i64` | its size. ABORTS on a handle that names no image | built-in |
| `image_pixel(img, x, y) -> i64` | one pixel packed `0xRRGGBB`, -1 outside the image | built-in |
| `image_mean_luma(img, x,y,w,h) -> f64` | mean Rec.709 brightness 0..255 of a region, -1 if it does not fit | built-in |
| `image_diff(a, b, x,y,w,h) -> f64` | mean absolute channel difference 0..255, -1 if it does not fit both | built-in |
| `image_samples(img, x,y,w,h, step) -> i64` | how many pixels that region and stride actually name ON the image, -1 for a degenerate rectangle. O(1) | built-in |
| `image_alive(img) -> i64` | does the handle still name an image | built-in |
| `image_free(img) -> i64` | release it (1 if it was live) | built-in |
| `load_font(path) -> i64` | load a TrueType/OpenType font | `fontdue`. OPTIONAL: a 5x7 ASCII font ships in the binary and is used when none is loaded, so text works with no asset. Load one to override it |
| `draw_text(x, y, str, px, color)` | draw text into the 2D framebuffer | alpha-blended through a loaded TTF; opaque whole-pixel glyphs from the built-in 5x7 font otherwise, scaled by `px / 7` and never below 1. Needs a `framebuffer()` - every 2D call is a no-op without one |
| `text_width(str, px) -> i64` | pixel width of `str`, for centring | answers for the built-in font too. It used to return 0 with no TTF loaded, so a centred label was centred at zero width |
| `play_note(semitone, ms)` / `play_sound(...)` | synth audio | `aurora-audio` |
| `play_wav(path) -> i64` | decode + play an audio file once (1 = played) | `hound` / `symphonia` |
| `scene_save(path)` / `scene_load(path)` | persist the ECS world | built-in |

### Measuring an image, versus loading one to draw

Two different jobs, and they were one builtin for a while, which was a trap.

`load_ppm` and `load_image` **replace the framebuffer**. That is right for what
they are for - putting a picture where you can draw on it. But the framebuffer is
also the HUD layer, and `r3d_capture` composites it over the 3D frame. So:

```
r3d_capture("a.png")     // fine
load_image("a.png")      // the framebuffer is now that picture, full screen
r3d_capture("b.png")     // b.png IS a.png - the scene is underneath it
```

`r3d_capture` still answers success, so nothing says a word. This is exactly how a
game's own check ended up comparing two frames that were the same file and
concluding that its renderer was drawing nothing.

`image_open` is the one to reach for when the point is to ASK something about
pixels. It holds the image off to one side, touches no drawing state, and the
frame it was decoded from goes on rendering:

```
let shot = image_open("shots/frame.png")
if shot < 0 { /* it is not there - say so, do not measure zero */ }
let mid = image_mean_luma(shot, 480, 120, 320, 480)
image_free(shot)
```

`image_diff` answers "are these the same picture" in one call, which is worth
having as a primitive: it is the check that catches a capture that silently did
not happen.

#### The two ways an image question fails, and why they answer differently

A question about the PICTURE answers `-1`: a point outside it, a region that does
not fit. That is a real answer, and `-1` rather than `0` because "black" and
"nothing there" must not be the same number - a check that reads zero and calls it
a dark frame is the failure these builtins exist to prevent.

A question asked THROUGH A HANDLE THAT NAMES NO IMAGE **aborts**, with a
diagnostic naming the handle. Every accessor used to answer `-1` there too and the
program ran on, so a freed handle, a made-up one and an unlucky rectangle were
indistinguishable - and `-1` is a number every caller already handles. The same
mistake on an entity has aborted since generational entity handles landed. Ask
`image_alive(img)` if you need to know; a handle you have not freed is live.

`image_open` answers `-1` for a file it could not read, and `-1` is not a handle,
so the check above is the one place that has to happen.

#### Sampling a region: `image_samples`

A check that counts pixels over a region walks `x + k*step`, `y + j*step` and asks
a question of each. `image_samples` is how many pixels that actually IS on the
image - the denominator - and it is the guard a hand-rolled counting loop forgets:

```
let seen = image_samples(shot, x, y, 48, 48, 2)
if seen == 0 { /* the box is off the frame - NOT "nothing found" */ }
```

A game's marker check read "0 pixels found" from a box that was wholly off the
frame and concluded the marker had not been drawn. Its sibling check, doing the
same job twenty lines away, guarded the case.

Two rules, each with a reason, because two region conventions in one module is
otherwise a trap:

* **counting CLIPS, means REJECT.** A marker box hangs off the edge of the frame
  on purpose and a counting loop counts the part that is on - measured, 625 of the
  2401 samples a 49x49 box centred at the corner visits. A mean over a clipped
  rectangle would be a mean with a silently different denominator, so
  `image_mean_luma` and `image_diff` still refuse a rectangle that does not fit.
* **the clip preserves sample PHASE.** The set is `x + k*step`, and clipping keeps
  the subset of that set which lands on the image. Snapping the origin to 0 would
  sample different pixels and move every threshold already tuned against a
  hand-written loop, with nothing saying so.

And `-1` means "I could not answer" while `0` means "I looked and found none": a
degenerate rectangle or stride, or a region nothing was sampled from, all give -1.
Those must not be the same number.

### Real audio assets

`load_sound` decodes a file ONCE into a cached mono buffer and hands back a handle, so
playing a sound costs no decode and no allocation. Accepted formats: **WAV, MP3,
OGG/Vorbis, FLAC, M4A/AAC, MKV, AIFF, CAF, ALAC, ADPCM** - the container is identified
by content, so a mislabelled extension still loads. WAV goes through `hound`; everything
else through `symphonia`. Returns `-1` if the file is missing or undecodable, and every
play function treats a negative handle as a no-op, so a missing asset degrades to silence
instead of a crash.

Buffers are resampled to the device rate at load, and playback shares them by `Arc`, so
sustained fire re-plays the same buffer with no copy.

| Builtin | Meaning |
|---|---|
| `load_sound(path) -> i64` | decode + cache, returns a handle (`-1` on failure) |
| `play_sound_handle(h, vol)` | play a loaded sound (`vol` 0..100) |
| `play_sound_handle_at(h, vol, x, y, z)` | the same, positioned for the 3D listener |
| `audio_plays() -> i64` | how many library sounds have been played, ever |
| `audio_last_sound() -> i64` | the handle most recently played, or -1 |
| `music_now() -> i64` | the handle of the bed currently playing, or -1 |
| `music_starts() -> i64` | how many times a bed has been started (a bed relaunched every frame never advances) |
| `play_music(h, vol)` | start a looping music bed (replaces any current bed) |
| `music_volume(vol)` | change the bed's level WITHOUT restarting it |
| `music_stop()` | stop the bed |
| `play_ambience(h, vol)` | start a looping ambience layer, mixed under music |
| `sound_alive(h) -> i64` | does the handle still name a decoded sound |
| `sound_free(h) -> i64` | release the decoded buffer (1 if it was live) |

Because `music_volume` does not restart playback, a long track can stay continuous while
the game moves its level - which is what you want for a score that reacts to state.

#### Giving a sound back, and the one handle that is a no-op

`load_sound` had NO release: it was the only resource in the builtin table a
program could not hand back. A decoded bank is not small, and reloading one is not
exotic - measured, 85.8 KB per load of a single 44 KB wav, exactly linear over
1200 loads, and 54.1 MB for each reload of a real 34-file bank. A game whose
"already loaded" flag lives in something a world reset destroys re-decodes the
whole bank and leaks the previous one. `sound_free` is that release.

It is deliberately NOT a dedup on the path instead. Two loads of one file that
answered the same handle would mean freeing either kills both, which is exactly
the aliasing a generational handle exists to prevent. Load what you need, free it
when the thing that needed it is gone.

Freeing a sound that is still playing is safe: the mixer holds its own reference
and the voice finishes. What does not survive is the claim `music_now()` makes
about it - freeing the current bed clears `music_now()` to -1, because a query
that named a handle resolving to nothing would be worse than no query.

**`-1` is the one silent no-op, and every other bad handle aborts.** `load_sound`
answers -1 for a file it could not read, and a game may hold an unloaded slot at
-1 on purpose, so every play function ignores it. Any OTHER handle that names no
sound aborts with a diagnostic rather than being quietly dropped.

That matters because of what the audio counters are for. `audio_plays`,
`audio_last_sound`, `music_now` and `music_starts` exist so a headless run can
tell "the fight played twenty-six sounds" from "the assets were never staged and
the game ran in silence". They used to move BEFORE the handle was looked up:
`play_sound_handle(9999, 100)` counted a play and `play_music(4242, 100)` reported
`music_now() = 4242` for a bed that was never loaded - so the check agreed with
the exact failure it exists to catch. Every one of them now moves only after the
engine has the samples in hand.

## Determinism & data

Seeded RNG (deterministic BY DEFAULT - a fixed seed unless `srand` is called):

| Builtin | Signature |
|---|---|
| `srand(seed)` | reseed the stream (same seed = same sequence, any machine) |
| `rand() -> f64` | uniform in `[0, 1)` (53 random bits, SplitMix64) |
| `rand_range(lo, hi) -> f64` | uniform in `[lo, hi)` |
| `rand_int(lo, hi) -> i64` | uniform integer, **inclusive** both ends |

Fixed timestep: `set_fixed_dt(dt)` pins `frame_dt()` to exactly `dt` per call
(and advances a virtual clock); `set_fixed_dt(0.0)` restores the wall clock.
The `AURORA_FIXED_DT` env var does the same for unmodified programs - the
test-harness hook for reproducible runs.

**The simulation clock.** Frame time is what the display did; tick time is what
the simulation did, and game rules belong on the second. A window stated in
ticks - invulnerable from tick 6 to tick 27 - means the same thing on every
machine only because ticks are a fixed length.

| Builtin | Meaning |
|---|---|
| `set_tick_rate(hz)` | ticks per second, default 60. Values outside `1..=1000` are ignored rather than allowed to produce a zero or negative step |
| `tick_count() -> i64` | fixed ticks simulated so far; advances at the configured rate however long frames take |
| `in_fixed_step() -> i64` | 1 while a `stage(FixedUpdate)` system is running. A frame runs BETWEEN ticks, so a length armed there is already one tick old when the first fixed system sees it; `Timer::start_for` asks this so no caller has to know which clock armed it |
| `tick_rate() -> f64` | the rate the fixed clock is stepping at, in ticks per second. The reader for `set_tick_rate`: without it a program that needs the rate keeps the number it passed in, which is a copy of a fact the engine already holds, and the copy is what drifts |
| `pin_frame_to_tick()` | pin `frame_dt()` to exactly one fixed step, so the frame clock and the simulation clock cannot disagree. `set_tick_rate(hz)` followed by `set_fixed_dt(1.0 / hz)` is one intention written as two calls that must agree, and every caller spelling the second half is a place they can drift apart - this states the relation once, where both clocks live |
| `tick_delta() -> f64` | the fixed step in seconds - what a fixed-rate system integrates with, never `frame_dt()` |
| `tick_alpha() -> f64` | position between the last tick and the next, `0..1`. Interpolating render positions by it removes the judder you get when frame rate and tick rate disagree |

The clock is per-thread, so a server and a client in one process keep separate
simulated time. A stalled frame owes many steps at once; at most 8 run and the
remaining debt is dropped, because chasing all of it makes the next frame longer
still and the program never catches up. Losing simulated time after a stall is
visible and survivable; locking up is not.

Parsing: `is_i64(s) -> bool` / `parse_i64(s, fallback) -> i64`, and `is_f64` /
`parse_f64(s, fallback) -> f64`. The fallback is an ARGUMENT rather than a built-in
zero, so the guess is written at the call site where a reader can see what
"unparseable" was taken to mean - a `parse` that folds bad input into 0 makes a
corrupt save read as a level-0 character with no souls, confidently. Ask the
predicate first wherever a wrong answer would be worse than none.

Text files: `read_file(path) -> str` ("" if unreadable - discriminate with
`file_exists(path) -> bool`), `write_file(path, contents) -> bool` (creates
parent directories). `save_png(path)` writes the 2D framebuffer as a PNG
(`save_ppm`'s tool-friendly sibling).

## Process environment

The program's own command line and environment, so one binary can dispatch its
own role (`--host`, `--dedicated`, `--verify <name>`).

| Builtin | Signature | Notes |
|---|---|---|
| `sys_argc()` | `-> i64` | argument count, **including** argv[0], so always >= 1 |
| `sys_arg(i)` | `-> str` | the i-th argument; `""` when `i` is out of range either way |
| `sys_env(name)` | `-> str` | an environment variable, or `""` when unset |

`sys_arg(0)` is the program **as invoked**: the executable's path for a binary
built with `aurorac build`, and the source file's path under `aurorac run`.
`sys_arg(1..)` are the program's own arguments and are identical either way, so
a program reads the same command line however it was compiled:

```sh
aurorac build game.aur -o game.exe && ./game.exe --host 45123
aurorac run   game.aur --host 45123        # same sys_arg(1) / sys_arg(2)
aurorac run   game.aur -- --host 45123     # a leading `--` is dropped
```

An unset variable and one set to the empty string both read as `""`, so use a
sentinel value (not emptiness) if you must tell them apart.

JSON (backed by `serde_json`; handles are `i64`, 0 = invalid/absent, reading a
bad handle is always safe). Load content as data at boot instead of hardcoding
tables:

| Builtin | Meaning |
|---|---|
| `json_parse(text) -> h` / `json_load(path) -> h` | parse (0 + stderr diagnostic on error) |
| `json_get(h, key) -> h` / `json_at(h, i) -> h` | O(1) child handles, no copying |
| `json_len(h)` | array length / object entry count / string bytes |
| `json_num(h) -> f64`, `json_int(h)`, `json_bool(h)`, `json_str(h) -> str` | leaf reads |
| `json_kind(h)` | -1 invalid, 0 null, 1 bool, 2 number, 3 string, 4 array, 5 object |
| `json_has(h, key)`, `json_key(h, i) -> str` | probing / key iteration (document order) |
| `json_new_obj()`, `json_new_arr()` | mutable builders (saves, telemetry) |
| `json_set(h, key, child)`, `json_set_num/str/bool(h, key, v)` | object writes |
| `json_push(h, child)`, `json_push_num/str(h, v)` | array appends |
| `json_to_str(h) -> str`, `json_write(h, path) -> bool` | pretty serialization |
| `json_free(h)` | release a handle (sub-handles keep the document alive) |

**Handle lifetime.** `json_free` returns the handle's slot for reuse, so
parse-and-free in a loop - a server handling one document per request - stays
bounded. A freed handle is invalidated rather than recycled: the next
`json_parse` may land in the same slot, but the old handle keeps reading as kind
`-1` instead of quietly answering with the new document. Every handle you are
given is yours to free, including the child handles from `json_get`/`json_at`;
holding them all while walking a large array keeps that many nodes (and the
document behind them) alive, exactly as it would in C.

**A blob move is whole or it is refused.** Every `_into` / `_from` above resolves
through the same bounds point `f32_load` and `f32_copy` use, so a negative index is
refused rather than clamped to element 0, and a range past the end is refused rather
than TRUNCATED. A short move that silently transfers fewer floats is how a game reads
half a state and believes it: the caller cannot tell a 32-float state from the first
five floats of one, because both would come back as "success". Size the blob with
`net_world_len` / `f32_blob_len` first.

## Headless harness (capture, scripted input, tapes)

`AURORA_HEADLESS=1` runs any windowed game with NO window/event loop: presents
just advance a frame counter, 3D lives on a surface-free device, and
`AURORA_MAX_FRAMES=N` makes present report "closed" after N frames so any
unmodified `while r3d_present() { }` loop exits cleanly. If no GPU adapter
exists the run prints `aurora: HEADLESS-NO-GPU` and closes - runners must treat
that as BLOCKED, never as a pass.

- `r3d_capture(path) -> bool` / `r3d_capture_size(path, w, h) -> bool`: render the
  queued scene offscreen to a PNG - THE SAME FRAME the window would present.
  The scene's post-process (`r3d_blur`, `r3d_speedlines`, `r3d_damage`) is
  composited, then the HUD framebuffer on top (source-over on the HUD's alpha,
  by the same rule as the live overlay). Headless-only; call it INSTEAD of
  `r3d_present` for a captured frame.

  Both of those used to be false. A capture composited NO post-process at all -
  measured, the same scene captured with every overlay at full strength and with
  every overlay off differed by `image_diff` **0.0 exactly** - so every
  capture-based check was structurally blind to the entire overlay layer, and a
  regression that pinned the damage vignette on, or off, would have passed all of
  them. And `r3d_capture_size` PERMANENTLY resized the scene and its camera
  aspect: on a 320x180 window the world origin at z = -10 projected to
  (160, 90), and after one 1280x720 capture the identical point projected to
  (640, 360), while `surface_w`/`surface_h` went on reporting 320x180. A capture
  now restores the scene it captured, so taking a screenshot is invisible to the
  program being screenshotted.
- Input injection (indistinguishable from a player; works windowed too):
  `inject_key(code, down)`, `inject_mouse_move(dx, dy)`,
  `inject_mouse_pos(x, y)`, `inject_mouse_button(b, down)`,
  `inject_scroll(dy)`, `inject_char(c)`. A game with rebindable actions presses
  `inject_action(action, down)` instead, which sends whichever of the two that
  action is bound to.
- Tapes: `AURORA_INPUT_RECORD=file` writes one line of full input state per
  present; `AURORA_INPUT_REPLAY=file` replays it (real input is overridden)
  and CLOSES the window when the tape ends. Replay + `srand` defaults +
  `AURORA_FIXED_DT` reproduce a session bit-for-bit
  (see `examples/headless_capture.aur` - captures hash-identical on replay).
  `AURORA_FIXED_DT` takes precedence over `set_fixed_dt`, so a game runs at a
  fixed step under verification even if it requests wall-clock in play.
- Debug overlays (appear in captures, for rig/hitbox audits):
  `r3d_debug_skeleton(h, px,py,pz, yaw, scale, r,g,b)` draws a model's bones;
  `phys3d_debug_draw(r,g,b)` draws every physics collider as a wireframe
  (box/sphere/capsule) so you can verify hitboxes align with the mesh.
`audio_plays` / `audio_last_sound` are how a HEADLESS run is asked whether the game
actually made a noise. `audio_capture_save` renders synthesized notes only, and both
handle-play functions used to return early under headless before they had even looked
at the handle - so nothing a script could ask distinguished "the fight played
twenty-six sounds" from "the assets were never staged and it ran in silence". A check
written against that could only assert the files LOADED, which is not the thing that
matters. A negative handle deliberately does not count, so the silent build is exactly
the one that reports zero.

- Offline audio: under headless, `play_note`/`play_sound` record their events
  (not the device); `audio_capture_save(path) -> bool` renders them to a 16-bit
  WAV at their virtual timestamps, so synthesized audio can be `wav-audit`ed.
  Audio playback is otherwise a device no-op under headless (deterministic).

## Networking (reliable UDP)

`net_bind(port)`, `net_connect(host, port)`, `net_send(msg)`, `net_recv() -> str`.
`net_bind` must come first: `net_connect` points an existing local endpoint at a peer, so
without one there is nothing to point.

## Multiplayer (authoritative server + client prediction)

A generic, game-agnostic framework for a multiplayer movement shooter: an
authoritative UDP server with N clients, **client-side prediction** of the local
player, **server reconciliation** (snap to authoritative + replay unacknowledged
inputs), and **snapshot interpolation** of remote players. The engine owns the
machinery but **no gameplay**: each tick it runs your own simulation step,
registered from Aurora with `net_sim`, over an opaque per-player state blob.
Prediction, rollback replay, and server authority all call that same step, so
they cannot drift.

The contract: a player's state is a block of `f32` floats. The engine reads only
`state[0..3]` = x,y,z and `state[3]` = yaw (for transforms / interpolation /
lag-comp); every other float is yours (velocity, timers, flags). Read and write
the blob from your sim with `f32_load(b, i)` / `f32_store(b, i, v)`, or a whole
span at once with `f32_fill` / `f32_copy` (see Float blobs). They have not been raw
pointers since blobs became checked handles.

| Builtin | Signature | Notes |
|---|---|---|
| `net_host(port) -> i64` | start an authoritative server | the host is also player 0 |
| `net_join(host, port) -> i64` | join as a predicting client | 1 on success |
| `net_sim(\|state, input\| {...}, state_len, input_len)` | register the game's sim step | a closure run natively over `f32` state/input blobs; `state_len`/`input_len` floats each |
| `net_send_input(input_array) -> i64` | submit a frame's input | from an `[f64; n]` blob; predicts locally + sends; returns the input seq |
| `net_update(dt)` | pump the network | server simulates + broadcasts; client reconciles + interpolates |
| `net_spawn_at(x, y, z)` | set the local spawn point | |
| `net_my_id() -> i64` / `net_is_server() -> i64` | identity | |
| `net_player_count() -> i64` / `net_player_id_at(i) -> i64` | iterate players | |
| `net_player_x/y/z/yaw(id) -> f64` | a player's transform | predicted for the local player, interpolated for remotes |
| `net_local_x/y/z/yaw() -> f64` | the local player's transform | shorthand for the predicted self |
| `net_state(id, i) -> f64` / `net_local_state(i) -> f64` | read any game-defined state float | velocity, flags, etc. |
| `net_interest(radius)` | relevancy radius | clients are only told about players within it |
| `net_hit_radius(r)` | per-player hit sphere radius | used by the lag-compensated raycast and melee sweep |
| `net_fire(ox,oy,oz, dx,dy,dz, weapon)` | lag-compensated hitscan | server rewinds targets to the shooter's view; `weapon` is a 0..255 id carried through to `net_server_hit_weapon` so the server can apply per-weapon damage |
| `net_melee(ox,oy,oz, fx,fy,fz, weapon)` | lag-compensated melee swing | everything within `weapon`'s reach of the origin and inside its arc about the facing, rewound to the swinger's view. **Cleaves**: every target covered reaches the host's validated-hit queue, and `net_hit_player` reports the nearest for the hitmarker. The reach and the arc are the HOST's (`net_weapon`), never the caller's - they used to be parameters here and travelled on the wire, so a client chose the geometry of its own swing |
| `net_weapon(id, reach, arc_degrees, range)` | HOST: define weapon `id` (0..255) | THE definition a swing and a shot are judged by, for the host's own attacks and every client's alike. An id nobody defines keeps a bounded default (2.5 m reach, a 120 degree arc, 250 m range) rather than an unbounded one |
| `net_shot_tolerance(m)` | HOST: how far a reported shot/swing origin may be from the host's own copy of the shooter | default 3 m (eye height, a body's width, and a step of movement). Past it the action is refused, so a client cannot fire from somewhere it is not |
| `net_dt_input_slot(slot)` | declare which input slot carries this frame's timestep | the host then charges each input the simulated time it claims, against a budget the real clock refills: ten inputs per host frame buy one frame of movement instead of ten, and an honest client at any frame rate still has every input applied. The declared step is clamped (1/480 s .. 1/20 s) and the clamped value is written back before the sim runs, so `dt = 0` cannot buy unlimited steps. Undeclared, the budget counts STEPS, which still bounds the amplification but ties movement rate to the host's frame rate - declare it |
| `net_hit_player() -> i64` / `net_hit_x/y/z() -> f64` | last validated hit | player id (-1 none) + world point |
| `net_set_object_size(i, radius, half_h)` | size an object's lag-comp collider | a vertical capsule; `half_h` 0 is a sphere. Default is crate-sized, so anything larger must say so or swings that visibly connect will miss |
| `net_set_object_state(i, slot, v)` (host) / `net_object_state(i, slot) -> f64` | per-object game state | six floats an object carries besides its pose, replicated with it. What they mean is the game's business, as with `net_state` for players |

**World objects** are the channel for anything server-owned that is not a player:
a crate, or a boss. Nobody predicts them - the host decides what they are doing
and every other machine is told - which is what makes a boss's telegraph the same
telegraph on every screen. They are recorded into lag compensation each tick, so
`net_fire` and `net_melee` can hit them, and they are re-sent whenever any slot
changes, state included: a boss winding up does not move, and change detection
that watched only the pose would show every other player a statue.
| `net_set_meta(slot, v)` / `net_player_meta(id, slot) -> f64` | per-player gameplay scalars (hp, shield, kills) | **f32 on the wire**: a value needing more than 24 bits of mantissa comes back rounded |
| `net_player_state(id, slot) -> f64` | read any replicated state float of a player | the transform is slots 0..4; everything past it is the game's, exactly as the sim wrote it |
| `net_player_input(id, i) -> f64` | what a player is TRYING to do | the authority acts on this for doors, purchases and revives; answers for the local player too, so one code path drives the whole squad |
| `net_set_local_state(slot, v)` | publish where THIS peer's body is | for a mover that lives in a physics world; call before `net_send_input` |
| `net_state_into(id, blob) -> i64` | read a player's whole replicated state into an `f32` blob | the bulk form of `net_player_state`. Returns the floats moved |
| `net_local_state_into(blob) -> i64` | read THIS peer's whole replicated state into a blob | |
| `net_set_local_state_from(blob) -> i64` | publish THIS peer's whole replicated state from a blob | the bulk form of `net_set_local_state` |
| `net_player_input_into(id, blob) -> i64` | read a player's whole latest input into a blob | the bulk form of `net_player_input` |
| `net_set_bot_input(i, input_blob)` (host) | drive bot `i` this frame | the bot's input lands in the SAME queue a networked client's does and is drained by the same loop, so a bot is a locally-driven player rather than a separate kind of thing |
| `net_send_input_blob(blob) -> i64` | submit this frame's input from a BLOB | the exact converse of `net_set_bot_input`, so one buffer drives a networked player and a bot instead of being copied between two shapes. Returns the input seq |
| `net_world_into(ch, blob) -> i64` | read a whole world array into a blob | the blob must hold at least `net_world_len(ch)` floats |
| `net_set_world_from(ch, blob) -> i64` | HOST: publish a whole world array from a blob | the blob's own length becomes the array's length, so how long it is has one answer |
| `net_object_state_into(i, blob) -> i64` | read an object's whole game-state block into a blob | |
| `net_set_object_state_from(i, blob) -> i64` | HOST: write an object's whole game-state block from a blob | |
| `net_owned_movement(on)` (host) | 1 = every peer owns its own body and the host relays it; 0 = the host re-simulates each client | default 0. Owned movement suits co-op PvE: it cannot drift, since a body has one simulator. Combat stays host-authoritative either way |
| `net_set_world_len(ch, n)` / `net_set_world(ch, i, v)` (host) | publish world array `ch` (0..3) | state every peer must agree on that no transform implies - level layout, entity tables. Separate channels so state that changes every frame does not drag along state that changes once a round |
| `net_world_len(ch) -> i64` / `net_world(ch, i) -> f64` / `net_world_gen(ch) -> i64` | read one | on a client the length is 0 until a COMPLETE version of that channel arrives, so it doubles as "do I have it yet?" |
| `net_set_tag(v)` / `net_player_tag(id) -> i64` | one EXACT 64-bit token per player | replicated verbatim - use it for fingerprints, seeds, ids and bitmasks, which an f32 meta slot silently rounds |

Snapshots are **delta-compressed** (only changed, in-interest players, with periodic
keyframes), so idle players cost almost nothing.

A loop: once, register your movement step with `net_sim` and host/join; then each
frame build the input blob, `net_send_input(blob)`, `net_update(dt)`, point the
camera at `net_local_*`, and draw every player with `net_player_*`. See
[`examples/netcode.aur`](../examples/netcode.aur), which is that loop and nothing
else - no window, no GPU - and
[`examples/mp_shooter3d.aur`](../examples/mp_shooter3d.aur) for the whole game.

## Physics - Rapier 2D (`phys_*`)

Real rigid-body simulation. Positions are body centres; units are whatever your
game uses (e.g. pixels). Bodies are referenced by an `i64` handle.

| Builtin | Signature | Notes |
|---|---|---|
| `phys_init(gx, gy)` | create/reset the world with gravity | |
| `phys_add(x, y, hw, hh, dynamic) -> i64` | box (half-extents); `dynamic` 1/0 | returns a handle |
| `phys_remove(h) -> i64` | destroy a body and its collider | 1 if removed, 0 if `h` was already dead; `h` stays dead afterwards |
| `phys_alive(h) -> i64` | is `h` still a live body | 1/0; tells "removed" from "sitting at the origin" |
| `phys_step(dt)` | advance the simulation | |
| `phys_x(h) -> f64` / `phys_y(h) -> f64` | body centre | |
| `phys_vel_x(h)` / `phys_vel_y(h) -> f64` | linear velocity | |
| `phys_set_vel(h, vx, vy)` / `phys_set_pos(h, x, y)` | set state | |
| `phys_apply_impulse(h, ix, iy)` | instantaneous (jumps, knockback) | |
| `phys_apply_force(h, fx, fy)` | continuous force | |
| `phys_raycast(x, y, dx, dy, max) -> f64` | distance to first hit, or `-1` | run after `phys_step` |

## Pathfinding - weighted A\* (`nav_*`)

| Builtin | Signature |
|---|---|
| `nav_init(w, h)` | create a grid |
| `nav_wall(x, y, blocked)` | mark a cell blocked (1) / open (0) |
| `nav_find(sx, sy, gx, gy) -> i64` | A* search; returns path length in cells, or `-1` |
| `nav_x(i) -> i64` / `nav_y(i) -> i64` | read the i-th path cell |

## 3D rendering, models, and animation (`r3d_*`)

A real GPU forward renderer (wgpu): indexed meshes with a depth buffer, a
perspective camera, directional + ambient lighting, base-color textures, and GPU
vertex skinning. It shares the live window's device, so 3D draws straight to the
window. Colors are 0..1 floats; angles are radians; handles are `i64`.

| Builtin | Signature | Notes |
|---|---|---|
| `r3d_load_model(path) -> i64` | load `.gltf`/`.glb`/`.obj`/`.fbx` | meshes, materials, skeleton, clips; -1 on failure. REFUSED, with -1 and a message, while a character recipe is pending (`r3d_clip_rig`/`r3d_clip_add`/`r3d_part_add` gather one and only `r3d_load_character`/`r3d_load_assembly` consume it) - a plain load in between used to leave the gathered clips to attach silently to the NEXT character, shifting every clip index after them under any index-addressed caller. It also complains, once, when the skeleton it loaded POSES TO A POINT: a clip-only export carries no rest pose and zeroed translation channels, so playing it collapses the whole upper body onto the hip while every joint builtin answers plausible finite coordinates about it |
| `r3d_free_model(h) -> i64` | release a model/primitive handle | frees its GPU meshes and materials; 1 if freed, 0 if the handle was already dead |
| `r3d_model_extent(h,axis) -> f64` | half-extent of the model's bounding box | axis 0/1/2 = x/y/z, in model space and before draw scale; **NaN** for a dead handle or a bad axis. 0.0 is a real half-extent - a flat plane has one - so it could not also mean "no such model", which is exactly what stopped this being the number that revealed a collapsed rig |
| `r3d_model_centre(h,axis) -> f64` | centre of the model's bounding box | relative to the model's origin, so a model standing on its origin reports a positive `y`; **NaN** for a dead handle or a bad axis, for the same reason as `r3d_model_extent`: 0.0 is the centre of anything built symmetrically about its own origin |
| `r3d_make_box(r,g,b) -> i64` | unit cube primitive | greybox geometry |
| `r3d_make_sphere(segments,r,g,b) -> i64` | UV sphere primitive | |
| `r3d_make_plane(size,tiles,r,g,b) -> i64` | ground plane in XZ | `tiles` repeats the UVs |
| `r3d_camera(ex,ey,ez, tx,ty,tz, fov_deg)` | eye, look-at target, vertical FOV | |
| `r3d_light(dx,dy,dz, r,g,b, ambient)` | directional light + ambient | |
| `r3d_clear(r,g,b)` | background color | |
| `r3d_begin()` | start a frame (clear the draw queue) | call once per frame |
| `r3d_draw(h, px,py,pz, yaw,pitch,roll, scale)` | queue a model at a transform | Euler radians, uniform scale |
| `r3d_draw_tint(h, px,py,pz, yaw,pitch,roll, scale, r,g,b)` | the same, with the albedo shifted | an ADDITIVE offset, so negative components darken and `0,0,0` is exactly `r3d_draw`. Per draw rather than per model, so the same handle can be drawn light and dark in one frame - a game gets damage flashes and enemy variants from it without a second copy of the mesh |
| `r3d_draw_flash(h, x, y, z, yaw, pitch, roll, scale, r, g, b)` | draw a model with rgb added as emissive LIGHT, after the texture | `r3d_draw_tint` shifts the base colour and the texture multiplies afterwards, so on a dark surface it scales an already-small number and cannot brighten anything: measured on black armour whose own pixels average 14.9 of 255, driving that tint all the way to -1.0 moved the picture by 2.13. There is no value of it that reads. This adds light instead, which is the mechanism a hit flash or a heat glow needs, and it is the same one the energy shield already used without the Fresnel |
| `r3d_draw_scaled(h, px,py,pz, yaw,pitch,roll, sx,sy,sz)` | queue a model with a PER-AXIS scale | one unit-cube mesh can then be every wall, floor and pillar in a level. Without it a box-built level needs a mesh per distinct size, which turns making a room resident into GPU uploads - exactly what a streamed level must avoid |
| `r3d_draw_skinned(armor, host, px,py,pz, yaw,pitch,roll, scale)` | queue `armor` deformed by `host`'s current pose | for gear that must move with a character without owning a skeleton: the `armor` mesh carries per-vertex joint weights in the HOST's joint order, and this feeds it the host's skin matrices. Skins from the host's FULL pose, so `r3d_hide_joint` on the host (hiding covered body parts) never collapses the gear worn over them |
| `r3d_clip_name(h, i) -> str` | the asset's own name for clip `i` | `""` for a stale handle or an out-of-range index. Use it to discover what a model actually contains |
| `r3d_clip_index(h, name) -> i64` | find a clip BY NAME | -1 when the model has no such clip. Prefer this to a literal index: exporters emit clips in whatever order they like, and a stale index silently plays the WRONG animation instead of failing. An armature prefix is tolerated, so `"Walk"` matches `"CharacterArmature|Walk"`, and matching is case-insensitive |
| `r3d_show_joints(h)` | undo every `r3d_hide_joint` on a model | lets a pooled character be reused without reloading it |
| `r3d_joint_index(h, name) -> i64` | find a JOINT by name | -1 when the model has no such joint. The bone-attachment counterpart of `r3d_clip_index`, and the reason to prefer it is the same: a hardcoded joint index welds a weapon to the wrong bone the moment the rig is re-exported. Tolerates an armature prefix, ignores case |
| `r3d_joint_pos(h, joint, axis) -> f64` | where a joint is in the MODEL's own space | **NaN** for a stale handle, a joint the model does not have, or an axis outside 0..2. It answered 0.0, and the origin is a place a joint really can be - so a hitbox on a missing joint sat at the body's feet and read as a weapon that misses rather than as a broken build - while a negative joint index was clamped to 0 and answered about the root. For a world position use `r3d_joint_world` rather than applying the host transform yourself |
| `r3d_joint_world(h, joint, axis, x, y, z, yaw, scale) -> f64` | where a joint is IN THE WORLD, for a host drawn at that placement | `r3d_joint_pos` answers in the model's own space, so every caller wanting a world position was applying the host scale, rotation and translation itself - re-deriving the composition the renderer already does in `draw_on_joint`. The placement is a parameter rather than remembered state, because a joint's world position is only meaningful against one |
| `r3d_yaw_rotate(yaw, lx, lz, axis) -> f64` | turn a LOCAL offset by a yaw into world space in the renderer's handedness (`axis` 0 = x, 2 = z) - the rotation `r3d_draw` applies, on its own. Without it a caller placing anything relative to a turned object writes `x*cos + z*sin` / `-x*sin + z*cos` by hand, and the sign of the second row looks obviously right in both directions |
| `r3d_joint_basis(h, joint, axis, comp, yaw) -> f64` | one column of a joint's world rotation basis: which way it FACES | `axis` picks the column (0/1/2), `comp` the component. Normalised. Lets a caller compute the DIRECTION a socketed prop points - rotate the prop's own axis by the socket and read the world vector - instead of judging a grip from a render. A picture that looks plausible is how a wrong weapon grip survives |
| `r3d_clip_joint_world(h, clip, t, joint, axis, x, y, z, yaw, scale) -> f64` | where a joint is IN THE WORLD when a CLIP is sampled at a TIME | The asset-side twin of `r3d_joint_world`, and the difference is a layering one. `r3d_joint_world` answers about the pose ON SCREEN, so a game rule using it to decide something is asking the animator what is true - and gets the rest pose for any body whose clip failed to load. This is a pure function of authored data, so a simulation that already owns which move is out and how far through it can place a hitbox on the weapon without asking the presentation layer anything. It costs a WHOLE POSE: this line used to claim "only the chain from the root to `joint` is resolved, so the cost is that chain's depth and not the skeleton's size", which was never true of the function it described - the clip is sampled into an n-element pose BEFORE anything is resolved, so a 70-bone rig is paid for in full whichever joint you ask about. AUDIT item 17's cost model was built on that sentence and was wrong by about 500x. So asking about a whole rig this way is quadratic in the rig: the renderer already answers the whole skeleton in one pose (`Scene::clip_joint_worlds` / `clip_joint_bases`), and the builtin that exposes it is waiting on the array-argument work - see AUDIT item 17 |
| `r3d_clip_joint_basis(h, clip, t, joint, axis, comp, yaw) -> f64` | which way a joint POINTS on one frame of one clip | The direction half of the pair. A blade is a segment, so a hitbox on a weapon needs where the fist is AND which way the blade leaves it; with only the position, a hitbox can only ever be a sphere at the hand |
| `r3d_clip_joint_ok(h, clip, joint) -> i64` | can this rig answer about that joint in that clip at all? | 1 only when the model really has that clip AND that joint. It used to answer 1 for a clip that does not exist, because it went through the same `clip.max(0)` clamp as the readers it exists to guard - the escape hatch had the defect it was the escape from. The two above answer NaN now rather than the origin, so this is a convenience rather than the only defence: ask it once when a rig loads instead of testing a magic number every tick |
| `r3d_joint_name(h, i) -> str` | the name of joint `i` | `""` for a stale handle or a bad index; pair it with `r3d_joint_dump` when discovering a rig |
| `r3d_joint_dump(h)` | print every joint index, name and parent to stdout | rig discovery: run it once to see what a model's skeleton is called, then bind by name |
| `r3d_hide_joint(h, joint)` | hide one skin joint's geometry | collapses that joint's skinning matrix to the bone, so geometry weighted to it shrinks to a point AT THE BONE: first-person arms drop the torso/head/legs, and a body part covered by gear stops clipping through it. ANY joint the rig has - the mask was 64 bits wide with no complaint past the end, so joint 64 and up could not be hidden on a rig with more than 64 bones, and Mixamo's with fingers is 65. A joint the rig does NOT have is refused loudly. ACCUMULATES: clear it with `r3d_show_joints` |
| `r3d_anim_play(h, clip, looping, speed, fade)` | ensure this clip is the one playing | IDEMPOTENT: calling it every frame with what is already running only updates `speed`, it does not re-seed the clock. That is what lets a frame loop state what should be on screen. It used to restart unconditionally, so every caller had to hand-roll a guard and the ones that forgot froze the character on frame 0 - a body that jitters and never completes a transition. `fade` crossfades from the current clip over that many seconds (0 = snap) |
| `r3d_anim_restart(h, clip, looping, speed, fade)` | play from the top even if already playing | the explicit "again", for the combo step that reuses one clip. Rare by design: if you are calling this from a frame loop, you want `r3d_anim_play` |
| `r3d_anim_update(h, dt)` | advance the current clip | per frame |
| `r3d_anim_seek(h, t)` | jump the current clip to `t` seconds | for state that is already true when you first see it - a body that went down ten seconds ago should be lying on the floor, not starting to fall over again. Cancels any crossfade in progress |
| `r3d_clip_count(h) -> i64` | number of animation clips | |
| `r3d_clip_duration(h, i) -> f64` | how long clip `i` runs, in seconds | **-1.0** when there is no such clip - a duration is never negative, and 0.0 used to mean a stale handle, an index the model does not have AND a legitimate single-frame clip all at once, which made the one number that could have validated an index useless for it. The number that lets an animation be matched to a rule: a swing whose hitbox opens on tick 42 wants `duration / (42/60)` as its speed. Playing every attack at 1.0 instead is what makes a moveset feel disconnected from what it does |
| `r3d_anim_done(h) -> i64` | 1 when the current non-looping clip has played out | always 0 while the clip loops. Answered here rather than by exposing raw time, because "compare the time to the duration and get the looping case right" is exactly the check that rots when it is written five times. This is how a one-shot sequences into the next state without a second timer kept beside the animation's own |
| `r3d_anim_done_upper(h) -> i64` | the same, for the upper-body overlay | the overlay keeps its own clock, so `r3d_anim_done` (which reads the base layer) cannot answer for it. Without this a masked overlay can be started and stopped but never SEQUENCED - a guard built as begin/hold/end on the arms has no way to learn its raise has finished, and sits on the first clip forever |
| `r3d_anim_time(h) -> f64` | seconds into the current clip | |
| `r3d_anim_speed(h) -> f64` | the rate the base clip is actually being played at (1.0 = as authored) | -1.0 for a handle that is not a model, because 0.0 is a legitimate rate - a body held on one frame - and a sentinel that collides with a real answer cannot be acted on. Completes `r3d_anim_clip` (which) and `r3d_anim_time` (how far), so the three describe one layer. Added because a game that retimes a clip to meet a tick budget could not check the result against anything but the number it had just calculated: both operands of the assertion came from the code under test, so it held whatever that code did |
| `r3d_clip_root_dx/dy/dz(h, i, t0, t1) -> f64` | ROOT MOTION OF A CLIP BETWEEN TWO TIMES, in metres, in the model's own space | the question `r3d_root_dx` cannot answer. That one reports how far the LAST `r3d_anim_update` moved the body: a fact about the renderer's last call, destroyed by the next one, and `owner` - so a `stage(FixedUpdate)` system could not ask it at all. This is a fact about an ASSET and two times, so it is `shared`, it gives the same answer from any thread, and a tick can ask it for exactly the interval that tick covered. A wrap is a LAP: when `t1 < t0` the clip's whole travel is added once, because a cycle that came round did not run backwards. 0.0 for a stale handle, an index the model does not have, or a clip authored in place - every locomotion loop is. Driving a body from this instead of from the frame's reading is what makes authored travel a property of the simulation rather than of the frame rate; see [Root motion](#root-motion) |
| `r3d_root_dx/dy/dz(h) -> f64` | ROOT MOTION: the ground the last `r3d_anim_update` covered, in metres | in the MODEL'S own space, so rotate it by the yaw you draw with and scale it by the scale you draw at. Add it to the character's position and the mesh, its collider and its hitbox travel exactly the distance the clip was authored to travel: a lunge reaches, a roll clears. 0 before the first update and 0 for a clip authored in place - every locomotion loop is, because a walk cycle's ground speed belongs to the game. See [Root motion](#root-motion) |
| `r3d_anim_clip(h) -> i64` | WHICH clip is playing | -1 for a handle that is not a model. `r3d_anim_done` and `r3d_anim_time` both answer about the current clip without ever saying which one it is, so a state machine without this keeps its own copy of what it last asked for - and that copy goes stale the moment anything else plays a clip on the same model |
| `r3d_anim_clip_upper(h) -> i64` | which clip the upper-body overlay is playing | -1 when no overlay is running |
| `r3d_anim_blend(h, a, b, weight, speed, fade, looping)` | hold a SUSTAINED blend of two clips on the base layer | Not a crossfade: the pair is the pose, held at `weight`, and called every frame to track a continuous value like movement speed. Each clip keeps its own clock so two loops of different lengths each run at their own cadence, and changing either clip crossfades out of the composed pose rather than out of one half of it. `r3d_anim_blend_space` is the same thing with a direction axis |
| `r3d_anim_blend_space(h, a0, a1, b0, b1, dir, weight, speed, fade, looping)` | a 2x2 locomotion blend space: two tiers, two directions in each | `a0`/`a1` are the lower tier and `b0`/`b1` the upper - idle and walk, or walk and run - and `dir` mixes within BOTH at once, because a stick pointing half-right points half-right whether you are walking or running. It exists because locomotion was QUANTISED: six directional clips chosen by thresholding the stick, so walking thirty degrees right showed a pure forward stride or a pure sideways one and never the mix. Crossfading between them is not the fix - a fade smooths the join between two poses that are both wrong for where the player is going. `r3d_anim_blend` is this with each tier collapsed to one clip, so a caller with no direction axis uses the same mechanism. The clips in a tier share a duration exactly, so one clock per tier holds its pair in phase with nothing to synchronise |
| `r3d_anim_blend_clip(h) -> i64` | the SECOND clip of a sustained base blend | -1 when the base is a single clip |

### Baked models

`aurorac asset import <model-or-dir>...` writes a `.aurm` beside each source
file: Aurora's runtime format, laid out the way the engine wants it rather than
the way an interchange format carries it. `r3d_load_model` and everything built
on it prefer a bake whenever one exists and is no older than its source, so
nothing has to ask for it.

An FBX or glTF has to be WALKED - a node graph, references to resolve, index
buffers to rebuild - and that cost is paid on every load in every run. A bake is
read: vertices and indices are the exact bytes handed to the GPU, a clip's keys
are a flat block of floats, a skeleton is an array. Measured on Poly Souls'
bailey - 105 distinct files - standing the room up went from 2.0s to 1.65s.

Directories are walked, so a whole pack is one command, and a file already up to
date is skipped. Embedded textures are re-encoded rather than stored raw: a
4096x4096 atlas is 64 MiB of RGBA and about a megabyte as PNG, and a pack embeds
one into every module it ships.

A bake that will not read is an ERROR, never a quiet fall back to the source. It
is generated, so a corrupt or half-written one is a broken build step, and
parsing the FBX instead would hide that behind nothing worse than a slow load -
until the day the source is not shipped.

### What the loaded art costs

Standing a level up is the largest allocation a game makes, and the only symptom
of getting it wrong is memory - a scene that uploads forty copies of one atlas
renders exactly like a scene that uploads one, so no frame, timing or rule
assertion can tell them apart. These make it assertable.

| Builtin | Signature | Notes |
|---|---|---|
| `r3d_mesh_bytes() -> i64` | GPU vertex + index bytes held by live meshes | the real allocation, not a proxy |
| `r3d_mesh_count() -> i64` | how many meshes are live | freed ones do not count |
| `r3d_mesh_slots() -> i64` | mesh slots ever allocated, live or free | a load/free loop keeps this FLAT while `mesh_count` cycles; a growing gap is a leak |
| `r3d_texture_bytes() -> i64` | GPU texture bytes held | counted once per distinct image, not once per material |
| `r3d_texture_count() -> i64` | how many distinct images are uploaded | a pack's atlas is ONE however many materials name it |

Textures are shared by their SOURCE. Two materials that name the same file get
one upload; a game binding a pack's atlas to the fifty material names its meshes
happen to carry pays for the atlas once. The colour space is part of that
identity, so the same file used as an sRGB base colour and as a linear normal
map is correctly two textures.
| `r3d_anim_blend_weight(h) -> f64` | how far through a sustained base blend the base layer is (0 = first clip, 1 = second) | -1 when not blending. A walking character IS a two-clip blend, so this is the only thing that says what its legs look like: a body thrown between standing and sprinting changes no clip and advances every clock normally |
| `r3d_material_count(h) -> i64` | how many drawable pieces (and so materials) a model has | |
| `r3d_material_name(h, i) -> str` | the asset's own name for material `i` | `""` for a stale handle or a bad index. The counterpart of `r3d_clip_name`, for textures: `r3d_material_texture` binds BY NAME, so a pack whose material is called `Weapons` rather than `lambert1` renders white and says nothing. Guessing the name is how a whole weapon set stays untextured for a project's lifetime; asking takes one run |
| `r3d_present() -> i64` | render the queue to the window | 1 while open, 0 when closed |

A frame loop is `while r3d_present() { r3d_begin(); ...camera/draw...; }`. See
[`examples/shooter3d.aur`](../examples/shooter3d.aur). Materials are physically
based (metallic/roughness, normal maps, emissive, read from glTF and FBX
alike) with
image-based lighting + reflections from the sky - nine spherical-harmonic
coefficients for diffuse irradiance and a roughness-prefiltered cube for
reflections, both projected from the sky and rebuilt only when it changes. The scene is rendered in HDR and
resolved through bloom, exposure, an ACES tonemap and the sRGB encode; the
renderer applies 4x MSAA, cascaded shadows, and (optionally) SSAO
automatically.

More rendering controls:

| Builtin | Signature | Notes |
|---|---|---|
| `r3d_sky(on, tr,tg,tb, hr,hg,hb)` | procedural sky | zenith + horizon colors, sun from the light |
| `r3d_shadows(on)` | cascaded directional shadow maps (PCF) | on by default |
| `r3d_ssao(on)` | screen-space ambient occlusion | off by default |
| `r3d_bloom(strength, threshold)` | how much light bleeds out of bright surfaces | `strength` 0 disables it; `threshold` is the level a pixel has to pass to glow at all (default 0.04 / 1.0). This is what makes an emissive material read as GLOWING rather than merely bright - without it an emissive above 1.0 simply clipped to white |
| `r3d_exposure(e)` | linear exposure applied before the tonemap | 1.0 by default. Meaningless before there was a tonemap: everything above 1.0 was clipped, so scaling only moved where the clipping began |
| `r3d_point_shadows(on)` | omnidirectional shadows for the key point light | off by default |
| `r3d_fog(r,g,b, density)` | exponential distance fog | density 0 = off |
| `r3d_point_light(x,y,z, r,g,b, range, intensity)` | add a point light | up to 16; `r3d_clear_lights()` resets |
| `r3d_make_sprite(r,g,b) -> i64` / `r3d_draw_billboard(h, x,y,z, size)` | camera-facing billboard | particles, markers |
| `r3d_debug_line(ax,ay,az, bx,by,bz, r,g,b)` | world-space debug line | aim rays, nav debug |
| `r3d_frustum_cull(on)` | toggle frustum culling | on by default |
| `r3d_screen_x/y(wx,wy,wz) -> f64` | project a world point to pixels | -1.0 for "not visible", **which is a real projected coordinate and therefore cannot be trusted as a sentinel**: bisected on a 320x180 surface, world x = -10.32815408706665 projects to -0.99998 and x = -10.328154087066652 to -1.00000, so the sentinel sits between ordinary results. The renderer answers NaN where there is no coordinate and has a real frustum test (`Scene::project` / `Scene::on_screen`); carrying both through to these two builtins, and adding `r3d_screen_ok`, is written up as NOT DONE in AUDIT item 41 with exactly what remains. Do not compare against -1.0 in new code |

The CPU framebuffer (`clear`/`pixel`/`triangle`/`draw_text`) is composited over
the 3D scene as a **HUD** each `r3d_present()`, composited source-over on a
real alpha channel. `clear` erases (alpha 0); `pixel`/`triangle`/`draw_text`
are opaque; `pixel_alpha` and `fill_rect_alpha` set their own coverage, which
is what a readable translucent backing plate needs. Black is a drawable colour,
not a key - it used to be keyed out, so black text and outlines were invisible.

### Modular characters

A stylised character pack ships a body as a dozen separate meshes over one
skeleton, one shared texture atlas for the whole cast, and its animations as
hundreds of single-clip files authored on a rig that is not the character's.
These assemble that into one animated body.

| Builtin | Signature | Notes |
|---|---|---|
| `r3d_load_part(path, host) -> i64` | load a mesh as part of `host`'s body | rebinds its skinning onto the host's skeleton by bone name, so one pose drives them together. -1 if a bone it deforms with is missing from the host, or if the two disagree about where a bone rests |
| `r3d_material_texture(material, path)` | attach an atlas by material name | for meshes that carry no texture of their own. Applies to models loaded *after* the call |
| `r3d_clip_rig(path)` | the rig the clips were authored on | a clip-only export has no usable rest pose of its own, and a joint's local rotation means nothing without one |
| `r3d_clip_add(path)` | add one clip file to the moveset | |
| `r3d_bone_map(from, to)` | rename a bone between the clips' rig and the character's | only bones whose names differ need an entry |
| `r3d_clip_root(bone)` | let this bone take translation from a clip | the hips, so the body's own bob, crouch and lean come across. Every other bone keeps the character's own offsets: a clip-only export has none to give, and its zeroes would collapse the body onto its hip. This is NOT how a clip travels - travel is [root motion](#root-motion), which comes across on its own and never needs naming |
| `r3d_load_character(path) -> i64` | load a character with the moveset gathered so far | retargets each clip onto this skeleton, then CONSUMES the gathering so one character's moveset cannot leak into the next - `r3d_load_model` refuses to run while one is pending, which is what makes that true rather than merely intended. **REFUSES with -1** if parts were gathered with `r3d_part_add`: those are for `r3d_load_assembly`, a whole-character load has nowhere to put them, and it used to drop them without a word |
| `r3d_part_add(path)` | add one mesh file to the body being gathered | for `r3d_load_assembly` |
| `r3d_load_assembly() -> i64` | assemble one character from the gathered parts | derives the rig as the union of the parts' skeletons, rebinds each part onto it, and uploads the result as a single character. -1 if the parts do not share a rig |

`r3d_load_assembly` exists because a modular pack ships **no whole body and no
skeleton file**. Every part carries only the bones it deforms with plus the chain
above them to hang from: a hand knows its fingers, a helmet knows the spine, and
no single file knows both. There is therefore nothing to pass `r3d_load_part` as
a host, and the rig has to be built before anything can bind to it. Bones shared
between parts must agree on where they rest, so a part authored for a different
body is refused rather than averaged into a seam that opens only in some poses.

Use `r3d_load_part` when a whole-body character already exists and you are adding
to it; use `r3d_load_assembly` when the parts are all there is.

The moveset is gathered call by call rather than passed in one go because a
builtin cannot take a list of strings, and it is attached at load rather than
afterwards because an uploaded asset is shared between every handle that loaded
the same file - attaching to one later would rewrite the moveset of every
character already drawing from it.

```aurora
r3d_material_texture("ModularFantasyHeroCharacters", "art/atlas_01_A.png")

r3d_clip_rig("anim/ReferenceRig.fbx")
r3d_bone_map("Hips", "Pelvis")
r3d_bone_map("Shoulder_L", "UpperArm_L")
r3d_clip_root("Pelvis")
r3d_clip_add("anim/Attack_LightCombo01A.fbx")
let hero = r3d_load_character("art/Character.fbx")

let torso = r3d_load_part("art/parts/Torso_00.fbx", hero)
let legs  = r3d_load_part("art/parts/LegLeft_00.fbx", hero)

// Or, when the pack ships parts and nothing else, assemble the rig from them:
r3d_part_add("art/parts/Hips_20.fbx")
r3d_part_add("art/parts/Torso_20.fbx")
r3d_part_add("art/parts/HandLeft_17.fbx")
let boss = r3d_load_assembly()

let swing = r3d_clip_index(hero, "Attack_LightCombo01A")
r3d_anim_play(hero, swing, 1, 1.0, 0.15)

// Each frame: advance the host, then draw every part from its pose.
r3d_anim_update(hero, tick_delta())
r3d_draw_skinned(torso, hero, 0.0,0.0,0.0, 0.0,0.0,0.0, 1.0)
r3d_draw_skinned(legs,  hero, 0.0,0.0,0.0, 0.0,0.0,0.0, 1.0)
```

### Root motion

**Travel is never in the pose.** A clip that covers ground is authored with that
distance on the rig's dedicated root bone - the one named `Root` that sits at the
character's feet and carries no anatomy - and Aurora lifts it off that bone when
the model loads. The body animates in place; the distance becomes a per-update
delta you read with `r3d_root_dx/dy/dz` and apply to the position you already
own:

```aurora
r3d_anim_update(hero, dt)
// Model space -> world. `r3d_draw` turns a model about +Y by `yaw` and scales it
// by `scale`, so the travel it reports has to be turned and scaled the same way.
let dx = r3d_root_dx(hero) * scale
let dz = r3d_root_dz(hero) * scale
x = x + dx * cos(yaw) + dz * sin(yaw)
z = z - dx * sin(yaw) + dz * cos(yaw)
```

That arrangement is the point. Left in the pose, an attack's lunge slides the
mesh away from its own collider and its own hitbox, and no rule can ask how far
it went; taken out, one number moves all three together, and a swing that was
animated to close a metre closes a metre. The alternative - a hand-tuned speed
per attack, guessed to look about right - drifts from the animation the moment
either is retimed, and is why an attack can otherwise land nowhere near where it
looked like it would.

It comes across a retarget scaled by the two rigs' proportions, so the same
moveset on a three-metre boss covers proportionally more ground. A rig whose
topmost bone IS a body part (a hips-rooted Mixamo character) has no separable
travel and is left exactly as it is: there the hips' translation is bob and lean,
not distance, and the delta reads zero.

### Asset lifetime

`r3d_load_model` and the `r3d_make_*` primitives each upload their own GPU
buffers, so a program that loads assets in a loop - or a game that changes level
- has to release them, with `r3d_free_model(h)`. Nothing is freed implicitly;
handles live until you free them or the process ends.

A handle is not an index. It carries the generation of the slot it was issued
from, so after `r3d_free_model(h)` the value in `h` is **dead**: drawing,
animating, or freeing with it does nothing and returns 0, even after a later
load has reused that slot. A stale handle can never resolve to a different
asset, which is what makes freeing safe to do mid-game.

```aurora
let level = r3d_load_model("assets/level1.glb")
// ...play the level...
r3d_free_model(level)          // 1: the GPU buffers are gone
r3d_draw(level, 0.0,0.0,0.0, 0.0,0.0,0.0, 1.0)   // no-op, not a wrong model
```

## FPS input

| Builtin | Signature | Notes |
|---|---|---|
| `grab_mouse(on)` | capture + hide the cursor | for mouse-look |
| `mouse_dx() / mouse_dy() -> f64` | raw mouse motion this frame | the look delta |
| `mouse_scroll() -> f64` | scroll-wheel delta this frame | |
| `mouse_button(b) -> i64` | held: 0 = left, 1 = right, 2 = middle | |
| `key_down(code)` | is that key held? | the codes below - but ask `input_code`, do not write one |

#### Input codes, and why you should not type one

**Never write an input code as a literal.** `input_code(name)` answers from the
engine's own table, so it cannot be wrong; a number in your source is a copy of
that table which nothing keeps in step with it. A game shipped `KEY_SPACE = 0`
and its dodge roll was on the LEFT ARROW, undetected, because its test asked
`input_binding` for the code and pressed the same wrong number back.

| Builtin | Signature | Notes |
|---|---|---|
| `input_code(name) -> i64` | the code for a named key or mouse button | -1 if there is no such input |
| `input_name(code) -> str` | the inverse | "" for a code that names nothing, including -1 |

Names are the W3C `KeyboardEvent.code` values: `"KeyA"`..`"KeyZ"`,
`"Digit0"`..`"Digit9"`, `"ArrowLeft"`/`"ArrowRight"`/`"ArrowUp"`/`"ArrowDown"`,
`"Space"`, `"Enter"`, `"Escape"`, `"Tab"`, `"ShiftLeft"`, `"ControlLeft"`,
`"AltLeft"`; plus `"MouseLeft"`, `"MouseRight"`, `"MouseMiddle"`, `"MouseBack"`,
`"MouseForward"` for the buttons.

The codes themselves, for reading a value someone else stored: 0-3 the arrows,
4 Space, 5-8 W/A/S/D, 9 Enter, 10-13 Shift/Ctrl/Alt/Tab, 14-19 R/E/Q/F/C/V,
20 Escape, 30-39 the digits `1..9,0`, 40-65 `A`..`Z`, and 100-104 the mouse
buttons in the `mouse_button` order. Ten letters therefore have two codes (5 and
62 both press `KeyW`); `input_code` answers with the lower and both work.

### Rebindable input actions

Decouple the game from physical keys: bind abstract **actions** (your own integer
ids) to input codes, then query actions, never raw keys. Rebind any time (e.g.
from a settings menu). Bind with `input_code("Space")`, never with a number.

| Builtin | Signature | Notes |
|---|---|---|
| `input_bind(action, code)` | bind an action id to an input code | rebindable at runtime |
| `input_binding(action) -> i64` | the code bound to an action | -1 if unbound |
| `input_down(action) -> i64` | is the action's input held? | 1/0 |
| `input_axis(neg, pos) -> f64` | a -1/0/+1 axis from two actions | e.g. back vs forward |
| `input_pressed(action) -> i64` | did it go down THIS frame? | 1/0 |
| `input_released(action) -> i64` | did it come up THIS frame? | 1/0 |
| `input_suppress(on)` | freeze all bound-action reads | raw key/mouse untouched |
| `input_step()` | advance the edge snapshot | automatic in `present` |
| `input_bind_also(action, code)` | ADD a second code to an action | keyboard and pad on one action |
| `input_binding_count(action) -> i64` | how many codes an action carries | 0 if unbound |
| `input_binding_at(action, i) -> i64` | the i'th code bound to an action | -1 out of range |
| `input_value(action) -> f64` | how far the action is pressed, 0..1 | a key answers 0 or 1; a stick or trigger answers the analog amount |
| `inject_input(code, value)` | drive a code to an analog value | for tests; `inject_action` is the digital form |

An action carries a LIST of codes, not one, because a game bound to both a
keyboard and a pad wants one action pressed by either. `input_binding` is the
first of them and stays the answer for "which key is this on".

`input_value` is the primitive and `input_down`/`input_axis` are built on it -
`input_down` is `input_value >= 0.5` and `input_axis` is one value minus the
other - so analog movement is not a separate path that could disagree with the
digital one. A half-leaned stick walks at half speed through the same call a key
sprints through.

### Gamepads

Up to four pads, polled by `input_step` (so by `present`). Sticks are
deadzoned radially and rescaled from the deadzone edge, so a stick just outside
the deadzone reads near zero rather than jumping to it.

| Builtin | Signature | Notes |
|---|---|---|
| `pad_count() -> i64` | how many pad slots exist | the fixed maximum, not how many are plugged in |
| `pad_connected(pad) -> i64` | is a pad in that slot | 1/0 |
| `pad_button(pad, btn) -> i64` | is that button held | 1/0 |
| `pad_axis(pad, axis) -> f64` | that axis, deadzoned | sticks -1..1, triggers 0..1 |
| `pad_rumble(pad, low, high, ms)` | play a rumble effect | low and high frequency motors, 0..1 |
| `inject_pad_button(pad, btn, down)` | drive a pad button | for tests |
| `inject_pad_axis(pad, axis, v)` | drive a pad axis | for tests; bypasses the deadzone |
| `inject_pad_disconnect(pad)` | unplug an injected pad | undoes the two above |

Pad inputs also have INPUT CODES, so a pad button is bound to an action exactly
as a key is and nothing downstream of `input_bind` knows the difference.

`input_pressed` is the difference between "drink one flask" and "drink five": a
held button is one press, not sixty. The snapshot it compares against is advanced
by `window_present` and `r3d_present`, so a game with a window never has to think
about it. A headless program that injects input and steps a simulation without
presenting has no frame boundary of its own, and calls `input_step()` where its
frame ends.

Edges are tracked per input CODE, not per action, so rebinding an action while
its old key is held cannot manufacture a press on the new one. The snapshot
records the raw key state even while `input_suppress` is on, so a pause menu
opened and closed with attack held does not fire an attack on the way out.

To press an action in a test, use `inject_action(action, down)`: it looks the
binding up and sends a key or a mouse button as that binding requires. Hand-
rolling it is how a script sent a KEY press for an action bound to the right
mouse button - not an error, simply a no-op - and ran a whole fight with the
guard never up.

To ASSERT a control, compare `input_name(input_binding(action))` against the key
name your manual documents. Comparing `input_binding(action)` against your own
constant only proves the program agrees with itself.

### Regions

| Builtin | Signature | Notes |
|---|---|---|
| `region_alloc(r, bytes) -> i64` | bump-allocate in region `r` | the address never moves |
| `region_reset(r)` | give the whole region back | and every named arena under it |
| `region_used(r) -> i64` | bytes currently allocated | -1 for a region that does not exist |
| `region_new(parent) -> i64` | a named arena that resets with `parent` | returns its id |
| `region_named(site, parent) -> i64` | the region for a declared arena | created once, reused |
| `region_mark(r) -> i64` | the current bump position | for a scoped rewind |
| `region_release(r, mark)` | rewind to a mark | poisons what it gives back |

Region ids: `#frame` is 0, `#level` is 1, `#perm` is 2, and `region_new` appends.
Prefer the `#R e` syntax (grammar §8.2) over calling `region_alloc` directly -
the checker enforces the outlives rule on the typed form.

### Timing

| Builtin | Signature | Notes |
|---|---|---|
| `now_ms() -> f64` | milliseconds since the program started | monotonic |

A stopwatch, not a date: it is taken from a single monotonic reading fixed at
first use, so it never goes backwards and a duration computed from two readings
is never negative. `f64` because a 60Hz frame is 16.67ms and a system taking a
tenth of that has to be measurable.

It is WALL CLOCK, so nothing replicated may depend on it - two peers read
different numbers, and the netcode's determinism is what lets a client predict at
all. Time a frame with it; drive a simulation with the tick.

### Float blobs

A blob is a run of `f32`s the program owns, and the state/input a `net_sim` step
is handed are blobs too - the same checked handle either way.

| Builtin | Signature | Notes |
|---|---|---|
| `f32_blob(len) -> i64` | allocate a zeroed blob of `len` floats | see below |
| `f32_load(b, i) -> f64` | read the `i`-th `f32` of `b` | widened to `f64` |
| `f32_store(b, i, v)` | write `v` as the `i`-th `f32` of `b` | narrowed to `f32` |
| `f32_blob_len(b) -> i64` | how many floats it holds | -1 if `b` names none |
| `f32_blob_alive(b) -> i64` | does the handle still name a blob | the escape hatch |
| `f32_blob_free(b)` | give one back | the handle names nothing after |
| `f32_fill(b, at, n, v) -> i64` | set `n` floats from `at` to `v` | answers `n` |
| `f32_copy(dst, dst_at, src, src_at, n) -> i64` | move `n` floats between blobs | the SAME blob is allowed, and an overlapping move is correct in either direction |

`f32_blob` is how a game gives a non-networked actor - a bot - its own persistent
sim state, so the SAME `sim_step` that moves players can move it too. That state
lives for the whole program, so a blob allocated at startup is never freed and
that is correct. `f32_blob_free` is for the other case: a game that allocates one
per entity rather than one at startup.

A handle carries a generation, so a blob that has been freed is REFUSED rather
than read, and every access checks the range against the length. Both faults
abort with a diagnostic naming the handle and the floats it asked for, for the
same reason a stale entity does: every value this could return instead - 0.0, -1 -
is one some caller already treats as an answer.

**Nothing here clamps, and nothing truncates.** A negative `at` or `n` is refused,
not turned into 0; a range running past the end is refused, not shortened to what
fits. A short read that silently answers fewer floats is how a game reads half a
state and believes it, because "success" looks identical either way. `n == 0` is
legal, including at the very end of a blob, so a loop with nothing left to move
needs no special case.

`f32_blob(len)` refuses a negative length and reports a length this machine cannot
allocate as a diagnostic and exit 101 - not the SIGABRT and Rust backtrace it used
to produce, which is what a `panic!` crossing `extern "C"` looks like.

`f32_fill` and `f32_copy` exist for correctness as much as for speed: a
hand-written per-float loop is exactly where an off-by-one or a clamped index does
its damage, and an overlapping move inside one blob cannot be written as a loop of
`f32_load` / `f32_store` without knowing which way to walk.

This replaced raw pointers. `f32_blob` used to hand back an address, `f32_load`
dereferenced it with no check of either the address or the index, and
`f32_blob_free` asked the caller to pass back the length it had allocated with.
Reading one float past a blob was a segfault, `f32_store` past one was an
arbitrary write, and a wrong length to `free` corrupted the allocator - none of
it needing the word `unsafe` anywhere in the program.

## 3D positional audio

| Builtin | Signature | Notes |
|---|---|---|
| `audio_listener(x,y,z, fx,fy,fz)` | set listener pose | position + forward |
| `play_sound_at(semitone, ms, gain_pct, x,y,z)` | spatialized note | distance attenuation + stereo pan; `gain_pct` mixes the level (100 = default) |

## 3D physics - Rapier 3D (`phys3d_*`)

Real 3D rigid bodies plus a kinematic capsule character controller that slides
along walls (the core of a fluid movement shooter). Bodies are `i64` handles.

| Builtin | Signature | Notes |
|---|---|---|
| `phys3d_init(gx,gy,gz)` | create/reset the world with gravity | |
| `phys3d_add_box(x,y,z, hx,hy,hz, dynamic) -> i64` | box (half-extents) | `dynamic` 1/0 |
| `phys3d_add_sphere(x,y,z, r, dynamic) -> i64` | sphere | |
| `phys3d_add_capsule(x,y,z, hh, r, dynamic) -> i64` | upright capsule | |
| `phys3d_add_character(x,y,z, hh, r) -> i64` | kinematic character capsule | move with `move_character` |
| `phys3d_add_trimesh(verts, indices) -> i64` | static mesh collider | `[f64;N]` xyz verts, `[i64;M]` indices |
| `phys3d_add_model_collider(model,x,y,z,yaw,sx,sy,sz) -> i64` | static collider shaped like a loaded model | concave (triangle mesh, not a hull), joins the world group so movement probes see it; -1 if the handle has no mesh. Placed and scaled like the matching `r3d_draw_scaled`, so the collider IS the art |
| `phys3d_remove(h) -> i64` | destroy a body and its collider | 1 if removed, 0 if `h` was already dead; `h` stays dead afterwards |
| `phys3d_alive(h) -> i64` | is `h` still a live body | 1/0; tells "removed" from "sitting at the origin" |
| `phys3d_step(dt)` | advance the simulation | |
| `phys3d_x/y/z(h) -> f64` | body position | |
| `phys3d_vel_x/y/z(h) -> f64` | linear velocity | |
| `phys3d_set_vel(h, vx,vy,vz)` / `phys3d_set_pos(h, x,y,z)` | set state | |
| `phys3d_apply_impulse(h, ix,iy,iz)` | instantaneous (jumps, knockback) | dynamic bodies |
| `phys3d_move_character(h, dx,dy,dz, dt)` | move + slide a character | read position after `step` |
| `phys3d_grounded(h) -> i64` | is the character on the ground | 1/0 |
| `phys3d_character_count() -> i64` | how many kinematic characters exist | for tests and diagnostics |
| `phys3d_separate_characters() -> i64` | push overlapping characters apart, returns the pairs moved | called for you at the end of `phys3d_step` |
| `phys3d_character_solid(h, on)` | am I stopped by other characters | off by default. This is a FILTER: what `h`'s own movement is allowed to pass through |
| `phys3d_character_blocking(h, on)` | do other characters stop at me | on by default. This is MEMBERSHIP: whether `h` is in the group other characters' movement collides with. Two flags rather than one because they are two questions, and a single boolean answering both gives the wrong answer to one of them - which one depends on how you collapse it. A corpse wants `blocking` off (so the living walk over it) while still being solid to nothing; a boss wants to shove the player rather than be stopped by them, which is `solid` off and `blocking` on |
| `phys3d_raycast(x,y,z, dx,dy,dz, max) -> f64` | distance to first hit, or -1 | it hits ANY body, INCLUDING the one the ray starts inside: fired from a character's own centre it returns 0 and every shot silently stops at the muzzle. For shooting or ground probes from a body, use `phys3d_raycast_ex` / `phys3d_raycast_world` and pass that body as `exclude` |
| `phys3d_raycast_full(x,y,z, dx,dy,dz, max) -> i64` | hit body handle (-1 none) | then read the hit below |
| `phys3d_raycast_ex(exclude, x,y,z, dx,dy,dz, max) -> i64` | like `raycast_full`, skipping one body | probe outward from your own centre; a NEGATIVE `exclude` skips nothing |
| `phys3d_raycast_world(exclude, x,y,z, dx,dy,dz, max) -> i64` | like `raycast_ex`, but WORLD geometry only | for movement: ground checks, walls, mantle. Ignores other character capsules, so a player cannot stand on a player |
| `phys3d_hit_x/y/z() -> f64` / `phys3d_hit_nx/ny/nz() -> f64` | last hit point + normal | decals, impacts |
| `phys3d_hit_body() -> i64` | last hit body handle | |
| `phys3d_spherecast(x,y,z, dx,dy,dz, r, max, ignore) -> f64` | swept-sphere distance, or -1 | thick projectiles, camera probes. `ignore` is a body handle the sweep passes through, or -1 for none - a sweep starting inside a body otherwise hits it at zero distance, which is what a camera probe from the character head always does |
| `phys3d_overlap_sphere(x,y,z, r) -> i64` | first overlapping body, or -1 | triggers, pickups, blasts |
| `phys3d_overlap_world(x,y,z, r) -> i64` | first overlapping WORLD body, or -1 | the same question asked of geometry only. "Is there anything here" and "is there a WALL here" are different questions, and answering the second with the first makes a creature standing in the doorway count as the doorway - so a search for somewhere to stand rejects every cell its own allies are in |
| `phys3d_apply_force/apply_torque(h, x,y,z)` / `phys3d_set_angvel(h, x,y,z)` | dynamic forces | |
| `phys3d_set_rot(h, qx,qy,qz,qw)` / `phys3d_rot_qx/qy/qz/qw(h) -> f64` | orientation quaternion | |

### Body handles and removal

A body handle is an **opaque `i64`**, not an index. It carries a generation
alongside the slot, so `phys3d_remove` (and `phys_remove` in 2D) does not just
free the body - it makes the handle **invalid for good**. A later
`phys3d_add_*` may land in the freed slot, but it gets a different handle, and
the old one keeps reading as dead:

```aurora
let bullet = phys3d_add_sphere(0.0, 2.0, 0.0, 0.1, 1)
phys3d_remove(bullet)          // 1
let enemy = phys3d_add_box(9.0, 9.0, 9.0, 1.0, 1.0, 1.0, 1)
phys3d_alive(bullet)           // 0  - not "the enemy"
phys3d_x(bullet)               // 0.0, never enemy's 9.0
phys3d_remove(bullet)          // 0  - a double free takes nothing with it
```

That is the point: with a plain index, `bullet` would silently become a second
name for `enemy`, and a stray `phys3d_set_pos(bullet, ...)` would teleport the
wrong actor. Reads on a dead handle answer the same "nothing there" value they
answer for `-1` (0.0 for position and velocity, identity for rotation, 0 for
`grounded`), so use `phys3d_alive` when you need to tell that apart from a body
genuinely at the origin.

Two consequences worth knowing:

* **Keep a handle in an `i64`.** A handle no longer fits in an `f32` (only
  integers below 2^24 do), so stashing one in a float array - a netcode state
  blob, say - truncates the generation and the handle is REJECTED. Put a small
  dense actor id in the blob and keep the real handle in your own table.
* **Removal is immediate.** A raycast run between `phys3d_remove` and the next
  `phys3d_step` already does not see the body.

Nothing changes for a program that never removes anything: without a
`phys3d_remove` no slot is ever reused, and the simulation is bit-identical.

## Heightmap terrain (`terrain_*`)

An open-world ground surface: a heightfield that is rendered with distance-based
level of detail, registered with the physics world as a Rapier heightfield
collider, and sampled by a height query. All three read **one** heightfield, so
the surface you see, the surface you walk on, and the number `terrain_height`
returns are the same triangles. There is one terrain at a time.

| Builtin | Signature | Notes |
|---|---|---|
| `terrain_generate(seed, dim, spacing, amplitude) -> i64` | build a procedural heightfield | value-noise fBm centred on the origin, heights in `[0, amplitude]`; deterministic; 1 on success, 0 on failure |
| `terrain_load(path) -> i64` | read an `.aterr` file | 1 on success, 0 on failure (a failed load leaves the previous terrain alone) |
| `terrain_save(path) -> i64` | write the loaded terrain as `.aterr` | 1/0; author a terrain once, ship it as an asset |
| `terrain_color(r,g,b)` | terrain albedo, 0..1 | applies from the next `terrain_draw` |
| `terrain_draw()` | queue the terrain for this frame | between `r3d_begin` and `r3d_present`, like `r3d_draw`; picks per-tile detail from the current camera |
| `terrain_height(x,z) -> f64` | surface height at a world position | interpolated across the collider's own triangles |
| `terrain_collider() -> i64` | register the terrain with 3D physics | call after `phys3d_init`; returns a `phys3d_*` body handle, or -1; REPLACES the collider it issued last |
| `terrain_size() -> i64` | samples per side (`dim`) | 0 if no terrain is loaded |
| `terrain_spacing() -> f64` | world units between samples | |
| `terrain_origin_x/z() -> f64` | world position of sample (0,0) | the terrain's -X / -Z border |

`dim` must be **`2^k + 1`** (5, 9, 17, 33, 65, 129, 257, 513, 1025, 2049, 4097) -
the usual heightmap constraint - so the tile grid and every level of detail divide
it exactly. Anything else is refused with a message rather than meshed wrong. The
terrain occupies `x` in `[origin_x, origin_x + (dim-1)*spacing]`, and `z`
likewise.

**Out of bounds.** `terrain_height` outside the footprint CLAMPS to the nearest
edge sample, so it is always defined and never returns garbage: the surface reads
as if the border extended outward forever. A non-finite coordinate clamps to the
`(origin_x, origin_z)` corner. With no terrain loaded it returns 0. Note that the
COLLIDER stops at the footprint, so past the border that height has no collision
behind it; compare against `terrain_origin_x/z()` and `terrain_size()` if your
game needs to know it has left the map.

**Collision groups.** The terrain collider is world geometry (group 1), the same
group `phys3d_add_box` uses, so `phys3d_move_character` walks on it and
`phys3d_raycast_world` ground probes hit it, while other players' character
capsules (group 2) stay invisible to those probes.

**Level of detail.** The field is cut into 32-cell tiles; each picks a sample step
from its distance to the camera, so a distant tile costs a quarter of the
triangles per level. Seams are edge-stitched, not skirted: a tile whose neighbour
is coarser builds that edge at the neighbour's step, so both sides emit identical
vertex positions and there is no crack and no T-junction. Normals come from the
heightfield gradient at full resolution, so lighting does not pop across a level
change.

**Tile memory.** A tile's GPU mesh is built the first time that tile is actually
drawn, so without a bound the resident set would be every tile the camera has
ever seen - about 1.7 GiB for the 4097-sample cap. The tile cache is bounded at
**32 MiB** of GPU vertex + index data (roughly 300 worst-case full-detail tiles,
and many more in practice, since a tile past the first LOD threshold is a
quarter the size per step). Over budget, the least-recently-drawn tiles are
evicted and rebuilt if the camera comes back. Tiles drawn in the current frame
are never evicted, so a single frame whose visible tiles exceed the budget keeps
them all rather than rendering a hole.

**Reloading.** `terrain_generate` / `terrain_load` REPLACE the terrain, and the
outgoing one's tile meshes and material are released as the new one is
installed, so reloading in a loop does not accumulate GPU memory.
`terrain_collider()` likewise REPLACES the collider it issued last rather than
stacking another heightfield on top of it, so a reload loop is bounded on the
physics side too and a stale surface never answers raycasts underneath the new
one. The handle it returned before is dead afterwards (`phys3d_alive` reports
0); calling it once per terrain is still the tidy thing to do, but it is no
longer load-bearing.

### The `.aterr` heightfield format

Little-endian throughout, exactly `24 + dim*dim*4` bytes:

| offset | size | field |
|---|---|---|
| 0 | 8 | magic: the ASCII bytes `AURTERR1` |
| 8 | 4 | `u32` `dim`, samples per side (`2^k + 1`, 5..=4097) |
| 12 | 4 | `f32` `spacing`, world units between samples (> 0) |
| 16 | 4 | `f32` `origin_x`, world X of sample column 0 |
| 20 | 4 | `f32` `origin_z`, world Z of sample row 0 |
| 24 | `dim*dim*4` | `f32` heights, row-major: sample `(row, col)` at byte `24 + (row*dim + col)*4` |

Column indices run along **+X**, row indices along **+Z**, and a height is a world
**Y** in the same units as everything else, so sample `(row, col)` sits at
`(origin_x + col*spacing, height, origin_z + row*spacing)`. A file whose magic,
`dim`, or length does not check out is rejected with a message.

```aurora
fn main() {
    terrain_generate(1234, 513, 1.0, 40.0)
    phys3d_init(0.0, 0.0 - 20.0, 0.0)
    terrain_collider()
    let ground = terrain_height(0.0, 0.0)
    while r3d_present() {
        r3d_begin()
        r3d_camera(0.0, ground + 30.0, 40.0, 0.0, ground, 0.0, 70.0)
        terrain_draw()
    }
}
```

## 3D pathfinding (`nav3d_*` grid, `navmesh_*` navmesh)

A 26-connected voxel grid A*, and a polygon navmesh that runs A* over a triangle
adjacency graph then string-pulls the corridor with the funnel algorithm for a
smooth path.

| Builtin | Signature | Notes |
|---|---|---|
| `nav3d_init(w,h,d)` / `nav3d_wall(x,y,z,blocked)` | build a voxel grid | |
| `nav3d_find(sx,sy,sz, gx,gy,gz) -> i64` | A* path length in cells, or -1 | |
| `nav3d_x/y/z(i) -> i64` | the i-th path cell | |
| `navmesh_build(verts, indices) -> i64` | build a navmesh from triangles | `[f64;N]` verts, `[i64;M]` indices |
| `navmesh_find(sx,sy,sz, gx,gy,gz) -> i64` | smooth path; waypoint count, or -1 | funnel string-pulled |
| `navmesh_x/y/z(i) -> f64` | the i-th waypoint | |

## Data parallelism

`par_for(out_array, |i| ...)` fills `out[i]` across OS threads (disjoint writes).

---

## Foreign function interface (`@extern`)

Bind external **C** symbols, and **Rust** functions exported as
`#[no_mangle] extern "C"`:

```aurora
@extern fn hypot(x: f64, y: f64) -> f64       // C symbol = function name
@extern("SDL_Delay") fn delay(ms: i64)        // or name the symbol explicitly
```

A bodiless `@extern fn` is declared as an import. It resolves **at link time**
for `aurorac build` (against the C runtime and anything linked into the
executable) and **against registered symbols** for `aurorac run`.

**Supported parameter/return types:** all scalars - `i64`, `f64`, `f32` - plus
**structs and arrays of scalars**, passed **by pointer**. `i64`/`f64` aggregates
read straight through (their 8-byte-slot layout matches C); aggregates containing
`f32` are **marshaled to C's packed layout** at the call site (so an Aurora
`[f32; 16]` matrix is passed as a `const float[16]`). This covers the buffers,
vectors, and matrices that real C/Rust graphics and math APIs take.

**Region contracts at the boundary.** Because an `@extern` function has no body
to infer from, you can declare its region contract with `#region` annotations on
parameter/return types - `@extern fn keep(t: #perm Thing)` or
`@extern fn tmp() -> #frame Buf`. The checker then enforces it at call sites
(passing a `#frame` value where `#perm` is required is an `E0410` error), exactly
as if the body had been visible.

To use your own C/Rust library with `aurorac build`, link it into the
`aurora-exe` crate (its `build.rs` is the hook); the runtime already bundles
`image`, `fontdue`, `hound`, Rapier, and the `pathfinding` crate this way.

---

## Standard library prelude

Aurora source, appended to every program, in `crates/aurora-std`. It is plain
Aurora - nothing here is a back door into the host - so a game can read it, and
everything below compiles exactly the way your own code does.

**This is a reference, not a list of highlights.** Every name the prelude defines
has an entry, with its CONTRACT: the capacity, the domain, and what happens at the
edge. That last part is the whole point. Half of this file's absence is why
`get(1)` on a one-element list used to answer 0, why a 40x40 `grid` aborted a
thousand calls after the mistake that made it, and why nobody knew `List` held 32
things. `crates/aurora-std/tests/documented.rs` is the ratchet: a prelude name
with no entry here, or an entry whose argument list disagrees with the
declaration, fails the build.

**Where a builtin already does the job, the prelude forwards to it.** `min`,
`max`, `abs` and `clamp` are polymorphic INLINE builtins over both `i64` and
`f64`; the spellings below are one-line forwarders, kept because game code calls
them, and the inline form is what you should reach for in new code. Measured over
20M iterations, the hand-rolled `maxi` they replaced cost 6.4-8.3 ms of marginal
work against 2.2-2.9 ms for `max`.

**Aborts, not sentinels.** A contract violation calls `fatal(..)` and names the
value that broke it. Every alternative - 0, -1, a mirrored index - is a value some
caller already treats as an answer.

### Scalars

Every clamp spelling requires `lo <= hi`; with `lo > hi` it answers `hi`.

| Name | Contract |
|---|---|
| `mini(a, b) -> i64` | forwards to `min` |
| `maxi(a, b) -> i64` | forwards to `max` |
| `absi(a) -> i64` | forwards to `abs`. `absi(i64_min())` is `i64_min()`: the absolute value of the least i64 is not an i64 |
| `clampi(x, lo, hi) -> i64` | forwards to `clamp` |
| `minf(a, b) -> f64` | forwards to `min` |
| `maxf(a, b) -> f64` | forwards to `max` |
| `clampf(x, lo, hi) -> f64` | forwards to `clamp` |
| `saturate(x) -> f64` | `clamp(x, 0.0, 1.0)` |
| `clamp01(x) -> f64` | the same function under its other name |
| `lerp(a, b, t) -> f64` | `a + (b - a) * t`. `t` is not clamped, so it extrapolates outside 0..1 |
| `mixf(a, b, t) -> f64` | forwards to `lerp` |
| `signf(x) -> f64` | -1.0, 0.0 or 1.0. Exactly 0.0 answers 0.0 |
| `signi(x) -> i64` | -1, 0 or 1 |
| `fract(x) -> f64` | `x - floor(x)`, so it is in [0, 1) for negative `x` too |
| `stepf(edge, x) -> f64` | 0.0 below `edge`, 1.0 at or above it |
| `smoothstep(t) -> f64` | the 3t²-2t³ curve, with `t` clamped to 0..1 first |
| `approach(cur, target, step) -> f64` | move `cur` toward `target` by at most `step`, never past it. A negative `step` moves away |
| `max3(a, b, c) -> i64` | the largest of three |
| `min3(a, b, c) -> i64` | the smallest of three |

### The two remainders

Aurora's `%` works on BOTH `i64` and `f64`, and truncates toward zero, so it
answers a NEGATIVE remainder for a negative left operand: `(0-1) % 5` is -1 and
`(0.0-1.0) % 5.0` is -1.0. Anything used as an index, a frame or a cell needs
these instead, and everything in the prelude that wraps is built on them.

| Name | Contract |
|---|---|
| `modp(v, m) -> i64` | the unique `r` with `0 <= r < m` and `m` dividing `v - r`. Correct at `i64_min()`. **`m <= 0` ABORTS** |
| `fmodp(a, m) -> f64` | the same for floats, in [0, m), and CONGRUENT to `a` at every magnitude, because it is built on the float `%`, which is an exact `fmod`. `fmodp(-1e30, 7.0)` is 2.0. **`m <= 0.0` ABORTS.** A non-finite `a` gives a non-finite answer. Two other implementations were measured and rejected: `(a / m) as i64` saturates and leaves the range entirely, and `a - floor(a/m)*m` stays in range while silently losing the value once `a/m` passes 2^53 |
| `wrapi(x, lo, hi) -> i64` | wrap `x` into [lo, hi). An empty or inverted range answers `lo`. `x - lo` must not overflow |
| `wrapf(x, lo, hi) -> f64` | the same for floats. `hi <= lo` answers `lo` |

### Integer math

Aurora wraps integer overflow silently, so the operations whose job is to grow
check first and abort naming both operands.

| Name | Contract |
|---|---|
| `i64_max() -> i64` | 9223372036854775807 |
| `i64_min() -> i64` | -9223372036854775808 |
| `imul_would_overflow(a, b) -> i64` | 1 if `a * b` would leave the i64 range. Pure; it never performs the multiply, so it cannot itself overflow or trap |
| `imul(a, b) -> i64` | `a * b`, or an **ABORT** naming both |
| `ipow(base, exp) -> i64` | binary exponentiation, O(log exp). **ABORTS** on a negative `exp` and on overflow. `ipow(x, 0)` is 1 for every `x` |
| `factorial(n) -> i64` | `n!`; `n <= 1` is 1. **ABORTS** on a negative `n` and on overflow, which starts at 21 |
| `gcd(a, b) -> i64` | the greatest common divisor of the absolute values; `gcd(0, 0)` is 0. **ABORTS** at `i64_min()` |
| `lcm(a, b) -> i64` | 0 if either is 0. **ABORTS** on overflow |
| `isqrt(n) -> i64` | the largest `r` with `r*r <= n`, correct at `i64_max()`. **ABORTS** on a negative `n` |

### Strings

| Name | Contract |
|---|---|
| `str_repeat(s, n) -> str` | `s` repeated `n` times; `n <= 0` is `""`. Built by doubling, so it interns O(log n) intermediates rather than n |
| `yes_no(b) -> str` | `"yes"` for any non-zero, else `"no"` |
| `labeled(label, n) -> str` | `label + str(n)` |
| `join2(a, b, sep) -> str` | `a + sep + b` |

### Key codes

Never write an input code as a literal: it is a copy of the engine's table, and
every copy written so far has had a wrong row in it. These ask `input_code`, which
answers from that table itself, so they cannot drift. Any key not named here is
`input_code("KeyJ")`.

| Name | Contract |
|---|---|
| `key_left() -> i64` | `input_code("ArrowLeft")` |
| `key_right() -> i64` | `input_code("ArrowRight")` |
| `key_up() -> i64` | `input_code("ArrowUp")` |
| `key_down_arrow() -> i64` | `input_code("ArrowDown")`. Named for the ARROW, because `key_down(code)` is the builtin that asks whether a key is held |
| `key_space() -> i64` | `input_code("Space")` |
| `key_w() -> i64` | `input_code("KeyW")` |
| `key_a() -> i64` | `input_code("KeyA")` |
| `key_s() -> i64` | `input_code("KeyS")` |
| `key_d() -> i64` | `input_code("KeyD")` |

### Lengths and distances

One formula, under the names game code calls it by. 2D code reads the pair as
(x, y) and 3D ground-plane code reads it as (x, z); it is the same arithmetic,
which is why there is one of it. Prefer the `_sq` forms inside a loop over every
creature - comparing squared distances needs no square root.

| Name | Contract |
|---|---|
| `len2d_sq(dx, dz) -> f64` | `dx*dx + dz*dz`. THE implementation; everything below is a rename of it |
| `len2d(dx, dz) -> f64` | its square root |
| `dist2d_sq(ax, az, bx, bz) -> f64` | squared distance between two points |
| `dist2d(ax, az, bx, bz) -> f64` | distance between two points |
| `dist2(x0, y0, x1, y1) -> f64` | the same function; the name 2D game code uses |
| `len3d_sq(dx, dy, dz) -> f64` | `dx*dx + dy*dy + dz*dz` |
| `len3d(dx, dy, dz) -> f64` | its square root |
| `dist3d_sq(ax, ay, az, bx, by, bz) -> f64` | squared distance in three dimensions |
| `dist3d(ax, ay, az, bx, by, bz) -> f64` | distance in three dimensions |

### Vectors

`Vec2` and `Vec3` are ordinary prelude structs with named fields, not builtin
vector types: `v.x`, `v.y`, `v.z`. There are no swizzles.

| Name | Contract |
|---|---|
| `vec2(x, y) -> Vec2` | construct |
| `Vec2::add(o) -> Vec2` | componentwise |
| `Vec2::sub(o) -> Vec2` | componentwise |
| `Vec2::scale(s) -> Vec2` | by a scalar |
| `Vec2::dot(o) -> f64` | dot product |
| `Vec2::length() -> f64` | `len2d` of its components |
| `Vec2::dist(o) -> f64` | `dist2d` to another point |
| `vec3(x, y, z) -> Vec3` | construct |
| `Vec3::add(o) -> Vec3` | componentwise |
| `Vec3::sub(o) -> Vec3` | componentwise |
| `Vec3::scale(s) -> Vec3` | by a scalar |
| `Vec3::dot(o) -> f64` | dot product |
| `Vec3::cross(o) -> Vec3` | cross product, right-handed |
| `Vec3::length() -> f64` | `len3d` of its components |
| `Vec3::normalize() -> Vec3` | unit length, or the vector unchanged if it is zero - never a division by zero |

### `Time` - reading the clock, and the one tick/second conversion

The tick builtins are the raw clock. What they lacked was a home for the
CONVERSION, so every caller wrote it out - counted in one game on this engine, 44
sites across 20 files in six spellings of the same arithmetic, which is six
chances to disagree.

`seconds_to_ticks` is the sharp one. Written the obvious way as `(s * rate) as
i64` it TRUNCATES: 0.7 seconds at 60 Hz is 41 ticks rather than 42, so a window
specified in seconds comes out a tick short about half the time. It rounds to
NEAREST here, once, for everybody.

`time()` is a SNAPSHOT rather than live accessors, so every number a caller uses
in one place came from the same instant.

| Name | Contract |
|---|---|
| `ticks_to_seconds(ticks) -> f64` | ticks at `tick_rate()`. The only conversion |
| `seconds_to_ticks(seconds) -> i64` | seconds at `tick_rate()`, rounded to NEAREST - not truncated |
| `time() -> Time` | a reading of the clock, taken once |
| `Time::ticks() -> i64` | ticks since the program started; what rules should be written against |
| `Time::seconds() -> f64` | the same instant in seconds |
| `Time::delta() -> f64` | the fixed step in seconds - what one tick is worth, never the frame time |
| `Time::rate() -> f64` | ticks per second |
| `Time::alpha() -> f64` | how far this frame sits between the last tick and the next, in `0..1`. For interpolating what is DRAWN; a rule that reads it is frame-coupled |
| `Time::since(tick) -> i64` | ticks elapsed since `tick`, without anyone keeping a counter |
| `Time::seconds_since(tick) -> f64` | the same, in seconds |

### `Stopwatch` - an interval in ticks

Measures elapsed simulation time. It stores the tick it began on and subtracts,
so the reading is DERIVED from `tick_count()` rather than counted alongside it.

That distinction is the whole point. The usual shape - a counter on a component
and a system that increments it - has a defect built into it, and it is not a
typo, it is a mistake about where the ZERO is. A real fight timer counted on the
fixed tick but was STARTED once per frame, so a frame draining two ticks began
the count a tick late: 59 ticks at one tick per frame, 58 at two, 57 at three,
all read at the same tick 60. Nothing here can drift from the tick, because
nothing here is a second copy of it.

It is a value, so a `Stopwatch` inside a component is part of the world: it
hashes, saves and replicates, and two runs at different frame rates produce
identical bytes.

| Name | Contract |
|---|---|
| `stopwatch() -> Stopwatch` | a stopwatch that has never run; reads 0 |
| `Stopwatch::start()` | begin at this tick, discarding any earlier reading |
| `Stopwatch::start_at(tick)` | begin at a NAMED tick. `Timer` uses it to defer its origin when armed from a frame; a Stopwatch does not defer on its own, because it reports elapsed time and deferring would make ninety ticks read as eighty-nine |
| `Stopwatch::stop()` | freeze at the current reading. A no-op when already stopped, so stopping twice cannot restart the reading |
| `Stopwatch::resume()` | continue from the frozen reading; time spent stopped is not counted. A no-op when already running |
| `Stopwatch::running() -> i64` | 1 while it is running |
| `Stopwatch::ticks() -> i64` | the reading in ticks; independent of the frame rate |
| `Stopwatch::seconds() -> f64` | the reading in seconds at `tick_rate()`, the simulation's rate rather than the display's |
| `Stopwatch::reached(n) -> i64` | 1 once `n` ticks have elapsed. Named so `>=` versus `>` is decided once rather than by every caller |

### `Held`, `Impulse` and `Once` - carrying a value from the frame to the tick

A frame drains a variable number of fixed ticks - zero on a fast frame, two or
three on a slow one. That puts a hazard at the boundary which is invisible at
exactly one tick per frame, which is what everybody develops at.

What a frame hands the tick differs in TWO independent ways: whether the tick
consumes it, and if so whether repeats ADD or REPLACE.

- **Held** - a LEVEL, true until restated: a stick position, an analogue
  trigger, a facing. Every tick of the frame reads the same one and it is never
  consumed.
- **Impulse** - a SUM, reaching exactly one tick: a shove, a queued press.
  Applied twice it happens twice; lost, it never happens. It accumulates while
  no tick runs and empties the moment one does.
- **Once** - an ABSOLUTE STATEMENT, reaching exactly one tick: a placement, a
  teleport, "you are standing here now". Consumed like an Impulse, but the LAST
  one wins rather than the sum, because two placements are not a placement twice
  as far away.

(`Asks` below is the fourth: an EVENT rather than a value.)

**A teleport is a `Once`, not an `Impulse`**, and this page said otherwise until
`Once` existed - `add` would have summed two of them into a coordinate neither
caller asked for. Nothing had relied on it; the correction is recorded here
rather than quietly swapped, because the wrong version is the one a reader may
already be carrying.

Written by hand these are the same field plus somebody remembering whether to
clear it, and getting it wrong is silent and frame-rate dependent. Measured in a
game on this engine: a movement intent banked once per frame by an accumulating
`owe_step`, spent and cleared once per tick by the mover - a correct Impulse used
for something that is Held.

They are two types so that confusing them is a call that does not compile rather
than a bug that appears at 30 fps. `Impulse` has `take`; `Held` does not.

| Name | Contract |
|---|---|
| `held(v) -> Held<T>` | a held value, initially `v` |
| `Held::set(v)` | frame side: what is being asked for now |
| `Held::get() -> T` | tick side: the value, unconsumed. Every tick of a frame reads the same one |
| `impulse() -> Impulse` | an empty impulse. `f64` only - an impulse is ADDED, and that needs arithmetic |
| `Impulse::add(d)` | frame side: ACCUMULATES, so a shove survives a frame that drained no ticks |
| `Impulse::peek() -> f64` | what is pending, without taking it |
| `Impulse::take() -> f64` | tick side: the value, once. The next tick of the same frame gets 0 |
| `once(v) -> Once<T>` | a one-off absolute statement, seeded with `v` and NOT armed. Generic, like `Held` - an absolute statement means something for any type, where a sum needs arithmetic |
| `Once::put(v)` | frame side: LAST WINS and arms it. Stating it twice before a tick runs is not an error and not a sum - the second statement is the true one |
| `Once::pending() -> i64` | 1 if something is waiting, 0 if not. ASK THIS BEFORE `take` |
| `Once::peek() -> T` | what is pending, without taking it - the read a PROJECTION needs, so a reader can be told the answer the owner is about to reach on its next tick. AT THE EDGE: exactly as for `take`, on a box nobody armed this returns the seed, so `pending` is not optional |
| `Once::take() -> T` | tick side: the statement, once, and disarms. AT THE EDGE: on a box nobody armed this returns the seed, which is why `pending` is not optional - applying a stale statement is the spring-back a `Held` would have caused |

**`Held` is generic because "true until restated" is a property of the CARRY, not
of the number carried.** A stick position is a `Held<f64>`; which physics capsule
a body is bound to is a `Held<i64>`, restated when a room loads and read by every
tick after - the same contract exactly. Held as an `f64` an id would be a row of
the world storing an integer as a float.

### `Asks` - a PRESS carried from the frame to the tick, exactly once

The third member of the family above, and the one every action game rediscovers.
`Held` carries a LEVEL and `Impulse` a SUM; an ask carries an EVENT: the player
pressed something, and exactly one tick must act on it.

A bool the frame sets and the tick clears fails in both directions. Set it on a
frame that drains no tick and the next frame overwrites it - the press is gone.
Clear it on the tick and a frame that ran twice sets it twice - the press lands
twice. Both were live defects in a game on this engine.

So an ask is a `Timer`: armed by the frame, spent by the tick, and it EXPIRES.
Expiry is the design, not an implementation detail - a press that fires half a
second late is one the player has decided against.

**One slot per kind, deliberately not a ring.** A queue holding several presses
of the same kind is input storage wearing a feature's name: press attack five
times during a long swing and get five swings. One slot means the newest press
replaces the older, which is what pressing again means.

**WHICH kinds exist is the game's business.** A game declares its own
`const ASK_SWING: i64 = 0` and indexes with it; the prelude knows only that there
are `ASK_SLOTS` of them. An index outside `0..ASK_SLOTS` is out of bounds and
aborts, like any array.

| Name | Contract |
|---|---|
| `ASK_SLOTS` | how many distinct asks a single `Asks` can hold: **16** |
| `Asks` | the table itself. A value, so it lives in a component and hashes, saves and replicates like anything else |
| `asks() -> Asks` | an empty table: no ask live in any slot |
| `Asks::ask(kind, ticks)` | frame side: bank a press, live for `ticks` ticks. Armed between ticks it begins at the NEXT one, so it gets its whole budget. Re-arming a live slot replaces it |
| `Asks::live(kind) -> i64` | 1 if an ask is waiting. Reading does NOT spend it |
| `Asks::take(kind) -> i64` | tick side: 1 if one was waiting, and it is spent. The next tick of the same frame gets 0 - this is what makes one press one action |
| `Asks::drop_ask(kind)` | withdraw an ask that has been superseded rather than acted on |

### `Timer` - a `Stopwatch` with a length

"For how much longer" is hand-rolled the same way in every game: a field set to a
duration and a system that subtracts one from it. That shape has a defect which
is not about arithmetic - IT ONLY RUNS IF SOMETHING RUNS IT. Measured on this
engine: stopping a per-creature tick for corpses was correct, and it was also the
only thing decrementing the guard counter, so dead bodies deflected the player
forever. Nothing was wrong with the countdown; the system feeding it had
legitimately stopped, and a countdown that is not counted freezes.

A length measured against `tick_count()` cannot freeze, because nobody has to
tick it.

PAUSING IS NOT CANCELLING, and that is why the type carries an `armed` flag.
Both stop the inner stopwatch, so without it they would be one state and a game
could not say "this gap does not run while you are staggered" - which is a real
requirement: a boss's attack gap counts down only between moves, and a
micro-staggered boss's gap is frozen. A length that elapsed against the tick
regardless would have bosses coming out of a stagger and attacking sooner.

`running` and `done` are not complements: a timer never started, cancelled, or
paused is neither. Collapsing idle into "done" is how something fires once at startup for a
reason nobody can find.

| Name | Contract |
|---|---|
| `timer(ticks) -> Timer` | a timer of that length, not started - idle |
| `Timer::start()` | start, keeping the length it was made with |
| `Timer::start_for(ticks)` | set the length and start. Armed from a FRAME it ticks from the next tick, armed inside a fixed system from this one - the caller is not asked, because it cannot know |
| `Timer::at_least(ticks)` | ensure at least `ticks` remain; extends, never shortens. What hitstop's `if n > stop { stop = n }` means |
| `Timer::cancel()` | idle again - neither running nor done |
| `Timer::pause()` | stop counting, staying ARMED. Neither running nor done while paused |
| `Timer::resume()` | count again from where it stopped. A no-op on a cancelled timer |
| `Timer::paused() -> i64` | 1 while armed but not counting |
| `Timer::running() -> i64` | 1 while counting and not expired. What a hand-rolled `if x > 0` asked |
| `Timer::done() -> i64` | 1 once expired, and only if it was ever started |
| `Timer::left() -> i64` | ticks remaining, never negative, 0 when idle |
| `Timer::elapsed() -> i64` | ticks since it started |
| `Timer::length() -> i64` | the length it is counting to |
| `Timer::fraction() -> f64` | how far through, in `0..1`. A zero-length timer is finished, not a division by zero |
| `Timer::seconds_left() -> f64` | the remainder in seconds, through the one conversion |

### `List<T>` - the bounded list

One implementation for every element type. `LIST_CAPACITY` is **32** and is the
array's declared length, so the number has one home.

The reductions take the identity as an argument - `sum(0)`, `maxv(0)`,
`sum(0.0)` - because Aurora has no traits and nothing can name "the zero of `T`".
That is what let one generic implementation replace `IntList`, `F64List` and
`List<T>`, which were three copies with the same bug in each.

Every index is checked against the LENGTH, not against the array. An index in
`[len, 32)` used to answer 0.

| Name | Contract |
|---|---|
| `LIST_CAPACITY` | 32 elements, for every element type |
| `intlist() -> List<i64>` | an empty `List<i64>` |
| `f64list() -> List<f64>` | an empty `List<f64>` |
| `List::capacity() -> i64` | `LIST_CAPACITY`. Ask before pushing |
| `List::size() -> i64` | how many elements are in it |
| `List::full() -> i64` | 1 when the next `push` would abort |
| `List::in_bounds(i) -> i64` | 1 when `i` names an element that is there |
| `List::clear()` | length 0; the storage is not cleared |
| `List::push(x)` | append. **ABORTS** when full |
| `List::get(i) -> T` | element `i`. **ABORTS** outside `[0, size())`, naming the index and the length |
| `List::set(i, x)` | overwrite element `i`. **ABORTS** on the same condition |
| `List::pop() -> T` | remove and return the last. **ABORTS** on an empty list |
| `List::sum(zero) -> T` | the fold; `zero` is the answer for an empty list |
| `List::maxv(empty) -> T` | the largest element; `empty` is the answer for an empty list |
| `List::minv(empty) -> T` | the smallest element; `empty` likewise |
| `List::mean(zero) -> f64` | the arithmetic mean as an f64; 0.0 for an empty list |

### Angles

One `pi`, and everything else derived from it.

| Name | Contract |
|---|---|
| `pi() -> f64` | 3.141592653589793 |
| `tau() -> f64` | `2.0 * pi()`, not a second literal |
| `deg2rad(d) -> f64` | degrees to radians, through `pi()` |
| `rad2deg(r) -> f64` | radians to degrees, through `pi()` |
| `angle_delta(from, to) -> f64` | the shortest way round, in (-pi, pi]. O(1) at every magnitude - it folds through `fmodp`, not by subtracting `tau` in a loop, which past 2^55 never terminated |
| `approach_angle(cur, target, step) -> f64` | move `cur` toward `target` by at most `step`, the short way round. The linear `approach` walks the long way whenever the pair straddles pi |

### Easing curves

Each takes `t` in 0..1 and answers the eased position. None clamps `t`, so a value
outside 0..1 extrapolates.

| Name | Contract |
|---|---|
| `ease_in_quad(t) -> f64` | `t²` |
| `ease_out_quad(t) -> f64` | `t(2-t)` |
| `ease_in_out_quad(t) -> f64` | quadratic in, quadratic out |
| `ease_in_cubic(t) -> f64` | `t³` |
| `ease_out_cubic(t) -> f64` | `(t-1)³ + 1` |
| `ease_in_out_cubic(t) -> f64` | cubic in, cubic out |

### Packed colour

A colour is one `i64` holding `0xRRGGBB`, which is what `fb_get` answers and what
`draw_text` takes.

| Name | Contract |
|---|---|
| `rgb(r, g, b) -> i64` | pack. Each channel is masked to 0..255, so an out-of-range value wraps rather than corrupting its neighbour |
| `red(c) -> i64` | the red channel, 0..255 |
| `green(c) -> i64` | the green channel |
| `blue(c) -> i64` | the blue channel |
| `color_lerp(a, b, t) -> i64` | interpolate per channel. `t` is not clamped |

### Collision

`Rect::contains` is THE rectangle hit test; everything else that asks the question
calls it.

| Name | Contract |
|---|---|
| `rect(x, y, w, h) -> Rect` | construct. `x`,`y` is the corner; a negative `w` or `h` contains nothing |
| `Rect::contains(px, py) -> i64` | 1 if inside. Half-open on the far edge, so tiling rectangles do not both claim the seam |
| `Rect::intersects(o) -> i64` | 1 if two axis-aligned rectangles overlap. Touching edges do not count |
| `circles_hit(ax, ay, ar, bx, by, br) -> i64` | 1 if two circles overlap or touch, by squared distance. **ABORTS** on a negative radius, which used to hit everything because `rs*rs` squares the sign away |
| `point_in_circle(px, py, cx, cy, r) -> i64` | 1 if the point is inside or on. **ABORTS** on a negative radius |
| `overlap_1d(a, aw, b, bw) -> f64` | overlap depth of two segments, 0.0 if disjoint |

### Sprite sheets and frame animation

| Name | Contract |
|---|---|
| `sheet(cols, tile_w, tile_h) -> SpriteSheet` | a grid sheet. **ABORTS** unless all three are positive, rather than dividing by zero at the first `src_x` |
| `SpriteSheet::src_x(index) -> i64` | source pixel X of frame `index`. **ABORTS** on a negative index, which used to answer a negative pixel offset |
| `SpriteSheet::src_y(index) -> i64` | source pixel Y. **ABORTS** on a negative index |
| `anim_frame(elapsed_ms, frame_ms, frames) -> i64` | the current frame of a loop, always in `[0, frames)`. A non-positive `frame_ms` or `frames` answers 0; a negative `elapsed_ms` wraps |

### Particles

| Name | Contract |
|---|---|
| `particle(x, y, vx, vy, life) -> Particle` | construct; `life` is in seconds |
| `Particle::step(dt, g)` | advance by `dt` seconds under gravity `g` (px/s²) and age by `dt`. Mutates through `self` |
| `Particle::alive() -> i64` | 1 while `life` is above 0.0 |

### 2D physics

| Name | Contract |
|---|---|
| `integrate_vel(v, accel, dt) -> f64` | one semi-implicit Euler velocity step |
| `body(x, y, w, h) -> Body` | an AABB body at rest |
| `Body::step(dt, gravity)` | integrate velocity then position. Mutates through `self` |
| `Body::bounds() -> Rect` | its rectangle this instant |
| `Body::collide(wx, wy, ww, wh) -> i64` | resolve overlap with a static rect along the least-penetration axis, zeroing that axis's velocity. 1 if a collision was resolved |

### Grid distances and pathfinding

| Name | Contract |
|---|---|
| `manhattan(ax, ay, bx, by) -> i64` | the 4-connected heuristic |
| `chebyshev(ax, ay, bx, by) -> i64` | the 8-connected heuristic |
| `step_toward(x, y, tx, ty) -> i64` | one greedy 4-connected step, packed as `dx*3 + dy` with each in -1..1, preferring the larger axis gap |
| `GRID_CAPACITY` | 1024 cells, the declared length of the three arrays a `Grid` holds |
| `grid(w, h) -> Grid` | a `w` by `h` grid, every cell walkable. **ABORTS** unless both are positive and `w*h <= GRID_CAPACITY` - at CONSTRUCTION, where the mistake is, rather than a thousand `set_wall` calls later |
| `Grid::capacity() -> i64` | `GRID_CAPACITY` |
| `Grid::width() -> i64` | `w` |
| `Grid::height() -> i64` | `h` |
| `Grid::in_bounds(x, y) -> i64` | 1 if `(x, y)` is a cell of THIS grid. Ask before writing |
| `Grid::set_wall(x, y, blocked)` | 0 walkable, non-zero blocked. **ABORTS** off the grid, which used to alias onto a live cell and corrupt the path field silently |
| `Grid::is_wall(x, y) -> i64` | the cell's value. **ABORTS** off the grid |
| `Grid::compute_field(gx, gy)` | breadth-first fill of the distance field from the goal. **ABORTS** if the goal is off the grid |
| `Grid::next_to(sx, sy) -> i64` | after `compute_field`, the cell INDEX of the neighbour one step closer to the goal, or -1 if unreachable. **ABORTS** if the start is off the grid. The index is `y * width() + x` |

### Immediate-mode UI

These draw into the framebuffer and report interaction from the live mouse
builtins, so they need `framebuffer(w, h)` first. `draw_text` is a no-op until a
font is loaded, so a widget still renders as shapes without one.

| Name | Contract |
|---|---|
| `fill_rect(x, y, w, h, r, g, b)` | an opaque rectangle, as two triangles |
| `fill_rect_a(x, y, w, h, r, g, b, a)` | the same with `a` coverage in 0..255, through the `fill_rect_alpha` builtin - one call rather than a loop, because a HUD plate is tens of thousands of pixels every frame |
| `ui_label(x, y, text, px)` | text at `px` pixels tall, in the default light grey |
| `ui_button(x, y, w, h, label) -> i64` | draw and hit-test in one call; 1 while hovered AND the mouse is down. Uses `Rect::contains`, like every other hit test here |
| `ui_slider(x, y, w, value) -> f64` | draw a horizontal slider and return the possibly-updated value, always in 0..1 |
| `button(x, y, w, h) -> Button` | a hit-test-only button, for code that draws itself |
| `Button::hovered(mx, my) -> i64` | 1 if the point is over it |
| `Button::clicked(mx, my, mouse_down) -> i64` | 1 if over it and `mouse_down` is 1 |

### The types

| Name | What it holds |
|---|---|
| `Vec2` | `x`, `y` |
| `Vec3` | `x`, `y`, `z` |
| `List` | `data`, `len` - the generic bounded list, `List<T>` |
| `Rect` | `x`, `y`, `w`, `h` |
| `SpriteSheet` | `cols`, `tile_w`, `tile_h` |
| `Particle` | `x`, `y`, `vx`, `vy`, `life` |
| `Body` | `x`, `y`, `w`, `h`, `vx`, `vy` |
| `Grid` | `cells`, `dist`, `queue`, `w`, `h` |
| `Button` | `r`, a `Rect` |

For the lightweight engines here (`Grid`, `Body`, the UI) prefer the
`phys_*`/`nav_*`/`navmesh_*` builtins above for anything serious: these are
zero-dependency defaults, not a physics engine. See [`examples/`](../examples/) -
`gamedev.aur`, `physics.aur`, `capstone.aur`.

## Known limitations

- **FFI structs with sub-8-byte fields** (e.g. `{i32, i32}`) aren't passed by
  value - they'd need layout packing. Scalars, pointers, and structs/arrays of
  `i64`/`f64` (by pointer) all work.
- **Performance** is Cranelift-level (release builds use `opt_level=speed`); there
  is no LLVM backend or autovectorization yet.
- **Tooling**: there is a CLI debugger, profiler, and LSP (diagnostics + completion),
  but no editor-integrated debugger UI, no package registry, and the language is
  young - treat it as a capable foundation, not a battle-tested production engine.
