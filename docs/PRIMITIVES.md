# Primitives, and the recipes that have a right order

Reach for these instead of re-deriving them. Each exists because a hand-rolled
version somewhere was wrong, and each is the ONE place its problem is solved -
so a second copy is a bug waiting to drift, not a convenience.

`ARCHITECTURE.md` says what the crates are and what must stay true.
`docs/04-stdlib-and-builtins.md` is the surface a program sees. This is for the
people working ON the compiler and runtime.

## Handles

**`aurora-slot::SlotMap<T>` is the one handle primitive.** Every Aurora resource
a program holds as an `i64` and the runtime later takes back goes through it:
GPU meshes and materials, 2D and 3D physics bodies, JSON nodes, models, float
blobs, measured images, decoded sounds.

It is generation-tagged, so a freed handle is REFUSED rather than aliased to
whatever took its slot. That is not a nicety - a stale mesh handle that silently
draws whichever asset loaded after it is a bug you find by looking at pixels,
weeks later, in a scene that changed for unrelated reasons.

Do not store resources in a `Vec` and hand out indices. The two tables that did -
images and sounds - each cost something specific:

* **a zeroed `i64` was a valid handle.** The first image opened was 0 and the
  first sound loaded was 0, so any default-initialized field silently named it.
  `Key::from_i64` rejects generation 0 for exactly this reason.
* **avoiding aliasure without generations means never reusing a slot,** which is
  a leak. The image table pushed a 0x0 tombstone per free and grew without bound,
  measured at ~26 bytes per open/free cycle.
* **and "is it live" ends up encoded in the payload** - it was `width > 0`, which
  is the same shape as the answer for a rectangle that did not fit.

### A handle that does not resolve is a FAULT, not a value

Each table pairs its `SlotMap` with two things, and both are the point:

| Want | Use |
|---|---|
| resolve a handle for use | `blob_span` / `with_image` / `sound_of` - they ABORT through `fatal()` naming the handle |
| ask whether a handle is live | `f32_blob_alive` / `image_alive` / `sound_alive` / `entity_alive` |

Never answer `-1` (or `0`, or `0.0`) for a handle that names nothing. Every one of
those is a number some caller already handles, so the program runs on with a
wrong answer - and a check written against it reads "no such image" as "a dark
frame". A question about the CONTENT (a point outside an image, a region that
does not fit) is different and may answer `-1`: that is a real answer.

The one documented exception is a sound handle of `-1`, which is a silent no-op,
because `load_sound` answers `-1` for a file it could not read and a game may keep
an unloaded slot at `-1` on purpose.

### One resolution-and-bounds point per table

**`blob_span(h, at, n, what)`** is the only place a blob handle and a range become
an address; `f32_load` and `f32_store` are a span of 1 through it, and every bulk
builtin goes through it too. Nothing clamps a negative index and nothing truncates
a range that runs past the end - the netcode's own accessors clamped with
`.max(0) as usize`, so a write to index -1 landed on element 0 and the two halves
of one job disagreed about the same input.

**`Samples` + `clip_axis` + `for_each_sample`** is the only place an image region
and a stride become pixel coordinates. `image_mean_luma`, `image_diff`,
`image_samples` and `image_count_where` are all reducers over it, so the region
rule, the stride rule and the empty-set rule are one fact rather than four copies.
COUNTS CLIP and MEANS REJECT, and the clip preserves sample PHASE (`x0 + k*step`)
- snapping the origin to 0 would sample a different set and move every threshold
already tuned against a hand-written loop, with nothing saying so.

## The prelude

**`crates/aurora-std` is the shelf, and a game reaching for a formula should find
it there rather than write it.** It is Aurora source appended to every program, so
adding to it costs a program nothing it would not have paid for the same code
written by hand - and `docs/04-stdlib-and-builtins.md` documents all 150 names
with their contracts.

| Want | Use | Never |
|---|---|---|
| A positive remainder | `modp(v, m)` for integers, `fmodp(a, m)` for floats | `%`, which truncates toward zero and answers NEGATIVE for a negative left operand - as an index, a frame or a cell that is a live wrong answer |
| The shortest way between two angles | `angle_delta(from, to)` | a fold that subtracts `tau` in a loop; past 2^55 that subtraction is a no-op in f64 and the loop never exits |
| A 2D length or distance | `len2d_sq` / `len2d` / `dist2d` / `dist2` - all one formula | `sqrt(dx*dx + dz*dz)` written out; there were five spellings agreeing by luck |
| The smaller/larger/absolute/clamped value | the `min`/`max`/`abs`/`clamp` BUILTINS, which are polymorphic and lowered inline over both `i64` and `f64` | `if a > b { a } else { b }` - measured at 2.9x the marginal cost, and the reason the prelude's `mini`/`maxi`/`absi`/`clampi`/`minf`/`maxf`/`clampf` are one-line forwarders |
| A bounded collection | `List<T>`, with `intlist()` / `f64list()` | a second list type per element type; there were three, with the same bounds bug in each |
| An input key code | `input_code(name)`, or the `key_*` helpers built on it | a literal. Four copies of that table existed and one had `Space = 0` |
| To grow an integer | `imul` / `ipow` / `factorial`, which abort naming both operands | bare `*`; Aurora wraps overflow silently, and a wrapped factorial is not a large number, it is an arbitrary one |

**A contract violation calls `fatal(msg)`, and the message names the value.**
`assert(cond)` can only ever say "assertion failed". Write the guard as
`if bad { fatal(..) }` and NEVER as `assert_msg(ok, ..)`: the message argument is
evaluated eagerly, so the second shape builds and interns a string on every
passing access.

**It is tested by RUNNING it.** `crates/aurora-std`'s own unit test parses the
prelude and type-checks it, and that is exactly why `modp` shipped mirroring every
negative input, `isqrt(i64::MAX)` shipped negative and `angle_delta` shipped able
to hang: none of those is a type error. `crates/aurorac/tests/stdlib_behaviour.rs`
compiles it through the real backend and asserts what came out, and each of its
cases states the specification in a vocabulary the prelude does not own.
`crates/aurora-std/tests/documented.rs` is the ratchet that keeps every name
documented, in the shape of `documentation_debt_only_shrinks`.

## Aggregates in generated code

| Want | Use | Never |
|---|---|---|
| Space for an aggregate with call lifetime | `alloc(b, env, slots)` | a bare `create_sized_stack_slot` - `alloc` routes anything past `VSTACK_THRESHOLD` to the value stack so a big struct does not blow the frame |
| Copy an aggregate | `copy_agg(b, env, dst, off, src, cty)` | an unrolled load/store chain; it drops to `memcpy` for large ones |
| Does this expression own its storage? | `produces_fresh_storage(&e.kind)` | assuming - guessing "fresh" wrong ALIASES silently, guessing "place" wrong costs one copy |
| Is this an aggregate at all? | `is_aggregate(&cty)` | `!c.is_scalar()` written out again |

**An aggregate is a VALUE.** `let b = a`, `b = a`, `s.f = a`, `v[i] = a` and a
by-value parameter all copy. `&T` / `&mut T` and a method's `self` are the only
things that share. See §8.0 of `docs/01-grammar-and-types.md`; the eleven tests
that pin it are in `crates/aurora-codegen/tests/value_semantics.rs`.

## Types that hide expressions

**An array type's length is an expression inside a type.** `[T; N]` where `N` is
a const has been forgotten by three separate passes - the initialiser, `ty_to_cty`,
and the module flattener - and every one failed SILENTLY, producing a
zero-length or unsized array whose first read panicked somewhere else entirely.

- Resolving a length: `aurora_typeck::convert::array_len_of`, and codegen's
  `ty_const_len` against the `TY_CONSTS` table.
- Walking a type in a new pass: handle `TypeKind::Array`'s `len`, not just its
  `elem`.
- Locked by `crates/aurora-codegen/tests/const_array_length.rs`, which runs the
  literal, const, arithmetic-const and repeat-count forms, and all of them one
  module deep.

**A pass that walks items must not end in `_ => {}`.** The flattener did, and it
silently skipped const type annotations, `impl` method signatures, trait
signatures, enum payloads and struct field defaults. Explicit arms make a new
`ItemKind` a compile error instead of a silent omission.

## Transforms

**`without_scale(m)` for a socket.** A socket PLACES and ORIENTS; it does not
resize. Divides each basis column by its own length and leaves the translation
column alone.

Do NOT decompose to a quaternion and recompose. A mirrored bone has a negative
determinant, no quaternion can represent a reflection, and the round trip drops
it silently - a prop on the rig's mirrored side comes back inside-out. That
version was written once and reverted for exactly that. Six tests in
`crates/aurora-render3d/src/scene/tests.rs`.

**Measure a skinned model through its bind matrices** (`Model::bind_pose_bounds`),
never from raw vertices: skinned geometry stays in the source file's bind space,
so a centimetre export sizes a collider a hundred times too large.

## Input codes

**`code_to_key` in `crates/aurora-window/src/imm.rs` is the ONLY place a key
code means a key.** `key_name` and `key_code` beside it are DERIVED from it by
walking `0..=KEY_CODE_MAX`, and the name they answer with is winit's own
`KeyCode` variant - the W3C `KeyboardEvent.code` string. There is no inverse
table to keep in step, with `code_to_key` or with winit.

Never write an input code as a literal, in Rust, in Aurora, or in a doc: it is a
copy of that table. Four copies existed, one had `Space = 0`, and a shipped game
had its dodge roll on Left Arrow while its tests passed by reading its own wrong
number back. Aurora exposes `input_code(name)` / `input_name(code)` so a program
never holds one.

**`MOUSE_CODE_BASE` in `crates/aurora-runtime/src/lib.rs`** is the other half:
codes at or above it are mouse buttons. `code_is_down` and `inject_action` are
the only two things that apply that rule, and `INPUT_CODE_MAX` is derived from
it plus `MOUSE_NAMES`. A caller that needs to press an action calls
`inject_action`, never its own key-or-button branch.

## Adding a builtin

Six places, in this order. Missing one fails at a different layer each time,
and only the last two are caught automatically.

1. `crates/aurora-render3d/src/scene.rs` (or whichever crate owns the state) -
   the implementation, as a method on `Scene`.
2. `crates/aurora-window/src/imm.rs` - the `with_gfx` wrapper, with the default
   the caller gets when there is no graphics context.
3. `crates/aurora-window/src/lib.rs` - re-export it as `imm_*`.
4. `crates/aurora-runtime/src/lib.rs` - a `#[no_mangle] pub extern "C"` shim.
5. `crates/aurora-abi/src/lib.rs` - a row in the `for_each_builtin!` table.
6. `docs/04-stdlib-and-builtins.md` - a row in the right table.

Step 6 is not optional and is enforced: `documentation_debt_only_shrinks` fails
the build for an undocumented builtin, and `documented_arity_matches_the_table`
fails if the documented signature disagrees with the row. There is an
`UNDOCUMENTED` list; adding to it is the wrong answer almost every time.

The table's other tests are worth knowing before you write a row:
`names_are_unique`, `symbols_follow_the_naming_convention`,
`scalar_rows_take_only_scalars`,
`a_string_or_array_argument_is_spelled_rather_than_encoded`,
`only_a_text_row_returns_str`.

## Bump allocators

Aurora has three, and they are the same shape: one large `Vec<u8>` per chunk,
interior pointers handed out of it, freed in bulk. The region `Arena`
(`aurora-runtime/src/lib.rs`), the `VStack`
(`aurora-runtime/src/vstack.rs`) and the ECS `Store`'s chunked component columns.

### A mark is a SEQUENCE NUMBER, never a position

`Arena::mark` returns an id from a monotonic counter, and `release` resolves it
against the arena's own mark stack. It used to be a raw `(chunk_index, offset)`
pair, while an oversized allocation did `chunks.insert(cur, ..)` and renumbered
every chunk at and above `cur` - so `arena tmp { let b = #frame [0.0; 200000] }`
filled a live `#frame` value allocated BEFORE the block with `0xDE`. Silently,
from ordinary source, with no sanitiser able to see it.

If you add a mark/rewind pair anywhere, the token must not be derived from a
physical position that a later allocation can move. Two numbers that have to
agree to be correct are one number that has not been written yet.

Oversized blocks are held OUT of the chunk list for the same reason: the chunk
list is append-only, so an index means the same chunk forever.

### The sanitiser cannot see inside any of them

To ASan a chunk is ONE live object, so an overrun from one slot into the next, a
read of arena space `region_release` gave back, or a read of a component row a
despawn vacated is an access inside a live object and nothing reports it. 245
tests once produced zero reports while the region arena was destroying live data.

**`aurora-runtime/src/asan.rs` is the one primitive**: `poison` / `unpoison`, no-ops
unless the `sanitizer` feature is on. The rule for every allocator is the same -
backing store is POISONED the moment it is created, an allocation UNPOISONS
exactly what it hands out, and a free/pop/release/reset POISONS exactly what it
takes back. Always `unpoison`, write, `poison`: filling released space with
`0xDE` is itself a write, and doing it to poisoned memory reports your own
bookkeeping. A fourth allocator that skips this makes `tools/asan.sh` say
"clean" about it forever.

## A caller-supplied index at the `extern "C"` boundary

A host function's `# Safety` section can be perfectly true about the POINTERS and
still be wrong about the program, because the indices, lengths and sizes
travelling beside them come from Aurora source. A Rust slice index on one of
those is a `panic!`, and a `panic!` cannot cross `extern "C"`: the process aborts
with `failed to initiate panic, error 5` and no message at all.

**`aurora-runtime/src/bounds.rs`** is where that check lives - a PURE finder
(`bad_triangle_index`, unit-tested directly) plus a thin wrapper that goes
through `fatal()` naming the triangle, the corner, the index and the count. Split
in two so the rule is testable without killing the test process.

Never clamp instead. A silently clamped triangle builds a mesh the program did
not describe, and the character that then walks through a wall is a bug report
about the wrong subsystem.

## Running the tests

    cargo test --workspace --profile release-test -j 4

`release-test` inherits `release` and turns LTO off. `--release` runs the same
tests in ninety-plus minutes, almost all of it linking: every integration test
is its own binary and each links the whole runtime, so thin LTO runs once per
binary over that graph. Same `opt-level`, so the timing-sensitive suites
(`frame_clock`, `fixed_stage`) still measure an optimized build.

`-j 4` is not arbitrary either - the default is one rustc per core and makes the
machine unusable while it runs.

## Rules that are not functions

- **A frame ends at `input_step`**, where the input edge snapshot rolls and the
  frame's delta is spent. `frame_dt` is measured once per frame and reused;
  reading it is not destructive, because `run_systems` reads it too.
- **A `stage(FixedUpdate)` system advances by simulated time**, never by frame
  count, and at most `MAX_CATCHUP_STEPS` run in one frame.
- **`r3d_material_texture` binds BY NAME.** Ask the mesh what its materials are
  called (`r3d_material_count` / `r3d_material_name`) rather than guessing; a
  wrong name renders white and says nothing.
- **A whole-sheet UV is not a bug.** `0..1` is one repeat against a TILING
  texture and the entire atlas against an ATLAS. Which is correct is a fact
  about the material, not the mesh.

## Text

**`draw_text` works with no asset.** A 5x7 ASCII font ships in the binary
(`aurora-runtime/src/font.rs`) and is used whenever no TTF is loaded; `load_font`
overrides it. Glyphs scale by whole pixels (`px / 7`, never below 1), which suits
a low-poly game and cannot go blurry.

Before this, `load_font` needed a TTF on disk and `render_text` returned
SILENTLY without one - so a program with no font drew nothing and said nothing,
which looks identical to text drawn off-screen, in the background colour, or
behind something. Poly Souls carried ninety lines of seven-segment glyphs made
of rectangles, in two copies, to get around it.

`text_width` answers for the built-in font too. It used to return 0, so
`x - text_width(s, px) / 2` centred a label at zero width - hard against the
left edge, in the one case where the text was also invisible.

The glyph table is generated from an ASCII-art spec, not typed as hex, and
`a_glyph_matches_its_spec` renders two glyphs back to `#` and space so a table
shifted by one cannot land quietly.

**2D drawing needs `framebuffer(w, h)` first.** `window_open` does not create
one, and every 2D call is a silent no-op without it - including `save_png`,
which then writes no file.

**`fb_width()` / `fb_height()` before laying out a HUD.** They return 0 when
there is no framebuffer, so `fb_width() / 2` is a harmless zero rather than a
plausible wrong number. Positions typed as constants are right for exactly the
resolution they were written at: Poly Souls' dialogue banner was placed for
640x360 and sat across the middle of a 960x540 capture.
