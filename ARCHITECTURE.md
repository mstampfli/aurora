# Aurora - how it works

## Theory of operation

Aurora is a compiled language for games: one source file plus its dependencies become native code
through Cranelift, and everything a game needs - windowing, a 3D renderer, physics, audio,
netcode - is a **builtin** rather than a library, so a program calls `r3d_draw` or `net_host` the
way it calls `sin`. There is no interpreter in the shipping path; `aurorac run` compiles and runs.
The builtin surface is generated from one table (`aurora-abi`), which is what keeps the compiler's
idea of a builtin and the runtime's implementation of it from drifting apart.

## The pipeline

Source text to a running program, in order. Each stage is a crate, and each hands the next a
value rather than mutating shared state.

`read_program` (+ `modload` for `mod NAME;`, + manifest `[dependencies]`, + `aurora-std`'s prelude)
-> `aurora-lexer` -> `aurora-parser` (-> `flatten` lowers `mod` blocks to mangled top-level items)
-> `aurora-check` (AST-level static checks) -> `aurora-typeck` (+ `aurora-types` for unification)
-> `aurora-codegen` (Cranelift) -> native code calling `aurora-runtime`.

`aurora-shader` and `aurora-gpu` branch off the same AST for `@vertex`/`@fragment`/`@compute`
functions, lowering them to WGSL instead of machine code.

## Codemap

**Front end**

| Crate | Owns |
|---|---|
| `aurora-span` | source positions. Depends on nothing |
| `aurora-diag` | the user-facing errors, warnings and notes |
| `aurora-lexer` | text to tokens |
| `aurora-ast` | the tree, and the monomorphizer over it |
| `aurora-parser` | tokens to AST; module flattening and file-module loading |
| `aurora-check` | static checks that need no inference |
| `aurora-types` | type representation and the unification engine |
| `aurora-typeck` | bidirectional type checking |
| `aurora-std` | the prelude, written in Aurora, appended to every program |

**Back end**

| Crate | Owns |
|---|---|
| `aurora-abi` | the builtin table: the single source of truth for every builtin's name, signature and symbol |
| `aurora-codegen` | AST to native code via Cranelift |
| `aurora-interp` | a tree-walking interpreter for the computational subset; used by tooling, not by `run` |
| `aurora-exe` | the tiny binary a built program links against |

**Runtime and engine**

| Crate | Owns |
|---|---|
| `aurora-runtime` | every host function compiled code calls: `phys3d_*`, `net_*` (netgame), audio, input, the r3d bridge, and the value stack that holds aggregates too large for a machine frame |
| `aurora-gfx` | CPU rasterization: the 2D framebuffer, text, sprites |
| `aurora-asset` | authored art in memory - geometry, materials, skeletons, clips - and every importer that produces it (glTF/GLB, OBJ, FBX). No GPU dependency, so the offline baker reads a file without linking a renderer and importers are testable with no adapter |
| `aurora-render3d` | the GPU 3D renderer: meshes, materials, skinning, lights, shadows, the scene. Sits on `aurora-asset` and uploads what lands there |
| `aurora-window` | a real window and input (winit + wgpu), and the immediate-mode surface the builtins call |
| `aurora-audio` | synthesis, mixing and decoding |
| `aurora-net` | the reliable-UDP transport, snapshots, interest, lag compensation |
| `aurora-gpu` | live GPU execution of Aurora compute/render shaders |
| `aurora-shader` | Aurora shader functions to WGSL |
| `aurora-slot` | generation-tagged slot storage: stable handles a freed slot cannot answer to |

**Tools**

| Crate | Owns |
|---|---|
| `aurorac` | the driver: `check`, `run`, `build`, `new`, and dependency resolution |
| `aurora-debug` | the native source-level debugger |
| `aurora-lsp` | the language server core |
| `aurora-fixtures` | dev-only: where the licensed pack art the importer suites read lives, and what happens when it is missing. It FAILS rather than skips without `AURORA_TEST_FBX_DIR`, because eight tests were passing without running |

That is all 27 crates: `ls crates/` and this table are the same set.

## Dependency direction

Dependencies point **down** this list, never up: `span` and `diag` at the bottom, then the front
end, then codegen, then the runtime and engine, with `aurorac` on top. `aurora-abi` sits beside
the front end and is depended on by both codegen and the runtime - that is the point of it, and
the reason a builtin cannot exist on one side only.

Each crate's `lib.rs` header states its own job, its place in this graph, and what it must never
do. That is the per-unit contract; there are no separate crate READMEs, because a rustdoc header
is the one place a reader is already looking.

## Invariants

| Invariant | Enforced by |
|---|---|
| Every builtin has exactly one definition of its name, signature and symbol | the `aurora-abi` table; its tests check arity, uniqueness, naming, and that every builtin is documented |
| A builtin that is documented must exist, and one that exists must be documented | `aurora-abi`'s `documentation_debt_only_shrinks` test, against `docs/04-stdlib-and-builtins.md` |
| Every command that compiles a program assembles the SAME program: the user's source, its dependencies and the prelude | `checked_program` / `read_program` + `aurora_std::with_std` in `aurorac`, for `check`, `run`, `build`, `native`, `debug`, `profile`, `jit`, `wgsl` and `gpu`; a call to a missing function used to pass `check` and fail `run`. `wgsl` and `gpu` now CHECK the whole program but still LOWER only the user's module, because `aurora_shader::lower_module` emits every struct it is handed and the prelude's are not WGSL - so a `@fragment` that calls a prelude function still emits a call it never lowered. AUDIT.md carries its status |
| A source file that `aurorac check` accepts is a file `aurorac run` and `aurorac build` compile | the backend has no third answer: a construct is implemented or it is a compile error. `..base`, field defaults, `break <expr>`, `unsafe { }`, `char`, aggregate `==`, `str` ordering and `defer` all used to check clean and then miscompile or refuse; `crates/aurora-codegen/tests/backend_agreement.rs` asserts the exact output of each, through BOTH backends |
| A build profile changes COST, never MEANING | `aurora_codegen::BuildOpts` + `profile_flags`, one table read by the JIT and the object path alike. `a_debug_build_computes_exactly_what_a_release_build_computes` runs the whole agreement table under both. THE ONE EXCEPTION, deliberate and named in `Profile::Debug`: signed `+`, `-`, `*` abort on overflow in Debug and wrap in Release. `is_debug()` and `debug_assert(cond)` are the surface handle, and `debug_assert` emits nothing at all in Release - not even the evaluation of its argument |
| The compiled backend and the tree-walking one compute the same thing | `crates/aurora-codegen/tests/backend_agreement.rs`. Every case asserts a CONCRETE expected string as well as agreement, because two backends that are wrong together pass an agreement-only test - which is how `i32`/`f32` width hides today. A snippet that fails to parse fails the test rather than being skipped |
| Client-side prediction runs the same function the game runs | `aurora_net::Step`: the caller supplies the compiled function, and `predict`/`reconcile`/`server_advance` return `Result` rather than mapping a failure to "leave the state unchanged". It used to run the program through the interpreter while the game ran machine code, so any construct the interpreter lacked made the client predict standing still, silently |
| A module may only use modules it declares in its manifest | the compiler: `E0330`, tested in `aurorac`'s CLI suite |
| A freed handle is refused rather than aliased to whatever took its slot | `aurora-slot`'s generation tag, tested at the pixels in `aurora-render3d` |
| A model file's GPU upload is shared between every handle that loads it, and released when the last one goes | `aurora-render3d`'s asset cache, tested by byte counts |
| Ownership governs plain state; a channel governs itself | `aurora-check`'s `owns`: posting to OR spending a mailbox is never `E0213`, because a mailbox is a channel rather than part of the owned row. An earlier attempt to make spending a foreign write refused `sim::take_impact`, which is the frame reading a `Once` the owning tick posted - correct code, refused because the rule had assumed a direction the language never declares |
| The test suite creates ONE GPU device, not one per test | `aurora-render3d`'s `shared_headless_device`. Five test files each had their own copy of a helper that built a fresh device per test, and Rust runs a binary's tests in parallel - so `anim_contract` asked the driver for twelve devices at once and `tonemap` asked for three per test and dropped them between calls. The suite died with SIGSEGV inside the driver, and the machine went down with it. Device creation is the operation drivers are least willing to have raced, which the crate already said in the note on `gpu_guard` - a lock the unit tests take and integration tests cannot reach. One device behind a `OnceLock`, handed out by reference. Counted: 15 in the lib tests, 12 in `anim_contract`, 5 in `joint_batch`, 6 in `ibl`, 3, 2, and up to 10 in `tonemap` - about fifty creations became one per test BINARY, six, and the GPU suites got about twice as fast |
| The frame the display receives is tonemapped and sRGB-ENCODED | `aurora-render3d`'s `resolve` pass, proven by `tests/tonemap.rs`. Textures decode to linear on sample and every light is summed in linear, but the swapchain is deliberately non-sRGB (the 2D blit path needs pass-through), so nothing encoded the result back and the whole image was dark with crushed shadows. The test compares against the ARITHMETIC, not against another render: mid-grey must come back 154, and 83 is what the missing encode looked like |
| There is ONE sky function, and the lighting is the sky it draws | `SKY_WGSL` in `aurora-render3d`'s `ibl`, included by both the skybox and the IBL bake. Two copies drift, and the drift reads as ambient light that does not match the background behind it |
| Diffuse irradiance is nine numbers, not a cube | `aurora-render3d`'s `ibl`: irradiance is low-frequency by construction, because the cosine kernel it is convolved with is itself low-pass, so nine L2 spherical-harmonic coefficients hold it. Measured against the brute-force hemisphere integral in this engine: 2.7% worst case with a hard sun disk. It replaced a 32^2 cube costing 0.44 ms with a projection costing 0.10 ms, and evaluating it is nine multiply-adds rather than a cube fetch |
| Ambient light is the environment CONVOLVED, never sampled raw | `aurora-render3d`'s `ibl`: a cosine-weighted irradiance cube for diffuse and a GGX-prefiltered chain for specular. Reading `sky_color(n)` directly put the sun disk (`pow(sun, 600) * 3`) into diffuse, so any surface facing the sun grew a bright dot no light had placed there, and reflections were mirror-sharp at every roughness |
| A GPU pass that writes nine texels runs on nine threads | `aurora-render3d`'s `ibl` splits the SH projection across `SH_ROWS` rows and reduces them, because writing it as one sum per coefficient left a discrete card running nine lanes out of thousands: measured at 16 ms, twenty times the cube bake it replaced. Correct, and idle. Output size IS thread count for a fragment pass |
| The baked environment is READ BACK and checked, not eyeballed | `aurora-render3d`'s `ibl` tests. A cube whose faces are transposed still renders, and still looks like plausible lighting - it simply lights from the wrong direction, which no look-at-the-frame test can catch. So the faces are pinned against the sky in known directions (a swap of `+Y`/`-Y` fails two of them), and a UNIFORM sky is required to integrate back to its own radiance across every face and every specular mip - the only check that can catch a normalisation off by pi, which renders a perfectly plausible scene at the wrong brightness |
| The gate is a PROGRAM, and it gates | `crates/aurora-gate`, run by the `cargo gate` alias. It was `cargo test` alone, because a cargo alias can only stand for one subcommand - so formatting, lints and the advisory database were requests in a doc rather than gates. The tree carried a clippy failure for days, two `unsafe` builtins missing the `# Safety` section this workspace promises, and a GPU test that raced the driver into a SIGSEGV, all of it green. The steps and the reason for each live in one `STEPS` list |
| A mailbox field buys no immunity from `E0213` | `aurora-check`'s `owns`: the exemption asks whether a body assigns a plain field, and a body that hands its binding to a `&mut C` helper assigns nothing - so it was excused while the write happened one call away. Measured: `Body { x }` refused it, `Body { x, push: Impulse }` did not, so adding any carrier switched ownership enforcement off for every write routed through a helper. `plain_writing_helpers` is the poster rule's `via` map, for plain writes |
| A carrier is a message with ONE reader | `aurora-check`'s `owns`: `E0411` refuses a second POSTER of a carrier that overwrites, `E0412` a second CONSUMER of any carrier. `take` empties the box, so whoever calls it second in a tick gets nothing and neither author can see the other. The consumer rule says nothing about WHO consumes, because nothing declares a mailbox's direction - poly-souls runs `Player.impact` from the tick to the frame - and exclusivity is the property that holds either way. A declared `@places(C)` may drain C's carriers: discarding what is queued is part of placing, and a placement that left it would apply a posted hurt on top of the full heal it just performed |
| A material arrives whole whatever format carried it | `aurora-asset`'s FBX importer reads every PBR channel ufbx unifies (metalness, roughness, emissive, normal) rather than zeroing them, and `pack_mr` folds FBX's two separate greyscale maps into the one roughness-in-G/metalness-in-B texture the shader samples, so glTF and FBX reach the renderer identically. An unauthored channel falls back rather than reading as zero: at zero the shader would render every such surface as a perfect mirror |
| A rig's rest pose is whatever its skin clusters say, not whatever pose its node transforms were exported in | `aurora-asset`'s FBX importer derives a joint's local from the parent and child bind matrices; `a_rig_whose_node_transforms_are_not_its_bind_pose_still_imports` |
| Skinning a mesh with its own rest pose reproduces that rest pose | the bind-pose self-test in `aurora-asset`'s `fbx_import` suite; this is what catches geometry, bind matrices and joint transforms disagreeing about units or space |
| A skinned model is measured through its bind matrices, never from raw vertices | `Model::bind_pose_bounds`. Skinned geometry stays in the source file's bind space, so `MeshData::bounds` on it would size a collider a hundred times too large for a centimetre export |
| There is one clip sampler, and it lives with the clip format | `Skeleton::sample` in `aurora-asset`; `aurora-render3d` delegates rather than keeping a copy that can drift |
| A `stage(FixedUpdate)` system advances by simulated time, never by frame count | `run_systems()` hands the fixed schedule to `aurora_run_fixed`, which runs it once per whole step owed; tested in `aurora-codegen`'s `fixed_stage` suite at one, four and a third of a step per frame |
| A stalled frame cannot wedge the simulation | `MAX_CATCHUP_STEPS` in `aurora-runtime`: at most 8 steps run and the rest of the debt is dropped, because chasing it makes the next frame longer still |
| Under owned movement a body has exactly one simulator | `aurora-runtime::netgame` skips the sim for a networked client, and skips the client's own prediction and reconciliation |
| A networked player IS a 64-bit join token, never a source address | `aurora-runtime::netgame` keys `SClient` on the token and lets its address follow it; a token the host has not admitted must carry a cookie the host can recompute for that address, so a slot costs a completed round trip. `tests/net_hostile_peer.rs` |
| A client accepts datagrams only from its host | `Session::join` calls `sock.connect`, so the kernel drops the rest before this process sees them, AND `on_client_packet` takes `from` and checks it - the filter that cannot be forgotten, and the rule that can be read |
| One datagram size, and every split point is derived from it | `MAX_DATAGRAM` in `netgame`; the receive buffer is one byte longer than legal so an oversize datagram is REFUSED rather than truncated, and world arrays, objects and fx share one chunked framing. Boundary tests at n and n+1 |
| An input is applied exactly once, and input rate is not movement rate | `InputQueue` dedupes on the sequence it last ENQUEUED (not the applied mark), and the drain spends a token bucket the real clock refills |
| What a weapon reaches is the HOST's, never the wire's | the weapon table behind `net_weapon`; a melee datagram carries a view time, an origin, a facing and a weapon id, and has no room for a reach |
| Every time in the netcode is SECONDS on one clock | `Session::tick`, stamped into every snapshot; `LagComp` records and rewinds on it, and its methods are named `_at_time` so a caller still thinking in ticks fails to compile. The same shot hits at 60 Hz and at 240 Hz |
| A netcode index is refused when negative, and a blob move is whole or refused | `ix`/`nid`/`cnt`/`u8arg` in `netgame` abort like `blob_fault` does; the `_into`/`_from` family resolves through the same `blob_span` every other blob access uses. `tests/net_index_and_blob.rs` |
| A function's frame size does not scale with the size of the aggregates it holds | `aurora-codegen`'s `alloc`: at or above `VSTACK_THRESHOLD` an aggregate comes from `aurora-runtime`'s per-thread value stack instead of a Cranelift stack slot |
| A value-stack allocation is made once per call SITE, never once per execution | `aurora-codegen` collects each request during lowering and emits it in the function's `preamble` block, which runs once per activation - so a site inside a loop yields one buffer reused across iterations, exactly as the frame slot it replaces did. Tested by `a_loop_does_not_grow_the_arena_with_its_trip_count` |
| Every value-stack frame is released on every return path | the single `epilogue` block every `return` jumps to, in `compile_body`, `compile_lambda` and `compile_system` - there is one exit, so there is one `vstack_leave` |
| A stack overflow faults cleanly instead of silently corrupting | `enable_probestack` (`STACK_PROBE_FLAGS`, applied to both the JIT and the AOT object) makes a large frame touch guard pages in order rather than jumping past them |
| An aggregate is a VALUE: `let`, `=`, a field, an element and a by-value parameter all COPY | `aurora-codegen`: `produces_fresh_storage` decides when a copy can be elided, and a parameter's copy is unconditional. Eleven tests in `tests/value_semantics.rs`, every one of which fails on the previous codegen |
| Only `&T`, `&mut T` and a method's `self` share storage, and both ends say so | the same tests; `is_reference_ty` is what exempts a parameter from the copy |
| An array type's LENGTH survives every pass that walks types | `tests/const_array_length.rs` runs the literal, const, arithmetic-const and repeat-count forms, and all of them one module deep. Three passes have dropped it, each silently |
| A socket places and orients; it does not resize | `without_scale` in `aurora-render3d`, which divides each basis column by its own length rather than decomposing through a quaternion - so a MIRRORED bone keeps its reflection. Six tests including `a_mirrored_bone_keeps_its_reflection` |

## Key flows

**Compiling** (`aurorac::cmd_run`)
`read_program` -> `collect_deps` -> `aurora_std::with_std` -> `aurora_parser::parse_str` ->
`aurora_check::check` -> `aurora_typeck::check_types` -> `undeclared_module_uses` ->
`aurora_codegen::build` -> run. (`build_object` for `aurorac build`.)

**A drawn frame** (a game's `r3d_*` calls)
`aurora-runtime`'s r3d builtins -> `aurora_window::imm_*` -> `aurora_render3d::Scene` ->
`Renderer3D` -> wgpu.

**A replicated frame** (`net_send_input` / `net_update`)
`Session::send_input` (runs the registered sim, or not, under owned movement) -> `encode_input` ->
the host's `on_server_packet` -> `Session::update` -> `broadcast` -> the client's
`on_client_packet` -> reconcile or adopt.

## Entry points

- `crates/aurorac/src/main.rs` - the driver. `check`, `run`, `build`, `new`.
- `crates/aurora-exe` - what a built program becomes.
- `crates/aurora-lsp`, `crates/aurora-debug` - the editor and debugger front ends.

## Where the other facts live

- **The language**: `docs/01-grammar-and-types.md`. **The netcode model**:
  `docs/02-netcode-replication.md`. **The roadmap**: `docs/03-implementation-roadmap.md`.
- **Every builtin**: `docs/04-stdlib-and-builtins.md`, and `crates/aurora-abi`, which is the table
  that document describes.
- **A crate's contract**: that crate's `lib.rs` header. There are deliberately no
  per-crate READMEs - the header is the one home for that fact, and a README
  beside it is a second copy that drifts.
- **The primitives to reuse, and the recipes with a right order** (adding a
  builtin, running the tests): `docs/PRIMITIVES.md`.
