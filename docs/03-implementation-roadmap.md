# Aurora — Implementation Roadmap

> Decision (2026-06-14): build a **real, production-grade self-hosting toolchain**,
> written in **Rust**, **frontend-first**. Goal is a language you can actually ship
> games in (native codegen + GPU + netcode runtime), not a toy.

This doc is the build PLAN and the principles behind it. It is deliberately not a
status page:

- **What exists, and where**: `ARCHITECTURE.md` — the codemap, the pipeline, the
  dependency direction, and the invariants with what enforces each.
- **What the language is**: `docs/01-grammar-and-types.md`, which marks every
  surface that is specified but NOT IMPLEMENTED at the point it is written.
- **What is broken, and how far each fix has got**: `AUDIT.md`, whose status table
  is authoritative when it disagrees with anything else.

A progress log lived here once. It went stale silently — it named five crates that
never existed (`aurora-hir`, `aurora-resolve`, `aurora-driver`, `aurora-mir`,
`aurora-codegen-cranelift`), reported eleven crates when there were 27, and its
"Next action" asked for Cranelift codegen and a wgpu renderer that had both
shipped. Two documents that must agree to be correct are one document that has not
been written yet, so status now has exactly one home and this is not it.

---

## Guiding principles

- **Frontend before backend.** A fully type/region/borrow-checked IR is the
  contract every later phase consumes. We don't write codegen until `.aur` files
  pass/fail correctly.
- **Each crate testable in isolation.** Snapshot tests at every phase boundary
  (token stream, AST, resolved IR, typed IR, diagnostics).
- **Diagnostics are a first-class output, not an afterthought.** Elm/Rust-quality
  errors from day one — they're what makes the language "easy to use" and what we
  rely on while dogfooding.
- **Self-hosting is the long-term goal**, but v0 is in Rust; we revisit bootstrap
  only after the native backend is stable.

---

## The phases, and what each was for

**Phase A — Frontend.** `aurorac check foo.aur` validates a program against spec
01 and emits precise diagnostics, with no execution: lexer, recursive-descent
items plus a Pratt expression parser, name resolution, bidirectional type
inference, and the static checks — region escape, move/ownership, and the ECS
scheduler's data-race-freedom theorem (spec §6.2), which is what makes
`run_systems()` sound.

**Phase B — Runtime and semantics.** The ECS world and its parallel scheduler
consuming Phase A's access sets, the region allocators (`#frame`/`#level`/`#perm`
bump arenas), and a tree-walking interpreter over the typed IR. The interpreter
survives as `aurora-interp`, used by tooling; it is NOT what `aurorac run` uses.

**Phase C — Backends and the engine.** Cranelift native codegen (JIT for `run`,
AOT objects for `build`), Aurora shader functions lowered to WGSL and executed on
real hardware, the wgpu 3D renderer, and the netcode: reliable UDP, delta
snapshots, interpolation, prediction and reconciliation, lag compensation and
interest management.

All three shipped. `ARCHITECTURE.md`'s pipeline section is the current shape, and
it is generated from the code rather than remembered.

---

## What is still on the road

- **An LLVM backend.** Codegen is Cranelift only (JIT + AOT, `opt_level=speed` for
  builds). Runtime speed is good, not maximal, and there is no autovectorization.
- **The declarative replication surface** of `docs/02-netcode-replication.md`
  (`@replicated`, `@interp`, `@predict`, `@rpc`). None of it is implemented; the
  netcode that ships is the `net_*` builtin family in
  `docs/04-stdlib-and-builtins.md`, and `examples/netcode.aur` is the smallest
  complete program over it.
- **The unimplemented language surface** marked in `docs/01-grammar-and-types.md`:
  `~T` ownership at runtime, `rc<T>`/`weak<T>`, `defer`, swizzles, `Option`
  constructors, `Handle<T>` as a producible value, dynamic arrays, and `x |> f(a)`
  with extra arguments.
- **Editor-integrated debugger UI** and a **central package registry** (path and
  git dependencies do work today).
- **Battle-testing.** This is a capable foundation, not yet a shipped-game-proven
  production engine.

## Exit criteria that are now tests

Phase A's exit criterion was "the worked examples in spec 01 §9 and spec 02 §11
type-, region- and borrow-check correctly". That criterion was met against a
language those two examples described and Aurora is not: both used `App`,
`Transform`, `Handle<Mesh>`, `Time`, `@replicated` and `@rpc`, none of which exist.
They were carried in `examples/` for a long time without checking clean, while
this file recorded them as passing.

Both are now written in the Aurora that exists — `examples/spinner.aur` and
`examples/netcode.aur` — and `aurora-codegen`'s `examples_lower` suite puts every
file in `examples/` through `aurorac check`, carrying the list of the ones that do
not pass yet and refusing to let it grow. A criterion nothing runs is a criterion
nobody meets.
