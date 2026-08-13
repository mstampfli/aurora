//! Static checks that operate directly on the AST (no full type inference yet):
//!
//! 1. **Duplicate definitions** — two items sharing a name in one namespace.
//! 2. **Intra-query aliasing** — a single `query<...>` that borrows the same
//!    component both mutably and (mutably or immutably) again.
//! 3. **Escaping closures** — a closure that captures may not outlive the frame
//!    its captured environment lives on. That environment has the lifetime of the
//!    call that built it, so a returned or stored capturing closure reads a dead
//!    stack frame; measured returning `889140` for a captured `12345`.
//! 4. **ECS scheduler soundness** (grammar spec §6.2) — within a stage, two
//!    systems whose access sets conflict must be explicitly ordered, otherwise
//!    their parallel execution would race. This is the data-race-freedom
//!    theorem, enforced at compile time.
//! 5. **Escaping slices and references** — a `[T]` slice is a borrow of somebody
//!    else's array, so it may not be stored where the array cannot follow it, nor
//!    returned out of the frame that owns its bytes (`slices`). And `&T`/`&mut T`
//!    outside a parameter or `self` is refused outright, because there the
//!    machine silently copies while the signature says it shares (`refs`).
//! 6. **Which clock a function runs on** (`clocks`) — a system declares its
//!    clock with its stage and a plain `fn` inherits nothing, so the same
//!    helper can be reached from a fixed system AND from a frame. One that
//!    touches the world off both is refused, because a frame happens zero, one
//!    or several times per tick and the call then means different things.
//!    `@tick`/`@frame` declare a clock and are checked against the call graph;
//!    `@anyclock` is the opt-out for genuinely idempotent ones.
//! 7. **One writer per component** (`owns`) — `owns(C)` on a system declares it
//!    the only writer of `C`, and anything else that writes it is refused.
//!    Â§6.2 proves two writers do not RACE; this says there are not two. It is
//!    what makes "a frame may not write what the simulation owns" a declaration
//!    rather than an idempotence judgement nothing can decide.
//! 8. **`@extern` re-declaring a runtime function** — the JIT is handed every
//!    builtin's symbol, so a bodiless `@extern("aurora_load_settings") fn
//!    poke(addr: i64, n: i64)` re-typed an integer as the pointer the runtime
//!    writes through: an arbitrary write from source with no `unsafe` and no
//!    pointer type in it (`externs`).
//!
//! These are the checks that don't require resolving expression types, so they
//! land before the full type checker. `query` access sets drive (2) and (3).
//!
//! **Place in the graph.** Sits on `ast` and `parser`; runs before `typeck`.
//!
//! **Never.** Never needs inference. Anything that needs a type belongs in `aurora-typeck`.

/// Public because `aurorac clocks` renders the same [`clocks::Report`] the
/// diagnostics are emitted from. A tool that recomputed its own would be free to
/// disagree with the compiler about what is refused, and it is the thing people
/// consult first when they get an E0330.
pub mod clocks;
mod corequire;
mod ecs;
mod escape;
mod externs;
mod moves;
mod onenter;
mod layers;
mod owns;
mod partition;
mod refs;
mod regions;
mod resolve;
mod slices;
mod symbols;
mod walk;

use aurora_ast::Module;
use aurora_diag::Diagnostic;

/// Run all AST-level checks and return the diagnostics found.
pub fn check(module: &Module) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    symbols::check_duplicates(module, &mut diags);
    resolve::resolve(module, &mut diags);
    ecs::check_queries_and_schedule(module, &mut diags);
    clocks::check_clocks(module, &mut diags);
    owns::check_owners(module, &mut diags);
    layers::check_layers(module, &mut diags);
    partition::check_partition(module, &mut diags);
    corequire::check_corequire(module, &mut diags);
    onenter::check_on_enter(module, &mut diags);
    moves::check_moves(module, &mut diags);
    regions::check_regions(module, &mut diags);
    escape::check_escapes(module, &mut diags);
    slices::check_slices(module, &mut diags);
    refs::check_reference_positions(module, &mut diags);
    externs::check_externs(module, &mut diags);
    diags
}
