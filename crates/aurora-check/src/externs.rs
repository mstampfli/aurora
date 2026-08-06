//! `@extern` may not re-declare a runtime host function.
//!
//! # The hole
//!
//! The JIT is handed the address of every builtin in the ABI table
//! (`aurora-codegen`'s `register_host_symbols`), and `@extern("name")` binds a
//! bodiless Aurora `fn` to a bare symbol with a signature of the declaration's
//! own choosing. Nothing reconciled the two, so:
//!
//! ```text
//! @extern("aurora_load_settings") fn poke(addr: i64, n: i64) -> i64
//! fn main() { poke(4096, 4) }
//! ```
//!
//! typechecked, compiled, and wrote four `f64`s to address 4096. SIGSEGV, exit
//! 139, core dumped - an arbitrary WRITE, from source containing no `unsafe`,
//! no pointer type and no `#`-region. The runtime's own symbols are the only
//! memory-unsafe thing `@extern` can reach under `aurorac run` (the curated
//! libc set beside them is scalar math), and every one of them takes its
//! pointers from codegen, which is what made them sound. A declaration that
//! re-types an `i64` as one of those pointers defeats the handle checks of
//! AUDIT items 4, 5 and 8 at once, and it is why item 8's closing claim -
//! "there are now no raw pointers in the surface language" - was false.
//!
//! # The rule
//!
//! A symbol the builtin table owns is refused by name, and the diagnostic says
//! which builtin owns it, because the fix is nearly always "call the builtin".
//! `linkonly` rows are the deliberate exception: they exist so that an
//! `@extern` declaration CAN bind them, and [`aurora_abi::builtin_owning_symbol`]
//! excludes them at the source rather than here, so there is one list and it is
//! the table.
//!
//! This is a check rather than a codegen refusal so that `aurorac check`,
//! `aurorac run` and `aurorac build` agree about the same program, which
//! `ARCHITECTURE.md` states as an invariant. Codegen refuses it too - a
//! backstop for the paths that call `aurora_codegen::build` directly - and both
//! ask the same table.

use aurora_ast::{Attr, AttrArg, ExprKind, ItemKind, Module};
use aurora_diag::Diagnostic;

/// Refuse every `@extern` declaration that binds a symbol the ABI table owns.
pub fn check_externs(module: &Module, diags: &mut Vec<Diagnostic>) {
    for item in &module.items {
        let ItemKind::Fn(f) = &item.kind else {
            continue;
        };
        if f.body.is_some() || !item.attrs.iter().any(|a| a.name.name == "extern") {
            continue;
        }
        let sym = extern_symbol(&item.attrs, &f.name.name);
        let Some(owner) = aurora_abi::builtin_owning_symbol(&sym) else {
            continue;
        };
        diags.push(
            Diagnostic::error(format!(
                "`@extern` may not bind `{sym}`: it is the runtime function behind the \
                 builtin `{}`",
                owner.name
            ))
            .with_code("E0370")
            .primary(f.name.span, "this declaration re-types a runtime function")
            .note(format!("call `{}(..)` instead", owner.name))
            .note(
                "an `@extern` declaration chooses its own signature for the symbol it binds, \
                 so binding a runtime function turns an `i64` into a pointer the runtime then \
                 reads or writes through - with no `unsafe` and no pointer type anywhere in \
                 the program",
            ),
        );
    }
}

/// The C symbol an `@extern` function binds to: the string in
/// `@extern("symbol")` if given, else the function's own name.
///
/// Deliberately the same rule as `aurora_codegen::extern_symbol`; if they ever
/// disagree the check would guard a different symbol from the one that gets
/// bound, which is a check that passes by looking at the wrong thing.
fn extern_symbol(attrs: &[Attr], fn_name: &str) -> String {
    for a in attrs {
        if a.name.name == "extern" {
            if let Some(AttrArg::Positional(e)) = a.args.first() {
                if let ExprKind::Str(s) = &e.kind {
                    return s.clone();
                }
            }
        }
    }
    fn_name.to_string()
}
