//! How Aurora renders a number, for every backend that renders one.
//!
//! **The defect this exists for.** The float display rule - a finite whole
//! value prints with a trailing `.0`, so a float reads as a float and not an
//! int - was written twice: `fmt_f64` in `aurora-runtime`, feeding
//! `aurora_print_f64` and the `str()` conversion, and again inside
//! `impl Display for Value` in `aurora-interp`. The interpreter's copy carried
//! the comment "Match the native backend's float formatting", which by this
//! repo's own rule is the admission that nothing made it match. Only the
//! runtime copy had tests, so a change to the rule landed on one side and the
//! other went on printing the old thing - measured: with the runtime's `.0`
//! removed, its own test failed with `left: "7", right: "7.0"` while the
//! interpreter's float tests stayed green.
//!
//! **Why a crate and not a function somewhere.** Neither side can call the
//! other. `aurora-runtime` depends on `aurora-net`, which depends on
//! `aurora-interp`, so a call from the interpreter into the runtime closes a
//! cycle Cargo refuses - through `[dependencies]`, not `[dev-dependencies]`,
//! which is the distinction that decides it. `aurora-abi`'s charter forbids
//! implementations. The only crate both already share is `aurora-gfx`, and how
//! a NUMBER is rendered is not a rasterizer fact. So the home had to be made.
//!
//! **Place in the graph.** A leaf: depends on nothing, so anything may sit on
//! it without pulling a subtree along.
//!
//! **Never.** Never grows a dependency, and never accumulates formatting that
//! is not shared by at least two callers - a crate that collects every
//! `format!` in the workspace is a junk drawer, not a source of truth.
//!
//! **Not everything shaped like this belongs here.** Two other places test a
//! float for whole-ness and they answer DIFFERENT questions, so they stay where
//! they are: `aurora-runtime`'s `num_value` deliberately serialises a whole
//! float as an INTEGER so counters and ids round-trip through JSON exactly, and
//! `aurora-shader`'s `fmt_float` emits `{x:.1}` because a WGSL float literal
//! needs a decimal point. Folding either in would break JSON round-tripping or
//! shader codegen. Two instruments for two questions is not duplication.

/// Aurora's display form for a float.
///
/// A finite whole value keeps a trailing `.0` so it reads as a float; anything
/// else - fractional, infinite, or NaN - takes Rust's own rendering.
pub fn f64_display(x: f64) -> String {
    if x.is_finite() && x == x.trunc() {
        format!("{x}.0")
    } else {
        format!("{x}")
    }
}

#[cfg(test)]
mod tests {
    use super::f64_display;

    #[test]
    fn a_whole_value_keeps_its_decimal() {
        assert_eq!(f64_display(7.0), "7.0");
        assert_eq!(f64_display(0.0), "0.0");
        assert_eq!(f64_display(-4.0), "-4.0");
    }

    #[test]
    fn a_fractional_value_is_left_alone() {
        assert_eq!(f64_display(2.5), "2.5");
        assert_eq!(f64_display(-0.125), "-0.125");
    }

    /// The branch the `is_finite()` guard exists for, which NEITHER copy of
    /// this rule tested before it had one home.
    ///
    /// Without the guard, `x == x.trunc()` is true for both infinities - they
    /// truncate to themselves - so they would have been printed `inf.0`.
    #[test]
    fn the_non_finite_values_are_not_whole_numbers() {
        assert_eq!(f64_display(f64::INFINITY), "inf");
        assert_eq!(f64_display(f64::NEG_INFINITY), "-inf");
        assert_eq!(f64_display(f64::NAN), "NaN");
    }
}
