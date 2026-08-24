//! `cargo gate` - the ONE definition of what "the suite passes" means.
//!
//! # Why this is a program and not an alias
//!
//! It used to be an alias: `gate = ["test", "--workspace", "--profile",
//! "release-test"]`. A cargo alias can only stand for ONE subcommand, so the
//! gate could only ever be `cargo test` - and formatting, lints and the advisory
//! database were left to whoever remembered them.
//!
//! Nothing remembered them. Measured on this tree, all at once:
//!
//! - `clippy -D warnings` failed on `aurora-check` for a dead constant, and the
//!   gate had been reporting green over it for days;
//! - two `unsafe` builtins were missing the `# Safety` section the crate
//!   promises, likewise green;
//! - and a test that created a GPU device per test raced the driver, SIGSEGV'd,
//!   and took the machine down - after passing the gate twice, because a gate
//!   that only runs `cargo test` cannot see a lint and cannot see a segfault it
//!   got lucky on.
//!
//! A doc line saying "also run fmt and clippy before pushing" is not a gate. It
//! is a request. So the gate became code: one list, in the workspace, compiled
//! and run by the same command everyone already types.
//!
//! # Order
//!
//! Cheapest first, so the answer arrives as early as it can be known. A
//! formatting failure is a second of work and needs no compilation; a lint needs
//! a check build; the advisory scan needs only the lockfile; the suite needs the
//! whole tree built for tests. Running them the other way round means waiting
//! for a full test build to be told about a stray space.
//!
//! # Arguments
//!
//! Whatever follows `cargo gate` is forwarded to the steps that can use it, so
//! `cargo gate -j 4` still means what it always did. `-j` is deliberately not
//! baked in: how many jobs a machine can afford is a fact about the machine and
//! belongs with the caller that knows it.

use std::process::{Command, ExitCode};

/// One step of the gate: a name for the report, and the cargo command it is.
struct Step {
    name: &'static str,
    why: &'static str,
    args: &'static [&'static str],
    /// Does this step understand `-j` and friends?
    forwards_args: bool,
}

const STEPS: &[Step] = &[
    Step {
        name: "fmt",
        why: "formatting is settled by rustfmt, not by review",
        args: &["fmt", "--all", "--", "--check"],
        forwards_args: false,
    },
    Step {
        name: "clippy",
        why: "a warning is a defect that has not happened yet",
        args: &[
            "clippy",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ],
        forwards_args: false,
    },
    Step {
        name: "audit",
        why: "a dependency with a published advisory is not a dependency we ship",
        args: &["audit"],
        forwards_args: false,
    },
    Step {
        name: "test",
        why: "the suite, on the profile the whole workspace agrees to run",
        args: &["test", "--workspace", "--profile", "release-test"],
        forwards_args: true,
    },
];

fn main() -> ExitCode {
    let forward: Vec<String> = std::env::args().skip(1).collect();

    for step in STEPS {
        println!("\n=== gate: {} ({}) ===", step.name, step.why);

        let mut cmd = Command::new(cargo());
        // Args that carry `--` have to keep the forwarded ones on the near side
        // of it, or `-j 4` arrives as a rustc flag rather than a cargo one.
        match step.args.iter().position(|a| *a == "--") {
            Some(sep) if step.forwards_args => {
                cmd.args(&step.args[..sep]);
                cmd.args(&forward);
                cmd.args(&step.args[sep..]);
            }
            _ => {
                cmd.args(step.args);
                if step.forwards_args {
                    cmd.args(&forward);
                }
            }
        }

        let status = match cmd.status() {
            Ok(s) => s,
            Err(e) => {
                eprintln!("\nGATE FAILED: could not run `cargo {}`: {e}", step.name);
                return ExitCode::FAILURE;
            }
        };
        if !status.success() {
            // Named, because "the gate failed" sends the reader to the whole
            // tree while "the gate failed at clippy" sends them to one command
            // they can run by hand.
            eprintln!("\nGATE FAILED at `{}`. Nothing after it ran.", step.name);
            return ExitCode::FAILURE;
        }
    }

    println!("\n=== gate: all {} steps passed ===", STEPS.len());
    ExitCode::SUCCESS
}

/// The cargo that invoked us, so the gate uses the same toolchain as the caller
/// rather than whatever a bare `cargo` on PATH resolves to. This tree has
/// already been bitten by that: a distro cargo ahead of the rustup shim reports
/// an MSRV error that has nothing to do with the lockfile.
fn cargo() -> String {
    std::env::var("CARGO").unwrap_or_else(|_| "cargo".into())
}
