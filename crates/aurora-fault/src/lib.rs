//! Assert what a runtime ABORT does, from a test that would otherwise die with it.
//!
//! The runtime has exactly one way to fail: `fatal()` writes a sentence to
//! stderr and calls `exit(101)`. That is deliberate - a `panic!` cannot cross
//! `extern "C"` and aborts with no message at all (AUDIT item 10) - but it means
//! a `#[test]` cannot call the aborting thing, because the abort takes the whole
//! test binary with it.
//!
//! So every abort path in this repo was "proved" the same way: by checking that
//! a LEGAL input did not abort. That is the silent-skip shape this codebase has
//! already paid for twice - a check that passes by not looking. A diagnostic
//! nothing asserts is a diagnostic that can be deleted, reworded into
//! meaninglessness, or turned off by an early `return` with a green suite.
//!
//! # And the scratch paths, because they follow from that
//!
//! Re-executing the binary means a case runs in ANOTHER PROCESS, and the parent
//! tests that spawn those children are run in PARALLEL by libtest. A test that
//! writes a file and reads it back therefore needs a path no sibling process
//! shares, which is what [`scratch`] and [`scratch_file`] are for.
//!
//! They live here rather than in each test file because that is exactly how the
//! bug arrived: `ecs_iteration` put `process::id()` in its own copy of the
//! helper and `image_measure` did not, so several fault children wrote one
//! `black.png` and opened it. It went red twice in a day under the full suite
//! and passed every time it was run alone - which is a diagnosis, not noise.
//!
//! # How it works
//!
//! [`run`] re-executes the CURRENT test binary, filtered to one `#[test]`, with
//! the case name in the environment. That test calls [`dispatch`], which
//! recognises the name and runs the body that is supposed to abort. The parent
//! then reads the child's exit code and its stderr.
//!
//! ```ignore
//! // The check. Runs in this process; the abort happens in another.
//! #[test]
//! fn a_freed_handle_aborts_rather_than_answering_minus_one() {
//!     aurora_fault::run("faults", "width_of_freed_image")
//!         .aborted_with("names no image");
//! }
//!
//! // The child side. One entry per test binary.
//! #[test]
//! fn faults() {
//!     aurora_fault::dispatch(&[
//!         ("width_of_freed_image", || { let i = open(); free(i); width(i); }),
//!     ]);
//! }
//! ```
//!
//! # Why this cannot pass by not looking
//!
//! Three ways a dispatcher-style harness could go quiet, and what stops each:
//!
//! * the child never runs the body (wrong name, env not passed) - the child
//!   PRINTS a marker before the body and [`Outcome::aborted_with`] requires it,
//!   so a dispatcher that matched nothing fails the parent's assertion;
//! * the body runs and does NOT abort - [`dispatch`] exits 0 in that case, and
//!   the parent requires 101;
//! * the child dies for an unrelated reason - a Rust `panic!` in a test also
//!   leaves libtest with exit code 101, so the code alone is not enough.
//!   [`Outcome::aborted_with`] therefore also requires the runtime's own
//!   `panic: ` prefix AND a caller-supplied fragment of the diagnostic, which a
//!   Rust panic message does not carry.
//!
//! **Place in the graph.** Depends on nothing, and nothing depends on it outside
//! `[dev-dependencies]`. It is test scaffolding, like `aurora-fixtures`.
//!
//! **Never.** Never links into a shipped binary, and never knows what a fault
//! MEANS - it runs a case and reports how the process died.

use std::io::Write;
use std::process::Command;

/// Names the case a child process must run. Absent in a normal test run, which
/// is what makes [`dispatch`] a no-op there.
const ENV: &str = "AURORA_FAULT_CASE";

/// Printed by the child immediately before the body runs, so the parent can tell
/// "the case ran and aborted" apart from "the dispatcher never matched and the
/// process exited on its own".
const RUNNING: &str = "aurora-fault: running case ";

/// How a child process ended.
pub struct Outcome {
    case: String,
    child_test: String,
    /// The child's exit code, or `None` if a signal killed it (a SIGSEGV or the
    /// SIGABRT of a `panic!` crossing `extern "C"` - both of which are failures
    /// this harness exists to tell apart from a clean `fatal()`).
    pub code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
}

impl Outcome {
    /// Panics unless the child actually reached the body. Every assertion below
    /// starts here, so none of them can be satisfied by a case that never ran.
    fn assert_ran(&self) {
        let marker = format!("{RUNNING}{}", self.case);
        assert!(
            self.stdout.contains(&marker),
            "the child never ran case {:?}: `{}` did not print the marker.\n\
             Is {:?} calling aurora_fault::dispatch with that name?\n\
             --- child stdout ---\n{}\n--- child stderr ---\n{}",
            self.case,
            self.child_test,
            self.child_test,
            self.stdout,
            self.stderr,
        );
    }

    /// Assert the child died through the runtime's `fatal()` - exit 101 with a
    /// diagnostic on stderr containing `needle`.
    ///
    /// `needle` is not decoration. Exit 101 is also what libtest returns for an
    /// ordinary failed test, so the code alone would let an unrelated panic pass
    /// as the fault under test.
    pub fn aborted_with(&self, needle: &str) -> &Outcome {
        self.assert_ran();
        assert_eq!(
            self.code,
            Some(101),
            "case {:?} should have aborted through fatal() (exit 101), got {:?}.\n\
             --- child stderr ---\n{}",
            self.case,
            self.code,
            self.stderr,
        );
        assert!(
            self.stderr.contains("panic: "),
            "case {:?} exited 101 without the runtime's `panic: ` prefix, so it \
             died some other way (a Rust panic in the test, most likely).\n\
             --- child stderr ---\n{}",
            self.case,
            self.stderr,
        );
        assert!(
            self.stderr.contains(needle),
            "case {:?} aborted, but its diagnostic does not mention {needle:?}.\n\
             --- child stderr ---\n{}",
            self.case,
            self.stderr,
        );
        self
    }

    /// Assert the child ran the body and returned from it without aborting.
    ///
    /// The CONTROL for [`Outcome::aborted_with`]: a harness that reported every
    /// case as an abort would be useless, and this is what shows it does not.
    pub fn returned_normally(&self) -> &Outcome {
        self.assert_ran();
        assert_eq!(
            self.code,
            Some(0),
            "case {:?} should have returned without aborting, got {:?}.\n\
             --- child stderr ---\n{}",
            self.case,
            self.code,
            self.stderr,
        );
        self
    }
}

/// A scratch directory for one test, UNIQUE TO THIS PROCESS.
///
/// It lives here because a fault case runs in a CHILD PROCESS, and the parent
/// tests that spawn those children are run in PARALLEL by libtest. A fixed path
/// under the system temp dir is therefore shared by several processes at once,
/// and a test that writes a file and then reads it back will occasionally read
/// somebody else's half-written one.
///
/// That is not hypothetical. `image_measure` used
/// `temp_dir()/aurora-image-faults` with no process id: each fault child wrote
/// `black.png` and immediately opened it, `image_open` intermittently answered
/// -1, and the case reported "did not run as written". It went red twice in one
/// day under the full suite and passed every time it was run on its own, which
/// is the signature of exactly this.
///
/// `ecs_iteration` had already put `process::id()` in ITS copy of this helper.
/// One caller finding the bug and fixing only its own copy is the defect this
/// engine keeps paying for, so the helper is here now and there is one of it.
pub fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("aurora-{name}-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// A scratch FILE path for one test, unique to this process.
///
/// The same convention as [`scratch`] for tests that want one file rather than a
/// directory. It exists so the process id is written down ONCE: `ecs_iteration`
/// had it and `image_measure` did not, and the one without it went red twice in
/// a day under the full suite.
pub fn scratch_file(name: &str, ext: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("aurora-{name}-{}.{ext}", std::process::id()))
}

/// Run `case` in a fresh process and report how it ended.
///
/// `child_test` is the name of the `#[test]` in THIS binary that calls
/// [`dispatch`]. The child runs that test and nothing else.
pub fn run(child_test: &str, case: &str) -> Outcome {
    let exe = std::env::current_exe().expect("a test binary knows its own path");
    let out = Command::new(&exe)
        // `--nocapture` is required, not cosmetic: libtest buffers a test's
        // output and prints it when the test ENDS, and this one never ends - it
        // exits mid-test. Captured, the diagnostic would be lost and every
        // assertion about its wording would be unprovable.
        .args([child_test, "--exact", "--nocapture", "--test-threads=1"])
        .env(ENV, case)
        .output()
        .unwrap_or_else(|e| panic!("could not re-run {} : {e}", exe.display()));
    Outcome {
        case: case.to_string(),
        child_test: child_test.to_string(),
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

/// Child side: which case this process was launched for, or `None` in a normal
/// test run.
///
/// The low-level form, for a dispatcher whose bodies are not plain `fn` pointers
/// - one that has to build a program from a scratch directory, say. Use it with
/// [`running`] and [`ran_without_aborting`]; [`dispatch`] is those three
/// together and is what most dispatchers want.
pub fn selected() -> Option<String> {
    std::env::var(ENV).ok()
}

/// Child side: announce that `case` is about to run.
///
/// Must be called BEFORE the body. The parent requires this marker, so a
/// dispatcher that matched nothing - or fell out before reaching the body -
/// fails the parent's assertion instead of exiting 0 and looking like a case
/// that simply did not abort.
pub fn running(case: &str) {
    println!("{RUNNING}{case}");
    // The abort will not unwind, so nothing later flushes this for us.
    let _ = std::io::stdout().flush();
}

/// Child side: the body returned instead of aborting. Exits 0, and never returns.
///
/// Saying so as a CLEAN exit is what turns "the fault no longer fires" into a red
/// test rather than a green one: the parent requires 101 from an abort case, and
/// gets 0.
pub fn ran_without_aborting() -> ! {
    let _ = std::io::stdout().flush();
    std::process::exit(0);
}

/// Child side: run the case this process was launched for, and never return.
///
/// A no-op in a normal test run, where nothing set the environment variable -
/// so the dispatcher test itself passes trivially, and the real assertions live
/// in the parent tests that call [`run`].
///
/// A case name with no body here is a hard failure rather than a quiet pass: a
/// renamed case must break loudly, not silently stop testing anything.
pub fn dispatch(cases: &[(&str, fn())]) {
    let Some(want) = selected() else {
        return;
    };
    let Some((_, body)) = cases.iter().find(|(name, _)| *name == want) else {
        panic!(
            "aurora-fault: no case named {want:?} in this binary; it has {:?}",
            cases.iter().map(|(n, _)| *n).collect::<Vec<_>>()
        );
    };
    running(&want);
    body();
    ran_without_aborting()
}
