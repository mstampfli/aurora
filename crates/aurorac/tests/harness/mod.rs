//! The one place a test drives a REAL `aurorac`.
//!
//! Both driver suites in this directory run the shipped binary over a throwaway
//! program on disk, because that is the only way to test what a user actually
//! invokes: `check`, `run` and `build` assemble the program (source +
//! dependencies + prelude) inside `aurorac`, so a test that called the library
//! crates directly would be testing a different program from the one that ships.
//!
//! It lives here rather than in one of the suites because there are two of them
//! and there must not be two harnesses. `cli.rs` tests the driver's own failure
//! modes; `stdlib_behaviour.rs` tests the prelude by running it.
//!
//! A shared test module is compiled INTO EACH test binary separately, so a
//! function only one suite calls is genuinely dead code in the other one. The
//! allow below is for that and only that - it is not cover for a helper nobody
//! calls at all, which the suites would stop referencing and nothing would
//! notice.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

/// Serializes the tests that run a REAL `aurorac build`.
///
/// `build` stages its object at `target/aurora-build/<stem>.obj` and links it by
/// `cargo build -p aurora-exe`, whose output is the single
/// `target/release/aurora-exe`. Both are shared, and both of these programs are
/// called `main.aur`, so two builds at once overwrite each other's object and
/// each other's binary: one test then runs the other test's program. That is a
/// limitation of the driver, not of these tests - it would bite two developers
/// building in one checkout too - so until `build` stages per-invocation
/// artifacts, the suite takes them one at a time.
pub fn build_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

/// Write a throwaway multi-file program to its own temp directory and return the
/// path of its entry file. `files[0]` is the entry.
pub fn program(tag: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("aurora_cli_{}_{tag}", std::process::id()));
    // Fresh every run, so a stale file cannot mask a failure.
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    for (name, src) in files {
        std::fs::write(dir.join(name), src).expect("write module file");
    }
    dir.join(files[0].0)
}

/// Run `aurorac <cmd> <entry>`. Headless, so nothing can try to open a window.
pub fn aurorac(cmd: &str, entry: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_aurorac"))
        .args([cmd, entry.to_str().unwrap()])
        .env("AURORA_HEADLESS", "1")
        .output()
        .expect("run aurorac")
}

/// Run `aurorac <cmd> <entry>` from INSIDE the program's own directory.
///
/// Manifest dependencies are resolved relative to the working directory, so a test about them
/// has to stand where the manifest is.
pub fn aurorac_in(cmd: &str, dir: &Path, entry: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_aurorac"))
        .args([cmd, entry])
        .current_dir(dir)
        .env("AURORA_HEADLESS", "1")
        .output()
        .expect("run aurorac")
}

/// What a bounded run did.
pub enum Ran {
    /// It finished on its own, with this status/stdout/stderr.
    Finished(Output),
    /// It was still going after the budget and had to be killed.
    TimedOut,
}

/// Run `aurorac <cmd> <entry>`, killing it after `budget`.
///
/// A test whose subject is NON-TERMINATION has to be able to say "it did not
/// terminate" without hanging the suite: `angle_delta` folded by subtracting tau
/// in a loop, and past 2^55 that subtraction is a no-op in f64, so the loop ran
/// forever. `Output::output()` would wait for it forever too.
///
/// Output goes to files rather than pipes, so a program that outruns the pipe
/// buffer cannot deadlock against a parent that is polling instead of reading.
pub fn aurorac_bounded(cmd: &str, entry: &Path, budget: Duration) -> Ran {
    let dir = entry.parent().expect("entry has a directory");
    let out_path = dir.join("stdout.txt");
    let err_path = dir.join("stderr.txt");
    let out = std::fs::File::create(&out_path).expect("create stdout file");
    let err = std::fs::File::create(&err_path).expect("create stderr file");

    let mut child = Command::new(env!("CARGO_BIN_EXE_aurorac"))
        .args([cmd, entry.to_str().unwrap()])
        .env("AURORA_HEADLESS", "1")
        .stdout(Stdio::from(out))
        .stderr(Stdio::from(err))
        .spawn()
        .expect("spawn aurorac");

    let start = Instant::now();
    loop {
        match child.try_wait().expect("poll aurorac") {
            Some(status) => {
                return Ran::Finished(Output {
                    status,
                    stdout: std::fs::read(&out_path).unwrap_or_default(),
                    stderr: std::fs::read(&err_path).unwrap_or_default(),
                });
            }
            None => {
                if start.elapsed() >= budget {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Ran::TimedOut;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
}
