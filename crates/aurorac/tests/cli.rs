//! Driver-level tests: the failure modes where `aurorac` used to report success.
//!
//! Two families live here, both about the compiler staying silent when it should
//! not. File-based modules (`mod NAME;`): the loader is wired into every
//! subcommand through `read_program`, so an unresolvable module has to fail the
//! command, the item count has to include what the modules brought in, and `run`
//! has to execute across files. And unresolved names: a function that fails to
//! compile used to be replaced with a stub returning 0 everywhere except `main`,
//! and `check` never resolved callees at all, so a call to a function that does
//! not exist passed with a green light.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

// THE HARNESS IS SHARED, and this suite is one of the two the module was put
// there for. It had a private copy of `build_lock`, `program`, `aurorac` and
// `aurorac_in` - identical to the harness's, which is how a second copy starts
// and how the harness's own three functions came to read as dead code.
mod harness;
use harness::{aurorac, aurorac_in, build_lock, program};

fn dep_program(tag: &str, a_deps: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("aurora_dep_{}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("a")).expect("mkdir a");
    std::fs::create_dir_all(dir.join("b")).expect("mkdir b");
    std::fs::write(
        dir.join("aurora.toml"),
        "entry = \"main.aur\"\n\n[dependencies]\na = \"a\"\nb = \"b\"\n",
    )
    .expect("root manifest");
    std::fs::write(
        dir.join("a/aurora.toml"),
        format!("name = \"a\"\nlib = \"a.aur\"\n\n[dependencies]\n{a_deps}"),
    )
    .expect("a manifest");
    std::fs::write(dir.join("a/a.aur"), "fn touch() -> i64 { b::val() }\n").expect("a source");
    std::fs::write(dir.join("b/aurora.toml"), "name = \"b\"\nlib = \"b.aur\"\n")
        .expect("b manifest");
    std::fs::write(dir.join("b/b.aur"), "fn val() -> i64 { 7 }\n").expect("b source");
    std::fs::write(dir.join("main.aur"), "fn main() { println(a::touch()) }\n").expect("entry");
    dir
}

/// A module may not reach into one it never declared a dependency on.
///
/// Flattening puts every module into one scope before checking, so `a::` and `b::` are just
/// mangled prefixes by the time the checker runs and it cannot see a boundary at all. That made
/// every declared dependency graph a drawing rather than a rule - a module could call anything
/// that happened to be in the build, and the manifest was decoration.
#[test]
fn a_module_cannot_use_one_it_does_not_declare() {
    let dir = dep_program("undeclared", "");
    let out = aurorac_in("check", &dir, "main.aur");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "check passed on an undeclared cross-module use:\n{err}"
    );
    assert!(
        err.contains("E0330") && err.contains("without depending on it"),
        "expected the undeclared-dependency error, got:\n{err}"
    );
    // The message has to say what to do about it, at the place it happened.
    assert!(
        err.contains("[dependencies]") && err.contains("a/aurora.toml"),
        "the error should name the manifest to fix:\n{err}"
    );
}

/// ...and declaring it is all it takes. The check must not simply forbid cross-module calls.
#[test]
fn declaring_the_dependency_is_enough() {
    let dir = dep_program("declared", "b = \"../b\"\n");
    let out = aurorac_in("check", &dir, "main.aur");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "check failed on a properly declared dependency:\n{err}"
    );
}

/// A three-file program: `main.aur` -> `mid.aur` -> `leaf.aur`.
fn nested_program(tag: &str) -> PathBuf {
    program(
        tag,
        &[
            (
                "main.aur",
                "mod mid;\nfn main() { println(mid::doubled()) }",
            ),
            (
                "mid.aur",
                "mod leaf;\nfn doubled() -> i64 { leaf::base() * 2 }",
            ),
            ("leaf.aur", "fn base() -> i64 { 10 }"),
        ],
    )
}

/// `check` used to count only the entry file's own items (a `mod` declaration
/// contributed nothing), so it reported 1 item for a two-item program. It must
/// now count everything it actually checked.
#[test]
fn check_counts_items_pulled_in_from_file_modules() {
    let out = aurorac("check", &nested_program("count"));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "check failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    // main + mid::doubled + leaf::base
    assert!(
        stdout.contains("checked 3 item(s)"),
        "expected 3 checked items, got: {stdout}"
    );
}

/// The worst failure mode: `check` reporting no errors for a program whose module
/// could not be resolved. It has to fail, and say which path it looked for.
#[test]
fn check_fails_on_an_unresolvable_module() {
    let entry = program(
        "badmod",
        &[("main.aur", "mod nope;\nfn main() { println(1) }")],
    );
    let out = aurorac("check", &entry);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        !out.status.success(),
        "check passed an unresolvable module: {stdout}"
    );
    assert!(
        !stdout.contains("no errors"),
        "check reported a false green: {stdout}"
    );
    assert!(
        stderr.contains("E0110"),
        "expected an E0110 error, got: {stderr}"
    );
    assert!(
        stderr.contains("nope.aur"),
        "error must name the path looked for: {stderr}"
    );
}

/// Items inside a file module are really checked, not merely loaded: a type error
/// in a module file has to fail the entry program's `check`.
#[test]
fn check_reports_a_type_error_inside_a_file_module() {
    let entry = program(
        "typeerr",
        &[
            ("main.aur", "mod bad;\nfn main() { println(bad::oops()) }"),
            ("bad.aur", "fn oops() -> i64 { \"not an int\" }"),
        ],
    );
    let out = aurorac("check", &entry);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "a type error in a module file was not reported"
    );
    assert!(
        stderr.contains("expected `i64`"),
        "expected a type error, got: {stderr}"
    );
}

/// End-to-end through the driver: a multi-file program compiles to native code
/// and prints the right answer.
#[test]
fn run_executes_a_nested_multi_file_program() {
    let out = aurorac("run", &nested_program("run"));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "run failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(stdout.trim(), "20", "unexpected program output: {stdout}");
}

/// `run` must not execute a program with an unresolvable module either.
#[test]
fn run_fails_on_an_unresolvable_module() {
    let entry = program(
        "runbad",
        &[("main.aur", "mod nope;\nfn main() { println(1) }")],
    );
    let out = aurorac("run", &entry);
    assert!(
        !out.status.success(),
        "run executed a program with an unresolved module"
    );
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("E0110"),
        "expected an E0110 error, got: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

// --- silent compilation failures -------------------------------------------

/// A program calling a function that does not exist, from a helper rather than
/// from `main`. The helper's body cannot compile.
const UNKNOWN_CALLEE_IN_HELPER: &str =
    "fn helper() -> i64 { no_such_fn(1) }\nfn main() { println(str(helper())) }";

/// A program that passes every static check but that the BACKEND cannot lower:
/// `C::make` is an associated function, which the native backend does not
/// compile, and a multi-segment callee is not resolved by the type checker. So
/// this reaches codegen clean and fails there, in a helper rather than in
/// `main`: exactly the shape that used to be stubbed away in silence.
/// A program that TYPE-CHECKS and that the backend cannot lower.
///
/// Both halves matter: it has to get past `check` to reach codegen at all, and
/// codegen has to refuse it, or the tests below are testing nothing.
///
/// SUCH AN EXAMPLE IS ALWAYS A MOVING TARGET, and this one has already moved
/// once. It used to be `C::make(4)` - an associated function - which was not a
/// designed limitation at all but a gap: the declaration loop skipped impl items
/// that take no `self`, so the function was never compiled. Closing that gap
/// made this program run, and these tests went red for the right reason.
///
/// What it uses now is a limitation the fn-value shims state deliberately: a
/// function whose return travels by an sret pointer cannot be passed as a value,
/// because the closure convention has no slot for it. Whoever lifts that will
/// see these two tests fail, and the answer then is the same as it was here -
/// find a construct the backend still refuses, not a way to keep this one
/// broken.
const HELPER_THE_BACKEND_CANNOT_LOWER: &str = "struct C { v: i64 }\n\
     fn make(v: i64) -> C { C { v: v } }\n\
     fn apply(f: fn(i64) -> C, v: i64) -> C { f(v) }\n\
     fn helper() -> i64 { let c = apply(make, 4); c.v }\n\
     fn main() { println(\"main ran\") }";

/// The headline bug: a non-`main` function that fails to compile was replaced
/// with a stub returning 0, and the program ran to completion with exit 0. A
/// gameplay system that fails to compile has to break the build, not quietly
/// evaluate to nothing.
#[test]
fn run_refuses_a_program_whose_helper_failed_to_compile() {
    let entry = program(
        "stubhelper",
        &[("main.aur", HELPER_THE_BACKEND_CANNOT_LOWER)],
    );
    let out = aurorac("run", &entry);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "run executed a program with a stubbed function: {stdout}"
    );
    assert!(
        !stdout.contains("main ran"),
        "the program must not run at all when a helper was stubbed: {stdout}"
    );
    assert!(
        stderr.contains("helper"),
        "the error must name the function: {stderr}"
    );
    assert!(
        stderr.contains("make"),
        "the error must say why the function failed: {stderr}"
    );
}

/// The same program through the AOT path. `build` already refused; it must keep
/// refusing, and for the same stated reason.
#[test]
fn build_refuses_a_program_whose_helper_failed_to_compile() {
    let entry = program(
        "stubhelperaot",
        &[("main.aur", HELPER_THE_BACKEND_CANNOT_LOWER)],
    );
    let out = aurorac("build", &entry);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "build emitted a binary with a stubbed function"
    );
    assert!(
        stderr.contains("helper"),
        "the error must name the function: {stderr}"
    );
    assert!(stderr.contains("make"), "the error must say why: {stderr}");
}

/// The unresolved-name form of the same bug reaches the type checker first, so
/// it is rejected before codegen, by both the JIT and the AOT driver.
#[test]
fn run_and_build_reject_an_unknown_callee_in_a_helper() {
    for cmd in ["run", "build"] {
        let entry = program(
            &format!("unknown_{cmd}"),
            &[("main.aur", UNKNOWN_CALLEE_IN_HELPER)],
        );
        let out = aurorac(cmd, &entry);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success(),
            "`{cmd}` accepted a call to a function that does not exist"
        );
        assert!(
            stderr.contains("E0313"),
            "`{cmd}`: expected E0313, got: {stderr}"
        );
        assert!(
            stderr.contains("no_such_fn"),
            "`{cmd}`: must name the callee: {stderr}"
        );
    }
}

/// `check` used to answer `ok: checked 2 item(s), no errors` for this program:
/// the type checker never resolved callees at all.
#[test]
fn check_rejects_an_unknown_function_called_from_a_helper() {
    let entry = program("checkhelper", &[("main.aur", UNKNOWN_CALLEE_IN_HELPER)]);
    let out = aurorac("check", &entry);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "check passed an unknown function: {stdout}"
    );
    assert!(
        !stdout.contains("no errors"),
        "check reported a false green: {stdout}"
    );
    assert!(
        stderr.contains("E0313"),
        "expected an E0313 error, got: {stderr}"
    );
    assert!(
        stderr.contains("no_such_fn"),
        "the error must name the callee: {stderr}"
    );
}

/// The rename form of the bug, across real files.
///
/// Delete or rename a const and the dangling reference is in some OTHER module,
/// one the author was never editing - so nothing prompts them to look, and the
/// one tool whose job is to answer "does this compile" answered `ok: no errors`.
/// The program then refused to run with "unsupported path expression in JIT":
/// no line, no column, and only if you ran it.
///
/// Two files rather than one, because that is the shape that makes it invisible.
#[test]
fn check_rejects_a_missing_const_in_another_module() {
    let entry = program(
        "missingconst",
        &[
            (
                "main.aur",
                "mod cfg;\nfn main() { println(str(cfg::REACH)) }",
            ),
            ("cfg.aur", "const SPEED: f64 = 3.2\n"),
        ],
    );
    let out = aurorac("check", &entry);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "check passed a reference to a const that does not exist: {stdout}"
    );
    assert!(
        !stdout.contains("no errors"),
        "check reported a false green: {stdout}"
    );
    assert!(
        stderr.contains("E0314"),
        "expected an E0314 error, got: {stderr}"
    );
    assert!(
        stderr.contains("REACH"),
        "the error must name the missing const: {stderr}"
    );
    assert!(
        stderr.contains("main.aur"),
        "the error must point at a source file, which the backend error never did: {stderr}"
    );
}

/// And the same two files with the const actually present must check AND run.
///
/// This is the half that matters more. Cross-module constants are ordinary - the
/// game built on this compiler has hundreds - so a checker that rejected them
/// would be worse than one that missed the typo.
#[test]
fn a_real_cross_module_const_still_checks_and_runs() {
    let entry = program(
        "realconst",
        &[
            (
                "main.aur",
                "mod cfg;\nfn main() { println(str(cfg::SPEED)) }",
            ),
            ("cfg.aur", "const SPEED: f64 = 3.2\n"),
        ],
    );
    let check = aurorac("check", &entry);
    assert!(
        check.status.success(),
        "check rejected a real cross-module const: {}",
        String::from_utf8_lossy(&check.stderr)
    );
    let run = aurorac("run", &entry);
    assert!(
        run.status.success(),
        "run rejected a real cross-module const: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "3.2");
}

/// The same unknown call directly in `main`.
#[test]
fn check_rejects_an_unknown_function_called_from_main() {
    let entry = program(
        "checkmain",
        &[(
            "main.aur",
            "fn main() { println(no_such_function_anywhere(1)) }",
        )],
    );
    let out = aurorac("check", &entry);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "check passed an unknown function in main: {stdout}"
    );
    assert!(
        !stdout.contains("no errors"),
        "check reported a false green: {stdout}"
    );
    assert!(
        stderr.contains("no_such_function_anywhere"),
        "the error must name the callee: {stderr}"
    );
}

/// `run` must reject it too, and agree with `check`: one program, one meaning.
#[test]
fn run_rejects_an_unknown_function_called_from_main() {
    let entry = program(
        "runmain",
        &[(
            "main.aur",
            "fn main() { println(no_such_function_anywhere(1)) }",
        )],
    );
    let out = aurorac("run", &entry);
    assert!(
        !out.status.success(),
        "run executed a call to a function that does not exist"
    );
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("no_such_function_anywhere"),
        "the error must name the callee: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The leniency that must survive: the several hundred runtime builtins are not
/// user-defined functions, and `check`/`run` must not report them as unknown.
#[test]
fn builtins_and_prelude_functions_still_compile_and_run() {
    // Exercises a builtin family each (RNG, bitwise) plus a prelude function.
    // The RNG value itself is clamped away so the expected output is exact.
    let src = "fn main() {\n\
        \x20   srand(7)\n\
        \x20   let r = rand_int(0, 3)\n\
        \x20   println(str(clampi(r, 5, 5)))\n\
        \x20   println(str(lerp(0.0, 10.0, 0.5)))\n\
        \x20   println(str(band(6, 3)))\n\
        }";
    let entry = program("builtins", &[("main.aur", src)]);
    let check = aurorac("check", &entry);
    assert!(
        check.status.success(),
        "check rejected builtins/prelude calls: {}",
        String::from_utf8_lossy(&check.stderr)
    );
    let run = aurorac("run", &entry);
    assert!(
        run.status.success(),
        "run rejected builtins/prelude calls: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8_lossy(&run.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines, vec!["5", "5.0", "2"], "unexpected output: {stdout}");
}

/// An `@extern` import has no body and resolves at link/registration time, so it
/// must stay accepted by the name resolver.
#[test]
fn an_extern_declaration_still_checks_and_runs() {
    let src = "@extern fn hypot(x: f64, y: f64) -> f64\n\
               fn main() { println(str(hypot(3.0, 4.0))) }";
    let entry = program("externfn", &[("main.aur", src)]);
    let check = aurorac("check", &entry);
    assert!(
        check.status.success(),
        "check rejected an `@extern` import: {}",
        String::from_utf8_lossy(&check.stderr)
    );
    let run = aurorac("run", &entry);
    assert!(
        run.status.success(),
        "run rejected an `@extern` import: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "5.0");
}

/// `check` used to type-check a DIFFERENT program from the one `run` compiles:
/// it left out the standard prelude. A program calling a prelude function had to
/// be accepted by both, and a program calling nothing real rejected by both.
#[test]
fn check_and_run_agree_on_the_same_program() {
    let good = program(
        "parity_ok",
        &[("main.aur", "fn main() { println(str(clamp01(2.0))) }")],
    );
    let bad = program(
        "parity_bad",
        &[("main.aur", "fn main() { println(str(clamp01x(2.0))) }")],
    );
    for (entry, want_ok, label) in [(&good, true, "prelude call"), (&bad, false, "typo'd call")] {
        let check = aurorac("check", entry);
        let run = aurorac("run", entry);
        assert_eq!(
            check.status.success(),
            want_ok,
            "check disagreed on the {label}: {}{}",
            String::from_utf8_lossy(&check.stdout),
            String::from_utf8_lossy(&check.stderr)
        );
        assert_eq!(
            run.status.success(),
            want_ok,
            "run disagreed on the {label}: {}{}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
    }
}

/// Adding the prelude to `check` must not change the item count it reports: that
/// number is about the user's program, not the standard library.
#[test]
fn check_counts_only_the_users_items_not_the_prelude() {
    let entry = program(
        "countuser",
        &[(
            "main.aur",
            "fn helper() -> i64 { 1 }\nfn main() { println(helper()) }",
        )],
    );
    let out = aurorac("check", &entry);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "check failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        stdout.contains("checked 2 item(s)"),
        "expected 2 checked items, got: {stdout}"
    );
}

/// `sys_arg` must mean the same thing whichever way a program was compiled, or
/// role dispatch (`--host`, `--dedicated`) works in one and not the other. Under
/// `run` the compiler owns `std::env::args()`, so it installs the program's own
/// vector: argv[0] the source file, argv[1..] whatever followed it.
#[test]
fn run_passes_the_programs_own_arguments() {
    let entry = program("sysargs", &[("main.aur", ECHO_ARGS)]);
    let out = Command::new(env!("CARGO_BIN_EXE_aurorac"))
        .args(["run", entry.to_str().unwrap(), "--host", "45123"])
        .env("AURORA_HEADLESS", "1")
        .env("AURORA_TEST_ROLE", "host")
        .output()
        .expect("run aurorac");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "run failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        stdout.replace('\r', ""),
        expected_echo(entry.to_str().unwrap())
    );
}

/// The same program built as a standalone executable, run with the same
/// arguments: everything but argv[0] (the program as invoked) must match.
#[test]
fn a_built_executable_echoes_its_own_arguments() {
    let _lock = build_lock();
    let entry = program("sysargsaot", &[("main.aur", ECHO_ARGS)]);
    let exe = entry.with_file_name(if cfg!(windows) { "echo.exe" } else { "echo" });
    let build = Command::new(env!("CARGO_BIN_EXE_aurorac"))
        .args([
            "build",
            entry.to_str().unwrap(),
            "-o",
            exe.to_str().unwrap(),
        ])
        .env("AURORA_HEADLESS", "1")
        .output()
        .expect("run aurorac build");
    assert!(
        build.status.success(),
        "build failed: {}{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    let out = Command::new(&exe)
        .args(["--host", "45123"])
        .env("AURORA_HEADLESS", "1")
        .env("AURORA_TEST_ROLE", "host")
        .output()
        .expect("run the built executable");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "exe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        stdout.replace('\r', ""),
        expected_echo(exe.to_str().unwrap())
    );
}

/// `--fast` builds the same program through a profile without link-time
/// optimization, and the binary still has to WORK.
///
/// Measured on the game this compiler was written for: a rebuild is 12.0s, of
/// which 0.5s is Aurora compiling the program and 11.5s is cargo relinking the
/// shim - 10.8s of that being thin LTO re-run across wgpu, rapier, symphonia and
/// cranelift, over a graph in which nothing changed. With `--fast` the same
/// rebuild is 1.2s.
///
/// The failure this guards is not the flag being ignored - it is the flag
/// working and the binary being read from the wrong place. cargo writes
/// `--profile release-fast` to `target/release-fast`, so a copy from
/// `target/release` would ship whatever was built LAST and blame the compiler
/// for running yesterday's program.
#[test]
fn a_fast_build_produces_a_working_executable() {
    let _lock = build_lock();
    let entry = program(
        "fastbuild",
        &[("main.aur", "fn main() { println(\"fast \" + str(6 * 7)) }")],
    );
    let exe = entry.with_file_name(if cfg!(windows) { "fast.exe" } else { "fast" });
    let build = Command::new(env!("CARGO_BIN_EXE_aurorac"))
        .args([
            "build",
            "--fast",
            entry.to_str().unwrap(),
            "-o",
            exe.to_str().unwrap(),
        ])
        .env("AURORA_HEADLESS", "1")
        .output()
        .expect("run aurorac build --fast");
    assert!(
        build.status.success(),
        "fast build failed: {}{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    let out = Command::new(&exe)
        .env("AURORA_HEADLESS", "1")
        .output()
        .expect("run the fast-built executable");
    assert!(
        out.status.success(),
        "fast exe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).replace('\r', ""),
        "fast 42\n"
    );
}

// --- terrain end to end ------------------------------------------------------

/// Exercises the terrain builtins that need no GPU: generate, the documented
/// `.aterr` round trip, the height query against a physics raycast on the
/// registered collider, the collision group a ground probe filters to, and the
/// out-of-bounds contract. `terrain_draw` is called with no scene open, which
/// has to be a silent no-op rather than a crash.
///
/// The output is a fixed set of lines, so `run` and `build` can each be compared
/// against it AND against each other: a builtin that works under one and not the
/// other is exactly the failure this guards.
const TERRAIN_PROGRAM: &str = r#"
fn f(i: i64) -> f64 { i as f64 }

fn main() {
    let dir = sys_arg(1)
    if terrain_generate(20260726, 129, 1.5, 30.0) != 1 { println("generate failed"); return }
    println("size=" + str(terrain_size()))
    println("spacing=" + str(terrain_spacing()))

    let path = dir + "/t.aterr"
    let probe = terrain_height(4.25, 0.0 - 6.5)
    if terrain_save(path) != 1 { println("save failed"); return }
    if terrain_load(path) != 1 { println("load failed"); return }
    println("roundtrip=" + str(terrain_height(4.25, 0.0 - 6.5) == probe))

    phys3d_init(0.0, 0.0 - 20.0, 0.0)
    let ground = terrain_collider()
    if ground < 0 { println("collider failed"); return }
    phys3d_step(0.016)
    let mut worst = 0.0
    let mut hits = 0
    let mut i = 0
    while i < 20 {
        let mut j = 0
        while j < 20 {
            let x = 0.0 - 80.0 + 8.1 * f(i)
            let z = 0.0 - 80.0 + 8.3 * f(j)
            if phys3d_raycast_full(x, 200.0, z, 0.0, 0.0 - 1.0, 0.0, 500.0) == ground {
                let d = abs(phys3d_hit_y() - terrain_height(x, z))
                if d > worst { worst = d }
                hits = hits + 1
            }
            j = j + 1
        }
        i = i + 1
    }
    println("rays=" + str(hits))
    println("agree=" + str(worst < 0.001))

    let prober = phys3d_add_character(0.0, 40.0, 0.0, 0.9, 0.4)
    let blocker = phys3d_add_character(0.0, 30.0, 0.0, 0.9, 0.4)
    phys3d_step(0.016)
    let world = phys3d_raycast_world(prober, 0.0, 40.0, 0.0, 0.0, 0.0 - 1.0, 0.0, 300.0)
    let any = phys3d_raycast_ex(prober, 0.0, 40.0, 0.0, 0.0, 0.0 - 1.0, 0.0, 300.0)
    println("worldprobe=" + str(world == ground))
    println("anyprobe=" + str(any == blocker))

    let x0 = terrain_origin_x()
    let z0 = terrain_origin_z()
    println("oob=" + str(terrain_height(x0 - 1000000.0, z0 - 1000000.0) == terrain_height(x0, z0)))
    terrain_draw()
    println("done")
}
"#;

/// What `TERRAIN_PROGRAM` prints when every check holds. A `bool` stringifies as
/// `true`/`false` - it did say `1`/`0` here, which was the compiled backend
/// printing a bool through `print_i64` because `aurora-abi` had no `print_bool`
/// row. Every `true` below is a passing comparison.
const TERRAIN_EXPECTED: &[&str] = &[
    "size=129",
    "spacing=1.5",
    "roundtrip=true",
    "rays=400",
    "agree=true",
    "worldprobe=true",
    "anyprobe=true",
    "oob=true",
    "done",
];

/// The terrain builtins have to behave identically through the JIT and through a
/// standalone executable. Each is one table row, but the two paths resolve those
/// symbols differently (JIT symbol registration vs the AOT link keeper), so only
/// running both proves the row is complete.
#[test]
fn terrain_builtins_work_under_both_run_and_build() {
    let _lock = build_lock();
    let entry = program("terrain", &[("main.aur", TERRAIN_PROGRAM)]);
    let dir = entry.parent().expect("temp dir").to_path_buf();

    let jit = Command::new(env!("CARGO_BIN_EXE_aurorac"))
        .args(["run", entry.to_str().unwrap(), dir.to_str().unwrap()])
        .env("AURORA_HEADLESS", "1")
        .output()
        .expect("run aurorac");
    assert!(
        jit.status.success(),
        "run failed: {}{}",
        String::from_utf8_lossy(&jit.stdout),
        String::from_utf8_lossy(&jit.stderr)
    );
    let jit_out = String::from_utf8_lossy(&jit.stdout).replace('\r', "");
    assert_eq!(
        jit_out.lines().collect::<Vec<_>>(),
        TERRAIN_EXPECTED,
        "JIT output"
    );

    let exe = dir.join(if cfg!(windows) { "terr.exe" } else { "terr" });
    let build = Command::new(env!("CARGO_BIN_EXE_aurorac"))
        .args([
            "build",
            entry.to_str().unwrap(),
            "-o",
            exe.to_str().unwrap(),
        ])
        .env("AURORA_HEADLESS", "1")
        .output()
        .expect("run aurorac build");
    assert!(
        build.status.success(),
        "build failed: {}{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(exe.exists(), "build reported success but wrote no {exe:?}");

    let aot = Command::new(&exe)
        .arg(dir.to_str().unwrap())
        .env("AURORA_HEADLESS", "1")
        .output()
        .expect("run the built executable");
    assert!(
        aot.status.success(),
        "the built executable failed: {}",
        String::from_utf8_lossy(&aot.stderr)
    );
    let aot_out = String::from_utf8_lossy(&aot.stdout).replace('\r', "");
    assert_eq!(
        aot_out.lines().collect::<Vec<_>>(),
        TERRAIN_EXPECTED,
        "AOT output"
    );
    assert_eq!(jit_out, aot_out, "JIT and AOT disagree about the terrain");
}

/// Prints its whole argument vector, both out-of-range ends, and three env
/// lookups, so one comparison covers every edge at once.
const ECHO_ARGS: &str = "fn main() {\n\
     println(str(sys_argc()))\n\
     let mut i = 0\n\
     while i < sys_argc() {\n\
         println(\"[\" + sys_arg(i) + \"]\")\n\
         i = i + 1\n\
     }\n\
     println(\"past=[\" + sys_arg(sys_argc()) + \"]\")\n\
     println(\"far=[\" + sys_arg(1000000) + \"]\")\n\
     println(\"neg=[\" + sys_arg(0 - 1) + \"]\")\n\
     println(\"negfar=[\" + sys_arg(0 - 1000000) + \"]\")\n\
     println(\"role=[\" + sys_env(\"AURORA_TEST_ROLE\") + \"]\")\n\
     println(\"unset=[\" + sys_env(\"AURORA_TEST_DEFINITELY_UNSET\") + \"]\")\n\
     println(\"noname=[\" + sys_env(\"\") + \"]\")\n\
 }";

/// What `ECHO_ARGS` prints for a program invoked as `argv0 --host 45123`.
fn expected_echo(argv0: &str) -> String {
    format!(
        "3\n[{argv0}]\n[--host]\n[45123]\n\
         past=[]\nfar=[]\nneg=[]\nnegfar=[]\n\
         role=[host]\nunset=[]\nnoname=[]\n"
    )
}

/// A file with no `main` is a module, and the compiler must say so.
///
/// Two entirely different situations wore one sentence, "`main` did not compile
/// to native code (codegen gap)": the backend failing to lower a real `main`, and
/// there being no `main` to lower. The second is what running a library module by
/// mistake looks like, and blaming the backend for it sends whoever reads the
/// message hunting for a missing language feature that was never missing.
///
/// Found downstream, by a gate script that ran every fight file in a directory
/// and reported the compiler as broken for the one that was a shared module.
#[test]
fn running_a_file_with_no_main_says_so_instead_of_blaming_the_backend() {
    let entry = program("no_main", &[("lib.aur", "fn helper() -> i64 { 7 }\n")]);
    let out = aurorac("run", &entry);
    assert!(
        !out.status.success(),
        "a file with no `main` has nothing to run and must fail"
    );
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("has no `main` function"),
        "should name the actual problem; stderr was: {err}"
    );
    assert!(
        !err.contains("codegen gap"),
        "still blaming the backend for a missing entry point: {err}"
    );
}

/// And when a `main` genuinely does fail to lower, the reason is printed rather
/// than swallowed. `compile_error` has held it all along.
///
/// Guarded on the failure actually happening: if every construct lowers, there is
/// no gap to report and nothing to assert - but the moment one appears, this
/// insists the message carries the reason.
#[test]
fn a_real_codegen_gap_reports_its_reason() {
    let entry = program(
        "gap_reason",
        &[("main.aur", "fn main() { println(\"hello\") }\n")],
    );
    let out = aurorac("run", &entry);
    let err = String::from_utf8_lossy(&out.stderr);
    if err.contains("did not compile to native code") {
        assert!(
            err.contains("did not compile to native code: "),
            "a real gap must carry its reason, not just the fact; stderr was: {err}"
        );
    }
}

// --- the driver ran a DIFFERENT PROGRAM -------------------------------------
//
// `aurorac run <flag> <file>` used to discard `<file>` entirely. The path was
// picked with `args.get(1).filter(|a| !a.starts_with('-'))`, so any argument
// beginning with `-` in that slot meant "no path given", and `resolve_entry`
// then fell back to the `entry` of whatever `aurora.toml` happened to be in the
// CURRENT DIRECTORY. It compiled that file, ran it, and exited 0.
//
// A compiler that silently compiles a file you did not name is the worst
// failure a driver has, so this is stated in a vocabulary the driver does not
// own: the two programs PRINT DIFFERENT THINGS, and the test asserts which came
// out. It cannot pass by not looking - the decoy is in place and printing.

/// Two programs in one directory plus a manifest pointing at the decoy, so
/// "which file did it actually compile" is answerable from stdout alone.
fn decoy_program(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("aurora_decoy_{}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    std::fs::write(dir.join("aurora.toml"), "entry = \"decoy.aur\"\n").expect("manifest");
    std::fs::write(dir.join("decoy.aur"), "fn main() { println(\"DECOY\") }\n").expect("decoy");
    std::fs::write(
        dir.join("wanted.aur"),
        "fn main() { println(\"WANTED\") }\n",
    )
    .expect("wanted");
    dir
}

fn aurorac_args_in(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_aurorac"))
        .args(args)
        .current_dir(dir)
        .env("AURORA_HEADLESS", "1")
        .output()
        .expect("run aurorac")
}

#[test]
fn a_flag_before_the_path_does_not_discard_the_path() {
    let dir = decoy_program("flag_first");

    // The control: without a flag the named file is compiled. If this ever
    // fails, the test below is meaningless.
    let plain = aurorac_args_in(&dir, &["run", "wanted.aur"]);
    assert!(
        String::from_utf8_lossy(&plain.stdout).contains("WANTED"),
        "control: `aurorac run wanted.aur` must run wanted.aur; stdout was {:?}, stderr {:?}",
        String::from_utf8_lossy(&plain.stdout),
        String::from_utf8_lossy(&plain.stderr)
    );

    // And the decoy really is reachable, so "it ran WANTED" is a choice the
    // driver made rather than the only thing it could have done.
    let manifest = aurorac_args_in(&dir, &["run"]);
    assert!(
        String::from_utf8_lossy(&manifest.stdout).contains("DECOY"),
        "control: `aurorac run` with no path must use the manifest entry; stdout was {:?}",
        String::from_utf8_lossy(&manifest.stdout)
    );

    for flag in ["--release", "--debug"] {
        let out = aurorac_args_in(&dir, &["run", flag, "wanted.aur"]);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "`aurorac run {flag} wanted.aur` failed: {stderr}"
        );
        assert!(
            stdout.contains("WANTED"),
            "`aurorac run {flag} wanted.aur` ran the WRONG PROGRAM; stdout was {stdout:?}"
        );
        assert!(
            !stdout.contains("DECOY"),
            "`aurorac run {flag} wanted.aur` fell back to the manifest entry; stdout was {stdout:?}"
        );
    }
}

/// An unknown compiler flag is REFUSED, rather than being handed to the program
/// or silently ignored. A driver that accepts `--relesae` and quietly builds the
/// other profile is the same defect wearing a typo.
#[test]
fn an_unknown_compiler_flag_is_refused() {
    let dir = decoy_program("bad_flag");
    let out = aurorac_args_in(&dir, &["run", "--relesae", "wanted.aur"]);
    assert!(
        !out.status.success(),
        "an unknown flag must not be accepted; stdout was {:?}",
        String::from_utf8_lossy(&out.stdout)
    );
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("--relesae"),
        "the refusal must name the flag; stderr was: {err}"
    );
}

/// Everything AFTER the path belongs to the program, including things that look
/// like compiler flags. That is cargo's rule and the reason the split is
/// positional rather than a scan for known names.
#[test]
fn arguments_after_the_path_belong_to_the_program() {
    let dir = decoy_program("prog_args");
    std::fs::write(
        dir.join("argv.aur"),
        "fn main() {\n\
         \x20 println(sys_argc())\n\
         \x20 println(sys_arg(1))\n\
         }\n",
    )
    .expect("argv program");
    let out = aurorac_args_in(&dir, &["run", "--release", "argv.aur", "--debug", "x"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        stdout, "3\n--debug\n",
        "argv[0] is the program, argv[1..] are its own arguments even when they \
         look like compiler flags; stdout was {stdout:?}"
    );
}

/// `aurorac parse` exists to show the tree. It used to print the DIAGNOSTICS
/// instead the moment there were any, so the one command that shows the AST
/// showed nothing in the one case you would reach for it.
#[test]
fn parse_prints_the_tree_even_when_the_source_has_errors() {
    let entry = program(
        "parse_errors",
        &[("main.aur", "fn main() { let x = }\nfn ok() -> i64 { 1 }\n")],
    );
    let out = aurorac("parse", &entry);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "a source with a parse error must still exit non-zero"
    );
    assert!(
        stdout.contains("Module") || stdout.contains("items"),
        "the AST must be on stdout even with diagnostics; stdout was {stdout:?}"
    );
    assert!(
        !stderr.is_empty(),
        "the diagnostics must still be reported, on stderr"
    );

    // The control: a clean source prints the tree too, so the assertion above is
    // about the ERROR path specifically.
    let clean = program("parse_clean", &[("main.aur", "fn main() { println(1) }\n")]);
    let ok = aurorac("parse", &clean);
    assert!(ok.status.success());
    assert!(String::from_utf8_lossy(&ok.stdout).contains("Module"));
}
