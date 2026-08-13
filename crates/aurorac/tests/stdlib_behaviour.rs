//! The prelude, RUN.
//!
//! `aurora-std`'s own test parses the prelude and type-checks it, and that is the
//! whole reason `modp` shipped mirroring every negative input, `isqrt(i64::MAX)`
//! shipped negative, `angle_delta` shipped able to hang, and three list types
//! shipped bounds-checking the array instead of the length. None of those is a
//! type error. Every one of them is visible in one line of output.
//!
//! So this suite compiles the prelude through the REAL native backend, by running
//! `aurorac run` on a throwaway program, and asserts what came out.
//!
//! **Every case states its specification in a vocabulary the prelude does not
//! own.** `modp`'s case does not ask `wrapi` whether `modp` is right - it asserts,
//! in Rust, over a literal table, that the answer `r` satisfies `0 <= r < m` and
//! that `m` divides `v - r`, which is the definition of a positive remainder. A
//! check that shares the bug's source cannot see the bug: this codebase already
//! paid for that once, with a gate that pressed the dodge key by reading back the
//! number the game itself had bound.

mod harness;

use harness::{aurorac_bounded, program, Ran};
use std::time::Duration;

/// Run a program that must SUCCEED, and return its stdout.
fn run_ok(tag: &str, body: &str) -> String {
    let entry = program(tag, &[("main.aur", body)]);
    let out = match aurorac_bounded("run", &entry, Duration::from_secs(120)) {
        Ran::Finished(o) => o,
        Ran::TimedOut => panic!("{tag}: still running after 120s"),
    };
    assert!(
        out.status.success(),
        "{tag}: expected success, got {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// Run a program that must ABORT through `fatal`, and return its stderr.
///
/// `fatal` flushes stdout, writes one `panic: <message>` line to stderr and
/// exits with 101. All three are asserted, so a Rust panic inside the driver -
/// which also exits 101 - cannot pass as the program's own diagnostic.
fn run_fatal(tag: &str, body: &str, expect: &[&str]) -> String {
    let entry = program(tag, &[("main.aur", body)]);
    let out = match aurorac_bounded("run", &entry, Duration::from_secs(120)) {
        Ran::Finished(o) => o,
        Ran::TimedOut => panic!("{tag}: still running after 120s"),
    };
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert_eq!(
        out.status.code(),
        Some(101),
        "{tag}: expected the 101 of an aborted Aurora program\nstderr:\n{err}"
    );
    assert!(
        err.contains("panic: "),
        "{tag}: stderr carries no `panic: ` line, so this was not the program aborting\nstderr:\n{err}"
    );
    for want in expect {
        assert!(
            err.contains(want),
            "{tag}: the diagnostic does not name {want:?} - a bounds abort that cannot say \
             WHICH value broke the contract is barely better than a wrong answer\nstderr:\n{err}"
        );
    }
    err
}

/// The whitespace-separated fields of every non-empty output line.
fn rows(stdout: &str) -> Vec<Vec<String>> {
    stdout
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| l.split_whitespace().map(str::to_owned).collect())
        .collect()
}

// ---------------------------------------------------------------------------
// The two remainders
// ---------------------------------------------------------------------------

/// `modp(v, m)` is THE positive remainder: `0 <= r < m` and `m` divides `v - r`.
///
/// Stated that way, in `i128`, over a literal table - never by comparing it with
/// `wrapi` or with Aurora's own `%`, both of which are the thing under test.
///
/// It used to fold with `abs()`, which MIRRORS the cycle instead of wrapping it:
/// `modp(-1, 5)` was 1 where the only right answer is 4, `modp(-3, 5)` was 3
/// where it is 2, and at `i64::MIN` it returned -3 - a negative positive-remainder.
#[test]
fn modp_is_the_positive_remainder() {
    let src = r#"
fn probe(v: i64, m: i64) {
    println(str(v) + " " + str(m) + " " + str(modp(v, m)))
}
fn main() {
    probe(0, 5)
    probe(7, 5)
    probe(5, 5)
    probe(0 - 1, 5)
    probe(0 - 3, 5)
    probe(0 - 5, 5)
    probe(0 - 7, 5)
    probe(0 - 100, 7)
    probe(9223372036854775807, 7)
    probe(0 - 9223372036854775807 - 1, 5)
    probe(0 - 9223372036854775807 - 1, 1)
    probe(0 - 9223372036854775807 - 1, 9223372036854775807)
    probe(1, 9223372036854775807)
}
"#;
    let out = run_ok("modp_table", src);
    let table = rows(&out);
    assert_eq!(table.len(), 13, "every row must answer:\n{out}");
    for r in &table {
        let v: i128 = r[0].parse().expect("v");
        let m: i128 = r[1].parse().expect("m");
        let got: i128 = r[2].parse().expect("r");
        assert!(
            (0..m).contains(&got),
            "modp({v}, {m}) = {got}, which is not in [0, {m})"
        );
        assert_eq!(
            (v - got) % m,
            0,
            "modp({v}, {m}) = {got}, but {m} does not divide {v} - {got}"
        );
    }
}

/// `fmodp(a, m)` is in `[0, m)` at every magnitude, and agrees with an
/// implementation the prelude has never seen: Rust's `f64::rem_euclid`.
///
/// It used to go through `(a / m) as i64`, which SATURATES at `i64::MAX`, so
/// `fmodp(1e30, 1.0)` answered 9.99999999990776e29 - out of `[0, 1)` by thirty
/// orders of magnitude, from a function whose entire contract is that range.
#[test]
fn fmodp_is_in_range_at_every_magnitude() {
    let src = r#"
fn probe(a: f64, m: f64) {
    println(str(a) + " " + str(m) + " " + str(fmodp(a, m)))
}
fn main() {
    probe(0.0, 1.0)
    probe(1.5, 1.0)
    probe(7.5, 2.5)
    probe(0.0 - 1.0, 5.0)
    probe(0.0 - 0.25, 1.0)
    probe(0.0 - 7.5, 2.5)
    probe(1000000000.0, 3.0)
    probe(1e30, 1.0)
    probe(0.0 - 1e30, 7.0)
    probe(1e18, 6.283185307179586)
}
"#;
    let out = run_ok("fmodp_table", src);
    let table = rows(&out);
    assert_eq!(table.len(), 10, "every row must answer:\n{out}");
    for r in &table {
        let a: f64 = r[0].parse().expect("a");
        let m: f64 = r[1].parse().expect("m");
        let got: f64 = r[2].parse().expect("r");
        assert!(
            (0.0..m).contains(&got),
            "fmodp({a}, {m}) = {got}, which is not in [0, {m})"
        );
        let want = a.rem_euclid(m);
        assert!(
            (got - want).abs() <= 1e-9 * m.max(1.0),
            "fmodp({a}, {m}) = {got}, but the positive remainder is {want}"
        );
    }
}

/// Neither remainder invents an answer for a modulus that has none, and they
/// agree about it: `modp` used to return 0 for `m <= 0` while `fmodp` did not
/// guard at all and returned `a` itself.
#[test]
fn a_non_positive_modulus_is_refused_by_both() {
    run_fatal(
        "modp_zero",
        "fn main() {\n    println(modp(7, 0))\n}\n",
        &["modp", "modulus must be positive", "got 0"],
    );
    run_fatal(
        "modp_negative",
        "fn main() {\n    println(modp(7, 0 - 5))\n}\n",
        &["modp", "modulus must be positive", "-5"],
    );
    run_fatal(
        "fmodp_zero",
        "fn main() {\n    println(fmodp(7.0, 0.0))\n}\n",
        &["fmodp", "modulus must be positive"],
    );
    // The control: a positive modulus still answers, so these cannot be passing
    // because the functions abort unconditionally.
    let out = run_ok(
        "modp_control",
        "fn main() {\n    println(modp(7, 5))\n    println(fmodp(7.0, 5.0))\n}\n",
    );
    assert_eq!(rows(&out)[0][0], "2");
    assert_eq!(rows(&out)[1][0], "2.0");
}

// ---------------------------------------------------------------------------
// Angles
// ---------------------------------------------------------------------------

/// `angle_delta` RETURNS for every input, and lands in `(-pi, pi]`.
///
/// It folded by subtracting `tau` in a loop. Past 2^55 (about 3.6e16) `d - tau()`
/// is a no-op in f64, so the loop never exited: an infinite loop inside the
/// camera's heading helper, reachable from any accumulated angle. At 1e9 it did
/// terminate, in 317 ms - twenty frames of budget in one call.
///
/// The 1e18 row is what makes this test able to fail: run under a hard time
/// budget, the old implementation never produces a line at all.
#[test]
fn angle_delta_returns_for_every_input_and_is_in_range() {
    let src = r#"
fn probe(from: f64, to: f64) {
    println(str(from) + " " + str(to) + " " + str(angle_delta(from, to)))
}
fn main() {
    probe(0.0, 0.0)
    probe(0.0, 1.0)
    probe(0.0, 3.141592653589793)
    probe(0.0, 0.0 - 3.141592653589793)
    probe(0.0, 4.0)
    probe(3.0, 0.0 - 3.0)
    probe(0.0, 100.0)
    probe(0.0, 1000000000.0)
    probe(0.0, 1e18)
    probe(1e18, 0.0)
}
"#;
    let entry = program("angle_delta", &[("main.aur", src)]);
    // Generous, because it shares a machine - but finite, which the old fold was
    // not.
    let out = match aurorac_bounded("run", &entry, Duration::from_secs(60)) {
        Ran::Finished(o) => o,
        Ran::TimedOut => panic!(
            "angle_delta did not terminate within 60s - it is folding by repeated \
             subtraction again, and past 2^55 that subtraction is a no-op"
        ),
    };
    assert!(out.status.success(), "angle_delta run failed: {out:?}");
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let table = rows(&stdout);
    assert_eq!(table.len(), 10, "every row must answer:\n{stdout}");

    let pi = std::f64::consts::PI;
    for r in &table {
        let from: f64 = r[0].parse().expect("from");
        let to: f64 = r[1].parse().expect("to");
        let got: f64 = r[2].parse().expect("d");
        assert!(
            got > -pi && got <= pi,
            "angle_delta({from}, {to}) = {got}, which is not in (-pi, pi]"
        );
        // And it is the SAME angle as `to - from`, modulo a whole turn - checked
        // only where f64 can still represent the difference exactly enough to
        // ask, which excludes the huge rows whose whole point is termination.
        let d = to - from;
        if d.abs() < 1e6 {
            let turns = (d - got) / (2.0 * pi);
            assert!(
                (turns - turns.round()).abs() < 1e-9,
                "angle_delta({from}, {to}) = {got}, which differs from {d} by \
                 {turns} turns rather than a whole number"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// The bounded list
// ---------------------------------------------------------------------------

/// A read past the LENGTH is refused, and the diagnostic names the index and the
/// length.
///
/// All three list types bounds-checked `i` against the backing ARRAY, never
/// against `len`, so `get(1)` on a one-element list answered 0 - a value every
/// caller treats as data - for any index in `[len, 32)`.
#[test]
fn a_list_read_past_its_length_is_refused() {
    run_fatal(
        "list_get_past_len",
        r#"
fn main() {
    let l = intlist()
    l.push(7)
    println(l.get(1))
}
"#,
        &["List::get", "index 1", "length 1"],
    );
    run_fatal(
        "list_get_negative",
        r#"
fn main() {
    let l = intlist()
    l.push(7)
    println(l.get(0 - 1))
}
"#,
        &["List::get", "index -1", "length 1"],
    );
    run_fatal(
        "list_set_past_len",
        r#"
fn main() {
    let l = intlist()
    l.push(7)
    l.set(3, 9)
}
"#,
        &["List::set", "index 3", "length 1"],
    );
    run_fatal(
        "list_pop_empty",
        "fn main() {\n    let l = intlist()\n    println(l.pop())\n}\n",
        &["List::pop", "empty"],
    );
    // The control: in-bounds access still works, for both element types, so the
    // refusals above cannot be a list that refuses everything.
    let out = run_ok(
        "list_control",
        r#"
fn main() {
    let l = intlist()
    l.push(7)
    l.push(9)
    println(l.get(0))
    println(l.get(1))
    l.set(0, 11)
    println(l.get(0))
    println(l.pop())
    println(l.size())
    let f = f64list()
    f.push(1.5)
    println(f.get(0))
}
"#,
    );
    let got: Vec<&str> = out
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(got, vec!["7", "9", "11", "9", "1", "1.5"], "{out}");
}

/// The capacity is askable BEFORE it aborts, and pushing past it is refused
/// rather than writing off the end.
#[test]
fn a_list_says_how_full_it_is_before_it_aborts() {
    let out = run_ok(
        "list_capacity",
        r#"
fn main() {
    let l = intlist()
    println(l.capacity())
    println(l.full())
    println(l.in_bounds(0))
    let mut i = 0
    while i < l.capacity() {
        l.push(i)
        i = i + 1
    }
    println(l.full())
    println(l.in_bounds(0))
    println(l.in_bounds(l.capacity()))
    l.clear()
    println(l.size())
}
"#,
    );
    let got: Vec<&str> = out
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(got, vec!["32", "0", "0", "1", "1", "0", "0"], "{out}");

    run_fatal(
        "list_push_full",
        r#"
fn main() {
    let l = intlist()
    let mut i = 0
    while i < 33 {
        l.push(i)
        i = i + 1
    }
}
"#,
        &["List::push", "full", "32"],
    );
}

/// ONE list implementation serves both element types, reductions included.
///
/// `IntList`, `F64List` and `List<T>` were three copies of the same struct with
/// the same bug in each. The reductions take the identity as an argument because
/// Aurora has no traits and nothing can name "the zero of T" - which is what let
/// them collapse into the generic impl rather than staying distinct.
#[test]
fn one_list_implementation_serves_both_element_types() {
    let out = run_ok(
        "list_generic",
        r#"
fn main() {
    let a = intlist()
    a.push(40)
    a.push(99)
    a.push(72)
    println(str(a.sum(0)) + " " + str(a.maxv(0)) + " " + str(a.minv(0)) + " " + str(a.mean(0)))
    let b = f64list()
    b.push(1.5)
    b.push(2.5)
    b.push(0.5)
    println(str(b.sum(0.0)) + " " + str(b.maxv(0.0)) + " " + str(b.minv(0.0)) + " " + str(b.mean(0.0)))
    let e = intlist()
    println(str(e.sum(0)) + " " + str(e.maxv(0 - 1)) + " " + str(e.minv(0 - 1)) + " " + str(e.mean(0)))
}
"#,
    );
    let t = rows(&out);
    assert_eq!(t[0], vec!["211", "99", "40", "70.33333333333333"], "{out}");
    assert_eq!(t[1], vec!["4.5", "2.5", "0.5", "1.5"], "{out}");
    // An EMPTY list answers with what the caller named, not with a silent zero.
    assert_eq!(t[2], vec!["0", "-1", "-1", "0.0"], "{out}");
}

// ---------------------------------------------------------------------------
// The grid
// ---------------------------------------------------------------------------

/// A coordinate off the grid is refused, and a grid too big for its storage is
/// refused AT CONSTRUCTION.
///
/// `set_wall(20, 0, 1)` on an 8x8 grid wrote cell (4, 2): the index was checked
/// against the 1024-element array, so an off-grid coordinate aliased onto a LIVE
/// cell and corrupted the path field with no diagnostic. And `grid(40, 40)` was
/// accepted, then aborted on the first `set_wall` past the 1024th cell - a
/// thousand calls away from the mistake.
#[test]
fn a_grid_refuses_what_it_cannot_address() {
    run_fatal(
        "grid_too_big",
        "fn main() {\n    let g = grid(40, 40)\n}\n",
        &["grid", "40", "capacity is 1024"],
    );
    run_fatal(
        "grid_zero",
        "fn main() {\n    let g = grid(0, 0)\n}\n",
        &["grid", "dimensions must be positive"],
    );
    run_fatal(
        "grid_off_grid",
        "fn main() {\n    let g = grid(8, 8)\n    g.set_wall(20, 0, 1)\n}\n",
        &["Grid::set_wall", "(20, 0)", "8x8"],
    );
    run_fatal(
        "grid_negative",
        "fn main() {\n    let g = grid(8, 8)\n    println(g.is_wall(0 - 1, 0))\n}\n",
        &["Grid::is_wall", "(-1, 0)", "8x8"],
    );

    // The control: an in-bounds grid still walls, reads back, asks first, and
    // pathfinds - so the refusals are not a grid that refuses everything.
    let out = run_ok(
        "grid_control",
        r#"
fn main() {
    let g = grid(8, 8)
    println(str(g.width()) + " " + str(g.height()) + " " + str(g.capacity()))
    println(str(g.in_bounds(4, 2)) + " " + str(g.in_bounds(20, 0)) + " " + str(g.in_bounds(0 - 1, 0)))
    g.set_wall(4, 2, 1)
    println(str(g.is_wall(4, 2)) + " " + str(g.is_wall(3, 2)))
    g.compute_field(0, 0)
    println(str(g.next_to(2, 0)))
}
"#,
    );
    let t = rows(&out);
    assert_eq!(t[0], vec!["8", "8", "1024"], "{out}");
    assert_eq!(t[1], vec!["1", "0", "0"], "{out}");
    // (4,2) is the wall this program set, and (3,2) is the cell the OLD
    // `set_wall(20, 0, 1)` aliased onto. Both are stated here so a future
    // aliasing bug cannot pass by writing somewhere plausible.
    assert_eq!(t[2], vec!["1", "0"], "{out}");
    // One step from (2,0) toward the goal at (0,0) is (1,0), cell index 1.
    assert_eq!(t[3], vec!["1"], "{out}");
}

// ---------------------------------------------------------------------------
// Integer math
// ---------------------------------------------------------------------------

/// `isqrt(n)` is the largest `r` with `r*r <= n`, at `i64::MAX` too.
///
/// The initial guess was `(x + 1) / 2` with `x = n`, which overflows at
/// `i64::MAX` - and Aurora wraps silently - so `isqrt(i64::MAX)` answered
/// -4611686018427387904. A negative square root.
#[test]
fn isqrt_is_the_integer_square_root() {
    let src = r#"
fn probe(n: i64) { println(str(n) + " " + str(isqrt(n))) }
fn main() {
    probe(0)
    probe(1)
    probe(2)
    probe(3)
    probe(4)
    probe(15)
    probe(16)
    probe(17)
    probe(1000000)
    probe(1000003)
    probe(9223372036854775807)
    probe(4611686018427387904)
}
"#;
    let out = run_ok("isqrt", src);
    for r in rows(&out) {
        let n: i128 = r[0].parse().expect("n");
        let got: i128 = r[1].parse().expect("r");
        assert!(got >= 0, "isqrt({n}) = {got}, which is negative");
        assert!(got * got <= n, "isqrt({n}) = {got}, but {got}^2 > {n}");
        assert!(
            (got + 1) * (got + 1) > n,
            "isqrt({n}) = {got}, but {got}+1 squared still fits under {n}"
        );
    }
    run_fatal(
        "isqrt_negative",
        "fn main() {\n    println(isqrt(0 - 4))\n}\n",
        &["isqrt", "negative input", "-4"],
    );
}

/// A power or a factorial that cannot fit ABORTS instead of wrapping into an
/// arbitrary number.
///
/// `factorial(21)` used to answer -4249290049419214848 and `ipow(2, 64)` used to
/// answer 0. Both look like data.
#[test]
fn growth_aborts_instead_of_wrapping() {
    let out = run_ok(
        "ipow_ok",
        r#"
fn main() {
    println(ipow(2, 0))
    println(ipow(2, 10))
    println(ipow(2, 62))
    println(ipow(0 - 3, 5))
    println(ipow(0, 0))
    println(factorial(0))
    println(factorial(1))
    println(factorial(20))
}
"#,
    );
    let got: Vec<&str> = out
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(
        got,
        vec![
            "1",
            "1024",
            "4611686018427387904",
            "-243",
            "1",
            "1",
            "1",
            "2432902008176640000"
        ],
        "{out}"
    );

    run_fatal(
        "ipow_overflow",
        "fn main() {\n    println(ipow(2, 64))\n}\n",
        &["integer overflow"],
    );
    run_fatal(
        "factorial_overflow",
        "fn main() {\n    println(factorial(21))\n}\n",
        &["integer overflow"],
    );
    run_fatal(
        "ipow_negative_exp",
        "fn main() {\n    println(ipow(2, 0 - 1))\n}\n",
        &["ipow", "negative exponent", "-1"],
    );
}

/// The overflow predicate itself, over the cases that decide it - including the
/// two `-1` rows, because `i64::MIN / -1` is the one division that traps and a
/// predicate that trapped would be worse than the wrap it prevents.
#[test]
fn the_overflow_predicate_answers_at_the_boundary() {
    let src = r#"
fn probe(a: i64, b: i64) { println(str(a) + " " + str(b) + " " + str(imul_would_overflow(a, b))) }
fn main() {
    probe(0, 0)
    probe(0, 9223372036854775807)
    probe(9223372036854775807, 0)
    probe(3037000499, 3037000499)
    probe(3037000500, 3037000500)
    probe(0 - 3037000499, 0 - 3037000499)
    probe(0 - 3037000500, 0 - 3037000500)
    probe(3037000499, 0 - 3037000499)
    probe(0 - 3037000500, 3037000500)
    probe(0 - 9223372036854775807 - 1, 0 - 1)
    probe(0 - 9223372036854775807 - 1, 1)
    probe(0 - 1, 0 - 9223372036854775807 - 1)
    probe(1, 0 - 9223372036854775807 - 1)
    probe(0 - 1, 0 - 1)
}
"#;
    let out = run_ok("imul_overflow", src);
    for r in rows(&out) {
        let a: i64 = r[0].parse().expect("a");
        let b: i64 = r[1].parse().expect("b");
        let got: i64 = r[2].parse().expect("flag");
        // The reference is Rust's own checked multiply, which the prelude has
        // never seen.
        let want = i64::from(a.checked_mul(b).is_none());
        assert_eq!(
            got,
            want,
            "imul_would_overflow({a}, {b}) = {got}, but {a} * {b} \
             {} overflow",
            if want == 1 { "does" } else { "does not" }
        );
    }
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

/// A negative radius is refused rather than hitting everything.
///
/// `rs * rs` squares the sign away, so `circles_hit(0,0,-100, 50,0,0)` answered
/// 1: a hit test that FIRES on a hitbox whose source reads as if it disables it.
#[test]
fn a_negative_radius_is_refused() {
    run_fatal(
        "circles_negative",
        "fn main() {\n    println(circles_hit(0.0, 0.0, 0.0 - 100.0, 50.0, 0.0, 0.0))\n}\n",
        &["circles_hit", "negative radius"],
    );
    run_fatal(
        "point_negative",
        "fn main() {\n    println(point_in_circle(0.0, 0.0, 0.0, 0.0, 0.0 - 1.0))\n}\n",
        &["point_in_circle", "negative radius"],
    );
    // The control: a radius of zero is legal and touches only its own centre, so
    // the guard is on the SIGN and not on "anything small".
    let out = run_ok(
        "circles_control",
        r#"
fn main() {
    println(circles_hit(0.0, 0.0, 1.0, 1.5, 0.0, 1.0))
    println(circles_hit(0.0, 0.0, 1.0, 50.0, 0.0, 1.0))
    println(point_in_circle(0.0, 0.0, 0.0, 0.0, 0.0))
    println(point_in_circle(0.1, 0.0, 0.0, 0.0, 0.0))
}
"#,
    );
    let got: Vec<&str> = out
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(got, vec!["1", "0", "1", "0"], "{out}");
}

/// The five spellings of the 2D length are one formula, and the sprite-sheet and
/// animation helpers wrap rather than answering a negative pixel offset.
#[test]
fn the_wrapping_helpers_never_answer_negative() {
    let out = run_ok(
        "wrapping_helpers",
        r#"
fn main() {
    // Five names, one formula - they were five implementations agreeing by luck.
    let a = vec2(1.0, 2.0)
    let b = vec2(4.0, 6.0)
    println(str(dist2(1.0, 2.0, 4.0, 6.0)))
    println(str(dist2d(1.0, 2.0, 4.0, 6.0)))
    println(str(a.dist(b)))
    println(str(len2d(3.0, 4.0)))
    println(str(vec2(3.0, 4.0).length()))
    println(str(dist2d_sq(1.0, 2.0, 4.0, 6.0)))

    // anim_frame on a negative elapsed time.
    println(str(anim_frame(0 - 100, 10, 4)))
    println(str(anim_frame(100, 10, 4)))
    println(str(anim_frame(0, 10, 4)))
    println(str(anim_frame(100, 0, 4)))

    // wrapi across zero, wrapf across zero.
    println(str(wrapi(0 - 1, 0, 5)))
    println(str(wrapi(7, 0, 5)))
    println(str(wrapi(3, 5, 5)))
    println(str(wrapf(0.0 - 0.25, 0.0, 1.0)))
}
"#,
    );
    let got: Vec<&str> = out
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(
        got,
        vec![
            "5.0", "5.0", "5.0", "5.0", "5.0", "25.0", // one 2D length
            // anim_frame: -100ms at 10ms a frame is tick -10, and -10 mod 4 is 2,
            // never a negative frame. 100ms is tick 10, which is also 2.
            "2", "2", "0", "0", "4", "2", "5", "0.75",
        ],
        "{out}"
    );

    // A frame index below zero has no cell, and `%` answered a NEGATIVE pixel
    // offset for it: `src_x(-1)` was -16, which reads as a source rectangle off
    // the left of the image and draws nothing.
    run_fatal(
        "sheet_negative",
        "fn main() {\n    let s = sheet(16, 16, 16)\n    println(s.src_x(0 - 1))\n}\n",
        &["SpriteSheet::src_x", "negative frame index", "-1"],
    );
    run_fatal(
        "sheet_zero_cols",
        "fn main() {\n    let s = sheet(0, 16, 16)\n}\n",
        &["sheet", "cols must be positive"],
    );
    let out = run_ok(
        "sheet_control",
        r#"
fn main() {
    let s = sheet(16, 16, 24)
    println(str(s.src_x(0)) + " " + str(s.src_y(0)))
    println(str(s.src_x(17)) + " " + str(s.src_y(17)))
}
"#,
    );
    let t = rows(&out);
    assert_eq!(t[0], vec!["0", "0"], "{out}");
    assert_eq!(t[1], vec!["16", "24"], "{out}");
}

// ---------------------------------------------------------------------------
// Strings
// ---------------------------------------------------------------------------

/// `str_repeat` is LINEAR in `n`, not quadratic.
///
/// It built the answer with `r = r + s` in a loop: n intermediate strings whose
/// lengths sum to O(n^2), every one of them interned for the life of the program.
/// n=4000 measured 6.9 ms - 22x the n=1000 cost for 4x the work.
///
/// Timed inside ONE process, as a RATIO of 4x the work, taking the MINIMUM of
/// five runs of each - a shared machine can only ever make a run slower, so the
/// minimum is the measurement and interference cannot manufacture a pass. Linear
/// predicts 4, quadratic predicts 16; the threshold is 8.
#[test]
fn str_repeat_is_linear_in_the_repeat_count() {
    let out = run_ok(
        "str_repeat_cost",
        r#"
fn best(n: i64) -> f64 {
    let mut b = 1e30
    let mut k = 0
    while k < 5 {
        let t0 = now_ms()
        let s = str_repeat("ab", n)
        let t1 = now_ms()
        // Use the result, so nothing can be optimised away.
        if len(s) != n * 2 { fatal("str_repeat length wrong") }
        b = min(b, t1 - t0)
        k = k + 1
    }
    b
}
fn main() {
    println(str(len(str_repeat("ab", 0))))
    println(str(len(str_repeat("ab", 1))))
    println(str(len(str_repeat("ab", 7))))
    println(str(str_repeat("ab", 3)))
    let small = best(2000)
    let large = best(8000)
    println("small=" + str(small) + " large=" + str(large))
}
"#,
    );
    let lines: Vec<&str> = out
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(&lines[..4], &["0", "2", "14", "ababab"], "{out}");

    let last = lines.last().expect("timing line");
    let mut small = f64::NAN;
    let mut large = f64::NAN;
    for f in last.split_whitespace() {
        if let Some(v) = f.strip_prefix("small=") {
            small = v.parse().expect("small");
        }
        if let Some(v) = f.strip_prefix("large=") {
            large = v.parse().expect("large");
        }
    }
    assert!(
        small.is_finite() && large.is_finite(),
        "no timing in {last:?}"
    );
    // A floor, so a sub-millisecond clock tick cannot make the ratio meaningless.
    let ratio = large / small.max(0.05);
    assert!(
        ratio < 8.0,
        "str_repeat cost {small} ms at n=2000 and {large} ms at n=8000 - a ratio of \
         {ratio:.1} for 4x the work. Linear is 4 and quadratic is 16, so this is \
         building n intermediate strings again, and every one of them is interned \
         for the life of the program."
    );
}

// ---------------------------------------------------------------------------
// The forwarders
// ---------------------------------------------------------------------------

/// The compatibility spellings answer exactly what the inline builtins answer.
///
/// They used to be hand-rolled comparisons, at 2.9x the marginal cost of the
/// inline form; they are one-line forwarders now, and this is what says the
/// collapse did not change a single answer.
#[test]
fn the_forwarders_answer_what_the_builtins_answer() {
    let out = run_ok(
        "forwarders",
        r#"
fn main() {
    println(str(mini(3, 7)) + " " + str(min(3, 7)))
    println(str(maxi(3, 7)) + " " + str(max(3, 7)))
    println(str(absi(0 - 4)) + " " + str(abs(0 - 4)))
    println(str(clampi(9, 0, 5)) + " " + str(clamp(9, 0, 5)))
    println(str(minf(3.5, 7.5)) + " " + str(min(3.5, 7.5)))
    println(str(maxf(3.5, 7.5)) + " " + str(max(3.5, 7.5)))
    println(str(clampf(9.0, 0.0, 5.0)) + " " + str(clamp(9.0, 0.0, 5.0)))
    println(str(saturate(9.0)) + " " + str(clamp01(9.0)))
    println(str(mixf(0.0, 10.0, 0.25)) + " " + str(lerp(0.0, 10.0, 0.25)))
    println(str(tau()) + " " + str(2.0 * pi()))
    println(str(deg2rad(180.0)) + " " + str(pi()))
    println(str(rad2deg(pi())) + " " + str(180.0))
    println(str(max3(1, 9, 5)) + " " + str(min3(1, 9, 5)))
}
"#,
    );
    let t = rows(&out);
    for (i, r) in t.iter().enumerate().take(12) {
        assert_eq!(
            r[0], r[1],
            "row {i} of the forwarder table disagrees with the builtin it forwards to:\n{out}"
        );
    }
    assert_eq!(t[12], vec!["9", "1"], "{out}");
    // tau is 2*pi to the last bit, because it IS 2*pi now and not a second literal.
    assert_eq!(t[9][0], t[9][1], "{out}");
}

// ---------------------------------------------------------------------------
// Stopwatch
// ---------------------------------------------------------------------------

/// A `Stopwatch` reading is the ENGINE's elapsed tick count, at any pacing.
///
/// Every claim below is stated against `tick_count()`, which the prelude does not
/// own, rather than against another stopwatch reading. Asking a stopwatch whether
/// a stopwatch is right is the check that cannot see the bug - this repo has paid
/// for that shape before, with a gate that pressed the dodge key by reading back
/// the number the game itself had bound.
///
/// It runs at three fixed frame times, so a frame drains one, two or three fixed
/// ticks. That is the defect class this type exists to make unspeakable: a fight
/// timer that counted on the tick but was STARTED once per frame read 59 ticks at
/// one tick per frame, 58 at two and 57 at three, all at the same tick 60.
///
/// The loops advance to a TICK, never a frame count. A loop bounded by frames
/// runs two or three times the simulation when re-paced, which would make this
/// test measure the machine instead of the prelude.
#[test]
fn a_stopwatch_reads_elapsed_ticks_at_every_pacing() {
    for dt in ["1.0 / 60.0", "1.0 / 30.0", "1.0 / 20.0"] {
        let src = format!(
            r#"
// Advance to at least `target`, and refuse to spin forever if the clock is not
// moving - a hang is the one failure a test cannot report.
fn to_tick(target: i64) {{
    let mut spins = 0
    while tick_count() < target {{
        run_systems()
        spins = spins + 1
        if spins > 100000 {{ fatal("the tick is not advancing") }}
    }}
}}

fn main() {{
    set_fixed_dt({dt})
    let mut w = stopwatch()
    println("fresh " + str(w.ticks()) + " " + str(w.running()))

    to_tick(10)
    let a = tick_count()
    w.start()
    to_tick(a + 60)
    println("running " + str(w.ticks()) + " " + str(tick_count() - a) + " " + str(w.running()))

    w.stop()
    let frozen = w.ticks()
    to_tick(tick_count() + 40)
    let after_wait = w.ticks()
    w.stop()
    println("frozen " + str(frozen) + " " + str(after_wait) + " " + str(w.ticks()) + " " + str(w.running()))

    w.resume()
    let b = tick_count()
    to_tick(b + 25)
    println("resumed " + str(w.ticks()) + " " + str(frozen + (tick_count() - b)))

    let n = w.ticks()
    println("reached " + str(w.reached(n - 1)) + " " + str(w.reached(n)) + " " + str(w.reached(n + 1)))
    println("seconds " + str(w.seconds()) + " " + str((n as f64) / tick_rate()))
}}
"#
        );
        let out = run_ok("stopwatch", &src);
        let mut got = std::collections::HashMap::new();
        for r in rows(&out) {
            got.insert(r[0].clone(), r[1..].to_vec());
        }
        let at = |k: &str| -> Vec<String> {
            got.get(k)
                .unwrap_or_else(|| panic!("dt={dt}: no `{k}` row in:\n{out}"))
                .clone()
        };

        let fresh = at("fresh");
        assert_eq!(
            (fresh[0].as_str(), fresh[1].as_str()),
            ("0", "0"),
            "dt={dt}: a fresh stopwatch must read 0 and not be running, got {fresh:?}"
        );

        let running = at("running");
        assert_eq!(
            running[0], running[1],
            "dt={dt}: the reading ({}) is not the engine's elapsed ticks ({}). A \
             reading that disagrees with tick_count() is counting something else - \
             frames, or its own increments.",
            running[0], running[1]
        );
        assert_eq!(
            running[2], "1",
            "dt={dt}: a started stopwatch is not running"
        );

        // The frozen reading must survive 40 further ticks AND a second `stop()`.
        // Without the guard in `stop`, the second call recomputes against a stale
        // origin and the reading starts climbing again after being stopped.
        let frozen = at("frozen");
        assert_eq!(
            frozen[0], frozen[1],
            "dt={dt}: the reading moved from {} to {} after the watch was stopped",
            frozen[0], frozen[1]
        );
        assert_eq!(
            frozen[0], frozen[2],
            "dt={dt}: stopping an already-stopped watch changed the reading from {} \
             to {} - `stop` is re-freezing against a stale origin",
            frozen[0], frozen[2]
        );
        assert_eq!(
            frozen[3], "0",
            "dt={dt}: a stopped stopwatch reports running"
        );

        // Resuming continues from the frozen reading. Time spent stopped is not
        // counted, which is what makes this a pause rather than a restart.
        let resumed = at("resumed");
        assert_eq!(
            resumed[0], resumed[1],
            "dt={dt}: after resume the reading is {} where the frozen reading plus \
             the ticks since resume is {} - the paused interval is being counted",
            resumed[0], resumed[1]
        );

        let reached = at("reached");
        assert_eq!(
            (
                reached[0].as_str(),
                reached[1].as_str(),
                reached[2].as_str()
            ),
            ("1", "1", "0"),
            "dt={dt}: `reached(n)` is not `ticks() >= n` - got {reached:?} for \
             (n-1, n, n+1)"
        );

        let seconds = at("seconds");
        assert_eq!(
            seconds[0], seconds[1],
            "dt={dt}: seconds() is not ticks()/tick_rate()"
        );
    }
}

// ---------------------------------------------------------------------------
// Time, and the one tick/second conversion
// ---------------------------------------------------------------------------

/// `seconds_to_ticks(s)` is the NEAREST tick count, never the truncated one.
///
/// The spec is stated in Rust, over a literal table, as "the integer nearest to
/// `s * rate`" - never by asking `ticks_to_seconds` to check its own inverse,
/// which would agree with a truncating implementation on every input where both
/// were wrong the same way.
///
/// The table is chosen around the failures truncation actually produces. At 60 Hz
/// `0.7 * 60.0` is 41.999999999999993 in binary floating point, so the obvious
/// `(s * rate) as i64` answers 41 for a value that is exactly 42 ticks. A window
/// written as "0.7 seconds" then comes out one tick short, and one caller in a
/// real game had already found this and hand-rolled `+ 0.5` beside four
/// neighbours that had not.
#[test]
fn seconds_to_ticks_rounds_to_nearest() {
    let cases: &[f64] = &[0.0, 0.1, 0.7, 1.0, 1.5, 2.0, 0.05, 0.25, 3.3, 10.0];
    let calls: String = cases
        .iter()
        .map(|s| format!("    probe({s:?})\n"))
        .collect();
    let src = format!(
        r#"
fn probe(s: f64) {{
    println(str(s) + " " + str(seconds_to_ticks(s)) + " " + str(ticks_to_seconds(seconds_to_ticks(s))))
}}
fn main() {{
    set_tick_rate(60.0)
{calls}}}
"#
    );
    let out = run_ok("seconds_to_ticks", &src);
    let table = rows(&out);
    assert_eq!(table.len(), cases.len(), "every row must answer:\n{out}");
    for r in &table {
        let s: f64 = r[0].parse().expect("s");
        let got: i64 = r[1].parse().expect("ticks");
        let back: f64 = r[2].parse().expect("seconds");
        let want = (s * 60.0).round() as i64;
        assert_eq!(
            got, want,
            "seconds_to_ticks({s}) = {got}, but the nearest tick count to \
             {s} * 60 is {want}. Truncation is one tick short on any input whose \
             product lands just under an integer."
        );
        // The inverse lands back within half a tick, which is all a rounded
        // conversion can promise and all a caller may rely on.
        assert!(
            (back - s).abs() <= 0.5 / 60.0 + 1e-12,
            "ticks_to_seconds(seconds_to_ticks({s})) = {back}, further than half a \
             tick from where it started"
        );
    }
}

/// `time()` reports the engine's clock, and reports it consistently.
///
/// Every field is checked against the builtin it is a reading of, so a snapshot
/// that quietly returned a stale or defaulted value fails. `since` is checked
/// against a tick captured in the program and subtracted in RUST.
#[test]
fn time_reads_the_engine_clock() {
    let src = r#"
component Beat { n: i64 }
system beat() stage(FixedUpdate) { for b in query<&mut Beat> { b.n = b.n + 1 } }

fn main() {
    set_tick_rate(60.0)
    set_fixed_dt(1.0 / 60.0)
    spawn(Beat { n: 0 })
    let mark = tick_count()
    let mut i = 0
    while i < 45 {
        run_systems()
        i = i + 1
    }
    let t = time()
    println("ticks " + str(t.ticks()) + " " + str(tick_count()))
    println("seconds " + str(t.seconds()) + " " + str(ticks_to_seconds(tick_count())))
    println("delta " + str(t.delta()) + " " + str(tick_delta()))
    println("rate " + str(t.rate()) + " " + str(tick_rate()))
    println("since " + str(t.since(mark)) + " " + str(mark))
    println("secsince " + str(t.seconds_since(mark)) + " " + str(ticks_to_seconds(t.since(mark))))
}
"#;
    let out = run_ok("time_reads", src);
    let mut got = std::collections::HashMap::new();
    for r in rows(&out) {
        got.insert(r[0].clone(), r[1..].to_vec());
    }
    let at = |k: &str| -> Vec<String> {
        got.get(k)
            .unwrap_or_else(|| panic!("no `{k}` row in:\n{out}"))
            .clone()
    };

    let ticks = at("ticks");
    assert_eq!(
        ticks[0], ticks[1],
        "time().ticks() is {} where tick_count() is {}",
        ticks[0], ticks[1]
    );
    let n: i64 = ticks[0].parse().expect("ticks");
    assert_eq!(
        n, 45,
        "45 frames at a pinned one-step dt advanced the clock {n} ticks"
    );

    for k in ["seconds", "delta", "rate", "secsince"] {
        let v = at(k);
        assert_eq!(v[0], v[1], "time().{k} disagrees with the builtin: {v:?}");
    }

    let since = at("since");
    let mark: i64 = since[1].parse().expect("mark");
    assert_eq!(
        since[0].parse::<i64>().expect("since"),
        n - mark,
        "time().since(mark) is not the elapsed tick count"
    );
}

// ---------------------------------------------------------------------------
// Held and Impulse
// ---------------------------------------------------------------------------

/// A `Held` reaches every tick; an `Impulse` reaches exactly one.
///
/// Run at one and at three ticks per frame with the SAME total tick count, so
/// only the frame count differs. Each assertion discriminates against the type
/// having been implemented as the other one, which is the confusion these exist
/// to make impossible:
///
/// * `Held` summed per tick is `ticks * v` at BOTH pacings. Implemented with
///   take-semantics it would be `frames * v`, so the three-ticks-per-frame case
///   would report a third of the total - the same input meaning less on a slower
///   machine.
/// * `Impulse` summed per tick is `adds * d`, one delivery per `add`. Implemented
///   without the clear it would be `ticks * d`, so a single shove would be
///   applied three times on a frame that drained three ticks.
///
/// Both expected values are computed in Rust from the frame count and the pinned
/// dt. At one tick per frame the two types behave identically, which is why this
/// runs at three and why nothing catches this class on a developer's machine.
#[test]
fn held_reaches_every_tick_and_an_impulse_reaches_one() {
    // (dt, frames) chosen so both runs cover exactly 12 ticks.
    for (dt, frames, per_frame) in [("1.0 / 60.0", 12, 1), ("3.0 / 60.0", 4, 3)] {
        let src = format!(
            r#"
component Bag {{ hold: Held<f64>, kick: Impulse, sum_h: f64, sum_k: f64, n: i64 }}

system drain() stage(FixedUpdate) {{
    for b in query<&mut Bag> {{
        b.sum_h = b.sum_h + b.hold.get()
        b.sum_k = b.sum_k + b.kick.take()
        b.n = b.n + 1
    }}
}}

fn main() {{
    set_tick_rate(60.0)
    set_fixed_dt({dt})
    spawn(Bag {{ hold: held(0.0), kick: impulse(), sum_h: 0.0, sum_k: 0.0, n: 0 }})
    let mut i = 0
    while i < {frames} {{
        for b in query<&mut Bag> {{
            b.hold.set(2.0)
            b.kick.add(5.0)
        }}
        run_systems()
        i = i + 1
    }}
    for b in query<&Bag> {{
        println("out " + str(b.n) + " " + str(b.sum_h) + " " + str(b.sum_k))
    }}
}}
"#
        );
        let out = run_ok("held_impulse", &src);
        let row = rows(&out).into_iter().next().expect("one row");
        let ticks: i64 = row[1].parse().expect("ticks");
        let sum_h: f64 = row[2].parse().expect("sum_h");
        let sum_k: f64 = row[3].parse().expect("sum_k");

        assert_eq!(
            ticks,
            frames * per_frame,
            "dt={dt}: {frames} frames at {per_frame} ticks each should be \
             {} ticks, got {ticks}",
            frames * per_frame
        );
        assert_eq!(
            sum_h,
            (ticks as f64) * 2.0,
            "dt={dt}: a Held summed once per tick is {sum_h} where ticks*v is {}. \
             A Held that is CONSUMED reaches only the first tick of each frame, so \
             the same input means less on a slower machine.",
            (ticks as f64) * 2.0
        );
        assert_eq!(
            sum_k,
            (frames as f64) * 5.0,
            "dt={dt}: an Impulse summed once per tick is {sum_k} where one delivery \
             per add is {}. More than that means it reached several ticks of one \
             frame, so a single shove is applied once per tick the frame drained.",
            (frames as f64) * 5.0
        );
    }
}

// ---------------------------------------------------------------------------
// Timer
// ---------------------------------------------------------------------------

/// A `Timer` expires after its length in TICKS, and cannot freeze.
///
/// The point of the type is that nothing has to run for it to be right, so the
/// case that matters is the one a hand-rolled countdown fails: NOTHING TICKS IT.
/// The program below never runs a system that touches the timer after starting
/// it - the clock simply advances - and the timer must still expire. A field
/// decremented by a system that stopped running stays frozen at whatever it last
/// held, which is how corpses went on deflecting the player forever.
///
/// Run at one and three ticks per frame, with expectations computed in Rust from
/// the frame count and the pinned dt, never from another clock reading.
#[test]
fn a_timer_expires_on_the_tick_with_nothing_ticking_it() {
    for (dt, frames, per_frame) in [("1.0 / 60.0", 12, 1), ("3.0 / 60.0", 4, 3)] {
        // Length 7 of the 12 ticks, so it expires PART WAY: a timer that only
        // passed because the run ended after it would prove nothing.
        let src = format!(
            r#"
component Beat {{ n: i64 }}
system beat() stage(FixedUpdate) {{ for b in query<&mut Beat> {{ b.n = b.n + 1 }} }}

fn main() {{
    set_tick_rate(60.0)
    set_fixed_dt({dt})
    spawn(Beat {{ n: 0 }})
    let mut t = timer(7)
    println("idle " + str(t.running()) + " " + str(t.done()) + " " + str(t.left()))
    t.start()
    println("started " + str(t.running()) + " " + str(t.done()) + " " + str(t.left()))
    let mut i = 0
    while i < {frames} {{
        run_systems()
        i = i + 1
    }}
    println("after " + str(tick_count()) + " " + str(t.running()) + " " + str(t.done())
        + " " + str(t.elapsed()) + " " + str(t.left()))
    t.cancel()
    println("cancelled " + str(t.running()) + " " + str(t.done()) + " " + str(t.left()))
    // at_least EXTENDS and never shortens.
    // A ZERO-LENGTH timer that was never started is still IDLE. The guard in
    // `done` is only load-bearing here: at any other length an unstarted timer
    // reads not-done by accident, because 0 elapsed is below it.
    let mut z = timer(0)
    println("zero " + str(z.running()) + " " + str(z.done()) + " " + str(z.fraction()))
    let mut h = timer(0)
    h.start_for(4)
    h.at_least(2)
    let short = h.left()
    h.at_least(9)
    println("atleast " + str(short) + " " + str(h.left()))
}}
"#
        );
        let out = run_ok("timer", &src);
        let mut got = std::collections::HashMap::new();
        for r in rows(&out) {
            got.insert(r[0].clone(), r[1..].to_vec());
        }
        let at = |k: &str| -> Vec<String> {
            got.get(k)
                .unwrap_or_else(|| panic!("dt={dt}: no `{k}` row in:\n{out}"))
                .clone()
        };

        assert_eq!(
            at("idle"),
            vec!["0", "0", "0"],
            "dt={dt}: a timer that was never started must be neither running nor \
             done. Collapsing idle into done fires things once at startup."
        );
        assert_eq!(
            at("started"),
            vec!["1", "0", "7"],
            "dt={dt}: a just-started timer of length 7 must be running with 7 left"
        );

        let after = at("after");
        let ticks: i64 = after[0].parse().expect("ticks");
        assert_eq!(
            ticks,
            frames * per_frame,
            "dt={dt}: {frames} frames at {per_frame} ticks each is {} ticks",
            frames * per_frame
        );
        // 12 ticks against a length of 7: expired, with NOTHING having ticked it.
        assert_eq!(
            (after[1].as_str(), after[2].as_str()),
            ("0", "1"),
            "dt={dt}: after {ticks} ticks a 7-tick timer is not done. Nothing in \
             that program touches the timer after starting it, which is exactly \
             the case a decrement-driven countdown gets wrong when the system \
             feeding it stops running."
        );
        // ONE LESS THAN THE TICK COUNT, and that is the contract rather than a
        // discrepancy: this timer is armed in `main`, which is a FRAME, so
        // `start_for` defers it to the next tick. After `ticks` ticks it has been
        // counting for `ticks - 1` of them. Asserting equality here would be
        // asserting that the deferral does not happen.
        assert_eq!(
            after[3],
            (ticks - 1).to_string(),
            "dt={dt}: elapsed is not one behind the engine's tick count. A timer \
             armed from a frame begins at the NEXT tick; if these are equal the \
             deferral has stopped and every buffered input is a tick short."
        );
        assert_eq!(
            after[4], "0",
            "dt={dt}: an expired timer must report 0 left"
        );

        assert_eq!(
            at("cancelled"),
            vec!["0", "0", "0"],
            "dt={dt}: a cancelled timer must be idle - neither running nor done"
        );
        // The edge the `done` guard actually exists for. At length 7 an unstarted
        // timer reads not-done by accident (0 elapsed is below 7); at length ZERO
        // only the guard prevents it claiming to have finished before it began.
        assert_eq!(
            at("zero"),
            vec!["0", "0", "1.0"],
            "dt={dt}: a zero-length timer that was never started reports done. It \
             has not begun, so it cannot have finished - and something wired to \
             its expiry would fire once at startup for no findable reason. \
             (fraction is 1 by definition: a zero-length span is over, not a \
             division by zero.)"
        );
        // 4 started, then at_least(2) must NOT shorten it; at_least(9) extends.
        assert_eq!(
            at("atleast"),
            vec!["4", "9"],
            "dt={dt}: at_least shortened a timer. Two hits landing together hold \
             for the LONGER of the two, which is the whole reason it exists."
        );
    }
}

/// A timer gets its whole budget whichever clock armed it.
///
/// A frame runs BETWEEN ticks, so `tick_count()` read there is the last tick that
/// COMPLETED, and a length armed with that origin is already one tick old when
/// the first fixed system sees it. Armed INSIDE a step it is not.
///
/// The two cases are genuinely different and each is wrong in the other place, so
/// there is no default to pick: always deferring would make a tick-armed timer
/// start a tick late AND run a tick long, and tick-armed is the common case. The
/// caller cannot decide either - `sim::hit_foe_of` in a real game is reached from
/// a fixed system AND from a script's frame loop, so the same call site has both
/// answers.
///
/// So `start_for` asks `in_fixed_step()`, which only the runtime can answer, and
/// this asserts what the caller actually wants: FOUR ticks of running from both.
/// It replaces a test that asserted 3 against 4 and treated the difference as a
/// fact of life.
#[test]
fn a_timer_gets_its_whole_budget_whichever_clock_armed_it() {
    let src = r#"
component Seen { framed: i64, ticked: i64 }
component Arm { a: Timer, b: Timer }
component Trigger { done: i64 }

system arm_inside() stage(FixedUpdate) {
    for t in query<&mut Trigger> {
        if t.done == 0 {
            for x in query<&mut Arm> {
                x.b.start_for(4)
            }
            t.done = 1
        }
    }
}

system watch() stage(FixedUpdate) after(arm_inside) {
    for s in query<&mut Seen> {
        for x in query<&Arm> {
            if x.a.running() == 1 { s.framed = s.framed + 1 }
            if x.b.running() == 1 { s.ticked = s.ticked + 1 }
        }
    }
}

fn main() {
    set_tick_rate(60.0)
    set_fixed_dt(1.0 / 60.0)
    spawn(Seen { framed: 0, ticked: 0 })
    spawn(Arm { a: timer(4), b: timer(4) })
    spawn(Trigger { done: 0 })
    for x in query<&mut Arm> {
        x.a.start_for(4)
    }
    let mut i = 0
    while i < 8 {
        run_systems()
        i = i + 1
    }
    for s in query<&Seen> {
        println("seen " + str(s.framed) + " " + str(s.ticked))
    }
}
"#;
    let out = run_ok("whole_budget", src);
    let row = rows(&out).into_iter().next().expect("a row");
    let framed: i64 = row[1].parse().expect("framed");
    let ticked: i64 = row[2].parse().expect("ticked");
    assert_eq!(
        ticked, 4,
        "a 4-tick timer armed INSIDE a fixed step was seen running on {ticked} ticks. If this is 5, the runtime thinks no step is running and every tick-armed duration now starts late and runs long."
    );
    assert_eq!(
        framed, 4,
        "a 4-tick timer armed from a FRAME was seen running on {framed} ticks. If this is 3 the deferral stopped happening, and every buffered input is one tick short again."
    );
}

/// A PAUSED timer is not a cancelled one, and neither is running or done.
///
/// The distinction is the whole reason `Timer` carries `armed`: both stop the
/// inner stopwatch, so without it they would be one state. It is a real
/// requirement rather than a tidy one - a boss's attack gap counts down only
/// between moves, and a micro-staggered boss's gap is frozen. A length that
/// elapsed against the tick regardless would have bosses coming out of a stagger
/// and attacking sooner.
///
/// The claim is stated as TICKS THE TIMER WAS SEEN RUNNING BY A FIXED SYSTEM,
/// which is the only thing a gap cares about, and the paused stretch is twice as
/// long as the running one so a timer that ignored the pause could not pass by
/// coincidence.
#[test]
fn a_paused_timer_holds_and_a_cancelled_one_is_gone() {
    let src = r#"
component Seen { p: i64, c: i64 }
component Two { paused: Timer, cancelled: Timer }

system watch() stage(FixedUpdate) {
    for s in query<&mut Seen> {
        for t in query<&Two> {
            if t.paused.running() == 1 { s.p = s.p + 1 }
            if t.cancelled.running() == 1 { s.c = s.c + 1 }
        }
    }
}

fn step(n: i64) {
    let mut i = 0
    while i < n { run_systems(); i = i + 1 }
}

fn main() {
    set_tick_rate(60.0)
    set_fixed_dt(1.0 / 60.0)
    spawn(Seen { p: 0, c: 0 })
    spawn(Two { paused: timer(6), cancelled: timer(6) })
    // Armed BETWEEN ticks, exactly as a frame does. `start_for` asks the engine
    // and defers by one, which is why the totals below come out whole - this
    // measured 5 before that existed, because elapsed 0 never happened.
    for t in query<&mut Two> { t.paused.start_for(6); t.cancelled.start_for(6) }
    step(2)
    for t in query<&mut Two> { t.paused.pause(); t.cancelled.cancel() }
    // A long stretch with both stopped: neither may be seen running.
    println("held " + str(held_p()) + " " + str(held_c()))
    step(8)
    for t in query<&mut Two> { t.paused.resume(); t.cancelled.resume() }
    step(8)
    for s in query<&Seen> { println("seen " + str(s.p) + " " + str(s.c)) }
}

fn held_p() -> i64 {
    let mut v = 0
    for t in query<&Two> { v = t.paused.paused() * 10 + t.paused.done() }
    v
}

fn held_c() -> i64 {
    let mut v = 0
    for t in query<&Two> { v = t.cancelled.paused() * 10 + t.cancelled.done() }
    v
}
"#;
    let out = run_ok("timer_pause", src);
    let mut got = std::collections::HashMap::new();
    for r in rows(&out) {
        got.insert(r[0].clone(), r[1..].to_vec());
    }
    let held = got.get("held").expect("held row");
    assert_eq!(
        held[0], "10",
        "a paused timer must report paused=1 and done=0 (got {}). Paused is not \
         finished - it has not started counting again.",
        held[0]
    );
    assert_eq!(
        held[1], "0",
        "a CANCELLED timer must report paused=0 and done=0 (got {}) - it is idle, \
         not merely stopped. If this equals the paused reading the two states have \
         collapsed into one.",
        held[1]
    );

    let seen = got.get("seen").expect("seen row");
    assert_eq!(
        seen[0], "6",
        "a 6-tick timer paused after 2 ticks and resumed 8 later was seen running \
         on {} ticks, not 6. If it is 2 the pause never resumed; if it is 10 the \
         pause did not hold and the paused stretch elapsed against the tick - the \
         bug that would have bosses attacking sooner out of a stagger.",
        seen[0]
    );
    assert_eq!(
        seen[1], "2",
        "a CANCELLED timer was seen running on {} ticks after cancellation, not \
         the 2 it managed before. `resume` must not revive a cancelled timer.",
        seen[1]
    );
}

/// AN ASK IS SPENT EXACTLY ONCE, and expires rather than firing late.
///
/// The mechanism every action game rediscovers: a press happens at a frame
/// instant, a frame runs zero, one or several times per tick, and the press must
/// reach exactly one tick. A bool set by the frame and cleared by the tick fails
/// in both directions - a frame that drained no tick loses it when the next
/// frame overwrites, and a frame that ran twice applies it twice.
///
/// This lived in a game first, where a jump had no buffer at all and a swing
/// applied immediately when the body was free and through a queue when it was
/// busy, so which CLOCK threw it depended on what the body was doing. It is not
/// a fact about that game, so it is here.
#[test]
fn an_ask_is_spent_exactly_once_and_then_expires() {
    let src = r#"
const ASK_SWING: i64 = 0
const ASK_DRINK: i64 = 1

component Player { asks: Asks, swings: i64 }

system drain() stage(FixedUpdate) {
    for p in query<&mut Player> {
        if p.asks.take(ASK_SWING) == 1 { p.swings = p.swings + 1 }
    }
}

fn step(n: i64) {
    let mut i = 0
    while i < n { run_systems(); i = i + 1 }
}

fn swings() -> i64 {
    let mut v = 0
    for p in query<&Player> { v = p.swings }
    v
}

fn main() {
    set_tick_rate(60.0)
    set_fixed_dt(1.0 / 60.0)
    spawn(Player { asks: asks(), swings: 0 })

    // Armed BETWEEN ticks, exactly as a frame does.
    for p in query<&mut Player> { p.asks.ask(ASK_SWING, 6) }
    println("armed " + str(live(ASK_SWING)) + " " + str(swings()))

    // ONE tick takes it, and only one - the second must not see it again.
    step(1)
    println("taken " + str(swings()) + " " + str(live(ASK_SWING)))
    step(4)
    println("still " + str(swings()))

    // A DIFFERENT slot is untouched by all of that.
    println("other " + str(live(ASK_DRINK)))

    // AND IT EXPIRES rather than firing late: asked for, never drained inside
    // its window, then gone.
    for p in query<&mut Player> { p.asks.ask(ASK_DRINK, 3) }
    step(9)
    println("expired " + str(live(ASK_DRINK)))
}

fn live(k: i64) -> i64 {
    let mut v = 0
    for p in query<&Player> { v = p.asks.live(k) }
    v
}
"#;
    let out = run_ok("asks", src);
    let mut got = std::collections::HashMap::new();
    for r in rows(&out) {
        got.insert(r[0].clone(), r[1..].to_vec());
    }
    let armed = got.get("armed").expect("armed row");
    assert_eq!(
        (armed[0].as_str(), armed[1].as_str()),
        ("1", "0"),
        "an ask armed from a frame must be LIVE and must not have fired yet (got {armed:?})"
    );
    let taken = got.get("taken").expect("taken row");
    assert_eq!(
        (taken[0].as_str(), taken[1].as_str()),
        ("1", "0"),
        "one tick must spend the ask exactly once and leave it dead (got {taken:?})"
    );
    assert_eq!(
        got.get("still").expect("still row")[0],
        "1",
        "four more ticks must not re-take a spent ask - that is the double-apply \
         this exists to prevent"
    );
    assert_eq!(
        got.get("other").expect("other row")[0],
        "0",
        "slots are independent: arming one ask must not arm another"
    );
    assert_eq!(
        got.get("expired").expect("expired row")[0],
        "0",
        "an ask nobody drained inside its window must EXPIRE - a press that fires \
         half a second late is a press the player has decided against"
    );
}

/// A GENERIC STRUCT REACHING A COMPONENT, at two instantiations, built by a
/// generic function, from a const and from a negative literal.
///
/// One program, four monomorphizer defects - every one of which let a program
/// pass `aurorac check` and then fail to compile, which is rule 16's exact
/// failure mode:
///
/// 1. `infer_struct_args` was handed an EMPTY variable map, so `held<T>(v: T) ->
///    Held<T> { Held { v: v } }` could not infer `T` from its own parameter. The
///    literal kept its generic name: "unknown struct `Held` in JIT".
/// 2. `rewrite_item` rewrote types in `Fn`, `Const` and `Impl` and NOT in
///    `Struct`/`Component`, so a field declared `Held<f64>` kept that spelling
///    and `b.face.set(v)` looked for `Held::set` - a method on a type that is
///    never compiled, because what IS compiled is `Held$f64`.
/// 3. `guess_type` had no arm for binary arithmetic. Aurora has NO UNARY MINUS,
///    so every negative literal in a real tree is `0 - 1` - the generic resolved
///    for `held(7)` and failed for `held(0 - 1)`.
/// 4. `guess_type` resolved a bare identifier through the LOCALS only, and a
///    module `const` is not one, so `held(HEADING)` inferred nothing while
///    `held(0.0)` beside it worked.
///
/// Each was found by the next one hiding behind it, which is why they are one
/// test: fix any three and this program still refuses to run.
#[test]
fn a_generic_struct_reaches_a_component_at_two_instantiations() {
    let src = r#"
const HEADING: f64 = 0.25

component Carcass { face: Held<f64>, handle: Held<i64> }

system settle() stage(FixedUpdate) {
    for c in query<&mut Carcass> { c.handle.set(c.handle.get() + 1) }
}

fn main() {
    set_tick_rate(60.0)
    set_fixed_dt(1.0 / 60.0)
    // A const and a NEGATIVE literal, through the same generic constructor.
    spawn(Carcass { face: held(HEADING), handle: held(0 - 1) })
    let mut f = 0.0
    let mut h = 0
    for c in query<&Carcass> { f = c.face.get(); h = c.handle.get() }
    println("born " + str(f) + " " + str(h))
    run_systems()
    for c in query<&Carcass> { h = c.handle.get() }
    // The METHOD on the second instantiation, called from a system.
    println("ticked " + str(h))
    for c in query<&mut Carcass> { c.face.set(1.5) }
    for c in query<&Carcass> { f = c.face.get() }
    println("restated " + str(f))
}
"#;
    let out = run_ok("generic_component", src);
    let mut got = std::collections::HashMap::new();
    for r in rows(&out) {
        got.insert(r[0].clone(), r[1..].to_vec());
    }
    let born = got.get("born").expect("born row");
    assert_eq!(
        (born[0].as_str(), born[1].as_str()),
        ("0.25", "-1"),
        "a generic constructor must take a const AND a negative literal (got {born:?})"
    );
    assert_eq!(
        got.get("ticked").expect("ticked row")[0],
        "0",
        "a method on the i64 instantiation, called from a fixed system, must run - \
         this is the arm that failed with `method Held::set not compiled`"
    );
    assert_eq!(
        got.get("restated").expect("restated row")[0],
        "1.5",
        "and the f64 instantiation in the SAME component must be independent of it"
    );
}

/// A generic's type argument may be an ARRAY - the fifth bug of the family above.
///
/// Monomorphization keys every specialization on a type-argument NAME STRING
/// (`Inst`, `Wanted` and `mangle` all speak in strings), and `type_head` answered
/// `None` for anything that is not a path. So an array argument was never named,
/// never specialized and never emitted, and `held([1, 2, 3])` failed with
/// "cannot find function `held`" on a program `aurorac check` had just passed -
/// the checker resolves the generic perfectly well; only the monomorphizer could
/// not name the type. The module's own doc comment had carried the admission from
/// the start: "Traits and array-of-`T` fields remain future work."
///
/// It behaved exactly like its four predecessors - THREE passes each had to learn
/// the same thing, and each half looked like a whole fix because the error MOVED
/// rather than going away: naming the type in `type_head` got as far as
/// "unknown struct `Held` in JIT", which is bug 1's symptom arriving one step
/// later, and `param_types` not recording an array parameter was why.
///
/// The three-length spread is the point: `[i64; 2]`, `[i64; 3]` and a nested
/// `[[i64; 2]; 2]` are three DIFFERENT types, and one name shared between any two
/// of them would mean one reading the other's storage.
#[test]
fn a_generic_takes_an_array_argument() {
    let src = r#"
component Kit { held: Held<[i64; 3]>, pair: Held<[i64; 2]> }

system bump() stage(FixedUpdate) {
    for k in query<&mut Kit> {
        let a = k.held.get()
        k.held.set([a[0] + 1, a[1], a[2]])
    }
}

fn main() {
    set_tick_rate(60.0)
    set_fixed_dt(1.0 / 60.0)
    spawn(Kit { held: held([7, 8, 9]), pair: held([0 - 1, 4]) })
    let mut a = [0, 0, 0]
    let mut p = [0, 0]
    for k in query<&Kit> { a = k.held.get(); p = k.pair.get() }
    println("born " + str(a[0]) + " " + str(a[2]) + " " + str(p[0]) + " " + str(p[1]))
    run_systems()
    for k in query<&Kit> { a = k.held.get() }
    println("bumped " + str(a[0]) + " " + str(a[1]))
    let n = held([[1, 2], [3, 4]])
    let m = n.get()
    println("nested " + str(m[1][0]))
}
"#;
    let out = run_ok("generic_over_array", src);
    let mut got = std::collections::HashMap::new();
    for r in rows(&out) {
        got.insert(r[0].clone(), r[1..].to_vec());
    }
    let born = got.get("born").expect("born row");
    assert_eq!(
        (
            born[0].as_str(),
            born[1].as_str(),
            born[2].as_str(),
            born[3].as_str()
        ),
        ("7", "9", "-1", "4"),
        "a component field `Held<[i64; 3]>` beside a `Held<[i64; 2]>` - two array \
         lengths are two types (got {born:?})"
    );
    assert_eq!(
        got.get("bumped").expect("bumped row")[0],
        "8",
        "the METHOD on an array instantiation, called from a fixed system"
    );
    assert_eq!(
        got.get("bumped").expect("bumped row")[1],
        "8",
        "and the elements it did not touch must survive the set"
    );
    assert_eq!(
        got.get("nested").expect("nested row")[0],
        "3",
        "`[[i64; 2]; 2]` must not collide with `[i64; 2]`"
    );
}

/// `Once` - the one-off ABSOLUTE statement, and why neither other mailbox does.
///
/// The prelude carries a value from the frame to the tick in one of three ways,
/// and until now only two existed. A `Held` is never consumed, so a placement
/// stated once would be re-applied by every later tick and a body would spring
/// back to it forever. An `Impulse` accumulates, so two placements in one frame
/// would sum into a coordinate neither caller asked for - and the `Impulse` doc
/// listed "a teleport" as an example of itself, which was wrong for exactly that
/// reason.
///
/// So the three cases are asserted TOGETHER, in one program, over the same
/// value: restated-and-never-consumed, summed-and-consumed, and
/// last-wins-and-consumed are three different numbers, and a type that behaved
/// like its neighbour would print one of theirs.
///
/// The engine drains a variable number of fixed ticks per frame, so "exactly one
/// tick" is asserted by running `run_systems` TWICE and requiring the second
/// pass to find nothing - the failure that only appears off the developer's
/// machine, where a frame drains two ticks instead of one.
#[test]
fn once_is_absolute_and_consumed() {
    let src = r#"
component Post { spot: Once<[f64; 2]>, lift: Once<f64>, tally: i64 }

system land() stage(FixedUpdate) {
    for p in query<&mut Post> {
        if p.spot.pending() == 1 {
            let at = p.spot.take()
            p.tally = p.tally + 1
            println("landed " + str(at[0]) + " " + str(at[1]))
        }
    }
}

fn main() {
    set_tick_rate(60.0)
    set_fixed_dt(1.0 / 60.0)
    spawn(Post { spot: once([0.0, 0.0]), lift: once(0.0), tally: 0 })

    // NOTHING PENDING is not the same as a value of zero. A box nobody armed
    // must not be applied at all - that is the whole difference from a `Held`.
    run_systems()
    for p in query<&Post> { println("quiet " + str(p.tally)) }

    // TWO statements before any tick. The LAST is the true one; an Impulse
    // would have summed them to 12 8.
    for p in query<&mut Post> {
        p.spot.put([3.0, 2.0])
        p.spot.put([9.0, 6.0])
    }
    run_systems()
    // And a SECOND drain of the same frame finds nothing: consumed means once.
    run_systems()
    for p in query<&Post> { println("applied " + str(p.tally)) }

    // A different instantiation on the same component is independent, and a
    // scalar one works as well as the array.
    for p in query<&mut Post> { p.lift.put(1.5) }
    let mut got = 0.0
    let mut had = 0
    for p in query<&mut Post> {
        had = p.lift.pending()
        got = p.lift.take()
    }
    println("lift " + str(had) + " " + str(got))
    let mut after = 0
    for p in query<&Post> { after = p.lift.pending() }
    println("spent " + str(after))
}
"#;
    let out = run_ok("once_mailbox", src);
    let mut got = std::collections::HashMap::new();
    for r in rows(&out) {
        got.insert(r[0].clone(), r[1..].to_vec());
    }
    assert_eq!(
        got.get("quiet").expect("quiet row")[0],
        "0",
        "an unarmed Once must not be applied - that is the difference from Held"
    );
    let landed = got.get("landed").expect("landed row");
    assert_eq!(
        (landed[0].as_str(), landed[1].as_str()),
        ("9.0", "6.0"),
        "LAST WINS: an Impulse would have summed the two statements (got {landed:?})"
    );
    assert_eq!(
        got.get("applied").expect("applied row")[0],
        "1",
        "applied exactly once across TWO drains of the same frame"
    );
    assert_eq!(
        got.get("lift").expect("lift row"),
        &vec!["1".to_string(), "1.5".to_string()],
        "a scalar instantiation on the same component, independent of the array one"
    );
    assert_eq!(
        got.get("spent").expect("spent row")[0],
        "0",
        "and taking it disarms it"
    );
}
