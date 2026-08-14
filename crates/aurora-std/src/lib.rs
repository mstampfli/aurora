//! The Aurora standard library — a prelude written in Aurora, appended to every
//! program. It is plain Aurora source (so it compiles natively like user code)
//! and is added *after* the user's source, leaving user line numbers intact for
//! diagnostics and the debugger.
//!
//! **Place in the graph.** Sits on `parser`, `check`, `typeck`; its text is appended to every program.
//!
//! **Never.** Never contains anything a game could not have written itself - it is Aurora source, not a back door into the host.
//!
//! **Never a second implementation of anything.** Where a builtin already does
//! the job, the prelude function is a one-line forwarder to it and not a
//! hand-rolled copy - `min`/`max`/`abs`/`clamp` are polymorphic INLINE builtins
//! over both `i64` and `f64`, and the hand-rolled `maxi` they replaced measured
//! 6.4-8.3 ms of marginal work over 20M iterations against 2.2-2.9 ms for the
//! inline form. There is ONE integer remainder (`modp`), ONE float remainder
//! (`fmodp`), ONE 2D length (`len2d_sq`), ONE rectangle hit test
//! (`Rect::contains`) and ONE bounded list (`List<T>`); everything else with those
//! shapes forwards to them.
//!
//! **Contracts abort, they do not invent a value.** A list read past its length,
//! a grid coordinate off the grid, a negative radius or a factorial that overflows
//! all end in `fatal(..)` naming the offending value and the bound. Each one of
//! those used to answer 0, or a mirrored index, or a live cell belonging to
//! somebody else. Every guard is written `if bad { fatal(..) }` and never
//! `assert_msg(ok, ..)`, because `assert_msg`'s message argument is evaluated
//! eagerly - it would build and intern a string on every passing access.
//!
//! **It is tested by RUNNING.** `crates/aurorac/tests/stdlib_behaviour.rs` compiles
//! and runs the prelude through the real native backend; the test below only
//! parses and type-checks it, which is how `modp` shipped mirroring every negative
//! input. `crates/aurora-std/tests/documented.rs` is the ratchet that keeps every
//! name here documented in `docs/04-stdlib-and-builtins.md`.

/// The prelude source, appended to every compiled program.
pub const PRELUDE: &str = r#"
// ---- Aurora standard library (auto-included) --------------------------------

// ============================================================================
// Scalar helpers
// ============================================================================
//
// `min`, `max`, `abs` and `clamp` are POLYMORPHIC INLINE BUILTINS over both i64
// and f64 - the backend emits the comparison in place, with no call. The `*i` and
// `*f` spellings below exist because game code and older Aurora programs use them;
// each is a forwarder, never a second implementation.
//
// Contract for every clamp spelling: `lo <= hi`. With `lo > hi` the builtin
// answers `hi`, which is a caller bug either way.
fn mini(a: i64, b: i64) -> i64 { min(a, b) }
fn maxi(a: i64, b: i64) -> i64 { max(a, b) }
fn absi(a: i64) -> i64 { abs(a) }
fn clampi(x: i64, lo: i64, hi: i64) -> i64 { clamp(x, lo, hi) }
fn minf(a: f64, b: f64) -> f64 { min(a, b) }
fn maxf(a: f64, b: f64) -> f64 { max(a, b) }
fn clampf(x: f64, lo: f64, hi: f64) -> f64 { clamp(x, lo, hi) }
fn saturate(x: f64) -> f64 { clamp(x, 0.0, 1.0) }
fn clamp01(x: f64) -> f64 { clamp(x, 0.0, 1.0) }

fn lerp(a: f64, b: f64, t: f64) -> f64 { a + (b - a) * t }
fn mixf(a: f64, b: f64, t: f64) -> f64 { lerp(a, b, t) }
fn signf(x: f64) -> f64 { if x > 0.0 { 1.0 } else { if x < 0.0 { 0.0 - 1.0 } else { 0.0 } } }
fn signi(x: i64) -> i64 { if x > 0 { 1 } else { if x < 0 { 0 - 1 } else { 0 } } }
fn fract(x: f64) -> f64 { x - floor(x) }
fn stepf(edge: f64, x: f64) -> f64 { if x < edge { 0.0 } else { 1.0 } }
fn smoothstep(t: f64) -> f64 {
    let c = clamp(t, 0.0, 1.0)
    c * c * (3.0 - 2.0 * c)
}
// Move `cur` toward `target` by at most `step`.
fn approach(cur: f64, target: f64, step: f64) -> f64 {
    if cur < target { min(cur + step, target) } else { max(cur - step, target) }
}
fn max3(a: i64, b: i64, c: i64) -> i64 { max(a, max(b, c)) }
fn min3(a: i64, b: i64, c: i64) -> i64 { min(a, min(b, c)) }

// ============================================================================
// The two remainders
// ============================================================================
//
// Aurora's `%` - which works on BOTH i64 and f64 - truncates toward zero, so it
// answers a NEGATIVE remainder for a negative left operand: `(0-1) % 5` is -1 and
// `(0.0-1.0) % 5.0` is -1.0. A remainder used as an index, a frame number or a
// cell must be in [0, m). These two are the only place in the prelude that folds
// one, and everything that needs a wrap (`wrapi`, `wrapf`, `anim_frame`,
// `SpriteSheet::src_x`, `angle_delta`) goes through them rather than writing `%`.
//
// Here rather than in a game, because two modules of poly-souls had written it -
// its animation controller keying a pose, and its rules cycling a resident's
// gestures - and neither could import the other: the animator may not be a
// dependency of the simulation. A shared arithmetic helper with no home is how
// one implementation becomes two that agree by luck. That is exactly what
// happened to the first version of this function: it folded with `abs()`, which
// MIRRORS a cycle rather than wrapping it, so `modp(-1, 5)` was 1 where 4 is the
// only right answer, and at `i64::MIN` it returned a NEGATIVE positive-remainder.

// The positive remainder of `v` modulo `m`: the unique `r` with `0 <= r < m` and
// `m` dividing `v - r`. Correct at every magnitude including `i64::MIN`, because
// `v - m * (v / m)` never overflows: its magnitude is below `m`.
//
// `m <= 0` has no positive remainder, and aborts. `fmodp` agrees.
fn modp(v: i64, m: i64) -> i64 {
    if m <= 0 {
        fatal("modp: modulus must be positive, got " + str(m))
    }
    let r = v - m * (v / m)
    if r < 0 { r + m } else { r }
}

// The positive floating remainder of `a` modulo `m`, in [0, m).
//
// Built on the FLOAT `%`, which is an exact `fmod`, so the answer is congruent to
// `a` at every magnitude - `fmodp(-1e30, 7.0)` is 2.0, which is the true
// remainder, and `fmodp(1e18, tau())` is a real angle rather than zero.
//
// Two implementations were rejected on measurement, and both look right:
//   `(a / m) as i64` SATURATES at i64::MAX, so `fmodp(1e30, 1.0)` answered
//     9.99999999990776e29 - outside [0, 1) by thirty orders of magnitude.
//   `a - floor(a/m)*m` stays IN RANGE but loses the congruence to catastrophic
//     cancellation once `a/m` passes 2^53: it answered 0.0 for (-1e30, 7.0),
//     where 2.0 is the remainder. In range and wrong is the harder bug to see.
//
// The fold can still round up to exactly `m` for a tiny negative `a`, which is the
// one value the half-open range excludes, so that case folds to 0.
fn fmodp(a: f64, m: f64) -> f64 {
    if m <= 0.0 {
        fatal("fmodp: modulus must be positive, got " + str(m))
    }
    let t = a % m
    let r = if t < 0.0 { t + m } else { t }
    if r < 0.0 or r >= m { 0.0 } else { r }
}

// Wrap `x` into the half-open range [lo, hi). An empty or inverted range answers
// `lo`, because there is no value in it to answer with.
//
// Contract: `x - lo` must not overflow, which is the same condition as the range
// being expressible at all.
fn wrapi(x: i64, lo: i64, hi: i64) -> i64 {
    let span = hi - lo
    if span <= 0 { return lo }
    lo + modp(x - lo, span)
}
fn wrapf(x: f64, lo: f64, hi: f64) -> f64 {
    let r = hi - lo
    if r <= 0.0 { lo } else { lo + fmodp(x - lo, r) }
}

// ============================================================================
// Integer math with checked overflow
// ============================================================================
//
// Aurora wraps integer overflow silently (measured). A wrapped factorial or power
// is not a large number, it is an arbitrary one - `factorial(21)` used to answer
// -4249290049419214848 - so the operations whose whole job is to grow check first
// and abort naming both operands.

fn i64_max() -> i64 { 9223372036854775807 }
fn i64_min() -> i64 { 0 - 9223372036854775807 - 1 }

// 1 if `a * b` would leave the i64 range, else 0. Pure, and it never performs the
// multiplication it is asked about, so it cannot itself overflow. The `-1` cases
// are peeled off first because `i64_min() / -1` is the one division that traps.
fn imul_would_overflow(a: i64, b: i64) -> i64 {
    if a == 0 or b == 0 { return 0 }
    // Written as two statements rather than `if .. { return 1 } else { return 0 }`
    // on purpose: an if/else BOTH of whose arms diverge, used as a statement, is
    // "diverging branch where a value is required" in the backend - a program
    // that passes `check` and refuses to lower.
    if a == 0 - 1 {
        if b == i64_min() { return 1 }
        return 0
    }
    if b == 0 - 1 {
        if a == i64_min() { return 1 }
        return 0
    }
    if a > 0 {
        if b > 0 {
            if a > i64_max() / b { 1 } else { 0 }
        } else {
            if b < i64_min() / a { 1 } else { 0 }
        }
    } else {
        if b > 0 {
            if a < i64_min() / b { 1 } else { 0 }
        } else {
            if a < i64_max() / b { 1 } else { 0 }
        }
    }
}

// `a * b`, or an abort naming both. The checked multiply every growing operation
// below is built on.
fn imul(a: i64, b: i64) -> i64 {
    if imul_would_overflow(a, b) == 1 {
        fatal("integer overflow: " + str(a) + " * " + str(b))
    }
    a * b
}

// `base` to the power `exp`, by binary exponentiation: O(log exp) multiplies
// rather than O(exp). Aborts on a negative exponent (not an integer) and on
// overflow. The final squaring is skipped when it cannot be used, so
// `ipow(2, 62)` succeeds instead of overflowing on a value it would discard.
fn ipow(base: i64, exp: i64) -> i64 {
    if exp < 0 {
        fatal("ipow: negative exponent " + str(exp))
    }
    let mut r = 1
    let mut b = base
    let mut e = exp
    while e > 0 {
        if modp(e, 2) == 1 { r = imul(r, b) }
        e = e / 2
        if e > 0 { b = imul(b, b) }
    }
    r
}

// `n!`. Aborts on a negative input and on overflow, which starts at 21.
fn factorial(n: i64) -> i64 {
    if n < 0 {
        fatal("factorial: negative input " + str(n))
    }
    let mut r = 1
    let mut i = 2
    while i <= n {
        r = imul(r, i)
        i = i + 1
    }
    r
}

// The greatest common divisor of |a| and |b|; gcd(0, 0) is 0.
//
// Aborts at `i64::MIN`, whose absolute value is not an i64 - the alternative is a
// negative "absolute value" fed into a loop that assumes it is positive.
fn gcd(a: i64, b: i64) -> i64 {
    if a == i64_min() or b == i64_min() {
        fatal("gcd: i64::MIN has no representable absolute value")
    }
    let mut x = abs(a)
    let mut y = abs(b)
    while y != 0 {
        let t = y
        y = x - (x / y) * y
        x = t
    }
    x
}

// The least common multiple. Aborts on overflow rather than wrapping.
fn lcm(a: i64, b: i64) -> i64 {
    if a == 0 or b == 0 { return 0 }
    abs(imul(a / gcd(a, b), b))
}

// The integer square root: the largest `r` with `r * r <= n`.
//
// Newton's method from a starting guess of ceil(n/2), written `n/2 + modp(n,2)`
// rather than `(n+1)/2` - which overflowed at `i64::MAX` and made `isqrt` answer
// -4611686018427387904, a negative square root. Aborts on a negative input.
fn isqrt(n: i64) -> i64 {
    if n < 0 {
        fatal("isqrt: negative input " + str(n))
    }
    if n < 2 { return n }
    let mut x = n
    let mut y = n / 2 + modp(n, 2)
    while y < x {
        x = y
        y = (x + n / x) / 2
    }
    x
}

// ============================================================================
// Strings
// ============================================================================

// `s` repeated `n` times; `n <= 0` is the empty string.
//
// By DOUBLING, not by appending: `r = r + s` in a loop builds n intermediate
// strings totalling O(n^2) bytes, and Aurora's strings are interned for the
// life of the program, so every one of them is kept. n=4000 measured 6.9 ms -
// 22x the n=1000 cost for 4x the work. This builds O(log n) of them.
fn str_repeat(s: str, n: i64) -> str {
    if n <= 0 { return "" }
    let mut r = ""
    let mut acc = s
    let mut k = n
    while k > 0 {
        if modp(k, 2) == 1 { r = r + acc }
        k = k / 2
        if k > 0 { acc = acc + acc }
    }
    r
}
fn yes_no(b: i64) -> str { if b != 0 { "yes" } else { "no" } }
fn labeled(label: str, n: i64) -> str { label + str(n) }
fn join2(a: str, b: str, sep: str) -> str { a + sep + b }

// ============================================================================
// Input key codes
// ============================================================================
//
// ASKED for, never written down: a literal here is a copy of the engine's table
// that nothing keeps in step with it, and every copy of that table written so far
// has had a wrong row in it. `input_code` answers from `code_to_key` itself, so
// these cannot drift, and any key not named here is `input_code("KeyJ")` rather
// than a number guessed from a range.
fn key_left() -> i64 { input_code("ArrowLeft") }
fn key_right() -> i64 { input_code("ArrowRight") }
fn key_up() -> i64 { input_code("ArrowUp") }
fn key_down_arrow() -> i64 { input_code("ArrowDown") }
fn key_space() -> i64 { input_code("Space") }
fn key_w() -> i64 { input_code("KeyW") }
fn key_a() -> i64 { input_code("KeyA") }
fn key_s() -> i64 { input_code("KeyS") }
fn key_d() -> i64 { input_code("KeyD") }

// ============================================================================
// Lengths and distances — ONE formula
// ============================================================================
//
// There were five spellings of the 2D length in this file, all agreeing by luck,
// and `dist2` and `dist2d` were the same four-scalar function under two names.
// `len2d_sq` is the one that computes; everything else is a rename of it.
//
// 2D game code calls these (x, y); 3D ground-plane code calls them (x, z). It is
// the same arithmetic, which is why there is one of it.
fn len2d_sq(dx: f64, dz: f64) -> f64 { dx * dx + dz * dz }
fn len2d(dx: f64, dz: f64) -> f64 { sqrt(len2d_sq(dx, dz)) }
fn dist2d_sq(ax: f64, az: f64, bx: f64, bz: f64) -> f64 { len2d_sq(ax - bx, az - bz) }
fn dist2d(ax: f64, az: f64, bx: f64, bz: f64) -> f64 { len2d(ax - bx, az - bz) }
// The 2D distance under its other name, kept because game code calls it.
fn dist2(x0: f64, y0: f64, x1: f64, y1: f64) -> f64 { dist2d(x0, y0, x1, y1) }

// The same in three dimensions. Squared first, for comparing distances in a loop
// over every creature without the square root - and named, so the optimisation
// cannot be mistaken for a bug by the next reader.
fn len3d_sq(dx: f64, dy: f64, dz: f64) -> f64 { dx * dx + dy * dy + dz * dz }
fn len3d(dx: f64, dy: f64, dz: f64) -> f64 { sqrt(len3d_sq(dx, dy, dz)) }
fn dist3d_sq(ax: f64, ay: f64, az: f64, bx: f64, by: f64, bz: f64) -> f64 {
    len3d_sq(ax - bx, ay - by, az - bz)
}
fn dist3d(ax: f64, ay: f64, az: f64, bx: f64, by: f64, bz: f64) -> f64 {
    len3d(ax - bx, ay - by, az - bz)
}

// ============================================================================
// Vectors
// ============================================================================

struct Vec2 { x: f64, y: f64 }
fn vec2(x: f64, y: f64) -> Vec2 { Vec2 { x: x, y: y } }
impl Vec2 {
    fn add(self, o: Vec2) -> Vec2 { Vec2 { x: self.x + o.x, y: self.y + o.y } }
    fn sub(self, o: Vec2) -> Vec2 { Vec2 { x: self.x - o.x, y: self.y - o.y } }
    fn scale(self, s: f64) -> Vec2 { Vec2 { x: self.x * s, y: self.y * s } }
    fn dot(self, o: Vec2) -> f64 { self.x * o.x + self.y * o.y }
    fn length(self) -> f64 { len2d(self.x, self.y) }
    fn dist(self, o: Vec2) -> f64 { dist2d(self.x, self.y, o.x, o.y) }
}

struct Vec3 { x: f64, y: f64, z: f64 }
fn vec3(x: f64, y: f64, z: f64) -> Vec3 { Vec3 { x: x, y: y, z: z } }
impl Vec3 {
    fn add(self, o: Vec3) -> Vec3 { Vec3 { x: self.x + o.x, y: self.y + o.y, z: self.z + o.z } }
    fn sub(self, o: Vec3) -> Vec3 { Vec3 { x: self.x - o.x, y: self.y - o.y, z: self.z - o.z } }
    fn scale(self, s: f64) -> Vec3 { Vec3 { x: self.x * s, y: self.y * s, z: self.z * s } }
    fn dot(self, o: Vec3) -> f64 { self.x * o.x + self.y * o.y + self.z * o.z }
    fn cross(self, o: Vec3) -> Vec3 {
        Vec3 { x: self.y * o.z - self.z * o.y, y: self.z * o.x - self.x * o.z, z: self.x * o.y - self.y * o.x }
    }
    fn length(self) -> f64 { len3d(self.x, self.y, self.z) }
    fn normalize(self) -> Vec3 {
        let l = self.length()
        if l > 0.0 { self.scale(1.0 / l) } else { self }
    }
}

// ============================================================================
// Time - reading the simulation clock, and the ONE tick/second conversion
// ============================================================================
//
// The tick builtins (`tick_count`, `tick_delta`, `tick_rate`, `tick_alpha`) are
// the raw clock. What they never had was a home for the CONVERSION, so every
// caller wrote it out, and "every caller wrote it out" is never one way of
// writing it. Counted in one game on this engine: 44 sites across 20 files, in
// six spellings of the same arithmetic -
//
//     (t as f64) / TICK_RATE          (t as f64) / sim::TICK_RATE
//     (t as f64) * scene::TICK        (t as f64) / 60.0
//     s * 60.0                        s / scene::TICK
//
// and they do not all agree. `seconds_to_ticks` is the sharp one: written the
// obvious way as `(s * rate) as i64` it TRUNCATES, so 0.7 seconds at 60 Hz is 41
// ticks rather than 42, and a window specified in seconds comes out one tick
// short about half the time. One caller had already found that and hand-rolled
// `((d * 60.0) + 0.5) as i64` beside four neighbours that had not.
//
// So the conversion is a function, it rounds to NEAREST, and it is the only one.
fn ticks_to_seconds(ticks: i64) -> f64 { (ticks as f64) / tick_rate() }
fn seconds_to_ticks(seconds: f64) -> i64 { round(seconds * tick_rate()) as i64 }

// A reading of the clock, taken once.
//
// A SNAPSHOT rather than live accessors, so every number a caller uses in one
// place came from the same instant and cannot be mixed from two.
struct Time { at: i64, step: f64, frac: f64 }

fn time() -> Time {
    Time { at: tick_count(), step: tick_delta(), frac: tick_alpha() }
}

impl Time {
    // Ticks since the program started. What rules should be written against.
    fn ticks(self) -> i64 { self.at }
    // The same instant in seconds. Goes through the one conversion above.
    fn seconds(self) -> f64 { ticks_to_seconds(self.at) }
    // The fixed step, in seconds - what a tick is worth. NOT the frame time.
    fn delta(self) -> f64 { self.step }
    // Ticks per second.
    fn rate(self) -> f64 { tick_rate() }
    // How far this frame sits between the last tick and the next, in `0..1`.
    // For interpolating what is DRAWN; a rule that reads it is frame-coupled.
    fn alpha(self) -> f64 { self.frac }
    // Ticks elapsed since `tick`. The primitive `Stopwatch` is built from, and
    // the answer to "how long ago" without anyone keeping a counter.
    fn since(self, tick: i64) -> i64 { self.at - tick }
    fn seconds_since(self, tick: i64) -> f64 { ticks_to_seconds(self.at - tick) }
}

// ============================================================================
// Stopwatch - an interval in TICKS, DERIVED from the tick and never counted
// ============================================================================
//
// "How long has this been going" is the most re-implemented thing in a game, and
// every hand-rolled version is the same shape: a counter on a component, and a
// system that adds one to it. That shape has a defect built in, and it is not a
// mistake anybody makes at the keyboard - it is a mistake about WHERE THE ZERO IS.
//
// Measured, in a real fight timer: the counting was already tick-native, a
// fixed-stage system doing `r.ticks = r.ticks + 1`. The START was decided once
// per FRAME. So a frame that drained two ticks began the count a tick late and
// every reading after it was short - 59 ticks at one tick per frame, 58 at two,
// 57 at three, all at the same tick 60. That timer fed best-time records, which
// means it was a speedrun clock that ran differently on a slower machine.
//
// A counter can drift from the tick because it is a SECOND copy of a number the
// engine already has. This one cannot, because it does not store a count at all:
// it stores the tick it began on and subtracts. There is no per-tick system, no
// ordering constraint against one, and no way to miss an increment.
//
// It is a VALUE, not a handle, and that is deliberate. Stored in a component it
// is part of the world: it hashes, it saves, it replicates, and two runs at
// different frame rates produce identical bytes. A runtime object behind a handle
// would have none of that.
struct Stopwatch { at: i64, held: i64, on: i64 }

// A stopwatch that has never run. Reads 0 until something starts it.
fn stopwatch() -> Stopwatch { Stopwatch { at: 0, held: 0, on: 0 } }

impl Stopwatch {
    // Begin at THIS tick, discarding whatever was measured before.
    fn start(self) { self.start_at(tick_count()) }

    // Begin at a NAMED tick, rather than at whatever `tick_count()` says now.
    //
    // It exists so `Timer` can defer its origin by one when it is armed from a
    // frame without reaching in and writing `w.at` itself, which is what it used
    // to do - a type mutating another's field, so a Stopwatch's reading could
    // only go negative because something outside it had moved the origin.
    //
    // A STOPWATCH DOES NOT DEFER ON ITS OWN, and that is not an oversight. It
    // answers "how much time has passed": a fight that starts between ticks and
    // then runs for ninety of them has had ninety pass, and deferring would
    // report eighty-nine. A `Timer` answers "run for N ticks" instead, and
    // deferring is what buys it N whole ones. Same boundary, two contracts, and
    // making them agree was tried - it under-reported the fight clock at once.
    fn start_at(self, tick: i64) {
        self.at = tick
        self.held = 0
        self.on = 1
    }

    // Freeze at the current reading, and keep reading that forever.
    //
    // Stopping an already-stopped watch is a NO-OP, not a re-freeze. Without the
    // guard, `stop()` on a stopped watch would recompute `tick_count() - at`
    // against a stale `at` and the reading would start climbing again, which is
    // the opposite of what stopping means and would only show up whenever some
    // caller stopped it twice.
    fn stop(self) {
        if self.on == 1 {
            self.held = tick_count() - self.at
            self.on = 0
        }
    }

    // Continue from the frozen reading, as a pause ends. Time spent stopped is
    // not counted: the origin is moved forward instead, which is the same trick
    // `ticks` relies on and keeps this a pure function of the tick.
    fn resume(self) {
        if self.on == 0 {
            self.at = tick_count() - self.held
            self.on = 1
        }
    }

    // 1 while it is running.
    fn running(self) -> i64 { self.on }

    // The reading, in ticks. Frame rate cannot reach it.
    fn ticks(self) -> i64 {
        if self.on == 1 { tick_count() - self.at } else { self.held }
    }

    // The reading in seconds, at the simulation's rate rather than the display's.
    // Through `ticks_to_seconds`, so there is one conversion in the prelude and
    // not one per type that happens to hold a tick count.
    fn seconds(self) -> f64 { ticks_to_seconds(self.ticks()) }

    // 1 once `n` ticks have elapsed. Named because `>=` and `>` are a coin flip
    // every caller has to get right on their own otherwise, and a cooldown that
    // is one tick long in one place and two in another is invisible.
    fn reached(self, n: i64) -> i64 { if self.ticks() >= n { 1 } else { 0 } }
}

// ============================================================================
// Timer - a Stopwatch WITH A LENGTH
// ============================================================================
//
// The commonest thing in a game after "how long has this been going" is "for how
// much longer", and it is hand-rolled the same way every time: a field set to a
// duration and a system that subtracts one from it.
//
// That shape has a defect which is not about arithmetic at all. IT ONLY RUNS IF
// SOMETHING RUNS IT. Measured in a game on this engine: stopping `boss_tick` for
// corpses was correct, and it was also the only thing decrementing the guard
// counter - so dead bodies went on deflecting the player and pinning their
// posture bar forever. Nothing was wrong with the countdown; the system that fed
// it had legitimately stopped, and a countdown that is not counted is frozen at
// whatever it last held.
//
// A length measured against `tick_count()` cannot freeze, because nobody has to
// tick it. The bug becomes unspeakable rather than fixed.
//
// Counted in the same game: 16 fields counted down by hand, 11 of them set from
// a named duration constant - flinch, stagger, buffered input, a nav refresh, a
// grapple. Two deliberately are NOT timers and are the reason this is a distinct
// type rather than a pattern to apply everywhere: a flask COUNT also decrements,
// and a guard that counts up while held and down through its recovery is a state
// machine wearing a timer's clothes.
//
// Built ON `Stopwatch` rather than beside it, so there is exactly one place in
// this prelude that derives elapsed time from the tick.
struct Timer { w: Stopwatch, len: i64, armed: i64 }

// A timer of `ticks` length, not yet started. Idle: neither running nor done.
fn timer(ticks: i64) -> Timer { Timer { w: stopwatch(), len: ticks, armed: 0 } }

impl Timer {
    // Start, keeping the length it was made with.
    fn start(self) { self.start_for(self.len) }

    // Start, and set the length now - the usual call, because a duration is
    // normally chosen at the moment the thing happens.
    fn start_for(self, ticks: i64) {
        self.len = ticks
        // ARMED FROM A FRAME? THEN IT TICKS FROM THE NEXT ONE, and the caller is
        // not asked because the caller cannot know - the same helper is reached
        // from a frame and from a fixed system, so no call site has one answer.
        //
        // A frame runs BETWEEN ticks, so `tick_count()` read there is the last
        // tick that COMPLETED: a budget armed with that origin is already one
        // tick old when the first fixed system sees it, and N buys N-1. Measured
        // cost of getting it wrong: an input buffer lost a retry and a greatsword
        // duel stopped landing the critical a break exists for.
        //
        // Through `start_at` rather than by writing `w.at`. A `Stopwatch` does
        // NOT defer on its own - it reports elapsed time, and deferring would
        // make ninety ticks read as eighty-nine - so this is a `Timer` decision
        // stated in the Stopwatch's own vocabulary.
        let mut begin = tick_count()
        if in_fixed_step() == 0 {
            begin = begin + 1
        }
        self.w.start_at(begin)
        self.armed = 1
    }

    // Ensure at least `ticks` remain, extending but never shortening.
    //
    // This exists because hitstop is written `if ticks > a.stop { a.stop = ticks }`
    // in every game that has it: two hits landing together should hold for the
    // longer of the two, not the later one. Written out at the call site that is
    // a compare-and-assign somebody has to get the direction of right.
    fn at_least(self, ticks: i64) {
        if self.left() < ticks {
            self.start_for(ticks)
        }
    }

    // Cancel. Neither running nor done afterwards - it is idle again.
    fn cancel(self) {
        self.w.stop()
        self.armed = 0
    }

    // PAUSE, which is NOT cancelling, and the difference is the whole reason
    // this type carries `armed`.
    //
    // A paused timer is still armed and will resume where it stopped; a
    // cancelled one is gone. Both stop the inner stopwatch, so without a flag to
    // tell them apart they would be one state, and a game that wanted "the gap
    // does not run while you are staggered" could not say it.
    //
    // That is a real requirement, not a hypothetical: a boss's attack gap counts
    // down only between moves, and a micro-staggered boss's gap is frozen. A
    // length that elapsed against the tick regardless would have bosses coming
    // out of a stagger and attacking sooner.
    //
    // Paused is NEITHER running NOR done - it is not counting, and it has not
    // finished.
    fn pause(self) { self.w.stop() }

    // No `armed` guard here, deliberately. Reviving the inner stopwatch on a
    // CANCELLED timer is unobservable, because `running` and `done` both ask
    // `armed` first - and a guard whose removal no test can see is a line that
    // reads like protection and provides none. Mutating it away was tried; the
    // suite stayed green, which is what removed it.
    fn resume(self) { self.w.resume() }

    // 1 while armed but not counting.
    fn paused(self) -> i64 {
        if self.armed == 0 {
            return 0
        }
        if self.w.running() == 1 { 0 } else { 1 }
    }

    fn length(self) -> i64 { self.len }
    // NEVER NEGATIVE. A timer armed from a FRAME has its origin one tick ahead,
    // so the raw reading is -1 for the remainder of that frame - and that is the
    // deferred origin leaking out of an accessor whose contract is "ticks since
    // it started". It collided with a real sentinel: a game read `elapsed()` for
    // "ticks since the blow landed, or -1 when none is fresh", so a blow landing
    // mid-frame reported NO BLOW on the tick it landed.
    fn elapsed(self) -> i64 {
        let n = self.w.ticks()
        if n < 0 { 0 } else { n }
    }

    // 1 while it is counting and has not expired. This is what a hand-rolled
    // `if x > 0` was asking.
    fn running(self) -> i64 {
        if self.armed == 0 {
            return 0
        }
        if self.w.running() == 0 {
            return 0
        }
        // ACTIVE FROM THE MOMENT IT IS ARMED, including the remainder of a frame
        // that armed it - `elapsed` clamps the deferred origin to 0, so this is
        // already true there. A freeze that waited for the next tick would show
        // one frame of motion after the hit.
        //
        // Measured, armed on a frame at tick 0 with length 3: active on that
        // frame, then running on ticks 1, 2 and 3 - three WHOLE ticks of budget,
        // active at once.
        if self.elapsed() < self.len { 1 } else { 0 }
    }

    // 1 once it has expired, and only if it was ever started.
    //
    // `running` and `done` are NOT complements: a timer that was never started,
    // or has been cancelled, is neither. That is deliberate - collapsing idle
    // into "done" is how a thing fires once at startup for a reason nobody can
    // find.
    fn done(self) -> i64 {
        // ARMED, not "the stopwatch is running" - which is what this used to
        // ask, and it was only ever right by accident. An unstarted timer read
        // not-done because 0 elapsed is below its length, which fails at length
        // ZERO; and a PAUSED timer past its length would have read not-done,
        // which is wrong for a different reason. `armed` says the one thing that
        // matters: has this been started and not cancelled.
        if self.armed == 0 {
            return 0
        }
        if self.elapsed() >= self.len { 1 } else { 0 }
    }

    // Ticks remaining, never negative, and 0 when idle.
    fn left(self) -> i64 {
        if self.armed == 0 {
            return 0
        }
        // Answered while PAUSED too - a frozen gap still has a remainder, and
        // reporting 0 for it would say "finished" about something that has not
        // started counting again.
        let n = self.len - self.elapsed()
        if n < 0 { 0 } else { n }
    }

    // How far through, in `0..1`. A zero-length timer is finished immediately
    // rather than dividing by zero.
    fn fraction(self) -> f64 {
        if self.len <= 0 {
            return 1.0
        }
        let f = (self.elapsed() as f64) / (self.len as f64)
        if f > 1.0 { 1.0 } else { f }
    }

    // The remaining time in seconds, through the one conversion.
    fn seconds_left(self) -> f64 { ticks_to_seconds(self.left()) }
}

// ============================================================================
// Asks - a PRESS carried from the frame to the tick, once
// ============================================================================
//
// The other half of the frame/tick boundary, and the half every action game
// rediscovers. `Held` and `Impulse` below carry a LEVEL and a SUM; this carries
// an EVENT: the player pressed something, and exactly one tick must act on it.
//
// Why it cannot be a bool the frame sets and the tick clears. A frame runs
// between ticks, zero, one or several times per tick. Set a flag on a frame that
// drains no tick and the next frame overwrites it - the press is gone. Clear it
// on the tick and a frame that ran twice sets it twice - the press lands twice.
// Both were live defects in a game on this engine: a jump read from the frame had
// no buffer at all, and a swing applied immediately when the body was free and
// through a queue when it was busy, so WHICH CLOCK threw it depended on what the
// body happened to be doing.
//
// So an ask is a Timer: armed by the frame, spent by the tick, and it EXPIRES.
// Expiry is not an implementation detail - it is the design. A press that fires
// half a second after you made it is a press thrown into whatever the world is
// doing by then, and the player has long since decided against it.
//
// ONE SLOT PER KIND, deliberately not a ring. A queue that holds several presses
// of the same kind is an input-storage bug wearing a feature's name: press
// attack five times during a long swing and get five swings. One slot means the
// newest press replaces the older one, which is what a player means by pressing
// again.
//
// WHAT THE KINDS ARE is the game's business, not this file's. A game names its
// own `const ASK_SWING: i64 = 0` and indexes with it; the mechanism here knows
// only that there are `ASK_SLOTS` of them.
const ASK_SLOTS: i64 = 16

struct Asks { slots: [Timer; ASK_SLOTS] }

fn asks() -> Asks { Asks { slots: [timer(0); ASK_SLOTS] } }

impl Asks {
    // BANK A PRESS, from the frame. `start_for` decides the zero point by asking
    // the engine which clock is running, so an ask armed between ticks begins at
    // the next one rather than being a tick old before anything sees it.
    fn ask(self, kind: i64, ticks: i64) {
        self.slots[kind].start_for(ticks)
    }

    // Is one waiting? Reading does not spend it.
    fn live(self, kind: i64) -> i64 { self.slots[kind].running() }

    // TAKE it, spending it. The tick's call, and the one that makes "one press,
    // one action" true: it is spent whether or not another tick runs this frame.
    fn take(self, kind: i64) -> i64 {
        let n = self.slots[kind].running()
        if n == 1 { self.slots[kind].cancel() }
        n
    }

    // Withdraw an ask that has been superseded rather than acted on.
    fn drop_ask(self, kind: i64) { self.slots[kind].cancel() }
}

// ============================================================================
// Held and Impulse - carrying a value from the FRAME to the TICK
// ============================================================================
//
// This engine drains a variable number of fixed ticks per frame: zero on a fast
// frame, two or three on a slow one. That is the whole point of a fixed stage,
// and it puts a hazard at the boundary that only shows up off the developer's
// machine - because at exactly one tick per frame the two cases below are
// indistinguishable, and one tick per frame is what everybody develops at.
//
// A frame hands the tick one of exactly three things:
//
//   HELD    a value that is TRUE UNTIL RESTATED - a stick position, an analogue
//           trigger, a facing. Every tick of the frame reads the same one, and
//           it is never consumed. Reading it twice is not a bug; it is the
//           point.
//
//   IMPULSE a one-off QUANTITY that must reach EXACTLY ONE tick - a shove, a
//           queued press. Delivered twice it is applied twice; delivered zero
//           times it is lost. It must accumulate while no tick runs, and empty
//           itself the moment one does.
//
//   ONCE    a one-off ABSOLUTE STATEMENT that must reach exactly one tick - a
//           placement, a teleport, "you are standing here now". Like an Impulse
//           it is consumed; unlike one it does NOT accumulate, because two of
//           them are not a bigger one. The LAST wins, which is what "you are
//           here now" means when it is said twice before anyone listens.
//
// THE THIRD ONE WAS MISSING AND THIS COMMENT NAMED A TELEPORT AS AN IMPULSE,
// which it is not: `add` would have summed two teleports into a coordinate
// neither of them asked for. Nothing in the game had done it - `Impulse` was
// only ever used for shoves - so it was a wrong example rather than a live
// defect, and the type that makes it right now exists.
//
// Written by hand these look identical - a field, plus somebody remembering
// whether to clear it - and the failure is silent and frame-rate dependent.
// Measured in a game on this engine: a movement intent banked once per frame by
// an `owe_step` that accumulated, and spent-and-cleared once per tick by the
// mover. That is a correct IMPULSE being used for something that is HELD.
//
// So they are two TYPES. `Impulse` has `take`; `Held` does not. Using one where
// the other was meant stops being a bug that shows up at 30 fps and becomes a
// call that does not compile.
//
// Both are values, so they live in components and are part of the world: they
// hash, save and replicate like anything else.

/// A value the frame states and every tick reads. True until restated.
///
/// GENERIC, because "true until restated" is a property of the CARRY and not of
/// the number carried. A stick position is an `f64`; which physics capsule this
/// body is bound to is an `i64` handle, restated when a room loads and read by
/// every tick after - the same contract exactly. Held as an `f64` it would be a
/// row of the world where an id is stored as a float, and `Held<i64>` says what
/// is true instead.
struct Held<T> { v: T }

fn held<T>(v: T) -> Held<T> { Held { v: v } }

impl<T> Held<T> {
    // FRAME side: this is what is being asked for now.
    fn set(self, v: T) { self.v = v }
    // TICK side. Deliberately NOT consuming: every tick of a frame that drained
    // three must read the same thing, or the same input means less on a slower
    // machine.
    fn get(self) -> T { self.v }
}

/// A one-off handed from the frame to exactly one tick.
struct Impulse { v: f64 }

fn impulse() -> Impulse { Impulse { v: 0.0 } }

impl Impulse {
    // FRAME side. ACCUMULATES, because a frame may drain no ticks at all and a
    // shove delivered into a frame with nowhere to put it must survive to the
    // next one rather than being overwritten or dropped.
    fn add(self, d: f64) { self.v = self.v + d }
    // What is pending, without taking it.
    fn peek(self) -> f64 { self.v }
    // TICK side: the value, once. The next tick of the same frame gets 0, which
    // is what "exactly one tick" means.
    fn take(self) -> f64 {
        let out = self.v
        self.v = 0.0
        out
    }
}

/// A one-off ABSOLUTE statement handed from the frame to exactly one tick.
///
/// GENERIC, like `Held` and unlike `Impulse`, because "said once, absolutely" is
/// a property of the CARRY: a placement is a position, a landing is a vertical
/// speed, and a body being stood somewhere is a pair of coordinates. `Impulse`
/// is `f64` because a sum only means anything for a number; an absolute
/// statement means something for any type at all.
///
/// WHY IT IS NOT AN IMPULSE. Both are consumed by exactly one tick, and there
/// the resemblance stops. An Impulse ACCUMULATES because two shoves in one frame
/// are a bigger shove. Two placements in one frame are NOT a placement twice as
/// far away - they are one placement, the second one, and summing them would put
/// the body somewhere neither caller asked for.
///
/// WHY IT IS NOT A HELD. A `Held` is never consumed, so a placement stated once
/// would be re-applied by every later tick, and a body would spring back to it
/// for as long as nobody restated it. "You are standing here now" is true once.
///
/// THE READER MUST ASK `pending` FIRST. `take` on a box nobody armed returns
/// whatever it was seeded with, and applying that is exactly the spring-back a
/// `Held` would have caused. This is the same shape as a `Timer`, which is asked
/// `running`/`done` before anything acts on it, so the idiom is already in hand.
struct Once<T> { v: T, armed: i64 }

fn once<T>(v: T) -> Once<T> { Once { v: v, armed: 0 } }

impl<T> Once<T> {
    // FRAME side. LAST WINS. Stating it twice before a tick runs is not an
    // error and not a sum - the second statement is simply the true one.
    fn put(self, v: T) {
        self.v = v
        self.armed = 1
    }
    // Is there anything to apply? ASK THIS BEFORE `take`.
    fn pending(self) -> i64 { self.armed }
    // What is pending, without taking it - the read `Impulse` has had all along,
    // and the one a PROJECTION needs.
    //
    // A projection is how a reader sees a statement that has been posted and not
    // yet drained: the owner applies it on its next tick, and everything that
    // asks in between has to be told the same answer the owner is about to
    // reach. `pending` says WHETHER, which is enough for a carrier that means
    // one thing, and says nothing at all about a carrier that means "begin THIS
    // attack". Without this, such a carrier can only be read by consuming it,
    // and a reader that consumes is racing the owner for the statement - if the
    // reader wins, the owner finds nothing pending and the input is simply lost.
    //
    // ASK `pending` FIRST, exactly as for `take`: this returns whatever the box
    // was seeded with when nobody has armed it, and a seed is not a statement.
    fn peek(self) -> T { self.v }
    // TICK side: the statement, once. The next tick of the same frame finds
    // nothing pending, which is what "exactly one tick" means.
    fn take(self) -> T {
        self.armed = 0
        self.v
    }
}

// ============================================================================
// A bounded list — ONE implementation for every element type
// ============================================================================
//
// `List<T>` monomorphizes per element type, so `intlist()` and `f64list()` are the
// same code. There were three copies of it (`IntList`, `F64List`, `List<T>`), each
// with the same off-by-a-whole-capacity bug: `get(i)` bounds-checked `i` against
// the ARRAY, never against `len`, so `get(1)` on a one-element list answered 0 -
// a value every caller treats as data.
//
// The reductions take the identity as an argument (`sum(0)`, `maxv(0)`) because
// Aurora has no traits, so nothing can name "the zero of T". That is one argument
// against one implementation per element type, and it is the better trade.
const LIST_CAPACITY: i64 = 32

struct List<T> { data: [T; LIST_CAPACITY], len: i64 }
fn intlist() -> List<i64> { List { data: [0; LIST_CAPACITY], len: 0 } }
fn f64list() -> List<f64> { List { data: [0.0; LIST_CAPACITY], len: 0 } }
impl<T> List<T> {
    // How many elements it can ever hold. Ask before pushing, rather than finding
    // out by aborting.
    fn capacity(self) -> i64 { LIST_CAPACITY }
    fn size(self) -> i64 { self.len }
    fn full(self) -> i64 { if self.len >= LIST_CAPACITY { 1 } else { 0 } }
    // 1 if `i` names an element that is actually there.
    fn in_bounds(self, i: i64) -> i64 { if i >= 0 and i < self.len { 1 } else { 0 } }
    fn clear(self) { self.len = 0 }

    fn push(self, x: T) {
        if self.len >= LIST_CAPACITY {
            fatal("List::push: full at capacity " + str(LIST_CAPACITY))
        }
        self.data[self.len] = x
        self.len = self.len + 1
    }
    fn get(self, i: i64) -> T {
        if i < 0 or i >= self.len {
            fatal("List::get index " + str(i) + " out of bounds (length " + str(self.len) + ")")
        }
        self.data[i]
    }
    fn set(self, i: i64, x: T) {
        if i < 0 or i >= self.len {
            fatal("List::set index " + str(i) + " out of bounds (length " + str(self.len) + ")")
        }
        self.data[i] = x
    }
    fn pop(self) -> T {
        if self.len <= 0 {
            fatal("List::pop on an empty list")
        }
        self.len = self.len - 1
        self.data[self.len]
    }

    // Reductions. `zero`/`empty` is what an EMPTY list answers, and the identity
    // the fold starts from - the caller names it because the language cannot.
    fn sum(self, zero: T) -> T {
        let mut s = zero
        let mut i = 0
        while i < self.len {
            s = s + self.data[i]
            i = i + 1
        }
        s
    }
    fn maxv(self, empty: T) -> T {
        if self.len == 0 { return empty }
        let mut m = self.data[0]
        let mut i = 1
        while i < self.len {
            if self.data[i] > m { m = self.data[i] }
            i = i + 1
        }
        m
    }
    fn minv(self, empty: T) -> T {
        if self.len == 0 { return empty }
        let mut m = self.data[0]
        let mut i = 1
        while i < self.len {
            if self.data[i] < m { m = self.data[i] }
            i = i + 1
        }
        m
    }
    fn mean(self, zero: T) -> f64 {
        if self.len == 0 { return 0.0 }
        (self.sum(zero) as f64) / (self.len as f64)
    }
}

// ============================================================================
// Angles
// ============================================================================
//
// A game writes these out. One counted thirteen copies of pi and two hand-rolled
// shortest-way-round loops before this existed - one in a check and one in the
// camera, agreeing by luck, which is how every duplicate starts. So there is one
// pi, and everything else is derived from it: `tau` was a second literal and
// `deg2rad`/`rad2deg` carried hand-typed conversion constants, in the file whose
// own reason for existing is that somebody counted the copies.
fn pi() -> f64 { 3.141592653589793 }
fn tau() -> f64 { 2.0 * pi() }
fn deg2rad(d: f64) -> f64 { d * (pi() / 180.0) }
fn rad2deg(r: f64) -> f64 { r * (180.0 / pi()) }

// The shortest way from `from` to `to`, in (-pi, pi].
//
// Subtracting two angles gives an answer that can be most of a full turn the
// wrong way round, and every consumer that forgets to fold it reads a small turn
// as an enormous one. Turning right through north is the case that bites.
//
// O(1), on the one float remainder. This folded by SUBTRACTING tau in a loop, and
// past 2^55 `d - tau()` is a no-op in f64, so the loop never exited - a hang, in
// the camera's heading helper. At 1e9 it still terminated, at 317 ms: twenty
// frames of budget inside one call.
fn angle_delta(from: f64, to: f64) -> f64 { pi() - fmodp(pi() - (to - from), tau()) }

// `approach`, for angles: move `cur` toward `target` by at most `step`, the short
// way round.
//
// The linear one is wrong for a heading in exactly the way that matters - it walks
// the long way round whenever the pair straddles pi, so a camera easing onto a
// target behind the player sweeps the whole room to get there.
fn approach_angle(cur: f64, target: f64, step: f64) -> f64 {
    let d = angle_delta(cur, target)
    if abs(d) <= step { return target }
    if d > 0.0 { return cur + step }
    cur - step
}

// ============================================================================
// Easing curves (t in 0..1)
// ============================================================================
fn ease_in_quad(t: f64) -> f64 { t * t }
fn ease_out_quad(t: f64) -> f64 { t * (2.0 - t) }
fn ease_in_out_quad(t: f64) -> f64 {
    if t < 0.5 { 2.0 * t * t } else { (4.0 - 2.0 * t) * t - 1.0 }
}
fn ease_in_cubic(t: f64) -> f64 { t * t * t }
fn ease_out_cubic(t: f64) -> f64 {
    let p = t - 1.0
    p * p * p + 1.0
}
fn ease_in_out_cubic(t: f64) -> f64 {
    if t < 0.5 { 4.0 * t * t * t } else {
        let p = 2.0 * t - 2.0
        0.5 * p * p * p + 1.0
    }
}

// ============================================================================
// Packed RGB colour (0xRRGGBB), matching the framebuffer's `fb_get`
// ============================================================================
fn rgb(r: i64, g: i64, b: i64) -> i64 { bor(bor(shl(band(r, 255), 16), shl(band(g, 255), 8)), band(b, 255)) }
fn red(c: i64) -> i64 { band(shr(c, 16), 255) }
fn green(c: i64) -> i64 { band(shr(c, 8), 255) }
fn blue(c: i64) -> i64 { band(c, 255) }
fn color_lerp(a: i64, b: i64, t: f64) -> i64 {
    let r = lerp(red(a) as f64, red(b) as f64, t) as i64
    let g = lerp(green(a) as f64, green(b) as f64, t) as i64
    let bl = lerp(blue(a) as f64, blue(b) as f64, t) as i64
    rgb(r, g, bl)
}

// ============================================================================
// Collision primitives
// ============================================================================
//
// `Rect::contains` is the ONE rectangle hit test. `Button::hovered` and the
// immediate-mode widgets call it; there used to be three copies, one of them
// spelled out inline inside `ui_button`.
struct Rect { x: f64, y: f64, w: f64, h: f64 }
fn rect(x: f64, y: f64, w: f64, h: f64) -> Rect { Rect { x: x, y: y, w: w, h: h } }
impl Rect {
    // 1 if the point is inside, else 0. Half-open on the far edge, so tiling
    // rectangles do not both claim the seam.
    fn contains(self, px: f64, py: f64) -> i64 {
        if px >= self.x and px < self.x + self.w and py >= self.y and py < self.y + self.h { 1 } else { 0 }
    }
    // 1 if two axis-aligned rectangles overlap, else 0.
    fn intersects(self, o: Rect) -> i64 {
        if self.x < o.x + o.w and self.x + self.w > o.x and self.y < o.y + o.h and self.y + self.h > o.y {
            1
        } else {
            0
        }
    }
}

// Circle-vs-circle overlap (1/0), using squared distance (no sqrt).
//
// A negative radius ABORTS. `rs * rs` squares the sign away, so `circles_hit`
// answered 1 for a radius of -100 against everything within 100 units - a hit test
// that fires on a disabled hitbox, from source that reads as if it disables it.
fn circles_hit(ax: f64, ay: f64, ar: f64, bx: f64, by: f64, br: f64) -> i64 {
    if ar < 0.0 or br < 0.0 {
        fatal("circles_hit: negative radius (" + str(ar) + ", " + str(br) + ")")
    }
    let rs = ar + br
    if len2d_sq(ax - bx, ay - by) <= rs * rs { 1 } else { 0 }
}
// Point inside circle (1/0). A negative radius aborts, for the same reason.
fn point_in_circle(px: f64, py: f64, cx: f64, cy: f64, r: f64) -> i64 {
    if r < 0.0 {
        fatal("point_in_circle: negative radius " + str(r))
    }
    if len2d_sq(px - cx, py - cy) <= r * r { 1 } else { 0 }
}

// ============================================================================
// Sprite-sheet addressing
// ============================================================================
struct SpriteSheet { cols: i64, tile_w: i64, tile_h: i64 }
// A grid sheet of `cols` columns of `tile_w` by `tile_h` pixels. Refuses a sheet
// it cannot address, rather than dividing by zero at the first `src_x`.
fn sheet(cols: i64, tile_w: i64, tile_h: i64) -> SpriteSheet {
    if cols <= 0 {
        fatal("sheet: cols must be positive, got " + str(cols))
    }
    if tile_w <= 0 or tile_h <= 0 {
        fatal("sheet: tile size must be positive, got " + str(tile_w) + "x" + str(tile_h))
    }
    SpriteSheet { cols: cols, tile_w: tile_w, tile_h: tile_h }
}
impl SpriteSheet {
    // Source pixel offset of frame `index`. A negative index aborts: `%` on it
    // answered a NEGATIVE pixel offset (`src_x(-1)` was -16), which reads as a
    // source rectangle off the left of the image and draws nothing.
    fn src_x(self, index: i64) -> i64 {
        if index < 0 {
            fatal("SpriteSheet::src_x: negative frame index " + str(index))
        }
        modp(index, self.cols) * self.tile_w
    }
    fn src_y(self, index: i64) -> i64 {
        if index < 0 {
            fatal("SpriteSheet::src_y: negative frame index " + str(index))
        }
        (index / self.cols) * self.tile_h
    }
}
// Current frame of a looping animation given elapsed milliseconds. Negative
// elapsed time wraps rather than answering a negative frame.
fn anim_frame(elapsed_ms: i64, frame_ms: i64, frames: i64) -> i64 {
    if frame_ms <= 0 or frames <= 0 { 0 } else { modp(elapsed_ms / frame_ms, frames) }
}

// ============================================================================
// Particles
// ============================================================================
struct Particle { x: f64, y: f64, vx: f64, vy: f64, life: f64 }
fn particle(x: f64, y: f64, vx: f64, vy: f64, life: f64) -> Particle {
    Particle { x: x, y: y, vx: vx, vy: vy, life: life }
}
impl Particle {
    // Advance by `dt` seconds under gravity `g` (px/s^2); ages by `dt`.
    fn step(self, dt: f64, g: f64) {
        self.vy = self.vy + g * dt
        self.x = self.x + self.vx * dt
        self.y = self.y + self.vy * dt
        self.life = self.life - dt
    }
    fn alive(self) -> i64 { if self.life > 0.0 { 1 } else { 0 } }
}

// ============================================================================
// Simple 2D physics helpers
// ============================================================================
// Semi-implicit Euler step of a 1D velocity under acceleration.
fn integrate_vel(v: f64, accel: f64, dt: f64) -> f64 { v + accel * dt }
// Overlap depth of two 1D segments [a, a+aw] and [b, b+bw] (0 if disjoint).
fn overlap_1d(a: f64, aw: f64, b: f64, bw: f64) -> f64 {
    let lo = max(a, b)
    let hi = min(a + aw, b + bw)
    if hi > lo { hi - lo } else { 0.0 }
}

// A 2D AABB body: velocity integration under gravity plus discrete collision
// resolution against static rectangles (minimum-translation push-out, zeroing the
// resolved axis) - enough for platformer/top-down movement.
struct Body { x: f64, y: f64, w: f64, h: f64, vx: f64, vy: f64 }
fn body(x: f64, y: f64, w: f64, h: f64) -> Body { Body { x: x, y: y, w: w, h: h, vx: 0.0, vy: 0.0 } }
impl Body {
    fn step(self, dt: f64, gravity: f64) {
        self.vy = self.vy + gravity * dt
        self.x = self.x + self.vx * dt
        self.y = self.y + self.vy * dt
    }
    fn bounds(self) -> Rect { rect(self.x, self.y, self.w, self.h) }
    // Resolve overlap with a static rect along the least-penetration axis.
    // Returns 1 if a collision was resolved, else 0.
    fn collide(self, wx: f64, wy: f64, ww: f64, wh: f64) -> i64 {
        let ox = overlap_1d(self.x, self.w, wx, ww)
        let oy = overlap_1d(self.y, self.h, wy, wh)
        if ox <= 0.0 or oy <= 0.0 { 0 } else {
            if ox < oy {
                if self.x + self.w * 0.5 < wx + ww * 0.5 { self.x = self.x - ox } else { self.x = self.x + ox }
                self.vx = 0.0
            } else {
                if self.y + self.h * 0.5 < wy + wh * 0.5 { self.y = self.y - oy } else { self.y = self.y + oy }
                self.vy = 0.0
            }
            1
        }
    }
}

// ============================================================================
// Grid distances and pathfinding
// ============================================================================
// Manhattan distance — the standard 4-connected grid heuristic for A*/greedy.
fn manhattan(ax: i64, ay: i64, bx: i64, by: i64) -> i64 { abs(ax - bx) + abs(ay - by) }
// Chebyshev distance — the 8-connected grid heuristic.
fn chebyshev(ax: i64, ay: i64, bx: i64, by: i64) -> i64 { max(abs(ax - bx), abs(ay - by)) }
// One greedy 4-connected step from (x,y) toward (tx,ty): returns packed
// direction dx*3 + dy in {-1,0,1}, prioritising the larger axis gap.
fn step_toward(x: i64, y: i64, tx: i64, ty: i64) -> i64 {
    let dx = signi(tx - x)
    let dy = signi(ty - y)
    if abs(tx - x) >= abs(ty - y) { dx * 3 + 0 } else { 0 * 3 + dy }
}

// A grid of up to GRID_CAPACITY cells. `cells`: 0 = walkable, non-zero = blocked.
// `compute_field(gx, gy)` fills a shortest-path distance field from the goal;
// `next_to(sx, sy)` then returns the index of the neighbouring cell one step
// closer to that goal (or -1 if unreachable) — follow it repeatedly for the full
// shortest path.
//
// Every coordinate is checked against `w` and `h`, not against the backing array.
// `set_wall(20, 0, 1)` on an 8x8 grid used to write cell (4, 2): an off-grid
// coordinate aliased onto a LIVE cell and corrupted the path field, silently.
// And `grid(40, 40)` was accepted and then aborted on the first `set_wall` past
// the 1024th cell, a thousand calls from the mistake.
const GRID_CAPACITY: i64 = 1024

struct Grid { cells: [i64; GRID_CAPACITY], dist: [i64; GRID_CAPACITY], queue: [i64; GRID_CAPACITY], w: i64, h: i64 }
fn grid(w: i64, h: i64) -> Grid {
    if w <= 0 or h <= 0 {
        fatal("grid: dimensions must be positive, got " + str(w) + "x" + str(h))
    }
    // Checked one axis at a time first, so `w * h` cannot itself overflow.
    if w > GRID_CAPACITY or h > GRID_CAPACITY or w * h > GRID_CAPACITY {
        fatal("grid: " + str(w) + "x" + str(h) + " needs " + str(w) + "*" + str(h)
              + " cells, capacity is " + str(GRID_CAPACITY))
    }
    Grid { cells: [0; GRID_CAPACITY], dist: [0; GRID_CAPACITY], queue: [0; GRID_CAPACITY], w: w, h: h }
}
impl Grid {
    fn capacity(self) -> i64 { GRID_CAPACITY }
    fn width(self) -> i64 { self.w }
    fn height(self) -> i64 { self.h }
    // 1 if (x, y) is a cell of THIS grid. Ask before writing, rather than
    // finding out by aborting.
    fn in_bounds(self, x: i64, y: i64) -> i64 {
        if x >= 0 and y >= 0 and x < self.w and y < self.h { 1 } else { 0 }
    }

    fn set_wall(self, x: i64, y: i64, blocked: i64) {
        if self.in_bounds(x, y) == 0 {
            fatal("Grid::set_wall (" + str(x) + ", " + str(y) + ") outside "
                  + str(self.w) + "x" + str(self.h))
        }
        self.cells[y * self.w + x] = blocked
    }
    fn is_wall(self, x: i64, y: i64) -> i64 {
        if self.in_bounds(x, y) == 0 {
            fatal("Grid::is_wall (" + str(x) + ", " + str(y) + ") outside "
                  + str(self.w) + "x" + str(self.h))
        }
        self.cells[y * self.w + x]
    }

    // BFS from the goal; fills `dist` (steps to goal; -1 = unreachable).
    fn compute_field(self, gx: i64, gy: i64) {
        if self.in_bounds(gx, gy) == 0 {
            fatal("Grid::compute_field goal (" + str(gx) + ", " + str(gy) + ") outside "
                  + str(self.w) + "x" + str(self.h))
        }
        let n = self.w * self.h
        let mut i = 0
        while i < n {
            self.dist[i] = 0 - 1
            i = i + 1
        }
        let mut head = 0
        let mut tail = 0
        let g = gy * self.w + gx
        self.dist[g] = 0
        self.queue[tail] = g
        tail = tail + 1
        while head < tail {
            let cur = self.queue[head]
            head = head + 1
            let cx = modp(cur, self.w)
            let cy = cur / self.w
            let d = self.dist[cur]
            // four neighbours
            let mut k = 0
            while k < 4 {
                let mut nx = cx
                let mut ny = cy
                if k == 0 { nx = cx + 1 }
                if k == 1 { nx = cx - 1 }
                if k == 2 { ny = cy + 1 }
                if k == 3 { ny = cy - 1 }
                if self.in_bounds(nx, ny) == 1 {
                    let ni = ny * self.w + nx
                    if self.cells[ni] == 0 and self.dist[ni] < 0 {
                        self.dist[ni] = d + 1
                        self.queue[tail] = ni
                        tail = tail + 1
                    }
                }
                k = k + 1
            }
        }
    }

    // After `compute_field`, the neighbour of (sx,sy) closest to the goal.
    // Returns its cell index, or -1 if (sx,sy) can't reach the goal.
    fn next_to(self, sx: i64, sy: i64) -> i64 {
        if self.in_bounds(sx, sy) == 0 {
            fatal("Grid::next_to (" + str(sx) + ", " + str(sy) + ") outside "
                  + str(self.w) + "x" + str(self.h))
        }
        let here = self.dist[sy * self.w + sx]
        if here < 0 { 0 - 1 } else {
            let mut best = 0 - 1
            let mut bestd = here
            let mut k = 0
            while k < 4 {
                let mut nx = sx
                let mut ny = sy
                if k == 0 { nx = sx + 1 }
                if k == 1 { nx = sx - 1 }
                if k == 2 { ny = sy + 1 }
                if k == 3 { ny = sy - 1 }
                if self.in_bounds(nx, ny) == 1 {
                    let ni = ny * self.w + nx
                    let nd = self.dist[ni]
                    if nd >= 0 and nd < bestd {
                        bestd = nd
                        best = ni
                    }
                }
                k = k + 1
            }
            best
        }
    }
}

// ============================================================================
// Immediate-mode UI
// ============================================================================
//
// These draw themselves into the framebuffer each frame and report interaction
// using the live mouse builtins. `draw_text` is a no-op until a font is loaded, so
// widgets still render as shapes without one.
fn fill_rect(x: i64, y: i64, w: i64, h: i64, r: i64, g: i64, b: i64) {
    triangle(x, y, x + w, y, x, y + h, r, g, b)
    triangle(x + w, y, x + w, y + h, x, y + h, r, g, b)
}
// A rectangle you can see through. `a` is 0..255 coverage.
//
// The HUD's readable backing plate: dark enough that light text reads over a
// bright scene, transparent enough that the scene is still there. `fill_rect` is
// the opaque case and stays a pair of triangles; this one is a single builtin
// because it runs every frame over thousands of pixels.
fn fill_rect_a(x: i64, y: i64, w: i64, h: i64, r: i64, g: i64, b: i64, a: i64) {
    fill_rect_alpha(x, y, w, h, r, g, b, a)
}
fn ui_label(x: i64, y: i64, text: str, px: i64) { draw_text(x, y, text, px, rgb(230, 230, 235)) }
// Returns 1 when the button is hovered and the mouse is down.
fn ui_button(x: i64, y: i64, w: i64, h: i64, label: str) -> i64 {
    let over = rect(x as f64, y as f64, w as f64, h as f64).contains(mouse_x() as f64, mouse_y() as f64)
    if over == 1 { fill_rect(x, y, w, h, 90, 90, 130) } else { fill_rect(x, y, w, h, 55, 55, 70) }
    draw_text(x + 6, y + 4, label, h - 8, rgb(235, 235, 245))
    if over == 1 and mouse_down() { 1 } else { 0 }
}
// Horizontal slider; returns the (possibly updated) value in 0..1.
fn ui_slider(x: i64, y: i64, w: i64, value: f64) -> f64 {
    fill_rect(x, y + 6, w, 4, 80, 80, 95)
    let kx = x + (value * (w as f64)) as i64
    fill_rect(kx - 4, y, 8, 16, 200, 200, 215)
    let over = rect(x as f64, (y - 4) as f64, w as f64, 24.0).contains(mouse_x() as f64, mouse_y() as f64)
    if mouse_down() and over == 1 {
        clamp((mouse_x() - x) as f64 / (w as f64), 0.0, 1.0)
    } else {
        value
    }
}

struct Button { r: Rect }
fn button(x: f64, y: f64, w: f64, h: f64) -> Button { Button { r: rect(x, y, w, h) } }
impl Button {
    fn hovered(self, mx: f64, my: f64) -> i64 { self.r.contains(mx, my) }
    // 1 when the mouse is down *and* over the button.
    fn clicked(self, mx: f64, my: f64, mouse_down: i64) -> i64 {
        if mouse_down == 1 and self.r.contains(mx, my) == 1 { 1 } else { 0 }
    }
}
"#;

/// Append the standard-library prelude to a user program's source. The prelude
/// goes last so the user's line numbers (and thus diagnostics/breakpoints) are
/// unchanged.
pub fn with_std(user_src: &str) -> String {
    format!("{user_src}\n{PRELUDE}")
}

#[cfg(test)]
mod tests {
    #[test]
    fn prelude_parses_and_checks_clean() {
        // The standard library must itself parse and pass all static checks.
        let (module, pdiags) = aurora_parser::parse_str(super::PRELUDE);
        assert!(
            !pdiags.iter().any(|d| d.is_error()),
            "prelude parse errors: {pdiags:?}"
        );
        let mut diags = aurora_check::check(&module);
        diags.extend(aurora_typeck::check_types(&module));
        let errs: Vec<_> = diags
            .iter()
            .filter(|d| d.is_error())
            .map(|d| &d.message)
            .collect();
        assert!(errs.is_empty(), "prelude check errors: {errs:?}");
    }

    /// No second implementation of a builtin the backend lowers INLINE.
    ///
    /// `min`/`max`/`abs`/`clamp` are polymorphic inline builtins over `i64` and
    /// `f64`. The prelude hand-rolled seven of them out of `if a > b { a } else
    /// { b }`, which measured 2.9x the marginal cost of the inline form over 20M
    /// iterations - so the compatibility spellings must stay ONE-LINE FORWARDERS,
    /// and nothing else in the file may re-derive the comparison either.
    ///
    /// Stated as "the prelude contains no `if a < b` shape", in a vocabulary the
    /// prelude does not own, so it cannot pass by agreeing with itself.
    #[test]
    fn the_prelude_never_re_derives_an_inline_builtin() {
        let hand_rolled = [
            "if a > b { a } else { b }",
            "if a < b { a } else { b }",
            "if x < lo { lo }",
            "if x > hi { hi }",
            "if a < 0 { 0 - a }",
            "maxi(lo, mini(hi, x))",
        ];
        let found: Vec<&str> = hand_rolled
            .iter()
            .copied()
            .filter(|pat| super::PRELUDE.contains(pat))
            .collect();
        assert!(
            found.is_empty(),
            "the prelude re-derives an inline builtin: {found:?}. \
             min/max/abs/clamp are inline builtins over both i64 and f64 - forward to them."
        );
        // The control: the forwarders themselves must still be here, or this test
        // would pass by the functions having been deleted.
        for f in [
            "fn mini(a: i64, b: i64) -> i64 { min(a, b) }",
            "fn maxi(a: i64, b: i64) -> i64 { max(a, b) }",
            "fn absi(a: i64) -> i64 { abs(a) }",
            "fn clampi(x: i64, lo: i64, hi: i64) -> i64 { clamp(x, lo, hi) }",
            "fn minf(a: f64, b: f64) -> f64 { min(a, b) }",
            "fn maxf(a: f64, b: f64) -> f64 { max(a, b) }",
            "fn clampf(x: f64, lo: f64, hi: f64) -> f64 { clamp(x, lo, hi) }",
        ] {
            assert!(super::PRELUDE.contains(f), "missing forwarder: {f}");
        }
    }
}
