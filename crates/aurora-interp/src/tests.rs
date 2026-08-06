//! Interpreter tests: run real Aurora programs and check their output/result.

use crate::{run, Value};
use aurora_parser::parse_str;

/// Parse and run `main`, returning (result value, captured output).
fn exec(src: &str) -> (Value, String) {
    let (module, diags) = parse_str(src);
    assert!(
        !diags.iter().any(|d| d.is_error()),
        "parse errors: {:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    let (result, output) = run(&module, "main");
    (result.expect("runtime error"), output)
}

fn out(src: &str) -> String {
    exec(src).1
}

#[test]
fn arithmetic_and_println() {
    assert_eq!(out("fn main() { println(1 + 2 * 3) }"), "7\n");
    assert_eq!(out("fn main() { println(10 / 3) }"), "3\n");
    // Whole-valued floats keep a trailing `.0` (matches the native backend).
    assert_eq!(out("fn main() { println(2.5 + 0.5) }"), "3.0\n");
}

#[test]
fn let_bindings_and_reassignment() {
    let src = "fn main() {
        let mut x = 1
        x = x + 41
        println(x)
    }";
    assert_eq!(out(src), "42\n");
}

#[test]
fn compound_assignment() {
    let src = "fn main() {
        let mut total = 0
        total += 10
        total *= 4
        total -= 2
        println(total)
    }";
    assert_eq!(out(src), "38\n");
}

#[test]
fn if_else_and_comparison() {
    let src = "fn main() {
        let x = 7
        if x > 5 { println(\"big\") } else { println(\"small\") }
    }";
    assert_eq!(out(src), "big\n");
}

#[test]
fn while_loop_sum() {
    let src = "fn main() {
        let mut i = 1
        let mut sum = 0
        while i <= 5 {
            sum += i
            i += 1
        }
        println(sum)
    }";
    assert_eq!(out(src), "15\n"); // 1+2+3+4+5
}

#[test]
fn for_range_loop() {
    let src = "fn main() {
        let mut acc = 0
        for i in 1..=4 { acc += i }
        println(acc)
    }";
    assert_eq!(out(src), "10\n");
}

#[test]
fn recursion_factorial() {
    let src = "fn fact(n: i32) -> i32 {
        if n <= 1 { return 1 }
        n * fact(n - 1)
    }
    fn main() { println(fact(5)) }";
    assert_eq!(out(src), "120\n");
}

#[test]
fn recursion_fibonacci() {
    let src = "fn fib(n: i32) -> i32 {
        if n < 2 { return n }
        fib(n - 1) + fib(n - 2)
    }
    fn main() { println(fib(10)) }";
    assert_eq!(out(src), "55\n");
}

#[test]
fn structs_and_field_access() {
    let src = "struct Point { x: i32, y: i32 }
    fn main() {
        let mut p = Point { x: 3, y: 4 }
        p.x = p.x + 10
        println(p.x)
        println(p.y)
    }";
    assert_eq!(out(src), "13\n4\n");
}

#[test]
fn arrays_index_and_mutate() {
    let src = "fn main() {
        let mut a = [10, 20, 30]
        a[1] = 99
        println(a[0])
        println(a[1])
    }";
    assert_eq!(out(src), "10\n99\n");
}

#[test]
fn tuple_destructuring() {
    let src = "fn main() {
        let (a, b) = (1, 2)
        println(a + b)
    }";
    assert_eq!(out(src), "3\n");
}

#[test]
fn break_and_continue() {
    let src = "fn main() {
        let mut i = 0
        let mut seen = 0
        while true {
            i += 1
            if i == 3 { continue }
            if i > 5 { break }
            seen += i
        }
        println(seen)
    }"; // 1+2+4+5 = 12 (skips 3, stops after 5)
    assert_eq!(out(src), "12\n");
}

#[test]
fn return_value_from_main() {
    let (v, _) = exec("fn main() -> i32 { 42 }");
    assert_eq!(v, Value::Int(42));
}

#[test]
fn division_by_zero_is_runtime_error() {
    let (module, _) = parse_str("fn main() { println(1 / 0) }");
    let (result, _) = run(&module, "main");
    assert!(result.unwrap_err().contains("division by zero"));
}

#[test]
fn string_concatenation() {
    assert_eq!(out("fn main() { println(\"foo\" + \"bar\") }"), "foobar\n");
}

// --- closures ------------------------------------------------------------

#[test]
fn closure_basic_call() {
    let src = "fn main() {
        let add = |a, b| a + b
        println(add(2, 3))
    }";
    assert_eq!(out(src), "5\n");
}

#[test]
fn closure_captures_environment() {
    let src = "fn main() {
        let base = 100
        let bump = |x| x + base
        println(bump(5))
    }";
    assert_eq!(out(src), "105\n");
}

#[test]
fn higher_order_function() {
    let src = "fn apply(f: fn(i32) -> i32, v: i32) -> i32 { f(v) }
    fn main() {
        println(apply(|n| n * 2, 21))
    }";
    assert_eq!(out(src), "42\n");
}

#[test]
fn closure_with_block_body() {
    let src = "fn main() {
        let classify = |n| {
            if n > 0 { return 1 }
            if n < 0 { return -1 }
            0
        }
        println(classify(7))
        println(classify(-3))
        println(classify(0))
    }";
    assert_eq!(out(src), "1\n-1\n0\n");
}

#[test]
fn pipe_operator_threads_value_as_first_arg() {
    let src = "fn double(x: i32) -> i32 { x * 2 }
    fn add(x: i32, y: i32) -> i32 { x + y }
    fn main() {
        // 5 |> add(10) == add(5, 10) == 15; then |> double == double(15) == 30
        println(5 |> add(10) |> double)
    }";
    assert_eq!(out(src), "30\n");
}

// --- math builtins -------------------------------------------------------

#[test]
fn math_builtins() {
    assert_eq!(out("fn main() { println(sqrt(16.0)) }"), "4.0\n");
    assert_eq!(out("fn main() { println(abs(-5)) }"), "5\n"); // int abs stays int
    assert_eq!(out("fn main() { println(max(3, 7)) }"), "7\n");
    assert_eq!(out("fn main() { println(min(3.5, 1.5)) }"), "1.5\n");
    assert_eq!(out("fn main() { println(pow(2.0, 10.0)) }"), "1024.0\n");
    assert_eq!(out("fn main() { println(floor(3.9)) }"), "3.0\n");
    assert_eq!(out("fn main() { println(clamp(12.0, 0.0, 9.0)) }"), "9.0\n");
}

#[test]
fn str_conversion_builtin() {
    assert_eq!(out("fn main() { println(str(42)) }"), "42\n");
    assert_eq!(out("fn main() { println(str(true)) }"), "true\n");
    // Build a label by concatenating.
    assert_eq!(out("fn main() { println(\"hp=\" + str(75)) }"), "hp=75\n");
}

#[test]
fn len_builtin() {
    assert_eq!(out("fn main() { println(len([10, 20, 30])) }"), "3\n");
    assert_eq!(out("fn main() { println(len(\"hello\")) }"), "5\n");
    let src = "fn main() {
        let mut total = 0
        let xs = [4, 5, 6, 7]
        for i in 0..len(xs) { total += xs[i] }
        println(total)
    }";
    assert_eq!(out(src), "22\n");
}

#[test]
fn math_builtins_compose_for_geometry() {
    // Euclidean distance via sqrt + arithmetic — the kind of thing gameplay needs.
    let src = "fn dist(x: f64, y: f64) -> f64 { sqrt(x * x + y * y) }
    fn main() { println(dist(3.0, 4.0)) }";
    assert_eq!(out(src), "5.0\n");
}

// --- builtin graphics ----------------------------------------------------

#[test]
fn aurora_program_draws_a_triangle() {
    // An Aurora program drives the CPU rasterizer via builtins and inspects the
    // resulting pixels with fb_get.
    let src = "fn main() {
        framebuffer(20, 20)
        clear(0, 0, 0)
        triangle(2, 2, 18, 2, 2, 18, 255, 40, 40)
        println(fb_get(4, 4))    // inside -> red, packed 0xFF2828
        println(fb_get(17, 17))  // outside -> background 0
    }";
    assert_eq!(out(src), "16721960\n0\n"); // 0xFF2828 = 16721960
}

// --- enums ---------------------------------------------------------------

#[test]
fn enum_unit_variant_match() {
    let src = "enum Dir { North, South, East, West }
    fn opposite(d: Dir) -> Dir {
        match d {
            Dir::North => Dir::South,
            Dir::South => Dir::North,
            _ => d,
        }
    }
    fn main() {
        println(opposite(Dir::North))
    }";
    assert_eq!(out(src), "Dir::South\n");
}

#[test]
fn enum_tuple_variant_payload() {
    let src = "enum Shape { Circle(i32), Rect(i32, i32) }
    fn area(s: Shape) -> i32 {
        match s {
            Shape::Circle(r) => 3 * r * r,
            Shape::Rect(w, h) => w * h,
        }
    }
    fn main() {
        println(area(Shape::Circle(2)))   // 12
        println(area(Shape::Rect(3, 4)))  // 12
    }";
    assert_eq!(out(src), "12\n12\n");
}

#[test]
fn enum_struct_variant_payload() {
    let src = "enum Event { Spawn { id: i32 }, Tick }
    fn describe(e: Event) -> i32 {
        match e {
            Event::Spawn { id } => id,
            Event::Tick => 0,
        }
    }
    fn main() {
        println(describe(Event::Spawn { id: 99 }))
        println(describe(Event::Tick))
    }";
    assert_eq!(out(src), "99\n0\n");
}

// --- methods (impl blocks) -----------------------------------------------

#[test]
fn method_call_with_self() {
    let src = "struct Counter { n: i32 }
    impl Counter {
        fn get(&self) -> i32 { self.n }
        fn plus(&self, k: i32) -> i32 { self.n + k }
    }
    fn main() {
        let c = Counter { n: 40 }
        println(c.get())
        println(c.plus(2))
    }";
    assert_eq!(out(src), "40\n42\n");
}

#[test]
fn method_on_enum() {
    let src = "enum Light { Red, Green }
    impl Light {
        fn go(&self) -> bool {
            match self {
                Light::Green => true,
                _ => false,
            }
        }
    }
    fn main() {
        println(Light::Green.go())
        println(Light::Red.go())
    }";
    assert_eq!(out(src), "true\nfalse\n");
}

// --- ECS runtime ---------------------------------------------------------

#[test]
fn spawn_and_query_read() {
    let src = "component Position { x: i32 }
    fn main() {
        spawn(Position { x: 10 })
        spawn(Position { x: 32 })
        let mut total = 0
        for p in query<&Position> { total += p.x }
        println(total)
    }";
    assert_eq!(out(src), "42\n");
}

#[test]
fn system_mutates_components_via_mut_query() {
    // The headline: a system writes &mut components and the changes persist.
    let src = "component Position { x: i32 }
    component Velocity { x: i32 }
    system integrate() {
        for (p, v) in query<&mut Position, &Velocity> {
            p.x += v.x
        }
    }
    fn main() {
        spawn(Position { x: 0 }, Velocity { x: 5 })
        spawn(Position { x: 100 }, Velocity { x: -1 })
        run_systems()
        run_systems()
        let mut total = 0
        for p in query<&Position> { total += p.x }
        println(total)   // (0+10) + (100-2) = 108
    }";
    assert_eq!(out(src), "108\n");
}

#[test]
fn query_filters_by_required_components() {
    // Only entities with BOTH Position and Velocity are matched.
    let src = "component Position { x: i32 }
    component Velocity { x: i32 }
    fn main() {
        spawn(Position { x: 1 }, Velocity { x: 1 })
        spawn(Position { x: 1 })            // no Velocity
        let mut n = 0
        for (p, v) in query<&Position, &Velocity> { n += 1 }
        println(n)   // only the first entity matches
    }";
    assert_eq!(out(src), "1\n");
}

#[test]
fn without_filter_excludes() {
    let src = "component A { v: i32 }
    component Frozen { v: i32 }
    fn main() {
        spawn(A { v: 1 })
        spawn(A { v: 1 }, Frozen { v: 0 })
        let mut n = 0
        for a in query<&A, !Frozen> { n += 1 }
        println(n)   // the frozen one is excluded
    }";
    assert_eq!(out(src), "1\n");
}

#[test]
fn despawn_removes_entity() {
    let src = "component A { v: i32 }
    fn main() {
        let e = spawn(A { v: 1 })
        spawn(A { v: 2 })
        despawn(e)
        println(entity_count())
    }";
    assert_eq!(out(src), "1\n");
}

#[test]
fn attach_gives_a_component_to_a_living_entity() {
    // The entity is spawned WITHOUT `B` and gains it afterwards, so a query that
    // selects on `B` finds it only because `attach` ran. Counting `A` as well,
    // because "the query found one" would also be true of an attach that
    // spawned a second entity instead of adding to the first.
    let src = "component A { v: i32 }
    component B { w: i32 }
    fn main() {
        let e = spawn(A { v: 1 })
        spawn(A { v: 2 })
        attach(e, B { w: 7 })
        let mut n = 0
        let mut sum = 0
        for b in query<&B> {
            n += 1
            sum += b.w
        }
        let mut all = 0
        for a in query<&A> { all += 1 }
        println(str(n) + \" \" + str(sum) + \" \" + str(all) + \" \" + str(entity_count()))
    }";
    assert_eq!(out(src), "1 7 2 2\n");
}

#[test]
fn detach_takes_a_component_and_leaves_the_entity() {
    // The entity survives losing its component: `A` still finds it, `B` no
    // longer does, and the count is unchanged. A `detach` that despawned would
    // satisfy the `B` half and fail the other two.
    let src = "component A { v: i32 }
    component B { w: i32 }
    fn main() {
        let e = spawn(A { v: 1 }, B { w: 7 })
        detach(e, B)
        let mut bs = 0
        for b in query<&B> { bs += 1 }
        let mut as_ = 0
        for a in query<&A> { as_ += 1 }
        println(str(bs) + \" \" + str(as_) + \" \" + str(entity_count()))
    }";
    assert_eq!(out(src), "0 1 1\n");
}

#[test]
fn attach_is_what_makes_a_filter_a_capability() {
    // The reason this builtin exists. `+T` and `!T` already existed, so a query
    // could always say "everyone who can fly" - and with no way to grant `Flight`
    // after a spawn, that could only ever describe what an entity was born with.
    let src = "component Body { v: i32 }
    component Flight { }
    fn main() {
        let a = spawn(Body { v: 1 })
        let b = spawn(Body { v: 2 })
        attach(b, Flight { })
        let mut fliers = 0
        for x in query<&Body, +Flight> { fliers += 1 }
        let mut walkers = 0
        for x in query<&Body, !Flight> { walkers += 1 }
        detach(b, Flight)
        let mut after = 0
        for x in query<&Body, +Flight> { after += 1 }
        println(str(fliers) + \" \" + str(walkers) + \" \" + str(after))
    }";
    assert_eq!(out(src), "1 1 0\n");
}

#[test]
fn match_on_literals_with_wildcard() {
    let src = "fn name(n: i32) -> str {
        match n {
            0 => \"zero\",
            1 => \"one\",
            _ => \"many\",
        }
    }
    fn main() {
        println(name(0))
        println(name(1))
        println(name(7))
    }";
    assert_eq!(out(src), "zero\none\nmany\n");
}

#[test]
fn match_with_binding_and_guard() {
    let src = "fn classify(n: i32) -> str {
        match n {
            x if x < 0 => \"negative\",
            0 => \"zero\",
            _ => \"positive\",
        }
    }
    fn main() {
        println(classify(-3))
        println(classify(0))
        println(classify(9))
    }";
    assert_eq!(out(src), "negative\nzero\npositive\n");
}

#[test]
fn match_on_tuple() {
    let src = "fn main() {
        let p = (1, 2)
        let s = match p {
            (0, 0) => \"origin\",
            (x, y) => \"point\",
        }
        println(s)
    }";
    assert_eq!(out(src), "point\n");
}

#[test]
fn entity_term_binds_id() {
    let src = "component A { v: i32 }
    fn main() {
        spawn(A { v: 7 })
        for (e, a) in query<Entity, &A> { println(a.v) }
    }";
    assert_eq!(out(src), "7\n");
}

#[test]
fn bitwise_builtins_work_in_interpreter() {
    // These were missing from the interpreter, so any program (incl. the bundled
    // stdlib's rgb/red/...) calling them errored. They must match the native ops.
    assert_eq!(out("fn main() { println(band(6, 3)) }"), "2\n");
    assert_eq!(out("fn main() { println(bor(4, 1)) }"), "5\n");
    assert_eq!(out("fn main() { println(bxor(5, 3)) }"), "6\n");
    assert_eq!(out("fn main() { println(shl(1, 4)) }"), "16\n");
    assert_eq!(out("fn main() { println(shr(32, 2)) }"), "8\n");
}

// --- every raster row in the TABLE is handled here -----------------------
//
// The interpreter dispatches builtins from a hardcoded `match name`, which is a
// second list of the same fact the ABI table already states. That is the exact
// shape that shipped `fill_rect_alpha` as a table row the compiler refused to
// find, and the standing audit recorded this crate as already drifted - it is
// not, today, but nothing was making it agree.
//
// So the test is DERIVED from the table: adding a `raster` row extends this
// automatically, and it fails until the row has an arm. The call itself is
// generated from the row's own parameter types, so a signature change cannot
// leave the test calling the old shape.
//
// Only the name has to resolve. Any other error - "no framebuffer", a bad index -
// means dispatch found the arm, which is the whole question.
#[test]
fn every_raster_builtin_has_an_interpreter_arm() {
    let mut missing: Vec<String> = Vec::new();
    let mut checked = 0;
    for name in aurora_abi::builtin_names() {
        let Some(b) = aurora_abi::lookup(name) else {
            continue;
        };
        if b.kind != aurora_abi::Kind::Raster {
            continue;
        }
        checked += 1;
        let args: Vec<String> = b
            .params
            .iter()
            .map(|t| match t {
                aurora_abi::Ty::F64 => "1.0".to_string(),
                _ => "1".to_string(),
            })
            .collect();
        let src = format!("fn main() {{ {}({}) }}", name, args.join(", "));
        let (module, diags) = aurora_parser::parse_str(&src);
        assert!(
            !diags.iter().any(|d| d.is_error()),
            "generated program for `{name}` did not parse: {src}"
        );
        let (result, _out) = run(&module, "main");
        if let Err(e) = result {
            // `call_named` is what the catch-all falls through to, and it is the
            // one failure that means "this interpreter has never heard of it".
            if e.contains("unknown function") {
                missing.push(format!("{name}  ({e})"));
            }
        }
    }
    assert!(
        checked > 0,
        "no raster rows found - the table lookup is broken"
    );
    // And the detector DETECTS. A test whose failure condition is a substring
    // match is worthless if the substring never appears - "a grep that finds
    // nothing is evidence about the pattern, not the world". So prove the shape
    // of a genuine miss, here, against a name nothing could possibly handle.
    let (m, _d) = aurora_parser::parse_str("fn main() { no_such_builtin_at_all(1) }");
    let (miss, _o) = run(&m, "main");
    let msg = miss.expect_err("an unknown builtin must be an error, not a value");
    assert!(
        msg.contains("unknown function"),
        "the miss detector looks for `unknown function` and a real miss says: {msg}"
    );
    assert!(
        missing.is_empty(),
        "{} raster builtin(s) in the ABI table have no arm in the interpreter's \
         dispatch, so a program using them dies at runtime rather than at build \
         time:\n  {}",
        missing.len(),
        missing.join("\n  ")
    );
}
