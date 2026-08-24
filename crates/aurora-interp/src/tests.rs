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

// --- every Aurora-visible row in the TABLE, not just the raster ones -------
//
// The interpreter dispatches builtins from a hardcoded `match name`, which is a
// second list of the same fact the ABI table already states. That is the exact
// shape that shipped `fill_rect_alpha` as a table row the compiler refused to
// find.
//
// This test used to filter to `Kind::Raster`, so it covered 7 rows and reported
// nothing about the other 512. Measured with the table: 480 of the 519
// Aurora-visible builtins have no arm at all, and a program calling one of them
// dies at RUNTIME with "unknown function". `aurora-net`'s client prediction runs
// this interpreter on a live game, so every one of those is a way for the client
// and the server to disagree.
//
// So the number is written down, as a list that may only SHRINK - the same
// device `documentation_debt_only_shrinks` uses in `aurora-abi`. Implementing an
// arm and forgetting to delete its entry fails too, so the list cannot rot.
//
// The call is generated from the row's own parameter types, so a signature
// change cannot leave the test calling the old shape. Only the NAME has to
// resolve: any other error means dispatch found the arm, which is the question.
// Regenerating it when somebody adds a row: see
// `.fleet/scratch/backends/regen_debt.py`, which only ever ADDS the names the
// test just reported. A name that GAINS an arm is removed by the staleness half
// below, not by that script.
const NO_INTERPRETER_ARM: &[&str] = &[
    // THE WRITE TRACE, and these five are a statement rather than debt.
    //
    // The trace is emitted by CODEGEN at each component field store, because the
    // ECS hands a compiled loop one pointer per match and never sees the write.
    // The interpreter emits nothing of the kind, so an arm here could only
    // answer 0 - and a trace that reports "no writes happened" is worse than one
    // that is absent, because that is precisely the answer somebody is using it
    // to check. Refusing the name is the truthful failure.
    "trace_at",
    "trace_begin",
    "trace_end",
    "trace_len",
    "trace_overflowed",
    // THE WORLD HASH, and this one is a statement too.
    //
    // Its contract is a byte-level fold over the native component store: each
    // column in sorted key order, each row in entity order, the row's raw bytes
    // mixed in. The interpreter's world is `HashMap<String, HashMap<u64,
    // Value>>` - structured values, not rows of bytes - so an arm here could
    // only fold something ELSE and return it under the same name.
    //
    // Two numbers that cannot be compared with each other is worse than one
    // number that is absent, because the whole point of the builtin is
    // comparing two runs. Refusing the name says so; answering it invites
    // somebody to diff an interpreted hash against a compiled one and read the
    // difference as a divergence in the game.
    "world_hash",
    "world_hash_of",
    "acos",
    "ambience_stop",
    "ambience_volume",
    "asin",
    "assert_msg",
    "atan",
    "atan2",
    "audio_capture_save",
    "audio_last_sound",
    "audio_listener",
    "audio_plays",
    "audio_stop",
    "audio_volume",
    "draw_int",
    "draw_text",
    "exp",
    "f32_blob",
    "f32_blob_alive",
    "f32_blob_free",
    "f32_blob_len",
    "f32_copy",
    "f32_fill",
    "f32_load",
    "f32_store",
    "fatal",
    "fb_height",
    "fb_width",
    "file_exists",
    "frame_dt",
    "gpu_compute",
    "gpu_render",
    "grab_mouse",
    "image_alive",
    "image_diff",
    "image_free",
    "image_height",
    "image_mean_luma",
    "image_open",
    "image_pixel",
    "image_samples",
    "image_width",
    // The interpreter has no fixed-step loop, so this could only ever answer 0 -
    // and 0 is not "unknown", it is "no step is running", which is what
    // `Timer::start_for` reads to decide whether to defer. A wrong answer there
    // makes every duration armed under the interpreter start a tick late.
    // Refusing the name is the truthful failure, which is why `tick_count` and
    // its three siblings are on this list too.
    "in_fixed_step",
    "inject_action",
    "inject_char",
    "inject_input",
    "inject_key",
    "inject_mouse_button",
    "inject_mouse_move",
    "inject_mouse_pos",
    "inject_pad_axis",
    "inject_pad_button",
    "inject_pad_disconnect",
    "inject_scroll",
    "input_axis",
    "input_bind",
    "input_bind_also",
    "input_binding",
    "input_binding_at",
    "input_binding_count",
    "input_char",
    "input_code",
    "input_down",
    "input_name",
    "input_pressed",
    "input_released",
    "input_step",
    "input_suppress",
    "input_value",
    "is_f64",
    "is_i64",
    "json_at",
    "json_bool",
    "json_free",
    "json_get",
    "json_has",
    "json_int",
    "json_key",
    "json_kind",
    "json_len",
    "json_load",
    "json_new_arr",
    "json_new_obj",
    "json_num",
    "json_parse",
    "json_push",
    "json_push_num",
    "json_push_str",
    "json_set",
    "json_set_bool",
    "json_set_num",
    "json_set_str",
    "json_str",
    "json_to_str",
    "json_write",
    "key_down",
    "load_font",
    "load_image",
    "load_ppm",
    "load_settings",
    "load_sound",
    "log",
    "mouse_button",
    "mouse_down",
    "mouse_dx",
    "mouse_dy",
    "mouse_scroll",
    "mouse_x",
    "mouse_y",
    "music_now",
    "music_starts",
    "music_stop",
    "music_volume",
    "nav3d_find",
    "nav3d_init",
    "nav3d_wall",
    "nav3d_x",
    "nav3d_y",
    "nav3d_z",
    "nav_find",
    "nav_init",
    "nav_wall",
    "nav_x",
    "nav_y",
    "navmesh_build",
    "navmesh_find",
    "navmesh_x",
    "navmesh_y",
    "navmesh_z",
    "net_bind",
    "net_boom_count",
    "net_boom_field",
    "net_boom_source",
    "net_booms_clear",
    "net_bot_count",
    "net_cfg_get",
    "net_cfg_set",
    "net_connect",
    "net_connected",
    "net_dedicated",
    "net_dt_input_slot",
    "net_fire",
    "net_force_respawn",
    "net_fx_count",
    "net_fx_kind",
    "net_fx_x",
    "net_fx_y",
    "net_fx_z",
    "net_hit_player",
    "net_hit_radius",
    "net_hit_seq",
    "net_hit_x",
    "net_hit_y",
    "net_hit_z",
    "net_host",
    "net_impulse_input_slot",
    "net_interest",
    "net_is_server",
    "net_join",
    "net_kill_count",
    "net_kill_killer",
    "net_kill_victim",
    "net_kills_clear",
    "net_leave",
    "net_local_state",
    "net_local_state_into",
    "net_local_x",
    "net_local_y",
    "net_local_yaw",
    "net_local_z",
    "net_max_clients",
    "net_melee",
    "net_my_id",
    "net_object_count",
    "net_object_qw",
    "net_object_qx",
    "net_object_qy",
    "net_object_qz",
    "net_object_state",
    "net_object_state_into",
    "net_object_vx",
    "net_object_vy",
    "net_object_vz",
    "net_object_x",
    "net_object_y",
    "net_object_z",
    "net_owned_movement",
    "net_player_count",
    "net_player_id_at",
    "net_player_input",
    "net_player_input_into",
    "net_player_meta",
    "net_player_name_char",
    "net_player_name_len",
    "net_player_state",
    "net_player_tag",
    "net_player_x",
    "net_player_y",
    "net_player_yaw",
    "net_player_z",
    "net_projectile_intent",
    "net_push_boom",
    "net_push_impulse",
    "net_push_kill",
    "net_push_shot",
    "net_recv",
    "net_rejected",
    "net_respawn_client",
    "net_respawn_trigger_slot",
    "net_send",
    "net_send_input",
    "net_send_input_blob",
    "net_serve",
    "net_server_hit_count",
    "net_server_hit_shooter",
    "net_server_hit_victim",
    "net_server_hit_weapon",
    "net_server_hit_x",
    "net_server_hit_y",
    "net_server_hit_z",
    "net_server_hits_clear",
    "net_server_projectile_count",
    "net_server_projectile_kind",
    "net_server_projectile_ox",
    "net_server_projectile_oy",
    "net_server_projectile_oz",
    "net_server_projectile_shooter",
    "net_server_projectile_vx",
    "net_server_projectile_vy",
    "net_server_projectile_vz",
    "net_server_projectiles_clear",
    "net_set_bot",
    "net_set_bot_alive",
    "net_set_bot_count",
    "net_set_bot_input",
    "net_set_bot_meta",
    "net_set_bot_name",
    "net_set_bot_state",
    "net_set_fx",
    "net_set_fx_count",
    "net_set_local_state",
    "net_set_local_state_from",
    "net_set_meta",
    "net_set_name",
    "net_set_object",
    "net_set_object_count",
    "net_set_object_rot",
    "net_set_object_size",
    "net_set_object_state",
    "net_set_object_state_from",
    "net_set_object_vel",
    "net_set_player_meta",
    "net_set_tag",
    "net_set_world",
    "net_set_world_from",
    "net_set_world_len",
    "net_shot_count",
    "net_shot_field",
    "net_shot_shooter",
    "net_shot_tolerance",
    "net_shot_weapon",
    "net_shots_clear",
    "net_sim",
    "net_spawn_at",
    "net_spawn_input_slot",
    "net_state",
    "net_state_into",
    "net_update",
    "net_weapon",
    "net_world",
    "net_world_gen",
    "net_world_into",
    "net_world_len",
    "now_ms",
    "pad_axis",
    "pad_button",
    "pad_connected",
    "pad_count",
    "pad_rumble",
    "par_for",
    "parse_f64",
    "parse_i64",
    "phys3d_add_box",
    "phys3d_add_box_rot",
    "phys3d_add_capsule",
    "phys3d_add_character",
    "phys3d_add_model_collider",
    "phys3d_add_sphere",
    "phys3d_add_trimesh",
    "phys3d_alive",
    "phys3d_apply_force",
    "phys3d_apply_impulse",
    "phys3d_apply_torque",
    "phys3d_character_blocking",
    "phys3d_character_count",
    "phys3d_character_solid",
    "phys3d_debug_draw",
    "phys3d_grounded",
    "phys3d_hit_body",
    "phys3d_hit_nx",
    "phys3d_hit_ny",
    "phys3d_hit_nz",
    "phys3d_hit_x",
    "phys3d_hit_y",
    "phys3d_hit_z",
    "phys3d_init",
    "phys3d_move_character",
    "phys3d_overlap_sphere",
    "phys3d_overlap_world",
    "phys3d_raycast",
    "phys3d_raycast_ex",
    "phys3d_raycast_full",
    "phys3d_raycast_world",
    "phys3d_remove",
    "phys3d_rot_qw",
    "phys3d_rot_qx",
    "phys3d_rot_qy",
    "phys3d_rot_qz",
    "phys3d_separate_characters",
    "phys3d_set_angvel",
    "phys3d_set_pos",
    "phys3d_set_rot",
    "phys3d_set_vel",
    "phys3d_spherecast",
    "phys3d_step",
    "phys3d_vel_x",
    "phys3d_vel_y",
    "phys3d_vel_z",
    "phys3d_x",
    "phys3d_y",
    "phys3d_z",
    "phys_add",
    "phys_alive",
    "phys_apply_force",
    "phys_apply_impulse",
    "phys_init",
    "phys_raycast",
    "phys_remove",
    "phys_set_pos",
    "phys_set_vel",
    "phys_step",
    "phys_vel_x",
    "phys_vel_y",
    "phys_x",
    "phys_y",
    "pin_frame_to_tick",
    "play_ambience",
    "play_music",
    "play_noise",
    "play_note",
    "play_sound",
    "play_sound_at",
    "play_sound_handle",
    "play_sound_handle_at",
    "play_wav",
    "r3d_anim_aim_upper",
    "r3d_anim_blend",
    "r3d_anim_blend_clip",
    "r3d_anim_blend_space",
    "r3d_anim_blend_weight",
    "r3d_anim_clip",
    "r3d_anim_clip_upper",
    "r3d_anim_done",
    "r3d_anim_done_upper",
    "r3d_anim_play",
    "r3d_anim_play_upper",
    "r3d_anim_restart",
    "r3d_anim_seek",
    "r3d_anim_seek_upper",
    "r3d_anim_speed",
    "r3d_anim_stop_upper",
    "r3d_anim_time",
    "r3d_anim_update",
    "r3d_begin",
    "r3d_blur",
    "r3d_bone_map",
    "r3d_camera",
    "r3d_camera_roll",
    "r3d_capture",
    "r3d_capture_size",
    "r3d_clear",
    "r3d_clear_lights",
    "r3d_clear_pose",
    "r3d_clip_add",
    "r3d_clip_count",
    "r3d_clip_duration",
    "r3d_clip_index",
    // The three below join their whole family: every `r3d_clip_*` row is already
    // here, `r3d_clip_duration` included. This crate depends on neither the
    // runtime nor the asset crate, so an arm would mean a new dependency edge or
    // a second copy of the clip maths - and a second copy is exactly the drift
    // this list exists to measure rather than to hide.
    "r3d_clip_root_dx",
    "r3d_clip_root_dy",
    "r3d_clip_root_dz",
    "r3d_clip_joint_basis",
    "r3d_clip_joint_ok",
    "r3d_clip_joint_world",
    "r3d_clip_name",
    "r3d_clip_rig",
    "r3d_clip_root",
    "r3d_damage",
    "r3d_debug_line",
    "r3d_debug_skeleton",
    "r3d_draw",
    "r3d_draw_billboard",
    "r3d_draw_flash",
    "r3d_draw_on_joint",
    "r3d_draw_quat",
    "r3d_draw_scaled",
    "r3d_draw_shield",
    "r3d_draw_skinned",
    "r3d_draw_tint",
    "r3d_fog",
    "r3d_free_model",
    "r3d_frustum_cull",
    "r3d_hide_joint",
    "r3d_joint_basis",
    "r3d_joint_dump",
    "r3d_joint_index",
    "r3d_joint_name",
    "r3d_joint_pos",
    "r3d_joint_world",
    "r3d_light",
    "r3d_load_assembly",
    "r3d_load_character",
    "r3d_load_model",
    "r3d_load_part",
    "r3d_make_box",
    "r3d_make_box_emissive",
    "r3d_make_box_sized",
    "r3d_make_plane",
    "r3d_make_sphere",
    "r3d_make_sprite",
    "r3d_material_count",
    "r3d_material_name",
    "r3d_material_texture",
    "r3d_mesh_bytes",
    "r3d_mesh_count",
    "r3d_mesh_slots",
    "r3d_model_centre",
    "r3d_model_extent",
    "r3d_part_add",
    "r3d_point_light",
    "r3d_point_shadows",
    "r3d_pose_bone",
    "r3d_present",
    "r3d_root_dx",
    "r3d_root_dy",
    "r3d_root_dz",
    "r3d_screen_x",
    "r3d_screen_y",
    "r3d_bloom",
    "r3d_exposure",
    "r3d_shadows",
    "r3d_show_joints",
    "r3d_sky",
    "r3d_speedlines",
    "r3d_ssao",
    "r3d_texture_bytes",
    "r3d_texture_count",
    "r3d_viewmodel",
    "r3d_yaw_rotate",
    "rand",
    "rand_int",
    "rand_range",
    "read_file",
    "region_alloc",
    "region_mark",
    "region_named",
    "region_new",
    "region_release",
    "region_reset",
    "region_used",
    "save_png",
    "save_settings",
    "scene_load",
    "scene_save",
    "set_fixed_dt",
    "set_tick_rate",
    "sleep_ms",
    "sound_alive",
    "sound_free",
    "srand",
    "surface_h",
    "surface_w",
    "sys_arg",
    "sys_argc",
    "sys_env",
    "terrain_collider",
    "terrain_color",
    "terrain_draw",
    "terrain_generate",
    "terrain_height",
    "terrain_load",
    "terrain_origin_x",
    "terrain_origin_z",
    "terrain_save",
    "terrain_size",
    "terrain_spacing",
    "text_width",
    "tick_alpha",
    "tick_count",
    "tick_delta",
    "tick_rate",
    "window_fullscreen",
    "window_open",
    "window_present",
    "write_file",
];

/// The Aurora source of a call to `name`, built from the row's own parameters.
/// `Ptr` is plumbing a call site never spells, so it contributes no argument.
fn generated_call(b: &aurora_abi::Builtin) -> String {
    let mut args: Vec<String> = Vec::new();
    for t in b.params {
        match t {
            aurora_abi::Ty::Ptr => {}
            aurora_abi::Ty::F64 => args.push("1.0".to_string()),
            aurora_abi::Ty::Bool => args.push("true".to_string()),
            // A path inside the OS temp dir: `save_ppm` and friends are real
            // implementations, and a test must not write into the repo.
            aurora_abi::Ty::Str => args.push(format!(
                "{:?}",
                std::env::temp_dir()
                    .join("aurora-interp-arm-probe.tmp")
                    .to_string_lossy()
            )),
            aurora_abi::Ty::Arr => args.push("[1, 2]".to_string()),
            aurora_abi::Ty::I64 => args.push("1".to_string()),
        }
    }
    format!("fn main() {{ {}({}) }}", b.name, args.join(", "))
}

#[test]
fn every_builtin_arm_debt_only_shrinks() {
    let allowed: std::collections::HashSet<&str> = NO_INTERPRETER_ARM.iter().copied().collect();
    let mut missing: Vec<String> = Vec::new();
    let mut checked = 0;
    for name in aurora_abi::builtin_names() {
        let Some(b) = aurora_abi::lookup(name) else {
            continue;
        };
        checked += 1;
        let src = generated_call(b);
        let (module, diags) = aurora_parser::parse_str(&src);
        // A snippet that does not PARSE must FAIL, never quietly count as
        // covered - that is how a probe passes by not looking.
        assert!(
            !diags.iter().any(|d| d.is_error()),
            "generated program for `{name}` did not parse: {src}"
        );
        let (result, _out) = run(&module, "main");
        let absent = match &result {
            // `call_named` is what the catch-all falls through to, and it is the
            // one failure that means "this interpreter has never heard of it".
            Err(e) => e.contains("unknown function"),
            Ok(_) => false,
        };
        if absent && !allowed.contains(*name) {
            missing.push(format!("{name}  ({})", result.unwrap_err()));
        }
    }
    assert!(
        checked > 100,
        "only {checked} builtin rows found - the table lookup is broken"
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
        "{} builtin(s) in the ABI table have no arm in the interpreter's dispatch \
         and are not on NO_INTERPRETER_ARM, so a program using them dies at \
         runtime rather than at build time:\n  {}",
        missing.len(),
        missing.join("\n  ")
    );

    // The list may only SHRINK: an entry that now HAS an arm has to go, or the
    // debt list slowly becomes fiction.
    let mut stale: Vec<&str> = Vec::new();
    for name in NO_INTERPRETER_ARM {
        let Some(b) = aurora_abi::lookup(name) else {
            stale.push(name);
            continue;
        };
        let (module, diags) = aurora_parser::parse_str(&generated_call(b));
        if diags.iter().any(|d| d.is_error()) {
            continue;
        }
        let (result, _out) = run(&module, "main");
        let absent = matches!(&result, Err(e) if e.contains("unknown function"));
        if !absent {
            stale.push(name);
        }
    }
    assert!(
        stale.is_empty(),
        "{} name(s) on NO_INTERPRETER_ARM now resolve (or are not builtins at \
         all). Delete them: {:?}",
        stale.len(),
        stale
    );
}

// --- a query loop's iteration invariants ----------------------------------
//
// The interpreter is a LIVE backend: `aurora-net`'s client-side prediction runs
// the same systems the server compiles, so a rule the two backends disagree
// about is a rule the prediction gets wrong every time it matters. Each case
// below states the answer the compiled backend gives, verified by running the
// same program with `aurorac run`.

/// An entity the body despawns is not visited again.
///
/// The match set is fixed when the loop opens - that is what makes spawning
/// during iteration harmless - but losing qualification is not symmetric. The
/// interpreter had no liveness concept at all: it ran the body for all five
/// corpses, and its post-body write-back then re-created a component on each.
#[test]
fn despawning_during_a_query_loop_stops_the_loop_visiting_the_corpse() {
    let src = "component A { v: i64 }
    fn main() {
        let mut n = 0
        for i in 0..5 { spawn(A { v: i }) }
        for (e, a) in query<Entity, &mut A> {
            n += 1
            for (f, b) in query<Entity, &A> { despawn(f) }
        }
        println(n)
        println(entity_count())
    }";
    // `aurorac run`: 1 and 0.
    assert_eq!(out(src), "1\n0\n");
}

/// An entity that loses a REQUIRED component mid-loop is not visited again.
#[test]
fn detaching_a_required_component_during_a_query_loop_disqualifies_the_entity() {
    let src = "component A { v: i64 }
    component K { }
    fn main() {
        let mut n = 0
        for i in 0..5 { spawn(A { v: i }, K { }) }
        for (e, a) in query<Entity, &A, +K> {
            n += 1
            for (f, k) in query<Entity, &K> { detach(f, A) }
        }
        println(n)
    }";
    // `aurorac run`: 1.
    assert_eq!(out(src), "1\n");
}

/// And an entity that GAINS an excluded one is not visited again either.
///
/// The symmetric half of the same rule, and the one both backends were missing:
/// `!Dead` was tested when the loop opened and never again, so attaching `Dead`
/// from inside the body left the loop visiting entities it had just excluded.
#[test]
fn attaching_an_excluded_component_during_a_query_loop_disqualifies_the_entity() {
    let src = "component A { v: i64 }
    component Dead { }
    fn main() {
        let mut n = 0
        for i in 0..5 { spawn(A { v: i }) }
        for (e, a) in query<Entity, &A, !Dead> {
            n += 1
            for (f, b) in query<Entity, &A> { attach(f, Dead { }) }
        }
        println(n)
    }";
    assert_eq!(out(src), "1\n");
}

/// `world_clear()` from inside a loop ends it rather than walking a world that
/// no longer exists.
#[test]
fn world_clear_during_a_query_loop_ends_it() {
    let src = "component A { v: i64 }
    fn main() {
        let mut n = 0
        for i in 0..3 { spawn(A { v: i }) }
        for a in query<&A> { n += 1; world_clear() }
        println(n)
    }";
    // `aurorac run`: 1.
    assert_eq!(out(src), "1\n");
}

/// A write through a `&mut` binding is visible AT ONCE, not after the body.
///
/// Natively the binding IS the row's address, so the nested query below reads
/// the value that was just written. The interpreter bound a copy and wrote it
/// back after the body, so the nested read saw the OLD value - and an outer
/// loop's write-back then clobbered whatever the nested loop had written.
#[test]
fn a_write_through_a_mut_binding_is_visible_immediately() {
    let src = "component A { v: i64 }
    fn main() {
        spawn(A { v: 1 })
        for a in query<&mut A> {
            a.v = 5
            for b in query<&A> { println(b.v) }
        }
        for c in query<&A> { println(c.v) }
    }";
    // `aurorac run`: 5 and 5.
    assert_eq!(out(src), "5\n5\n");
}

/// A nested loop's write is not undone by the outer loop's binding.
///
/// The write-back wrote the outer binding's stale copy over the row after the
/// body had finished, so the inner loop's write vanished. Natively both
/// bindings are the same address and the last write wins, which is the inner
/// one's.
#[test]
fn a_nested_loops_write_survives_the_outer_loop() {
    let src = "component A { v: i64 }
    fn main() {
        spawn(A { v: 1 })
        for a in query<&mut A> {
            for b in query<&mut A> { b.v = 9 }
        }
        for c in query<&A> { println(c.v) }
    }";
    // `aurorac run`: 9.
    assert_eq!(out(src), "9\n");
}

/// The string builtins index BYTES, and clamp rather than panic.
///
/// Written against `aurora-runtime`'s versions, not from the obvious Rust
/// idiom: `aurora_str_char_at` returns -1 outside the string and otherwise the
/// BYTE at the index, and `aurora_str_substr` clamps both ends. Reaching for
/// `chars()` here would have produced a second execution semantics, which is
/// the one thing this crate's header says it must never be.
#[test]
fn the_string_builtins_index_bytes_and_clamp() {
    assert_eq!(out(r#"fn main() { println(char_at("abc", 1)) }"#), "98\n");
    assert_eq!(out(r#"fn main() { println(char_at("abc", 9)) }"#), "-1\n");
    assert_eq!(
        out(r#"fn main() { println(char_at("abc", 0 - 1)) }"#),
        "-1\n"
    );
    assert_eq!(
        out(r#"fn main() { println(substr("abcdef", 1, 3)) }"#),
        "bcd\n"
    );
    // Past the end clamps to empty; the native version cannot panic and neither
    // may this one.
    assert_eq!(out(r#"fn main() { println(substr("abc", 9, 3)) }"#), "\n");
    assert_eq!(
        out(r#"fn main() { println(substr("abc", 1, 99)) }"#),
        "bc\n"
    );
    assert_eq!(
        out(r#"fn main() { println(starts_with("abcdef", "abc")) }"#),
        "1\n"
    );
    assert_eq!(
        out(r#"fn main() { println(starts_with("abcdef", "xyz")) }"#),
        "0\n"
    );
}

/// A binding that merely SHADOWS a `&mut` component name is not written through.
///
/// The write-through is keyed on the scope the loop pushed, not on the name
/// alone: an inner `let a` is a different binding in a different scope and has
/// nothing to do with the row.
#[test]
fn a_shadowing_binding_is_not_written_into_the_world() {
    let src = "component A { v: i64 }
    fn main() {
        spawn(A { v: 1 })
        for a in query<&mut A> {
            let mut a = A { v: 100 }
            a.v = 200
        }
        for c in query<&A> { println(c.v) }
    }";
    assert_eq!(out(src), "1\n");
}
