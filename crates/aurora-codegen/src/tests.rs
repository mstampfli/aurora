//! JIT tests: compile Aurora integer functions to native code and check that
//! results match expectations (and the interpreter).

use crate::{build_object, jit_call, jit_call_f64};
use aurora_parser::parse_str;
use object::{Object, ObjectSymbol, SymbolKind, SymbolScope};

fn compile_call(src: &str, entry: &str, args: &[i64]) -> i64 {
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()), "parse failed");
    jit_call(&module, entry, args).expect("jit failed")
}

fn compile_call_f64(src: &str, entry: &str, args: &[f64]) -> f64 {
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()), "parse failed");
    jit_call_f64(&module, entry, args).unwrap_or_else(|e| panic!("jit error: {e}"))
}

fn defined_text_symbol_scopes(obj: &[u8], name: &str) -> Vec<SymbolScope> {
    let file = object::File::parse(obj).expect("emitted object is not parseable");
    file.symbols()
        .filter(|sym| sym.is_definition() && sym.kind() == SymbolKind::Text)
        .filter_map(|sym| {
            if sym.name().ok()? == name {
                Some(sym.scope())
            } else {
                None
            }
        })
        .collect()
}

fn exported_text_symbols(obj: &[u8]) -> Vec<String> {
    let file = object::File::parse(obj).expect("emitted object is not parseable");
    let mut out: Vec<String> = file
        .symbols()
        .filter(|sym| sym.is_definition() && sym.kind() == SymbolKind::Text)
        .filter(|sym| sym.scope() != SymbolScope::Compilation)
        .filter_map(|sym| sym.name().ok().map(str::to_owned))
        .collect();
    out.sort();
    out
}

/// `assert` is a documented builtin the front end accepts, so the backend must
/// have a callee for it. It had none: every program calling `assert` failed to
/// lower, and before stubbing became loud the whole enclosing function silently
/// did nothing. Only the passing path can run in-process - a failing assert
/// aborts the process by design.
#[test]
fn assert_lowers_to_a_runtime_call() {
    let src = "fn twice(n: i64) -> i64 {\n assert(n > 0)\n n * 2\n }
    fn main() { println(twice(21)) }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()), "parse failed");
    let (_, failed) = build_object(&module).expect("object emission failed");
    assert!(failed.is_empty(), "`assert` did not lower: {failed:?}");
    assert_eq!(compile_call(src, "twice", &[21]), 42);
}

/// `sys_argc`/`sys_arg`/`sys_env` are table-driven end to end (one `scalar` row
/// and two `text` rows, no bespoke lowering), so this checks the generic text
/// dispatch as much as the builtins: a `str` result comes back as a real Aurora
/// string, and every out-of-range read is `""` rather than a crash.
#[test]
fn sys_builtins_read_the_process_environment() {
    let src = "fn argc() -> i64 { sys_argc() }\n\
               fn arg_len(i: i64) -> i64 { len(sys_arg(i)) }\n\
               fn env_len(name: str) -> i64 { len(sys_env(name)) }\n\
               fn set_len() -> i64 { env_len(\"AURORA_TEST_SET\") }\n\
               fn empty_len() -> i64 { env_len(\"AURORA_TEST_EMPTY\") }\n\
               fn missing_len() -> i64 { env_len(\"AURORA_TEST_MISSING_XYZ\") }\n\
               fn noname_len() -> i64 { env_len(\"\") }\n\
               fn main() { println(argc()) }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()), "parse failed");
    let (_, failed) = build_object(&module).expect("object emission failed");
    assert!(
        failed.is_empty(),
        "the sys_* builtins did not lower: {failed:?}"
    );

    // This test binary's own argv: at least the program name, which is not empty.
    let argc = compile_call(src, "argc", &[]);
    assert!(argc >= 1, "argc must count argv[0], got {argc}");
    assert!(
        compile_call(src, "arg_len", &[0]) > 0,
        "argv[0] must not be empty"
    );
    // Out of range in both directions, including the extremes.
    for i in [
        argc,
        argc + 1,
        1_000_000,
        -1,
        -1_000_000,
        i64::MIN,
        i64::MAX,
    ] {
        assert_eq!(
            compile_call(src, "arg_len", &[i]),
            0,
            "sys_arg({i}) must be empty"
        );
    }

    std::env::set_var("AURORA_TEST_SET", "value");
    std::env::set_var("AURORA_TEST_EMPTY", "");
    std::env::remove_var("AURORA_TEST_MISSING_XYZ");
    assert_eq!(compile_call(src, "set_len", &[]), 5);
    assert_eq!(
        compile_call(src, "empty_len", &[]),
        0,
        "an empty value reads as \"\""
    );
    assert_eq!(
        compile_call(src, "missing_len", &[]),
        0,
        "an unset variable reads as \"\""
    );
    assert_eq!(
        compile_call(src, "noname_len", &[]),
        0,
        "an empty name reads as \"\""
    );
}

#[test]
fn build_object_emits_aot_object_with_entry_symbol() {
    // AOT path: lowering to a native object file must succeed and embed the
    // wrapped entry symbol `aurora_user_main` (what the exe shim calls), without
    // exporting helper/prelude symbols that can interpose libc/driver symbols.
    let src = "fn helper(n: i64) -> i64 { n * 2 }
    fn main() { println(helper(21)) }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()), "parse failed");
    let (obj, failed) = build_object(&module).expect("object emission failed");
    assert!(
        failed.is_empty(),
        "unexpected stubbed functions: {failed:?}"
    );
    assert!(
        obj.len() > 64,
        "object file implausibly small: {} bytes",
        obj.len()
    );
    // The renamed entry symbol appears verbatim in the object's symbol table.
    let needle = b"aurora_user_main";
    assert!(
        obj.windows(needle.len()).any(|w| w == needle),
        "emitted object is missing the `aurora_user_main` entry symbol"
    );
    assert_eq!(
        exported_text_symbols(&obj),
        vec!["aurora_user_main"],
        "AOT objects should export only the entry point"
    );
    assert_eq!(
        defined_text_symbol_scopes(&obj, "helper"),
        vec![SymbolScope::Compilation],
        "non-entry Aurora functions must stay local to the object"
    );
    assert!(
        defined_text_symbol_scopes(&obj, "time")
            .into_iter()
            .all(|scope| scope == SymbolScope::Compilation),
        "prelude `time` must not be exported; it collides with libc time(3)"
    );
}

#[test]
fn generic_functions_monomorphize() {
    // A generic function is specialized per concrete type it's called with.
    let src = "fn id<T>(x: T) -> T { x }
    fn snd<A, B>(a: A, b: B) -> B { b }
    fn run() -> i64 { id(7) + id(35) + snd(999, 0) }"; // 7 + 35 + 0 = 42
    assert_eq!(compile_call(src, "run", &[]), 42);
}

#[test]
fn generic_enum_result_monomorphizes() {
    // A generic `Result<T, E>` specialized to one instantiation, with an
    // error path via early `return` — the foundation of error handling.
    let src = "enum Result<T, E> { Ok(T), Err(E) }
    fn safe_div(a: i64, b: i64) -> Result<i64, i64> {
        if b == 0 { return Result::Err(1) }
        Result::Ok(a / b)
    }
    fn unwrap_or(r: Result<i64, i64>, d: i64) -> i64 {
        match r { Result::Ok(v) => v, Result::Err(e) => d }
    }
    fn run() -> i64 {
        unwrap_or(safe_div(20, 4), 0) * 10 + unwrap_or(safe_div(1, 0), 9)  // 5*10 + 9 = 59
    }";
    assert_eq!(compile_call(src, "run", &[]), 59);
}

#[test]
fn question_mark_propagates_errors() {
    // `?` yields the Ok payload, or early-returns the Err from the enclosing fn.
    let src = "enum Result<T, E> { Ok(T), Err(E) }
    fn safe_div(a: i64, b: i64) -> Result<i64, i64> {
        if b == 0 { return Result::Err(7) }
        Result::Ok(a / b)
    }
    fn chain(a: i64, b: i64, c: i64) -> Result<i64, i64> {
        let x = safe_div(a, b)?
        let y = safe_div(x, c)?
        Result::Ok(y)
    }
    fn unwrap_or(r: Result<i64, i64>, d: i64) -> i64 {
        match r { Result::Ok(v) => v, Result::Err(e) => d }
    }
    fn run() -> i64 {
        unwrap_or(chain(100, 5, 2), 0) * 10 + unwrap_or(chain(100, 0, 2), 9)  // 10*10 + 9 = 109
    }";
    assert_eq!(compile_call(src, "run", &[]), 109);
}

#[test]
fn enum_returned_from_function_then_matched() {
    // Regression: a function returning an enum by value (sret), with an early
    // `return` of one variant, must be matchable correctly by the caller.
    let src = "enum Res { Ok(i64), Err(i64) }
    fn mk(x: i64) -> Res { if x < 0 { return Res::Err(0 - x) } Res::Ok(x) }
    fn run() -> i64 {
        let a = match mk(5) { Res::Ok(v) => v, Res::Err(e) => 0 - e }
        let b = match mk(0 - 3) { Res::Ok(v) => v, Res::Err(e) => e }
        a * 10 + b                   // 5*10 + 3 = 53
    }";
    assert_eq!(compile_call(src, "run", &[]), 53);
}

#[test]
fn par_for_runs_a_closure_across_threads() {
    // Data-parallel fill: `out[i] = i*i` computed across OS threads (disjoint
    // writes), then read back.
    let src = "fn run() -> i64 {
        let mut out = [0; 16]
        par_for(out, |i| i * i)
        out[3] + out[12]              // 9 + 144 = 153
    }";
    assert_eq!(compile_call(src, "run", &[]), 153);
}

#[test]
fn integer_min_max_abs_clamp_compile_and_run() {
    // Regression: these were float-only, so on i64 args they fell through to a
    // no-op stub. They must compile and compute the right integer result.
    assert_eq!(compile_call("fn run() -> i64 { min(3, 7) }", "run", &[]), 3);
    assert_eq!(compile_call("fn run() -> i64 { max(3, 7) }", "run", &[]), 7);
    assert_eq!(
        compile_call("fn run() -> i64 { min(0 - 2, 5) }", "run", &[]),
        -2
    );
    assert_eq!(
        compile_call("fn run() -> i64 { abs(0 - 9) }", "run", &[]),
        9
    );
    assert_eq!(compile_call("fn run() -> i64 { abs(4) }", "run", &[]), 4);
    assert_eq!(
        compile_call("fn run() -> i64 { clamp(12, 0, 10) }", "run", &[]),
        10
    );
    assert_eq!(
        compile_call("fn run() -> i64 { clamp(0 - 3, 0, 10) }", "run", &[]),
        0
    );
    assert_eq!(
        compile_call("fn run() -> i64 { clamp(5, 0, 10) }", "run", &[]),
        5
    );
}

#[test]
fn logical_and_or_are_canonical_and_short_circuit() {
    // Was lowered to eager bitwise band/bor: `2 and 3` gave band(2,3)=2, not 1.
    assert_eq!(
        compile_call(
            "fn run() -> i64 { if 2 and 3 { 1 } else { 0 } }",
            "run",
            &[]
        ),
        1
    );
    assert_eq!(
        compile_call(
            "fn run() -> i64 { if 2 and 1 { 7 } else { 9 } }",
            "run",
            &[]
        ),
        7
    );
    assert_eq!(
        compile_call(
            "fn run() -> i64 { if 0 and 1 { 7 } else { 9 } }",
            "run",
            &[]
        ),
        9
    );
    assert_eq!(
        compile_call("fn run() -> i64 { if 5 or 0 { 7 } else { 9 } }", "run", &[]),
        7
    );
    assert_eq!(
        compile_call("fn run() -> i64 { if 0 or 0 { 7 } else { 9 } }", "run", &[]),
        9
    );
    // Short-circuit: the right side must NOT be evaluated when the left decides
    // it. If `and` evaluated `arr[i]` here (i=5, out of bounds) it would abort.
    let sc = "fn run() -> i64 {
        let a = [10, 20, 30]
        let i = 5
        if i < 3 and a[i] > 0 { 1 } else { 0 }
    }";
    assert_eq!(compile_call(sc, "run", &[]), 0);
}

#[test]
fn transcendental_math_builtins_compile_and_run() {
    // Regression: sin/cos/tan/pow/log/exp/clamp must actually compile (host
    // calls into libm), not silently fall back to a no-op stub. The stub bug
    // made the whole calling function return 0 / do nothing, so asserting a
    // post-call computation runs is the key check.
    assert!((compile_call_f64("fn run() -> f64 { cos(0.0) }", "run", &[]) - 1.0).abs() < 1e-9);
    assert!((compile_call_f64("fn run() -> f64 { sin(0.0) }", "run", &[]) - 0.0).abs() < 1e-9);
    // Code after the math call must still execute (the stub bug dropped it).
    let after = "fn run() -> f64 {
        let c = cos(0.0)
        c + 41.0
    }";
    assert!((compile_call_f64(after, "run", &[]) - 42.0).abs() < 1e-9);
    assert!(
        (compile_call_f64("fn run() -> f64 { pow(2.0, 10.0) }", "run", &[]) - 1024.0).abs() < 1e-6
    );
    assert!(
        (compile_call_f64("fn run() -> f64 { clamp(5.0, 0.0, 1.0) }", "run", &[]) - 1.0).abs()
            < 1e-9
    );
    assert!(
        (compile_call_f64("fn run() -> f64 { clamp(0.0 - 5.0, 0.0, 1.0) }", "run", &[]) - 0.0)
            .abs()
            < 1e-9
    );
    // In a loop (the OVERCLOCK mouse-look case): accumulate cos over iterations.
    let loopy = "fn run() -> f64 {
        let mut n = 0
        let mut acc = 0.0
        while n < 4 {
            acc = acc + cos(0.0)
            n = n + 1
        }
        acc
    }";
    assert!((compile_call_f64(loopy, "run", &[]) - 4.0).abs() < 1e-9);
}

#[test]
fn dyn_trait_dispatches_dynamically() {
    // One `dyn Trait` parameter dispatches to the concrete impl at runtime
    // (via a type-id switch — true dynamic dispatch).
    let src = "trait Speaker { fn speak(self) -> i64 }
    struct Cat { hp: i64 }
    struct Dog { hp: i64 }
    impl Speaker for Cat { fn speak(self) -> i64 { 3 } }
    impl Speaker for Dog { fn speak(self) -> i64 { 5 } }
    fn hear(s: dyn Speaker) -> i64 { s.speak() }
    fn run() -> i64 { hear(Cat { hp: 1 }) * 10 + hear(Dog { hp: 2 }) }"; // 3*10 + 5 = 35
    assert_eq!(compile_call(src, "run", &[]), 35);
}

#[test]
fn traits_dispatch_statically_through_generics() {
    // A trait + two impls + a trait-bounded generic resolve to the concrete
    // method per instantiation (static dispatch, no vtable).
    let src = "trait Speaker { fn speak(self) -> i64 }
    struct Cat { hp: i64 }
    struct Dog { hp: i64 }
    impl Speaker for Cat { fn speak(self) -> i64 { 3 } }
    impl Speaker for Dog { fn speak(self) -> i64 { 5 } }
    fn yell<T: Speaker>(x: T) -> i64 { x.speak() * 10 }
    fn run() -> i64 { yell(Cat { hp: 1 }) + yell(Dog { hp: 2 }) }"; // 30 + 50 = 80
    assert_eq!(compile_call(src, "run", &[]), 80);
}

#[test]
fn generic_struct_monomorphizes_with_methods() {
    // A generic struct + impl, instantiated at two types, drives a real generic
    // collection (a bounded stack of `T`).
    let src = "struct Stack<T> { data: [T; 8], len: i64 }
    impl Stack<T> {
        fn push(self, x: T) { self.data[self.len] = x\n self.len = self.len + 1 }
        fn get(self, i: i64) -> T { self.data[i] }
    }
    fn run() -> i64 {
        let mut s = Stack { data: [0; 8], len: 0 }
        s.push(11)
        s.push(22)
        s.push(33)
        s.get(0) + s.get(2)          // 11 + 33 = 44
    }";
    assert_eq!(compile_call(src, "run", &[]), 44);
}

#[test]
fn generic_pair_struct_holds_two_types() {
    let src = "struct Pair<A, B> { a: A, b: B }
    impl Pair<A, B> { fn first(self) -> A { self.a } }
    fn run() -> i64 {
        let p = Pair { a: 7, b: 2.5 }   // A=i64, B=f64
        p.first() * 6                    // 42
    }";
    assert_eq!(compile_call(src, "run", &[]), 42);
}

#[test]
fn generic_over_struct_monomorphizes() {
    // Generics specialize over aggregate types too (a struct flows through `T`).
    let src = "struct V2 { x: i64, y: i64 }
    fn wrap<T>(v: T) -> T { v }
    fn run() -> i64 {
        let a = wrap(V2 { x: 3, y: 4 })
        a.x * 10 + a.y                  // 34
    }";
    assert_eq!(compile_call(src, "run", &[]), 34);
}

#[test]
fn strings_are_first_class_values() {
    // String literals bind to variables, concatenate, and report their length.
    let src = "fn run() -> i64 {
        let a = \"foo\"
        let b = a + \"bar\" + \"!\"
        len(b)                       // \"foobar!\" => 7
    }";
    assert_eq!(compile_call(src, "run", &[]), 7);
}

#[test]
fn string_equality_and_conversion_compile() {
    // `==` compares by bytes; `str(n)` converts an int, then concatenates.
    let src = "fn run() -> i64 {
        let s = \"n=\" + str(42)
        let eq = if s == \"n=42\" { 1 } else { 0 }
        eq * 100 + len(s)            // 1*100 + 4 = 104
    }";
    assert_eq!(compile_call(src, "run", &[]), 104);
}

#[test]
fn string_params_and_returns_compile() {
    // Strings pass through function boundaries (by-value aggregate / sret).
    let src = "fn wrap(s: str) -> str { \"[\" + s + \"]\" }
    fn run() -> i64 { len(wrap(\"hi\")) }"; // \"[hi]\" => 4
    assert_eq!(compile_call(src, "run", &[]), 4);
}

#[test]
fn if_without_else_in_tail_position_is_a_statement() {
    // Regression: an `if` with no `else` as a block's final expression lowers as
    // a statement (no value), rather than erroring as a value-`if`.
    let src = "fn run() -> i64 {
        let mut x = 0
        if 1 < 2 { x = 5 }
        x
    }";
    assert_eq!(compile_call(src, "run", &[]), 5);
}

#[test]
fn main_with_native_print_compiles_and_runs() {
    // A `main` that loops and prints must compile to native code (not be stubbed)
    // and run, producing output via the linked host print functions.
    let src = "fn fib(n: i64) -> i64 { if n < 2 { return n } fib(n - 1) + fib(n - 2) }
    fn main() {
        let mut s = 0
        for i in 1..=10 { s += i }
        println(s)        // 55
        println(fib(15))  // 610
        println(\"compiled and running natively\")
    }";
    let (m, _) = parse_str(src);
    let jit = crate::build(&m).unwrap();
    assert!(
        jit.compiled("main"),
        "main should compile to native code, not be stubbed"
    );
    assert!(jit.compiled("fib"));
    // Executes native machine code (output goes to stdout).
    jit.call_i64("main", &[]).unwrap();
}

#[test]
fn structs_compile_natively() {
    let src = "struct Point { x: i64, y: i64 }
    fn dist_sq() -> i64 {
        let mut p = Point { x: 3, y: 4 }
        p.x = p.x * 2
        p.x * p.x + p.y * p.y      // 36 + 16 = 52
    }";
    assert_eq!(compile_call(src, "dist_sq", &[]), 52);
}

#[test]
fn arrays_compile_natively() {
    let src = "fn sum_array() -> i64 {
        let xs = [10, 20, 30, 40]
        let mut total = 0
        for v in xs { total += v }
        total + xs[1]              // 100 + 20 = 120
    }";
    assert_eq!(compile_call(src, "sum_array", &[]), 120);
}

#[test]
fn tuples_compile_natively() {
    let src = "fn tup() -> i64 {
        let t = (7, 6)
        let (a, b) = t
        a * b                      // 42
    }";
    assert_eq!(compile_call(src, "tup", &[]), 42);
}

#[test]
fn struct_methods_compile_natively() {
    let src = "struct Counter { n: i64 }
    impl Counter {
        fn get(&self) -> i64 { self.n }
        fn plus(&self, k: i64) -> i64 { self.n + k }
    }
    fn run() -> i64 {
        let c = Counter { n: 40 }
        c.get() + c.plus(2)        // 40 + 42 = 82
    }";
    assert_eq!(compile_call(src, "run", &[]), 82);
}

#[test]
fn struct_main_runs_natively() {
    // The whole compute.aur-style program compiles (no interpreter fallback).
    let src = "struct V { x: i64, y: i64 }
    fn main() {
        let mut p = V { x: 3, y: 4 }
        p.x = p.x * 10
        println(p.x + p.y)         // 34
        let xs = [2, 4, 6, 8]
        let mut acc = 0
        for v in xs { acc += v }
        println(acc)               // 20
    }";
    let (m, _) = parse_str(src);
    let jit = crate::build(&m).unwrap();
    assert!(
        jit.compiled("main"),
        "struct/array main must compile natively"
    );
    jit.call_i64("main", &[]).unwrap();
}

#[test]
fn enums_and_match_compile_natively() {
    let src = "enum Shape { Circle(i64), Rect(i64, i64) }
    impl Shape {
        fn area(&self) -> i64 {
            match self {
                Shape::Circle(r) => 3 * r * r,
                Shape::Rect(w, h) => w * h,
            }
        }
    }
    fn run() -> i64 {
        let c = Shape::Circle(2)
        let r = Shape::Rect(3, 4)
        c.area() + r.area()        // 12 + 12 = 24
    }";
    assert_eq!(compile_call(src, "run", &[]), 24);
}

#[test]
fn match_on_scalar_literals_compiles() {
    let src = "fn sign(n: i64) -> i64 {
        match n {
            0 => 0,
            _ => if n > 0 { 1 } else { -1 },
        }
    }";
    assert_eq!(compile_call(src, "sign", &[0]), 0);
    assert_eq!(compile_call(src, "sign", &[5]), 1);
    assert_eq!(compile_call(src, "sign", &[-9]), -1);
}

#[test]
fn closures_and_higher_order_compile_natively() {
    let src = "fn apply(f: fn(i64) -> i64, v: i64) -> i64 { f(v) }
    fn run() -> i64 {
        let triple = |n| n * 3
        apply(triple, 14)          // 42
    }";
    assert_eq!(compile_call(src, "run", &[]), 42);
}

#[test]
fn capturing_closures_compile_natively() {
    // The closure captures `base` and `scale` from the enclosing scope.
    let src = "fn apply(f: fn(i64) -> i64, v: i64) -> i64 { f(v) }
    fn run() -> i64 {
        let base = 100
        let scale = 3
        let f = |x| x * scale + base
        f(5) + apply(f, 10)        // 115 + 130 = 245
    }";
    assert_eq!(compile_call(src, "run", &[]), 245);
}

#[test]
fn pipe_operator_compiles_natively() {
    let src = "fn double(x: i64) -> i64 { x * 2 }
    fn inc(x: i64) -> i64 { x + 1 }
    fn run() -> i64 { 20 |> double |> inc }"; // double(20)=40, inc(40)=41
    assert_eq!(compile_call(src, "run", &[]), 41);
}

#[test]
fn nested_structs_compile() {
    // A struct whose fields are themselves structs (common in games).
    let src = "struct V2 { x: i64, y: i64 }
    struct Body { pos: V2, vel: V2 }
    fn run() -> i64 {
        let mut b = Body { pos: V2 { x: 0, y: 0 }, vel: V2 { x: 3, y: 4 } }
        b.pos.x = b.pos.x + b.vel.x
        b.pos.y = b.pos.y + b.vel.y
        b.pos.x * 10 + b.pos.y      // 30 + 4 = 34
    }";
    assert_eq!(compile_call(src, "run", &[]), 34);
}

#[test]
fn enum_with_aggregate_payload_compiles() {
    // An enum variant carrying a struct payload (and a mixed struct+scalar
    // variant) — construction stores the aggregate inline, match binds it back.
    let src = "struct V2 { x: i64, y: i64 }
    enum Shape { Dot, Box(V2), Seg(V2, i64) }
    fn area(s: Shape) -> i64 {
        match s {
            Shape::Dot => 0,
            Shape::Box(v) => v.x * v.y,
            Shape::Seg(v, n) => v.x + v.y + n,
        }
    }
    fn run() -> i64 {
        let a = Shape::Box(V2 { x: 3, y: 4 })          // 12
        let b = Shape::Seg(V2 { x: 10, y: 20 }, 5)     // 35
        area(a) + area(b) + area(Shape::Dot)           // 47
    }";
    assert_eq!(compile_call(src, "run", &[]), 47);
}

#[test]
fn aggregate_by_value_functions_compile() {
    // Functions taking and returning structs by value (sret convention).
    let src = "struct V3 { x: i64, y: i64, z: i64 }
    fn add(a: V3, b: V3) -> V3 { V3 { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z } }
    fn dot(a: V3, b: V3) -> i64 { a.x * b.x + a.y * b.y + a.z * b.z }
    fn run() -> i64 {
        let p = V3 { x: 1, y: 2, z: 3 }
        let q = V3 { x: 10, y: 20, z: 30 }
        let s = add(p, q)
        s.x + s.y + s.z + dot(p, q)   // (11+22+33) + 140 = 206
    }";
    assert_eq!(compile_call(src, "run", &[]), 206);
}

#[test]
fn ecs_compiles_to_native() {
    // spawn + a system that mutates components through a `&mut` query + reading
    // them back — all native, with writes persisting through world pointers.
    let src = "component Position { x: i64 }
    component Velocity { x: i64 }
    system integrate() {
        for (p, v) in query<&mut Position, &Velocity> { p.x += v.x }
    }
    fn run() -> i64 {
        spawn(Position { x: 0 }, Velocity { x: 5 })
        spawn(Position { x: 100 }, Velocity { x: -1 })
        run_systems()
        run_systems()
        let mut total = 0
        for p in query<&Position> { total += p.x }
        total                      // (0+10) + (100-2) = 108
    }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();
    assert!(jit.compiled("run"), "ECS code must compile natively");
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 108);
}

#[test]
fn astar_pathfinding_routes_around_walls() {
    // Real A* (the `pathfinding` crate) via builtins: a wall column forces the
    // path to detour, so the route is 13 cells (12 steps) instead of 5.
    let src = "fn run() -> i64 {
        nav_init(5, 5)
        nav_wall(2, 0, 1)
        nav_wall(2, 1, 1)
        nav_wall(2, 2, 1)
        nav_wall(2, 3, 1)
        nav_find(0, 0, 4, 0)
    }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 13);
}

#[test]
fn rapier_physics_impulse_and_raycast() {
    // Thicker physics bindings: an impulse imparts velocity, and a raycast
    // measures the distance to a wall.
    let src = "fn run() -> i64 {
        phys_init(0.0, 0.0)
        let b = phys_add(0.0, 0.0, 5.0, 5.0, 1)
        phys_apply_impulse(b, 1000.0, 0.0)
        let mut i = 0
        while i < 60 {
            phys_step(0.016666)
            i = i + 1
        }
        let moved = phys_x(b) as i64
        phys_init(0.0, 0.0)
        phys_add(50.0, 0.0, 5.0, 20.0, 0)
        phys_step(0.016666)
        let hit = phys_raycast(0.0, 0.0, 1.0, 0.0, 100.0) as i64
        moved * 100 + hit
    }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();
    let r = jit.call_i64("run", &[]).unwrap();
    let (moved, hit) = (r / 100, r % 100);
    assert!(
        (moved - 10).abs() <= 1,
        "impulse should move ~10, got {moved}"
    );
    assert_eq!(hit, 45, "raycast distance to wall");
}

#[test]
fn rapier_physics_body_falls_and_rests_on_floor() {
    // Real rigid-body physics (Rapier) via builtins: a dynamic box falls under
    // gravity and comes to rest on a static floor.
    let src = "fn run() -> i64 {
        phys_init(0.0, 100.0)
        phys_add(50.0, 200.0, 60.0, 10.0, 0)
        let ball = phys_add(50.0, 0.0, 10.0, 10.0, 1)
        let mut i = 0
        while i < 240 {
            phys_step(0.016666)
            i = i + 1
        }
        phys_y(ball) as i64
    }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();
    let y = jit.call_i64("run", &[]).unwrap();
    // Floor top is at 190; the box (half-height 10) rests with centre near 180.
    assert!(
        (y - 180).abs() <= 2,
        "ball should rest on the floor, got y={y}"
    );
}

#[test]
fn f32_closures_compile_and_run() {
    // Closures now support `f32` params/captures/returns via the bitcasting ABI.
    let src = "fn run() -> i64 {
        let scale = 2.5 as f32
        let f = |x: f32| x * scale
        let g = |a: f32, b: f32| a + b
        (f(4.0 as f32) + g(1.5 as f32, 2.0 as f32)) as i64   // 10.0 + 3.5 = 13
    }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 13);
}

#[test]
fn ffi_marshals_f32_aggregates_to_c_layout() {
    // An Aurora `[f32; 3]` (8-byte slots) is repacked to C's 4-byte-packed
    // `float[3]` before the call. `aurora_ffi_dotf` is a Rust `extern "C"`
    // dot-product over two `float` buffers.
    let src = "@extern fn aurora_ffi_dotf(a: [f32; 3], b: [f32; 3], n: i64) -> f32
    fn run() -> i64 {
        let u = [1.0 as f32, 2.0 as f32, 3.0 as f32]
        let v = [4.0 as f32, 5.0 as f32, 6.0 as f32]
        aurora_ffi_dotf(u, v, 3) as i64        // 32
    }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 32);
}

#[test]
fn ffi_passes_arrays_and_structs_by_pointer() {
    // Aurora arrays/structs of f64 are contiguous 8-byte slots, so they pass to
    // a C-ABI function as `const double*`. `aurora_ffi_dot` is a Rust
    // `extern "C"` dot-product over two buffers.
    let src = "@extern fn aurora_ffi_dot(a: [f64; 3], b: [f64; 3], n: i64) -> f64
    struct V3 { x: f64, y: f64, z: f64 }
    @extern(\"aurora_ffi_dot\") fn dot3(a: V3, b: V3, n: i64) -> f64
    fn run() -> i64 {
        let u = [1.0, 2.0, 3.0]
        let v = [4.0, 5.0, 6.0]
        let p = V3 { x: 2.0, y: 0.0, z: 1.0 }
        let q = V3 { x: 3.0, y: 9.0, z: 4.0 }
        (aurora_ffi_dot(u, v, 3) + dot3(p, q, 3)) as i64   // 32 + 10 = 42
    }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 42);
}

#[test]
fn ffi_calls_a_c_library_function() {
    // `@extern` binds a C-ABI symbol (here libm's `hypot`/`cbrt`); the call
    // lowers to a normal call and resolves against the registered C symbols.
    let src = "@extern fn hypot(x: f64, y: f64) -> f64
    @extern fn cbrt(x: f64) -> f64
    fn run() -> i64 { (hypot(3.0, 4.0) + cbrt(27.0)) as i64 }"; // 5 + 3 = 8
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 8);
}

#[test]
fn float_closures_compile_and_run() {
    // Closures involving `f64` (parameter, capture, and return) now work via a
    // bitcasting calling convention. `scale` is captured (f64), `x` is an f64
    // parameter, the body returns f64, and the result is used in arithmetic.
    let src = "fn run() -> i64 {
        let scale = 3.0
        let f = |x: f64| x * scale
        let r = f(2.0) + f(5.0) + 0.5     // 6.0 + 15.0 + 0.5 = 21.5
        r as i64                          // 21
    }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 21);
}

#[test]
fn i64_closures_still_work_after_float_support() {
    // Regression: the integer closure path (used by `par_for`, etc.) is
    // unchanged — including unannotated params.
    let src = "fn run() -> i64 {
        let k = 3
        let f = |i| i * i + k
        f(7)                              // 49 + 3 = 52
    }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 52);
}

#[test]
fn unannotated_float_closure_param_is_inferred() {
    // `|x| x * scale` with an f64 capture: the unannotated parameter's type is
    // inferred from its use (`x * scale` ⇒ `x: f64`), so it compiles and runs
    // correctly without an explicit annotation.
    let src = "fn run() -> i64 {
        let scale = 2.0
        let f = |x| x * scale
        f(4.0) as i64       // 8.0 -> 8
    }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 8);
}

#[test]
fn bitwise_builtins_compute_correctly() {
    // Integer bit ops (flags/masks/packing): `&`/`|` are taken by references and
    // closures, so these are functions.
    let src = "fn run() -> i64 {
        band(12, 10) + bor(12, 3) * 100 + bxor(12, 10) * 10000
            + shl(1, 4) * 1000000 + shr(256, 2) * 100000000
    }";
    // 8 + 15*100 + 6*10000 + 16*1000000 + 64*100000000 = 6,416,061,508
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 6_416_061_508);
}

#[test]
fn dyn_dispatch_with_f64_params_and_return() {
    // Regression: a `dyn Trait` method taking and returning `f64`. The dynamic
    // dispatch's fallthrough default used `iconst` for the return type, which is
    // invalid IR for a float and panicked the verifier; it must dispatch and
    // compute correctly instead.
    let src = "trait Scale { fn by(self, k: f64) -> f64 }
    struct Box { v: f64 }
    impl Scale for Box { fn by(self, k: f64) -> f64 { self.v * k } }
    fn apply(s: dyn Scale, k: f64) -> f64 { s.by(k) }
    fn run() -> i64 {
        let b = Box { v: 3.0 }
        apply(b, 2.5) as i64        // 7.5 -> 7
    }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 7);
}

#[test]
fn nested_generic_instantiation_compiles() {
    // A generic struct parameterized by another generic instantiation
    // (`Box<Box<i64>>`) — the inner `Box$i64` is what the outer field is typed
    // as, recursively. Triple nesting and a mix work too.
    let src = "struct Box<T> { v: T }
    fn run() -> i64 {
        let a = Box { v: Box { v: 40 } }
        let b: Box<Box<i64>> = Box { v: Box { v: 2 } }
        let c = Box { v: Box { v: Box { v: 100 } } }
        a.v.v + b.v.v + c.v.v.v          // 40 + 2 + 100 = 142
    }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 142);
}

#[test]
fn nested_generic_with_two_params_compiles() {
    // `Pair<Box<i64>, i64>`: a multi-param generic whose first arg is itself a
    // generic instantiation.
    let src = "struct Box<T> { v: T }
    struct Pair<A, B> { a: A, b: B }
    fn run() -> i64 {
        let p = Pair { a: Box { v: 30 }, b: 12 }
        p.a.v + p.b                       // 42
    }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 42);
}

#[test]
fn generic_enum_multiple_instantiations_compile_correctly() {
    // `Opt<i64>` and `Opt<f64>` in one program. Each construction/match is
    // resolved to its instantiation from the annotations, so the f64 payload is
    // NOT read back as i64 bits (the bug this feature fixes).
    let src = "enum Opt<T> { Some(T), None }
    fn fi() -> Opt<i64> { Opt::Some(10) }
    fn ff() -> Opt<f64> { Opt::Some(2.5) }
    fn run() -> i64 {
        let a: Opt<i64> = fi()
        let b: Opt<f64> = ff()
        let mut r = 0
        match a { Opt::Some(x) => r = r + x, Opt::None => r = r + 0 }
        match b { Opt::Some(y) => r = r + (y as i64), Opt::None => r = r + 0 }
        r                       // 10 + 2 = 12
    }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 12);
}

#[test]
fn unresolvable_generic_enum_instantiation_errors_not_miscompiles() {
    // Two instantiations exist. `Opt::Some(v)` constructs from a parameter whose
    // type can't be inferred from a literal, and there's no annotation to pin
    // it — so the instantiation is genuinely ambiguous. The compiler must reject
    // this (resolve-or-error), never silently pick a layout and miscompile.
    let src = "enum Opt<T> { Some(T), None }
    fn fi() -> Opt<i64> { Opt::Some(1) }
    fn ff() -> Opt<f64> { Opt::Some(1.5) }
    fn mk(v: i64) -> i64 {
        let c = Opt::Some(v)
        match c { Opt::Some(x) => x, Opt::None => 0 }
    }
    fn run() -> i64 { mk(9) }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let err = crate::build(&module)
        .err()
        .expect("must reject unresolvable instantiation");
    assert!(err.contains("instantiation of generic enum"), "got: {err}");
}

#[test]
fn generic_enum_instantiation_inferred_from_payload_literal() {
    // No type annotations anywhere: the instantiation is inferred from each
    // construction's payload literal (`Opt::Some(2.5)` ⇒ `Opt<f64>`), so the
    // f64 payload keeps its own layout instead of being read as i64 bits.
    let src = "enum Opt<T> { Some(T), None }
    fn run() -> i64 {
        let a = Opt::Some(10)
        let b = Opt::Some(2.5)
        let mut r = 0
        match a { Opt::Some(x) => r = r + x, Opt::None => r = r + 0 }
        match b { Opt::Some(y) => r = r + (y as i64), Opt::None => r = r + 0 }
        r                       // 10 + 2 = 12
    }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 12);
}

#[test]
fn nonconflicting_systems_run_in_parallel() {
    // `move_sys` writes Position, `heal_sys` writes Health — disjoint access,
    // no ordering — so the scheduler fuses them into one layer and runs them
    // concurrently on worker threads via `aurora_run_parallel`. Both must see
    // the same shared world and their writes must persist.
    let src = "component Position { x: i64 }
    component Health { hp: i64 }
    system move_sys() {
        for p in query<&mut Position> { p.x += 1 }
    }
    system heal_sys() {
        for h in query<&mut Health> { h.hp += 10 }
    }
    fn run() -> i64 {
        spawn(Position { x: 0 }, Health { hp: 0 })
        spawn(Position { x: 0 }, Health { hp: 0 })
        spawn(Position { x: 0 }, Health { hp: 0 })
        run_systems()
        run_systems()
        let mut total = 0
        for p in query<&Position> { total += p.x }   // 3 ents * 2 runs * 1  = 6
        for h in query<&Health>   { total += h.hp }  // 3 ents * 2 runs * 10 = 60
        total                                        // = 66
    }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    // The two independent systems must form a single concurrent layer.
    let layers = aurora_ast::parallel_layers(&module);
    assert_eq!(
        layers,
        vec![vec![0, 1]],
        "independent systems fuse into one parallel layer"
    );
    let jit = crate::build(&module).unwrap();
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 66);
}

#[test]
fn parallel_scheduler_is_correct_under_contention() {
    // Three independent systems (disjoint components) over 40 entities, with
    // 25 scheduler iterations. They fuse into one concurrent layer, so each
    // iteration runs three threads against the shared world — 75 concurrent
    // batches in one run. A data race or lost write would make the exact totals
    // drift; disjoint component access makes the result deterministic (6000).
    let src = "component A { v: i64 }
    component B { v: i64 }
    component C { v: i64 }
    system bump_a() { for x in query<&mut A> { x.v += 1 } }
    system bump_b() { for x in query<&mut B> { x.v += 2 } }
    system bump_c() { for x in query<&mut C> { x.v += 3 } }
    fn run() -> i64 {
        let mut i = 0
        while i < 40 {
            spawn(A { v: 0 }, B { v: 0 }, C { v: 0 })
            i += 1
        }
        let mut r = 0
        while r < 25 {
            run_systems()
            r += 1
        }
        let mut total = 0
        for x in query<&A> { total += x.v }   // 40 * 25 * 1 = 1000
        for x in query<&B> { total += x.v }   // 40 * 25 * 2 = 2000
        for x in query<&C> { total += x.v }   // 40 * 25 * 3 = 3000
        total                                 // = 6000
    }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    assert_eq!(
        aurora_ast::parallel_layers(&module),
        vec![vec![0, 1, 2]],
        "three independent systems fuse into one concurrent layer"
    );
    let jit = crate::build(&module).unwrap();
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 6000);
}

#[test]
fn conflicting_systems_serialize_in_order() {
    // `b` writes Position after `a` writes it — conflicting and explicitly
    // ordered, so they must land in separate layers in declaration order and
    // execute sequentially (never concurrently).
    let src = "component Position { x: i64 }
    system a() { for p in query<&mut Position> { p.x += 1 } }
    system b() after(a) { for p in query<&mut Position> { p.x = p.x * 2 } }
    fn run() -> i64 {
        spawn(Position { x: 0 })
        run_systems()                 // a: 0 -> 1, then b: 1 -> 2
        let mut total = 0
        for p in query<&Position> { total += p.x }
        total                         // = 2
    }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let layers = aurora_ast::parallel_layers(&module);
    assert_eq!(
        layers,
        vec![vec![0], vec![1]],
        "conflicting systems stay ordered in separate layers"
    );
    let jit = crate::build(&module).unwrap();
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 2);
}

#[test]
fn arithmetic() {
    let src = "fn calc(a: i64, b: i64) -> i64 { a * b + 2 }";
    assert_eq!(compile_call(src, "calc", &[5, 8]), 42);
}

#[test]
fn comparison_returns_bool_as_int() {
    let src = "fn gt(a: i64, b: i64) -> i64 { a > b }";
    assert_eq!(compile_call(src, "gt", &[7, 3]), 1);
    assert_eq!(compile_call(src, "gt", &[1, 9]), 0);
}

#[test]
fn if_as_value() {
    let src = "fn max(a: i64, b: i64) -> i64 { if a > b { a } else { b } }";
    assert_eq!(compile_call(src, "max", &[3, 9]), 9);
    assert_eq!(compile_call(src, "max", &[12, 4]), 12);
}

#[test]
fn nested_else_if_chain_as_value() {
    // `if .. else if .. else ..` is a value-if whose else is another if-expr.
    let src = "fn sign(x: i64) -> i64 {
        if x > 0 { 1 } else if x < 0 { -1 } else { 0 }
    }";
    assert_eq!(compile_call(src, "sign", &[5]), 1);
    assert_eq!(compile_call(src, "sign", &[-3]), -1);
    assert_eq!(compile_call(src, "sign", &[0]), 0);
}

#[test]
fn recursion_factorial() {
    let src = "fn fact(n: i64) -> i64 {
        if n <= 1 { return 1 }
        n * fact(n - 1)
    }";
    assert_eq!(compile_call(src, "fact", &[5]), 120);
    assert_eq!(compile_call(src, "fact", &[10]), 3628800);
}

// `recursion_fibonacci_matches_interpreter` used to live here. It read
// `let interp = match aurora_interp_eval(..) { Some(v) => v, None => native }`
// against a stub that returned `None` unconditionally, so the whole assertion
// was `assert_eq!(native, native)` and it could never have failed. A test named
// "matches_interpreter" that compares a value with itself is worse than no test,
// because it reads as done to whoever comes next.
//
// The real comparison is `tests/backend_agreement.rs`, which runs both backends
// and asserts a concrete expected string for each case - so they cannot pass by
// being wrong together either.
#[test]
fn recursion_fibonacci() {
    let src = "fn fib(n: i64) -> i64 {
        if n < 2 { return n }
        fib(n - 1) + fib(n - 2)
    }";
    assert_eq!(compile_call(src, "fib", &[20]), 6765);
}

#[test]
fn let_bindings_and_loops_free_logic() {
    let src = "fn poly(x: i64) -> i64 {
        let a = x * x
        let b = a + x
        b + 7
    }";
    assert_eq!(compile_call(src, "poly", &[5]), 37); // 25 + 5 + 7
}

#[test]
fn logical_operators() {
    let src = "fn both(a: i64, b: i64) -> i64 { (a > 0) and (b > 0) }";
    assert_eq!(compile_call(src, "both", &[1, 1]), 1);
    assert_eq!(compile_call(src, "both", &[1, 0]), 0);
}

#[test]
fn while_loop_and_assignment_compile_natively() {
    // Iterative sum 1..=n with a mutable accumulator and counter.
    let src = "fn sum_to(n: i64) -> i64 {
        let mut total = 0
        let mut i = 1
        while i <= n {
            total = total + i
            i = i + 1
        }
        total
    }";
    assert_eq!(compile_call(src, "sum_to", &[100]), 5050);
    assert_eq!(compile_call(src, "sum_to", &[10]), 55);
}

#[test]
fn for_range_loop_compiles_natively() {
    // The same `for i in 1..=n` pattern used by examples/compute.aur.
    let src = "fn sum_to(n: i64) -> i64 {
        let mut total = 0
        for i in 1..=n { total += i }
        total
    }";
    assert_eq!(compile_call(src, "sum_to", &[100]), 5050);
    // Exclusive range too.
    let src2 = "fn count(n: i64) -> i64 {
        let mut c = 0
        for i in 0..n { c += 1 }
        c
    }";
    assert_eq!(compile_call(src2, "count", &[7]), 7);
}

#[test]
fn compound_assignment_in_loop() {
    let src = "fn powers(n: i64) -> i64 {
        let mut x = 1
        let mut k = 0
        while k < n {
            x *= 2
            k += 1
        }
        x
    }";
    assert_eq!(compile_call(src, "powers", &[10]), 1024);
}

#[test]
fn float_arithmetic() {
    let src = "fn dist2(x: f64, y: f64) -> f64 { x * x + y * y }";
    assert_eq!(compile_call_f64(src, "dist2", &[3.0, 4.0]), 25.0);
}

#[test]
fn native_math_intrinsics() {
    // sqrt(x*x + y*y) compiles to native fsqrt + arithmetic.
    let src = "fn dist(x: f64, y: f64) -> f64 { sqrt(x * x + y * y) }";
    assert_eq!(compile_call_f64(src, "dist", &[3.0, 4.0]), 5.0);

    let src2 = "fn clamp_hi(x: f64) -> f64 { min(x, 10.0) }";
    assert_eq!(compile_call_f64(src2, "clamp_hi", &[42.0]), 10.0);
    assert_eq!(compile_call_f64(src2, "clamp_hi", &[3.0]), 3.0);
}

#[test]
fn float_if_and_comparison() {
    let src = "fn clamp_pos(x: f64) -> f64 { if x < 0.0 { 0.0 } else { x } }";
    assert_eq!(compile_call_f64(src, "clamp_pos", &[-2.5]), 0.0);
    assert_eq!(compile_call_f64(src, "clamp_pos", &[3.5]), 3.5);
}

#[test]
fn int_to_float_cast() {
    // `n` is an i64 local; `n as f64` lowers to fcvt_from_sint.
    let src = "fn cast_test() -> f64 {
        let n = 7
        (n as f64) / 2.0
    }";
    assert_eq!(compile_call_f64(src, "cast_test", &[]), 3.5);
}

#[test]
fn float_recursion() {
    // Sum 1.0 + 0.5 + 0.25 + ... via recursion (geometric series).
    let src = "fn geo(n: i64, x: f64) -> f64 {
        if n <= 0 { return 0.0 }
        x + geo(n - 1, x / 2.0)
    }";
    // geo(3, 1.0) = 1 + 0.5 + 0.25 = 1.75
    let (module, _) = parse_str(src);
    let jit = crate::build(&module).unwrap();
    // mixed (i64, f64) signature: callable internally; verify via a wrapper.
    let _ = jit; // internal-only; checked indirectly below
    let wrapped = "fn geo(n: i64, x: f64) -> f64 {
        if n <= 0 { return 0.0 }
        x + geo(n - 1, x / 2.0)
    }
    fn run() -> f64 { geo(3, 1.0) }";
    assert_eq!(compile_call_f64(wrapped, "run", &[]), 1.75);
}

#[test]
fn wrong_entry_type_errors_clearly() {
    // Calling a float function through the integer entry helper is rejected.
    let (module, _) = parse_str("fn f(x: f32) -> f32 { x }");
    assert!(jit_call(&module, "f", &[1]).is_err());
}

// --- top-level consts -------------------------------------------------------

#[test]
fn top_level_consts_compile_and_run() {
    // A const has no runtime storage: each use lowers its initializer inline.
    let src = "const LIMIT: i64 = 7
    const STEP: i64 = LIMIT * 2
    fn run() -> i64 { LIMIT * 100 + STEP }"; // 700 + 14 = 714
    assert_eq!(compile_call(src, "run", &[]), 714);
}

#[test]
fn float_const_compiles_and_runs() {
    let src = "const G: f64 = 2.5
    fn run() -> f64 { G * 4.0 }";
    assert_eq!(compile_call_f64(src, "run", &[]), 10.0);
}

#[test]
fn self_referential_const_is_reported_not_a_stack_overflow() {
    // Inlining a const that names itself would recurse forever, and a stack
    // overflow is an uncatchable abort, so it has to be a diagnostic.
    let src = "const A: i64 = B
    const B: i64 = A
    fn run() -> i64 { A }";
    let (module, _) = parse_str(src);
    let err = jit_call(&module, "run", &[]).expect_err("a const cycle must be rejected");
    assert!(
        err.contains("defined in terms of itself"),
        "unexpected error: {err}"
    );
}

// --- file-based modules (`mod NAME;`) ---------------------------------------
//
// The loader appends `NAME.aur` as an inline `mod NAME { .. }` block, so the
// backend sees `NAME::`-prefixed top-level items. These tests pin that the whole
// way down to native code, on BOTH lowering paths: the JIT (`jit_call`) and the
// AOT object backend (`build_object`). The resolution rule itself is tested in
// `aurora-parser`'s `tests/modules.rs`.

/// Write a throwaway multi-file program to its own temp directory, expand its
/// file modules, and parse it. `files[0]` is the entry file.
fn file_program(tag: &str, files: &[(&str, &str)]) -> aurora_parser::ast::Module {
    let dir = std::env::temp_dir().join(format!("aurora_modjit_{}_{tag}", std::process::id()));
    // Fresh every run, so a stale file cannot mask a failure.
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    for (name, src) in files {
        std::fs::write(dir.join(name), src).expect("write module file");
    }
    let entry = dir.join(files[0].0);
    let src = std::fs::read_to_string(&entry).expect("read entry file");
    let (expanded, diags) = aurora_parser::load_file_modules(&src, &entry);
    assert!(
        !diags.iter().any(|d| d.is_error()),
        "module loading failed: {diags:?}"
    );
    let (module, diags) = parse_str(&expanded);
    assert!(
        !diags.iter().any(|d| d.is_error()),
        "parse failed: {diags:?}"
    );
    module
}

#[test]
fn cross_module_function_call_compiles_and_runs() {
    let module = file_program(
        "call",
        &[
            (
                "main.aur",
                "mod helper;\nfn run() -> i64 { helper::add(2, 3) * 10 }",
            ),
            ("helper.aur", "fn add(a: i64, b: i64) -> i64 { a + b }"),
        ],
    );
    assert_eq!(jit_call(&module, "run", &[]).expect("jit failed"), 50);
}

#[test]
fn cross_module_struct_construction_compiles_and_runs() {
    let module = file_program(
        "struct",
        &[
            (
                "main.aur",
                "mod shape;\nfn run() -> f64 { let p = shape::P { x: 4.0, y: 6.0 }\n p.x + p.y }",
            ),
            ("shape.aur", "struct P { x: f64, y: f64 }"),
        ],
    );
    assert_eq!(jit_call_f64(&module, "run", &[]).expect("jit failed"), 10.0);
}

#[test]
fn cross_module_enum_compiles_and_runs() {
    // Both a variant named through the module (`k::Kind::Small`) and one produced
    // inside the module then matched inside it.
    let module = file_program(
        "enum",
        &[
            (
                "main.aur",
                "mod k;\nfn run() -> i64 { k::code(k::classify(9)) * 10 + k::code(k::Kind::Small) }",
            ),
            (
                "k.aur",
                "enum Kind { Small, Big }
                 fn classify(n: i64) -> Kind { if n > 5 { Kind::Big } else { Kind::Small } }
                 fn code(x: Kind) -> i64 { match x { Kind::Small => 1, Kind::Big => 2 } }",
            ),
        ],
    );
    assert_eq!(jit_call(&module, "run", &[]).expect("jit failed"), 21);
}

#[test]
fn cross_module_const_compiles_and_runs() {
    // A module const, read both from inside the module and through its path.
    let module = file_program(
        "const",
        &[
            (
                "main.aur",
                "mod cfg;\nfn run() -> i64 { cfg::LIMIT * 10 + cfg::doubled() }",
            ),
            (
                "cfg.aur",
                "const LIMIT: i64 = 7\nfn doubled() -> i64 { LIMIT * 2 }",
            ),
        ],
    );
    assert_eq!(jit_call(&module, "run", &[]).expect("jit failed"), 84);
}

#[test]
fn file_module_can_call_root_level_items_unqualified() {
    // A name a module does not define itself resolves against the top level, so a
    // module body can use the entry file's items (and the std prelude).
    let module = file_program(
        "rootref",
        &[
            (
                "main.aur",
                "mod m;\nfn triple(n: i64) -> i64 { n * 3 }\nfn run() -> i64 { m::via() }",
            ),
            ("m.aur", "fn via() -> i64 { triple(5) }"),
        ],
    );
    assert_eq!(jit_call(&module, "run", &[]).expect("jit failed"), 15);
}

#[test]
fn nested_file_modules_compile_and_run() {
    let module = file_program(
        "nested",
        &[
            ("main.aur", "mod mid;\nfn run() -> i64 { mid::doubled() }"),
            (
                "mid.aur",
                "mod leaf;\nfn doubled() -> i64 { leaf::base() * 2 }",
            ),
            ("leaf.aur", "fn base() -> i64 { 10 }"),
        ],
    );
    assert_eq!(jit_call(&module, "run", &[]).expect("jit failed"), 20);
}

#[test]
fn diamond_file_modules_compile_and_run() {
    // `shared` is declared twice but must be defined once, or the backend would
    // see two identical function names.
    let module = file_program(
        "diamond",
        &[
            (
                "main.aur",
                "mod l;\nmod r;\nfn run() -> i64 { l::lv() * 10 + r::rv() }",
            ),
            (
                "l.aur",
                "mod shared;\nfn lv() -> i64 { shared::base() + 1 }",
            ),
            (
                "r.aur",
                "mod shared;\nfn rv() -> i64 { shared::base() + 2 }",
            ),
            ("shared.aur", "fn base() -> i64 { 4 }"),
        ],
    );
    assert_eq!(jit_call(&module, "run", &[]).expect("jit failed"), 56);
}

#[test]
fn file_modules_lower_to_an_aot_object_with_nothing_stubbed() {
    // AOT path (`aurorac build`), not the JIT. A function the backend cannot
    // compile is emitted as a stub, so `failed` being empty is what proves the
    // module's items were really lowered rather than silently dropped.
    let module = file_program(
        "aot",
        &[
            (
                "main.aur",
                "mod helper;\nmod shape;\nfn main() {
                     println(helper::add(2, 3))
                     let p = shape::P { x: 4.0, y: 6.0 }
                     println(str(p.x + p.y))
                 }",
            ),
            (
                "helper.aur",
                "mod shape;\nfn add(a: i64, b: i64) -> i64 { a + b + shape::ZERO }",
            ),
            (
                "shape.aur",
                "struct P { x: f64, y: f64 }\nconst ZERO: i64 = 0",
            ),
        ],
    );
    let (obj, failed) = build_object(&module).expect("object emission failed");
    assert!(
        failed.is_empty(),
        "file-module functions were stubbed, not compiled: {failed:?}"
    );
    let needle = b"aurora_user_main";
    assert!(
        obj.windows(needle.len()).any(|w| w == needle),
        "emitted object is missing the `aurora_user_main` entry symbol"
    );
}

/// An array-repeat count may be any compile-time integer, not only a literal.
///
/// It used to accept `ExprKind::Int` and nothing else, so `[0; N]` with `const N` failed
/// to lower - and because a failure to lower stubs the whole enclosing function, a
/// program using a perfectly ordinary named size silently did nothing. The value was
/// always known; it just had a name.
#[test]
fn array_repeat_count_accepts_consts_and_arithmetic() {
    // A plain named const.
    let src = "const N: i64 = 6
    fn main() -> i64 { let a = [7; N]; a[0] + a[5] + (len(a) as i64) }";
    assert_eq!(compile_call(src, "main", &[]), 7 + 7 + 6);

    // Arithmetic over consts, which is how a size is usually written.
    let src = "const ROWS: i64 = 3
    const COLS: i64 = 4
    fn main() -> i64 { let a = [1; ROWS * COLS]; len(a) as i64 }";
    assert_eq!(compile_call(src, "main", &[]), 12);

    let src = "const N: i64 = 5
    fn main() -> i64 { let a = [2; N + 1]; len(a) as i64 }";
    assert_eq!(compile_call(src, "main", &[]), 6);

    // A const defined from another const still folds.
    let src = "const BASE: i64 = 4
    const N: i64 = BASE * 2
    fn main() -> i64 { let a = [0; N]; len(a) as i64 }";
    assert_eq!(compile_call(src, "main", &[]), 8);

    // And a literal keeps working.
    let src = "fn main() -> i64 { let a = [3; 4]; len(a) as i64 }";
    assert_eq!(compile_call(src, "main", &[]), 4);
}

/// A count that cannot be known at compile time must be a clear error, not a stub. Arrays
/// are fixed-size in codegen, so a runtime length has no answer here.
#[test]
fn array_repeat_rejects_a_runtime_count() {
    let src = "fn main(n: i64) -> i64 { let a = [0; n]; len(a) as i64 }";
    let (module, diags) = aurora_parser::parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()), "parse failed");
    let err = crate::jit_call(&module, "main", &[3]).err();
    // Either the call fails outright or the function is reported as not lowered; what
    // must not happen is a silently wrong array.
    assert!(
        err.is_some(),
        "a runtime array-repeat count must not compile"
    );
}

// --- the value stack -------------------------------------------------------
//
// Aggregates past `VSTACK_THRESHOLD` come from a per-thread arena instead of
// the machine frame, because a frame that grows with struct size blew Windows'
// 1 MB stack reserve (marrow's 235 KB `Warren` produced a 470 KB frame, and the
// process died with a bare access violation and no output at all).

/// A 240 KB struct - deliberately the size of the one that exposed this.
const BIG_SRC: &str = "
    struct Big { a: [i64; 30000], n: i64 }
    fn mk(seed: i64) -> Big {
        let mut b = Big { a: [0; 30000], n: seed }
        b.a[29999] = seed
        b
    }
";

/// The value must survive being built in a callee, copied across the sret
/// boundary and read back - the arena is useless if it does not round-trip.
#[test]
fn a_large_aggregate_round_trips_through_a_call() {
    let src = format!(
        "{BIG_SRC}
    fn run() -> i64 {{
        let b = mk(4242)
        b.a[29999] + b.n
    }}"
    );
    let (module, diags) = parse_str(&src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 8484);
}

/// THE regression this exists for.
///
/// A machine stack slot is reserved once in the frame layout and reused on every
/// trip through a loop. An arena allocation made where the *use* appears instead
/// of once per activation turns a loop's memory profile from constant into
/// linear in trip count - which is exactly what the first cut of this did: 20k
/// iterations of a 240 KB struct reached 4.4 GB of working set.
///
/// So: run the same loop at two very different trip counts and require the
/// arena's high-water mark not to grow with the count.
#[test]
fn a_loop_does_not_grow_the_arena_with_its_trip_count() {
    let src = format!(
        "{BIG_SRC}
    fn run(n: i64) -> i64 {{
        let mut acc = 0
        let mut i = 0
        while i < n {{
            let b = mk(i)
            acc = acc + b.a[29999]
            i = i + 1
        }}
        acc
    }}"
    );
    let (module, diags) = parse_str(&src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();

    aurora_runtime::aurora_vstack_reset_peak();
    assert_eq!(jit.call_i64("run", &[10]).unwrap(), 45);
    let peak_10 = aurora_runtime::aurora_vstack_peak();

    aurora_runtime::aurora_vstack_reset_peak();
    assert_eq!(jit.call_i64("run", &[2000]).unwrap(), 1999000);
    let peak_2000 = aurora_runtime::aurora_vstack_peak();

    // 200x the iterations must not mean materially more memory. Allowing 2x
    // leaves room for chunk granularity while still failing hard on a leak,
    // which at this trip count would be ~480 MB against ~0.5 MB.
    assert!(
        peak_2000 <= peak_10.max(1) * 2,
        "arena grew with trip count: {peak_10} bytes at 10 iterations, \
         {peak_2000} at 2000 - allocation is happening per iteration, not per activation"
    );
}

/// Every activation needs its OWN buffer: if recursion handed the same memory to
/// a nested call, an outer frame's value would be clobbered by an inner one.
/// Checked by reading the value back *after* the recursive call returns.
#[test]
fn recursion_gives_each_activation_its_own_buffer() {
    let src = format!(
        "{BIG_SRC}
    fn deep(n: i64) -> i64 {{
        if n <= 0 {{ return 0 }}
        let mut b = mk(n)
        let inner = deep(n - 1)
        if b.a[29999] != n {{ return 0 - 1 }}
        inner + 1
    }}
    fn run() -> i64 {{ deep(120) }}"
    );
    let (module, diags) = parse_str(&src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();
    // 120 activations x 240 KB = ~29 MB live at the deepest point, which could
    // not fit on a 1 MB thread stack at all.
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 120);
}

/// A call must give its memory back. Without this the arena would only ever
/// grow, and a game loop would march it to the high-water mark of the whole
/// session rather than of the deepest call chain.
#[test]
fn a_returned_call_releases_its_arena_frame() {
    let src = format!(
        "{BIG_SRC}
    fn run() -> i64 {{ let b = mk(7) ; b.a[29999] }}"
    );
    let (module, diags) = parse_str(&src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();
    let before = aurora_runtime::aurora_vstack_used();
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 7);
    assert_eq!(
        aurora_runtime::aurora_vstack_used(),
        before,
        "the arena must return to its previous offset once the call is done"
    );
}

/// Small aggregates must stay in the machine frame: they are the common case,
/// and a call into the arena for a 16-byte tuple would be pure overhead. Proven
/// by the arena never being touched at all.
#[test]
fn small_aggregates_do_not_touch_the_arena() {
    let src = "
    struct Small { x: i64, y: i64 }
    fn mks(a: i64) -> Small { Small { x: a, y: a * 2 } }
    fn run() -> i64 {
        let mut t = 0
        let mut i = 0
        while i < 500 { let s = mks(i) ; t = t + s.y ; i = i + 1 }
        t
    }";
    let (module, diags) = parse_str(src);
    assert!(!diags.iter().any(|d| d.is_error()));
    let jit = crate::build(&module).unwrap();
    aurora_runtime::aurora_vstack_reset_peak();
    let base = aurora_runtime::aurora_vstack_peak();
    assert_eq!(jit.call_i64("run", &[]).unwrap(), 249500);
    assert_eq!(
        aurora_runtime::aurora_vstack_peak(),
        base,
        "a 16-byte struct belongs in the frame, not the arena"
    );
}
