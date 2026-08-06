//! A built string outlives the frame it was built in.
//!
//! A string value is `[ptr, len]`, and the bytes used to come from the `#frame`
//! arena - so `let a = b` copied a POINTER, and the arena's reset left it
//! pointing at freed space. It survived only because nothing ever called
//! `frame_reset`; the moment the reset landed at `r3d_begin`, poly-souls'
//! `blendwalk` broke, because `locomotion_clip` returns `stem + LOCO_STEM[i]`
//! and the check holds that name across forty frames before looking the clip up.
//!
//! Measured on the reverted build, with the poison the reset wrote:
//!
//! ```text
//! fresh:              A_Walk_F_Masc
//! after 40 resets:    <0xDE repeated>
//! ```
//!
//! **These tests used to call `frame_reset()` between building a string and
//! reading it, and that builtin no longer exists** - the arena went with it
//! (audit 25), because interning left it with no producer and a `frame_reset()`
//! that reclaimed nothing was a builtin telling a program a lie.
//!
//! That also removed what made a BEHAVIOURAL test here discriminating: an arena
//! that is never reset never reuses memory, which is precisely why the dangling
//! string lay dormant for so long. Churning strings in place of the reset would
//! pass on both implementations and prove nothing.
//!
//! So these are the behavioural half - a string is still the right text after
//! being returned, copied and held - and the check that can actually FAIL for a
//! non-interning implementation lives on the pointers, in
//! `aurora-runtime`'s `identical_bytes_intern_to_one_allocation`.

use aurora_parser::parse_str;

fn run(src: &str) -> i64 {
    let src = src.to_string();
    std::thread::spawn(move || {
        let (module, diags) = parse_str(&src);
        assert!(
            !diags.iter().any(|d| d.is_error()),
            "source failed to parse: {:?}",
            diags.iter().map(|d| &d.message).collect::<Vec<_>>()
        );
        let jit = aurora_codegen::build(&module).expect("must compile natively");
        jit.call_i64("run", &[]).expect("run")
    })
    .join()
    .expect("worker panicked")
}

/// The shape `locomotion_clip` actually has: built inside a function, handed
/// back, then used long after - with plenty of other string building in between.
#[test]
fn a_built_string_survives_being_returned_and_held() {
    let n = run("fn name(which: i64) -> str {
             let stem = \"A_Walk_\"
             if which == 0 {
                 return stem + \"F_Masc\"
             }
             stem + \"FwdStrafeR_Masc\"
         }
         fn run() -> i64 {
             let a = name(0)
             let b = name(1)
             let mut i = 0
             while i < 500 {
                 let _churn = \"clip-\" + str(i)
                 i = i + 1
             }
             let mut ok = 0
             if a == \"A_Walk_F_Masc\" {
                 ok = ok + 1
             }
             if b == \"A_Walk_FwdStrafeR_Masc\" {
                 ok = ok + 1
             }
             ok
         }");
    assert_eq!(n, 2, "built strings did not survive being held");
}

/// Copying a string is copying a value, so the copy is the same text - and
/// neither end is disturbed by the other going out of scope.
#[test]
fn copying_a_built_string_copies_the_text() {
    let n = run("fn run() -> i64 {
             let built = \"A_Walk_\" + \"F_Masc\"
             let copy = built
             if copy == \"A_Walk_F_Masc\" {
                 if built == copy {
                     return 1
                 }
             }
             0
         }");
    assert_eq!(n, 1, "a copied string was not the same text");
}

#[test]
fn identical_text_built_twice_is_one_string() {
    // Interning's other half, and the reason the memory cost is bounded by
    // DISTINCT content rather than by how many strings a program builds: the HUD
    // that leaked 69 MB an hour was rebuilding the same handful of values.
    let n = run("fn run() -> i64 {
             let a = \"tick-\" + str(7)
             let b = \"tick-\" + str(7)
             if a == b {
                 return 1
             }
             0
         }");
    assert_eq!(n, 1);
}
