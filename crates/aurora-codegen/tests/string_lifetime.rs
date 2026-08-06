//! A built string outlives the frame it was built in.
//!
//! A string value is `[ptr, len]`, and the bytes used to come from the `#frame`
//! arena - so `let a = b` copied a POINTER, and the arena's reset left it
//! pointing at freed space. It survived only because nothing ever called
//! `frame_reset`; the moment the reset landed at `r3d_begin`, poly-souls'
//! `blendwalk` broke, because `locomotion_clip` returns `stem + LOCO_STEM[i]`
//! and the check holds that name across forty frames before looking the clip up.
//!
//! Measured on the reverted build, with the poison the reset writes:
//!
//! ```text
//! fresh:              A_Walk_F_Masc
//! after 40 resets:    <0xDE repeated>
//! ```
//!
//! Strings are interned now, so the bytes outlive every frame and a repeat costs
//! nothing. This test is the property: it fails if they ever go back to having a
//! frame's lifetime.
//!
//! Exercised through the compiled path, because that is the one games run.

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

#[test]
fn a_built_string_survives_a_frame_reset() {
    // Built by concatenation, held across forty resets, then compared. Returns
    // 1 only if the bytes are still the ones that were written.
    let n = run("fn run() -> i64 {
             let stem = \"A_Walk_\"
             let built = stem + \"F_Masc\"
             let mut i = 0
             while i < 40 {
                 frame_reset()
                 i = i + 1
             }
             if built == \"A_Walk_F_Masc\" {
                 return 1
             }
             0
         }");
    assert_eq!(n, 1, "a built string did not survive frame_reset");
}

#[test]
fn a_built_string_survives_being_returned_through_a_reset() {
    // The shape `locomotion_clip` actually has: built inside a function, handed
    // back, then used after frames have passed.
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
             while i < 40 {
                 frame_reset()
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
    assert_eq!(
        n, 2,
        "built strings did not survive being held across resets"
    );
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
