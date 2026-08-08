//! A decoded sound is a resource, and it now has the two things every other
//! resource in the builtin table already had: a release, and a handle that stops
//! resolving once you use it.
//!
//! `load_sound` had NEITHER. It was the only resource with no deallocator at
//! all, and it never deduped, so a game that reloaded its bank leaked the
//! previous one - measured at 85.8 KB per load of a single 44 KB wav, exactly
//! linear over 1200 loads, and 54.1 MB for each reload of a real 34-file bank.
//! It is reached by ordinary game code every frame.
//!
//! The other half is the audio counters. `audio_plays`, `audio_last_sound`,
//! `music_now` and `music_starts` exist so a headless run can tell "the fight
//! played twenty-six sounds" from "the assets were never staged and the game ran
//! in silence". They used to move BEFORE the handle was resolved, so
//! `play_sound_handle(9999, 100)` counted a play and `play_music(4242, 100)`
//! reported a bed that was never loaded - the check agreeing with the exact
//! failure it exists to catch. These tests hold both halves.
//!
//! Through the compiled path, because that is the one games run.

use aurora_parser::parse_str;

/// Headless, so nothing here contends for a real audio device. Set once, before
/// any Aurora code runs, because the runtime caches the answer on first use.
fn headless() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| std::env::set_var("AURORA_HEADLESS", "1"));
}

/// Every runtime table is per-thread, and `run` gives each program a fresh
/// thread - so `audio_plays()` starts at 0 in every test rather than counting
/// whatever the previous one played.
fn run(src: &str) -> i64 {
    headless();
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

/// A real decodable file, so `load_sound` takes its success path. Lives with the
/// runtime's own fixtures; there is one of it rather than a copy per crate.
fn tone() -> String {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../aurora-runtime/tests/fixtures/tone.wav");
    assert!(
        p.exists(),
        "the tone fixture is missing at {} - these tests would otherwise pass by \
         never loading a sound",
        p.display()
    );
    p.to_string_lossy().replace('\\', "/")
}

#[test]
fn a_loaded_sound_can_be_given_back() {
    let w = tone();
    let n = run(&format!(
        "fn run() -> i64 {{
             let s = load_sound(\"{w}\")
             if s < 0 {{ return 0 - 1 }}
             if sound_alive(s) != 1 {{ return 0 - 2 }}
             if sound_free(s) != 1 {{ return 0 - 3 }}
             // A double free is a question with an answer, not a memory error.
             if sound_free(s) != 0 {{ return 0 - 4 }}
             if sound_alive(s) != 0 {{ return 0 - 5 }}
             1
         }}"
    ));
    assert_eq!(n, 1, "load_sound still has no working release");
}

/// The leak, proved deterministically rather than by watching RSS: a handle packs
/// `(generation << 32) | index`, so if 200 load/free cycles occupy ONE slot, the
/// low 32 bits never change - and the table is bounded, which is what "the leak
/// is fixed" means. The old table could not do this at all: it had no free.
#[test]
fn loading_and_freeing_in_a_loop_occupies_one_slot() {
    let w = tone();
    let n = run(&format!(
        "fn run() -> i64 {{
             let first = load_sound(\"{w}\")
             if first < 0 {{ return 0 - 1 }}
             let slot = first % 4294967296
             if sound_free(first) != 1 {{ return 0 - 2 }}
             let mut i = 0
             let mut moved = 0
             while i < 200 {{
                 let h = load_sound(\"{w}\")
                 if h < 0 {{ return 0 - 3 }}
                 if h % 4294967296 != slot {{ moved = moved + 1 }}
                 // And never the same handle twice, or the slot would be reused
                 // without a new generation and a stale handle would name a live
                 // sound - the aliasing the generation exists to prevent.
                 if h == first {{ return 0 - 4 }}
                 if sound_free(h) != 1 {{ return 0 - 5 }}
                 i = i + 1
             }}
             if moved != 0 {{ return 0 - 6 }}
             1
         }}"
    ));
    assert_eq!(
        n, 1,
        "200 load/free cycles must occupy ONE slot and never reissue a handle"
    );
}

#[test]
fn the_play_counters_move_only_for_a_sound_the_engine_actually_has() {
    let w = tone();
    let n = run(&format!(
        "fn run() -> i64 {{
             if audio_plays() != 0 {{ return 0 - 1 }}
             if audio_last_sound() != 0 - 1 {{ return 0 - 2 }}
             let s = load_sound(\"{w}\")
             if s < 0 {{ return 0 - 3 }}
             play_sound_handle(s, 100)
             if audio_plays() != 1 {{ return 0 - 4 }}
             if audio_last_sound() != s {{ return 0 - 5 }}
             // -1 is the ONE silent no-op: load_sound answers it for a file it
             // could not read, and a game may keep an unloaded slot at -1. It
             // must not count, or the silent build would report plays.
             play_sound_handle(0 - 1, 100)
             play_sound_handle_at(0 - 1, 100, 0.0, 0.0, 0.0)
             if audio_plays() != 1 {{ return 0 - 6 }}
             if audio_last_sound() != s {{ return 0 - 7 }}
             // A positional play of a REAL sound does count.
             play_sound_handle_at(s, 100, 0.0, 0.0, 0.0)
             if audio_plays() != 2 {{ return 0 - 8 }}
             1
         }}"
    ));
    assert_eq!(n, 1, "the play counters no longer describe what was played");
}

#[test]
fn music_now_and_music_starts_describe_the_bed_the_engine_has() {
    let w = tone();
    let n = run(&format!(
        "fn run() -> i64 {{
             if music_now() != 0 - 1 {{ return 0 - 1 }}
             if music_starts() != 0 {{ return 0 - 2 }}
             let s = load_sound(\"{w}\")
             if s < 0 {{ return 0 - 3 }}
             play_music(s, 100)
             if music_now() != s {{ return 0 - 4 }}
             if music_starts() != 1 {{ return 0 - 5 }}
             // Restarting the bed every frame is the failure music_starts exists
             // to make visible, so a second call must be a second start.
             play_music(s, 100)
             if music_starts() != 2 {{ return 0 - 6 }}
             music_stop()
             if music_now() != 0 - 1 {{ return 0 - 7 }}
             // A negative handle is the silent no-op here too.
             play_music(0 - 1, 100)
             if music_now() != 0 - 1 {{ return 0 - 8 }}
             if music_starts() != 2 {{ return 0 - 9 }}
             1
         }}"
    ));
    assert_eq!(n, 1, "the music queries no longer describe the bed");
}

/// Freeing a sound while it is playing is safe - the mixer holds its own
/// reference. What must not survive is `music_now()` naming a handle that
/// resolves to nothing.
#[test]
fn freeing_the_current_bed_clears_music_now_and_freeing_another_does_not() {
    let w = tone();
    let n = run(&format!(
        "fn run() -> i64 {{
             let bed = load_sound(\"{w}\")
             let other = load_sound(\"{w}\")
             if bed < 0 {{ return 0 - 1 }}
             if other == bed {{ return 0 - 2 }}
             play_music(bed, 100)
             // The control FIRST: freeing an unrelated sound must leave the bed
             // alone, or the clear would be doing it for the wrong reason.
             if sound_free(other) != 1 {{ return 0 - 3 }}
             if music_now() != bed {{ return 0 - 4 }}
             if sound_free(bed) != 1 {{ return 0 - 5 }}
             if music_now() != 0 - 1 {{ return 0 - 6 }}
             1
         }}"
    ));
    assert_eq!(
        n, 1,
        "music_now must stop naming a bed whose buffer has been given back"
    );
}

/// The half a counter cannot show: a handle that names no sound is not counted,
/// it is refused. -1 stays the single documented silent no-op; everything else
/// aborts with a diagnostic.
#[test]
fn a_handle_that_names_no_sound_aborts_rather_than_being_counted() {
    for case in [
        "play_a_made_up_handle",
        "play_a_zeroed_handle",
        "play_a_freed_handle",
        "play_positional_made_up",
        "music_a_made_up_handle",
        "ambience_a_made_up_handle",
    ] {
        aurora_fault::run("sound_faults", case).aborted_with("names no sound");
    }
}

/// The control for the family above.
#[test]
fn the_sound_fault_harness_reports_a_legal_program_as_legal() {
    aurora_fault::run("sound_faults", "all_legal").returned_normally();
}

#[test]
fn sound_faults() {
    const BODIES: &[(&str, &str)] = &[
        ("play_a_made_up_handle", "play_sound_handle(9999, 100)"),
        // A zeroed i64 used to be the FIRST sound loaded, so any default field
        // silently played it.
        ("play_a_zeroed_handle", "play_sound_handle(0, 100)"),
        (
            "play_a_freed_handle",
            "if sound_free(s) != 1 { return 0 - 1 }\nplay_sound_handle(s, 100)",
        ),
        (
            "play_positional_made_up",
            "play_sound_handle_at(9999, 100, 0.0, 0.0, 0.0)",
        ),
        ("music_a_made_up_handle", "play_music(4242, 100)"),
        ("ambience_a_made_up_handle", "play_ambience(4242, 100)"),
        (
            "all_legal",
            "play_sound_handle(s, 100)\nplay_music(s, 100)\nplay_ambience(s, 100)\n\
             if audio_plays() != 1 { return 0 - 1 }\nif music_now() != s { return 0 - 2 }",
        ),
    ];

    let Some(case) = aurora_fault::selected() else {
        return;
    };
    let (name, body) = BODIES
        .iter()
        .find(|(n, _)| *n == case)
        .unwrap_or_else(|| panic!("no sound fault case named {case:?}"));
    let w = tone();
    let src = format!(
        "fn run() -> i64 {{
             let s = load_sound(\"{w}\")
             if s < 0 {{ return 0 - 99 }}
             {body}
             1
         }}"
    );
    aurora_fault::running(name);
    assert_eq!(run(&src), 1, "case {name} did not run as written");
    aurora_fault::ran_without_aborting();
}
