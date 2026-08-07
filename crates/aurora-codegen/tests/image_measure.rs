//! Reading an image back in order to MEASURE it.
//!
//! `load_image` is the older way to get a PNG's pixels, and it works by replacing
//! the framebuffer - which is also the HUD layer `r3d_capture` composites over
//! the 3D frame. Measuring a capture that way therefore paints the measured image
//! over every capture that follows, full screen, while `r3d_capture` goes on
//! answering success. A game's own check hit exactly that and concluded from two
//! byte-identical files that its renderer was drawing nothing.
//!
//! `image_open` and friends hold the pixels off to one side and touch no drawing
//! state. These tests pin the part that makes them usable in a check: the reject
//! branches. A measurement API that answers a plausible number for a dead handle
//! or an out-of-range rectangle is worse than none, because the check keeps
//! printing a number and nobody looks again.
//!
//! THE TWO REJECTS ARE DIFFERENT AND THAT IS THE POINT. A question about the
//! picture - a point outside it, a region that does not fit - answers -1, because
//! it is a real question with a real answer. A question asked through a handle
//! that names no image ABORTS, because -1 there was indistinguishable from an
//! unlucky rectangle and is a number every caller already handles. Those aborts
//! are asserted from a child process, via `aurora_fault`.
//!
//! Through the compiled path, because that is the one games run.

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

/// Two 8x4 PNGs, one black and one white, written through the framebuffer.
fn make_pair(dir: &str) -> String {
    format!(
        "framebuffer(8, 4)
         clear(0, 0, 0)
         save_png(\"{dir}/black.png\")
         clear(255, 255, 255)
         save_png(\"{dir}/white.png\")
        "
    )
}

fn scratch(name: &str) -> String {
    // Through `aurora_fault`, which makes it unique to THIS PROCESS. This used
    // to be a fixed `aurora-image-<name>` under the system temp dir, and the
    // fault cases run as child processes spawned from parent tests libtest runs
    // in parallel - so several of them wrote `black.png` into one directory and
    // then opened it. `image_open` intermittently answered -1 and the case
    // reported "did not run as written": red twice in one day under the full
    // suite, green every time it was run alone.
    aurora_fault::scratch(&format!("image-{name}"))
        .to_string_lossy()
        .replace('\\', "/")
}

#[test]
fn an_image_reports_its_own_size_and_pixels() {
    let dir = scratch("size");
    let setup = make_pair(&dir);
    let n = run(&format!(
        "fn run() -> i64 {{
             {setup}
             let a = image_open(\"{dir}/black.png\")
             let b = image_open(\"{dir}/white.png\")
             if a < 0 {{ return 0 - 1 }}
             if b < 0 {{ return 0 - 2 }}
             if image_width(a) != 8 {{ return 0 - 3 }}
             if image_height(a) != 4 {{ return 0 - 4 }}
             if image_pixel(a, 0, 0) != 0 {{ return 0 - 5 }}
             if image_pixel(b, 7, 3) != 16777215 {{ return 0 - 6 }}
             1
         }}"
    ));
    assert_eq!(
        n, 1,
        "an opened image must answer for its own size and pixels"
    );
}

#[test]
fn brightness_and_difference_are_measured_over_a_region() {
    let dir = scratch("measure");
    let setup = make_pair(&dir);
    let n = run(&format!(
        "fn run() -> i64 {{
             {setup}
             let a = image_open(\"{dir}/black.png\")
             let b = image_open(\"{dir}/white.png\")
             // Black is 0 and white is 255 under any sane weighting, so these
             // pin the scale without pinning the coefficients.
             if image_mean_luma(a, 0, 0, 8, 4) > 0.001 {{ return 0 - 1 }}
             if image_mean_luma(b, 0, 0, 8, 4) < 254.999 {{ return 0 - 2 }}
             // A part of an image, not just the whole of it.
             if image_mean_luma(b, 2, 1, 3, 2) < 254.999 {{ return 0 - 3 }}
             // Two pictures that differ completely, and one compared to itself.
             if image_diff(a, b, 0, 0, 8, 4) < 254.999 {{ return 0 - 4 }}
             if image_diff(a, a, 0, 0, 8, 4) > 0.001 {{ return 0 - 5 }}
             1
         }}"
    ));
    assert_eq!(
        n, 1,
        "brightness and difference must be measurable over a region"
    );
}

#[test]
fn a_question_about_the_picture_answers_negative_rather_than_plausible() {
    let dir = scratch("reject");
    let setup = make_pair(&dir);
    let n = run(&format!(
        "fn run() -> i64 {{
             {setup}
             let a = image_open(\"{dir}/black.png\")
             let b = image_open(\"{dir}/white.png\")
             // A file that is not there is NOT an empty image.
             if image_open(\"{dir}/nosuchfile.png\") != 0 - 1 {{ return 0 - 1 }}
             // Outside the image is not black - black is a colour something has.
             if image_pixel(a, 8, 0) != 0 - 1 {{ return 0 - 5 }}
             if image_pixel(a, 0, 0 - 1) != 0 - 1 {{ return 0 - 6 }}
             // A region that does not fit is refused, not clamped to one that
             // does: a check that asked for the wrong rectangle must fail rather
             // than quietly measure a different one.
             if image_mean_luma(a, 0, 0, 9, 4) > 0.0 - 0.999 {{ return 0 - 7 }}
             if image_mean_luma(a, 0, 0, 0, 4) > 0.0 - 0.999 {{ return 0 - 8 }}
             if image_mean_luma(a, 0 - 1, 0, 4, 4) > 0.0 - 0.999 {{ return 0 - 9 }}
             if image_diff(a, b, 0, 0, 99, 99) > 0.0 - 0.999 {{ return 0 - 10 }}
             // And the control that stops this passing by refusing everything:
             // the same builtins still ANSWER for a rectangle that does fit.
             if image_mean_luma(a, 0, 0, 8, 4) > 0.001 {{ return 0 - 11 }}
             if image_diff(a, b, 0, 0, 8, 4) < 254.999 {{ return 0 - 12 }}
             if image_pixel(a, 7, 3) != 0 {{ return 0 - 13 }}
             1
         }}"
    ));
    assert_eq!(
        n, 1,
        "an ill-fitting region must answer negative, not a number a check would believe"
    );
}

/// The other half, and the change: a handle that names no image is not a
/// question with an answer. It used to be -1 from every accessor and the program
/// ran on, so a freed handle, a made-up one and a rectangle that did not fit were
/// the same number - and -1 is one every caller already handles. `image_alive` is
/// the escape hatch for a caller who genuinely does not know.
#[test]
fn a_handle_that_names_no_image_aborts_rather_than_answering_minus_one() {
    for case in [
        "width_of_a_made_up_handle",
        "height_of_a_made_up_handle",
        "pixel_of_a_made_up_handle",
        "width_of_a_freed_handle",
        "pixel_of_a_freed_handle",
        "mean_luma_of_a_freed_handle",
        "diff_with_a_made_up_second_handle",
        "samples_of_a_freed_handle",
    ] {
        aurora_fault::run("image_faults", case).aborted_with("names no image");
    }
    // A ZEROED i64 is not a handle either. It used to be the FIRST image opened,
    // so any default-initialized field silently named it.
    aurora_fault::run("image_faults", "width_of_a_zeroed_handle").aborted_with("names no image");
}

/// The control for the family above: the harness must be able to tell a legal
/// program apart from an aborting one, or all nine cases prove nothing.
#[test]
fn the_image_fault_harness_reports_a_legal_program_as_legal() {
    aurora_fault::run("image_faults", "all_legal").returned_normally();
}

#[test]
fn a_freed_image_stays_dead_and_its_handle_is_not_reused() {
    let dir = scratch("free");
    let setup = make_pair(&dir);
    let n = run(&format!(
        "fn run() -> i64 {{
             {setup}
             let a = image_open(\"{dir}/black.png\")
             if image_alive(a) != 1 {{ return 0 - 1 }}
             if image_free(a) != 1 {{ return 0 - 2 }}
             // Freeing twice is not an error, but it is not a success either. A
             // double free is a QUESTION with an answer, not a memory error.
             if image_free(a) != 0 {{ return 0 - 3 }}
             // Liveness is its own question now. It used to be readable only as
             // `image_width(img) > 0`, which is the same shape as the answer for
             // a rectangle that did not fit.
             if image_alive(a) != 0 {{ return 0 - 4 }}
             // The next image must not inherit the dead handle, or a stale one
             // would silently start naming somebody else's picture.
             let b = image_open(\"{dir}/white.png\")
             if b == a {{ return 0 - 5 }}
             if image_alive(b) != 1 {{ return 0 - 6 }}
             if image_pixel(b, 0, 0) != 16777215 {{ return 0 - 7 }}
             // And the old handle is STILL dead after the slot was refilled -
             // which is the whole point of a generation, and the thing the old
             // push-only table bought by leaking a tombstone per free instead.
             if image_alive(a) != 0 {{ return 0 - 8 }}
             1
         }}"
    ));
    assert_eq!(
        n, 1,
        "a freed handle must stay dead and must not be handed out again"
    );
}

/// The leak the push-only table paid for the no-aliasing promise with: a freed
/// image left a 0x0 tombstone in the `Vec` forever, measured at ~26 bytes per
/// open/free cycle and growing without bound. A slot map keeps the promise AND
/// reuses the slot, and that is checkable exactly rather than by watching RSS:
/// a handle packs `(generation << 32) | index`, so if the table stays one slot
/// long, the low 32 bits of every handle in the loop are the same number.
#[test]
fn open_and_free_in_a_loop_reuses_one_slot_instead_of_growing_the_table() {
    let dir = scratch("loop");
    let setup = make_pair(&dir);
    let n = run(&format!(
        "fn run() -> i64 {{
             {setup}
             let first = image_open(\"{dir}/black.png\")
             let slot = first % 4294967296
             image_free(first)
             let mut i = 0
             let mut moved = 0
             while i < 200 {{
                 let h = image_open(\"{dir}/black.png\")
                 if h % 4294967296 != slot {{ moved = moved + 1 }}
                 // Every handle in the loop must also be DIFFERENT from the
                 // first, or the slot is being reused without a new generation -
                 // which is the aliasing the tombstone was there to prevent.
                 if h == first {{ return 0 - 2 }}
                 image_free(h)
                 i = i + 1
             }}
             if moved != 0 {{ return 0 - 1 }}
             1
         }}"
    ));
    assert_eq!(
        n, 1,
        "200 open/free cycles must occupy ONE slot, and must never reissue a handle"
    );
}

/// The child side of the abort family above.
#[test]
fn image_faults() {
    // Every body is wrapped in an `if`, so the aborting call is EVALUATED and its
    // result is compared - a bare call whose value is discarded would be a
    // different question about the language, not about the fault.
    const BODIES: &[(&str, &str)] = &[
        ("width_of_a_made_up_handle", "if image_width(9999) < 0 { return 0 - 1 }"),
        ("height_of_a_made_up_handle", "if image_height(0 - 5) < 0 { return 0 - 1 }"),
        ("pixel_of_a_made_up_handle", "if image_pixel(9999, 0, 0) < 0 { return 0 - 1 }"),
        // A ZEROED i64 used to be the FIRST image opened, so any default field
        // silently named it. `aurora_slot` reserves generation 0 for exactly this.
        ("width_of_a_zeroed_handle", "if image_width(0) < 0 { return 0 - 1 }"),
        (
            "width_of_a_freed_handle",
            "if image_free(a) != 1 { return 0 - 1 }\nif image_width(a) < 0 { return 0 - 2 }",
        ),
        (
            "pixel_of_a_freed_handle",
            "if image_free(a) != 1 { return 0 - 1 }\nif image_pixel(a, 0, 0) < 0 { return 0 - 2 }",
        ),
        (
            "mean_luma_of_a_freed_handle",
            "if image_free(a) != 1 { return 0 - 1 }\nif image_mean_luma(a, 0, 0, 8, 4) < 0.0 { return 0 - 2 }",
        ),
        (
            "diff_with_a_made_up_second_handle",
            "if image_diff(a, 9999, 0, 0, 8, 4) < 0.0 { return 0 - 1 }",
        ),
        (
            "samples_of_a_freed_handle",
            "if image_free(a) != 1 { return 0 - 1 }\nif image_samples(a, 0, 0, 8, 4, 1) < 0 { return 0 - 2 }",
        ),
        // The control: the same preamble, only legal questions.
        (
            "all_legal",
            "if image_width(a) != 8 { return 0 - 1 }\nif image_samples(a, 0, 0, 8, 4, 1) != 32 { return 0 - 2 }",
        ),
    ];

    let Some(case) = aurora_fault::selected() else {
        return;
    };
    let (name, body) = BODIES
        .iter()
        .find(|(n, _)| *n == case)
        .unwrap_or_else(|| panic!("no image fault case named {case:?}"));
    let dir = scratch("faults");
    let setup = make_pair(&dir);
    let src = format!(
        "fn run() -> i64 {{
             {setup}
             let a = image_open(\"{dir}/black.png\")
             if a < 0 {{ return 0 - 99 }}
             {body}
             1
         }}"
    );
    aurora_fault::running(name);
    assert_eq!(run(&src), 1, "case {name} did not run as written");
    aurora_fault::ran_without_aborting();
}

/// The sampled set a region and a stride actually name, which is the denominator
/// `image_count_where` is read against - and the guard a hand-rolled counting
/// loop forgets. A game's marker check read "0 pixels found" from a box that was
/// wholly off the frame and concluded the marker had not been drawn.
#[test]
fn image_samples_counts_the_clipped_set_and_keeps_its_phase() {
    let dir = scratch("samples");
    let setup = make_pair(&dir);
    let n = run(&format!(
        "fn run() -> i64 {{
             {setup}
             let a = image_open(\"{dir}/black.png\")   // 8 x 4
             // The whole image at stride 1.
             if image_samples(a, 0, 0, 8, 4, 1) != 32 {{ return 0 - 1 }}
             // Stride 2 halves each axis: x in {{0,2,4,6}}, y in {{0,2}}.
             if image_samples(a, 0, 0, 8, 4, 2) != 8 {{ return 0 - 2 }}
             // An odd extent rounds UP, because the first sample always counts.
             if image_samples(a, 0, 0, 7, 3, 2) != 8 {{ return 0 - 3 }}
             // COUNTS CLIP: a box hanging off the top-left keeps only the part
             // that lands on the image, and it keeps its PHASE. Starting at -3
             // with stride 2, the x samples are -3,-1,1,3,5,7 and four of those
             // are on; the y samples are -3,-1,1,3 and two are on.
             if image_samples(a, 0 - 3, 0 - 3, 12, 12, 2) != 8 {{ return 0 - 4 }}
             // A box wholly off the image samples NOTHING, and that is -1, not 0:
             // 'I could not answer' must not read as 'I looked and found none'.
             if image_samples(a, 100, 100, 4, 4, 1) != 0 - 1 {{ return 0 - 5 }}
             // Degenerate rectangles and strides cannot answer either.
             if image_samples(a, 0, 0, 0, 4, 1) != 0 - 1 {{ return 0 - 6 }}
             if image_samples(a, 0, 0, 8, 4, 0) != 0 - 1 {{ return 0 - 7 }}
             if image_samples(a, 0, 0, 8, 4, 0 - 2) != 0 - 1 {{ return 0 - 8 }}
             1
         }}"
    ));
    assert_eq!(
        n, 1,
        "the sampled set is not the clipped, phase-preserving one"
    );
}
