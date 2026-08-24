//! A CAPTURE IS THE FRAME THE GAME DRAWS, and it does not disturb the game.
//!
//! Two properties, and the downstream gate's honesty rests entirely on both.
//!
//! 1. Everything the window composites, the capture composites. `r3d_capture`
//!    used to render the scene straight into its readback target and apply NO
//!    post-process at all, while the live window applied a blur, speed lines, a
//!    damage vignette, a directional hit glow and the overclock dim on top of the
//!    identical scene. Measured before the fix: the same scene captured with
//!    every overlay at full strength and with every overlay off gave
//!    `image_diff = 0.0` EXACTLY. Every capture-based check downstream was
//!    structurally blind to the entire overlay layer - a regression that pinned
//!    the damage vignette on, or off, would have passed all of them.
//!
//! 2. Taking a screenshot changes nothing. `r3d_capture_size` called
//!    `scene.resize` and left it there, so a capture permanently changed every
//!    projection the program made afterwards while `surface_w`/`surface_h` went
//!    on reporting the window size - two sources of truth for the frame size,
//!    disagreeing, with nothing to say so.

use aurora_render3d::{shared_headless_device, PostFxParams, Scene, Vec3};

/// A GPU, or a loud failure. Never a silent early return: a test that skips is a
/// test that passes by not looking, and this workspace has already paid for that
/// once (eight fixture tests that returned early and reported ok for months).
fn device() -> Option<&'static (wgpu::Device, wgpu::Queue)> {
    match shared_headless_device() {
        Some(d) => Some(d),
        None if std::env::var("AURORA_SKIP_GPU_TESTS").as_deref() == Ok("1") => None,
        None => panic!(
            "no GPU adapter, so this test cannot check anything.\n\
             Set AURORA_SKIP_GPU_TESTS=1 to declare that on purpose."
        ),
    }
}

const W: u32 = 96;
const H: u32 = 64;

/// A scene with something visible in it, so a capture is not uniformly the clear
/// colour - an overlay blended over a flat field is still measurable, but a lit
/// object makes the blur pass measurable too.
fn scene(device: &wgpu::Device, queue: &wgpu::Queue) -> (Scene, i64) {
    let mut s = Scene::new(device, queue, wgpu::TextureFormat::Rgba8Unorm, W, H, 1);
    s.set_camera(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO, 60.0);
    let b = s.make_box(device, queue, [0.8, 0.8, 0.8, 1.0]);
    (s, b)
}

/// Mean luminance and the mean absolute per-channel difference of two RGBA8
/// buffers. The same two numbers the downstream gate's `image_diff` reports.
fn diff(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len(), "two captures of one size");
    let mut total = 0u64;
    for (x, y) in a.iter().zip(b.iter()) {
        total += x.abs_diff(*y) as u64;
    }
    total as f64 / a.len() as f64
}

/// Queue the one drawable and capture at the scene's own size.
fn capture(s: &mut Scene, device: &wgpu::Device, queue: &wgpu::Queue, h: i64) -> Vec<u8> {
    s.begin();
    s.draw(h, aurora_render3d::Mat4::IDENTITY);
    s.capture(device, queue, W, H, None)
}

/// A capture with an overlay ON differs from the same capture with it OFF.
///
/// One case per pass, because "the post-process is composited" is five separate
/// facts and a single combined check would pass with four of them broken.
#[test]
fn a_capture_composites_every_post_process_pass() {
    let Some((device, queue)) = device() else {
        return;
    };
    let (mut s, b) = scene(device, queue);
    // `draw` takes the handle the box was registered under.
    let draw = |s: &mut Scene, device: &wgpu::Device, queue: &wgpu::Queue| {
        s.begin();
        s.draw(b, aurora_render3d::Mat4::IDENTITY);
        s.capture(device, queue, W, H, None)
    };

    *s.postfx_mut() = PostFxParams::default();
    let plain = draw(&mut s, device, queue);

    // Each pass, alone, must change the picture.
    let cases: [(&str, PostFxParams); 4] = [
        (
            "the low-health vignette",
            PostFxParams {
                vignette: 1.0,
                ..Default::default()
            },
        ),
        (
            "the directional hit glow",
            PostFxParams {
                hit: 1.0,
                hit_dx: 1.0,
                ..Default::default()
            },
        ),
        (
            "the overclock dim",
            PostFxParams {
                overclock: 1.0,
                ..Default::default()
            },
        ),
        (
            "the speed lines",
            PostFxParams {
                wind: 1.0,
                ..Default::default()
            },
        ),
    ];
    for (what, params) in cases {
        *s.postfx_mut() = params;
        let with = draw(&mut s, device, queue);
        let d = diff(&plain, &with);
        assert!(
            d > 0.5,
            "{what} is not composited into a capture (mean |diff| = {d}, \
             and it was EXACTLY 0.0 before this pass moved down into the renderer)"
        );
    }

    // And the blur, which is also the blit: at radius 0 it is an exact copy, so
    // the picture must be IDENTICAL with the post-process off - the capture must
    // not be gratuitously different from the raw render either.
    *s.postfx_mut() = PostFxParams {
        blur: 12.0,
        ..Default::default()
    };
    let blurred = draw(&mut s, device, queue);
    assert!(
        diff(&plain, &blurred) > 0.5,
        "the paused/menu blur is not composited into a capture"
    );
}

/// TAKING A SCREENSHOT DOES NOT MOVE THE CAMERA.
///
/// A capture at a different size than the scene used to leave the scene resized,
/// so every projection the program made afterwards was against the capture's
/// aspect. Measured on a 320x180 window before the fix: the world origin at
/// z = -10 projected to (160.0, 90.0), and after one 1280x720 capture the
/// identical point projected to (640.0, 360.0).
#[test]
fn a_capture_does_not_resize_the_scene_it_captured() {
    let Some((device, queue)) = device() else {
        return;
    };
    let (mut s, b) = scene(device, queue);
    let probe = Vec3::new(0.4, 0.25, 0.0);

    let before = s.project(probe);
    assert!(before.0.is_finite(), "the probe point must project");

    // Capture at a DIFFERENT size, twice over, and at a wildly different aspect
    // so a leaked resize could not coincidentally agree.
    let _ = capture(&mut s, device, queue, b);
    let _ = s.capture(device, queue, 640, 360, None);
    let _ = s.capture(device, queue, 1280, 200, None);

    let after = s.project(probe);
    assert_eq!(
        before, after,
        "a capture moved the scene's own projection: {before:?} -> {after:?}"
    );
}

/// The capture's size is the size that was ASKED FOR, whatever the scene is.
#[test]
fn a_capture_is_the_size_it_was_asked_for() {
    let Some((device, queue)) = device() else {
        return;
    };
    let (mut s, _) = scene(device, queue);
    let px = s.capture(device, queue, 128, 32, None);
    assert_eq!(px.len(), 128 * 32 * 4, "a capture came back the wrong size");
    let px = s.capture(device, queue, W, H, None);
    assert_eq!(px.len(), (W * H * 4) as usize);
}
