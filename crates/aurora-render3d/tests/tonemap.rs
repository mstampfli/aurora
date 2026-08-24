//! The frame the display actually receives is TONEMAPPED and sRGB-ENCODED.
//!
//! Both were missing, and the second was the single largest reason a correctly
//! lit scene looked wrong. Textures were uploaded as `Rgba8UnormSrgb`, so
//! sampling DECODED them to linear; every light was summed in linear; and then
//! the result was written straight to a swapchain that `aurora-window`
//! deliberately picks as NON-sRGB, with nothing to encode it back. Linear values
//! were handed to the display as though they were already sRGB, which darkens
//! the whole image and crushes exactly the range shadow detail lives in.
//!
//! Nothing caught it, because every existing check compared one render against
//! another render and both were equally wrong. These tests compare against the
//! ARITHMETIC instead, which is the only thing that could have failed while the
//! bug was present.

use aurora_render3d::{headless_device, render_offscreen_with_hud, Renderer3D};

/// ONE device for the whole file, and one test at a time.
///
/// The first version created a device per CALL - up to three per test, four
/// tests running in parallel - and the suite died with SIGSEGV inside the
/// driver. It passed in isolation every time, which is what an unserialised
/// device race looks like from the outside: fine until the machine is busy.
///
/// `aurora-render3d` already knew this. `gpu_guard` exists in the crate for
/// exactly this reason, with the note that several drivers dislike concurrent
/// device creation - but it is crate-private, so an integration test has to
/// bring its own. Sharing one device also stops the file rebuilding the whole
/// pipeline set a dozen times.
fn gpu() -> Option<&'static (wgpu::Device, wgpu::Queue)> {
    static GPU: std::sync::OnceLock<Option<(wgpu::Device, wgpu::Queue)>> =
        std::sync::OnceLock::new();
    GPU.get_or_init(|| match headless_device() {
        Some(d) => Some(d),
        None if std::env::var("AURORA_SKIP_GPU_TESTS").as_deref() == Ok("1") => None,
        None => panic!(
            "no GPU adapter, so this test would check NOTHING and still report ok.\n\
             Set AURORA_SKIP_GPU_TESTS=1 to say so on purpose."
        ),
    })
    .as_ref()
}

/// Serialise the tests: they share one device, and a readback is a full stall.
fn guard() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

/// Narkowicz's ACES fit - the same curve the resolve shader applies.
fn aces(x: f32) -> f32 {
    let (a, b, c, d, e) = (2.51f32, 0.03f32, 2.43f32, 0.59f32, 0.14f32);
    ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)
}

/// The piecewise sRGB transfer function, as the shader applies it.
fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Render an empty scene whose clear colour is `linear`, and give back the red
/// byte the display would receive.
fn clear_to_byte(linear: f32) -> Option<u8> {
    clear_to_byte_with(linear, None)
}

/// As above, with an optional `(strength, threshold)` bloom setting.
fn clear_to_byte_with(linear: f32, bloom: Option<(f32, f32)>) -> Option<u8> {
    let (device, queue) = gpu()?;
    let (w, h) = (32u32, 32u32);
    // A non-sRGB target, which is what the window picks and therefore the case
    // that must encode in the shader.
    let mut r = Renderer3D::new(device, queue, wgpu::TextureFormat::Rgba8Unorm, w, h, 1);
    match bloom {
        Some((strength, threshold)) => r.set_bloom(strength, threshold),
        None => r.set_bloom(0.0, 1.0),
    }
    let px = render_offscreen_with_hud(
        &mut r,
        device,
        queue,
        w,
        h,
        [linear, linear, linear, 1.0],
        None,
    );
    Some(px[0])
}

/// Bloom actually reaches the image, and switching it off actually removes it.
///
/// The off case is the one worth stating: with strength 0 the whole
/// downsample/upsample chain is SKIPPED, so the resolve must not sample a chain
/// that was never rendered this frame. A version that multiplied by zero instead
/// of branching would read stale or uninitialised texels and look identical
/// right up until it did not.
#[test]
fn bloom_brightens_when_on_and_is_absent_when_off() {
    let _g = guard();
    let Some(off) = clear_to_byte_with(0.5, None) else {
        return;
    };
    let Some(on) = clear_to_byte_with(0.5, Some((0.5, 0.1))) else {
        return;
    };
    assert!(
        on > off + 5,
        "bloom on gave {on} and off gave {off}: the chain is not reaching the image"
    );

    // And with bloom off the result must match the plain tonemap prediction,
    // which is what says the skipped chain contributed exactly nothing.
    let want = (linear_to_srgb(aces(0.5)) * 255.0).round();
    assert!(
        (off as f32 - want).abs() <= 3.0,
        "bloom off gave {off}, but the tonemap alone predicts {want}"
    );
}

/// Mid-grey is the whole argument. Linear 0.216 is what sRGB 0.5 decodes to, so
/// a correct pipeline puts it back near the middle of the range; the unencoded
/// pipeline reports it far darker.
///
/// The two predictions are 154 and 83 - nowhere near each other, which is the
/// point. A test whose passing and failing values are close cannot tell you
/// which one it saw.
#[test]
fn mid_grey_survives_the_round_trip_instead_of_going_dark() {
    let _g = guard();
    let Some(got) = clear_to_byte(0.216) else {
        return;
    };
    let want = (linear_to_srgb(aces(0.216)) * 255.0).round();
    let unencoded = (aces(0.216) * 255.0).round();

    assert!(
        (got as f32 - want).abs() <= 3.0,
        "mid-grey came back {got}, expected ~{want} (tonemapped and sRGB-encoded).\n\
         {unencoded} would mean the encode is missing - the exact bug this exists to catch."
    );
    assert!(
        (got as f32 - unencoded).abs() > 20.0,
        "the encoded and unencoded predictions are too close for this test to \
         discriminate; it would pass either way"
    );
}

/// The endpoints have to stay put: an encode that shifted black or white would
/// be a different bug wearing the same clothes.
#[test]
fn black_stays_black_and_bright_saturates_white() {
    let _g = guard();
    let Some(black) = clear_to_byte(0.0) else {
        return;
    };
    assert_eq!(black, 0, "black must not be lifted");

    let Some(white) = clear_to_byte(8.0) else {
        return;
    };
    assert!(
        white >= 250,
        "a value far above 1.0 must tonemap toward white, got {white}"
    );
}

/// The tonemap must actually COMPRESS: without it, anything above 1.0 clipped
/// flat, so two different bright values were indistinguishable. This is what
/// makes highlights carry detail instead of becoming one white blob.
#[test]
fn values_above_one_stay_distinguishable_instead_of_clipping_flat() {
    let _g = guard();
    let Some(a) = clear_to_byte(1.2) else {
        return;
    };
    let Some(b) = clear_to_byte(2.5) else {
        return;
    };
    assert!(
        b > a,
        "1.2 gave {a} and 2.5 gave {b}: both clipped to the same value, so the \
         tonemap is not compressing the range above 1.0"
    );
    assert!(a < 255, "1.2 should not already be pure white, got {a}");
}
