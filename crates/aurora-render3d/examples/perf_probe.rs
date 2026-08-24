//! What the frame actually costs, per stage.
//!
//! ```text
//! cargo run --release -p aurora-render3d --example perf_probe
//! ```
//!
//! Exists because "it should be cheap" is not a measurement. The resolve added
//! ten fullscreen passes and the IBL added a bake, and the only honest way to
//! say whether that matters is to time it with the bake forced on and off.
//!
//! Each figure is GPU-synchronised: the frame is submitted and the device polled
//! to completion before the clock stops, so it is wall time for work actually
//! finished rather than for commands merely queued.

use aurora_render3d::{headless_device, offscreen_target, MeshData, Renderer3D, Vec3};
use std::time::Instant;

fn main() {
    // WHICH adapter is doing this matters more than any number below it: a
    // software rasteriser and a discrete GPU differ by two orders of magnitude,
    // and a timing reported without naming the device is not a measurement.
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
    for a in instance.enumerate_adapters(wgpu::Backends::all()) {
        let i = a.get_info();
        println!("adapter: {:?} {} ({:?})", i.device_type, i.name, i.backend);
    }
    let chosen = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }));
    if let Some(a) = &chosen {
        let i = a.get_info();
        println!("CHOSEN:  {:?} {} ({:?})", i.device_type, i.name, i.backend);
    }
    let Some((device, queue)) = headless_device() else {
        eprintln!("no GPU adapter");
        std::process::exit(1);
    };
    println!();
    let (w, h) = (1920u32, 1080u32);
    let tex = offscreen_target(&device, w, h);
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut r = Renderer3D::new(&device, &queue, wgpu::TextureFormat::Rgba8Unorm, w, h, 1);
    let mesh = r.add_mesh(&device, &MeshData::cube());
    let mat = r.add_material(
        &device,
        &queue,
        &aurora_render3d::MaterialDesc::flat([0.8, 0.4, 0.2, 1.0]),
    );
    r.set_sky(true, Vec3::new(0.3, 0.5, 0.9), Vec3::new(0.8, 0.85, 0.9));
    r.set_light(Vec3::new(0.4, 1.0, 0.3), Vec3::ONE, 0.3);

    let proj = aurora_render3d::perspective(60f32.to_radians(), w as f32 / h as f32, 0.1, 200.0);
    let eye = Vec3::new(9.0, 6.0, 12.0);
    let vp = proj * aurora_render3d::look_at(eye, Vec3::ZERO, Vec3::Y);
    r.set_camera(vp, eye);

    // Enough draws that the scene pass is not free, so the resolve is measured
    // against a realistic frame rather than against an empty one.
    let draw_all = |r: &mut Renderer3D| {
        for i in 0..400 {
            let x = (i % 20) as f32 - 10.0;
            let z = (i / 20) as f32 - 10.0;
            r.draw(mesh, mat, glam_model(x, z), None);
        }
    };

    let mut run =
        |label: &str, frames: u32, bloom: (f32, f32), animate_sky: bool, r: &mut Renderer3D| {
            r.set_bloom(bloom.0, bloom.1);
            // Warm-up: the first frame builds pipelines and bakes the environment,
            // and averaging that into a steady-state number would flatter or
            // slander every other frame.
            for _ in 0..5 {
                frame(r, &device, &queue, &view, draw_all, false, 0.0);
            }
            let t = Instant::now();
            for i in 0..frames {
                frame(r, &device, &queue, &view, draw_all, animate_sky, i as f32);
            }
            let ms = t.elapsed().as_secs_f64() * 1000.0 / frames as f64;
            println!("{label:<44} {ms:>7.3} ms/frame");
            ms
        };

    println!("1920x1080, 400 cubes, GPU-synchronised\n");
    let off = run("scene + resolve (bloom off)", 60, (0.0, 1.0), false, &mut r);
    let on = run("scene + resolve + bloom", 60, (0.04, 1.0), false, &mut r);
    let baking = run(
        "+ sky changing EVERY frame (IBL rebake)",
        60,
        (0.04, 1.0),
        true,
        &mut r,
    );

    println!();
    println!(
        "bloom chain                                  {:>7.3} ms",
        on - off
    );
    println!(
        "IBL rebake (worst case: animated sky)        {:>7.3} ms",
        baking - on
    );
    println!();
    println!("A static sky bakes once and costs 0 ms/frame after that.");
}

fn glam_model(x: f32, z: f32) -> aurora_render3d::Mat4 {
    aurora_render3d::Mat4::from_translation(Vec3::new(x * 2.0, 0.0, z * 2.0))
}

fn frame(
    r: &mut Renderer3D,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    view: &wgpu::TextureView,
    draw_all: impl Fn(&mut Renderer3D),
    animate_sky: bool,
    t: f32,
) {
    if animate_sky {
        // Any change at all defeats the bake's dirty check, which is exactly the
        // case a day/night cycle would hit.
        r.set_sky(
            true,
            Vec3::new(0.3 + t * 1e-4, 0.5, 0.9),
            Vec3::new(0.8, 0.85, 0.9),
        );
    }
    // A frame STARTS by clearing the queue. Without this the draw list grows by
    // 400 every frame and the probe measures its own leak instead of the
    // renderer - which is exactly what it did the first time it was run.
    r.begin();
    draw_all(r);
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    r.render(device, queue, &mut enc, view, [0.0, 0.0, 0.0, 1.0]);
    queue.submit(Some(enc.finish()));
    device.poll(wgpu::Maintain::Wait);
}
