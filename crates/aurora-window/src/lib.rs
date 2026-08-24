//! Real-time window + input for Aurora games (winit + wgpu).
//!
//! ONE window and ONE input state, both in `imm`: a thread-local `ImmApp`
//! holding the winit window, the wgpu surface, the held keys and buttons, the
//! typed-character queue and the gamepad routing, driven by the immediate-mode
//! builtins the Aurora runtime calls.
//!
//! There used to be two. A `run(title, w, h, |input, dt, fb|)` callback loop
//! with its own `App`, its own event handler and its own `Input`/`Key` types sat
//! beside it, reachable only from `aurorac window`; nothing an Aurora program
//! could do went through it. Its input core WAS unit-tested and the live one was
//! not, so this module's own header claimed "the input/timing core lives in
//! `input` and is unit-tested without a window" - true of the copy nobody ran,
//! and read as a statement about the input a game actually gets. The demo is
//! built on the real path now, and the edges of THAT path are what the tests in
//! `imm` cover.
//!
//! **Place in the graph.** Sits on `gfx` and `render3d`; called by `aurora-runtime`.
//!
//! **Never.** Never contains rendering algorithms; it owns the window, the event loop and the immediate-mode surface.

mod imm;
// Gamepads. A module rather than a pile of `imm_pad_*` re-exports: pad state is
// not window state - it exists with no window open, which is what lets a
// headless test drive a controller.
pub mod pad;
pub use imm::{
    blur as imm_blur, damage as imm_damage, grab_mouse as imm_grab_mouse, imm_leak,
    inject_char as imm_inject_char, inject_key as imm_inject_key,
    inject_mouse_button as imm_inject_mouse_button, inject_mouse_move as imm_inject_mouse_move,
    inject_mouse_pos as imm_inject_mouse_pos, inject_scroll as imm_inject_scroll,
    input_char as imm_input_char, key_code as imm_key_code, key_down as imm_key_down,
    key_name as imm_key_name, mouse as imm_mouse, mouse_button as imm_mouse_button,
    mouse_delta as imm_mouse_delta, open as imm_open, poll_pads, present as imm_present,
    r3d_anim_aim_upper as imm_r3d_anim_aim_upper, r3d_anim_blend as imm_r3d_anim_blend,
    r3d_anim_blend_clip as imm_r3d_anim_blend_clip,
    r3d_anim_blend_space as imm_r3d_anim_blend_space,
    r3d_anim_blend_weight as imm_r3d_anim_blend_weight, r3d_anim_clip as imm_r3d_anim_clip,
    r3d_anim_clip_upper as imm_r3d_anim_clip_upper, r3d_anim_done as imm_r3d_anim_done,
    r3d_anim_done_upper as imm_r3d_anim_done_upper, r3d_anim_play as imm_r3d_anim_play,
    r3d_anim_play_upper as imm_r3d_anim_play_upper, r3d_anim_restart as imm_r3d_anim_restart,
    r3d_anim_seek as imm_r3d_anim_seek, r3d_anim_seek_upper as imm_r3d_anim_seek_upper,
    r3d_anim_speed as imm_r3d_anim_speed, r3d_anim_stop_upper as imm_r3d_anim_stop_upper,
    r3d_anim_time as imm_r3d_anim_time, r3d_anim_update as imm_r3d_anim_update,
    r3d_begin as imm_r3d_begin, r3d_bloom as imm_r3d_bloom, r3d_bone_map as imm_r3d_bone_map,
    r3d_camera as imm_r3d_camera, r3d_camera_roll as imm_r3d_camera_roll,
    r3d_capture as imm_r3d_capture, r3d_clear as imm_r3d_clear,
    r3d_clear_lights as imm_r3d_clear_lights, r3d_clear_pose as imm_r3d_clear_pose,
    r3d_clip_add as imm_r3d_clip_add, r3d_clip_count as imm_r3d_clip_count,
    r3d_clip_duration as imm_r3d_clip_duration, r3d_clip_index as imm_r3d_clip_index,
    r3d_clip_joint_basis as imm_r3d_clip_joint_basis, r3d_clip_joint_ok as imm_r3d_clip_joint_ok,
    r3d_clip_joint_world as imm_r3d_clip_joint_world, r3d_clip_name as imm_r3d_clip_name,
    r3d_clip_rig as imm_r3d_clip_rig, r3d_clip_root as imm_r3d_clip_root,
    r3d_debug_line as imm_r3d_debug_line, r3d_debug_skeleton as imm_r3d_debug_skeleton,
    r3d_draw as imm_r3d_draw, r3d_draw_billboard as imm_r3d_draw_billboard,
    r3d_draw_flash as imm_r3d_draw_flash, r3d_draw_on_joint as imm_r3d_draw_on_joint,
    r3d_draw_quat as imm_r3d_draw_quat, r3d_draw_scaled as imm_r3d_draw_scaled,
    r3d_draw_shield as imm_r3d_draw_shield, r3d_draw_skinned as imm_r3d_draw_skinned,
    r3d_draw_tint as imm_r3d_draw_tint, r3d_exposure as imm_r3d_exposure, r3d_fog as imm_r3d_fog,
    r3d_free_model as imm_r3d_free_model, r3d_frustum_cull as imm_r3d_frustum_cull,
    r3d_hide_joint as imm_r3d_hide_joint, r3d_joint_basis as imm_r3d_joint_basis,
    r3d_joint_count as imm_r3d_joint_count, r3d_joint_dump as imm_r3d_joint_dump,
    r3d_joint_index as imm_r3d_joint_index, r3d_joint_name as imm_r3d_joint_name,
    r3d_joint_pos as imm_r3d_joint_pos, r3d_joint_world as imm_r3d_joint_world,
    r3d_light as imm_r3d_light, r3d_load_assembly as imm_r3d_load_assembly,
    r3d_load_character as imm_r3d_load_character, r3d_load_model as imm_r3d_load_model,
    r3d_load_part as imm_r3d_load_part, r3d_make_box as imm_r3d_make_box,
    r3d_make_box_emissive as imm_r3d_make_box_emissive,
    r3d_make_box_sized as imm_r3d_make_box_sized, r3d_make_plane as imm_r3d_make_plane,
    r3d_make_sphere as imm_r3d_make_sphere, r3d_make_sprite as imm_r3d_make_sprite,
    r3d_material_count as imm_r3d_material_count, r3d_material_name as imm_r3d_material_name,
    r3d_material_texture as imm_r3d_material_texture, r3d_mesh_bytes as imm_r3d_mesh_bytes,
    r3d_mesh_count as imm_r3d_mesh_count, r3d_mesh_slots as imm_r3d_mesh_slots,
    r3d_model_centre as imm_r3d_model_centre, r3d_model_extent as imm_r3d_model_extent,
    r3d_model_mesh as imm_r3d_model_mesh, r3d_model_of as imm_r3d_model_of,
    r3d_part_add as imm_r3d_part_add, r3d_point_light as imm_r3d_point_light,
    r3d_point_shadows as imm_r3d_point_shadows, r3d_pose_bone as imm_r3d_pose_bone,
    r3d_present as imm_r3d_present, r3d_recipe_clear as imm_r3d_recipe_clear,
    r3d_root_dx as imm_r3d_root_dx, r3d_root_dy as imm_r3d_root_dy, r3d_root_dz as imm_r3d_root_dz,
    r3d_screen_ok as imm_r3d_screen_ok, r3d_shadows as imm_r3d_shadows,
    r3d_show_joints as imm_r3d_show_joints, r3d_sky as imm_r3d_sky, r3d_ssao as imm_r3d_ssao,
    r3d_texture_bytes as imm_r3d_texture_bytes, r3d_texture_count as imm_r3d_texture_count,
    r3d_viewmodel as imm_r3d_viewmodel, r3d_world_to_screen as imm_r3d_world_to_screen,
    r3d_yaw_rotate as imm_r3d_yaw_rotate, scroll as imm_scroll, speedlines as imm_speedlines,
    surface_h as imm_surface_h, surface_w as imm_surface_w, terrain_draw as imm_terrain_draw,
    window_fullscreen as imm_window_fullscreen,
};

use std::sync::Arc;
use std::time::Instant;

use aurora_gfx::Framebuffer;
use winit::event_loop::EventLoop;
use winit::window::Window;

/// Build a winit event loop. On the free-unix backends (X11/Wayland) winit panics if the event loop
/// is created off the main thread, but the flag is just advisory there, so the Aurora runtime runs
/// the JIT'd program on a worker thread and opts into `any_thread`. macOS is the OPPOSITE: the event
/// loop MUST own the OS main thread and there is no opt-out, so on macOS aurorac runs the program on
/// the main thread (see aurorac/src/main.rs) and we build the loop plainly here. Windows is relaxed.
pub(crate) fn new_event_loop() -> Result<EventLoop<()>, winit::error::EventLoopError> {
    #[allow(unused_mut)]
    let mut builder = EventLoop::builder();
    #[cfg(any(
        target_os = "linux",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "netbsd",
        target_os = "openbsd"
    ))]
    {
        use winit::platform::wayland::EventLoopBuilderExtWayland;
        builder.with_any_thread(true);
    }
    builder.build()
}

/// A built-in interactive demo: an arrow-key/WASD-controlled box with simple
/// momentum and wall bounces, drawn each frame. Opens a window and blocks until
/// closed. Useful as a smoke test that the real-time path works end to end -
/// and it is the REAL path now: the same `imm` window, the same held-key state
/// and the same present that every Aurora program uses.
///
/// It used to drive a second window implementation (`run` + `App` + `Input` +
/// `Key` + a second winit event handler) that existed for this function alone.
/// A smoke test that exercises a copy of the system proves the copy works.
pub fn demo() -> Result<(), String> {
    use aurora_gfx::Color;
    let (w, h) = (200u32, 150u32);
    let mut x = (w / 2) as f32;
    let mut y = (h / 2) as f32;
    let (mut vx, mut vy) = (48.0f32, 33.0f32);

    imm::open(w, h);
    // Aurora key codes resolved BY NAME, so the demo cannot drift from the one
    // key table (see `imm::key_code`).
    let code = |n: &str| imm::key_code(n).ok_or_else(|| format!("no key {n}"));
    let (left, right, up, down) = (code("Left")?, code("Right")?, code("Up")?, code("Down")?);
    let (ka, kd, kw, ks) = (code("A")?, code("D")?, code("W")?, code("S")?);
    let esc = code("Escape")?;

    let mut fb = Framebuffer::new(w, h);
    let mut last = Instant::now();
    loop {
        let now = Instant::now();
        let dt = now.duration_since(last).as_secs_f32().min(0.05);
        last = now;

        let accel = 320.0;
        if imm::key_down(left) || imm::key_down(ka) {
            vx -= accel * dt;
        }
        if imm::key_down(right) || imm::key_down(kd) {
            vx += accel * dt;
        }
        if imm::key_down(up) || imm::key_down(kw) {
            vy -= accel * dt;
        }
        if imm::key_down(down) || imm::key_down(ks) {
            vy += accel * dt;
        }
        x += vx * dt;
        y += vy * dt;
        // Bounce off the walls.
        if x < 4.0 {
            x = 4.0;
            vx = vx.abs();
        }
        if x > (w - 4) as f32 {
            x = (w - 4) as f32;
            vx = -vx.abs();
        }
        if y < 4.0 {
            y = 4.0;
            vy = vy.abs();
        }
        if y > (h - 4) as f32 {
            y = (h - 4) as f32;
            vy = -vy.abs();
        }

        fb.clear(Color::rgb(10, 12, 22));
        let c = Color::rgb(120, 200, 255);
        for dy in -3..=3 {
            for dx in -3..=3 {
                fb.set(x as i32 + dx, y as i32 + dy, c);
            }
        }
        if !imm::present(&fb.rgba()) || imm::key_down(esc) {
            break;
        }
    }
    Ok(())
}

/// wgpu surface + a blit pipeline that presents the CPU framebuffer texture,
/// and (for 3D programs) a [`Scene`](aurora_render3d::Scene) rendered straight
/// to the surface with a depth buffer.
pub(crate) struct Gfx {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    tex_w: u32,
    tex_h: u32,
    /// Lazily-created 3D scene (only for programs that use the 3D builtins).
    pub(crate) scene: Option<aurora_render3d::Scene>,
    /// HUD overlay: blits the CPU framebuffer over the 3D scene, compositing
    /// source-over on the framebuffer's real alpha channel.
    ///
    /// The renderer's type, not a private one, because `r3d_capture` composites
    /// the same overlay offscreen and the two must be the same pass.
    hud: aurora_render3d::HudOverlay,
}

// The speed lines, the damage/overclock feedback and the paused-menu blur used to
// be five pipelines and three WGSL programs RIGHT HERE, private to the live
// surface path. They are `aurora_render3d::PostFx` now, one level down, so the
// offscreen capture composites exactly what the window composites instead of
// compositing nothing - which is what it did, measurably: image_diff was 0.0
// between a capture with every overlay at full strength and one with them all
// off. Dependencies point down, so the parameters travel on the Scene.

const BLIT_WGSL: &str = r#"
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
    var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    var o: VOut;
    let xy = p[i];
    o.pos = vec4<f32>(xy, 0.0, 1.0);
    o.uv = vec2<f32>(xy.x * 0.5 + 0.5, 1.0 - (xy.y * 0.5 + 0.5));
    return o;
}
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    // The 2D path presents the framebuffer AS the image, so alpha is not
    // coverage over anything - force opaque. Without this a 2D game that
    // cleared its background would present a transparent frame.
    return vec4<f32>(textureSample(tex, samp, in.uv).rgb, 1.0);
}
"#;

impl Gfx {
    pub(crate) fn new(window: Arc<Window>, tex_w: u32, tex_h: u32) -> Result<Gfx, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| format!("create surface: {e}"))?;
        // Hybrid-laptop GPU selection: HighPerformance can still hand back the integrated GPU, so
        // EXPLICITLY enumerate every adapter and prefer a surface-compatible DISCRETE one. Logs all
        // candidates so it's visible which GPUs exist and which we picked. Falls back to the normal
        // request if enumeration finds no discrete GPU (e.g. the dGPU isn't exposed to Vulkan - then
        // the user must launch with __NV_PRIME_RENDER_OFFLOAD=1 __VK_LAYER_NV_optimus=NVIDIA_only).
        let mut all = instance.enumerate_adapters(wgpu::Backends::all());
        let mut pick: Option<usize> = None;
        for (i, a) in all.iter().enumerate() {
            let info = a.get_info();
            let compat = a.is_surface_supported(&surface);
            eprintln!(
                "[aurora] candidate GPU: {} ({:?}, {:?}, surface_ok={})",
                info.name, info.device_type, info.backend, compat
            );
            if pick.is_none() && compat && info.device_type == wgpu::DeviceType::DiscreteGpu {
                pick = Some(i);
            }
        }
        let adapter = match pick {
            Some(i) => all.swap_remove(i),
            None => pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            }))
            .ok_or("no GPU adapter")?,
        };
        {
            // Print the GPU we actually got. On a hybrid laptop this reveals if we're (wrongly)
            // on the integrated GPU instead of the discrete one - the #1 cause of "laggy on a
            // strong GPU". If it's the iGPU, relaunch with PRIME offload:
            //   __NV_PRIME_RENDER_OFFLOAD=1 __VK_LAYER_NV_optimus=NVIDIA_only <game>
            let info = adapter.get_info();
            eprintln!(
                "[aurora] GPU: {} ({:?}, backend {:?})",
                info.name, info.device_type, info.backend
            );
        }
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("aurora-window"),
                required_features: wgpu::Features::empty(),
                // Use the adapter's full limits (desktop GPUs) so the 3D renderer
                // gets real performance and large scenes, not the conservative
                // downlevel fallback.
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("request device: {e}"))?;

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);
        // Present mode: DEFAULT to plain Fifo (the long-standing baseline - vsync-capped, GPU idles
        // between frames, coolest/most stable on a throttled laptop). Override at runtime with
        // AURORA_PRESENT=mailbox|relaxed|immediate|fifo to A/B which feels best on this machine
        // (Mailbox = uncapped/lowest-latency but maxes the GPU; relaxed = adaptive vsync, no hard
        // cliff; immediate = uncapped, may tear). Falls back to Fifo if the pick is unsupported.
        let present_mode = {
            let want = std::env::var("AURORA_PRESENT")
                .unwrap_or_default()
                .to_lowercase();
            let pick = match want.as_str() {
                "mailbox" => wgpu::PresentMode::Mailbox,
                "relaxed" | "fiforelaxed" | "adaptive" => wgpu::PresentMode::FifoRelaxed,
                "immediate" | "nosync" => wgpu::PresentMode::Immediate,
                _ => wgpu::PresentMode::Fifo,
            };
            if caps.present_modes.contains(&pick) {
                pick
            } else {
                wgpu::PresentMode::Fifo
            }
        };
        eprintln!("[aurora] present mode: {:?}", present_mode);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            // 1 (not 2) frame of queued latency: lowest input lag, which matters for a shooter and
            // is a common cause of "feels laggy" even at a fine framerate. The scene is tiny so the
            // reduced CPU/GPU overlap costs nothing here.
            desired_maximum_frame_latency: 1,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
        };
        surface.configure(&device, &config);

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("framebuffer"),
            size: wgpu::Extent3d {
                width: tex_w,
                height: tex_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("blit"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blit"),
            source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blit"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: "vs",
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: "fs",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        // HUD overlay: the renderer's shared pass (see `aurora_render3d::hud`).
        let hud = aurora_render3d::HudOverlay::new(&device, format, tex_w, tex_h);

        Ok(Gfx {
            surface,
            device,
            queue,
            config,
            pipeline,
            texture,
            bind_group,
            tex_w,
            tex_h,
            scene: None,
            hud,
        })
    }

    /// Create the 3D scene on first use, sized to the current surface, and return
    /// it along with the device/queue (disjoint borrows).
    pub(crate) fn scene_mut(
        &mut self,
    ) -> (&wgpu::Device, &wgpu::Queue, &mut aurora_render3d::Scene) {
        if self.scene.is_none() {
            self.scene = Some(aurora_render3d::Scene::new(
                &self.device,
                &self.queue,
                self.config.format,
                self.config.width.max(1),
                self.config.height.max(1),
                4, // 4x MSAA for the live window
            ));
        }
        (&self.device, &self.queue, self.scene.as_mut().unwrap())
    }

    /// Recreate the 2D BLIT texture and its bind group at a new size, so a 2D
    /// game's framebuffer can track the window.
    ///
    /// The HUD overlay used to share this texture; it owns its own now and
    /// resizes itself in `HudOverlay::upload`.
    fn resize_blit_texture(&mut self, w: u32, h: u32) {
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("framebuffer"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let nearest = self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("blit"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        self.bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&nearest),
                },
            ],
        });
        self.texture = texture;
        self.tex_w = w;
        self.tex_h = h;
    }

    /// Present the 3D scene to the surface: the scene, its post-process, then
    /// the HUD on top.
    ///
    /// The middle step used to be five inline render passes right here, which is
    /// why the offscreen capture - which cannot reach into this function -
    /// composited none of them. It is `Scene::render_composited` now, one level
    /// down, and `r3d_capture` calls the same thing.
    fn present_scene(
        &mut self,
        hud_rgba: &[u8],
        hud_w: u32,
        hud_h: u32,
        postfx: aurora_render3d::PostFxParams,
    ) {
        let (w, h) = (self.config.width.max(1), self.config.height.max(1));
        let format = self.config.format;
        match self.scene.as_mut() {
            Some(scene) => {
                scene.resize(&self.device, w, h);
                *scene.postfx_mut() = postfx;
            }
            None => return,
        }
        // Upload the HUD framebuffer for the overlay pass. It sizes itself to
        // what the game gave us, so a HUD can track the live window.
        let has_hud = self
            .hud
            .upload(&self.device, &self.queue, hud_rgba, hud_w, hud_h);
        let surface_tex = match self.surface.get_current_texture() {
            Ok(t) => t,
            Err(e) => {
                // Lost/Outdated/Timeout are transient (e.g. during a resize):
                // reconfigure and skip the frame quietly. Surface out of memory
                // is serious and would otherwise be a silent black screen.
                if matches!(e, wgpu::SurfaceError::OutOfMemory) {
                    eprintln!("aurora-window: surface error (out of memory)");
                }
                self.surface.configure(&self.device, &self.config);
                return;
            }
        };
        let view = surface_tex
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        if let Some(scene) = self.scene.as_mut() {
            scene.render_composited(&self.device, &self.queue, &mut enc, &view, format, w, h);
        }
        // HUD overlay pass (load the composited result, blend the HUD on top).
        if has_hud {
            self.hud.composite(&mut enc, &view);
        }
        self.queue.submit(Some(enc.finish()));
        surface_tex.present();
        // Once-per-second FPS / frame-time readout to stderr, so lag is a number, not a feeling.
        {
            use std::cell::Cell;
            use std::time::Instant;
            thread_local! {
                static FRAMES: Cell<u32> = const { Cell::new(0) };
                static T0: Cell<Option<Instant>> = const { Cell::new(None) };
            }
            let now = Instant::now();
            T0.with(|t0| {
                if t0.get().is_none() {
                    t0.set(Some(now));
                }
                let n = FRAMES.with(|f| {
                    let n = f.get() + 1;
                    f.set(n);
                    n
                });
                let el = now.duration_since(t0.get().unwrap()).as_secs_f64();
                if el >= 1.0 {
                    eprintln!(
                        "[aurora] {:.0} fps ({:.1} ms/frame)",
                        n as f64 / el,
                        el * 1000.0 / n as f64
                    );
                    FRAMES.with(|f| f.set(0));
                    t0.set(Some(now));
                }
            });
        }
    }

    pub(crate) fn resize(&mut self, w: u32, h: u32) {
        if w > 0 && h > 0 {
            self.config.width = w;
            self.config.height = h;
            self.surface.configure(&self.device, &self.config);
        }
    }

    /// Present tightly-packed RGBA8 bytes for a `w` x `h` framebuffer.
    pub(crate) fn present_rgba(&mut self, rgba: &[u8], w: u32, h: u32) {
        // Track the framebuffer's size. This used to be done only by the HUD
        // path, which shared this texture - so a 2D-only game that resized its
        // framebuffer uploaded at the old stride. The HUD owns its own texture
        // now, so the blit does its own resizing.
        if w > 0 && h > 0 && (w != self.tex_w || h != self.tex_h) {
            self.resize_blit_texture(w, h);
        }
        // Upload the pixels into the GPU texture.
        self.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(self.tex_w * 4),
                rows_per_image: Some(self.tex_h),
            },
            wgpu::Extent3d {
                width: self.tex_w,
                height: self.tex_h,
                depth_or_array_layers: 1,
            },
        );

        let surface_tex = match self.surface.get_current_texture() {
            Ok(t) => t,
            Err(e) => {
                // Lost/Outdated/Timeout are transient (e.g. during a resize):
                // reconfigure and skip the frame quietly. Surface out of memory
                // is serious and would otherwise be a silent black screen.
                if matches!(e, wgpu::SurfaceError::OutOfMemory) {
                    eprintln!("aurora-window: surface error (out of memory)");
                }
                self.surface.configure(&self.device, &self.config);
                return;
            }
        };
        let view = surface_tex
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit(Some(enc.finish()));
        surface_tex.present();
    }
}
