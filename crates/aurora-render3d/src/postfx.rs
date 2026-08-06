//! The fullscreen POST-PROCESS a rendered scene is presented through: the
//! blur backdrop, the procedural speed lines, and the damage / overclock
//! feedback.
//!
//! It lives HERE, below both the window and the offscreen capture, because both
//! of them present the same scene and a capture that does not composite what the
//! window composites is not a screenshot of the game.
//!
//! This used to be five pipelines and three WGSL programs private to
//! `aurora-window::Gfx`, reachable only from the live surface path.
//! `render_offscreen_with_hud` therefore composited NONE of it, and its own doc
//! claimed the opposite - "a capture is the frame the game draws rather than a
//! second compositor's opinion of it". Measured: the same scene captured with
//! every overlay at full strength and with every overlay off gave
//! `image_diff = 0.0` exactly, so every capture-based check in the downstream
//! gate was structurally blind to the entire overlay layer. A regression that
//! pinned the damage vignette on, or off, would have passed all of them.
//!
//! One implementation, one set of shaders, one call. The HUD overlay is
//! deliberately NOT part of it: the HUD composites on top of the post-process,
//! and it already lives here for the same reason (see [`crate::hud`]).

/// What the post-process should do this frame.
///
/// Plain data, `Copy`, and stored on the [`Scene`](crate::Scene) rather than in
/// the window: the scene is the thing being presented, so the parameters travel
/// with it to whichever presentation path renders it.
///
/// All-zero is "composite nothing", and it is the [`Default`].
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct PostFxParams {
    /// Fullscreen blur radius in pixels; 0 = an exact copy. The paused/menu
    /// backdrop.
    pub blur: f32,
    /// Speed/wind line intensity; 0 = no lines.
    pub wind: f32,
    /// Clock the speed lines shimmer on, in seconds.
    pub time: f32,
    /// Low-health red vignette strength.
    pub vignette: f32,
    /// Directional hit-glow strength.
    pub hit: f32,
    /// Direction the hit came from, in screen space.
    pub hit_dx: f32,
    pub hit_dy: f32,
    /// Overclock dim: darkens the surround so glowing enemies read.
    pub overclock: f32,
}

impl PostFxParams {
    /// Would this composite anything at all?
    ///
    /// Only used to skip work; correctness never depends on it, because each
    /// pass already tests its own parameter.
    pub fn is_noop(&self) -> bool {
        self.blur < 0.25
            && self.wind <= 0.001
            && self.vignette <= 0.001
            && self.hit <= 0.001
            && self.overclock <= 0.001
    }
}

// Procedural radial speed/wind lines: soft, diffuse white streaks anchored at the
// screen edges, fading to a clear centre. Driven by a wind intensity + time uniform.
const SPEEDLINES_WGSL: &str = r#"
struct SL { wind: f32, time: f32, aspect: f32, pad: f32 };
@group(0) @binding(0) var<uniform> u: SL;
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
// Periodic value noise over the circle (so streaks are IRREGULAR, no seam at +-pi).
fn hashp(n: f32, period: f32) -> f32 {
    let m = n - floor(n / period) * period;
    return fract(sin(m * 17.23) * 43758.5453);
}
fn vnoisep(x: f32, period: f32) -> f32 {
    let i = floor(x);
    let f = fract(x);
    let w = f * f * (3.0 - 2.0 * f);
    return mix(hashp(i, period), hashp(i + 1.0, period), w);
}
@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    var p = in.uv * 2.0 - 1.0;
    p.x = p.x * u.aspect;
    let r = length(p);
    let a = atan2(p.y, p.x);
    let ta = a / 6.2831853 + 0.5;          // 0..1 around the circle
    // Irregular multi-scale angular streaks (value noise -> random widths/spacing).
    var s = vnoisep(ta * 23.0, 23.0) * 0.6
          + vnoisep(ta * 57.0, 57.0) * 0.3
          + vnoisep(ta * 131.0, 131.0) * 0.1;
    s = pow(clamp(s, 0.0, 1.0), 9.5);      // high contrast -> crisp, defined streaks
    s = s * (0.7 + 0.3 * sin(u.time * 2.0 + ta * 60.0));   // subtle shimmer
    // Clear centre, ramping to the edges; wind pushes the inner edge inward (longer).
    // Per-angle noise varies how far IN each streak reaches, so lengths are irregular.
    let lenvar = vnoisep(ta * 19.0, 19.0);
    let inner = 1.0 - 0.6 * u.wind * (0.4 + 0.6 * lenvar);
    let radial = smoothstep(inner, 1.25, r);
    // Per-angle brightness so some streaks are much stronger than others (irregular).
    let intvar = 0.35 + 1.0 * vnoisep(ta * 13.0, 13.0);
    let alpha = clamp(s * radial * intvar * u.wind * 5.2, 0.0, 1.0);
    return vec4<f32>(1.0, 1.0, 1.0, alpha);
}
"#;

// Damage feedback: a red low-health vignette (edges, scaled by `vig`) plus a
// directional red glow at the edge in the hit direction (`dir`, scaled by `hit`).
const DAMAGE_WGSL: &str = r#"
struct DMG { vig: f32, hit: f32, dirx: f32, diry: f32, aspect: f32, oc: f32, p1: f32, p2: f32 };
@group(0) @binding(0) var<uniform> u: DMG;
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
@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    let p = in.uv * 2.0 - 1.0;
    let pa = vec2<f32>(p.x * u.aspect, p.y);
    let r = length(pa);
    // Low-health vignette: red glow at the edges, stronger as vig rises.
    let vig = smoothstep(0.35, 1.15, r) * u.vig;
    // Directional hit glow: a red cone at the edge pointing at the attacker.
    var dirg = 0.0;
    if (u.hit > 0.001 && length(p) > 0.001) {
        let pd = p / length(p);
        let d = dot(pd, vec2<f32>(u.dirx, u.diry));
        dirg = pow(max(d, 0.0), 3.0) * smoothstep(0.15, 1.1, r) * u.hit;
    }
    let dmg_a = clamp(vig + dirg, 0.0, 1.0);
    // Overclock: gently DARKEN the surroundings (a bit more at the edges) so glowing
    // enemies pop - a Reyna/Empress-style highlight rather than a full screen tint.
    let oc_a = clamp(u.oc * (0.22 + 0.12 * smoothstep(0.2, 1.25, r)), 0.0, 1.0);
    let tot = dmg_a + oc_a;
    if (tot < 0.001) { return vec4<f32>(0.0, 0.0, 0.0, 0.0); }
    // red damage tint + near-black overclock dim, blended by weight.
    let col = (vec3<f32>(0.92, 0.06, 0.06) * dmg_a + vec3<f32>(0.02, 0.02, 0.05) * oc_a) / tot;
    return vec4<f32>(col, clamp(tot, 0.0, 1.0));
}
"#;

// Fullscreen blur of the rendered scene. Samples a 24-tap golden-angle spiral disc
// (linear filtering) at a uniform-driven pixel radius. At radius 0 it is a plain copy,
// so the scene looks identical when the blur is off. Used for the paused/menu backdrop.
const BLUR_WGSL: &str = r#"
struct BL { radius: f32, texx: f32, texy: f32, pad: f32 };
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> u: BL;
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
@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    if (u.radius < 0.25) { return textureSampleLevel(tex, samp, in.uv, 0.0); }
    var acc = vec3<f32>(0.0);
    let texel = vec2<f32>(u.texx, u.texy);
    for (var k: i32 = 0; k < 24; k = k + 1) {
        let fk = f32(k);
        let ang = fk * 2.39996323;                       // golden angle -> even spread
        let rad = sqrt((fk + 0.5) / 24.0) * u.radius;    // even disc coverage
        let off = vec2<f32>(cos(ang), sin(ang)) * rad * texel;
        acc = acc + textureSampleLevel(tex, samp, in.uv + off, 0.0).rgb;
    }
    return vec4<f32>(acc / 24.0, 1.0);
}
"#;

/// The offscreen scene target plus the three fullscreen passes that turn it into
/// a presented frame.
///
/// It OWNS the intermediate target rather than being handed one, so the bind
/// group that samples it is rebuilt only when the size changes - not once per
/// frame - and so a caller cannot render the scene somewhere the blur pass will
/// not read.
pub struct PostFx {
    format: wgpu::TextureFormat,
    scene_tex: wgpu::Texture,
    scene_view: wgpu::TextureView,
    w: u32,
    h: u32,
    blur_pipeline: wgpu::RenderPipeline,
    blur_bind: wgpu::BindGroup,
    blur_sampler: wgpu::Sampler,
    blur_buf: wgpu::Buffer,
    sl_pipeline: wgpu::RenderPipeline,
    sl_bind: wgpu::BindGroup,
    sl_buf: wgpu::Buffer,
    dmg_pipeline: wgpu::RenderPipeline,
    dmg_bind: wgpu::BindGroup,
    dmg_buf: wgpu::Buffer,
}

fn scene_target(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    w: u32,
    h: u32,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("postfx-scene"),
        size: wgpu::Extent3d {
            width: w.max(1),
            height: h.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

/// A fullscreen triangle pipeline over one uniform buffer.
fn overlay_pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    label: &str,
    wgsl: &str,
) -> (wgpu::RenderPipeline, wgpu::BindGroupLayout) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&pl),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: "vs",
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: "fs",
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });
    (pipeline, layout)
}

fn uniform_buf(device: &wgpu::Device, label: &str, bytes: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn uniform_bind(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buf.as_entire_binding(),
        }],
    })
}

impl PostFx {
    /// Build the passes for one target colour format.
    ///
    /// The format is part of a render pipeline, so a scene presented to a
    /// BGRA surface and one captured to an RGBA readback buffer need one of
    /// these each. The scene owns them in a small table keyed on the format,
    /// which is how the same shaders serve both without either path having its
    /// own copy.
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat, w: u32, h: u32) -> PostFx {
        let (w, h) = (w.max(1), h.max(1));
        let scene_tex = scene_target(device, format, w, h);
        let scene_view = scene_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let blur_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("postfx-blur"),
            source: wgpu::ShaderSource::Wgsl(BLUR_WGSL.into()),
        });
        let blur_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("postfx-blur"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let blur_buf = uniform_buf(device, "postfx-blur", 16);
        let blur_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("postfx-blur"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let blur_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("postfx-blur"),
            bind_group_layouts: &[&blur_layout],
            push_constant_ranges: &[],
        });
        let blur_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("postfx-blur"),
            layout: Some(&blur_pl),
            vertex: wgpu::VertexState {
                module: &blur_module,
                entry_point: "vs",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &blur_module,
                entry_point: "fs",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let blur_bind =
            blur_bind_group(device, &blur_layout, &scene_view, &blur_sampler, &blur_buf);

        let (sl_pipeline, sl_layout) =
            overlay_pipeline(device, format, "postfx-speedlines", SPEEDLINES_WGSL);
        let sl_buf = uniform_buf(device, "postfx-speedlines", 16);
        let sl_bind = uniform_bind(device, "postfx-speedlines", &sl_layout, &sl_buf);

        let (dmg_pipeline, dmg_layout) =
            overlay_pipeline(device, format, "postfx-damage", DAMAGE_WGSL);
        let dmg_buf = uniform_buf(device, "postfx-damage", 32);
        let dmg_bind = uniform_bind(device, "postfx-damage", &dmg_layout, &dmg_buf);

        PostFx {
            format,
            scene_tex,
            scene_view,
            w,
            h,
            blur_pipeline,
            blur_bind,
            blur_sampler,
            blur_buf,
            sl_pipeline,
            sl_bind,
            sl_buf,
            dmg_pipeline,
            dmg_bind,
            dmg_buf,
        }
    }

    /// The colour format these passes were built for.
    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    /// The view the scene must be rendered INTO for this frame, resizing the
    /// intermediate target first if the frame size changed.
    pub fn target(&mut self, device: &wgpu::Device, w: u32, h: u32) -> &wgpu::TextureView {
        let (w, h) = (w.max(1), h.max(1));
        if w != self.w || h != self.h {
            self.scene_tex = scene_target(device, self.format, w, h);
            self.scene_view = self
                .scene_tex
                .create_view(&wgpu::TextureViewDescriptor::default());
            self.blur_bind = blur_bind_group(
                device,
                &self.blur_pipeline.get_bind_group_layout(0),
                &self.scene_view,
                &self.blur_sampler,
                &self.blur_buf,
            );
            self.w = w;
            self.h = h;
        }
        &self.scene_view
    }

    /// Composite whatever was rendered into [`PostFx::target`] onto `dst`.
    ///
    /// Always runs the blur pass, because that pass is also the BLIT: at radius
    /// 0 it is an exact copy, so `dst` receives the scene whether or not
    /// anything is being blurred. The two overlay passes are skipped when their
    /// own parameters are off, which is what they already did.
    pub fn apply(
        &self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        dst: &wgpu::TextureView,
        p: &PostFxParams,
    ) {
        let (w, h) = (self.w, self.h);
        let aspect = w as f32 / h.max(1) as f32;

        let mut blu = [0u8; 16];
        blu[0..4].copy_from_slice(&p.blur.to_ne_bytes());
        blu[4..8].copy_from_slice(&(1.0f32 / w as f32).to_ne_bytes());
        blu[8..12].copy_from_slice(&(1.0f32 / h as f32).to_ne_bytes());
        queue.write_buffer(&self.blur_buf, 0, &blu);

        let mut slu = [0u8; 16];
        slu[0..4].copy_from_slice(&p.wind.to_ne_bytes());
        slu[4..8].copy_from_slice(&p.time.to_ne_bytes());
        slu[8..12].copy_from_slice(&aspect.to_ne_bytes());
        queue.write_buffer(&self.sl_buf, 0, &slu);

        let mut dmu = [0u8; 32];
        dmu[0..4].copy_from_slice(&p.vignette.to_ne_bytes());
        dmu[4..8].copy_from_slice(&p.hit.to_ne_bytes());
        dmu[8..12].copy_from_slice(&p.hit_dx.to_ne_bytes());
        dmu[12..16].copy_from_slice(&p.hit_dy.to_ne_bytes());
        dmu[16..20].copy_from_slice(&aspect.to_ne_bytes());
        dmu[20..24].copy_from_slice(&p.overclock.to_ne_bytes());
        queue.write_buffer(&self.dmg_buf, 0, &dmu);

        pass(
            enc,
            "postfx-blur",
            dst,
            true,
            &self.blur_pipeline,
            &self.blur_bind,
        );
        if p.wind > 0.001 {
            pass(
                enc,
                "postfx-speedlines",
                dst,
                false,
                &self.sl_pipeline,
                &self.sl_bind,
            );
        }
        if p.vignette > 0.001 || p.hit > 0.001 || p.overclock > 0.001 {
            pass(
                enc,
                "postfx-damage",
                dst,
                false,
                &self.dmg_pipeline,
                &self.dmg_bind,
            );
        }
    }
}

fn blur_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("postfx-blur"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: buf.as_entire_binding(),
            },
        ],
    })
}

/// One fullscreen-triangle pass. `clear` distinguishes the pass that WRITES the
/// target from the ones that blend onto it.
fn pass(
    enc: &mut wgpu::CommandEncoder,
    label: &str,
    dst: &wgpu::TextureView,
    clear: bool,
    pipeline: &wgpu::RenderPipeline,
    bind: &wgpu::BindGroup,
) {
    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: dst,
            resolve_target: None,
            ops: wgpu::Operations {
                load: if clear {
                    wgpu::LoadOp::Clear(wgpu::Color::BLACK)
                } else {
                    wgpu::LoadOp::Load
                },
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
    });
    rp.set_pipeline(pipeline);
    rp.set_bind_group(0, bind, &[]);
    rp.draw(0..3, 0..1);
}
