//! The HDR resolve: the one pass every 3D frame ends with.
//!
//! # Why this exists
//!
//! The scene used to be rendered straight into the swapchain, and the swapchain
//! is deliberately a NON-sRGB format (`aurora-window` picks the first
//! `!is_srgb()` candidate, because the 2D blit path hands it bytes that are
//! already encoded and must pass through untouched). Base-colour and emissive
//! textures, meanwhile, are uploaded as `Rgba8UnormSrgb`, so sampling them
//! DECODES to linear, and every light in `shade()` is summed in linear.
//!
//! Nothing encoded it back. Linear values were handed to the display as though
//! they were sRGB, which darkens the whole image and crushes the shadows - the
//! single largest reason a correctly-lit scene looked wrong. Inputs were
//! linearised and the output never was.
//!
//! Fixing it by flipping the swapchain to an sRGB format would have broken the
//! 2D path, which depends on pass-through. So the encode happens HERE, in a
//! shader, where it is explicit and correct whatever the surface format turns
//! out to be - and the pass tests `color_format.is_srgb()` so a platform that
//! only offers sRGB surfaces does not get encoded twice.
//!
//! # Why it also owns exposure, tonemapping and bloom
//!
//! Because they are the same pass and the same problem. The scene is HDR: a sun
//! disk is `pow(sun, 600.0) * 3.0`, an emissive material is unbounded. Written
//! straight to an 8-bit target, everything above 1.0 clips flat to white, so
//! bright things could only ever be white blobs. A tonemap is what maps that
//! range onto a display, and bloom is what makes an emissive surface read as
//! GLOWING rather than merely bright - neither is possible without keeping the
//! scene in float first.
//!
//! So: the scene renders into an `Rgba16Float` target, bloom is gathered from
//! it, and this pass composites bloom, applies exposure, tonemaps, and encodes.
//! Everything downstream - `postfx`, the HUD - still composites onto a finished
//! LDR image exactly as it did before, so `render()`'s signature is unchanged
//! and no caller had to learn anything.

/// The scene's render target format. Float, because a tonemap cannot recover
/// range that was already clipped to 1.0 on the way in.
pub(crate) const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Bloom mip levels. Five at 1080p reaches a ~1/32 scale bottom level, which is
/// what makes a large soft halo possible; fewer and the glow stays a tight ring
/// around the source.
const BLOOM_LEVELS: usize = 5;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PostU {
    /// x: bright-pass threshold, y: soft knee, z/w: source texel size.
    params: [f32; 4],
    /// x: exposure, y: bloom strength, z: 1 when this pass must sRGB-encode.
    params2: [f32; 4],
}

struct Level {
    view: wgpu::TextureView,
    w: u32,
    h: u32,
}

pub(crate) struct Resolve {
    hdr: wgpu::TextureView,
    levels: Vec<Level>,
    /// One per downsample step: `[0]` reads the HDR scene, `[i]` reads `levels[i-1]`.
    down_bg: Vec<wgpu::BindGroup>,
    /// One per upsample step `i`: reads `levels[i + 1]`, blends into `levels[i]`.
    up_bg: Vec<wgpu::BindGroup>,
    resolve_bg: wgpu::BindGroup,
    down_buf: Vec<wgpu::Buffer>,
    up_buf: Vec<wgpu::Buffer>,
    resolve_buf: wgpu::Buffer,
    io_layout: wgpu::BindGroupLayout,
    resolve_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    down_pipeline: wgpu::RenderPipeline,
    up_pipeline: wgpu::RenderPipeline,
    resolve_pipeline: wgpu::RenderPipeline,
    encode_srgb: f32,
    size: (u32, u32),
    pub exposure: f32,
    pub bloom: f32,
    pub threshold: f32,
    pub knee: f32,
}

impl Resolve {
    pub fn new(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        w: u32,
        h: u32,
    ) -> Resolve {
        let io_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("resolve-io"),
            entries: &[tex_entry(0), samp_entry(1), uni_entry(2)],
        });
        let resolve_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("resolve-final"),
            entries: &[tex_entry(0), samp_entry(1), uni_entry(2), tex_entry(3)],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("resolve"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("resolve"),
            source: wgpu::ShaderSource::Wgsl(WGSL.into()),
        });

        let mk = |label: &str,
                  layout: &wgpu::BindGroupLayout,
                  entry: &str,
                  format: wgpu::TextureFormat,
                  blend: Option<wgpu::BlendState>| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[layout],
                push_constant_ranges: &[],
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: "vs",
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: entry,
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };

        // The upsample blends ADDITIVELY into the level above: each mip
        // contributes its own scale of glow, which is what makes the halo fall
        // off smoothly instead of in visible rings.
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::REPLACE,
        };

        let down_pipeline = mk("bloom-down", &io_layout, "fs_down", HDR_FORMAT, None);
        let up_pipeline = mk("bloom-up", &io_layout, "fs_up", HDR_FORMAT, Some(additive));
        let resolve_pipeline = mk("resolve", &resolve_layout, "fs_resolve", color_format, None);

        // A surface that is ALREADY sRGB encodes on write, so encoding here too
        // would apply the curve twice and wash the image out. Ask the format.
        let encode_srgb = if color_format.is_srgb() { 0.0 } else { 1.0 };

        let mut r = Resolve {
            hdr: make_hdr(device, w.max(1), h.max(1)),
            levels: Vec::new(),
            down_bg: Vec::new(),
            up_bg: Vec::new(),
            resolve_bg: dummy_bg(device, &resolve_layout, &sampler, w.max(1), h.max(1)),
            down_buf: Vec::new(),
            up_buf: Vec::new(),
            resolve_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("resolve-u"),
                size: std::mem::size_of::<PostU>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            io_layout,
            resolve_layout,
            sampler,
            down_pipeline,
            up_pipeline,
            resolve_pipeline,
            encode_srgb,
            size: (0, 0),
            exposure: 1.0,
            bloom: 0.04,
            threshold: 1.0,
            knee: 0.6,
        };
        r.rebuild(device, w.max(1), h.max(1));
        r
    }

    /// The view the scene renders into (or resolves into, under MSAA).
    pub fn hdr_view(&self) -> &wgpu::TextureView {
        &self.hdr
    }

    pub fn resize(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        if (w, h) != self.size && w > 0 && h > 0 {
            self.hdr = make_hdr(device, w, h);
            self.rebuild(device, w, h);
        }
    }

    fn rebuild(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        self.size = (w, h);
        self.levels.clear();
        let (mut lw, mut lh) = (w, h);
        for _ in 0..BLOOM_LEVELS {
            lw = (lw / 2).max(1);
            lh = (lh / 2).max(1);
            self.levels.push(Level {
                view: make_hdr(device, lw, lh),
                w: lw,
                h: lh,
            });
        }

        let ubuf = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<PostU>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        self.down_buf = (0..BLOOM_LEVELS).map(|_| ubuf("bloom-down-u")).collect();
        self.up_buf = (0..BLOOM_LEVELS).map(|_| ubuf("bloom-up-u")).collect();

        self.down_bg = (0..BLOOM_LEVELS)
            .map(|i| {
                let src = if i == 0 {
                    &self.hdr
                } else {
                    &self.levels[i - 1].view
                };
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bloom-down"),
                    layout: &self.io_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(src),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.down_buf[i].as_entire_binding(),
                        },
                    ],
                })
            })
            .collect();

        // Upsample step `i` reads the SMALLER level i+1 and blends into level i.
        self.up_bg = (0..BLOOM_LEVELS - 1)
            .map(|i| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bloom-up"),
                    layout: &self.io_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&self.levels[i + 1].view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.up_buf[i].as_entire_binding(),
                        },
                    ],
                })
            })
            .collect();

        self.resolve_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resolve"),
            layout: &self.resolve_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.hdr),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.resolve_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.levels[0].view),
                },
            ],
        });
    }

    /// Gather bloom from the HDR scene, then composite + tonemap + encode into
    /// `out`.
    pub fn run(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        out: &wgpu::TextureView,
    ) {
        let (sw, sh) = self.size;

        // A project that does not want bloom does not pay for it. Ten
        // fullscreen passes to build a chain that is then multiplied by zero is
        // the kind of cost that never shows up as a bug, only as a frame budget
        // nobody can account for.
        let want_bloom = self.bloom > 0.0;

        // Downsample. Only the FIRST step thresholds: applying the bright-pass
        // at every level would keep re-cutting the already-dimmed mips and the
        // glow would vanish two levels down.
        for i in 0..if want_bloom { BLOOM_LEVELS } else { 0 } {
            let (srcw, srch) = if i == 0 {
                (sw, sh)
            } else {
                (self.levels[i - 1].w, self.levels[i - 1].h)
            };
            let u = PostU {
                params: [
                    if i == 0 { self.threshold } else { 0.0 },
                    if i == 0 { self.knee.max(1e-4) } else { 0.0 },
                    1.0 / srcw as f32,
                    1.0 / srch as f32,
                ],
                params2: [self.exposure, self.bloom, self.encode_srgb, 0.0],
            };
            queue.write_buffer(&self.down_buf[i], 0, bytemuck::bytes_of(&u));
            self.blit(
                encoder,
                "bloom-down",
                &self.down_pipeline,
                &self.down_bg[i],
                &self.levels[i].view,
                false,
            );
        }

        // Upsample back up the chain, adding each level into the one above it.
        for i in (0..if want_bloom { BLOOM_LEVELS - 1 } else { 0 }).rev() {
            let u = PostU {
                params: [
                    0.0,
                    0.0,
                    1.0 / self.levels[i + 1].w as f32,
                    1.0 / self.levels[i + 1].h as f32,
                ],
                params2: [self.exposure, self.bloom, self.encode_srgb, 0.0],
            };
            queue.write_buffer(&self.up_buf[i], 0, bytemuck::bytes_of(&u));
            self.blit(
                encoder,
                "bloom-up",
                &self.up_pipeline,
                &self.up_bg[i],
                &self.levels[i].view,
                true,
            );
        }

        let u = PostU {
            params: [self.threshold, self.knee, 1.0 / sw as f32, 1.0 / sh as f32],
            params2: [self.exposure, self.bloom, self.encode_srgb, 0.0],
        };
        queue.write_buffer(&self.resolve_buf, 0, bytemuck::bytes_of(&u));
        self.blit(
            encoder,
            "resolve",
            &self.resolve_pipeline,
            &self.resolve_bg,
            out,
            false,
        );
    }

    fn blit(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        label: &str,
        pipeline: &wgpu::RenderPipeline,
        bg: &wgpu::BindGroup,
        target: &wgpu::TextureView,
        keep: bool,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu::Operations {
                    // An additive pass must LOAD what it is adding to; a
                    // replacing one clears, so a stale mip cannot leak through.
                    load: if keep {
                        wgpu::LoadOp::Load
                    } else {
                        wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                    },
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

fn make_hdr(device: &wgpu::Device, w: u32, h: u32) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("hdr"),
        size: wgpu::Extent3d {
            width: w.max(1),
            height: h.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

/// A placeholder bind group so the struct can be built before `rebuild` runs.
/// Replaced immediately; never rendered with.
fn dummy_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    w: u32,
    h: u32,
) -> wgpu::BindGroup {
    let a = make_hdr(device, w, h);
    let b = make_hdr(device, w, h);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("resolve-dummy"),
        size: std::mem::size_of::<PostU>() as u64,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("resolve-dummy"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&a),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&b),
            },
        ],
    })
}

fn tex_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn samp_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn uni_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

const WGSL: &str = r#"
struct PostU { params: vec4<f32>, params2: vec4<f32> };
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> u: PostU;

struct VOut { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32> };

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
    var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    var o: VOut;
    o.clip = vec4<f32>(p[i], 0.0, 1.0);
    o.uv = vec2<f32>(p[i].x * 0.5 + 0.5, 1.0 - (p[i].y * 0.5 + 0.5));
    return o;
}

// Soft-knee bright pass. A hard cutoff makes bloom pop on and off as a pixel
// crosses the threshold, which reads as flicker on any moving highlight; the
// knee ramps the contribution in over a range instead.
//
// With threshold = 0 and knee = 0 this is the identity, which is what the
// levels below the first want - they are downsampling an already-thresholded
// image and must not cut it again.
fn prefilter(c: vec3<f32>, threshold: f32, knee: f32) -> vec3<f32> {
    let br = max(c.r, max(c.g, c.b));
    var soft = br - threshold + knee;
    soft = clamp(soft, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee + 1e-4);
    let contrib = max(soft, br - threshold) / max(br, 1e-4);
    return c * max(contrib, 0.0);
}

// The 13-tap downsample from Jimenez's "Next Generation Post Processing in Call
// of Duty: Advanced Warfare". A plain box filter aliases badly on small bright
// features, which is exactly what bloom is made of, and the aliasing shows up as
// the glow crawling when the camera moves.
fn dsample(uv: vec2<f32>, t: vec2<f32>) -> vec3<f32> {
    let a = textureSample(src, samp, uv + vec2<f32>(-2.0 * t.x,  2.0 * t.y)).rgb;
    let b = textureSample(src, samp, uv + vec2<f32>( 0.0,        2.0 * t.y)).rgb;
    let c = textureSample(src, samp, uv + vec2<f32>( 2.0 * t.x,  2.0 * t.y)).rgb;
    let d = textureSample(src, samp, uv + vec2<f32>(-2.0 * t.x,  0.0)).rgb;
    let e = textureSample(src, samp, uv).rgb;
    let f = textureSample(src, samp, uv + vec2<f32>( 2.0 * t.x,  0.0)).rgb;
    let gg = textureSample(src, samp, uv + vec2<f32>(-2.0 * t.x, -2.0 * t.y)).rgb;
    let h = textureSample(src, samp, uv + vec2<f32>( 0.0,       -2.0 * t.y)).rgb;
    let i = textureSample(src, samp, uv + vec2<f32>( 2.0 * t.x, -2.0 * t.y)).rgb;
    let j = textureSample(src, samp, uv + vec2<f32>(-t.x,  t.y)).rgb;
    let k = textureSample(src, samp, uv + vec2<f32>( t.x,  t.y)).rgb;
    let l = textureSample(src, samp, uv + vec2<f32>(-t.x, -t.y)).rgb;
    let m = textureSample(src, samp, uv + vec2<f32>( t.x, -t.y)).rgb;
    var r = (j + k + l + m) * 0.5;
    r = r + (a + b + d + e) * 0.125;
    r = r + (b + c + e + f) * 0.125;
    r = r + (d + e + gg + h) * 0.125;
    r = r + (e + f + h + i) * 0.125;
    return r * 0.25;
}

// 3x3 tent on the way back up: the filter that turns the mip pyramid into a
// smooth falloff rather than a stack of visibly different blur radii.
fn usample(uv: vec2<f32>, t: vec2<f32>) -> vec3<f32> {
    let a = textureSample(src, samp, uv + vec2<f32>(-t.x,  t.y)).rgb;
    let b = textureSample(src, samp, uv + vec2<f32>( 0.0,  t.y)).rgb;
    let c = textureSample(src, samp, uv + vec2<f32>( t.x,  t.y)).rgb;
    let d = textureSample(src, samp, uv + vec2<f32>(-t.x,  0.0)).rgb;
    let e = textureSample(src, samp, uv).rgb;
    let f = textureSample(src, samp, uv + vec2<f32>( t.x,  0.0)).rgb;
    let gg = textureSample(src, samp, uv + vec2<f32>(-t.x, -t.y)).rgb;
    let h = textureSample(src, samp, uv + vec2<f32>( 0.0, -t.y)).rgb;
    let i = textureSample(src, samp, uv + vec2<f32>( t.x, -t.y)).rgb;
    return (e * 4.0 + (b + d + f + h) * 2.0 + (a + c + gg + i)) * (1.0 / 16.0);
}

@fragment
fn fs_down(in: VOut) -> @location(0) vec4<f32> {
    let c = dsample(in.uv, u.params.zw);
    return vec4<f32>(prefilter(c, u.params.x, u.params.y), 1.0);
}

@fragment
fn fs_up(in: VOut) -> @location(0) vec4<f32> {
    return vec4<f32>(usample(in.uv, u.params.zw), 1.0);
}

// ACES filmic, Narkowicz's fit. Chosen over Reinhard because it keeps saturation
// in the highlights instead of washing every bright colour toward white, which
// is what makes a bright emissive read as a COLOURED light rather than a grey one.
fn aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// The piecewise sRGB transfer function, not a bare pow(1/2.2). The toe matters:
// a plain power curve lifts the darkest values wrongly and that is exactly the
// range shadow detail lives in.
fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

@group(0) @binding(3) var bloom_tex: texture_2d<f32>;

@fragment
fn fs_resolve(in: VOut) -> @location(0) vec4<f32> {
    let scene = textureSample(src, samp, in.uv);
    var c = scene.rgb;
    // Guarded, not multiplied by zero: with bloom off the chain is not rendered
    // at all, so this must not sample it.
    if (u.params2.y > 0.0) {
        c = c + textureSample(bloom_tex, samp, in.uv).rgb * u.params2.y;
    }
    c = c * u.params2.x;
    c = aces(c);
    if (u.params2.z > 0.5) { c = linear_to_srgb(c); }
    // Alpha passes THROUGH: an offscreen capture with a transparent clear needs
    // it, and the tonemap has no opinion about coverage.
    return vec4<f32>(c, scene.a);
}
"#;
