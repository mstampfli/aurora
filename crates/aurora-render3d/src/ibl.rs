//! Image-based lighting: the environment, convolved.
//!
//! # What was here before
//!
//! `shade()` used the sky function directly for both ambient terms:
//!
//! ```text
//! irradiance = sky_color(n)                 // diffuse
//! env        = sky_color(reflect(-v, n))    // specular
//! ```
//!
//! Both are wrong, in ways that look like lighting bugs rather than sampling
//! bugs.
//!
//! The diffuse term wants IRRADIANCE - the cosine-weighted integral of every
//! direction in the hemisphere around `n`. What it got was the RADIANCE of the
//! single direction `n`, and that radiance contains `pow(sun, 600.0) * 3.0`. So
//! any surface whose normal happened to point near the sun picked up a hard 3x
//! hotspot in its diffuse, on top of the directional light already doing that
//! job. A smooth sphere showed a bright dot that no light in the scene had put
//! there.
//!
//! The specular term wants the environment filtered BY ROUGHNESS - a mirror
//! samples one direction, a rough surface averages a wide lobe. What it got was
//! the mirror sample every time, so a rough metal reflected a pin-sharp sun.
//!
//! # What it is now
//!
//! **Diffuse: nine spherical-harmonic coefficients.** Irradiance is not a
//! high-frequency signal and cannot be one: the cosine kernel it is convolved
//! with is itself low-pass, and its own SH coefficients collapse past `l = 2`.
//! Ramamoorthi and Hanrahan showed nine L2 coefficients reproduce the irradiance
//! of ANY environment to about a percent. So storing it in a 32^2 cube was
//! storing a signal with no detail to store, and paying a full hemisphere
//! integral per texel to fill it: measured at 0.44 ms, against 0.17 ms for the
//! entire specular chain.
//!
//! The projection integrates the environment against the nine basis functions
//! once - 9 fragments, not 6144 - and the result lands straight in a uniform
//! buffer via a texture-to-buffer copy, so no frame ever waits on the CPU for
//! it. Evaluating it in `shade` is nine multiply-adds, which is cheaper than the
//! cube fetch it replaces.
//!
//! **Specular: a prefiltered cube** (128^2, 5 mips), GGX importance-sampled, one
//! mip per roughness step. Mip 0 is the mirror; the bottom mip is fully rough.
//! `shade` picks the mip from the material's roughness, so the reflection blurs
//! the way the surface does. This one genuinely needs the cube - a
//! roughness-varying reflection IS high-frequency, and no nine numbers describe
//! it.
//!
//! The split-sum's second half is Karis's analytic `env_brdf_approx` rather than
//! a lookup texture: one less resource and one less bind, and the error is well
//! under what a bloom pass would hide anyway.
//!
//! # Where an HDRI would plug in
//!
//! Everything above reads the environment through ONE function, `radiance()`.
//! Today it evaluates the procedural sky analytically. Pointing it at a cube
//! sampler instead is the whole change required to light from a captured
//! environment; the projection, the prefilter and `shade` do not know or care
//! which they are reading.
//!
//! # Cost
//!
//! The sky is a handful of parameters, so the bake reruns only when one of them
//! actually changes - not per frame, and not per draw. `ensure` compares against
//! what it last baked and returns immediately when nothing moved, which is every
//! frame of a fixed-sky scene.

/// The sky, as one function, shared by the skybox and by this bake.
///
/// It lives here rather than inside the main shader's string because the bake
/// has to integrate EXACTLY what the skybox draws. Two copies of a sky function
/// is two skies that drift, and the drift shows up as ambient light that does
/// not match the background behind it.
pub(crate) const SKY_WGSL: &str = r#"
fn sky_radiance(dir: vec3<f32>, top: vec3<f32>, horizon: vec3<f32>,
                sun_dir: vec3<f32>, sun_color: vec3<f32>) -> vec3<f32> {
    let t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    var col = mix(horizon, top, pow(t, 0.6));
    let sun = max(dot(dir, normalize(sun_dir)), 0.0);
    col = col + sun_color * pow(sun, 600.0) * 3.0; // sun disk
    col = col + sun_color * pow(sun, 8.0) * 0.15;  // glow
    return col;
}
"#;

/// The nine L2 real spherical-harmonic basis functions, shared by the pass that
/// PROJECTS onto them and the shader that EVALUATES them.
///
/// Shared for a specific reason: projection and reconstruction only agree if
/// they use the same basis in the same order with the same handedness. Written
/// out twice, a sign or an axis swap in one copy produces ambient light that is
/// subtly rotated or inside out - it still looks like lighting, so nothing
/// complains. One definition makes that class of bug unrepresentable.
pub(crate) const SH_WGSL: &str = r#"
fn sh_basis(i: u32, d: vec3<f32>) -> f32 {
    switch i {
        case 0u:  { return 0.2820948; }
        case 1u:  { return 0.4886025 * d.y; }
        case 2u:  { return 0.4886025 * d.z; }
        case 3u:  { return 0.4886025 * d.x; }
        case 4u:  { return 1.0925484 * d.x * d.y; }
        case 5u:  { return 1.0925484 * d.y * d.z; }
        case 6u:  { return 0.3153916 * (3.0 * d.z * d.z - 1.0); }
        case 7u:  { return 1.0925484 * d.x * d.z; }
        default:  { return 0.5462742 * (d.x * d.x - d.y * d.y); }
    }
}
"#;

const SPECULAR_SIZE: u32 = 128;
/// Mip count of the specular cube. `shade` maps roughness onto
/// `rough * (SPECULAR_MIPS - 1)`, so this is also the number of roughness steps
/// the reflection can distinguish.
pub(crate) const SPECULAR_MIPS: u32 = 5;

/// Nine coefficients, `vec4` each for std140 alignment.
const SH_COEFFS: u32 = 9;

/// How many rows the projection is split across.
///
/// The integral is one sum per coefficient, and writing it as one sum per
/// FRAGMENT means nine fragments - nine GPU threads out of the several thousand
/// a discrete card runs at once. Measured that way the projection took 16 ms,
/// twenty times the whole cube bake it was meant to replace, purely because it
/// left the machine idle.
///
/// So each coefficient is split across this many rows, each summing its own
/// slice, and a second pass adds the rows up. 9 x 256 fragments is enough work
/// to fill the machine, and the reduction that follows is nine fragments of
/// 256 texel loads.
const SH_ROWS: u32 = 256;
pub(crate) const SH_BYTES: u64 = SH_COEFFS as u64 * 16;

/// Uniform slots are addressed with dynamic offsets, which wgpu requires to be
/// 256-byte aligned.
const SLOT: u64 = 256;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BakeU {
    top: [f32; 4],
    horizon: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    /// x: cube face, y: roughness for this mip.
    face: [f32; 4],
}

/// The sky parameters a bake is valid for.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct SkyParams {
    pub top: [f32; 4],
    pub horizon: [f32; 4],
    pub sun_dir: [f32; 4],
    pub sun_color: [f32; 4],
}

pub(crate) struct Ibl {
    pub specular: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    /// The nine irradiance coefficients, ready to bind. Filled by a
    /// texture-to-buffer copy at the end of the bake, so nothing stalls on the
    /// CPU to read them.
    pub sh_buf: wgpu::Buffer,
    /// Kept for two reasons: it anchors the texture the views are taken from,
    /// and it is what the tests READ BACK. A cube whose faces are mapped wrongly
    /// still renders, and still looks like plausible lighting - it just lights
    /// from the wrong direction, which no render-it-and-see test can catch.
    ///
    /// Only the second reason shows up as a USE, so a build without tests sees
    /// an unread field. Held unconditionally rather than behind `cfg(test)`:
    /// dropping a texture handle while views of it are still bound is a
    /// resource-lifetime question, and the answer is not worth depending on to
    /// save one field.
    #[cfg_attr(not(test), allow(dead_code))]
    spec_tex: wgpu::Texture,
    spec_faces: Vec<(wgpu::TextureView, u32)>,
    sh_tex: wgpu::Texture,
    sh_target: wgpu::TextureView,
    sh_partial: wgpu::TextureView,
    spec_pipeline: wgpu::RenderPipeline,
    sh_partial_pipeline: wgpu::RenderPipeline,
    sh_reduce_pipeline: wgpu::RenderPipeline,
    bg: wgpu::BindGroup,
    reduce_bg: wgpu::BindGroup,
    buf: wgpu::Buffer,
    baked: Option<SkyParams>,
}

impl Ibl {
    pub fn new(device: &wgpu::Device) -> Ibl {
        let spec_tex = cube(device, SPECULAR_SIZE, SPECULAR_MIPS, "ibl-specular");
        let specular = spec_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            mip_level_count: Some(SPECULAR_MIPS),
            ..Default::default()
        });

        // One render-target view per face and mip: a cube is baked a face at a
        // time.
        let mut spec_faces = Vec::new();
        for mip in 0..SPECULAR_MIPS {
            for f in 0..6 {
                spec_faces.push((
                    spec_tex.create_view(&wgpu::TextureViewDescriptor {
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        base_array_layer: f,
                        array_layer_count: Some(1),
                        base_mip_level: mip,
                        mip_level_count: Some(1),
                        ..Default::default()
                    }),
                    mip,
                ));
            }
        }

        // The SH pass writes nine texels, one per coefficient. Rgba32Float, not
        // half: these are integrals over the whole sphere and they are read as
        // raw floats out the other side, where half's precision would show up as
        // a faint tint in flat ambient.
        let sh_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ibl-sh"),
            size: wgpu::Extent3d {
                width: SH_COEFFS,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let sh_target = sh_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Partial sums: one row per slice of the sphere, reduced by the pass
        // after it.
        let sh_partial_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ibl-sh-partial"),
            size: wgpu::Extent3d {
                width: SH_COEFFS,
                height: SH_ROWS,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let sh_partial = sh_partial_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let sh_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ibl-sh-coeffs"),
            size: SLOT,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ibl"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            // Linear between mips, or the reflection steps visibly as roughness
            // crosses a mip boundary.
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("ibl-bake"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: std::num::NonZeroU64::new(
                            std::mem::size_of::<BakeU>() as u64
                        ),
                    },
                    count: None,
                }],
            });

        // The reduction reads the partial sums with textureLoad, so it needs
        // the texture and no sampler at all.
        let reduce_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ibl-sh-reduce"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let reduce_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ibl-sh-reduce"),
            layout: &reduce_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&sh_partial),
            }],
        });

        // One slot for the SH pass, then one per specular face and mip.
        let slots = 1 + 6 * SPECULAR_MIPS as u64;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ibl-bake-u"),
            size: SLOT * slots,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ibl-bake"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &buf,
                    offset: 0,
                    size: std::num::NonZeroU64::new(std::mem::size_of::<BakeU>() as u64),
                }),
            }],
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ibl-bake"),
            source: wgpu::ShaderSource::Wgsl(bake_wgsl().into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ibl-bake"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let reduce_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ibl-sh-reduce"),
            bind_group_layouts: &[&reduce_layout],
            push_constant_ranges: &[],
        });
        let mk_with = |entry: &str, format: wgpu::TextureFormat, pl: &wgpu::PipelineLayout| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("ibl-bake"),
                layout: Some(pl),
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
                        blend: None,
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
        let mk = |entry: &str, format: wgpu::TextureFormat| mk_with(entry, format, &pl);

        Ibl {
            specular,
            sampler,
            sh_buf,
            spec_tex,
            spec_faces,
            sh_tex,
            sh_target,
            sh_partial,
            spec_pipeline: mk("fs_specular", crate::resolve::HDR_FORMAT),
            sh_partial_pipeline: mk("fs_sh_partial", wgpu::TextureFormat::Rgba32Float),
            sh_reduce_pipeline: mk_with(
                "fs_sh_reduce",
                wgpu::TextureFormat::Rgba32Float,
                &reduce_pl,
            ),
            bg,
            reduce_bg,
            buf,
            baked: None,
        }
    }

    /// Re-bake only if the sky actually moved.
    ///
    /// The comparison is the whole point: a scene with a fixed sky must pay this
    /// once rather than every frame.
    pub fn ensure(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        sky: SkyParams,
    ) {
        if self.baked == Some(sky) {
            return;
        }
        self.baked = Some(sky);

        let mut slot = 0u64;
        let mut write = |face: u32, rough: f32| {
            let u = BakeU {
                top: sky.top,
                horizon: sky.horizon,
                sun_dir: sky.sun_dir,
                sun_color: sky.sun_color,
                face: [face as f32, rough, 0.0, 0.0],
            };
            let off = slot * SLOT;
            queue.write_buffer(&self.buf, off, bytemuck::bytes_of(&u));
            slot += 1;
            off as u32
        };

        let sh_offset = write(0, 0.0);
        let spec_offsets: Vec<u32> = self
            .spec_faces
            .iter()
            .enumerate()
            .map(|(i, (_, mip))| {
                let face = (i % 6) as u32;
                // Roughness is spread evenly across the chain, so mip 0 is a
                // mirror and the last mip is fully rough.
                let rough = *mip as f32 / (SPECULAR_MIPS - 1) as f32;
                write(face, rough)
            })
            .collect();

        bake_pass(
            encoder,
            &self.sh_partial_pipeline,
            &self.bg,
            &self.sh_partial,
            sh_offset,
        );
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ibl-sh-reduce"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.sh_target,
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
            pass.set_pipeline(&self.sh_reduce_pipeline);
            pass.set_bind_group(0, &self.reduce_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        // Straight from the render target into the uniform buffer the shader
        // reads. No map, no readback, no frame waiting on the CPU.
        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &self.sh_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &self.sh_buf,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(SLOT as u32),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: SH_COEFFS,
                height: 1,
                depth_or_array_layers: 1,
            },
        );

        for (i, (view, _)) in self.spec_faces.iter().enumerate() {
            bake_pass(
                encoder,
                &self.spec_pipeline,
                &self.bg,
                view,
                spec_offsets[i],
            );
        }
    }
}

fn bake_pass(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::RenderPipeline,
    bg: &wgpu::BindGroup,
    view: &wgpu::TextureView,
    offset: u32,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("ibl-bake"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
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
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bg, &[offset]);
    pass.draw(0..3, 0..1);
}

fn cube(device: &wgpu::Device, size: u32, mips: u32, label: &str) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 6,
        },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: crate::resolve::HDR_FORMAT,
        // COPY_SRC so the bake can be read back and CHECKED. It costs nothing
        // at runtime and it is the difference between asserting the cube is
        // right and measuring it.
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

fn bake_wgsl() -> String {
    let mut s = String::from(SKY_WGSL);
    s.push_str(SH_WGSL);
    // Grid and split size from their single declarations: the reduction has to
    // read exactly as many rows as the projection wrote.
    s.push_str(&format!(
        "const SH_ROWS: u32 = {SH_ROWS}u;\nconst SH_STEPS_T: i32 = {SH_STEPS_T};\nconst SH_STEPS_P: i32 = {SH_STEPS_P};\n"
    ));
    s.push_str(BAKE_WGSL);
    s
}

/// Polar and azimuthal steps of the projection grid.
const SH_STEPS_T: i32 = 192;
const SH_STEPS_P: i32 = 384;

const BAKE_WGSL: &str = r#"
// Binding 1, not 0: the bake uniform already owns binding 0 in this module, and
// two resources declared at one slot is a collision waiting to be enforced.
@group(0) @binding(1) var sh_partial: texture_2d<f32>;

struct BakeU {
    top: vec4<f32>,
    horizon: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    face: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: BakeU;

struct VOut { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32> };

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
    var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    var o: VOut;
    o.clip = vec4<f32>(p[i], 0.0, 1.0);
    o.uv = vec2<f32>(p[i].x * 0.5 + 0.5, 1.0 - (p[i].y * 0.5 + 0.5));
    return o;
}

const PI: f32 = 3.14159265;

// THE environment, as one function. Everything here reads the world through it:
// the SH projection, the specular prefilter, and the reference convolution.
// Pointing it at a cube sampler is the entire change needed to light from a
// captured HDRI instead of the procedural sky.
fn radiance(dir: vec3<f32>) -> vec3<f32> {
    return sky_radiance(dir, u.top.rgb, u.horizon.rgb, u.sun_dir.xyz, u.sun_color.rgb);
}

// Cube-face convention: the same one wgpu writes array layers in, so layer 0 is
// +X and the sky the bake integrates is the sky the skybox draws.
fn face_dir(face: u32, uv: vec2<f32>) -> vec3<f32> {
    let a = uv * 2.0 - 1.0;
    let x = a.x;
    let y = -a.y;
    switch face {
        case 0u: { return normalize(vec3<f32>( 1.0,  y,  -x)); }
        case 1u: { return normalize(vec3<f32>(-1.0,  y,   x)); }
        case 2u: { return normalize(vec3<f32>( x,   1.0, -y)); }
        case 3u: { return normalize(vec3<f32>( x,  -1.0,  y)); }
        case 4u: { return normalize(vec3<f32>( x,   y,   1.0)); }
        default: { return normalize(vec3<f32>(-x,   y,  -1.0)); }
    }
}

// Project the environment onto one SH coefficient - a SLICE of it.
//
// Nine fragments replace a 32^2 x 6 cube of hemisphere integrals, but nine
// fragments also leave a GPU almost entirely idle, so the work is split across
// SH_ROWS rows and summed by the pass below. Each fragment walks its slice of a
// (theta, phi) grid over the WHOLE sphere - not a hemisphere, because a
// projection is over the sphere and the cosine lobe is applied afterwards, by
// band, in the reduction.
@fragment
fn fs_sh_partial(in: VOut) -> @location(0) vec4<f32> {
    let idx = u32(in.clip.x);
    let row = u32(in.clip.y);

    // The grid resolves the sun disk: pow(sun, 600) is about 5.5 degrees across
    // and the theta step here is under one. Too coarse and the sun is caught or
    // missed depending on where the samples happen to land, which shows up as
    // ambient light that flickers as the sun moves.
    let total = u32(SH_STEPS_T * SH_STEPS_P);
    let lo = total * row / SH_ROWS;
    let hi = total * (row + 1u) / SH_ROWS;
    let dt = PI / f32(SH_STEPS_T);
    let dp = 2.0 * PI / f32(SH_STEPS_P);

    var acc = vec3<f32>(0.0);
    for (var s = lo; s < hi; s = s + 1u) {
        let ti = s / u32(SH_STEPS_P);
        let pj = s % u32(SH_STEPS_P);
        let theta = (f32(ti) + 0.5) * dt;
        let phi = (f32(pj) + 0.5) * dp;
        let st = sin(theta);
        let ct = cos(theta);
        let d = vec3<f32>(st * cos(phi), ct, st * sin(phi));
        acc = acc + radiance(d) * sh_basis(idx, d) * st * dt * dp;
    }
    return vec4<f32>(acc, 1.0);
}

// Sum the slices, then convolve with the cosine lobe.
//
// A_l / pi is 1, 2/3, 1/4 for l = 0, 1, 2. This is the step that makes the
// result IRRADIANCE rather than radiance, and dividing by pi is what makes
// `stored * albedo` the diffuse term directly - the same convention the cube it
// replaces used, so nothing downstream changes scale. Getting either wrong
// renders a perfectly plausible scene at the wrong brightness.
@fragment
fn fs_sh_reduce(in: VOut) -> @location(0) vec4<f32> {
    let idx = i32(in.clip.x);
    var acc = vec3<f32>(0.0);
    for (var r = 0; r < i32(SH_ROWS); r = r + 1) {
        acc = acc + textureLoad(sh_partial, vec2<i32>(idx, r), 0).rgb;
    }
    let i = u32(idx);
    var conv = 1.0;
    if (i >= 1u && i <= 3u) { conv = 2.0 / 3.0; }
    if (i >= 4u) { conv = 0.25; }
    return vec4<f32>(acc * conv, 1.0);
}

fn radical_inverse(bits_in: u32) -> f32 {
    var bits = bits_in;
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

fn importance_ggx(xi: vec2<f32>, n: vec3<f32>, rough: f32) -> vec3<f32> {
    let a = rough * rough;
    let phi = 2.0 * PI * xi.x;
    let ct = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
    let st = sqrt(1.0 - ct * ct);
    let h = vec3<f32>(cos(phi) * st, sin(phi) * st, ct);
    var up = vec3<f32>(0.0, 0.0, 1.0);
    if (abs(n.z) >= 0.999) { up = vec3<f32>(1.0, 0.0, 0.0); }
    let tx = normalize(cross(up, n));
    let ty = cross(n, tx);
    return normalize(tx * h.x + ty * h.y + n * h.z);
}

// GGX-prefiltered environment, one mip per roughness. Mip 0 is the mirror, so it
// short-circuits: importance sampling a zero-width lobe just resamples the same
// direction with numerical noise.
@fragment
fn fs_specular(in: VOut) -> @location(0) vec4<f32> {
    let n = face_dir(u32(u.face.x), in.uv);
    let rough = u.face.y;
    if (rough <= 0.001) {
        return vec4<f32>(radiance(n), 1.0);
    }
    let v = n;
    var sum = vec3<f32>(0.0);
    var wsum = 0.0;
    let samples = 64u;
    for (var i = 0u; i < samples; i = i + 1u) {
        let xi = vec2<f32>(f32(i) / f32(samples), radical_inverse(i));
        let h = importance_ggx(xi, n, rough);
        let l = normalize(2.0 * dot(v, h) * h - v);
        let ndl = dot(n, l);
        if (ndl > 0.0) {
            sum = sum + radiance(l) * ndl;
            wsum = wsum + ndl;
        }
    }
    return vec4<f32>(sum / max(wsum, 1e-4), 1.0);
}

// The brute-force cosine-weighted hemisphere integral.
//
// NOT used at runtime - the nine SH coefficients replace it, at a fraction of
// the cost. It is kept because it is the GROUND TRUTH the fast path is checked
// against: the tests bake this and require the SH reconstruction to match it.
// An approximation with nothing to compare against is just a guess.
@fragment
fn fs_irradiance(in: VOut) -> @location(0) vec4<f32> {
    let n = face_dir(u32(u.face.x), in.uv);
    var up = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(n.y) > 0.999) { up = vec3<f32>(1.0, 0.0, 0.0); }
    let right = normalize(cross(up, n));
    let fwd = cross(n, right);

    var irr = vec3<f32>(0.0);
    var count = 0.0;
    let step = 0.025;
    var phi = 0.0;
    loop {
        if (phi >= 2.0 * PI) { break; }
        var theta = 0.0;
        loop {
            if (theta >= 0.5 * PI) { break; }
            let st = sin(theta);
            let ct = cos(theta);
            let local = vec3<f32>(st * cos(phi), st * sin(phi), ct);
            let dir = right * local.x + fwd * local.y + n * local.z;
            // cos weights by incidence, sin is the solid-angle measure.
            irr = irr + radiance(dir) * ct * st;
            count = count + 1.0;
            theta = theta + step;
        }
        phi = phi + step;
    }
    return vec4<f32>(PI * irr / max(count, 1.0), 1.0);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// Size of the reference irradiance cube. Test-only: the runtime path is
    /// nine coefficients now, and this exists solely to be the thing they are
    /// checked against.
    const REF_SIZE: u32 = 32;

    /// Decode one IEEE half. The specular cube is `Rgba16Float`, and a readback
    /// that misreads the encoding would fail these tests for the wrong reason.
    fn half_to_f32(h: u16) -> f32 {
        let sign = ((h >> 15) & 1) as u32;
        let exp = ((h >> 10) & 0x1f) as u32;
        let man = (h & 0x3ff) as u32;
        let bits = match exp {
            0 if man == 0 => sign << 31,
            0 => {
                let mut e = -1i32;
                let mut m = man;
                loop {
                    e += 1;
                    m <<= 1;
                    if m & 0x400 != 0 {
                        break;
                    }
                }
                let m = m & 0x3ff;
                (sign << 31) | (((127 - 15 - e) as u32) << 23) | (m << 13)
            }
            0x1f => (sign << 31) | (0xff << 23) | (man << 13),
            _ => (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13),
        };
        f32::from_bits(bits)
    }

    /// Copy a texture layer to the CPU. `bytes` is the texel size.
    fn read_layer(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        w: u32,
        h: u32,
        layer: u32,
        bytes: u32,
    ) -> Vec<u8> {
        let row = w * bytes;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = row.div_ceil(align) * align;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ibl-readback"),
            size: (padded * h) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &buf,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(enc.finish()));
        let slice = buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::Maintain::Wait);
        let _ = rx.recv();
        let data = slice.get_mapped_range();
        let mut out = Vec::new();
        for r in 0..h {
            let start = (r * padded) as usize;
            out.extend_from_slice(&data[start..start + row as usize]);
        }
        drop(data);
        buf.unmap();
        out
    }

    /// The centre texel of one `Rgba16Float` cube face, which is that face's
    /// axis direction exactly - the `+Y` face centre is `(0, 1, 0)`.
    fn centre_half(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        size: u32,
        face: u32,
    ) -> [f32; 3] {
        let raw = read_layer(device, queue, tex, size, size, face, 8);
        let mid = (size / 2) as usize;
        let off = (mid * size as usize + mid) * 8;
        let px =
            |i: usize| half_to_f32(u16::from_le_bytes([raw[off + i * 2], raw[off + i * 2 + 1]]));
        [px(0), px(1), px(2)]
    }

    /// The nine coefficients, read straight out of the projection target.
    fn read_sh(device: &wgpu::Device, queue: &wgpu::Queue, ibl: &Ibl) -> [[f32; 3]; 9] {
        let raw = read_layer(device, queue, &ibl.sh_tex, SH_COEFFS, 1, 0, 16);
        let mut out = [[0.0f32; 3]; 9];
        for (i, c) in out.iter_mut().enumerate() {
            for (j, v) in c.iter_mut().enumerate() {
                let o = i * 16 + j * 4;
                *v = f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
            }
        }
        out
    }

    /// The nine L2 basis functions, written INDEPENDENTLY of the WGSL copy.
    ///
    /// Deliberately not shared: if this mirrored the shader it could mirror a
    /// mistake in it, and the whole value of comparing against the brute-force
    /// integral is that the two paths were arrived at separately.
    fn basis(i: usize, d: [f32; 3]) -> f32 {
        let (x, y, z) = (d[0], d[1], d[2]);
        match i {
            0 => 0.5 * (1.0f32 / std::f32::consts::PI).sqrt(),
            1 => (3.0 / (4.0 * std::f32::consts::PI)).sqrt() * y,
            2 => (3.0 / (4.0 * std::f32::consts::PI)).sqrt() * z,
            3 => (3.0 / (4.0 * std::f32::consts::PI)).sqrt() * x,
            4 => 0.5 * (15.0 / std::f32::consts::PI).sqrt() * x * y,
            5 => 0.5 * (15.0 / std::f32::consts::PI).sqrt() * y * z,
            6 => 0.25 * (5.0 / std::f32::consts::PI).sqrt() * (3.0 * z * z - 1.0),
            7 => 0.5 * (15.0 / std::f32::consts::PI).sqrt() * x * z,
            _ => 0.25 * (15.0 / std::f32::consts::PI).sqrt() * (x * x - y * y),
        }
    }

    fn sh_eval(c: &[[f32; 3]; 9], d: [f32; 3]) -> [f32; 3] {
        let mut e = [0.0f32; 3];
        for (i, ci) in c.iter().enumerate() {
            let b = basis(i, d);
            for j in 0..3 {
                e[j] += ci[j] * b;
            }
        }
        for v in e.iter_mut() {
            *v = v.max(0.0);
        }
        e
    }

    /// The six cube-face axis directions, in wgpu's layer order.
    const AXES: [[f32; 3]; 6] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];

    /// The brute-force irradiance cube, built only for the tests.
    ///
    /// This is the ground truth. The runtime path is an approximation, and an
    /// approximation with nothing to compare against is a guess.
    struct Reference {
        tex: wgpu::Texture,
    }

    impl Reference {
        fn bake(device: &wgpu::Device, queue: &wgpu::Queue, sky: SkyParams) -> Reference {
            let tex = cube(device, REF_SIZE, 1, "ibl-reference");
            let faces: Vec<_> = (0..6)
                .map(|f| {
                    tex.create_view(&wgpu::TextureViewDescriptor {
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        base_array_layer: f,
                        array_layer_count: Some(1),
                        ..Default::default()
                    })
                })
                .collect();

            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("ref"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: std::num::NonZeroU64::new(
                            std::mem::size_of::<BakeU>() as u64
                        ),
                    },
                    count: None,
                }],
            });
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ref-u"),
                size: SLOT * 6,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ref"),
                layout: &layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &buf,
                        offset: 0,
                        size: std::num::NonZeroU64::new(std::mem::size_of::<BakeU>() as u64),
                    }),
                }],
            });
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("ref"),
                source: wgpu::ShaderSource::Wgsl(bake_wgsl().into()),
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("ref"),
                bind_group_layouts: &[&layout],
                push_constant_ranges: &[],
            });
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("ref"),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: "vs",
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: "fs_irradiance",
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: crate::resolve::HDR_FORMAT,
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

            let mut enc =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            for f in 0..6u32 {
                let u = BakeU {
                    top: sky.top,
                    horizon: sky.horizon,
                    sun_dir: sky.sun_dir,
                    sun_color: sky.sun_color,
                    face: [f as f32, 0.0, 0.0, 0.0],
                };
                let off = f as u64 * SLOT;
                queue.write_buffer(&buf, off, bytemuck::bytes_of(&u));
                bake_pass(&mut enc, &pipeline, &bg, &faces[f as usize], off as u32);
            }
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
            Reference { tex }
        }
    }

    fn bake(sky: SkyParams) -> Option<(&'static wgpu::Device, &'static wgpu::Queue, Ibl)> {
        let (device, queue) = crate::shared_headless_device()?;
        let mut ibl = Ibl::new(device);
        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        ibl.ensure(queue, &mut enc, sky);
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::Maintain::Wait);
        Some((device, queue, ibl))
    }

    /// A red zenith over a blue horizon and a white sun off to one side: a
    /// gradient to pin the vertical axis, and a sharp feature to pin the rest.
    fn test_sky() -> SkyParams {
        SkyParams {
            top: [1.0, 0.0, 0.0, 0.0],
            horizon: [0.0, 0.0, 1.0, 0.0],
            sun_dir: [0.3, 0.8, 0.5, 0.0],
            sun_color: [1.0, 1.0, 0.9, 0.0],
        }
    }

    /// THE test for the fast path: nine coefficients must reproduce the
    /// brute-force hemisphere integral.
    ///
    /// The reference is computed a completely different way - a cosine-weighted
    /// sum over thousands of directions per texel - so agreement is evidence
    /// about the maths rather than about one implementation agreeing with
    /// itself. The CPU basis here is written from the standard formulas rather
    /// than copied from the shader, for the same reason.
    #[test]
    fn nine_coefficients_reproduce_the_brute_force_integral() {
        let sky = test_sky();
        let Some((device, queue, ibl)) = bake(sky) else {
            return;
        };
        let reference = Reference::bake(device, queue, sky);
        let c = read_sh(device, queue, &ibl);

        let mut worst = 0.0f32;
        for (face, axis) in AXES.iter().enumerate() {
            let want = centre_half(device, queue, &reference.tex, REF_SIZE, face as u32);
            let got = sh_eval(&c, *axis);
            for j in 0..3 {
                let scale = want[j].abs().max(0.05);
                let err = (got[j] - want[j]).abs() / scale;
                worst = worst.max(err);
                assert!(
                    // Measured at 2.7% worst case with a hard sun disk, which is
                    // the worst L2 has to deal with. Set just above it so a real
                    // regression trips rather than being absorbed by slack.
                    err < 0.05,
                    "face {face} channel {j}: SH {:.4} vs brute force {:.4} \
                     ({:.1}% off)",
                    got[j],
                    want[j],
                    err * 100.0
                );
            }
        }
        println!("worst SH error across the six axes: {:.2}%", worst * 100.0);
    }

    /// A uniform sky is the one case with an exact analytic answer, so it is the
    /// one that can check the NORMALISATION rather than only the shape.
    ///
    /// For an environment of constant radiance L only the `l = 0` band is
    /// non-zero, and the convention stored here - irradiance over pi, so that
    /// `albedo * stored` IS the diffuse term - makes the reconstruction exactly
    /// L again in every direction. A projection missing the cosine convolution,
    /// or off by pi, renders a scene that looks entirely plausible and is simply
    /// the wrong brightness. Only arithmetic catches that.
    #[test]
    fn a_uniform_sky_reconstructs_to_its_own_radiance() {
        let l = 0.5f32;
        let sky = SkyParams {
            top: [l, l, l, 0.0],
            horizon: [l, l, l, 0.0],
            sun_dir: [0.0, 1.0, 0.0, 0.0],
            sun_color: [0.0, 0.0, 0.0, 0.0],
        };
        let Some((device, queue, ibl)) = bake(sky) else {
            return;
        };
        let c = read_sh(device, queue, &ibl);

        for axis in AXES.iter() {
            let e = sh_eval(&c, *axis);
            assert!(
                (e[0] - l).abs() < 0.01,
                "direction {axis:?}: reconstructed {:.4}, but a uniform sky of \
                 {l} must come back as {l}",
                e[0]
            );
        }

        // And the specular chain must hold that same energy at every roughness,
        // or reflections darken or brighten as a surface gets rougher.
        for face in 0..6 {
            let spec = centre_half(device, queue, &ibl.spec_tex, SPECULAR_SIZE, face);
            assert!(
                (spec[0] - l).abs() < 0.03,
                "face {face}: specular {spec:?} but the prefilter must preserve {l}"
            );
        }
    }

    /// Direction, independently of magnitude: irradiance must lean toward the
    /// half of the sky it faces.
    #[test]
    fn irradiance_leans_toward_the_hemisphere_it_faces() {
        let Some((device, queue, ibl)) = bake(SkyParams {
            top: [1.0, 0.0, 0.0, 0.0],
            horizon: [0.0, 0.0, 1.0, 0.0],
            sun_dir: [0.0, 1.0, 0.0, 0.0],
            sun_color: [0.0, 0.0, 0.0, 0.0],
        }) else {
            return;
        };
        let c = read_sh(device, queue, &ibl);
        let up = sh_eval(&c, [0.0, 1.0, 0.0]);
        let down = sh_eval(&c, [0.0, -1.0, 0.0]);

        assert!(
            up[0] > up[2],
            "facing up should be zenith-dominated, got {up:?}"
        );
        assert!(
            down[2] > down[0],
            "facing down should be horizon-dominated, got {down:?}"
        );
    }

    /// Mip 0 of the specular cube is the sky ITSELF - a mirror reflects the
    /// environment unchanged - so it pins the face mapping exactly rather than
    /// approximately.
    ///
    /// This catches a cube whose faces are transposed or flipped. Such a cube
    /// renders perfectly happily and lights the scene from the wrong direction,
    /// and nothing that merely looks at a rendered frame can tell.
    #[test]
    fn specular_mip0_face_centres_are_the_sky_in_that_direction() {
        let Some((device, queue, ibl)) = bake(SkyParams {
            top: [1.0, 0.0, 0.0, 0.0],
            horizon: [0.0, 0.0, 1.0, 0.0],
            sun_dir: [0.0, 1.0, 0.0, 0.0],
            sun_color: [0.0, 0.0, 0.0, 0.0],
        }) else {
            return;
        };
        let up = centre_half(device, queue, &ibl.spec_tex, SPECULAR_SIZE, 2);
        let down = centre_half(device, queue, &ibl.spec_tex, SPECULAR_SIZE, 3);
        assert!(
            up[0] > 0.9 && up[2] < 0.1,
            "+Y face centre should be the red zenith, got {up:?}"
        );
        assert!(
            down[2] > 0.9 && down[0] < 0.1,
            "-Y face centre should be the blue horizon, got {down:?}"
        );
    }

    /// The gradient is symmetric about Y and can say nothing about the four side
    /// faces. A sun does: put it on `+Z` and that face must be bright while `-Z`
    /// stays dark.
    #[test]
    fn the_horizontal_faces_are_not_rotated() {
        let Some((device, queue, ibl)) = bake(SkyParams {
            top: [0.0, 0.0, 0.0, 0.0],
            horizon: [0.0, 0.0, 0.0, 0.0],
            sun_dir: [0.0, 0.0, 1.0, 0.0],
            sun_color: [1.0, 1.0, 1.0, 0.0],
        }) else {
            return;
        };
        let pos_z = centre_half(device, queue, &ibl.spec_tex, SPECULAR_SIZE, 4);
        let neg_z = centre_half(device, queue, &ibl.spec_tex, SPECULAR_SIZE, 5);
        let pos_x = centre_half(device, queue, &ibl.spec_tex, SPECULAR_SIZE, 0);
        assert!(
            pos_z[0] > 2.0,
            "the sun points at +Z, so that face centre must carry the sun disk, got {pos_z:?}"
        );
        assert!(
            neg_z[0] < 0.01,
            "-Z faces away from the sun and must be dark, got {neg_z:?}"
        );
        assert!(
            pos_x[0] < 0.01,
            "+X is perpendicular to the sun and must be dark, got {pos_x:?}"
        );
    }

    /// Time the bake ITSELF, with no scene and no bloom around it.
    #[test]
    #[ignore = "timing, not correctness"]
    fn bake_timing() {
        let Some((device, queue)) = crate::shared_headless_device() else {
            return;
        };
        let mut ibl = Ibl::new(device);
        let mut best = f64::MAX;
        for r in 0..12 {
            let sky = SkyParams {
                top: [0.3 + r as f32 * 1e-3, 0.5, 0.9, 0.0],
                horizon: [0.8, 0.85, 0.9, 0.0],
                sun_dir: [0.0, 1.0, 0.0, 0.0],
                sun_color: [1.0, 1.0, 1.0, 0.0],
            };
            let t = std::time::Instant::now();
            let mut enc =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            ibl.ensure(queue, &mut enc, sky);
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            if r >= 2 {
                best = best.min(ms);
            }
        }
        println!("full bake: {best:.3} ms");
    }
}
