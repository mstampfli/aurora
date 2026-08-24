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
//! Two cube maps, baked from the same analytic sky:
//!
//! - **irradiance** (32^2): the cosine-weighted hemisphere integral. The sun is
//!   still in it, which is correct - it just arrives spread over the hemisphere
//!   the way a real sky delivers it, instead of as a dot.
//! - **specular** (128^2, 5 mips): GGX importance-sampled, one mip per roughness
//!   step. Mip 0 is the mirror; the bottom mip is fully rough. `shade` picks the
//!   mip from the material's roughness, so the reflection blurs the way the
//!   surface does.
//!
//! The split-sum's second half is Karis's analytic `env_brdf_approx` rather than
//! a lookup texture: one less resource and one less bind, and the error is well
//! under what a bloom pass would hide anyway.
//!
//! # Cost
//!
//! Baking is a one-off. The sky is a handful of parameters, so the bake reruns
//! only when one of them actually changes - not per frame, and not per draw.
//! `ensure` compares against what it last baked and returns immediately when
//! nothing moved, which is the common case for every frame of a fixed-sky scene.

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

const IRRADIANCE_SIZE: u32 = 32;
const SPECULAR_SIZE: u32 = 128;
/// Mip count of the specular cube. `shade` maps roughness onto
/// `rough * (SPECULAR_MIPS - 1)`, so this is also the number of roughness steps
/// the reflection can distinguish.
pub(crate) const SPECULAR_MIPS: u32 = 5;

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
    pub irradiance: wgpu::TextureView,
    pub specular: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    /// Kept so the bake can be READ BACK and checked. A cube whose faces are
    /// mapped wrongly still renders, and still looks like plausible lighting -
    /// it just lights from the wrong direction, which no render-it-and-see test
    /// can catch.
    irr_tex: wgpu::Texture,
    spec_tex: wgpu::Texture,
    irr_faces: Vec<wgpu::TextureView>,
    spec_faces: Vec<(wgpu::TextureView, u32)>,
    irr_pipeline: wgpu::RenderPipeline,
    spec_pipeline: wgpu::RenderPipeline,
    bg: wgpu::BindGroup,
    buf: wgpu::Buffer,
    baked: Option<SkyParams>,
}

impl Ibl {
    pub fn new(device: &wgpu::Device) -> Ibl {
        let irr_tex = cube(device, IRRADIANCE_SIZE, 1, "ibl-irradiance");
        let spec_tex = cube(device, SPECULAR_SIZE, SPECULAR_MIPS, "ibl-specular");

        let cube_view = |t: &wgpu::Texture, mips: u32| {
            t.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::Cube),
                mip_level_count: Some(mips),
                ..Default::default()
            })
        };
        let irradiance = cube_view(&irr_tex, 1);
        let specular = cube_view(&spec_tex, SPECULAR_MIPS);

        // One render-target view per face (and per mip, for the specular chain):
        // a cube is baked a face at a time.
        let face_view = |t: &wgpu::Texture, face: u32, mip: u32| {
            t.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: face,
                array_layer_count: Some(1),
                base_mip_level: mip,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let irr_faces: Vec<_> = (0..6).map(|f| face_view(&irr_tex, f, 0)).collect();
        let mut spec_faces = Vec::new();
        for mip in 0..SPECULAR_MIPS {
            for f in 0..6 {
                spec_faces.push((face_view(&spec_tex, f, mip), mip));
            }
        }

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

        let slots = 6 + 6 * SPECULAR_MIPS as u64;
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

        let mut src = String::from(SKY_WGSL);
        src.push_str(BAKE_WGSL);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ibl-bake"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ibl-bake"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let mk = |entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("ibl-bake"),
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
            })
        };

        Ibl {
            irradiance,
            specular,
            sampler,
            irr_tex,
            spec_tex,
            irr_faces,
            spec_faces,
            irr_pipeline: mk("fs_irradiance"),
            spec_pipeline: mk("fs_specular"),
            bg,
            buf,
            baked: None,
        }
    }

    /// Re-bake only if the sky actually moved.
    ///
    /// The comparison is the whole point: this is 36 draws with thousands of
    /// samples each, and a scene with a fixed sky must pay it once rather than
    /// every frame.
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

        let irr_offsets: Vec<u32> = (0..6).map(|f| write(f, 0.0)).collect();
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

        for (i, view) in self.irr_faces.iter().enumerate() {
            bake_pass(encoder, &self.irr_pipeline, &self.bg, view, irr_offsets[i]);
        }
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

const BAKE_WGSL: &str = r#"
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

fn sky(dir: vec3<f32>) -> vec3<f32> {
    return sky_radiance(dir, u.top.rgb, u.horizon.rgb, u.sun_dir.xyz, u.sun_color.rgb);
}

// Cosine-weighted hemisphere integral: what the diffuse ambient term actually
// wants, and what sampling the sky in one direction was standing in for.
@fragment
fn fs_irradiance(in: VOut) -> @location(0) vec4<f32> {
    let n = face_dir(u32(u.face.x), in.uv);
    var up = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(n.y) > 0.999) { up = vec3<f32>(1.0, 0.0, 0.0); }
    let right = normalize(cross(up, n));
    let fwd = cross(n, right);

    var irr = vec3<f32>(0.0);
    var count = 0.0;
    let step = 0.05;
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
            irr = irr + sky(dir) * ct * st;
            count = count + 1.0;
            theta = theta + step;
        }
        phi = phi + step;
    }
    return vec4<f32>(PI * irr / max(count, 1.0), 1.0);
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
        return vec4<f32>(sky(n), 1.0);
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
            sum = sum + sky(l) * ndl;
            wsum = wsum + ndl;
        }
    }
    return vec4<f32>(sum / max(wsum, 1e-4), 1.0);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// Decode one IEEE half. The cubes are `Rgba16Float`, and a readback that
    /// misreads the encoding would fail these tests for the wrong reason.
    fn half_to_f32(h: u16) -> f32 {
        let sign = ((h >> 15) & 1) as u32;
        let exp = ((h >> 10) & 0x1f) as u32;
        let man = (h & 0x3ff) as u32;
        let bits = match exp {
            0 if man == 0 => sign << 31,
            0 => {
                // Subnormal: normalise it by hand.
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

    /// The centre texel of one cube face, which is the face's axis direction
    /// exactly - `+Y` face centre is `(0, 1, 0)` and so on.
    fn centre_texel(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        base_size: u32,
        face: u32,
        mip: u32,
    ) -> [f32; 3] {
        let size = (base_size >> mip).max(1);
        let row = size * 8;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = row.div_ceil(align) * align;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ibl-readback"),
            size: (padded * size) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: tex,
                mip_level: mip,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: face,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &buf,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(size),
                },
            },
            wgpu::Extent3d {
                width: size,
                height: size,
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

        let mid = size / 2;
        let off = (mid * padded + mid * 8) as usize;
        let px = |i: usize| {
            half_to_f32(u16::from_le_bytes([
                data[off + i * 2],
                data[off + i * 2 + 1],
            ]))
        };
        let out = [px(0), px(1), px(2)];
        drop(data);
        buf.unmap();
        out
    }

    fn bake(sky: SkyParams) -> Option<(wgpu::Device, wgpu::Queue, Ibl)> {
        let (device, queue) = crate::headless_device()?;
        let mut ibl = Ibl::new(&device);
        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        ibl.ensure(&queue, &mut enc, sky);
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::Maintain::Wait);
        Some((device, queue, ibl))
    }

    /// Time the bake ITSELF, with no scene and no bloom around it.
    ///
    /// Measured as a difference inside a full frame the number was buried in
    /// variance - the control that bakes nothing came back at 0.5 ms, which is
    /// noise, not a bake. Timing the passes alone and taking the MINIMUM over
    /// repetitions is what makes the two halves separable.
    #[test]
    #[ignore = "timing, not correctness"]
    fn bake_timing() {
        let Some((device, queue)) = crate::headless_device() else {
            return;
        };
        let mut ibl = Ibl::new(&device);

        let mut time_it = |label: &str, reps: u32| {
            let mut best = f64::MAX;
            for r in 0..reps {
                // A fresh sky every rep, or the dirty check skips the work.
                let sky = SkyParams {
                    top: [0.3 + r as f32 * 1e-3, 0.5, 0.9, 0.0],
                    horizon: [0.8, 0.85, 0.9, 0.0],
                    sun_dir: [0.0, 1.0, 0.0, 0.0],
                    sun_color: [1.0, 1.0, 1.0, 0.0],
                };
                let t = std::time::Instant::now();
                let mut enc =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                ibl.ensure(&queue, &mut enc, sky);
                queue.submit(Some(enc.finish()));
                device.poll(wgpu::Maintain::Wait);
                let ms = t.elapsed().as_secs_f64() * 1000.0;
                if r >= 2 {
                    best = best.min(ms);
                }
            }
            println!("{label:<26} {best:>7.3} ms (best of run)");
            best
        };

        let all = time_it("full bake", 12);
        println!();
        println!("full bake: {all:.3} ms");
    }

    /// A uniform sky is the one case with an exact analytic answer, so it is
    /// the one that can check the NORMALISATION rather than only the direction.
    ///
    /// For an environment of constant radiance L the cosine-weighted irradiance
    /// integral is `pi * L`, and the convention this bake stores - irradiance
    /// over pi, so that `albedo * stored` IS the diffuse term - makes the stored
    /// value exactly L again. A bake off by pi, or by two, renders a scene that
    /// looks entirely plausible and is simply the wrong brightness. Only
    /// arithmetic catches that; no amount of looking at it will.
    ///
    /// The specular chain has to hold the same energy at EVERY roughness, or
    /// reflections visibly darken or brighten as a surface gets rougher. Mip 0
    /// is the mirror short-circuit and proves nothing about the prefilter, so
    /// the check runs down the whole chain.
    #[test]
    fn a_uniform_sky_integrates_back_to_its_own_radiance() {
        let l = 0.5f32;
        let Some((device, queue, ibl)) = bake(SkyParams {
            top: [l, l, l, 0.0],
            horizon: [l, l, l, 0.0],
            sun_dir: [0.0, 1.0, 0.0, 0.0],
            sun_color: [0.0, 0.0, 0.0, 0.0],
        }) else {
            return;
        };

        for face in 0..6 {
            let irr = centre_texel(&device, &queue, &ibl.irr_tex, IRRADIANCE_SIZE, face, 0);
            assert!(
                (irr[0] - l).abs() < 0.03,
                "face {face}: irradiance {irr:?} but a uniform sky of {l} must \
                 integrate back to {l}"
            );
        }

        for mip in 0..SPECULAR_MIPS {
            for face in 0..6 {
                let spec = centre_texel(&device, &queue, &ibl.spec_tex, SPECULAR_SIZE, face, mip);
                assert!(
                    (spec[0] - l).abs() < 0.03,
                    "face {face} mip {mip}: specular {spec:?} but the prefilter \
                     must preserve a uniform {l}"
                );
            }
        }
    }

    /// A red zenith over a blue horizon, and NO sun, so what is measured is the
    /// gradient alone.
    fn vertical_sky() -> SkyParams {
        SkyParams {
            top: [1.0, 0.0, 0.0, 0.0],
            horizon: [0.0, 0.0, 1.0, 0.0],
            sun_dir: [0.0, 1.0, 0.0, 0.0],
            sun_color: [0.0, 0.0, 0.0, 0.0],
        }
    }

    /// Mip 0 of the specular cube is the sky ITSELF - a mirror reflects the
    /// environment unchanged - so it pins the face mapping exactly rather than
    /// approximately. `+Y` must be the zenith colour and `-Y` the horizon one.
    ///
    /// This is the test that catches a cube whose faces are transposed or
    /// flipped. Such a cube renders perfectly happily and lights the scene from
    /// the wrong direction, and nothing that merely looks at a rendered frame
    /// can tell.
    #[test]
    fn specular_mip0_face_centres_are_the_sky_in_that_direction() {
        let Some((device, queue, ibl)) = bake(vertical_sky()) else {
            return;
        };
        let up = centre_texel(&device, &queue, &ibl.spec_tex, SPECULAR_SIZE, 2, 0);
        let down = centre_texel(&device, &queue, &ibl.spec_tex, SPECULAR_SIZE, 3, 0);

        assert!(
            up[0] > 0.9 && up[2] < 0.1,
            "+Y face centre should be the red zenith, got {up:?}"
        );
        assert!(
            down[2] > 0.9 && down[0] < 0.1,
            "-Y face centre should be the blue horizon, got {down:?}"
        );
    }

    /// Irradiance is the hemisphere INTEGRAL, so it must lean toward the half of
    /// the sky it faces: up is dominated by the zenith, down by the horizon.
    ///
    /// It must also NOT be the raw sky in that direction - integrating brings
    /// some of the other colour in - which is what says a convolution actually
    /// ran rather than the sky being copied through.
    #[test]
    fn irradiance_leans_toward_the_hemisphere_it_faces() {
        let Some((device, queue, ibl)) = bake(vertical_sky()) else {
            return;
        };
        let up = centre_texel(&device, &queue, &ibl.irr_tex, IRRADIANCE_SIZE, 2, 0);
        let down = centre_texel(&device, &queue, &ibl.irr_tex, IRRADIANCE_SIZE, 3, 0);

        assert!(
            up[0] > up[2],
            "irradiance facing up should be zenith-dominated, got {up:?}"
        );
        assert!(
            down[2] > down[0],
            "irradiance facing down should be horizon-dominated, got {down:?}"
        );
        // Mixed, not copied: a pure copy of the sky would leave the opposite
        // channel at zero.
        assert!(
            up[2] > 0.01 && down[0] > 0.01,
            "irradiance looks like a raw sky copy rather than an integral: \
             up {up:?}, down {down:?}"
        );
    }

    /// The gradient is symmetric about Y, so it can say nothing about the four
    /// side faces. A sun does: put it on `+Z` and that face must be bright while
    /// `-Z` stays dark. Without this, a cube with its horizontal faces rotated
    /// passes everything above.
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
        let pos_z = centre_texel(&device, &queue, &ibl.spec_tex, SPECULAR_SIZE, 4, 0);
        let neg_z = centre_texel(&device, &queue, &ibl.spec_tex, SPECULAR_SIZE, 5, 0);
        let pos_x = centre_texel(&device, &queue, &ibl.spec_tex, SPECULAR_SIZE, 0, 0);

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
}
