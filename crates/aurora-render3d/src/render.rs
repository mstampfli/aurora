//! The forward 3D renderer: a PBR pipeline (Cook-Torrance metallic/roughness,
//! normal mapping, emissive) lit by a directional light plus point lights, with
//! fog and a depth buffer, drawing indexed, optionally skinned meshes.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3};

use crate::mesh::{GpuMesh, MeshData, VERTEX_LAYOUT};
use aurora_slot::SlotMap;

/// Handle to a GPU mesh registered with [`Renderer3D::add_mesh`].
///
/// Generation-tagged, so freeing a mesh invalidates every outstanding handle to
/// it instead of letting the next `add_mesh` silently inherit them.
pub type MeshId = aurora_slot::Key<GpuMesh>;

/// Handle to a material registered with [`Renderer3D::add_material`]. Same
/// lifetime rules as [`MeshId`].
pub type MaterialId = aurora_slot::Key<Material>;

/// Maximum joints per skinned mesh (fits a 16 KiB uniform: 128 * 64 B = 8 KiB).
pub const MAX_JOINTS: usize = 128;
/// The frame uniform, declared ONCE for both the CPU and the GPU.
///
/// It was three statements of one layout: this struct, and `struct Globals` in
/// each of the two shader sources - which were byte-identical, and had to stay
/// that way with nothing checking. A uniform whose Rust layout disagrees with
/// its WGSL declaration is the worst kind of bug this renderer can have: wgpu
/// validates the BINDING, not the field offsets, so the GPU reads whatever
/// happens to be at the wrong offset and the picture is subtly wrong with no
/// error anywhere.
///
/// The macro emits the Rust struct and the WGSL text from one field list, so
/// they cannot disagree - the same shape as `for_each_builtin!` in aurora-abi,
/// for the same reason. The light count is one literal feeding both.
macro_rules! frame_uniform {
    (
        lights: $n:literal;
        $($field:ident : $rty:ty => $wty:literal),* $(,)?
    ) => {
        /// Maximum simultaneous point lights.
        pub const MAX_LIGHTS: usize = $n;

        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct GlobalsU {
            $($field: $rty,)*
            lights: [PointLightU; $n],
        }

        /// The WGSL for everything above, generated from the same list.
        const GLOBALS_WGSL: &str = concat!(
            "struct PointLight { pos_range: vec4<f32>, color_int: vec4<f32> };
",
            "struct Globals {
",
            $("    ", stringify!($field), ": ", $wty, ",
",)*
            "    lights: array<PointLight, ", stringify!($n), ">,
",
            "};
",
        );

        /// Each field's WGSL type beside the size Rust gives its counterpart.
        ///
        /// The macro guarantees the two declarations have the same FIELDS in the
        /// same ORDER; it cannot guarantee that `[[f32; 4]; 4]` was paired with
        /// `"mat4x4<f32>"` rather than with `"vec4<f32>"`. A mismatch there
        /// shifts every field after it and wgpu says nothing, because it
        /// validates the binding and not the offsets - so the check is here.
        #[cfg(test)]
        const GLOBALS_FIELDS: &[(&str, &str, usize)] = &[
            $((stringify!($field), $wty, core::mem::size_of::<$rty>()),)*
        ];
    };
}

frame_uniform! {
    lights: 16;
    view_proj: [[f32; 4]; 4] => "mat4x4<f32>",
    // per-cascade light view-projection (3 used)
    csm_vp: [[[f32; 4]; 4]; 4] => "array<mat4x4<f32>, 4>",
    // for reconstructing skybox view rays
    inv_view_proj: [[f32; 4]; 4] => "mat4x4<f32>",
    // cascade radii (x,y,z); selection by distance
    csm_splits: [f32; 4] => "vec4<f32>",
    cam_pos: [f32; 4] => "vec4<f32>",
    // xyz direction toward the light, w intensity
    dir_dir: [f32; 4] => "vec4<f32>",
    // rgb color, w ambient
    dir_color: [f32; 4] => "vec4<f32>",
    // rgb, w density (0 = no fog)
    fog_color: [f32; 4] => "vec4<f32>",
    // zenith color
    sky_top: [f32; 4] => "vec4<f32>",
    // horizon color
    sky_horizon: [f32; 4] => "vec4<f32>",
    // x = point light count, y = shadows on, z = sky on
    counts: [f32; 4] => "vec4<f32>",
    // x = width, y = height, z = ssao on
    screen: [f32; 4] => "vec4<f32>",
}
const OBJ_ALIGN: u64 = 256;
const JOINT_BYTES: u64 = (MAX_JOINTS * 64) as u64;

/// The skinning uniform's WGSL, generated from the constant that sizes it.
///
/// The array length lived here as a literal `128` while [`MAX_JOINTS`] sized
/// the actual buffer through [`JOINT_BYTES`] - two numbers that had to agree
/// with nothing making them agree. Raising the constant grew the buffer and
/// left the shader indexing 128, which wgpu accepts because `min_binding_size`
/// only requires the buffer to be big ENOUGH: it compiles, it validates, it
/// draws, and every joint past 127 quietly stops animating.
///
/// Generated for the same reason and by the same habit as `GLOBALS_WGSL`, which
/// already builds the light array from `MAX_LIGHTS`; this declaration was the
/// one left behind inside a raw string.
fn joints_wgsl() -> String {
    format!("struct Joints {{ m: array<mat4x4<f32>, {MAX_JOINTS}> }};\n")
}
use crate::resolve::HDR_FORMAT;

const SHADOW_SIZE: u32 = 1024;

/// The shadow map's texel size, for the PCF kernel, from the ONE place the
/// resolution is declared.
///
/// Generated for the same reason as [`joints_wgsl`]: this was written out in the
/// shader as `1.0 / 2048.0` while `SHADOW_SIZE` was 1024, so the 3x3 kernel
/// sampled a 1.5x1.5 texel footprint instead of 3x3. It compiles, it draws, and
/// every shadow edge is simply harder and more aliased than the filter was
/// designed to make it - the kind of wrong that never announces itself.
fn shadow_texel_wgsl() -> String {
    format!("const SHADOW_TEXEL: f32 = 1.0 / {SHADOW_SIZE}.0;\n")
}

/// The specular cube's top mip index, from the ONE place the chain length is
/// declared. `shade` maps roughness onto it, so a hardcoded copy here would
/// silently clamp or over-run the chain the moment `SPECULAR_MIPS` changed.
fn spec_mip_wgsl() -> String {
    format!(
        "const SPEC_MIP_MAX: f32 = {:?};\n",
        (crate::ibl::SPECULAR_MIPS - 1) as f32
    )
}

const NUM_CASCADES: usize = 3;
const PCUBE_SIZE: u32 = 1024;

pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PointLightU {
    pos_range: [f32; 4], // xyz position, w range
    color_int: [f32; 4], // rgb color, w intensity
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ObjU {
    model: [[f32; 4]; 4],
    normal_mat: [[f32; 4]; 4],
    params: [f32; 4],  // x = skinned, yzw = tint offset
    params2: [f32; 4], // x = shield Fresnel strength, y = time
    // A per-draw EMISSIVE, added after the texture rather than folded into the
    // base colour.
    //
    // `params.yzw` shifts `base_color`, which the texture then multiplies - so on
    // a dark surface it scales an already-small number and cannot brighten
    // anything. Measured in poly-souls: a swordsman's own pixels average 14.9 of
    // 255, and driving that tint to -1.0 moved the picture by 2.13. There is no
    // value of it that reads, which is why a hit flash needed light ADDED rather
    // than albedo shifted.
    params3: [f32; 4], // rgb added to emissive, w unused
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatU {
    base_color: [f32; 4],
    emissive: [f32; 4],
    mr: [f32; 4],    // metallic, roughness, normal_scale, occlusion
    flags: [f32; 4], // has_base, has_normal, has_mr, has_emissive
}

/// Describes a material to register.
/// One image handed to a material, and a stable name for WHERE IT CAME FROM.
///
/// The name is what lets two materials share one GPU texture. Without it every
/// material uploads its own copy of whatever pixels it was given, and an art
/// pack is exactly the case where that is ruinous: a Synty atlas is one 4096 x
/// 4096 image - 64 MiB as RGBA - named by dozens of different material names
/// across a room's walls, props and buildings. Measured on Poly Souls' bailey
/// before this existed: 4.3 GB to stand up one courtyard, and the failing
/// allocation was 67108864 bytes, which is that atlas exactly.
///
/// Naming the file rather than carrying its pixels is also what stops the
/// DECODE from happening. A caller that decodes first and hands the pixels over
/// pays for it whether or not the image is already on the GPU, and a room loads
/// a dozen models all naming one atlas - so that 64 MiB PNG was decoded a dozen
/// times to produce pixels the renderer already had and immediately dropped.
#[derive(Clone, Copy)]
pub enum TexSrc<'a> {
    /// Pixels this material owns - a texture embedded in one model file, or a
    /// generated image. Uploaded for this material alone, which is correct
    /// because nothing else can be holding them.
    Own { px: &'a [u8], w: u32, h: u32 },
    /// An image FILE: uploaded once for the process, shared by every material
    /// that names it, and read from disk only when it is not already uploaded.
    File(&'a str),
    /// Pixels that came out of a MODEL FILE, shared under a name of the
    /// caller's making.
    ///
    /// An embedded texture belongs to one model, so it is not shared between
    /// materials the way an atlas is - but it is uploaded more than once,
    /// because the same model is uploaded again whenever the material bindings
    /// around it change. Naming it means the second upload does not need the
    /// pixels at all, which is what lets the loader drop them: a Synty castle
    /// module carries a 4096 x 4096 embedded texture, 64 MiB decoded, and a
    /// room is made of dozens of them.
    ///
    /// `px` is `None` for exactly that second upload. The cache never evicts, so
    /// a name that was uploaded once is still there; a `None` that MISSES is a
    /// caller that made up a name, and it says so rather than drawing white.
    Keyed {
        key: &'a str,
        px: Option<(&'a [u8], u32, u32)>,
    },
}

impl<'a> TexSrc<'a> {
    /// Pixels with no shared source: uploaded for this material alone.
    pub fn own(px: &'a [u8], w: u32, h: u32) -> TexSrc<'a> {
        TexSrc::Own { px, w, h }
    }
}

pub struct MaterialDesc<'a> {
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub base_tex: Option<TexSrc<'a>>,
    pub normal_tex: Option<TexSrc<'a>>,
    pub mr_tex: Option<TexSrc<'a>>,
    pub emissive_tex: Option<TexSrc<'a>>,
}

impl<'a> MaterialDesc<'a> {
    /// A flat (untextured) material from a base color.
    pub fn flat(color: [f32; 4]) -> MaterialDesc<'a> {
        MaterialDesc {
            base_color: color,
            metallic: 0.0,
            roughness: 0.8,
            emissive: [0.0; 3],
            base_tex: None,
            normal_tex: None,
            mr_tex: None,
            emissive_tex: None,
        }
    }
}

pub struct Material {
    pub bind_group: wgpu::BindGroup,
    pub transparent: bool,
}

struct DrawCmd {
    mesh: MeshId,
    material: MaterialId,
    model: Mat4,
    // Skinning matrices, shared via Arc so a model's primitives reference ONE allocation instead
    // of deep-copying the full 128-matrix array per primitive each frame.
    joints: Option<Arc<Vec<Mat4>>>,
    tint: [f32; 3],
    /// Energy-shield Fresnel rim: [strength, time]. strength 0 = off.
    shield: [f32; 2],
    /// A per-draw EMISSIVE, added as light after the texture. (0,0,0) is off.
    flash: [f32; 3],
    /// Viewmodel (first-person arms/weapon): drawn ONLY in the main color pass, and skipped by
    /// every depth-only pass. That rule lives in `is_world_geometry`, which is where to read it -
    /// this comment used to name the two passes that honoured it, and there were three.
    viewmodel: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineVert {
    pos: [f32; 3],
    color: [f32; 3],
}
impl LineVert {
    const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: 24,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
    };
}

/// Per-instance data for GPU instancing: a model matrix and a color tint.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct InstanceRaw {
    model: [[f32; 4]; 4],
    tint: [f32; 4],
}
impl InstanceRaw {
    pub fn new(model: Mat4, tint: [f32; 4]) -> InstanceRaw {
        InstanceRaw {
            model: model.to_cols_array_2d(),
            tint,
        }
    }
    const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: 80,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &wgpu::vertex_attr_array![
            6 => Float32x4, 7 => Float32x4, 8 => Float32x4, 9 => Float32x4, // model rows
            10 => Float32x4, // tint
        ],
    };
}

pub struct Renderer3D {
    pipeline: wgpu::RenderPipeline,
    globals_buf: wgpu::Buffer,
    globals_bg: wgpu::BindGroup,
    obj_layout: wgpu::BindGroupLayout,
    mat_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,

    obj_buf: wgpu::Buffer,
    joint_buf: wgpu::Buffer,
    obj_bg: wgpu::BindGroup,
    obj_cap: u64,
    joint_cap: u64,
    // Reused CPU scratch for per-frame uploads (avoids re-allocating + zeroing
    // these every frame, which caused frame-time spikes with many objects).
    obj_scratch: Vec<u8>,
    joint_scratch: Vec<u8>,
    inst_scratch: Vec<InstanceRaw>,

    depth: wgpu::TextureView,
    depth_size: (u32, u32),
    sample_count: u32,
    msaa_color: Option<wgpu::TextureView>,
    resolve: crate::resolve::Resolve,
    ibl: crate::ibl::Ibl,

    shadow_layer_views: Vec<wgpu::TextureView>,
    csm_buf: wgpu::Buffer,
    shadow_pipeline: wgpu::RenderPipeline,
    shadow_globals_bg: wgpu::BindGroup,
    shadow_extent: f32,
    shadows_on: bool,
    sky_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    line_buf: wgpu::Buffer,
    line_cap: u64,
    line_verts: Vec<LineVert>,
    inst_pipeline: wgpu::RenderPipeline,
    inst_shadow_pipeline: wgpu::RenderPipeline,
    inst_buf: wgpu::Buffer,
    inst_cap: u64,
    inst_cmds: Vec<(MeshId, MaterialId, Vec<InstanceRaw>)>,
    // SSAO.
    ssao_on: bool,
    prepass_pipeline: wgpu::RenderPipeline,
    prepass_inst_pipeline: wgpu::RenderPipeline,
    ssao_pipeline: wgpu::RenderPipeline,
    blur_pipeline: wgpu::RenderPipeline,
    ssao: Ssao,
    ao_bg_white: wgpu::BindGroup,
    ao_layout: wgpu::BindGroupLayout,
    ssao_layout: wgpu::BindGroupLayout,
    blur_layout: wgpu::BindGroupLayout,
    // Point-light shadows.
    point_shadows_on: bool,
    pshadow_pipeline: wgpu::RenderPipeline,
    /// The instanced twin of `pshadow_pipeline`, so instanced batches cast point
    /// shadows the way they already cast directional ones via `inst_shadow_pipeline`.
    pshadow_inst_pipeline: wgpu::RenderPipeline,
    pshadow_g_bg: wgpu::BindGroup,
    pshadow_buf: wgpu::Buffer,
    pshadow_face_views: Vec<wgpu::TextureView>,
    pshadow_depth: wgpu::TextureView,
    pshadow_bg: wgpu::BindGroup,

    /// Generation-tagged mesh store. Freed slots are reused, so a game that
    /// loads and unloads assets occupies bounded address space; the generation
    /// is what stops the reuse from silently aliasing a handle the game still
    /// holds.
    meshes: SlotMap<GpuMesh>,
    /// Running total of [`GpuMesh::bytes`] over the live meshes, maintained on
    /// every add/free/reupload so [`Self::mesh_bytes`] is O(1). The terrain tile
    /// cache reads it every frame to stay inside its budget.
    mesh_bytes: u64,
    /// GPU textures shared between materials that name the same SOURCE, keyed
    /// on that name and the colour space it was uploaded in.
    ///
    /// An art pack is one atlas named by dozens of material names, and without
    /// this each of them uploaded its own copy: Poly Souls' bailey cost 4.3 GB
    /// to stand up, all of it the same handful of images. See [`TexSrc`].
    ///
    /// Never evicted, deliberately: an atlas is named again by the next room
    /// that uses the pack, and the whole point is that the second room is free.
    /// The bound is the number of distinct image FILES a game ships, which is
    /// small and fixed, rather than the number of materials, which is not.
    tex_cache: std::collections::HashMap<(String, bool), Arc<wgpu::TextureView>>,
    /// The same textures again, keyed by what they CONTAIN.
    ///
    /// A file has a name to share by; pixels lifted out of a model file do not,
    /// so they are named after the model - and a pack embeds one atlas in every
    /// module, which under those names is one upload per module. Six castle
    /// pieces carrying the same 4096 x 4096 image is 384 MiB of the same
    /// picture.
    ///
    /// So the content decides, and the name is only how it is found again once
    /// the pixels are gone. Hashing is paid once, on the upload that would
    /// otherwise have happened anyway, and never for a name already known.
    tex_by_content: std::collections::HashMap<(u64, bool), Arc<wgpu::TextureView>>,
    /// Bytes of GPU texture the cache above holds, counted once per shared
    /// image. Exposed for the same reason as [`Self::mesh_bytes`]: the only
    /// symptom of this going wrong is memory, so it has to be readable.
    tex_bytes: u64,
    materials: SlotMap<Material>,
    /// A plain white material, created at startup and never freeable. A draw
    /// whose material has gone away binds this instead, which is the same
    /// stand-in the old "index 0" fallback provided - but as an explicit id, so
    /// the fallback is O(1) and cannot itself be released out from under a draw.
    default_material: MaterialId,

    frustum_cull: bool,
    /// When true, draws are flagged as viewmodel (skipped by every depth-only pass). Toggled around the
    /// first-person arms/weapon each frame via set_viewmodel.
    vm_mode: bool,
    last_drawn: usize,

    globals: GlobalsU,
    queue_cmds: Vec<DrawCmd>,
}

impl Renderer3D {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color_format: wgpu::TextureFormat,
        w: u32,
        h: u32,
        samples: u32,
    ) -> Renderer3D {
        let sample_count = samples.max(1);
        let globals_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globals"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT, false, None),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        // Shadow pass binds the current cascade's light matrix (dynamic offset
        // into the per-cascade buffer) at binding 3, so it doesn't collide with
        // the main pipeline's globals at binding 0.
        let shadow_g_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow-globals"),
            entries: &[uniform_entry(3, wgpu::ShaderStages::VERTEX, true, Some(64))],
        });
        let obj_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("object"),
            entries: &[
                uniform_entry(
                    0,
                    wgpu::ShaderStages::VERTEX_FRAGMENT,
                    true,
                    Some(std::mem::size_of::<ObjU>() as u64),
                ),
                uniform_entry(1, wgpu::ShaderStages::VERTEX, true, Some(JOINT_BYTES)),
            ],
        });
        let mut mat_entries = vec![uniform_entry(
            0,
            wgpu::ShaderStages::FRAGMENT,
            false,
            Some(std::mem::size_of::<MatU>() as u64),
        )];
        for b in 1..=4 {
            mat_entries.push(wgpu::BindGroupLayoutEntry {
                binding: b,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            });
        }
        mat_entries.push(wgpu::BindGroupLayoutEntry {
            binding: 5,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        });
        let mat_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("material"),
            entries: &mat_entries,
        });
        // AO (group 3): the (blurred) SSAO texture sampled in the lighting pass.
        let tex_entry = |b: u32| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let samp_entry = |b: u32| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let ao_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ao"),
            entries: &[tex_entry(0), samp_entry(1)],
        });
        let ssao_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssao-in"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT, false, None),
                tex_entry(1),
                samp_entry(2),
            ],
        });
        let blur_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blur-in"),
            // Match the SSAO module's binding numbers (src=1, samp=2); group 0 (g)
            // is unused by fs_blur and pruned.
            entries: &[tex_entry(1), samp_entry(2)],
        });
        // Point-light shadow cube (group 4) + the per-face uniform (binding 5).
        let pshadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pshadow"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                samp_entry(1),
                // The baked environment: convolved irradiance + roughness-
                // prefiltered specular. They ride in group 4 with the point
                // shadow cube because both are per-frame environment, bound once
                // and never per draw.
                // The nine irradiance coefficients, not a cube: irradiance is
                // low-frequency by construction and nine numbers hold it.
                uniform_entry(
                    2,
                    wgpu::ShaderStages::FRAGMENT,
                    false,
                    Some(crate::ibl::SH_BYTES),
                ),
                cube_entry(3),
                samp_entry(4),
            ],
        });
        let pshadow_g_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pshadow-face"),
            entries: &[uniform_entry(
                5,
                wgpu::ShaderStages::VERTEX_FRAGMENT,
                true,
                Some(80),
            )],
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render3d"),
            source: wgpu::ShaderSource::Wgsl(shader().into()),
        });
        let ssao_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ssao"),
            source: wgpu::ShaderSource::Wgsl(ssao_wgsl().into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("render3d"),
            bind_group_layouts: &[
                &globals_layout,
                &obj_layout,
                &mat_layout,
                &ao_layout,
                &pshadow_layout,
            ],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("render3d"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: "vs",
                compilation_options: Default::default(),
                buffers: &[VERTEX_LAYOUT],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: "fs",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: sample_count,
                ..Default::default()
            },
            multiview: None,
            cache: None,
        });

        let globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<GlobalsU>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Cascaded shadow maps: a depth-texture ARRAY (one layer per cascade) +
        // a comparison sampler for PCF filtering.
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow-map"),
            size: wgpu::Extent3d {
                width: SHADOW_SIZE,
                height: SHADOW_SIZE,
                depth_or_array_layers: NUM_CASCADES as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        // One D2 view per cascade (render targets) + one array view (sampling).
        let shadow_layer_views: Vec<wgpu::TextureView> = (0..NUM_CASCADES as u32)
            .map(|i| {
                shadow_tex.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("shadow-layer"),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: i,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let shadow_array_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("shadow-array"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let shadow_cmp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow-cmp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        // Per-cascade light matrices, one 256-aligned block each (dynamic offset).
        let csm_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cascades"),
            size: (NUM_CASCADES as u64) * 256,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let globals_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals"),
            layout: &globals_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: globals_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&shadow_cmp_sampler),
                },
            ],
        });
        let shadow_globals_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow-globals"),
            layout: &shadow_g_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &csm_buf,
                    offset: 0,
                    size: Some(std::num::NonZeroU64::new(64).unwrap()),
                }),
            }],
        });

        // Depth-only shadow pipeline (vertex transforms by light_vp; skinned too).
        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow"),
            bind_group_layouts: &[&shadow_g_layout, &obj_layout],
            push_constant_ranges: &[],
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: "vs_shadow",
                compilation_options: Default::default(),
                buffers: &[VERTEX_LAYOUT],
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None, // render both faces to reduce peter-panning
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // Procedural skybox: a fullscreen triangle, depth-always, no depth write.
        let sky_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky"),
            bind_group_layouts: &[&globals_layout],
            push_constant_ranges: &[],
        });
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky"),
            layout: Some(&sky_pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: "vs_sky",
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: "fs_sky",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: sample_count,
                ..Default::default()
            },
            multiview: None,
            cache: None,
        });

        // Debug line pipeline (line list, depth-tested, no depth write).
        let line_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lines"),
            bind_group_layouts: &[&globals_layout],
            push_constant_ranges: &[],
        });
        let line_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("lines"),
            layout: Some(&line_pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: "vs_line",
                compilation_options: Default::default(),
                buffers: &[LineVert::LAYOUT],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: "fs_line",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: sample_count,
                ..Default::default()
            },
            multiview: None,
            cache: None,
        });
        let line_cap = 1024u64;
        let line_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lines"),
            size: line_cap * std::mem::size_of::<LineVert>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Instanced pipeline: one draw for many copies of a mesh, with per-instance
        // model matrix + tint read from an instance buffer.
        let inst_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("inst"),
            // Same group indices as the main pipeline (globals=0, object=1 unused,
            // material=2, ao=3, point-shadow=4) so shared bindings keep their @group.
            bind_group_layouts: &[
                &globals_layout,
                &obj_layout,
                &mat_layout,
                &ao_layout,
                &pshadow_layout,
            ],
            push_constant_ranges: &[],
        });
        let inst_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("inst"),
            layout: Some(&inst_pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: "vs_inst",
                compilation_options: Default::default(),
                buffers: &[VERTEX_LAYOUT, InstanceRaw::LAYOUT],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: "fs_inst",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: sample_count,
                ..Default::default()
            },
            multiview: None,
            cache: None,
        });
        let inst_shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("inst-shadow"),
            bind_group_layouts: &[&shadow_g_layout],
            push_constant_ranges: &[],
        });
        let inst_shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("inst-shadow"),
            layout: Some(&inst_shadow_pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: "vs_shadow_inst",
                compilation_options: Default::default(),
                buffers: &[VERTEX_LAYOUT, InstanceRaw::LAYOUT],
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let inst_cap = 256u64;
        let inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instances"),
            size: inst_cap * std::mem::size_of::<InstanceRaw>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tex"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            ..Default::default()
        });

        let (obj_cap, joint_cap) = (256u64, 16u64);
        let (obj_buf, joint_buf, obj_bg) = make_ring(device, &obj_layout, obj_cap, joint_cap);
        let depth = make_depth(device, crate::tex_dim(w), crate::tex_dim(h), sample_count);
        let msaa_color = if sample_count > 1 {
            Some(make_msaa_color(
                device,
                HDR_FORMAT,
                crate::tex_dim(w),
                crate::tex_dim(h),
                sample_count,
            ))
        } else {
            None
        };

        // SSAO pipelines (geometry prepass -> occlusion -> blur). The prepass
        // reuses the main vertex stages; the SSAO/blur passes are fullscreen.
        let prepass_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("prepass"),
            bind_group_layouts: &[&globals_layout, &obj_layout],
            push_constant_ranges: &[],
        });
        let prepass_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("prepass"),
            layout: Some(&prepass_pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: "vs",
                compilation_options: Default::default(),
                buffers: &[VERTEX_LAYOUT],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: "fs_prepass",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let prepass_inst_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("prepass-inst"),
            bind_group_layouts: &[&globals_layout],
            push_constant_ranges: &[],
        });
        let prepass_inst_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("prepass-inst"),
                layout: Some(&prepass_inst_pl),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: "vs_inst",
                    compilation_options: Default::default(),
                    buffers: &[VERTEX_LAYOUT, InstanceRaw::LAYOUT],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: "fs_prepass_inst",
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: Some(wgpu::Face::Back),
                    front_face: wgpu::FrontFace::Ccw,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });
        let fullscreen_pipe = |layout: &wgpu::PipelineLayout, fs: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("ssao-pass"),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &ssao_module,
                    entry_point: "vs_fs",
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &ssao_module,
                    entry_point: fs,
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R8Unorm,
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
        let ssao_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ssao"),
            bind_group_layouts: &[&ssao_layout],
            push_constant_ranges: &[],
        });
        let blur_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blur"),
            bind_group_layouts: &[&blur_layout],
            push_constant_ranges: &[],
        });
        let ssao_pipeline = fullscreen_pipe(&ssao_pl, "fs_ssao");
        let blur_pipeline = fullscreen_pipe(&blur_pl, "fs_blur");

        // A 1x1 white AO texture used when SSAO is off (ao = 1, no change).
        let white_ao = make_pixel_tex(device, queue, [255, 255, 255, 255], false);
        let ao_bg_white = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ao-white"),
            layout: &ao_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&white_ao),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        // SSAO runs at HALF resolution (AO is low-frequency; fs_ssao samples by UV with a world-space
        // radius, so it's resolution-independent). Quarters the SSAO prepass+occlusion+blur fillrate.
        let ssao = build_ssao(
            device,
            &ssao_layout,
            &blur_layout,
            &ao_layout,
            &globals_buf,
            &sampler,
            (w / 2).max(1),
            (h / 2).max(1),
        );

        // Point-light shadow cube: 6 faces of distance-to-light (R16Float).
        let pcube_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pcube"),
            size: wgpu::Extent3d {
                width: PCUBE_SIZE,
                height: PCUBE_SIZE,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let pshadow_face_views: Vec<wgpu::TextureView> = (0..6)
            .map(|i| {
                pcube_tex.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("pcube-face"),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: i,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let pcube_view = pcube_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("pcube"),
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let pshadow_depth = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("pcube-depth"),
                size: wgpu::Extent3d {
                    width: PCUBE_SIZE,
                    height: PCUBE_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        let pshadow_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pcube-faces"),
            size: 6 * 256,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pshadow_g_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pcube-face"),
            layout: &pshadow_g_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &pshadow_buf,
                    offset: 0,
                    size: Some(std::num::NonZeroU64::new(80).unwrap()),
                }),
            }],
        });
        let ibl = crate::ibl::Ibl::new(device);
        let pshadow_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pcube"),
            layout: &pshadow_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&pcube_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ibl.sh_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&ibl.specular),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&ibl.sampler),
                },
            ],
        });
        let pshadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pshadow"),
            bind_group_layouts: &[&pshadow_g_layout, &obj_layout],
            push_constant_ranges: &[],
        });
        let pshadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pshadow"),
            layout: Some(&pshadow_pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: "vs_pshadow",
                compilation_options: Default::default(),
                buffers: &[VERTEX_LAYOUT],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: "fs_pshadow",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::R16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        // Instanced batches carry their model matrix in the vertex stream, so this
        // layout stops at group 0 - the same shape as `inst_shadow_pl`.
        let pshadow_inst_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pshadow-inst"),
            bind_group_layouts: &[&pshadow_g_layout],
            push_constant_ranges: &[],
        });
        let pshadow_inst_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("pshadow-inst"),
                layout: Some(&pshadow_inst_pl),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: "vs_pshadow_inst",
                    compilation_options: Default::default(),
                    buffers: &[VERTEX_LAYOUT, InstanceRaw::LAYOUT],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: "fs_pshadow_inst",
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    front_face: wgpu::FrontFace::Ccw,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });

        let globals = GlobalsU {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            csm_vp: [Mat4::IDENTITY.to_cols_array_2d(); 4],
            inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            csm_splits: [0.0; 4],
            cam_pos: [0.0, 0.0, 0.0, 1.0],
            dir_dir: Vec3::new(0.4, 1.0, 0.3).normalize().extend(1.0).into(),
            dir_color: [1.0, 1.0, 1.0, 0.15],
            fog_color: [0.0, 0.0, 0.0, 0.0],
            sky_top: [0.20, 0.40, 0.75, 1.0],
            sky_horizon: [0.70, 0.80, 0.92, 1.0],
            counts: [0.0, 1.0, 0.0, 0.0],
            screen: [crate::tex_dim(w) as f32, crate::tex_dim(h) as f32, 1.0, 0.0],
            lights: [PointLightU {
                pos_range: [0.0; 4],
                color_int: [0.0; 4],
            }; MAX_LIGHTS],
        };

        let mut r = Renderer3D {
            pipeline,
            globals_buf,
            globals_bg,
            obj_layout,
            mat_layout,
            sampler,
            obj_buf,
            joint_buf,
            obj_bg,
            obj_cap,
            joint_cap,
            obj_scratch: Vec::new(),
            joint_scratch: Vec::new(),
            inst_scratch: Vec::new(),
            depth,
            depth_size: (crate::tex_dim(w), crate::tex_dim(h)),
            sample_count,
            msaa_color,
            resolve: crate::resolve::Resolve::new(device, color_format, w, h),
            ibl,
            shadow_layer_views,
            csm_buf,
            shadow_pipeline,
            shadow_globals_bg,
            shadow_extent: 50.0,
            shadows_on: true,
            sky_pipeline,
            line_pipeline,
            line_buf,
            line_cap,
            line_verts: Vec::new(),
            inst_pipeline,
            inst_shadow_pipeline,
            inst_buf,
            inst_cap,
            inst_cmds: Vec::new(),
            ssao_on: false,
            prepass_pipeline,
            prepass_inst_pipeline,
            ssao_pipeline,
            blur_pipeline,
            ssao,
            ao_bg_white,
            ao_layout,
            ssao_layout,
            blur_layout,
            point_shadows_on: false,
            pshadow_pipeline,
            pshadow_inst_pipeline,
            pshadow_g_bg,
            pshadow_buf,
            pshadow_face_views,
            pshadow_depth,
            pshadow_bg,
            meshes: SlotMap::new(),
            mesh_bytes: 0,
            tex_cache: std::collections::HashMap::new(),
            tex_by_content: std::collections::HashMap::new(),
            tex_bytes: 0,
            materials: SlotMap::new(),
            // Replaced immediately below, once `build_material` can borrow the
            // fully-formed renderer for its bind group layout.
            default_material: MaterialId::PLACEHOLDER,
            frustum_cull: true,
            vm_mode: false,
            last_drawn: 0,
            globals,
            queue_cmds: Vec::new(),
        };
        // The first material slot is a plain white default. `free_material`
        // refuses to release it, so it is always available as the stand-in for
        // a draw whose own material has gone away - the same material the old
        // "index 0" fallback picked.
        let m0 = r.build_material(device, queue, &MaterialDesc::flat([1.0; 4]));
        r.default_material = r.materials.insert(m0);
        r
    }

    pub fn resize(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        if (w, h) != self.depth_size && w > 0 && h > 0 {
            self.depth = make_depth(device, w, h, self.sample_count);
            if self.sample_count > 1 {
                self.msaa_color =
                    Some(make_msaa_color(device, HDR_FORMAT, w, h, self.sample_count));
            }
            self.resolve.resize(device, w, h);
            self.ssao = build_ssao(
                device,
                &self.ssao_layout,
                &self.blur_layout,
                &self.ao_layout,
                &self.globals_buf,
                &self.sampler,
                (w / 2).max(1),
                (h / 2).max(1),
            );
            self.depth_size = (w, h);
        }
    }

    /// Toggle screen-space ambient occlusion.
    pub fn set_ssao(&mut self, on: bool) {
        self.ssao_on = on;
    }

    /// How much bloom is composited back over the scene. 0 disables it.
    ///
    /// This is the knob that decides whether an emissive surface reads as
    /// GLOWING or merely bright; the threshold below it decides what counts as
    /// bright enough to glow at all.
    pub fn set_bloom(&mut self, strength: f32, threshold: f32) {
        self.resolve.bloom = strength.max(0.0);
        self.resolve.threshold = threshold.max(0.0);
    }

    /// Linear exposure applied before the tonemap.
    ///
    /// Before the tonemap existed there was nothing this could mean: values
    /// above 1.0 were simply clipped, so scaling them only moved where the
    /// clipping started.
    pub fn set_exposure(&mut self, e: f32) {
        self.resolve.exposure = e.max(0.0);
    }

    /// Toggle omnidirectional shadows for the first (key) point light.
    pub fn set_point_shadows(&mut self, on: bool) {
        self.point_shadows_on = on;
    }

    pub fn set_camera(&mut self, view_proj: Mat4, cam_pos: Vec3) {
        self.globals.view_proj = view_proj.to_cols_array_2d();
        self.globals.inv_view_proj = view_proj.inverse().to_cols_array_2d();
        self.globals.cam_pos = cam_pos.extend(1.0).into();
    }

    /// Enable a procedural sky and set its zenith/horizon colors.
    pub fn set_sky(&mut self, on: bool, top: Vec3, horizon: Vec3) {
        self.globals.counts[2] = if on { 1.0 } else { 0.0 };
        self.globals.sky_top = top.extend(1.0).into();
        self.globals.sky_horizon = horizon.extend(1.0).into();
    }

    pub fn set_light(&mut self, dir: Vec3, color: Vec3, ambient: f32) {
        let d = dir.normalize_or_zero();
        self.globals.dir_dir = [d.x, d.y, d.z, 1.0];
        self.globals.dir_color = color.extend(ambient).into();
    }

    pub fn set_fog(&mut self, color: Vec3, density: f32) {
        self.globals.fog_color = color.extend(density.max(0.0)).into();
    }

    pub fn set_shadows(&mut self, on: bool) {
        self.shadows_on = on;
    }

    /// Half-size of the orthographic shadow frustum (world units around camera).
    pub fn set_shadow_extent(&mut self, extent: f32) {
        self.shadow_extent = extent.max(1.0);
    }

    pub fn clear_point_lights(&mut self) {
        self.globals.counts[0] = 0.0;
    }

    pub fn add_point_light(&mut self, pos: Vec3, color: Vec3, range: f32, intensity: f32) {
        let n = self.globals.counts[0] as usize;
        if n < MAX_LIGHTS {
            self.globals.lights[n] = PointLightU {
                pos_range: [pos.x, pos.y, pos.z, range.max(0.001)],
                color_int: [color.x, color.y, color.z, intensity],
            };
            self.globals.counts[0] = (n + 1) as f32;
        }
    }

    pub fn add_mesh(&mut self, device: &wgpu::Device, mesh: &MeshData) -> MeshId {
        let gpu = GpuMesh::upload(device, mesh);
        self.mesh_bytes += gpu.bytes();
        self.meshes.insert(gpu)
    }

    /// Release a mesh's GPU buffers and invalidate `id`.
    ///
    /// Returns whether anything was freed, so a double free reads as `false`
    /// rather than tearing down whatever moved into that slot in between. Draws
    /// already queued against `id` this frame are skipped by [`Self::render`]
    /// instead of indexing a hole.
    pub fn free_mesh(&mut self, id: MeshId) -> bool {
        match self.meshes.remove(id) {
            Some(gpu) => {
                self.mesh_bytes -= gpu.bytes();
                true
            }
            None => false,
        }
    }

    /// Release a material's bind group, textures, and uniform buffer, and
    /// invalidate `id`. Returns whether anything was freed.
    ///
    /// The default material is never released: it is the stand-in every other
    /// draw falls back to, so freeing it would leave a draw with nothing to
    /// bind at group 2.
    pub fn free_material(&mut self, id: MaterialId) -> bool {
        if id == self.default_material {
            return false;
        }
        self.materials.remove(id).is_some()
    }

    /// The always-present white material a draw falls back to.
    pub fn default_material(&self) -> MaterialId {
        self.default_material
    }

    /// Replace an existing mesh's geometry, keeping its id (and so every draw
    /// that already refers to it). Rewrites the GPU buffers in place while the
    /// new geometry fits and only reallocates when it grows, which is what makes
    /// per-frame terrain level-of-detail changes cheap.
    ///
    /// Ignores a stale id or empty geometry: a zero-length buffer is not a
    /// valid wgpu allocation, and silently keeping the old mesh is better than
    /// tearing down a live one.
    pub fn update_mesh(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: MeshId,
        mesh: &MeshData,
    ) {
        if mesh.vertices.is_empty() || mesh.indices.is_empty() {
            return;
        }
        let Some(slot) = self.meshes.get_mut(id) else {
            return;
        };
        let before = slot.bytes();
        if !slot.write(queue, mesh) {
            *slot = GpuMesh::upload(device, mesh);
        }
        let after = slot.bytes();
        self.mesh_bytes = self.mesh_bytes - before + after;
    }

    pub fn set_frustum_cull(&mut self, on: bool) {
        self.frustum_cull = on;
    }
    /// While on, subsequent draws are tagged as viewmodel: see `is_world_geometry` for what that
    /// excludes them from and why.
    pub fn set_viewmodel(&mut self, on: bool) {
        self.vm_mode = on;
    }
    /// Number of draws that survived frustum culling in the last `render`.
    pub fn last_drawn(&self) -> usize {
        self.last_drawn
    }

    /// Queue a world-space debug line segment.
    pub fn debug_line(&mut self, a: Vec3, b: Vec3, color: Vec3) {
        self.line_verts.push(LineVert {
            pos: a.into(),
            color: color.into(),
        });
        self.line_verts.push(LineVert {
            pos: b.into(),
            color: color.into(),
        });
    }

    pub fn add_material(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        desc: &MaterialDesc,
    ) -> MaterialId {
        let m = self.build_material(device, queue, desc);
        self.materials.insert(m)
    }

    /// The GPU texture for one slot, SHARED when its source is named.
    ///
    /// A named source uploads once and every later material naming it gets the
    /// same view. The colour space is part of the key because the same file is a
    /// different GPU texture as sRGB base colour and as a linear normal map, and
    /// handing one to the other would be a silently wrong picture rather than a
    /// missing one.
    fn slot_tex(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        src: Option<TexSrc>,
        srgb: bool,
        fallback: [u8; 4],
    ) -> Arc<wgpu::TextureView> {
        let (name, given) = match src {
            None => return Arc::new(make_pixel_tex(device, queue, fallback, srgb)),
            Some(TexSrc::Own { px, w, h }) => {
                if w == 0 || h == 0 {
                    return Arc::new(make_pixel_tex(device, queue, fallback, srgb));
                }
                return Arc::new(make_tex(device, queue, px, w, h, srgb));
            }
            Some(TexSrc::File(f)) => (f, None),
            Some(TexSrc::Keyed { key, px }) => (key, Some(px)),
        };
        // Already uploaded: no read, no decode, no upload.
        let ck = (name.to_string(), srgb);
        if let Some(v) = self.tex_cache.get(&ck) {
            return Arc::clone(v);
        }
        // Pixels in hand, or a file to read. A file that will not load is LOUD
        // and then flat rather than silently flat: the whole pack draws
        // untextured, and a grey room with no explanation gets called a
        // lighting bug.
        let owned;
        let (px, w, h) = match given {
            Some(Some(t)) => t,
            Some(None) => {
                eprintln!(
                    "aurora: texture {name} was named without pixels and is not                      already uploaded - this name was never baked into the cache"
                );
                return Arc::new(make_pixel_tex(device, queue, fallback, srgb));
            }
            None => match aurora_asset::load_texture_file(name) {
                Ok(t) => {
                    owned = t;
                    (owned.0.as_slice(), owned.1, owned.2)
                }
                Err(e) => {
                    eprintln!("aurora: texture {name}: {e}");
                    return Arc::new(make_pixel_tex(device, queue, fallback, srgb));
                }
            },
        };
        if w == 0 || h == 0 {
            return Arc::new(make_pixel_tex(device, queue, fallback, srgb));
        }
        // The same PICTURE under a different name is the same upload. A file
        // already shares by path, so this is what catches the atlas that a pack
        // embeds into every one of its modules.
        let content = {
            use std::hash::{Hash, Hasher};
            let mut hh = std::collections::hash_map::DefaultHasher::new();
            w.hash(&mut hh);
            h.hash(&mut hh);
            px.hash(&mut hh);
            hh.finish()
        };
        if let Some(v) = self.tex_by_content.get(&(content, srgb)) {
            let v = Arc::clone(v);
            self.tex_cache.insert(ck, Arc::clone(&v));
            return v;
        }
        let v = Arc::new(make_tex(device, queue, px, w, h, srgb));
        self.tex_cache.insert(ck, Arc::clone(&v));
        self.tex_by_content.insert((content, srgb), Arc::clone(&v));
        self.tex_bytes += (w as u64) * (h as u64) * 4;
        v
    }

    /// Is this file already uploaded in this colour space?
    ///
    /// For a caller that needs to know whether a material HAS a texture without
    /// forcing the read - the base colour is replaced by white when an atlas is
    /// attached, and that decision cannot be what makes the decode happen.
    pub fn has_tex(&self, file: &str, srgb: bool) -> bool {
        self.tex_cache.contains_key(&(file.to_string(), srgb))
    }

    fn build_material(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        desc: &MaterialDesc,
    ) -> Material {
        // Textures with a named source are shared; the rest, and the missing
        // ones, get their own (a 1x1 default: white base, flat normal, white
        // metallic-roughness, white emissive).
        let base_v = self.slot_tex(device, queue, desc.base_tex, true, [255, 255, 255, 255]);
        let normal_v = self.slot_tex(device, queue, desc.normal_tex, false, [128, 128, 255, 255]);
        let mr_v = self.slot_tex(device, queue, desc.mr_tex, false, [255, 255, 255, 255]);
        let em_v = self.slot_tex(device, queue, desc.emissive_tex, true, [255, 255, 255, 255]);

        let u = MatU {
            base_color: desc.base_color,
            emissive: [desc.emissive[0], desc.emissive[1], desc.emissive[2], 0.0],
            mr: [desc.metallic, desc.roughness, 1.0, 1.0],
            flags: [
                desc.base_tex.is_some() as i32 as f32,
                desc.normal_tex.is_some() as i32 as f32,
                desc.mr_tex.is_some() as i32 as f32,
                desc.emissive_tex.is_some() as i32 as f32,
            ],
        };
        let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("material"),
            size: std::mem::size_of::<MatU>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&ubuf, 0, bytemuck::bytes_of(&u));

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("material"),
            layout: &self.mat_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&base_v),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&normal_v),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&mr_v),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&em_v),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        Material {
            bind_group,
            transparent: desc.base_color[3] < 0.999,
        }
    }

    /// The current camera view-projection matrix.
    pub fn view_proj(&self) -> Mat4 {
        Mat4::from_cols_array_2d(&self.globals.view_proj)
    }

    /// Number of LIVE materials (freed ones do not count).
    pub fn material_count(&self) -> usize {
        self.materials.len()
    }
    /// Number of LIVE meshes (freed ones do not count).
    pub fn mesh_count(&self) -> usize {
        self.meshes.len()
    }
    /// Mesh slots ever allocated, live or free. A create/destroy workload keeps
    /// this flat while [`Self::mesh_count`] cycles; a growing gap between the
    /// two is the signature of a leak, so tests assert on it directly.
    pub fn mesh_slot_count(&self) -> usize {
        self.meshes.slot_count()
    }
    /// Material slots ever allocated, live or free. See [`Self::mesh_slot_count`].
    pub fn material_slot_count(&self) -> usize {
        self.materials.slot_count()
    }
    /// Bytes of GPU buffer one mesh holds, or 0 if `id` is stale. Lets an owner
    /// of many meshes (the terrain tile cache) account for its own share
    /// without a second copy of the size arithmetic.
    pub fn mesh_bytes_of(&self, id: MeshId) -> u64 {
        self.meshes.get(id).map_or(0, |m| m.bytes())
    }
    /// Total bytes of GPU vertex + index buffer held by the live meshes.
    ///
    /// This is the real resource being bounded - entry counts only stand in for
    /// it - so the terrain tile budget and the leak tests are both stated in
    /// these units.
    pub fn mesh_bytes(&self) -> u64 {
        self.mesh_bytes
    }

    /// Total bytes of GPU texture held by the SHARED texture cache, counted
    /// once per distinct image rather than once per material that names it.
    ///
    /// Readable for the same reason `mesh_bytes` is: when texture sharing
    /// breaks, the only symptom is memory, and memory is the one thing a test
    /// cannot see unless something reports it.
    pub fn tex_bytes(&self) -> u64 {
        self.tex_bytes
    }

    /// How many distinct images the shared texture cache holds.
    pub fn tex_count(&self) -> usize {
        self.tex_cache.len()
    }

    pub fn begin(&mut self) {
        self.queue_cmds.clear();
        self.line_verts.clear();
        self.inst_cmds.clear();
    }

    pub fn draw(
        &mut self,
        mesh: MeshId,
        material: MaterialId,
        model: Mat4,
        joints: Option<Arc<Vec<Mat4>>>,
    ) {
        self.draw_tint(mesh, material, model, joints, [0.0, 0.0, 0.0]);
    }

    /// The material a draw should actually bind: the requested one when it is
    /// live, otherwise the never-freed default. Mirrors the old "fall back to
    /// index 0" behaviour, but without depending on an index existing.
    fn resolve_material(&self, material: MaterialId) -> MaterialId {
        if self.materials.contains(material) {
            material
        } else {
            self.default_material
        }
    }

    /// Like [`draw`] but adds a per-draw RGB `tint` OFFSET to the albedo (identity (0,0,0)).
    pub fn draw_tint(
        &mut self,
        mesh: MeshId,
        material: MaterialId,
        model: Mat4,
        joints: Option<Arc<Vec<Mat4>>>,
        tint: [f32; 3],
    ) {
        if !self.meshes.contains(mesh) {
            return;
        }
        let material = self.resolve_material(material);
        self.queue_cmds.push(DrawCmd {
            mesh,
            material,
            model,
            joints,
            tint,
            shield: [0.0, 0.0],
            flash: [0.0, 0.0, 0.0],
            viewmodel: self.vm_mode,
        });
    }

    /// Like [`draw`] but adds `flash` to the surface as EMISSIVE LIGHT, after the
    /// texture rather than before it.
    ///
    /// [`Self::draw_tint`] shifts `base_color`, which the texture then
    /// multiplies, so on a dark surface it scales an already-small number and
    /// cannot brighten anything. Measured in poly-souls: a swordsman's own pixels
    /// average 14.9 of 255, and driving that tint all the way to -1.0 moved the
    /// picture by 2.13. There is no value of it that reads on black armour.
    ///
    /// This is the mechanism a hit flash needs - the same one the energy shield
    /// already used, without the Fresnel and with an arbitrary colour.
    pub fn draw_flash(
        &mut self,
        mesh: MeshId,
        material: MaterialId,
        model: Mat4,
        joints: Option<Arc<Vec<Mat4>>>,
        flash: [f32; 3],
    ) {
        if !self.meshes.contains(mesh) {
            return;
        }
        let material = self.resolve_material(material);
        self.queue_cmds.push(DrawCmd {
            mesh,
            material,
            model,
            joints,
            tint: [0.0, 0.0, 0.0],
            shield: [0.0, 0.0],
            flash,
            viewmodel: self.vm_mode,
        });
    }

    /// Like [`draw`] but adds an energy-shield Fresnel rim (cyan crackle, `strength` 0..1,
    /// animated by `time`). Tint stays neutral.
    pub fn draw_shield(
        &mut self,
        mesh: MeshId,
        material: MaterialId,
        model: Mat4,
        joints: Option<Arc<Vec<Mat4>>>,
        strength: f32,
        time: f32,
    ) {
        if !self.meshes.contains(mesh) {
            return;
        }
        let material = self.resolve_material(material);
        self.queue_cmds.push(DrawCmd {
            mesh,
            material,
            model,
            joints,
            tint: [0.0, 0.0, 0.0],
            shield: [strength, time],
            flash: [0.0, 0.0, 0.0],
            viewmodel: self.vm_mode,
        });
    }

    /// Draw `mesh`/`material` once per instance in a single instanced draw call.
    pub fn draw_instanced(
        &mut self,
        mesh: MeshId,
        material: MaterialId,
        instances: Vec<InstanceRaw>,
    ) {
        if instances.is_empty() || !self.meshes.contains(mesh) {
            return;
        }
        let material = self.resolve_material(material);
        self.inst_cmds.push((mesh, material, instances));
    }

    /// Rasterize the queued world into a DEPTH-ONLY pass.
    ///
    /// Three passes ask the same question - where is the world, seen from here:
    /// the directional shadow cascades, the SSAO geometry prepass, and each face
    /// of a point light's shadow cube. They differ only in what they can cull,
    /// which is `keep(centre, radius)`, and in the pipeline plus group-0 binding
    /// the caller sets before calling.
    ///
    /// It is one routine because it was three, and the third disagreed with the
    /// other two. The point-shadow cube was added last and never got the
    /// viewmodel rule (see [`is_world_geometry`]), never culled at all, and had
    /// no instanced branch. None of that is visible while the loop is written
    /// out once per pass - it only shows when the three are read side by side.
    ///
    /// The main colour pass is NOT one of these and must not call this. It draws
    /// in depth-sorted order rather than queue order, binds a material per draw,
    /// counts what it drew, and DRAWS viewmodels rather than skipping them,
    /// which is the one rule this routine exists to apply. Two instruments for
    /// two questions.
    fn draw_world_depth(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        offsets: &[(u32, u32)],
        keep: impl Fn(Vec3, f32) -> bool,
    ) {
        for (ci, &(obj_off, joint_off)) in offsets.iter().enumerate() {
            let cmd = &self.queue_cmds[ci];
            if !is_world_geometry(cmd) {
                continue;
            }
            let Some(m) = self.meshes.get(cmd.mesh) else {
                continue;
            };
            if self.frustum_cull {
                let (center, radius) = cull_bounds(&cmd.model, m.radius);
                if !keep(center, radius) {
                    continue;
                }
            }
            pass.set_bind_group(1, &self.obj_bg, &[obj_off, joint_off]);
            pass.set_vertex_buffer(0, m.vbuf.slice(..));
            pass.set_index_buffer(m.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..m.index_count, 0, 0..1);
        }
    }

    /// The instanced half of a depth-only pass: one draw call per batch.
    ///
    /// The caller sets the pipeline and its group-0 binding first, because those
    /// are what distinguish the passes; everything after them is identical.
    /// Instanced batches carry their own model matrix in the vertex stream, so
    /// there is no per-object binding and nothing to cull per draw.
    fn draw_world_depth_instanced(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        inst_ranges: &[(MeshId, MaterialId, u32, u32)],
    ) {
        pass.set_vertex_buffer(1, self.inst_buf.slice(..));
        for (mesh, _, start, count) in inst_ranges {
            let Some(m) = self.meshes.get(*mesh) else {
                continue;
            };
            pass.set_vertex_buffer(0, m.vbuf.slice(..));
            pass.set_index_buffer(m.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..m.index_count, 0, *start..*start + *count);
        }
    }

    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        clear: [f32; 4],
    ) {
        // Cascaded shadow maps: concentric orthographic boxes of increasing size
        // centered on the camera, each crisper near and coarser far.
        let d = Vec3::new(
            self.globals.dir_dir[0],
            self.globals.dir_dir[1],
            self.globals.dir_dir[2],
        )
        .normalize_or_zero();
        let center = Vec3::new(
            self.globals.cam_pos[0],
            self.globals.cam_pos[1],
            self.globals.cam_pos[2],
        );
        let up = if d.y.abs() > 0.95 { Vec3::Z } else { Vec3::Y };
        let factors = [0.12f32, 0.4, 1.0];
        let mut csm_bytes = vec![0u8; NUM_CASCADES * 256];
        for i in 0..NUM_CASCADES {
            let e = self.shadow_extent * factors[i];
            let eye = center + d * (e * 2.0);
            let vp = Mat4::orthographic_rh(-e, e, -e, e, 0.1, e * 4.5)
                * Mat4::look_at_rh(eye, center, up);
            self.globals.csm_vp[i] = vp.to_cols_array_2d();
            self.globals.csm_splits[i] = e;
            csm_bytes[i * 256..i * 256 + 64]
                .copy_from_slice(bytemuck::bytes_of(&vp.to_cols_array()));
        }
        self.globals.counts[1] = if self.shadows_on { 1.0 } else { 0.0 };
        let do_pshadow = self.point_shadows_on && self.globals.counts[0] >= 1.0;
        self.globals.counts[3] = if do_pshadow { 1.0 } else { 0.0 };
        self.globals.screen = [
            self.depth_size.0 as f32,
            self.depth_size.1 as f32,
            if self.ssao_on { 1.0 } else { 0.0 },
            0.0,
        ];

        queue.write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&self.globals));
        queue.write_buffer(&self.csm_buf, 0, &csm_bytes);

        let stride = OBJ_ALIGN;
        let n = self.queue_cmds.len() as u64;
        let skinned: u64 = self
            .queue_cmds
            .iter()
            .filter(|c| c.joints.is_some())
            .count() as u64;
        let joint_blocks = skinned + 1;
        if n > self.obj_cap || joint_blocks > self.joint_cap {
            self.obj_cap = n.max(1).next_power_of_two().max(self.obj_cap);
            self.joint_cap = joint_blocks.max(1).next_power_of_two().max(self.joint_cap);
            let (o, j, bg) = make_ring(device, &self.obj_layout, self.obj_cap, self.joint_cap);
            self.obj_buf = o;
            self.joint_buf = j;
            self.obj_bg = bg;
        }

        // Reuse last frame's scratch buffers (taken out so the loop below can
        // still borrow &self.queue_cmds); restored after the uploads.
        let mut obj_bytes = std::mem::take(&mut self.obj_scratch);
        obj_bytes.clear();
        obj_bytes.resize((self.obj_cap * stride) as usize, 0);
        let mut joint_bytes = std::mem::take(&mut self.joint_scratch);
        joint_bytes.clear();
        joint_bytes.resize((self.joint_cap * JOINT_BYTES) as usize, 0);
        write_joint_block(&mut joint_bytes, 0, &[Mat4::IDENTITY]);

        let mut offsets: Vec<(u32, u32)> = Vec::with_capacity(self.queue_cmds.len());
        let mut next_joint = 1u64;
        for (i, cmd) in self.queue_cmds.iter().enumerate() {
            let normal_mat = Mat4::from_mat3(Mat3::from_mat4(cmd.model).inverse().transpose());
            let (skinned_flag, joint_off) = match &cmd.joints {
                Some(mats) => {
                    let bi = next_joint;
                    next_joint += 1;
                    write_joint_block(&mut joint_bytes, bi, mats);
                    (1.0f32, bi * JOINT_BYTES)
                }
                None => (0.0f32, 0),
            };
            let obj = ObjU {
                model: cmd.model.to_cols_array_2d(),
                normal_mat: normal_mat.to_cols_array_2d(),
                params: [skinned_flag, cmd.tint[0], cmd.tint[1], cmd.tint[2]],
                params2: [cmd.shield[0], cmd.shield[1], 0.0, 0.0],
                params3: [cmd.flash[0], cmd.flash[1], cmd.flash[2], 0.0],
            };
            let off = i as u64 * stride;
            obj_bytes[off as usize..off as usize + std::mem::size_of::<ObjU>()]
                .copy_from_slice(bytemuck::bytes_of(&obj));
            offsets.push((off as u32, joint_off as u32));
        }
        queue.write_buffer(&self.obj_buf, 0, &obj_bytes);
        queue.write_buffer(&self.joint_buf, 0, &joint_bytes);
        self.obj_scratch = obj_bytes;
        self.joint_scratch = joint_bytes;

        // Flatten instanced batches into one instance buffer (reused scratch).
        let mut inst_flat: Vec<InstanceRaw> = std::mem::take(&mut self.inst_scratch);
        inst_flat.clear();
        let mut inst_ranges: Vec<(MeshId, MaterialId, u32, u32)> = Vec::new();
        for (mesh, material, insts) in &self.inst_cmds {
            let start = inst_flat.len() as u32;
            inst_flat.extend_from_slice(insts);
            inst_ranges.push((*mesh, *material, start, insts.len() as u32));
        }
        if !inst_flat.is_empty() {
            let need = inst_flat.len() as u64;
            if need > self.inst_cap {
                self.inst_cap = need.next_power_of_two();
                self.inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("instances"),
                    size: self.inst_cap * std::mem::size_of::<InstanceRaw>() as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            queue.write_buffer(&self.inst_buf, 0, bytemuck::cast_slice(&inst_flat));
        }
        // The instance data now lives in the GPU buffer; the draw loop uses
        // inst_ranges, so return the scratch Vec for reuse next frame.
        self.inst_scratch = inst_flat;
        let cam = Vec3::from_slice(&self.globals.cam_pos[..3]);
        let mut order: Vec<usize> = (0..self.queue_cmds.len()).collect();
        let transparent = |c: &DrawCmd| {
            self.materials
                .get(c.material)
                .is_some_and(|m| m.transparent)
        };
        order.sort_by(|&a, &b| {
            let ta = transparent(&self.queue_cmds[a]);
            let tb = transparent(&self.queue_cmds[b]);
            if ta != tb {
                return ta.cmp(&tb); // opaque (false) first
            }
            let da = (cam - self.queue_cmds[a].model.w_axis.truncate()).length_squared();
            let db = (cam - self.queue_cmds[b].model.w_axis.truncate()).length_squared();
            if ta {
                // Transparent: back-to-front so alpha blending composites correctly.
                db.partial_cmp(&da).unwrap_or(std::cmp::Ordering::Equal)
            } else {
                // Opaque: front-to-back so the GPU's early-z rejects covered fragments BEFORE the
                // PBR shader runs - kills overdraw shading (same goal as a depth pre-pass, but free
                // and with no MSAA/transparency/precision pitfalls). Final image is identical.
                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
            }
        });

        // Camera frustum planes - reused to cull the SSAO prepass AND the main pass (the same
        // camera view). NOT used for the shadow cascades: those are rendered from the LIGHT's view,
        // where an object behind the camera can still cast a shadow into frame, so camera-culling
        // them would drop valid shadows.
        let cam_planes = frustum_planes(Mat4::from_cols_array_2d(&self.globals.view_proj));

        // Shadow pass: render scene depth into each cascade layer from its light
        // matrix (selected by dynamic offset into the per-cascade buffer). Each object is drawn
        // ONLY into the cascades its bounding sphere actually reaches (per-cascade cull below), so
        // near objects no longer get rasterized into all three concentric cascades.
        let shadow_light = Vec3::new(
            self.globals.dir_dir[0],
            self.globals.dir_dir[1],
            self.globals.dir_dir[2],
        )
        .normalize_or_zero();
        let shadow_cam = Vec3::new(
            self.globals.cam_pos[0],
            self.globals.cam_pos[1],
            self.globals.cam_pos[2],
        );
        if self.shadows_on {
            for cascade in 0..NUM_CASCADES {
                let off = (cascade * 256) as u32;
                let e = self.globals.csm_splits[cascade];
                let mut sp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("shadow"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.shadow_layer_views[cascade],
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                sp.set_pipeline(&self.shadow_pipeline);
                sp.set_bind_group(0, &self.shadow_globals_bg, &[off]);
                // Skip casters whose shadow can't land in this cascade's footprint (kept for
                // every cascade they DO reach, so no shadow is lost - see caster_in_cascade).
                self.draw_world_depth(&mut sp, &offsets, |center, radius| {
                    caster_in_cascade(center, radius, shadow_cam, shadow_light, e)
                });
                if !inst_ranges.is_empty() {
                    sp.set_pipeline(&self.inst_shadow_pipeline);
                    sp.set_bind_group(0, &self.shadow_globals_bg, &[off]);
                    self.draw_world_depth_instanced(&mut sp, &inst_ranges);
                }
            }
        }

        // SSAO: geometry prepass (normal + distance) -> occlusion -> blur.
        if self.ssao_on {
            {
                let mut pp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("prepass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.ssao.prepass_color,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.ssao.prepass_depth,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pp.set_pipeline(&self.prepass_pipeline);
                pp.set_bind_group(0, &self.globals_bg, &[]);
                // SSAO only affects on-screen pixels - cull to the camera frustum like the main pass.
                self.draw_world_depth(&mut pp, &offsets, |center, radius| {
                    sphere_in_frustum(&cam_planes, center, radius)
                });
                if !inst_ranges.is_empty() {
                    pp.set_pipeline(&self.prepass_inst_pipeline);
                    pp.set_bind_group(0, &self.globals_bg, &[]);
                    self.draw_world_depth_instanced(&mut pp, &inst_ranges);
                }
            }
            // Occlusion + blur (fullscreen).
            for (pipe, bg, target) in [
                (
                    &self.ssao_pipeline,
                    &self.ssao.ssao_input_bg,
                    &self.ssao.ssao_view,
                ),
                (
                    &self.blur_pipeline,
                    &self.ssao.blur_input_bg,
                    &self.ssao.blur_view,
                ),
            ] {
                let mut fp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ssao-fs"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                fp.set_pipeline(pipe);
                fp.set_bind_group(0, bg, &[]);
                fp.draw(0..3, 0..1);
            }
        }

        // Point-light shadow cube: render distance-to-light from light 0 across
        // the 6 cube faces.
        if do_pshadow {
            let lp = Vec3::new(
                self.globals.lights[0].pos_range[0],
                self.globals.lights[0].pos_range[1],
                self.globals.lights[0].pos_range[2],
            );
            let far = self.globals.lights[0].pos_range[3].max(1.0);
            let proj = Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, 1.0, 0.05, far);
            let faces = [
                (Vec3::X, -Vec3::Y),
                (-Vec3::X, -Vec3::Y),
                (Vec3::Y, Vec3::Z),
                (-Vec3::Y, -Vec3::Z),
                (Vec3::Z, -Vec3::Y),
                (-Vec3::Z, -Vec3::Y),
            ];
            let mut pf_bytes = vec![0u8; 6 * 256];
            // Kept per face so the draw loop below can cull against the very matrix
            // the GPU clips with - see the cull note there.
            let mut face_vp = [Mat4::IDENTITY; 6];
            for (i, (dir, up)) in faces.iter().enumerate() {
                let vp = proj * Mat4::look_at_rh(lp, lp + *dir, *up);
                face_vp[i] = vp;
                pf_bytes[i * 256..i * 256 + 64]
                    .copy_from_slice(bytemuck::bytes_of(&vp.to_cols_array()));
                pf_bytes[i * 256 + 64..i * 256 + 80]
                    .copy_from_slice(bytemuck::bytes_of(&[lp.x, lp.y, lp.z, 1.0f32]));
            }
            queue.write_buffer(&self.pshadow_buf, 0, &pf_bytes);
            for (face, vp) in face_vp.iter().enumerate() {
                let off = (face * 256) as u32;
                let mut fp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("pshadow"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.pshadow_face_views[face],
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: far as f64,
                                g: far as f64,
                                b: far as f64,
                                a: far as f64,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.pshadow_depth,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                fp.set_pipeline(&self.pshadow_pipeline);
                fp.set_bind_group(0, &self.pshadow_g_bg, &[off]);
                // Cull to this face's own frustum. Those planes come from the matrix the
                // vertex stage multiplies by, so anything they reject is clipped by the
                // GPU anyway: strictly lossless, and six times tighter than testing the
                // light's range, because a face is a sixth of the cube.
                let face_planes = frustum_planes(*vp);
                self.draw_world_depth(&mut fp, &offsets, |center, radius| {
                    sphere_in_frustum(&face_planes, center, radius)
                });
                if !inst_ranges.is_empty() {
                    fp.set_pipeline(&self.pshadow_inst_pipeline);
                    fp.set_bind_group(0, &self.pshadow_g_bg, &[off]);
                    self.draw_world_depth_instanced(&mut fp, &inst_ranges);
                }
            }
        }

        // With MSAA, render into the multisampled color target and resolve into
        // the caller's view; otherwise render straight into it.
        // The scene is drawn in FLOAT and resolved at the end. Everything that
        // makes the image look right - exposure, the tonemap, the sRGB encode -
        // needs range an 8-bit target has already thrown away.
        let hdr_view = self.resolve.hdr_view();
        // The environment is baked from the sky parameters, so it is rebuilt
        // only when one of them changes - not per frame.
        self.ibl.ensure(
            queue,
            encoder,
            crate::ibl::SkyParams {
                top: self.globals.sky_top,
                horizon: self.globals.sky_horizon,
                sun_dir: self.globals.dir_dir,
                sun_color: self.globals.dir_color,
            },
        );

        let (attach_view, resolve) = match &self.msaa_color {
            Some(msaa) if self.sample_count > 1 => (msaa, Some(hdr_view)),
            _ => (hdr_view, None),
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("render3d"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: attach_view,
                resolve_target: resolve,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: clear[0] as f64,
                        g: clear[1] as f64,
                        b: clear[2] as f64,
                        a: clear[3] as f64,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        if self.globals.counts[2] > 0.5 {
            pass.set_pipeline(&self.sky_pipeline);
            pass.set_bind_group(0, &self.globals_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        let ao_bg = if self.ssao_on {
            &self.ssao.ao_bg
        } else {
            &self.ao_bg_white
        };
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.globals_bg, &[]);
        pass.set_bind_group(3, ao_bg, &[]);
        pass.set_bind_group(4, &self.pshadow_bg, &[]);
        let mut drawn = 0usize;
        for &ci in &order {
            let cmd = &self.queue_cmds[ci];
            let (Some(m), Some(mat)) =
                (self.meshes.get(cmd.mesh), self.materials.get(cmd.material))
            else {
                continue;
            };
            // Frustum cull by the mesh's bounding sphere (scaled by the model).
            if self.frustum_cull {
                let (center, radius) = cull_bounds(&cmd.model, m.radius);
                if !sphere_in_frustum(&cam_planes, center, radius) {
                    continue;
                }
            }
            let (obj_off, joint_off) = offsets[ci];
            pass.set_bind_group(1, &self.obj_bg, &[obj_off, joint_off]);
            pass.set_bind_group(2, &mat.bind_group, &[]);
            pass.set_vertex_buffer(0, m.vbuf.slice(..));
            pass.set_index_buffer(m.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..m.index_count, 0, 0..1);
            drawn += 1;
        }

        // Instanced batches (one draw call each), lit + shadowed like the rest.
        if !inst_ranges.is_empty() {
            pass.set_pipeline(&self.inst_pipeline);
            pass.set_bind_group(0, &self.globals_bg, &[]);
            // group1 (object) is unused by the instanced shaders but must be bound
            // to satisfy the layout; the ring's slot 0 is a valid dummy.
            pass.set_bind_group(1, &self.obj_bg, &[0, 0]);
            pass.set_bind_group(3, ao_bg, &[]);
            pass.set_bind_group(4, &self.pshadow_bg, &[]);
            pass.set_vertex_buffer(1, self.inst_buf.slice(..));
            for (mesh, material, start, count) in &inst_ranges {
                let (Some(m), Some(mat)) = (self.meshes.get(*mesh), self.materials.get(*material))
                else {
                    continue;
                };
                pass.set_bind_group(2, &mat.bind_group, &[]);
                pass.set_vertex_buffer(0, m.vbuf.slice(..));
                pass.set_index_buffer(m.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..m.index_count, 0, *start..*start + *count);
            }
        }

        // Debug lines, drawn last (depth-tested against the scene).
        if !self.line_verts.is_empty() {
            let needed = self.line_verts.len() as u64;
            if needed > self.line_cap {
                self.line_cap = needed.next_power_of_two();
                self.line_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("lines"),
                    size: self.line_cap * std::mem::size_of::<LineVert>() as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            queue.write_buffer(&self.line_buf, 0, bytemuck::cast_slice(&self.line_verts));
            pass.set_pipeline(&self.line_pipeline);
            pass.set_bind_group(0, &self.globals_bg, &[]);
            pass.set_vertex_buffer(0, self.line_buf.slice(..));
            pass.draw(0..self.line_verts.len() as u32, 0..1);
        }
        drop(pass);
        self.last_drawn = drawn;

        // Bloom, exposure, tonemap, sRGB encode - into whatever view the caller
        // asked for. Downstream (postfx, the HUD) composites onto a finished LDR
        // image exactly as it did when the scene was drawn straight to it.
        self.resolve.run(queue, encoder, color_view);
    }
}

/// Whether a queued draw is WORLD geometry, which is all a depth-only pass may rasterize.
///
/// A viewmodel - the first-person arms and weapon - is drawn a few centimetres in front of the
/// camera IN WORLD SPACE, under the same view-projection as everything else, so any pass that
/// tests it for occlusion finds it occluding nearly everything behind it. It must not cast a
/// directional shadow, must not darken the ambient occlusion at the camera, and must not enter a
/// point light's distance cube.
///
/// One function because it was two `if`s and three doc comments, and the count never matched: the
/// point-shadow cube pass had no test at all, so a player standing near a point light cast the
/// silhouette of their own weapon across the world. `draw_world_depth` is the only caller, which
/// is what keeps the rule and the set of passes that obey it from drifting apart again.
fn is_world_geometry(cmd: &DrawCmd) -> bool {
    !cmd.viewmodel
}

/// Whether a caster (bounding sphere `center`/`radius`) can cast into a camera-centred cascade of
/// footprint half-width `e`. The cascades are concentric squares centred on the camera, and the
/// shader selects a fragment's cascade by its distance from the camera - so a caster only matters
/// to cascade i if its distance PERPENDICULAR to the light is within that footprint. That
/// perpendicular distance is invariant along the light direction, so a caster occluding any
/// in-cascade fragment is always kept (no shadow is ever dropped); only genuinely out-of-footprint
/// casters are skipped. `light` must be normalized. Square footprint -> circumscribed radius e*sqrt2.
fn caster_in_cascade(center: Vec3, radius: f32, cam: Vec3, light: Vec3, e: f32) -> bool {
    let off = center - cam;
    let perp = off - light * off.dot(light);
    perp.length() <= e * std::f32::consts::SQRT_2 + radius
}

/// Bounding-sphere center + world-space radius for a draw command's model, used by every pass's
/// frustum cull (single source of truth so the camera and main passes test identical bounds).
fn cull_bounds(model: &Mat4, mesh_radius: f32) -> (Vec3, f32) {
    let center = model.w_axis.truncate();
    let scale = model
        .x_axis
        .truncate()
        .length()
        .max(model.y_axis.truncate().length())
        .max(model.z_axis.truncate().length());
    (center, mesh_radius * scale)
}

/// The six frustum planes (a,b,c,d) from a view-projection matrix.
pub(crate) fn frustum_planes(vp: Mat4) -> [glam::Vec4; 6] {
    let r = vp.to_cols_array_2d();
    // Row-vector extraction (column-major storage: m[col][row]).
    let row = |i: usize| glam::Vec4::new(r[0][i], r[1][i], r[2][i], r[3][i]);
    let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
    [
        r3 + r0, // left
        r3 - r0, // right
        r3 + r1, // bottom
        r3 - r1, // top
        r3 + r2, // near
        r3 - r2, // far
    ]
}

pub(crate) fn sphere_in_frustum(planes: &[glam::Vec4; 6], center: Vec3, radius: f32) -> bool {
    for p in planes {
        let n = p.truncate();
        let len = n.length().max(1e-6);
        let dist = (n.dot(center) + p.w) / len;
        if dist < -radius {
            return false;
        }
    }
    true
}

fn write_joint_block(buf: &mut [u8], block: u64, mats: &[Mat4]) {
    let base = (block * JOINT_BYTES) as usize;
    for (i, m) in mats.iter().take(MAX_JOINTS).enumerate() {
        let off = base + i * 64;
        buf[off..off + 64].copy_from_slice(bytemuck::bytes_of(&m.to_cols_array()));
    }
}

fn make_ring(
    device: &wgpu::Device,
    obj_layout: &wgpu::BindGroupLayout,
    obj_cap: u64,
    joint_cap: u64,
) -> (wgpu::Buffer, wgpu::Buffer, wgpu::BindGroup) {
    let obj_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("obj-ring"),
        size: obj_cap * OBJ_ALIGN,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let joint_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("joint-ring"),
        size: joint_cap * JOINT_BYTES,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let obj_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("obj-ring"),
        layout: obj_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &obj_buf,
                    offset: 0,
                    size: Some(
                        std::num::NonZeroU64::new(std::mem::size_of::<ObjU>() as u64).unwrap(),
                    ),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &joint_buf,
                    offset: 0,
                    size: Some(std::num::NonZeroU64::new(JOINT_BYTES).unwrap()),
                }),
            },
        ],
    });
    (obj_buf, joint_buf, obj_bg)
}

fn make_depth(device: &wgpu::Device, w: u32, h: u32, samples: u32) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: samples,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

/// Size-dependent SSAO resources (recreated on resize).
struct Ssao {
    prepass_color: wgpu::TextureView,
    prepass_depth: wgpu::TextureView,
    ssao_view: wgpu::TextureView,
    blur_view: wgpu::TextureView,
    ssao_input_bg: wgpu::BindGroup,
    blur_input_bg: wgpu::BindGroup,
    ao_bg: wgpu::BindGroup,
}

#[allow(clippy::too_many_arguments)]
fn build_ssao(
    device: &wgpu::Device,
    ssao_layout: &wgpu::BindGroupLayout,
    blur_layout: &wgpu::BindGroupLayout,
    ao_layout: &wgpu::BindGroupLayout,
    globals_buf: &wgpu::Buffer,
    sampler: &wgpu::Sampler,
    w: u32,
    h: u32,
) -> Ssao {
    let target = |format: wgpu::TextureFormat, label: &str| {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default())
    };
    let prepass_color = target(wgpu::TextureFormat::Rgba16Float, "prepass");
    let prepass_depth = target(DEPTH_FORMAT, "prepass-depth");
    let ssao_view = target(wgpu::TextureFormat::R8Unorm, "ssao");
    let blur_view = target(wgpu::TextureFormat::R8Unorm, "ssao-blur");
    let ssao_input_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ssao-in"),
        layout: ssao_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: globals_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&prepass_color),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });
    let blur_input_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("blur-in"),
        layout: blur_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&ssao_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });
    let ao_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ao"),
        layout: ao_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&blur_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });
    Ssao {
        prepass_color,
        prepass_depth,
        ssao_view,
        blur_view,
        ssao_input_bg,
        blur_input_bg,
        ao_bg,
    }
}

fn make_msaa_color(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    w: u32,
    h: u32,
    samples: u32,
) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("msaa-color"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: samples,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

fn make_tex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    px: &[u8],
    w: u32,
    h: u32,
    srgb: bool,
) -> wgpu::TextureView {
    let format = if srgb {
        wgpu::TextureFormat::Rgba8UnormSrgb
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tex"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::ImageCopyTexture {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        px,
        wgpu::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(w * 4),
            rows_per_image: Some(h),
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

fn make_pixel_tex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    rgba: [u8; 4],
    srgb: bool,
) -> wgpu::TextureView {
    make_tex(device, queue, &rgba, 1, 1, srgb)
}

/// A cube-map texture binding.
fn cube_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::Cube,
            multisampled: false,
        },
        count: None,
    }
}

fn uniform_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    dynamic: bool,
    min_size: Option<u64>,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: min_size.and_then(std::num::NonZeroU64::new),
        },
        count: None,
    }
}

/// shader(), with the frame uniform spliced in from its single declaration.
///
/// Composed at runtime rather than with `concat!`, which only takes literals -
/// and the whole point is that this text comes from `frame_uniform!` rather
/// than being written out again here. Built once; shader creation happens at
/// device init, so the allocation is not on any frame path.
fn shader() -> &'static str {
    static SRC: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    SRC.get_or_init(|| {
        let mut s = String::new();
        s.push('\n');
        s.push_str(GLOBALS_WGSL);
        s.push_str(r#"@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var shadow_map: texture_depth_2d_array;
@group(0) @binding(2) var shadow_samp: sampler_comparison;
// The current cascade's light matrix during the shadow pass (binding 3 so it
// doesn't collide with `g`; pruned from pipelines that don't use it).
struct CascadeU { vp: mat4x4<f32> };
@group(0) @binding(3) var<uniform> csm: CascadeU;

struct ObjU { model: mat4x4<f32>, normal_mat: mat4x4<f32>, params: vec4<f32>, params2: vec4<f32>, params3: vec4<f32> };
@group(1) @binding(0) var<uniform> obj: ObjU;
"#);
        s.push_str(&joints_wgsl());
        // The shadow map's texel size, from the ONE place its resolution is
        // declared. This was written out as `1.0 / 2048.0` while SHADOW_SIZE was
        // 1024, so the 3x3 PCF kernel spanned half the footprint it was designed
        // for and every shadow edge was harder than intended. A number derived
        // from a constant has to come FROM the constant.
        s.push_str(&shadow_texel_wgsl());
        // The sky, from its single definition, and the specular chain's top mip
        // index from the single declaration of how many mips there are.
        s.push_str(crate::ibl::SKY_WGSL);
        s.push_str(crate::ibl::SH_WGSL);
        s.push_str(&spec_mip_wgsl());
        s.push_str(r#"@group(1) @binding(1) var<uniform> joints: Joints;

struct MatU { base_color: vec4<f32>, emissive: vec4<f32>, mr: vec4<f32>, flags: vec4<f32> };
@group(2) @binding(0) var<uniform> mat: MatU;
@group(2) @binding(1) var base_tex: texture_2d<f32>;
@group(2) @binding(2) var normal_tex: texture_2d<f32>;
@group(2) @binding(3) var mr_tex: texture_2d<f32>;
@group(2) @binding(4) var emissive_tex: texture_2d<f32>;
@group(2) @binding(5) var samp: sampler;
@group(3) @binding(0) var ao_tex: texture_2d<f32>;
@group(3) @binding(1) var ao_samp: sampler;
@group(4) @binding(0) var pcube: texture_cube<f32>;
@group(4) @binding(1) var pcube_samp: sampler;
struct ShU { c: array<vec4<f32>, 9> };
@group(4) @binding(2) var<uniform> sh: ShU;
@group(4) @binding(3) var spec_cube: texture_cube<f32>;
@group(4) @binding(4) var ibl_samp: sampler;
// The current cube face's matrix + light position (point-shadow pass, binding 5).
struct PFace { vp: mat4x4<f32>, light_pos: vec4<f32> };
@group(0) @binding(5) var<uniform> pface: PFace;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) j: vec4<u32>,
    @location(4) w: vec4<f32>,
    @location(5) tangent: vec4<f32>,
};
struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) world_pos: vec3<f32>,
    @location(3) world_tangent: vec3<f32>,
    @location(4) tangent_w: f32,
};

@vertex
fn vs(in: VsIn) -> VsOut {
    var local = vec4<f32>(in.pos, 1.0);
    var nrm = in.normal;
    var tan = in.tangent.xyz;
    if (obj.params.x > 0.5) {
        let skin = joints.m[in.j.x] * in.w.x + joints.m[in.j.y] * in.w.y
                 + joints.m[in.j.z] * in.w.z + joints.m[in.j.w] * in.w.w;
        local = skin * local;
        nrm = (skin * vec4<f32>(in.normal, 0.0)).xyz;
        tan = (skin * vec4<f32>(in.tangent.xyz, 0.0)).xyz;
    }
    let world = obj.model * local;
    var out: VsOut;
    out.clip = g.view_proj * world;
    out.world_normal = (obj.normal_mat * vec4<f32>(nrm, 0.0)).xyz;
    out.world_tangent = (obj.model * vec4<f32>(tan, 0.0)).xyz;
    out.tangent_w = in.tangent.w;
    out.uv = in.uv;
    out.world_pos = world.xyz;
    return out;
}

// Debug lines: transform by the camera and pass the vertex color through.
struct LineOut { @builtin(position) clip: vec4<f32>, @location(0) color: vec3<f32> };
@vertex
fn vs_line(@location(0) pos: vec3<f32>, @location(1) color: vec3<f32>) -> LineOut {
    var o: LineOut;
    o.clip = g.view_proj * vec4<f32>(pos, 1.0);
    o.color = color;
    return o;
}
@fragment
fn fs_line(in: LineOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}

// Procedural skybox: gradient between horizon and zenith plus a sun disk.
struct SkyOut { @builtin(position) clip: vec4<f32>, @location(0) ndc: vec2<f32> };
@vertex
fn vs_sky(@builtin(vertex_index) i: u32) -> SkyOut {
    var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    var o: SkyOut;
    o.clip = vec4<f32>(p[i], 1.0, 1.0);
    o.ndc = p[i];
    return o;
}
// The skybox, from the SAME `sky_radiance` the IBL bake integrates. Two copies
// of a sky function is two skies that drift, and the drift reads as ambient
// light that does not match the background behind it.
fn sky_color(dir: vec3<f32>) -> vec3<f32> {
    return sky_radiance(dir, g.sky_top.rgb, g.sky_horizon.rgb, g.dir_dir.xyz, g.dir_color.rgb);
}

// Irradiance from the nine coefficients: nine multiply-adds, and cheaper than
// the cube fetch it replaces.
//
// Clamped at zero because an L2 reconstruction of a sky containing a bright sun
// rings, and a negative irradiance would SUBTRACT light from whatever it landed
// on - a black rim on the side of an object facing away from the sun.
fn sh_irradiance(n: vec3<f32>) -> vec3<f32> {
    var e = vec3<f32>(0.0);
    for (var i = 0u; i < 9u; i = i + 1u) {
        e = e + sh.c[i].rgb * sh_basis(i, n);
    }
    return max(e, vec3<f32>(0.0));
}

// The split-sum's second half, Karis's analytic fit. A lookup texture is the
// usual way; this is one less resource and one less bind, and the error sits
// well under what the bloom pass would hide.
fn env_brdf_approx(f0: vec3<f32>, rough: f32, ndv: f32) -> vec3<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = rough * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * ndv)) * r.x + r.y;
    let ab = vec2<f32>(-1.04, 1.04) * a004 + r.zw;
    return f0 * ab.x + ab.y;
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let far = g.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let world = far.xyz / far.w;
    let dir = normalize(world - g.cam_pos.xyz);
    return vec4<f32>(sky_color(dir), 1.0);
}

@vertex
fn vs_shadow(in: VsIn) -> @builtin(position) vec4<f32> {
    var local = vec4<f32>(in.pos, 1.0);
    if (obj.params.x > 0.5) {
        let skin = joints.m[in.j.x] * in.w.x + joints.m[in.j.y] * in.w.y
                 + joints.m[in.j.z] * in.w.z + joints.m[in.j.w] * in.w.w;
        local = skin * local;
    }
    return csm.vp * (obj.model * local);
}

// Percentage-closer-filtered cascaded shadow factor (1 = lit, 0 = shadowed).
fn shadow_factor(world_pos: vec3<f32>, ndl: f32) -> f32 {
    if (g.counts.y < 0.5) { return 1.0; }
    // Select the cascade by distance from the camera.
    let dist = length(world_pos - g.cam_pos.xyz);
    var ci = 0;
    if (dist > g.csm_splits.x) { ci = 1; }
    if (dist > g.csm_splits.y) { ci = 2; }
    let lc = g.csm_vp[ci] * vec4<f32>(world_pos, 1.0);
    var proj = lc.xyz / lc.w;
    if (proj.z > 1.0 || proj.z < 0.0) { return 1.0; }
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 1.0 - (proj.y * 0.5 + 0.5));
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { return 1.0; }
    let bias = max(0.0015 * (1.0 - ndl), 0.0004);
    let texel = SHADOW_TEXEL;
    var sum = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let o = vec2<f32>(f32(dx), f32(dy)) * texel;
            sum = sum + textureSampleCompare(shadow_map, shadow_samp, uv + o, ci, proj.z - bias);
        }
    }
    return sum / 9.0;
}

const PI: f32 = 3.14159265;

fn distribution_ggx(n: vec3<f32>, h: vec3<f32>, rough: f32) -> f32 {
    let a = rough * rough;
    let a2 = a * a;
    let ndh = max(dot(n, h), 0.0);
    let d = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-5);
}
fn geometry_schlick(ndv: f32, rough: f32) -> f32 {
    let r = rough + 1.0;
    let k = (r * r) / 8.0;
    return ndv / (ndv * (1.0 - k) + k);
}
fn geometry_smith(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32) -> f32 {
    return geometry_schlick(max(dot(n, v), 0.0), rough) * geometry_schlick(max(dot(n, l), 0.0), rough);
}
fn fresnel(cos_t: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_t, 0.0, 1.0), 5.0);
}

fn brdf(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, radiance: vec3<f32>, albedo: vec3<f32>, metallic: f32, rough: f32) -> vec3<f32> {
    let h = normalize(v + l);
    let ndl = max(dot(n, l), 0.0);
    if (ndl <= 0.0) { return vec3<f32>(0.0); }
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let ndf = distribution_ggx(n, h, rough);
    let geo = geometry_smith(n, v, l, rough);
    let f = fresnel(max(dot(h, v), 0.0), f0);
    let spec = (ndf * geo * f) / max(4.0 * max(dot(n, v), 0.0) * ndl, 1e-4);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    return (kd * albedo / PI + spec) * radiance * ndl;
}

// Omnidirectional shadow for the key point light: compare the fragment's
// distance to the light against the nearest occluder distance in the cube map.
fn point_shadow(world_pos: vec3<f32>, light_pos: vec3<f32>) -> f32 {
    let dir = world_pos - light_pos;
    let cur = length(dir);
    let stored = textureSample(pcube, pcube_samp, dir).r;
    let bias = 0.08 + cur * 0.02;
    if (cur - bias > stored) { return 0.0; }
    return 1.0;
}

// The point-shadow pass: output distance-to-light into the cube face.
@vertex
fn vs_pshadow(in: VsIn) -> VsOut {
    var local = vec4<f32>(in.pos, 1.0);
    if (obj.params.x > 0.5) {
        let skin = joints.m[in.j.x] * in.w.x + joints.m[in.j.y] * in.w.y
                 + joints.m[in.j.z] * in.w.z + joints.m[in.j.w] * in.w.w;
        local = skin * local;
    }
    let world = obj.model * local;
    var out: VsOut;
    out.clip = pface.vp * world;
    out.world_pos = world.xyz;
    out.world_normal = vec3<f32>(0.0, 1.0, 0.0);
    out.uv = vec2<f32>(0.0);
    out.world_tangent = vec3<f32>(1.0, 0.0, 0.0);
    out.tangent_w = 1.0;
    return out;
}
// Distance-to-light: the one value a cube face stores. Shared by the per-object
// and the instanced fragment stage, the way shade() is shared by the lit ones.
fn pshadow_dist(world_pos: vec3<f32>) -> vec4<f32> {
    let dist = length(world_pos - pface.light_pos.xyz);
    return vec4<f32>(dist, dist, dist, dist);
}
@fragment
fn fs_pshadow(in: VsOut) -> @location(0) vec4<f32> {
    return pshadow_dist(in.world_pos);
}

// Shared lighting: PBR direct (directional + shadow + point lights) + ambient +
// emissive + fog. Used by both the per-object and instanced fragment stages.
fn shade(world_pos: vec3<f32>, n_in: vec3<f32>, albedo: vec3<f32>, alpha: f32, metallic: f32, rough: f32, emissive: vec3<f32>, ao: f32) -> vec4<f32> {
    let n = normalize(n_in);
    let v = normalize(g.cam_pos.xyz - world_pos);
    let ndl = max(dot(n, normalize(g.dir_dir.xyz)), 0.0);
    let shadow = shadow_factor(world_pos, ndl);
    var lo = brdf(n, v, normalize(g.dir_dir.xyz), g.dir_color.rgb * g.dir_dir.w, albedo, metallic, rough) * shadow;
    let count = i32(g.counts.x);
    for (var i = 0; i < count; i = i + 1) {
        let lp = g.lights[i].pos_range.xyz;
        let range = g.lights[i].pos_range.w;
        let to = lp - world_pos;
        let d = length(to);
        let l = to / max(d, 1e-4);
        let att = clamp(1.0 - (d / range), 0.0, 1.0);
        var psh = 1.0;
        if (i == 0 && g.counts.w > 0.5) { psh = point_shadow(world_pos, lp); }
        let radiance = g.lights[i].color_int.rgb * g.lights[i].color_int.w * att * att * psh;
        lo = lo + brdf(n, v, l, radiance, albedo, metallic, rough);
    }
    // Image-based ambient, from the CONVOLVED environment.
    //
    // The diffuse term reads a cosine-weighted hemisphere integral rather than
    // the sky's radiance in one direction: sampling raw put the sun disk
    // (pow(sun, 600) * 3) straight into diffuse, so any surface facing the sun
    // grew a hard bright dot no light in the scene had placed there.
    //
    // The specular term picks its mip from roughness, so a rough surface gets a
    // wide lobe instead of a mirror-sharp sun.
    let amb = g.dir_color.w;
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let ndv = max(dot(n, v), 0.0);
    let irradiance = sh_irradiance(n) * albedo * (1.0 - metallic);
    let env = textureSampleLevel(spec_cube, ibl_samp, reflect(-v, n), rough * SPEC_MIP_MAX).rgb;
    let ambient = (irradiance + env * env_brdf_approx(f0, rough, ndv)) * amb * ao;
    var color = lo + ambient + emissive;
    if (g.fog_color.w > 0.0) {
        let f = clamp(exp(-length(g.cam_pos.xyz - world_pos) * g.fog_color.w), 0.0, 1.0);
        color = mix(g.fog_color.rgb, color, f);
    }
    return vec4<f32>(color, alpha);
}

// One material evaluation, shared by the per-object and the instanced fragment
// stages.
//
// It used to be written twice, and the copies had drifted: the instanced one
// sampled no normal map, no metallic-roughness map and no emissive map, and fed
// `shade` the raw uniform metallic while the per-object one fed the
// texture-modulated value. The same material therefore rendered differently
// depending on which path happened to draw it, which is invisible until two
// copies of one prop sit side by side.
struct Surface {
    albedo: vec4<f32>,
    metallic: f32,
    rough: f32,
    emissive: vec3<f32>,
    normal: vec3<f32>,
};

fn surface_of(uv: vec2<f32>, world_normal: vec3<f32>, world_tangent: vec3<f32>,
              tangent_w: f32, tint: vec4<f32>, offset: vec3<f32>) -> Surface {
    var s: Surface;
    // `offset` is an additive colour OFFSET (not a multiply): it shifts the albedo
    // toward a hue without crushing the other channels to black. Identity is (0,0,0).
    var albedo = vec4<f32>(max(mat.base_color.rgb + offset, vec3<f32>(0.0)), mat.base_color.a) * tint;
    if (mat.flags.x > 0.5) { albedo = albedo * textureSample(base_tex, samp, uv); }
    s.albedo = albedo;

    var metallic = mat.mr.x;
    var rough = mat.mr.y;
    if (mat.flags.z > 0.5) {
        let m = textureSample(mr_tex, samp, uv);
        rough = rough * m.g;
        metallic = metallic * m.b;
    }
    s.metallic = metallic;
    s.rough = clamp(rough, 0.04, 1.0);

    // glTF defines emissive as emissiveFactor * emissiveTexture. This ADDED the
    // texture instead, so the factor could never tint or dim its own map and a
    // material with both was brighter than either described.
    var emissive = mat.emissive.rgb;
    if (mat.flags.w > 0.5) { emissive = emissive * textureSample(emissive_tex, samp, uv).rgb; }
    s.emissive = emissive;

    var n = normalize(world_normal);
    if (mat.flags.y > 0.5) {
        let t = normalize(world_tangent - n * dot(n, world_tangent));
        let b = cross(n, t) * tangent_w;
        let tn = textureSample(normal_tex, samp, uv).xyz * 2.0 - 1.0;
        n = normalize(mat3x3<f32>(t, b, n) * tn);
    }
    s.normal = n;
    return s;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let s = surface_of(in.uv, in.world_normal, in.world_tangent, in.tangent_w,
                       vec4<f32>(1.0), vec3<f32>(obj.params.y, obj.params.z, obj.params.w));
    let n = s.normal;
    var emissive = s.emissive;
    // Energy-shield FIELD: a cyan shell enveloping the whole body (base sheen + Fresnel rim +
    // crackle + scrolling scan bands), not just a thin edge. params2.x = strength, .y = time.
    let shield_str = obj.params2.x;
    if (shield_str > 0.001) {
        let vdir = normalize(g.cam_pos.xyz - in.world_pos);
        let ndotv = max(dot(n, vdir), 0.0);
        // Softer Fresnel (pow 1.8 not 2.5) so the glow spreads off the silhouette, PLUS a base
        // sheen over the whole surface -> an energy FIELD around them, not a hairline rim.
        let fres = pow(1.0 - ndotv, 1.8);
        let tm = obj.params2.y;
        let crackle = 0.5 + 0.5 * sin(in.world_pos.y * 24.0 + tm * 10.0) * sin(in.world_pos.x * 18.0 - tm * 7.0);
        let scan = 0.5 + 0.5 * sin(in.world_pos.y * 9.0 - tm * 3.5);   // scrolling energy bands
        let pulse = 0.8 + 0.2 * sin(tm * 4.0);
        // base fill (0.45) lights the whole body; the Fresnel term brightens the rim on top.
        let field = (0.45 + 1.0 * fres) * (0.65 + 0.35 * crackle) * (0.75 + 0.25 * scan) * pulse;
        emissive = emissive + vec3<f32>(0.3, 0.85, 1.0) * field * shield_str * 4.5;
    }
    // AND THE PER-DRAW FLASH, added as light rather than as albedo. A tint that
    // shifts base_color is multiplied away by a dark texture; this is not.
    emissive = emissive + obj.params3.rgb;
    let ao = textureSample(ao_tex, ao_samp, in.clip.xy / g.screen.xy).r;
    return shade(in.world_pos, n, s.albedo.rgb, s.albedo.a, s.metallic, s.rough, emissive, ao);
}

// Geometry prepass: world normal (rgb) + distance-from-camera (a) for SSAO.
@fragment
fn fs_prepass(in: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(normalize(in.world_normal), length(g.cam_pos.xyz - in.world_pos));
}

// --- instanced (per-instance model matrix + tint) ---
struct InstIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) j: vec4<u32>,
    @location(4) w: vec4<f32>,
    @location(5) tangent: vec4<f32>,
    @location(6) m0: vec4<f32>,
    @location(7) m1: vec4<f32>,
    @location(8) m2: vec4<f32>,
    @location(9) m3: vec4<f32>,
    @location(10) tint: vec4<f32>,
};
struct InstOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) world_pos: vec3<f32>,
    @location(3) tint: vec4<f32>,
    @location(4) world_tangent: vec3<f32>,
    @location(5) tangent_w: f32,
};
@vertex
fn vs_inst(in: InstIn) -> InstOut {
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    let world = model * vec4<f32>(in.pos, 1.0);
    var out: InstOut;
    out.clip = g.view_proj * world;
    out.world_normal = (model * vec4<f32>(in.normal, 0.0)).xyz;
    out.world_tangent = (model * vec4<f32>(in.tangent.xyz, 0.0)).xyz;
    out.tangent_w = in.tangent.w;
    out.uv = in.uv;
    out.world_pos = world.xyz;
    out.tint = in.tint;
    return out;
}
@fragment
fn fs_inst(in: InstOut) -> @location(0) vec4<f32> {
    let s = surface_of(in.uv, in.world_normal, in.world_tangent, in.tangent_w,
                       in.tint, vec3<f32>(0.0));
    let ao = textureSample(ao_tex, ao_samp, in.clip.xy / g.screen.xy).r;
    return shade(in.world_pos, s.normal, s.albedo.rgb, s.albedo.a, s.metallic, s.rough, s.emissive, ao);
}
@fragment
fn fs_prepass_inst(in: InstOut) -> @location(0) vec4<f32> {
    return vec4<f32>(normalize(in.world_normal), length(g.cam_pos.xyz - in.world_pos));
}
@vertex
fn vs_shadow_inst(in: InstIn) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    return csm.vp * (model * vec4<f32>(in.pos, 1.0));
}
// The point-shadow twin of vs_shadow_inst: instanced batches cast into a light's
// cube for the same reason they cast into the cascades.
@vertex
fn vs_pshadow_inst(in: InstIn) -> InstOut {
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    let world = model * vec4<f32>(in.pos, 1.0);
    var out: InstOut;
    out.clip = pface.vp * world;
    out.world_pos = world.xyz;
    // A cube face stores distance, not shading, so the rest of InstOut is unread.
    out.world_normal = vec3<f32>(0.0, 1.0, 0.0);
    out.uv = vec2<f32>(0.0);
    out.tint = vec4<f32>(1.0);
    return out;
}
@fragment
fn fs_pshadow_inst(in: InstOut) -> @location(0) vec4<f32> {
    return pshadow_dist(in.world_pos);
}
"#);
        s
    })
}

// Screen-space ambient occlusion: hemisphere-kernel SSAO from the normal+depth
// prepass, then a box blur. Separate module (fullscreen passes).
/// ssao_wgsl(), with the frame uniform spliced in from its single declaration.
///
/// Composed at runtime rather than with `concat!`, which only takes literals -
/// and the whole point is that this text comes from `frame_uniform!` rather
/// than being written out again here. Built once; shader creation happens at
/// device init, so the allocation is not on any frame path.
fn ssao_wgsl() -> &'static str {
    static SRC: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    SRC.get_or_init(|| {
        let mut s = String::new();
        s.push('\n');
        s.push_str(GLOBALS_WGSL);
        s.push_str(
            r#"@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

struct FsOut { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex
fn vs_fs(@builtin(vertex_index) i: u32) -> FsOut {
    var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    var o: FsOut;
    let xy = p[i];
    o.clip = vec4<f32>(xy, 0.0, 1.0);
    o.uv = vec2<f32>(xy.x * 0.5 + 0.5, 1.0 - (xy.y * 0.5 + 0.5));
    return o;
}

var<private> KERNEL: array<vec3<f32>, 16> = array<vec3<f32>, 16>(
    vec3<f32>(0.05, 0.04, 0.06), vec3<f32>(-0.10, 0.08, 0.10), vec3<f32>(0.12, -0.09, 0.14),
    vec3<f32>(-0.15, -0.12, 0.10), vec3<f32>(0.18, 0.14, 0.20), vec3<f32>(-0.06, 0.22, 0.16),
    vec3<f32>(0.24, -0.06, 0.26), vec3<f32>(-0.28, 0.10, 0.20), vec3<f32>(0.10, 0.30, 0.30),
    vec3<f32>(-0.20, -0.26, 0.28), vec3<f32>(0.34, 0.18, 0.10), vec3<f32>(-0.12, 0.36, 0.34),
    vec3<f32>(0.40, -0.20, 0.30), vec3<f32>(-0.42, -0.10, 0.40), vec3<f32>(0.22, 0.44, 0.40),
    vec3<f32>(-0.30, 0.30, 0.50),
);

@fragment
fn fs_ssao(in: FsOut) -> @location(0) vec4<f32> {
    let data = textureSample(src, samp, in.uv);
    let n = data.xyz;
    let dist = data.w;
    if (dist <= 0.0) { return vec4<f32>(1.0); } // background = unoccluded
    // Reconstruct the world position of this pixel.
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, (1.0 - in.uv.y) * 2.0 - 1.0);
    let far = g.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let ray = normalize(far.xyz / far.w - g.cam_pos.xyz);
    let pos = g.cam_pos.xyz + ray * dist;
    // A randomized tangent frame to rotate the kernel per pixel.
    let rnd = fract(sin(dot(in.uv, vec2<f32>(12.9898, 78.233))) * 43758.5453) * 6.2831853;
    let randv = normalize(vec3<f32>(cos(rnd), sin(rnd), 0.0));
    let t = normalize(randv - n * dot(randv, n));
    let b = cross(n, t);
    let tbn = mat3x3<f32>(t, b, n);
    let radius = 0.7;
    var occ = 0.0;
    for (var i = 0; i < 16; i = i + 1) {
        let sp = pos + (tbn * KERNEL[i]) * radius;
        let clip = g.view_proj * vec4<f32>(sp, 1.0);
        let sndc = clip.xyz / clip.w;
        let suv = vec2<f32>(sndc.x * 0.5 + 0.5, 1.0 - (sndc.y * 0.5 + 0.5));
        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) { continue; }
        let sdist = textureSample(src, samp, suv).w;
        let sample_dist = length(sp - g.cam_pos.xyz);
        if (sdist > 0.0 && sdist < sample_dist - 0.02) {
            occ = occ + smoothstep(0.0, 1.0, radius / max(abs(dist - sdist), 1e-3));
        }
    }
    let ao = clamp(1.0 - occ / 16.0, 0.0, 1.0);
    return vec4<f32>(ao, ao, ao, 1.0);
}

@fragment
fn fs_blur(in: FsOut) -> @location(0) vec4<f32> {
    let dim = vec2<f32>(textureDimensions(src));
    let texel = 1.0 / dim;
    var sum = 0.0;
    for (var y = -2; y <= 1; y = y + 1) {
        for (var x = -2; x <= 1; x = x + 1) {
            sum = sum + textureSample(src, samp, in.uv + vec2<f32>(f32(x), f32(y)) * texel).r;
        }
    }
    let v = sum / 16.0;
    return vec4<f32>(v, v, v, 1.0);
}
"#,
        );
        s
    })
}

#[cfg(test)]
mod frame_uniform_layout {
    use super::*;

    /// What each WGSL type occupies, from the spec's alignment rules.
    ///
    /// Written out rather than derived, deliberately: this is the SPEC side of
    /// the comparison, and deriving it from the Rust types it is checking would
    /// be the two halves of an assertion coming from the same place - the shape
    /// this project keeps finding. These numbers come from the WGSL memory
    /// layout rules, not from this file.
    fn wgsl_size(ty: &str) -> usize {
        match ty {
            "f32" => 4,
            "vec2<f32>" => 8,
            "vec3<f32>" => 12,
            "vec4<f32>" => 16,
            "mat4x4<f32>" => 64,
            "array<mat4x4<f32>, 4>" => 256,
            other => panic!(
                "no WGSL size recorded for `{other}` - add it here, from the                  layout rules, before using it in frame_uniform!"
            ),
        }
    }

    #[test]
    fn every_field_pairs_a_wgsl_type_with_a_rust_type_of_the_same_size() {
        for (name, wty, rust_size) in GLOBALS_FIELDS {
            assert_eq!(
                wgsl_size(wty),
                *rust_size,
                "field `{name}` is declared `{wty}` to the GPU ({} bytes) and                  {rust_size} bytes to the CPU. Every field after it reads from                  the wrong offset, and wgpu validates the binding rather than                  the offsets, so nothing else would report it.",
                wgsl_size(wty)
            );
        }
    }

    #[test]
    fn the_whole_uniform_is_the_size_both_sides_think_it_is() {
        let fields: usize = GLOBALS_FIELDS.iter().map(|(_, w, _)| wgsl_size(w)).sum();
        // Plus the light array: two vec4 per light.
        let want = fields + MAX_LIGHTS * 32;
        assert_eq!(
            core::mem::size_of::<GlobalsU>(),
            want,
            "the Rust uniform is {} bytes and the WGSL declaration describes              {want}. Something is padded on one side and not the other.",
            core::mem::size_of::<GlobalsU>()
        );
    }

    /// The generated WGSL says what the field list says, in order.
    #[test]
    fn the_generated_wgsl_declares_every_field_in_order() {
        let mut at = 0usize;
        for (name, wty, _) in GLOBALS_FIELDS {
            let decl = format!("{name}: {wty},");
            let found = GLOBALS_WGSL[at..].find(&decl).unwrap_or_else(|| {
                panic!(
                    "`{decl}` missing from the generated WGSL, or out of order:
{GLOBALS_WGSL}"
                )
            });
            at += found + decl.len();
        }
        assert!(
            GLOBALS_WGSL.contains(&format!("array<PointLight, {MAX_LIGHTS}>")),
            "the light array length in the WGSL is not MAX_LIGHTS:
{GLOBALS_WGSL}"
        );
    }

    /// The skinning array is as long as the buffer that feeds it.
    ///
    /// `MAX_JOINTS` sizes the real uniform through `JOINT_BYTES`, and the shader
    /// declared its array with a hand-written `128`. Two numbers that had to
    /// agree with nothing making them: raise the constant and the buffer grows
    /// while the shader keeps indexing 128, which wgpu accepts because
    /// `min_binding_size` only asks that the buffer be big ENOUGH. It compiles,
    /// validates and draws, and every joint past 127 quietly stops animating.
    ///
    /// This assertion is only worth anything because it was watched to FAIL:
    /// with the literal still in place and `MAX_JOINTS` moved off 128 it
    /// reported `the joints array length in the WGSL is not MAX_JOINTS`, and
    /// with the declaration generated the same perturbation leaves it green.
    #[test]
    fn the_joints_array_is_as_long_as_max_joints() {
        assert!(
            shader().contains(&format!("array<mat4x4<f32>, {MAX_JOINTS}>")),
            "the joints array length in the WGSL is not MAX_JOINTS ({MAX_JOINTS})"
        );
    }
}

#[cfg(test)]
mod world_depth_rule {
    use super::*;

    fn draw(viewmodel: bool) -> DrawCmd {
        // The keys are never dereferenced by the rule under test; generation 1,
        // index 0 is simply a well-formed one. Spelled out per field rather than
        // through a helper because each is a Key over a different type.
        const WELL_FORMED: i64 = 1 << 32;
        DrawCmd {
            mesh: aurora_slot::Key::from_i64(WELL_FORMED).expect("generation 1 is well formed"),
            material: aurora_slot::Key::from_i64(WELL_FORMED).expect("generation 1 is well formed"),
            model: Mat4::IDENTITY,
            joints: None,
            tint: [1.0; 3],
            shield: [0.0; 2],
            flash: [0.0; 3],
            viewmodel,
        }
    }

    /// The rule itself. A viewmodel sits centimetres from the camera in world
    /// space, so any depth-only pass that rasterizes it finds it occluding
    /// nearly everything behind it.
    #[test]
    fn a_viewmodel_is_not_world_geometry() {
        assert!(
            !is_world_geometry(&draw(true)),
            "a viewmodel entered a depth-only pass: it would cast its own silhouette \
             into the shadow map, the AO, or a point light's cube"
        );
        assert!(
            is_world_geometry(&draw(false)),
            "an ordinary draw was excluded from the depth passes, so it would cast no shadow"
        );
    }

    /// And the rule has exactly ONE enforcement site.
    ///
    /// This is the check that would have caught the original defect, which no
    /// test could: the rule was CORRECT in both places it was written and simply
    /// absent from the third pass. A count of the sites sees an absence; an
    /// assertion about behaviour at a site cannot.
    #[test]
    fn the_viewmodel_rule_is_enforced_in_exactly_one_place() {
        let src = include_str!("render.rs");
        // Comments come out first: the rule's own doc comment and this test's
        // explanation both discuss the field, and a source rule that trips over
        // the prose explaining it is a rule nobody keeps. Truncating at `//`
        // also drops WGSL comments inside the shader string, which can only
        // remove text that is already commentary.
        let code = src
            .lines()
            .map(|l| l.find("//").map_or(l, |i| &l[..i]))
            .collect::<Vec<_>>()
            .join("\n");
        // Assembled rather than written out, and this is not a style choice: as a
        // literal, the needle occurs in this very file and the scan counts
        // ITSELF. Measured - the first run of this test reported 2 sites and
        // named the second one here. Stripping comments is not enough for a rule
        // that reads its own source; it must also not be quotable in it.
        let needle = format!(".{}", "viewmodel");
        let sites = code.matches(&needle).count();
        assert_eq!(
            sites, 1,
            "the `viewmodel` field is read at {sites} places in render.rs, and it must be read \
             only by is_world_geometry. A depth-only pass that tests the field itself is a second \
             copy of the rule - which is exactly how the point-shadow cube came to be missing it. \
             Call draw_world_depth instead."
        );
    }
}
