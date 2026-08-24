//! A high-level scene: a registry of drawable models (file-loaded or primitive),
//! per-model animation players, and a camera, on top of [`Renderer3D`]. This is
//! the surface the engine/runtime drives; it owns no device and borrows one per
//! call so the same scene renders offscreen or to the window.

use std::sync::Arc;

use glam::{Mat4, Vec3};

use crate::anim::{AnimPlayer, JointMask};
use crate::mesh::MeshData;
// Resolving a name against a model's clip or joint names is ONE rule, and it lives
// with the asset format beside the other name rules (`names_match`, the motion-root
// test). The renderer used to keep its own copy that stripped only `|` while the
// asset side stripped `:` too, and a comment there claimed the two agreed. They did
// not, so a `mixamorig:` bone resolved here and nowhere else.
use crate::model::{find_name, Model};
use crate::render::{MaterialDesc, MaterialId, MeshId, Renderer3D, TexSrc};
use aurora_slot::{Key, SlotMap};

/// The builtin ABI answers "which index" with -1 for "no such thing", so the two
/// lookups below convert at the boundary rather than each writing the rule again.
fn index_or_missing(found: Option<usize>) -> i64 {
    found.map_or(-1, |i| i as i64)
}

/// A stable identifier for a skeleton's joint layout.
///
/// Two skeletons that agree on joint names in the same order are interchangeable
/// as a rebinding target, so parts bound to either can share one GPU upload. The
/// names are what a rebind matches on, so they are what the identity is built
/// from - a hash rather than the names themselves, because this ends up inside a
/// cache key and a fifty-bone rig would otherwise make it enormous.
fn skeleton_fingerprint(skel: &crate::model::Skeleton) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for j in &skel.joints {
        j.name.hash(&mut h);
    }
    h.finish()
}

/// A path folded into a cache key, so the same clip file retargeted from two
/// different rigs cannot collide on one entry.
fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}

/// The heavy half of a drawable: uploaded GPU meshes and materials, plus the parsed
/// model (skeleton, clips, CPU mesh data). SHARED between every handle that loaded the
/// same file, and reference-counted so the last handle to go frees the GPU memory.
///
/// This split exists because animation state is per-handle but GPU data is not, and
/// conflating them made loading the same file N times cost N uploads. A horde of 24
/// bodies over 5 distinct models needs 24 animation players and 5 uploads; before this
/// it did 24 uploads and spent about 4.7 GB of VRAM to do it, which is more than a
/// second copy of the game could fit on an 8 GB card.
struct Asset {
    prims: Vec<(MeshId, MaterialId)>,
    /// SHARED with the parsed-model cache and with every other asset built from
    /// the same file. Two assets differ when their MATERIALS differ; the
    /// geometry, skeleton and clips behind them are the same parse.
    model: Option<Arc<Model>>,
    skinned: bool,
    /// Axis-aligned bounds of the whole asset in model space, as
    /// `[min_x, min_y, min_z, max_x, max_y, max_z]`. Computed once here because the
    /// CPU-side vertices are only in hand while the asset is being built - after
    /// upload the mesh lives on the GPU and nothing can measure it again.
    bounds: [f32; 6],
    /// The file this came from, and the key it is cached under. `None` for a primitive
    /// built in code, which is cheap and never shared.
    path: Option<String>,
    /// The key the PARSE behind this asset is cached under, when it came from
    /// one. Carried so that freeing the last asset built from a file also
    /// releases the parse - otherwise the parsed-model cache is a store that
    /// only ever grows, which is fine for a game with a fixed set of art and
    /// wrong for one that streams a world.
    model_key: Option<String>,
}

/// One drawable: a shared [`Asset`] plus the state that must NOT be shared - where this
/// particular body is in its animation, and which of its joints are hidden.
struct Renderable {
    asset: Arc<Asset>,
    player: AnimPlayer,
    /// Which skin joints to HIDE: their skinning matrix is collapsed before drawing, so
    /// geometry weighted to them shrinks to the bone (used for first-person arms - hide the
    /// torso/head/legs so only the arms render). Empty = show all.
    ///
    /// A [`JointMask`] rather than a `u64`, because a rig is as wide as its
    /// author made it: the 64-bit mask silently ignored joint 64 and up, and
    /// Mixamo's full-finger rig has 65.
    hidden_joints: JointMask,
}

struct Camera {
    eye: Vec3,
    target: Vec3,
    up: Vec3,
    /// View roll about the forward axis, in radians (camera banking).
    roll: f32,
    fov_y: f32,
    near: f32,
    far: f32,
}

/// Internal handle to a scene item. Aurora programs hold the `i64` form (see
/// [`Key::to_i64`]); nothing outside this module ever sees the typed key.
type ItemId = Key<Renderable>;

pub struct Scene {
    pub renderer: Renderer3D,
    /// Registered drawables, generation-tagged: [`Scene::free_model`] releases
    /// an item's GPU meshes and materials and invalidates its handle, and a
    /// later load reusing that slot cannot be reached by the old handle.
    items: SlotMap<Renderable>,
    /// Path-keyed asset cache. One entry per distinct model FILE, holding the only other
    /// reference besides the live handles, so a file loaded twice is uploaded once.
    assets: std::collections::HashMap<String, Arc<Asset>>,
    cam: Camera,
    size: (u32, u32),
    clear: [f32; 4],
    /// The heightmap terrain, if one has been loaded. It sits beside the items
    /// rather than being one of them, because its geometry is re-chosen each
    /// frame from the camera this scene already owns.
    terrain: Option<crate::terrain::TerrainRender>,
    /// Albedo the terrain is built with.
    terrain_color: [f32; 3],
    /// Atlases to attach by material name when a loaded primitive carries no
    /// texture of its own, and a counter that changes whenever this table does.
    ///
    /// A stylised pack ships meshes with no texture bound and one shared atlas
    /// per cast, identified by the material name every mesh in the pack uses.
    /// There is nothing in the file to resolve, so the game supplies the mapping
    /// once and every later load picks it up.
    ///
    /// The counter is part of the asset cache key. Without it, a file loaded
    /// before an atlas was registered would be handed straight back afterwards,
    /// still untextured, with nothing to indicate why.
    material_textures: std::collections::HashMap<String, String>,
    /// Clip libraries already read and retargeted, keyed on the file and the
    /// SKELETON they were retargeted onto.
    ///
    /// Both are what the work depends on, and neither varies across a cast that
    /// shares a rig - which is the only situation a shared animation library
    /// makes sense in. Poly Souls loads 43 clip files onto each of five bodies
    /// in one room, and before this the last four characters paid for 172 full
    /// FBX parses to produce results identical to the first character's.
    ///
    /// Held as `Arc` so the hit is a refcount rather than a copy; the clips are
    /// then cloned into the model that asked, because a `Model` owns its clips
    /// and samples them by index.
    clip_cache: std::collections::HashMap<(String, u64), Arc<Vec<crate::model::Clip>>>,
    /// Files already PARSED, keyed on everything that changes the parse - the
    /// path, the skeleton it was rebound to, the moveset gathered into it - and
    /// deliberately NOT on the material bindings in force at the time.
    ///
    /// Which texture a material names cannot change a mesh's vertices, and the
    /// asset key includes the binding generation because the uploaded MATERIALS
    /// do depend on it. Keying the parse the same way meant a room re-read files
    /// it already had in memory: measured on Poly Souls' bailey, 244 loads of
    /// 105 distinct files. Half of those are `assets::textured_mesh`, which
    /// loads a file to read its material names off it, binds them, and loads it
    /// again - a game-side workaround for exactly this, and one that costs
    /// nothing now.
    models: std::collections::HashMap<String, Arc<Model>>,
    material_generation: u64,
    /// How many models have been registered by [`Scene::add_model`]; its cache
    /// keys are drawn from it, because a code-built model is not a file and has
    /// no name to be cached under.
    built_models: u64,
    /// Post-process the presentation applies over this scene (blur backdrop,
    /// speed lines, damage/overclock feedback).
    ///
    /// It lives HERE, on the thing being rendered, rather than in the window -
    /// because both the window and an offscreen capture render this scene and
    /// both must apply the same overlays. Keeping the parameters in the window
    /// is what made `r3d_capture` composite nothing at all while the live frame
    /// composited five passes.
    postfx: crate::postfx::PostFxParams,
    /// The GPU side of the post-process, one entry per target colour format the
    /// scene has been presented to. Built on first use; see
    /// [`Scene::postfx_index`].
    postfx_gpu: Vec<crate::postfx::PostFx>,
    /// How many calls have been refused because an index or a handle named
    /// nothing, and the distinct complaints already printed. See
    /// [`Scene::refuse`].
    refusals: std::cell::Cell<u64>,
    /// One-entry memo for [`Scene::project`], keyed on everything the answer
    /// depends on: the view-projection, the point, and the framebuffer size.
    ///
    /// `r3d_screen_x`, `r3d_screen_y` and `r3d_screen_ok` are three builtins
    /// asking one question about one point, and each of them used to do a full
    /// projection. Keying on the inputs rather than on a "camera has moved"
    /// flag means the memo cannot go stale - there is no second fact that has to
    /// be kept in step with the first.
    screen_memo: std::cell::Cell<Option<ScreenMemo>>,
    complained: std::cell::RefCell<std::collections::HashSet<u64>>,
}

/// Would binding `material` to `texture` change the table?
///
/// Split out from `set_material_texture` so the rule can be tested: a `Scene`
/// needs a real GPU device to construct, and the only symptom of getting this
/// wrong is memory, which no assertion about a picture can see.
fn binding_changes(
    table: &std::collections::HashMap<String, String>,
    material: &str,
    texture: &str,
) -> bool {
    table.get(material).map(String::as_str) != Some(texture)
}

impl Scene {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        w: u32,
        h: u32,
        samples: u32,
    ) -> Scene {
        let mut s = Scene {
            renderer: Renderer3D::new(device, queue, format, w, h, samples),
            items: SlotMap::new(),
            assets: std::collections::HashMap::new(),
            cam: Camera {
                eye: Vec3::new(0.0, 2.0, 6.0),
                target: Vec3::ZERO,
                up: Vec3::Y,
                roll: 0.0,
                fov_y: 60f32.to_radians(),
                near: 0.05,
                far: 500.0,
            },
            size: (w.max(1), h.max(1)),
            clear: [0.05, 0.06, 0.09, 1.0],
            terrain: None,
            terrain_color: [0.32, 0.40, 0.24],
            material_textures: std::collections::HashMap::new(),
            clip_cache: std::collections::HashMap::new(),
            models: std::collections::HashMap::new(),
            material_generation: 0,
            built_models: 0,
            postfx: crate::postfx::PostFxParams::default(),
            postfx_gpu: Vec::new(),
            refusals: std::cell::Cell::new(0),
            screen_memo: std::cell::Cell::new(None),
            complained: std::cell::RefCell::new(std::collections::HashSet::new()),
        };
        s.update_camera();
        s.renderer
            .set_light(Vec3::new(0.4, 1.0, 0.3), Vec3::ONE, 0.25);
        s
    }

    pub fn resize(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        if w > 0 && h > 0 {
            self.size = (w, h);
            self.renderer.resize(device, w, h);
            self.update_camera();
        }
    }

    fn update_camera(&mut self) {
        let aspect = self.size.0 as f32 / self.size.1.max(1) as f32;
        let proj = crate::perspective(self.cam.fov_y, aspect, self.cam.near, self.cam.far);
        // Bank the camera by rolling the up vector about the forward axis. Forward
        // is unchanged, so the centre of the screen still aims where you look.
        let fwd = (self.cam.target - self.cam.eye).normalize_or_zero();
        let up = if self.cam.roll.abs() > 1e-5 && fwd.length_squared() > 0.0 {
            glam::Quat::from_axis_angle(fwd, self.cam.roll) * self.cam.up
        } else {
            self.cam.up
        };
        let view = crate::look_at(self.cam.eye, self.cam.target, up);
        self.renderer.set_camera(proj * view, self.cam.eye);
    }

    /// Set the camera roll (banking) in radians; applied on the next camera update.
    pub fn set_camera_roll(&mut self, roll: f32) {
        self.cam.roll = roll;
        self.update_camera();
    }

    pub fn set_camera(&mut self, eye: Vec3, target: Vec3, fov_deg: f32) {
        self.cam.eye = eye;
        self.cam.target = target;
        self.cam.fov_y = crate::fov_radians(fov_deg);
        self.update_camera();
    }

    pub fn set_light(&mut self, dir: Vec3, color: Vec3, ambient: f32) {
        self.renderer.set_light(dir, color, ambient);
    }

    pub fn set_fog(&mut self, color: Vec3, density: f32) {
        self.renderer.set_fog(color, density);
    }
    pub fn set_sky(&mut self, on: bool, top: Vec3, horizon: Vec3) {
        self.renderer.set_sky(on, top, horizon);
    }
    pub fn set_shadows(&mut self, on: bool) {
        self.renderer.set_shadows(on);
    }
    pub fn set_ssao(&mut self, on: bool) {
        self.renderer.set_ssao(on);
    }
    pub fn set_bloom(&mut self, strength: f32, threshold: f32) {
        self.renderer.set_bloom(strength, threshold);
    }
    pub fn set_exposure(&mut self, e: f32) {
        self.renderer.set_exposure(e);
    }
    pub fn set_point_shadows(&mut self, on: bool) {
        self.renderer.set_point_shadows(on);
    }
    pub fn set_viewmodel(&mut self, on: bool) {
        self.renderer.set_viewmodel(on);
    }
    pub fn clear_point_lights(&mut self) {
        self.renderer.clear_point_lights();
    }
    pub fn add_point_light(&mut self, pos: Vec3, color: Vec3, range: f32, intensity: f32) {
        self.renderer.add_point_light(pos, color, range, intensity);
    }

    pub fn set_clear(&mut self, r: f32, g: f32, b: f32) {
        self.clear = [r, g, b, 1.0];
    }

    /// The current clear color (offscreen capture renders with the same
    /// background the live window would).
    pub fn clear_color(&self) -> [f32; 4] {
        self.clear
    }

    /// Load a model file (glTF/GLB/OBJ). Returns a handle or -1 on failure.
    ///
    /// Loading the SAME file again is cheap: the parsed model and its uploaded meshes and
    /// materials are shared, and only a fresh animation player is created. So the natural
    /// way to write a horde - one handle per body, so each animates independently - costs
    /// one upload per distinct file instead of one per body.
    pub fn load_model(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, path: &str) -> i64 {
        self.load_model_inner(device, queue, path, None, &[], &[], &[])
    }

    /// Load a character together with a moveset gathered from separate files.
    ///
    /// An animation library ships one clip per file, authored against a rig that
    /// is not this character's, so each is retargeted onto this model's skeleton
    /// by bone name as it is read (see `Clip::retarget`). `rename` maps source
    /// bone names to this skeleton's; bones whose names already agree need no
    /// entry.
    ///
    /// Clips are gathered at load rather than attached afterwards because an
    /// uploaded asset is shared between every handle that loaded the same file.
    /// Mutating one later would silently rewrite the moveset of every character
    /// already drawing from it.
    ///
    /// Clips land in the order given, so `clip_index` and `anim_play` can address
    /// them by name.
    /// `translate` names the bones allowed to take translation from a clip -
    /// normally just the root or the hips. Every other bone keeps this
    /// skeleton's own offsets, because a clip-only export carries none of its
    /// own and copying its zeroes collapses the body onto its hip.
    pub fn load_character(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        path: &str,
        clips: &[(&str, &str)],
        rename: &[(&str, &str)],
        translate: &[&str],
    ) -> i64 {
        self.load_model_inner(device, queue, path, None, clips, rename, translate)
    }

    /// Load `path` as a part of `host`'s body: its skinning is rebound onto the
    /// host's skeleton by bone name, so [`Scene::draw_skinned`] can drive it from
    /// the host's pose.
    ///
    /// This is how a modular character is assembled. Each part is authored as its
    /// own file with its own private joint list, so its vertices mean nothing
    /// against another skeleton until they are renumbered. Once rebound, a dozen
    /// parts share one pose evaluation and animate as a single body.
    ///
    /// Returns -1 if the host has no skeleton, or if the part cannot be rebound
    /// onto it - a joint it deforms with that the host lacks, or one they disagree
    /// about at bind time. Refusing here is deliberate: the alternative is a part
    /// silently skinned to the wrong body, which shows up as a seam that opens
    /// only in some poses.
    pub fn load_part(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        path: &str,
        host: i64,
    ) -> i64 {
        let Some(skeleton) = self
            .item(host)
            .and_then(|r| r.asset.model.as_ref())
            .and_then(|m| m.skeleton.as_ref())
            .cloned()
        else {
            eprintln!("aurora: load_part: host {host} has no skeleton");
            return -1;
        };
        self.load_model_inner(device, queue, path, Some(&skeleton), &[], &[], &[])
    }

    /// Attach `texture` to any primitive whose material is named `material` and
    /// that carries no texture of its own.
    ///
    /// Stylised packs ship meshes with no texture bound and one shared atlas for
    /// the whole cast, identified by the material name every mesh in the pack
    /// uses. There is nothing in the file to resolve, so the game states the
    /// mapping once and every load after this picks it up.
    ///
    /// Applies to future loads. Models already uploaded keep the material they
    /// were built with, because the texture is baked into the GPU material at
    /// upload; call this before loading the cast.
    pub fn set_material_texture(&mut self, material: &str, texture: &str) {
        // Rebinding a material to the texture it ALREADY has changes nothing,
        // and must not bump the generation.
        //
        // That number is part of the asset cache key (see `load_model_inner`),
        // so bumping it throws away every uploaded mesh: the next load of a file
        // already in memory re-reads it from disk and uploads it again. The
        // caller is not doing anything odd - a game binds its atlas before
        // loading art, and the same atlas for every mesh in a pack, so an
        // unchanged rebind is the COMMON case rather than a strange one.
        //
        // Poly Souls stages a room by binding the pack atlas and loading its
        // walls, props and buildings. Every staging bumped the generation and
        // re-uploaded the lot, so a doorway that re-stages on each trip between
        // two rooms leaked a whole room's textures per trip and `melee`, which
        // stages four times, died in `Device::create_texture` with "Not enough
        // memory left" while twenty gigabytes of system RAM sat free.
        if !binding_changes(&self.material_textures, material, texture) {
            return;
        }
        self.material_textures
            .insert(material.to_string(), texture.to_string());
        self.material_generation += 1;
    }

    /// What the loaded art COSTS, so a check can assert on it.
    ///
    /// Standing a room up is the single largest allocation a game makes and the
    /// only symptom of getting it wrong is memory - a scene that uploads forty
    /// copies of one atlas renders exactly like a scene that uploads one. These
    /// existed inside the renderer, their doc comments said a growing gap
    /// between them was the signature of a leak, and nothing outside could read
    /// them, so no check in any game could ever assert it.
    pub fn mesh_bytes(&self) -> u64 {
        self.renderer.mesh_bytes()
    }
    pub fn mesh_count(&self) -> usize {
        self.renderer.mesh_count()
    }
    pub fn mesh_slot_count(&self) -> usize {
        self.renderer.mesh_slot_count()
    }
    pub fn texture_bytes(&self) -> u64 {
        self.renderer.tex_bytes()
    }
    pub fn texture_count(&self) -> usize {
        self.renderer.tex_count()
    }

    /// How many times the material table has actually CHANGED.
    ///
    /// Exposed so a test can assert that a redundant rebind does not move it -
    /// the whole point of the guard above, and invisible from the outside
    /// otherwise, because the only symptom is memory.
    pub fn material_generation(&self) -> u64 {
        self.material_generation
    }

    // The parameter list mirrors this call's row in `aurora-abi`, which is the
    // single source of truth for its signature; grouping the arguments would
    // break the 1:1 correspondence the table is built on.
    #[allow(clippy::too_many_arguments)]
    fn load_model_inner(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        path: &str,
        rebind: Option<&crate::model::Skeleton>,
        clips: &[(&str, &str)],
        rename: &[(&str, &str)],
        translate: &[&str],
    ) -> i64 {
        // A rebound part is different GPU data from the same file loaded plainly,
        // so it cannot share a cache entry with it. Keying on the target's joint
        // names keeps one upload per (file, skeleton) pair, which is what a cast
        // sharing one rig actually wants: every character rebinds a part to the
        // same skeleton and uploads it once between them.
        // The key names everything that changes what gets uploaded: which file,
        // which skeleton it was bound to, which atlases were registered, and
        // which moveset was gathered into it.
        // TWO keys, because two different things are being cached.
        //
        // `model_key` names everything that changes the PARSE: the file, the
        // skeleton it was rebound to, the moveset gathered into it. `key` adds
        // the material binding generation, because the uploaded materials do
        // depend on which atlas was bound when they were built - but a mesh's
        // vertices do not, and keying the parse on the generation too made a
        // room re-read files it already had in memory.
        let mut model_key = Scene::asset_key(path);
        if let Some(skel) = rebind {
            model_key.push_str(&format!("#bound:{}", skeleton_fingerprint(skel)));
        }
        if !clips.is_empty() {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            clips.hash(&mut h);
            rename.hash(&mut h);
            model_key.push_str(&format!("#clips:{}", h.finish()));
        }
        let key = format!("{model_key}#m{}", self.material_generation);
        if let Some(asset) = self.assets.get(&key) {
            return self
                .items
                .insert(Renderable {
                    asset: Arc::clone(asset),
                    player: AnimPlayer::new(),
                    hidden_joints: JointMask::new(),
                })
                .to_i64();
        }
        // Already parsed under a different set of bindings: reuse it whole.
        if let Some(m) = self.models.get(&model_key) {
            let m = Arc::clone(m);
            return self.upload_model(device, queue, key, model_key, m);
        }
        let mut model = match Model::load(path) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("aurora: {e}");
                return -1;
            }
        };
        if let Some(target) = rebind {
            // Tolerance in metres. Loose enough to absorb the rounding of a bind
            // matrix through an exporter, tight enough that a genuinely different
            // bind pose - a part built for another body - is still refused.
            if let Err(e) = model.rebind_skin(target, 1e-3) {
                eprintln!("aurora: cannot bind {path} to this skeleton: {e}");
                return -1;
            }
        }
        // Gather the moveset before the asset is built. A clip file that fails to
        // load is reported and skipped: one bad export in a library of hundreds
        // should cost that clip, not the character.
        //
        // The reference rig is loaded once for the whole library. Clip files ship
        // no usable rest pose of their own, and a joint's local rotation means
        // nothing without the rest orientation it was authored from.
        if !clips.is_empty() {
            self.gather_clips(&mut model, clips, rename, translate);
        }
        let handle = self.upload_model(device, queue, key, model_key.clone(), Arc::new(model));
        self.drop_uploaded_pixels(&model_key);
        handle
    }

    /// Let go of decoded texture pixels once they are on the GPU.
    ///
    /// A model's embedded textures are needed exactly once, to build its
    /// materials. After that they are megabytes of dead weight held for as long
    /// as the asset is cached - and a Synty castle module carries a 4096 x 4096
    /// one, 64 MiB decoded. A room made of dozens of them is where a bailey's
    /// two gigabytes went, and the bake made it visible: a 1 MiB source file
    /// wrote a 72 MiB baked one, which is the same pixels on disk.
    ///
    /// Safe because the upload NAMED them (see `TexSrc::Keyed`): the renderer
    /// holds the GPU texture under that name for the life of the process, so the
    /// same model uploaded again under different material bindings finds it
    /// without needing the pixels back.
    ///
    /// The vertices are kept. Those are still read - a trimesh collider is built
    /// from them long after the mesh is on the GPU.
    fn drop_uploaded_pixels(&mut self, model_key: &str) {
        let Some(m) = self.models.get_mut(model_key) else {
            return;
        };
        // The only holders are this cache and the asset just built, and the
        // asset never reads them again. Anything else means somebody is holding
        // the model mid-load, and then leaving the pixels alone is the safe
        // answer rather than the clever one.
        let Some(m) = Arc::get_mut(m) else { return };
        // EMPTIED, not removed. "There is a texture here" and "there is none"
        // are different facts and the second upload needs the first one - a
        // primitive that never had a texture takes the flat default, and one
        // whose pixels are gone must still ask for the image that is on the GPU
        // under its name.
        fn empty(t: &mut Option<crate::model::Tex>) {
            if let Some((px, _, _)) = t.as_mut() {
                px.clear();
                px.shrink_to_fit();
            }
        }
        for p in m.primitives.iter_mut() {
            empty(&mut p.texture);
            empty(&mut p.normal_tex);
            empty(&mut p.mr_tex);
            empty(&mut p.emissive_tex);
        }
    }

    /// Read a moveset onto `model`'s skeleton, reusing anything already read.
    ///
    /// The reference rig is loaded once for the whole library: clip files ship no
    /// usable rest pose of their own, and a joint's local rotation means nothing
    /// without the rest orientation it was authored from. It is loaded only when
    /// something is actually missing from the cache, because a cast that shares a
    /// rig needs it exactly once for the whole process.
    ///
    /// A clip file that fails is reported and skipped: one bad export in a
    /// library of hundreds should cost that clip, not the character.
    /// Each clip carries the rig it was AUTHORED on, because a body's moveset
    /// can come from more than one pack and a clip retargeted from the wrong
    /// rest pose does not fail - it lands, silently, with the limbs in the wrong
    /// places. Poly-souls measured exactly that: a drink gesture from a second
    /// pack brought the hand within 0.76m of the head where an idle that is not
    /// drinking at all manages 0.85m.
    ///
    /// The rest skeletons are loaded once each and shared across the clips that
    /// name them, so a moveset of hundreds from two packs reads two rigs.
    fn gather_clips(
        &mut self,
        model: &mut Model,
        clips: &[(&str, &str)],
        rename: &[(&str, &str)],
        translate: &[&str],
    ) {
        let Some(target) = model.skeleton.clone() else {
            eprintln!("aurora: cannot add clips to a model with no skeleton");
            return;
        };
        let rig = skeleton_fingerprint(&target);
        let mut rests: std::collections::HashMap<String, Option<crate::model::Skeleton>> =
            std::collections::HashMap::new();
        for (clip, source_rest) in clips {
            let ck = ((*clip).to_string(), rig ^ fnv1a(source_rest));
            let got = match self.clip_cache.get(&ck) {
                Some(c) => Arc::clone(c),
                None => {
                    let rest = rests.entry((*source_rest).to_string()).or_insert_with(|| {
                        match crate::model::Model::load_skeleton(source_rest) {
                            Ok(r) => Some(r),
                            Err(e) => {
                                eprintln!("aurora: no retargeting reference rig: {e}");
                                None
                            }
                        }
                    });
                    let Some(rest) = rest.as_ref() else { continue };
                    // Parsed through the shared model cache, so a clip file is
                    // READ once however many rigs retarget it. A modular cast
                    // has several rigs - a body of fewer parts carries fewer
                    // bones - so the retarget cache above genuinely misses
                    // across characters while the parse behind it never should.
                    let Some(library) = self.parsed(clip) else {
                        continue;
                    };
                    match crate::model::retarget_clips_from(
                        &library, clip, rest, &target, rename, translate,
                    ) {
                        Ok(cs) => {
                            let cs = Arc::new(cs);
                            self.clip_cache.insert(ck, Arc::clone(&cs));
                            cs
                        }
                        Err(e) => {
                            eprintln!("aurora: {e}");
                            continue;
                        }
                    }
                }
            };
            model.clips.extend(got.iter().cloned());
        }
    }

    /// A parsed model from the shared cache, reading the file only on a miss.
    ///
    /// Keyed on the path alone: this is the raw parse, before any rebinding or
    /// moveset, so nothing about who wants it can change what comes back.
    fn parsed(&mut self, path: &str) -> Option<Arc<Model>> {
        let key = Scene::asset_key(path);
        if let Some(m) = self.models.get(&key) {
            return Some(Arc::clone(m));
        }
        match Model::load(path) {
            Ok(m) => {
                let m = Arc::new(m);
                self.models.insert(key, Arc::clone(&m));
                Some(m)
            }
            Err(e) => {
                eprintln!("aurora: {e}");
                None
            }
        }
    }

    /// Upload a finished [`Model`] as a cached asset and return a handle to it.
    ///
    /// Split from the loading above because a model does not have to come from a
    /// single file: a modular character is assembled from a dozen of them and
    /// arrives here already merged. Everything past this point - atlases,
    /// materials, bounds, caching - is the same work either way, and keeping one
    /// copy of it means an assembled body cannot drift from a loaded one in how
    /// its art is resolved.
    fn upload_model(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: String,
        model_key: String,
        model: Arc<Model>,
    ) -> i64 {
        // The parse is cached HERE, at the one place every load funnels through,
        // so no caller can build an asset whose model is not in the cache - and
        // `drop_uploaded_pixels` can then find it by the same key.
        self.models.insert(model_key.clone(), Arc::clone(&model));
        // An atlas is NAMED here, not decoded here.
        //
        // This used to read and decode the file - once per material NAME, which
        // is the thing that varies - and hand the pixels to `add_material`,
        // which then uploaded its own GPU texture from each copy. A Synty pack
        // gives every mesh its own material name (Wall71, lambert179, Wall73)
        // and points all of them at one 4096 x 4096 atlas, so a room decoded
        // 64 MiB of RGBA per name and uploaded it per primitive. One courtyard
        // cost 4.3 GB.
        //
        // The renderer now holds one texture per (file, colour space) for the
        // whole process and reads the file only when it does not already have
        // it - so the second room that uses a pack pays nothing at all, and the
        // decode does not happen either. See `TexSrc`.
        // Owned, because the loop below takes `&mut self.renderer` and cannot
        // also hold a borrow of `self.material_textures`.
        let atlas_file: std::collections::HashMap<String, String> = model
            .primitives
            .iter()
            .filter(|p| p.texture.is_none() && !p.material.is_empty())
            .filter_map(|p| {
                self.material_textures
                    .get(p.material.as_str())
                    .map(|f| (p.material.clone(), f.clone()))
            })
            .collect();

        // A NAME for every embedded texture, made from the asset it belongs to
        // and where in it the texture sits. Stable across uploads of the same
        // model, which is the whole point: the second upload names it and needs
        // no pixels.
        let keys: Vec<(String, String, String, String)> = (0..model.primitives.len())
            .map(|i| {
                (
                    format!("{model_key}#p{i}.base"),
                    format!("{model_key}#p{i}.normal"),
                    format!("{model_key}#p{i}.mr"),
                    format!("{model_key}#p{i}.emissive"),
                )
            })
            .collect();
        // A primitive with NO texture and one whose pixels have been dropped are
        // different things and must stay different: the first wants the flat
        // default, the second wants the texture already on the GPU under its
        // name. Dropping empties the pixels and KEEPS the entry, so `Some` still
        // means "there is a texture here" - see `drop_uploaded_pixels`.
        fn keyed<'a>(key: &'a str, t: &'a Option<crate::model::Tex>) -> Option<TexSrc<'a>> {
            let (px, w, h) = t.as_ref()?;
            Some(TexSrc::Keyed {
                key,
                px: if px.is_empty() {
                    None
                } else {
                    Some((px.as_slice(), *w, *h))
                },
            })
        }

        let mut prims = Vec::new();
        let mut skinned = false;
        for (i, p) in model.primitives.iter().enumerate() {
            let mesh = self.renderer.add_mesh(device, &p.mesh);
            let atlas = atlas_file
                .get(p.material.as_str())
                .map(|f| TexSrc::File(f.as_str()));
            let desc = MaterialDesc {
                // An attached atlas REPLACES the material's flat colour rather
                // than tinting it. The file's colour describes a material that
                // has no texture - Synty's is a flat 0.5 grey - and letting it
                // multiply an atlas the engine supplied would halve every pixel
                // of art the pack shipped.
                base_color: if atlas.is_some() && p.texture.is_none() {
                    [1.0, 1.0, 1.0, p.base_color[3]]
                } else {
                    p.base_color
                },
                metallic: p.metallic,
                roughness: p.roughness,
                emissive: p.emissive,
                // The model's OWN texture wins over an engine-supplied atlas,
                // and it is NAMED so the pixels can be let go of afterwards -
                // see `strip_pixels` below.
                base_tex: keyed(&keys[i].0, &p.texture).or(atlas),
                normal_tex: keyed(&keys[i].1, &p.normal_tex),
                mr_tex: keyed(&keys[i].2, &p.mr_tex),
                emissive_tex: keyed(&keys[i].3, &p.emissive_tex),
            };
            let mat = self.renderer.add_material(device, queue, &desc);
            prims.push((mesh, mat));
            skinned |= p.skinned;
        }
        // Measured through the bind matrices, and over every primitive: one file
        // is often several meshes, and a collider sized to the first alone would
        // miss half the model.
        //
        // Through the bind matrices specifically, because a skinned mesh's
        // vertices live in the source file's bind space. Unioning raw vertex
        // bounds happened to agree for the glTF models this was written against,
        // whose bind space is model space; an FBX authored in centimetres is a
        // hundred times larger there, and a collider built from it would swallow
        // the level.
        let bounds = model.bind_pose_bounds();
        warn_if_pose_collapses(&model_key, &model);
        let asset = Arc::new(Asset {
            prims,
            model: Some(model),
            skinned,
            bounds,
            path: Some(key.clone()),
            model_key: Some(model_key),
        });
        self.assets.insert(key, Arc::clone(&asset));
        self.items
            .insert(Renderable {
                asset,
                player: AnimPlayer::new(),
                hidden_joints: JointMask::new(),
            })
            .to_i64()
    }

    /// Register a [`Model`] built in code as a drawable, returning its handle.
    ///
    /// Every other way into the scene starts from a FILE, which made the whole
    /// animation contract - which clip indices are accepted, which joint indices
    /// are refused, what a batch read answers - checkable only against licensed
    /// pack art that most machines do not have. A rule about indices should not
    /// need a 50 MB FBX to state.
    ///
    /// It goes through the same `upload_model` every file load does, so a
    /// code-built body resolves its materials, bounds and caching identically to
    /// a loaded one; there is no second path to drift.
    ///
    /// The cache key is per-call, because a `Model` handed in here is not a file
    /// and two callers passing structurally equal models mean two models.
    pub fn add_model(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, model: Model) -> i64 {
        let n = self.built_models;
        self.built_models += 1;
        let model_key = format!("#built:{n}");
        let key = format!("{model_key}#m{}", self.material_generation);
        self.upload_model(device, queue, key, model_key, Arc::new(model))
    }

    /// Assemble one character from modular parts, deriving the rig from them.
    ///
    /// A modular pack ships no whole body and no skeleton file. Every part
    /// carries only the bones it deforms with, plus the chain above them to hang
    /// from: a hand knows its fingers, a helmet knows the spine, and no file
    /// knows both. So there is nothing to pass to [`Scene::load_part`] as a host,
    /// and the rig has to be built before anything can be bound to it.
    ///
    /// The parts are unioned by bone name into one skeleton, every part is
    /// rebound onto it, and the result is uploaded as a single character: one
    /// pose evaluation, one moveset, one handle. Bones shared between parts must
    /// agree on where they sit, so a part built for a different body is refused
    /// rather than averaged into a seam.
    ///
    /// Clips are gathered onto the assembled rig exactly as for a whole-body
    /// character, because by this point it is one.
    #[allow(clippy::too_many_arguments)]
    pub fn load_assembly(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        paths: &[&str],
        clips: &[(&str, &str)],
        rename: &[(&str, &str)],
        translate: &[&str],
    ) -> i64 {
        if paths.is_empty() {
            eprintln!("aurora: load_assembly: no parts gathered");
            return -1;
        }

        // Keyed on every part and everything that changes what gets uploaded, so
        // two characters built from the same recipe share one upload and two
        // built from different armour do not collide.
        // Two keys, for the same reason as `load_model_inner`: the parse does not
        // depend on which atlas happened to be bound when it ran.
        let mut model_key = String::from("#assembly");
        for p in paths {
            model_key.push(':');
            model_key.push_str(&Scene::asset_key(p));
        }
        if !clips.is_empty() {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            clips.hash(&mut h);
            rename.hash(&mut h);
            model_key.push_str(&format!("#clips:{}", h.finish()));
        }
        let key = format!("{model_key}#m{}", self.material_generation);
        if let Some(asset) = self.assets.get(&key) {
            return self
                .items
                .insert(Renderable {
                    asset: Arc::clone(asset),
                    player: AnimPlayer::new(),
                    hidden_joints: JointMask::new(),
                })
                .to_i64();
        }

        // Every part already merged, rebound and gathered under a previous set of
        // bindings: none of that has to happen again.
        if let Some(m) = self.models.get(&model_key) {
            let m = Arc::clone(m);
            return self.upload_model(device, queue, key, model_key, m);
        }

        let mut parts = Vec::with_capacity(paths.len());
        for path in paths {
            match Model::load(path) {
                Ok(m) => parts.push((*path, m)),
                Err(e) => {
                    eprintln!("aurora: {e}");
                    return -1;
                }
            }
        }

        // Tolerance in metres, matching `load_part`: loose enough to absorb an
        // exporter's rounding, tight enough to refuse a part from another body.
        let mut rig = crate::model::Skeleton { joints: Vec::new() };
        for (path, part) in &parts {
            let Some(skeleton) = &part.skeleton else {
                eprintln!("aurora: {path} has no skeleton and cannot be part of a body");
                return -1;
            };
            if let Err(e) = rig.merge(skeleton, 1e-3) {
                eprintln!("aurora: {path} does not share the rig of the parts before it: {e}");
                return -1;
            }
        }

        // Rebind every part onto the finished rig, then fold them into one model.
        // The first part donates the container so nothing about a merged model is
        // special-cased downstream.
        let mut body: Option<Model> = None;
        for (path, mut part) in parts {
            if let Err(e) = part.rebind_skin(&rig, 1e-3) {
                eprintln!("aurora: cannot bind {path} to the assembled rig: {e}");
                return -1;
            }
            match &mut body {
                None => body = Some(part),
                Some(b) => b.primitives.append(&mut part.primitives),
            }
        }
        let mut model = match body {
            Some(m) => m,
            None => return -1,
        };
        model.skeleton = Some(rig);

        // Through `gather_clips`, the same one `load_model_inner` uses.
        //
        // This was a second copy of the moveset loop, and being a second copy it
        // did not get the caching the first one did: every clip file was read
        // again for every assembled body, which is every character in the game -
        // the whole cast goes through THIS path, not the other one.
        if !clips.is_empty() {
            self.gather_clips(&mut model, clips, rename, translate);
        }

        let handle = self.upload_model(device, queue, key, model_key.clone(), Arc::new(model));
        self.drop_uploaded_pixels(&model_key);
        handle
    }

    /// The cache key for a model path: the canonical filesystem path when it resolves, and
    /// the string as given otherwise.
    ///
    /// Canonicalising matters because `models/x.glb` and `./models/x.glb` are the same
    /// upload, and a cache that missed on the spelling would quietly hand back the old
    /// per-call cost for no visible reason.
    fn asset_key(path: &str) -> String {
        match std::fs::canonicalize(path) {
            Ok(p) => p.to_string_lossy().into_owned(),
            Err(_) => path.to_string(),
        }
    }

    /// Wrap freshly built GPU primitives as a one-off, unshared asset. `bounds` is
    /// measured by the caller from the CPU mesh, which is the last moment it exists.
    fn own_asset(&mut self, prims: Vec<(MeshId, MaterialId)>, bounds: [f32; 6]) -> i64 {
        self.items
            .insert(Renderable {
                asset: Arc::new(Asset {
                    prims,
                    model: None,
                    skinned: false,
                    bounds,
                    path: None,
                    model_key: None,
                }),
                player: AnimPlayer::new(),
                hidden_joints: JointMask::new(),
            })
            .to_i64()
    }

    /// Axis-aligned bounds of a model or primitive handle, in model space, as
    /// `[min_x, min_y, min_z, max_x, max_y, max_z]`. `None` for a handle that was
    /// freed or never existed.
    pub fn model_bounds(&self, handle: i64) -> Option<[f32; 6]> {
        self.item(handle).map(|r| r.asset.bounds)
    }

    /// The asset's CPU geometry, merged across primitives, as flat positions and
    /// triangle indices: `(xyz * n, [i0, i1, i2] * m)`.
    ///
    /// This exists so a collider can be built from the ART rather than from a box
    /// typed next to it. The mesh is already retained for skinning, so handing it
    /// out costs a copy rather than a reload. `None` for a dead handle or for a
    /// primitive built in code, which keeps no `Model`.
    ///
    /// Indices are re-based per primitive, because each primitive numbers its own
    /// vertices from zero and a naive concatenation would fold them all onto the
    /// first one.
    pub fn model_mesh(&self, handle: i64) -> Option<(Vec<f32>, Vec<u32>)> {
        let model = self.item(handle)?.asset.model.as_ref()?;
        let mut pos: Vec<f32> = Vec::new();
        let mut idx: Vec<u32> = Vec::new();
        for p in &model.primitives {
            let base = (pos.len() / 3) as u32;
            for v in &p.mesh.vertices {
                pos.extend_from_slice(&v.pos);
            }
            idx.extend(p.mesh.indices.iter().map(|i| i + base));
        }
        if idx.len() < 3 {
            return None;
        }
        Some((pos, idx))
    }

    /// Release a model or primitive handle.
    ///
    /// Returns whether anything was freed. A stale handle - one already freed, or never
    /// issued - returns `false` and touches nothing; it cannot free whatever was loaded
    /// into that slot afterwards, because the handle carries the generation the slot was
    /// at when it was issued.
    ///
    /// GPU meshes and materials are SHARED between handles that loaded the same file, so
    /// they are reference-counted: this always drops the handle, and frees the upload only
    /// when the handle was the last user of it. Freeing one body of a horde therefore does
    /// not pull the mesh out from under the other twenty-three.
    pub fn free_model(&mut self, handle: i64) -> bool {
        let Some(key) = ItemId::from_i64(handle) else {
            return false;
        };
        let Some(item) = self.items.remove(key) else {
            return false;
        };
        let asset = item.asset;
        // Two references left (this one and the cache's) means no other handle is using it,
        // so the cache entry goes too - otherwise the upload would outlive its last user
        // and never be reclaimed.
        if let Some(path) = asset.path.clone() {
            if Arc::strong_count(&asset) == 2 {
                self.assets.remove(&path);
                // And the parse behind it, when no other asset is built from it.
                // Two references means this asset and the cache entry we just
                // removed; the model's own count then tells us whether any other
                // asset - the same file under different bindings - still holds
                // it. Without this the parsed-model cache only ever grows.
                if let Some(mk) = &asset.model_key {
                    let others = asset.model.as_ref().map(Arc::strong_count).unwrap_or(0);
                    if others <= 2 {
                        self.models.remove(mk);
                    }
                }
            }
        }
        if Arc::strong_count(&asset) == 1 {
            for &(mesh, mat) in &asset.prims {
                self.renderer.free_mesh(mesh);
                self.renderer.free_material(mat);
            }
        }
        true
    }

    /// How many distinct model FILES are uploaded. Handles can outnumber this freely: a
    /// horde of 24 bodies over 5 files is 24 handles and 5 assets.
    pub fn asset_count(&self) -> usize {
        self.assets.len()
    }

    /// Number of live model/primitive handles.
    pub fn model_count(&self) -> usize {
        self.items.len()
    }

    /// Register a primitive mesh with a flat color. Returns a handle.
    pub fn add_primitive(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: &MeshData,
        color: [f32; 4],
    ) -> i64 {
        let m = self.renderer.add_mesh(device, mesh);
        let mat = self
            .renderer
            .add_material(device, queue, &MaterialDesc::flat(color));
        self.own_asset(vec![(m, mat)], mesh.bounds())
    }

    pub fn make_box(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, color: [f32; 4]) -> i64 {
        self.add_primitive(device, queue, &MeshData::cube(), color)
    }
    pub fn make_box_sized(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        hx: f32,
        hy: f32,
        hz: f32,
        color: [f32; 4],
    ) -> i64 {
        self.add_primitive(device, queue, &MeshData::box_dims(hx, hy, hz), color)
    }
    /// A box that GLOWS (emissive material, self-lit regardless of scene lighting).
    pub fn make_box_emissive(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        hx: f32,
        hy: f32,
        hz: f32,
        color: [f32; 3],
    ) -> i64 {
        let mesh = MeshData::box_dims(hx, hy, hz);
        let m = self.renderer.add_mesh(device, &mesh);
        let desc = MaterialDesc {
            base_color: [0.0, 0.0, 0.0, 1.0],
            metallic: 0.0,
            roughness: 1.0,
            emissive: color,
            base_tex: None,
            normal_tex: None,
            mr_tex: None,
            emissive_tex: None,
        };
        let mat = self.renderer.add_material(device, queue, &desc);
        self.own_asset(vec![(m, mat)], mesh.bounds())
    }
    pub fn make_sphere(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        segments: u32,
        color: [f32; 4],
    ) -> i64 {
        self.add_primitive(device, queue, &MeshData::sphere(1.0, segments), color)
    }
    pub fn make_plane(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: f32,
        tiles: f32,
        color: [f32; 4],
    ) -> i64 {
        self.add_primitive(device, queue, &MeshData::plane(size, tiles), color)
    }

    /// Where a world point lands on the framebuffer (origin top-left), and
    /// whether it lands ON it: `(x, y, on_screen)`.
    ///
    /// `x` and `y` are NaN - not -1.0, not 0.0 - when the point is BEHIND the
    /// camera, because there is no projected coordinate for it and every finite
    /// number is a legitimate one. The builtins answered -1.0, and -1.0 is
    /// inside the continuous range of real answers: bisected on a 320x180
    /// surface, world x = -10.32815408706665 projects to -0.9999847412109375 and
    /// x = -10.328154087066652 projects to -1.0000038146972656, so the sentinel
    /// is straddled by ordinary results. A caller could not tell "not visible"
    /// from "just off the left edge", and those want opposite handling.
    ///
    /// `on_screen` is the FULL frustum test - in front of the camera AND within
    /// the viewport - which is what the builtin's doc has always promised and
    /// what the code never did: the only test was `w > 0`, so an enemy fifty
    /// metres off the left edge was reported visible at x = -619.42.
    ///
    /// One projection answers all three. Asking for x and y separately used to
    /// do the whole matrix multiply twice per point, and adding the visibility
    /// question would have made it three times; the memo below makes the repeat
    /// calls free instead, exactly, because the same point under the same camera
    /// has the same answer.
    pub fn project(&self, p: Vec3) -> (f32, f32, bool) {
        let vp = self.renderer.view_proj();
        if let Some((mvp, pt, size, out)) = self.screen_memo.get() {
            if mvp == vp && pt == p && size == self.size {
                return out;
            }
        }
        let clip = vp * p.extend(1.0);
        let out = if clip.w <= 0.0001 {
            (f32::NAN, f32::NAN, false)
        } else {
            let ndc = clip.truncate() / clip.w;
            let x = (ndc.x * 0.5 + 0.5) * self.size.0 as f32;
            let y = (1.0 - (ndc.y * 0.5 + 0.5)) * self.size.1 as f32;
            let on = x >= 0.0 && y >= 0.0 && x <= self.size.0 as f32 && y <= self.size.1 as f32;
            (x, y, on)
        };
        self.screen_memo.set(Some((vp, p, self.size, out)));
        out
    }

    /// Project a world point to framebuffer pixel coords (origin top-left), or
    /// `None` if it is behind the camera. Off-screen points still project: the
    /// coordinate is real, it is simply outside the viewport, and an off-screen
    /// indicator needs it.
    pub fn world_to_screen(&self, p: Vec3) -> Option<(f32, f32)> {
        let (x, y, _) = self.project(p);
        x.is_finite().then_some((x, y))
    }

    /// Is `p` inside the camera frustum - in front of the camera AND on the
    /// framebuffer?
    pub fn on_screen(&self, p: Vec3) -> bool {
        self.project(p).2
    }

    /// A camera-facing sprite: a quad with an unlit (emissive) color. Draw it
    /// with `draw_billboard`. Good for particles, muzzle flashes, and markers.
    pub fn make_sprite(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color: [f32; 3],
    ) -> i64 {
        let mesh = MeshData::quad();
        let m = self.renderer.add_mesh(device, &mesh);
        let desc = MaterialDesc {
            base_color: [0.0, 0.0, 0.0, 1.0],
            metallic: 0.0,
            roughness: 1.0,
            emissive: color,
            base_tex: None,
            normal_tex: None,
            mr_tex: None,
            emissive_tex: None,
        };
        let mat = self.renderer.add_material(device, queue, &desc);
        self.own_asset(vec![(m, mat)], mesh.bounds())
    }

    /// Draw a sprite handle as a camera-facing billboard of side `size` at `pos`.
    pub fn draw_billboard(&mut self, handle: i64, pos: Vec3, size: f32) {
        let to_cam = (self.cam.eye - pos).normalize_or_zero();
        let mut right = Vec3::Y.cross(to_cam);
        if right.length_squared() < 1e-6 {
            right = Vec3::X;
        }
        right = right.normalize();
        let up = to_cam.cross(right);
        let model = Mat4::from_cols(
            (right * size).extend(0.0),
            (up * size).extend(0.0),
            to_cam.extend(0.0),
            pos.extend(1.0),
        );
        self.draw(handle, model);
    }

    /// Draw a handle many times in a single GPU instanced draw call per
    /// primitive (one draw for all `transforms`, not N draws).
    pub fn draw_instances(&mut self, handle: i64, transforms: &[Mat4]) {
        let Some(item) = self.item(handle) else {
            return;
        };
        let prims = item.asset.prims.clone();
        let insts: Vec<crate::render::InstanceRaw> = transforms
            .iter()
            .map(|&t| crate::render::InstanceRaw::new(t, [1.0; 4]))
            .collect();
        for (mesh, mat) in prims {
            self.renderer.draw_instanced(mesh, mat, insts.clone());
        }
    }

    /// Number of animation clips on a model handle.
    pub fn clip_count(&self, handle: i64) -> i64 {
        self.item(handle)
            .and_then(|r| r.asset.model.as_ref())
            .map(|m| m.clips.len() as i64)
            .unwrap_or(0)
    }

    /// The name of clip `i` as the asset declares it, or `None` for a stale
    /// handle or an out-of-range index. Clip names are loaded already; without a
    /// way to read them a game can only address animations by bare index, which
    /// silently plays the WRONG motion the moment an artist re-exports the model
    /// with its clips in a different order.
    pub fn clip_name(&self, handle: i64, i: i64) -> Option<&str> {
        let m = self.item(handle)?.asset.model.as_ref()?;
        if i < 0 {
            return None;
        }
        m.clips.get(i as usize).map(|c| c.name.as_str())
    }

    /// How many drawable pieces a model has, each with one material.
    pub fn material_count(&self, handle: i64) -> i64 {
        self.item(handle)
            .and_then(|r| r.asset.model.as_ref())
            .map(|m| m.primitives.len() as i64)
            .unwrap_or(0)
    }

    /// The material name mesh `i` carries in the source file, or `None`.
    ///
    /// `set_material_texture` attaches an atlas BY NAME, and until now there was
    /// no way to ask what the names were. So binding a new art pack meant
    /// guessing: a game would list every material name it had ever seen and hope
    /// one matched, and when none did the model drew flat grey - which looks
    /// exactly like a model that is textured, if you only reason about it.
    ///
    /// Measured downstream: a pack's weapons came out white for a long time
    /// because their material is `lambert` and every body's is `lambert1`. One
    /// character, invisible from the outside, and unanswerable without this.
    ///
    /// The same shape as `clip_name` and `joint_name`, and for the same reason:
    /// the asset says what things are called, so a game can address them by name
    /// instead of by a guess that silently stops matching.
    pub fn material_name(&self, handle: i64, i: i64) -> Option<&str> {
        let m = self.item(handle)?.asset.model.as_ref()?;
        if i < 0 {
            return None;
        }
        m.primitives.get(i as usize).map(|x| x.material.as_str())
    }

    /// How long clip `i` runs, in seconds; **-1.0** when there is no such clip.
    ///
    /// A duration is never negative, so -1.0 cannot collide with an answer.
    /// This used to return 0.0 for a stale handle, for an index the model does
    /// not have AND for a legitimate single-frame clip, which made it useless
    /// as the validity check it was the only candidate for: a caller computing
    /// `speed = duration / budget` from a bad index got 0.0 and either divided
    /// by nothing or held the body on one frame, and either way the number that
    /// was supposed to reveal the mistake was the number that hid it.
    ///
    /// A game that knows how many ticks an attack is allowed to take, and how
    /// long the clip for it runs, can make the two agree - `speed = duration /
    /// budget` finishes the swing exactly when the rules say the swing is over.
    /// Without it the only options are to play every attack at 1.0 and let the
    /// animation drift out of sync with its own hitbox, or to guess a speed per
    /// clip by eye. Both were tried downstream; the second is how a jump attack
    /// ended up indistinguishable from a heavy.
    ///
    /// The number is loaded already. It was simply not askable.
    pub fn clip_duration(&self, handle: i64, i: i64) -> f32 {
        match self.clip_of(handle, i) {
            Some(c) => self.model_of(handle).map_or(-1.0, |m| m.clips[c].duration),
            None => -1.0,
        }
    }

    /// Whether the model's current one-shot animation has reached its end.
    ///
    /// 1 when a non-looping clip has played out, 0 while it is still running and
    /// 0 for a looping clip (which never ends) or a stale handle.
    ///
    /// This is THE question a game asks about a one-shot - has the swing
    /// finished, is the guard up yet, is the roll over - and it had no answer.
    /// Every caller had to keep its own timer beside the player's, advance it
    /// with the same dt, and hope the two never drifted; and the player already
    /// knew, because it clamps its own time to the clip's duration.
    ///
    /// Answered here rather than by exposing the raw time, because "compare the
    /// time to the duration and get the looping case right" is exactly the check
    /// that rots when it is written five times.
    pub fn anim_done(&self, handle: i64) -> bool {
        let Some(r) = self.item(handle) else {
            return false;
        };
        if r.player.looping {
            return false;
        }
        let Some(m) = r.asset.model.as_ref() else {
            return false;
        };
        let Some(c) = m.clips.get(r.player.clip) else {
            return false;
        };
        c.duration > 0.0 && r.player.time >= c.duration
    }

    /// Whether the model's current UPPER-BODY overlay one-shot has played out.
    ///
    /// The overlay keeps its own clock, so `anim_done` - which reads the base
    /// layer - cannot answer for it. Without this, a masked overlay can be
    /// started and stopped but never SEQUENCED: a game whose guard is a
    /// begin/hold/end trio on the arms has no way to learn that the raise has
    /// finished, and sits on the first clip forever.
    ///
    /// `anim_stop_upper` and `anim_seek_upper` already treat the overlay as a
    /// first-class layer. This is the question that was missing from that set.
    pub fn anim_done_upper(&self, handle: i64) -> bool {
        let Some(r) = self.item(handle) else {
            return false;
        };
        if !r.player.upper || r.player.ulooping {
            return false;
        }
        let Some(m) = r.asset.model.as_ref() else {
            return false;
        };
        let Some(c) = m.clips.get(r.player.uclip) else {
            return false;
        };
        c.duration > 0.0 && r.player.utime >= c.duration
    }

    /// How far into its current clip the model is, in seconds; **-1.0** for a
    /// handle that is not a model.
    ///
    /// A clock is never negative, so -1.0 cannot be a real reading.
    pub fn anim_time(&self, handle: i64) -> f32 {
        self.player_of(handle).map_or(-1.0, |p| p.time)
    }

    /// The animation player behind `handle`, or `None` when the handle names
    /// something that is not a model.
    ///
    /// EVERY animation reader goes through this rather than through
    /// [`Scene::item`], and that is the whole difference between the readers
    /// that were right and the ones that were not. `Scene::items` is ONE
    /// `SlotMap` holding loaded models and code-built primitives together, so a
    /// primitive's handle is live, current, and carries a default `AnimPlayer` -
    /// clip 0, speed 1.0. A reader that stops at `item` therefore answered "clip
    /// 0, playing at normal speed" for a cube, which is not a sentinel, it is
    /// the most plausible animation state there is.
    fn player_of(&self, handle: i64) -> Option<&AnimPlayer> {
        let r = self.item(handle)?;
        r.asset.model.as_ref()?;
        Some(&r.player)
    }

    /// The rate the model's BASE clip is actually being played at - 1.0 is the
    /// speed the animator authored, 2.0 is twice that. `-1.0` for a handle that
    /// is not a model.
    ///
    /// Completes `anim_clip` / `anim_time`: those say WHICH clip and HOW FAR in,
    /// and this says how fast, so the three together describe the base layer
    /// without anything outside the renderer keeping a mirror of it.
    ///
    /// It exists because a caller that computes a playback rate and then checks
    /// its own arithmetic has written a check that cannot fail. A game asking
    /// "did the swing come out at the rate I asked for" has to be able to ask
    /// the thing that is DOING the playing; without this reader its only
    /// available answer is the number it just calculated, and both halves of the
    /// comparison come from the copy that might be wrong.
    ///
    /// `-1.0` rather than `0.0` for a missing model, because 0.0 is a legitimate
    /// rate (a body held on one frame) and a sentinel that collides with a real
    /// answer is one a caller cannot act on.
    pub fn anim_speed(&self, handle: i64) -> f32 {
        self.player_of(handle).map_or(-1.0, |p| p.base_speed())
    }

    /// ROOT MOTION: the ground the last [`Scene::anim_update`] covered, as
    /// `[dx, dy, dz]` metres in the MODEL'S OWN space (rotate it by the yaw you
    /// draw the model with, and scale it by the scale you draw it at).
    ///
    /// This is how far the clip says the character travelled over that step, and
    /// it is the only place that fact exists: the travel is lifted out of the
    /// pose at import, so the body animates in place and the simulation is what
    /// moves it. A lunge that covers a metre reaches a boss that is a metre
    /// away, its collider and its hitbox arrive with it, and none of it depends
    /// on a hand-tuned speed guessed to match an animation.
    ///
    /// Zero before the first update, zero for a clip authored in place (every
    /// locomotion loop is), and zero for a stale handle.
    /// The parsed model behind `handle` - skeleton and CLIPS - or `None`.
    ///
    /// THE CLIPS ARE SIMULATION DATA THAT HAPPENS TO BE STORED IN A RENDER
    /// OBJECT. How far a clip's root travels between two times is a question
    /// about an asset, not about a frame: `Clip::root_pos` answers it from
    /// nothing but the track. But the only copy lived behind `with_gfx`, which
    /// is thread-local and answers with a DEFAULT off the frontend thread, so
    /// every animation builtin had to be declared `owner` and no system could
    /// ask. That is why the game advanced its animation clock from the FRAME,
    /// read one "how far did the last update move me" value per frame, and threw
    /// away the travel of every tick but the last.
    ///
    /// Handing the `Arc` out costs a refcount and no parse: the scene already
    /// shares one `Model` between every handle that loaded the same file.
    pub fn model_arc(&self, handle: i64) -> Option<Arc<Model>> {
        self.item(handle).and_then(|r| r.asset.model.clone())
    }

    pub fn root_delta(&self, handle: i64) -> [f32; 3] {
        self.item(handle)
            .map(|r| r.player.root_delta().into())
            .unwrap_or([0.0; 3])
    }

    /// Which clip the model is playing on its base layer, or -1 for a handle
    /// that is not a model.
    ///
    /// "Am I already playing this?" is the question every state machine driving
    /// an animation has to answer, and without it each one keeps a mirror of
    /// what it last asked for - a second copy of a fact the renderer already
    /// holds, which drifts the moment anything else plays a clip. `anim_done`
    /// and `anim_time` are already answers about the current clip; this is the
    /// one that says WHICH.
    pub fn anim_clip(&self, handle: i64) -> i64 {
        self.player_of(handle).map_or(-1, |p| p.clip as i64)
    }

    /// The SECOND clip of a sustained base blend, or -1 when the base is a
    /// single clip.
    ///
    /// [`Scene::anim_clip`] answers for the first half and had no counterpart,
    /// so nothing outside the renderer could tell a blend from a plain clip -
    /// and a two-clip locomotion blend is what a walking character IS.
    pub fn anim_blend_clip(&self, handle: i64) -> i64 {
        self.player_of(handle).map_or(-1, |p| p.blend_clip())
    }

    /// How far through a sustained base blend the base layer is (0 = entirely
    /// the first clip, 1 = entirely the second), or -1 when it is not blending.
    ///
    /// The one number that says what a walking body actually looks like. Without
    /// it a test can see WHICH clips are loaded and how far their clocks have
    /// run, and still cannot see that the character is being thrown between a
    /// standing pose and a sprint every frame - which is a pose flip with no
    /// clip change and no clock discontinuity, invisible to every other question
    /// the renderer answers.
    pub fn anim_blend_weight(&self, handle: i64) -> f32 {
        self.player_of(handle).map_or(-1.0, |p| p.blend_weight())
    }

    /// The same for the upper-body overlay: which clip it is playing, or -1 when
    /// no overlay is running.
    pub fn anim_clip_upper(&self, handle: i64) -> i64 {
        match self.player_of(handle) {
            Some(p) if p.upper => p.uclip as i64,
            _ => -1,
        }
    }

    /// Index of the clip called `name`, or -1 if this model has no such clip.
    ///
    /// Exporters routinely prefix a clip with its armature or namespace
    /// (`CharacterArmature|Walk`, `mixamorig:Walk`), so the match is by
    /// [`crate::model::find_name`]: exact first, then undecorated, ignoring case,
    /// because that prefix and the casing are export settings, not authored intent.
    pub fn clip_index(&self, handle: i64, name: &str) -> i64 {
        let Some(m) = self.item(handle).and_then(|r| r.asset.model.as_ref()) else {
            return -1;
        };
        index_or_missing(find_name(m.clips.iter().map(|c| c.name.as_str()), name))
    }

    /// Report that `what` was handed a clip index this handle does not have.
    ///
    /// One message for the whole clip-taking family, so every refusal names the
    /// same three things: which call, which handle, and how many clips it really
    /// has. See [`Scene::refuse`] for why it is de-duplicated.
    fn refuse_clip(&self, what: &str, handle: i64, clip: i64) {
        self.refuse(format_args!(
            "{what}: handle {handle} has no clip {clip} ({} clips)",
            self.clip_count(handle)
        ));
    }

    /// Start (or crossfade to) an animation clip on a model handle, blending from
    /// the current pose over `fade` seconds (0 = instant).
    ///
    /// A clip index this model does not have is REFUSED: nothing plays, the
    /// player keeps whatever it was doing, and the refusal is counted and
    /// reported.
    ///
    /// It used to be accepted, and that is the defect this whole pass is named
    /// for. `clip.max(0)` turned a NEGATIVE index into clip 0, so a name
    /// `r3d_clip_index` could not find animated the character with a real but
    /// entirely different move; and an out-of-range index reached
    /// `Skeleton::sample(None, t)`, which is the REST POSE. Every reader then
    /// agreed the animation was running: `anim_clip` echoed the bad index back,
    /// so a state machine's "am I already playing this?" answered yes about a
    /// clip that does not exist; `anim_done` never became 1, so a one-shot never
    /// completed; and the clock ran unbounded. Measured on a one-clip model,
    /// joint 40's y was 0.8185455203056335 at t = 0.2 and the identical value at
    /// t = 1.7 (a pose that does not move is not an animation), with done = 0
    /// still at t = 61.7.
    pub fn anim_play(&mut self, handle: i64, clip: i64, looping: bool, speed: f32, fade: f32) {
        let Some(c) = self.clip_of(handle, clip) else {
            self.refuse_clip("r3d_anim_play", handle, clip);
            return;
        };
        if let Some(r) = self.item_mut(handle) {
            r.player.play(c, looping, speed, fade);
        }
    }

    /// Start a clip from the top even if it is already playing.
    ///
    /// `anim_play` is idempotent so a frame loop can state what should be on
    /// screen without re-seeding the clock. This is the explicit "again": the
    /// second light attack of a combo that reuses one clip has to replay it.
    pub fn anim_restart(&mut self, handle: i64, clip: i64, looping: bool, speed: f32, fade: f32) {
        let Some(c) = self.clip_of(handle, clip) else {
            self.refuse_clip("r3d_anim_restart", handle, clip);
            return;
        };
        if let Some(r) = self.item_mut(handle) {
            r.player.restart(c, looping, speed, fade);
        }
    }

    /// Advance a model's current animation by `dt` seconds.
    pub fn anim_update(&mut self, handle: i64, dt: f32) {
        // Split borrow: take the model out by reference for sampling.
        if let Some(r) = self.item_mut(handle) {
            if let Some(model) = &r.asset.model {
                r.player.advance(model, dt);
            }
        }
    }

    /// Start an upper-body overlay clip on a model, masked to joint `mask_root` and its
    /// descendants (so the legs keep the base clip). Fades in over `fade` seconds.
    pub fn anim_play_upper(
        &mut self,
        handle: i64,
        clip: i64,
        looping: bool,
        speed: f32,
        fade: f32,
        mask_root: i64,
    ) {
        let Some(c) = self.clip_of(handle, clip) else {
            self.refuse_clip("r3d_anim_play_upper", handle, clip);
            return;
        };
        let Some(root) = self.joint_of(handle, mask_root) else {
            self.refuse(format_args!(
                "r3d_anim_play_upper: handle {handle} has no joint {mask_root} ({} joints)",
                self.joint_count(handle)
            ));
            return;
        };
        if let Some(r) = self.item_mut(handle) {
            r.player.play_upper(c, looping, speed, fade, root);
        }
    }

    /// Drive the FULL-BODY base as a sustained weighted blend of two clips (`clip_a` at weight 0,
    /// `clip_b` at weight 1) - e.g. idle <-> run by speed. Call every frame to update the weight; the
    /// first call crossfades in over `fade` so jump->land and similar transitions stay smooth.
    /// A 2x2 blend space: two tiers, two directions in each. See
    /// [`crate::anim::AnimPlayer::blend_space`].
    #[allow(clippy::too_many_arguments)]
    pub fn anim_blend_space(
        &mut self,
        handle: i64,
        a0: i64,
        a1: i64,
        b0: i64,
        b1: i64,
        dir: f32,
        weight: f32,
        speed: f32,
        fade: f32,
        looping: bool,
    ) {
        // All four corners must name a clip. A blend space with one bad corner
        // is not three-quarters right: the corner that names nothing samples the
        // REST POSE and is then mixed into the other three by weight, so the
        // body is pulled toward its bind pose by an amount that varies with the
        // stick - which reads as a rig fault, not as a bad index.
        let (Some(ca0), Some(ca1), Some(cb0), Some(cb1)) = (
            self.clip_of(handle, a0),
            self.clip_of(handle, a1),
            self.clip_of(handle, b0),
            self.clip_of(handle, b1),
        ) else {
            self.refuse(format_args!(
                "r3d_anim_blend_space: handle {handle} has no clip among [{a0}, {a1}, {b0}, {b1}] ({} clips)",
                self.clip_count(handle)
            ));
            return;
        };
        if let Some(r) = self.item_mut(handle) {
            if let Some(model) = &r.asset.model {
                r.player
                    .blend_space(model, ca0, ca1, cb0, cb1, dir, weight, speed, fade, looping);
            }
        }
    }

    // The parameter list mirrors this call's row in `aurora-abi`, which is the
    // single source of truth for its signature; grouping the arguments would
    // break the 1:1 correspondence the table is built on.
    #[allow(clippy::too_many_arguments)]
    pub fn anim_blend(
        &mut self,
        handle: i64,
        clip_a: i64,
        clip_b: i64,
        weight: f32,
        speed: f32,
        fade: f32,
        looping: bool,
    ) {
        let (Some(ca), Some(cb)) = (self.clip_of(handle, clip_a), self.clip_of(handle, clip_b))
        else {
            self.refuse(format_args!(
                "r3d_anim_blend: handle {handle} has no clip {clip_a} or {clip_b} ({} clips)",
                self.clip_count(handle)
            ));
            return;
        };
        // Split borrow, as `anim_update` does: swapping the pair re-times the
        // incoming clips against the outgoing ones, and a clip's duration is a
        // fact about the model.
        if let Some(r) = self.item_mut(handle) {
            if let Some(model) = &r.asset.model {
                r.player.blend(model, ca, cb, weight, speed, fade, looping);
            }
        }
    }

    /// Drive the upper-body overlay as a weighted BLEND of two clips (`clip_a` at weight 0, `clip_b`
    /// at weight 1), masked to `mask_root`. Call every frame to track a continuous value such as aim
    /// pitch (look down -> up); only the first call fades in, so per-frame weight updates stay smooth.
    // The parameter list mirrors this builtin's row in `aurora-abi`, which is
    // the single source of truth for its signature; grouping the arguments
    // would break the 1:1 correspondence the table is built on.
    #[allow(clippy::too_many_arguments)]
    pub fn anim_aim_upper(
        &mut self,
        handle: i64,
        clip_a: i64,
        clip_b: i64,
        weight: f32,
        speed: f32,
        fade: f32,
        mask_root: i64,
    ) {
        let (Some(ca), Some(cb)) = (self.clip_of(handle, clip_a), self.clip_of(handle, clip_b))
        else {
            self.refuse(format_args!(
                "r3d_anim_aim_upper: handle {handle} has no clip {clip_a} or {clip_b} ({} clips)",
                self.clip_count(handle)
            ));
            return;
        };
        let Some(root) = self.joint_of(handle, mask_root) else {
            self.refuse(format_args!(
                "r3d_anim_aim_upper: handle {handle} has no joint {mask_root} ({} joints)",
                self.joint_count(handle)
            ));
            return;
        };
        if let Some(r) = self.item_mut(handle) {
            r.player.aim_upper(ca, cb, weight, speed, fade, root);
        }
    }

    /// Set a per-bone pose override (extra local XYZ-Euler rotation on `joint`), e.g. to author a
    /// slide the clips don't have. Set each frame; clear_pose() resets a model to its pure clip pose.
    pub fn pose_bone(&mut self, handle: i64, joint: i64, rx: f32, ry: f32, rz: f32) {
        let Some(j) = self.joint_of(handle, joint) else {
            self.refuse(format_args!(
                "r3d_pose_bone: handle {handle} has no joint {joint} ({} joints)",
                self.joint_count(handle)
            ));
            return;
        };
        if let Some(r) = self.item_mut(handle) {
            let q = glam::Quat::from_euler(glam::EulerRot::XYZ, rx, ry, rz);
            r.player.set_pose(j, q);
        }
    }

    /// Drop all per-bone pose overrides on a model.
    pub fn clear_pose(&mut self, handle: i64) {
        if let Some(r) = self.item_mut(handle) {
            r.player.clear_pose();
        }
    }

    /// Fade out a model's upper-body overlay over `fade` seconds.
    pub fn anim_stop_upper(&mut self, handle: i64, fade: f32) {
        if let Some(r) = self.item_mut(handle) {
            r.player.stop_upper(fade);
        }
    }

    /// Jump a model's BASE clip to `t` seconds, for state that is already true when you first see
    /// it - a replicated body arrives mid-animation by definition, and playing from zero says the
    /// thing just happened.
    pub fn anim_seek(&mut self, handle: i64, t: f32) {
        if let Some(r) = self.item_mut(handle) {
            r.player.seek(t);
        }
    }

    /// Jump a model's upper-body overlay playback to `t` seconds (skip a clip wind-up).
    pub fn anim_seek_upper(&mut self, handle: i64, t: f32) {
        if let Some(r) = self.item_mut(handle) {
            r.player.seek_upper(t);
        }
    }

    pub fn begin(&mut self) {
        self.renderer.begin();
    }

    // --- terrain ----------------------------------------------------------

    /// Install (or replace) the heightmap terrain. The heightfield is shared
    /// with the runtime's height query and physics collider through the `Arc`,
    /// so the surface drawn here is the same data those answer from.
    ///
    /// Installing the SAME heightfield again is free, which is what lets the
    /// runtime re-offer its terrain on every draw. It has to: the scene does not
    /// exist until the window (or the headless device) does, so a program that
    /// loads its terrain before opening a window would otherwise hand it to
    /// nothing and render an empty world.
    ///
    /// Installing a DIFFERENT heightfield releases the outgoing terrain's GPU
    /// meshes and material first. Dropping the old [`TerrainRender`] is not
    /// enough on its own: its tile meshes live in the renderer's store, which
    /// outlives any single terrain, so the terrain has to hand them back
    /// explicitly or every reload leaks a whole terrain's worth of geometry.
    pub fn set_terrain(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        field: Arc<crate::terrain::Heightfield>,
    ) {
        if let Some(t) = self.terrain.as_mut() {
            if Arc::ptr_eq(t.field(), &field) {
                return;
            }
            t.release(&mut self.renderer);
        }
        self.terrain = Some(crate::terrain::TerrainRender::new(
            device,
            queue,
            &mut self.renderer,
            field,
            self.terrain_color,
        ));
    }

    /// Drop the terrain entirely, releasing its GPU meshes and material.
    pub fn clear_terrain(&mut self) {
        if let Some(mut t) = self.terrain.take() {
            t.release(&mut self.renderer);
        }
    }

    /// GPU bytes held by the terrain's resident tile meshes, and the budget
    /// that bounds them. `(0, 0)` when no terrain is loaded.
    pub fn terrain_tile_bytes(&self) -> (u64, u64) {
        self.terrain
            .as_ref()
            .map_or((0, 0), |t| (t.resident_bytes(), t.budget_bytes()))
    }

    /// The live terrain, for callers that need to tune its tile cache.
    pub fn terrain_mut(&mut self) -> Option<&mut crate::terrain::TerrainRender> {
        self.terrain.as_mut()
    }

    /// Set the terrain albedo. Safe to call before the terrain is loaded.
    pub fn set_terrain_color(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color: [f32; 3],
    ) {
        self.terrain_color = color;
        if let Some(t) = self.terrain.as_mut() {
            t.set_color(device, queue, &mut self.renderer, color);
        }
    }

    /// Queue the terrain for this frame at the level of detail the current
    /// camera calls for. No-op when no terrain is loaded.
    pub fn draw_terrain(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let eye = self.cam.eye;
        if let Some(t) = self.terrain.as_mut() {
            t.draw(device, queue, &mut self.renderer, eye);
        }
    }

    /// The loaded terrain's heightfield, if any.
    pub fn terrain_field(&self) -> Option<&Arc<crate::terrain::Heightfield>> {
        self.terrain.as_ref().map(|t| t.field())
    }

    /// `(tiles queued, finest sample step, coarsest sample step)` of the last
    /// [`Self::draw_terrain`]. Lets a caller confirm a level-of-detail seam was
    /// actually on screen before concluding anything from the pixels.
    pub fn terrain_last_draw(&self) -> Option<(usize, u32, u32)> {
        self.terrain.as_ref().map(|t| t.last_draw())
    }

    /// Queue a model for drawing at `transform`.
    /// Hide one skin joint's geometry on a model (its skinning matrix is zeroed, collapsing that
    /// geometry to the model origin). Accumulates; clear with [`show_joints`]. Used by first-person
    /// arms to drop the torso/head/legs so only the arms render.
    /// Any joint the rig HAS can be hidden. The mask used to be 64 bits wide
    /// with no `else` on the range test, so on a 65-bone rig - which is what
    /// Mixamo exports with fingers - the last joint could not be hidden and
    /// nothing said so. A joint the rig does NOT have is refused, because
    /// "hidden" is a claim about a bone and there is no bone.
    pub fn hide_joint(&mut self, handle: i64, joint: i64) {
        let Some(j) = self.joint_of(handle, joint) else {
            self.refuse(format_args!(
                "r3d_hide_joint: handle {handle} has no joint {joint} ({} joints)",
                self.joint_count(handle)
            ));
            return;
        };
        if let Some(r) = self.item_mut(handle) {
            r.hidden_joints.insert(j);
        }
    }

    /// Show all joints again (clear the hidden mask).
    pub fn show_joints(&mut self, handle: i64) {
        if let Some(r) = self.item_mut(handle) {
            r.hidden_joints.clear();
        }
    }

    /// How many joints this handle's skeleton has; 0 for a handle that is not a
    /// skinned model.
    ///
    /// The counterpart of [`Scene::clip_count`], and the bound every joint index
    /// is checked against. It was the one fact about a rig a program could not
    /// ask for, so every caller either hardcoded a number from a dump or probed
    /// `joint_name` until it returned nothing.
    pub fn joint_count(&self, handle: i64) -> i64 {
        self.item(handle)
            .and_then(|r| r.asset.model.as_ref())
            .and_then(|m| m.skeleton.as_ref())
            .map_or(0, |s| s.joints.len() as i64)
    }

    /// What every `draw*` variant needs from a handle: the shared skinning
    /// matrices and the primitives to issue. `None` for a stale handle, which
    /// is how a freed model stops drawing instead of drawing something else.
    ///
    /// The skinning matrices are computed ONCE and shared across the item's
    /// primitives via `Arc` (a refcount bump per primitive instead of a deep
    /// copy of the 128-matrix array).
    #[allow(clippy::type_complexity)]
    fn draw_parts(
        &self,
        handle: i64,
    ) -> Option<(Option<Arc<Vec<Mat4>>>, Vec<(MeshId, MaterialId)>)> {
        let r = self.item(handle)?;
        let joints = if r.asset.skinned {
            r.asset
                .model
                .as_ref()
                .map(|m| r.player.matrices(m, &r.hidden_joints))
                .filter(|v| !v.is_empty())
                .map(Arc::new)
        } else {
            None
        };
        Some((joints, r.asset.prims.clone()))
    }

    pub fn draw(&mut self, handle: i64, transform: Mat4) {
        let Some((joints, prims)) = self.draw_parts(handle) else {
            return;
        };
        for (mesh, mat) in prims {
            self.renderer.draw(mesh, mat, transform, joints.clone());
        }
    }

    /// Draw `armor`'s mesh skinned by `host`'s CURRENT pose. The armor mesh
    /// carries per-vertex joint indices/weights (in the host's skinning order);
    /// this feeds the HOST's skin matrices to those weights, so an attached piece
    /// of gear deforms exactly with the character without owning a skeleton.
    pub fn draw_skinned(&mut self, armor: i64, host: i64, transform: Mat4) {
        // Skin the armour from the host's FULL pose - never the host's hidden mask.
        // hide_joint hides the host's OWN covered mesh (so the body can't clip through
        // the armour); the armour worn over it must still render in full, otherwise
        // hiding the body under a gauntlet would collapse the gauntlet too.
        let host_joints = self.item(host).and_then(|r| {
            r.asset
                .model
                .as_ref()
                .map(|m| r.player.matrices(m, &JointMask::new()))
                .filter(|v| !v.is_empty())
                .map(Arc::new)
        });
        let Some(prims) = self.item(armor).map(|r| r.asset.prims.clone()) else {
            return;
        };
        for (mesh, mat) in prims {
            self.renderer
                .draw(mesh, mat, transform, host_joints.clone());
        }
    }

    /// Like [`draw`] but shifts the model's albedo by `tint` (RGB additive offset).
    pub fn draw_tint(&mut self, handle: i64, transform: Mat4, tint: [f32; 3]) {
        let Some((joints, prims)) = self.draw_parts(handle) else {
            return;
        };
        for (mesh, mat) in prims {
            self.renderer
                .draw_tint(mesh, mat, transform, joints.clone(), tint);
        }
    }

    /// Like [`draw`] but adds `flash` as emissive LIGHT, after the texture. See
    /// [`crate::render::Renderer::draw_flash`] for why a tint cannot do this.
    pub fn draw_flash(&mut self, handle: i64, transform: Mat4, flash: [f32; 3]) {
        let Some((joints, prims)) = self.draw_parts(handle) else {
            return;
        };
        for (mesh, mat) in prims {
            self.renderer
                .draw_flash(mesh, mat, transform, joints.clone(), flash);
        }
    }

    /// Like [`draw`] but with an energy-shield Fresnel rim (cyan, `strength` 0..1, animated
    /// by `time`).
    pub fn draw_shield(&mut self, handle: i64, transform: Mat4, strength: f32, time: f32) {
        let Some((joints, prims)) = self.draw_parts(handle) else {
            return;
        };
        for (mesh, mat) in prims {
            self.renderer
                .draw_shield(mesh, mat, transform, joints.clone(), strength, time);
        }
    }

    /// Draw `weapon` attached to `joint` of `host` (posed at `host_xform`), with the
    /// weapon's own `local` offset relative to that bone:
    ///   weapon_world = host_xform * unscaled(joint_global(host pose)) * local.
    /// Falls back to host_xform * local if the joint/skeleton is missing.
    ///
    /// A socket PLACES and ORIENTS; it does not resize. The bone's own scale is
    /// divided out, so a weapon is drawn at the size it was authored on any rig
    /// and the caller's `local` is the only thing that scales it.
    ///
    /// That is not a preference, it is the difference between working and not.
    /// A rig authored in centimetres and normalised by 0.01 carries that factor
    /// in every joint's global transform, so anything hung on a bone came out a
    /// hundredth of its size - which does not read as wrong, it reads as
    /// nothing at all. Games were cancelling it with a magic `100.0` measured by
    /// eye against one pack, which is the engine's unit conversion done by the
    /// caller and wrong for the next rig.
    pub fn draw_on_joint(
        &mut self,
        weapon: i64,
        host: i64,
        joint: i64,
        host_xform: Mat4,
        local: Mat4,
    ) {
        // Two different things used to share the identity fallback, and only one
        // of them is a fallback. A host with NO SKELETON has no joint to name, so
        // hanging the prop off the host transform is the documented answer. A host
        // that HAS a skeleton and was handed an index that skeleton does not
        // contain is a bad index, and drawing the weapon at the body's origin is
        // exactly the plausible-looking wrong answer this pass exists to remove -
        // it reads as a weapon that misses, not as a broken build.
        let has_rig = self.model_of(host).is_some_and(|m| m.skeleton.is_some());
        let g = if has_rig {
            let Some(g) = self.joint_global_mat(host, joint) else {
                self.refuse(format_args!(
                    "r3d_draw_on_joint: host {host} has no joint {joint} ({} joints)",
                    self.joint_count(host)
                ));
                return;
            };
            g
        } else {
            Mat4::IDENTITY
        };
        self.draw(weapon, host_xform * without_scale(g) * local);
    }

    /// The full model-space global transform of `joint` in the host's CURRENT
    /// pose (what `draw_on_joint` composes with). Tooling uses it to draw
    /// attachment gnomons and to solve socket transforms.
    /// `None` for a joint this host does not have - including a NEGATIVE index,
    /// which used to be clamped to joint 0 and answered about the root.
    pub fn joint_global_mat(&self, host: i64, joint: i64) -> Option<Mat4> {
        let j = self.joint_of(host, joint)?;
        let r = self.item(host)?;
        r.asset
            .model
            .as_ref()
            .and_then(|m| r.player.joint_global(m, j))
    }

    /// Index of the joint called `name`, or -1 when this model has no such joint.
    ///
    /// The counterpart of [`Scene::clip_index`], and the same argument applies
    /// with more force: a game that hardcodes `hand_joint = 29` breaks silently
    /// into a weapon welded to a shin the first time the rig changes. Matching
    /// tolerates an armature prefix and ignores case.
    pub fn joint_index(&self, host: i64, name: &str) -> i64 {
        let Some(skel) = self
            .item(host)
            .and_then(|r| r.asset.model.as_ref())
            .and_then(|m| m.skeleton.as_ref())
        else {
            return -1;
        };
        index_or_missing(find_name(skel.joints.iter().map(|j| j.name.as_str()), name))
    }

    /// The name of joint `i`, or `None` for a stale handle or a bad index. The
    /// discovery counterpart of [`Scene::joint_index`].
    pub fn joint_name(&self, host: i64, i: i64) -> Option<&str> {
        let skel = self.item(host)?.asset.model.as_ref()?.skeleton.as_ref()?;
        if i < 0 {
            return None;
        }
        skel.joints.get(i as usize).map(|j| j.name.as_str())
    }

    /// The model-space position of `joint` in the host's CURRENT pose (the translation of its
    /// global transform, before the draw transform). Lets a first-person rig cancel the bone offset
    /// so a bone-attached weapon lands at a fixed camera-space spot. None if missing.
    /// Where a joint is IN THE WORLD, for a host drawn at `x, y, z`, turned by
    /// `yaw` and scaled by `scale`.
    ///
    /// `joint_pos` answers in the model's own space, so every caller wanting a
    /// world position was applying the host's scale, rotation and translation
    /// itself - re-deriving the composition `draw_on_joint` already does.
    ///
    /// The placement is a parameter rather than remembered state: a joint's
    /// world position is only meaningful against one.
    // The parameter list mirrors this call's row in `aurora-abi`, which is the
    // single source of truth for its signature; grouping the arguments would
    // break the 1:1 correspondence the table is built on.
    #[allow(clippy::too_many_arguments)]
    pub fn joint_world(
        &self,
        host: i64,
        joint: i64,
        x: f32,
        y: f32,
        z: f32,
        yaw: f32,
        scale: f32,
    ) -> Option<[f32; 3]> {
        let local = self.joint_pos(host, joint)?;
        let p = placement(x, y, z, yaw, scale) * glam::Vec4::new(local[0], local[1], local[2], 1.0);
        Some([p.x, p.y, p.z])
    }

    /// One column of a joint's world ROTATION basis: which way the joint FACES.
    ///
    /// `joint_world` says where a joint IS. Without this there is no way to
    /// compute the DIRECTION a socketed prop points, so "is this weapon held
    /// correctly" could only be judged from a render - which is how a wrong
    /// grip survived being looked at repeatedly.
    ///
    /// `axis` picks the column (0 = X, 1 = Y, 2 = Z), normalised, so a caller
    /// can rotate the prop's own axis by the socket and get a world direction.
    /// An axis outside 0..=2 is `None`, not the nearest column: it used to be
    /// `axis.clamp(0, 2)`, so asking for axis 3 answered about Z and asking for
    /// axis -1 answered about X - with the same shape of number either way.
    pub fn joint_basis(&self, host: i64, joint: i64, axis: i64, yaw: f32) -> Option<[f32; 3]> {
        let g = self.joint_global_mat(host, joint)?;
        column(&basis_of(&g, yaw), axis)
    }

    /// The WORLD position of every joint of `host`'s current pose, for a host
    /// drawn at that placement: `out[3*j .. 3*j+3]` is joint `j`.
    ///
    /// The batch form of [`Scene::joint_world`], and the reason it exists is
    /// cost, not convenience. A joint's global transform is the product of every
    /// ancestor's local, and those locals come from sampling the whole clip - so
    /// there is no such thing as posing one joint. Asking per joint per axis
    /// therefore re-poses the entire skeleton once per NUMBER: a 65-bone rig read
    /// completely used to cost 195 full poses to produce 195 floats. This costs
    /// one.
    ///
    /// There is no `axis` parameter, which is the point: with the whole answer
    /// returned at once there is no component to select and so no component
    /// index to clamp wrongly.
    ///
    /// `Err(needed)` when `out` cannot hold the whole rig. Never a partial fill:
    /// a caller handed a short buffer would otherwise get a prefix of the
    /// skeleton and no way to tell it from a rig that small.
    #[allow(clippy::too_many_arguments)]
    pub fn joint_worlds(
        &self,
        host: i64,
        x: f32,
        y: f32,
        z: f32,
        yaw: f32,
        scale: f32,
        out: &mut [f32],
    ) -> Result<usize, usize> {
        let globals = self.pose_globals(host).ok_or(0usize)?;
        write_worlds(&globals, placement(x, y, z, yaw, scale), out)
    }

    /// The same for a CLIP sampled at a TIME, rather than for the pose on
    /// screen. The batch form of [`Scene::clip_joint_world`].
    #[allow(clippy::too_many_arguments)]
    pub fn clip_joint_worlds(
        &self,
        host: i64,
        clip: i64,
        time: f32,
        x: f32,
        y: f32,
        z: f32,
        yaw: f32,
        scale: f32,
        out: &mut [f32],
    ) -> Result<usize, usize> {
        let globals = self.clip_globals(host, clip, time).ok_or(0usize)?;
        write_worlds(&globals, placement(x, y, z, yaw, scale), out)
    }

    /// The world rotation BASIS of every joint of `host`'s current pose:
    /// `out[9*j .. 9*j+9]` is joint `j`'s three normalised columns, X then Y
    /// then Z.
    ///
    /// The twin of [`Scene::joint_worlds`], and it ships in the same change on
    /// purpose. Batching positions and leaving directions per-component would
    /// still re-pose the whole skeleton once per number for every caller that
    /// needs to know which way a socket points - which is every caller that
    /// places a weapon - and a half-done unification reads as done to whoever
    /// comes next.
    ///
    /// A degenerate column (a joint scaled to nothing) is written as three NaNs,
    /// so "there is no direction here" cannot be mistaken for a direction.
    pub fn joint_bases(&self, host: i64, yaw: f32, out: &mut [f32]) -> Result<usize, usize> {
        let globals = self.pose_globals(host).ok_or(0usize)?;
        write_bases(&globals, yaw, out)
    }

    /// The same for a CLIP sampled at a TIME. The batch form of
    /// [`Scene::clip_joint_basis`].
    pub fn clip_joint_bases(
        &self,
        host: i64,
        clip: i64,
        time: f32,
        yaw: f32,
        out: &mut [f32],
    ) -> Result<usize, usize> {
        let globals = self.clip_globals(host, clip, time).ok_or(0usize)?;
        write_bases(&globals, yaw, out)
    }

    /// Model-space global transform of every joint in `host`'s CURRENT pose.
    /// `None` when the handle is not a skinned model.
    fn pose_globals(&self, host: i64) -> Option<Vec<Mat4>> {
        let r = self.item(host)?;
        r.player.joint_globals(r.asset.model.as_ref()?)
    }

    /// The same for a CLIP at a TIME. `None` when the handle is not a skinned
    /// model OR when `clip` names no clip on it - the one place that check has
    /// to happen for the whole asset-side family.
    fn clip_globals(&self, host: i64, clip: i64, time: f32) -> Option<Vec<Mat4>> {
        let c = self.clip_of(host, clip)?;
        crate::anim::clip_joint_globals(self.model_of(host)?, c, time)
    }

    /// Where a joint IS when a CLIP is sampled at a TIME, in world space.
    ///
    /// [`Self::joint_world`] answers about the pose on screen. This answers about
    /// the asset, so a rule that owns which move is out and how far through it
    /// can ask where the weapon is without asking the animator anything - and
    /// gets the same answer whether or not that clip is the one playing, whether
    /// the model is on screen, and whether the controller ever loaded.
    ///
    /// The placement is a parameter for the same reason it is on `joint_world`:
    /// a joint's world position is only meaningful against one.
    #[allow(clippy::too_many_arguments)]
    pub fn clip_joint_world(
        &self,
        host: i64,
        clip: i64,
        time: f32,
        joint: i64,
        x: f32,
        y: f32,
        z: f32,
        yaw: f32,
        scale: f32,
    ) -> Option<[f32; 3]> {
        let local = self.clip_joint_pos(host, clip, time, joint)?;
        let p = placement(x, y, z, yaw, scale) * glam::Vec4::new(local[0], local[1], local[2], 1.0);
        Some([p.x, p.y, p.z])
    }

    /// One column of a joint's world rotation basis, sampled from a CLIP at a
    /// TIME: which way a socketed prop POINTS on that frame of that move.
    ///
    /// The direction half of the pair above. A blade is a segment, so a hitbox
    /// on the weapon needs where the fist is and which way the blade leaves it;
    /// with only the first, a hitbox can only ever be a sphere at the hand.
    pub fn clip_joint_basis(
        &self,
        host: i64,
        clip: i64,
        time: f32,
        joint: i64,
        axis: i64,
        yaw: f32,
    ) -> Option<[f32; 3]> {
        let g = self.clip_joint_global_mat(host, clip, time, joint)?;
        column(&basis_of(&g, yaw), axis)
    }

    /// The model-space global transform of `joint` sampled from `clip` at
    /// `time`. `None` for a clip or joint this host does not have.
    pub fn clip_joint_global_mat(
        &self,
        host: i64,
        clip: i64,
        time: f32,
        joint: i64,
    ) -> Option<Mat4> {
        let j = self.joint_of(host, joint)?;
        let c = self.clip_of(host, clip)?;
        crate::anim::clip_joint_global(self.model_of(host)?, c, time, j)
    }

    pub fn clip_joint_pos(&self, host: i64, clip: i64, time: f32, joint: i64) -> Option<[f32; 3]> {
        let t = self.clip_joint_global_mat(host, clip, time, joint)?.w_axis;
        Some([t.x, t.y, t.z])
    }

    pub fn joint_pos(&self, host: i64, joint: i64) -> Option<[f32; 3]> {
        let t = self.joint_global_mat(host, joint)?.w_axis;
        Some([t.x, t.y, t.z])
    }

    /// Draw the host's skeleton as debug lines (parent->child bones) at the
    /// given world transform, for headless rig/hitbox visual audits. Uses the
    /// current animation pose. No-op if the model has no skeleton.
    pub fn debug_skeleton(&mut self, host: i64, host_xform: Mat4, color: Vec3) {
        // Collect (parent_world, child_world) segments first (immutable borrow),
        // then draw (mutable borrow of the renderer).
        let mut segs: Vec<(Vec3, Vec3)> = Vec::new();
        {
            let Some(r) = self.item(host) else {
                return;
            };
            let Some(model) = r.asset.model.as_ref() else {
                return;
            };
            let Some(skel) = model.skeleton.as_ref() else {
                return;
            };
            for (ji, joint) in skel.joints.iter().enumerate() {
                let Some(parent) = joint.parent else { continue };
                let (Some(cg), Some(pg)) = (
                    r.player.joint_global(model, ji),
                    r.player.joint_global(model, parent),
                ) else {
                    continue;
                };
                let cp = host_xform.transform_point3(cg.w_axis.truncate());
                let pp = host_xform.transform_point3(pg.w_axis.truncate());
                segs.push((pp, cp));
            }
        }
        for (a, b) in segs {
            self.renderer.debug_line(a, b, color);
        }
    }

    /// Print every joint index + name of `host` to stdout (bone-discovery helper).
    pub fn dump_joints(&self, host: i64) {
        let Some(item) = self.item(host) else {
            println!("joint dump: bad handle {host}");
            return;
        };
        let Some(model) = item.asset.model.as_ref() else {
            println!("joint dump: no model");
            return;
        };
        let Some(skel) = model.skeleton.as_ref() else {
            println!("joint dump: no skeleton");
            return;
        };
        println!("== joint dump: {} joints ==", skel.joints.len());
        for (i, j) in skel.joints.iter().enumerate() {
            println!("  [{i}] '{}' (parent {:?})", j.name, j.parent);
        }
    }

    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
    ) {
        self.renderer
            .render(device, queue, encoder, view, self.clear);
    }

    /// The post-process this scene is presented through. Set it, then present or
    /// capture; both paths apply it.
    pub fn postfx_mut(&mut self) -> &mut crate::postfx::PostFxParams {
        &mut self.postfx
    }

    /// What the post-process is currently set to.
    pub fn postfx(&self) -> &crate::postfx::PostFxParams {
        &self.postfx
    }

    /// Render this scene into `dst` WITH its post-process applied.
    ///
    /// THE presentation path, and the only one. The live window and an offscreen
    /// capture both go through it, which is the entire point: `r3d_capture` used
    /// to render the scene straight into its readback target and composite
    /// nothing at all, while the window composited a blur, speed lines and the
    /// damage/overclock feedback on top of the identical scene. Two paths that
    /// must agree to be correct are one path that has not been written yet.
    ///
    /// The HUD is composited by the CALLER, afterwards, because the HUD is not
    /// part of the scene - the window uploads a framebuffer the game owns and a
    /// capture is handed one as bytes.
    // Eight parameters, and grouping them would hide the thing that matters:
    // `dst` and `dst_format` must describe the SAME texture, and `w`/`h` must be
    // the size it really is. They are listed so a caller sees all four together.
    #[allow(clippy::too_many_arguments)]
    pub fn render_composited(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dst: &wgpu::TextureView,
        dst_format: wgpu::TextureFormat,
        w: u32,
        h: u32,
    ) {
        let i = self.postfx_index(device, dst_format, w, h);
        // Split borrow: the post-process table and the renderer are different
        // fields, so the scene target can be borrowed from one while the other
        // draws into it.
        let fx = &mut self.postfx_gpu[i];
        let target = fx.target(device, w, h);
        self.renderer
            .render(device, queue, encoder, target, self.clear);
        self.postfx_gpu[i].apply(queue, encoder, dst, &self.postfx);
    }

    /// Render one frame of this scene offscreen at `w` x `h` and read it back as
    /// tightly-packed RGBA8 - the SAME frame the window would present, with the
    /// post-process composited and the HUD (if any) on top.
    ///
    /// The scene's size and camera aspect are RESTORED afterwards. They used to
    /// not be: `r3d_capture_size` called `scene.resize` and left it there, so
    /// taking a screenshot permanently changed every projection the program made
    /// afterwards while `surface_w`/`surface_h` went on reporting the window
    /// size. Measured on a 320x180 window: the world origin at z=-10 projected
    /// to (160.0, 90.0), and after one 1280x720 capture the identical point
    /// projected to (640.0, 360.0). An instrument that changes what it measures
    /// is not an instrument.
    ///
    /// A capture is therefore invisible to the program being captured, which is
    /// the property every check downstream of it depends on.
    pub fn capture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        w: u32,
        h: u32,
        hud: Option<&crate::hud::HudOverlay>,
    ) -> Vec<u8> {
        let (w, h) = (w.max(1), h.max(1));
        let saved = self.size;
        self.resize(device, w, h);
        let tex = crate::offscreen_target(device, w, h);
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        self.render_composited(device, queue, &mut enc, &view, crate::CAPTURE_FORMAT, w, h);
        if let Some(hud) = hud {
            hud.composite(&mut enc, &view);
        }
        queue.submit(Some(enc.finish()));
        let px = crate::readback_rgba8(device, queue, &tex, w, h);
        self.resize(device, saved.0, saved.1);
        px
    }

    /// The [`PostFx`](crate::postfx::PostFx) built for `format`, creating it on
    /// first use.
    ///
    /// A render pipeline is tied to its target's colour format, so a scene
    /// presented to a BGRA surface and the same scene captured into an RGBA
    /// readback buffer need one set of pipelines each. They are kept in a table
    /// rather than one slot so that a program which both presents and captures
    /// does not rebuild five pipelines every frame; there are at most two in
    /// practice, so a linear scan is the whole lookup.
    fn postfx_index(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        w: u32,
        h: u32,
    ) -> usize {
        match self.postfx_gpu.iter().position(|f| f.format() == format) {
            Some(i) => i,
            None => {
                self.postfx_gpu
                    .push(crate::postfx::PostFx::new(device, format, w, h));
                self.postfx_gpu.len() - 1
            }
        }
    }

    /// The item `handle` names, or `None` when it was never issued or has been
    /// freed. Every handle-taking method goes through here or its `_mut`
    /// counterpart, so a stale handle is refused in exactly one place.
    fn item(&self, handle: i64) -> Option<&Renderable> {
        self.items.get(ItemId::from_i64(handle)?)
    }
    fn item_mut(&mut self, handle: i64) -> Option<&mut Renderable> {
        self.items.get_mut(ItemId::from_i64(handle)?)
    }

    /// The model behind `handle`, or `None` when the handle is stale OR names
    /// something that is not a model.
    ///
    /// Both cases matter and neither is the other: a code-built primitive is a
    /// LIVE, CURRENT handle in the very same [`SlotMap`] as a loaded model, so a
    /// generation tag structurally cannot separate them. Every reader that stops
    /// at [`Scene::item`] is therefore answering about a box as if it were a
    /// character - which is how `anim_clip` came to report clip 0 and
    /// `anim_speed` 1.0 for a cube.
    fn model_of(&self, handle: i64) -> Option<&Model> {
        self.item(handle)?.asset.model.as_deref()
    }

    /// THE clip-index check: the clip `clip` names on `handle`'s model, or
    /// `None` when it names nothing.
    ///
    /// One function, because a clip index arrives on two paths - the live
    /// animation calls and the asset-side `clip_joint_*` readers - and two
    /// validators would be two rules that have to agree to be correct. It
    /// rejects a NEGATIVE index as well as an out-of-range one: `r3d_clip_index`
    /// answers -1 for a name a model does not have, and the old `clip.max(0)`
    /// turned that -1 into clip 0, so a typo'd clip NAME played a real,
    /// plausible, entirely different animation and every reader agreed it was
    /// the one asked for.
    ///
    /// Checked against THAT MODEL'S OWN clip list, not against a constant: the
    /// point of the check is that a clip index is only meaningful relative to
    /// the model it indexes.
    pub fn clip_of(&self, handle: i64, clip: i64) -> Option<usize> {
        let m = self.model_of(handle)?;
        let i = usize::try_from(clip).ok()?;
        (i < m.clips.len()).then_some(i)
    }

    /// The same for a JOINT index, against that model's own skeleton. `None`
    /// for a negative index, an index past the end, a model with no skeleton,
    /// a handle that is not a model, and a stale handle.
    pub fn joint_of(&self, handle: i64, joint: i64) -> Option<usize> {
        let skel = self.model_of(handle)?.skeleton.as_ref()?;
        let i = usize::try_from(joint).ok()?;
        (i < skel.joints.len()).then_some(i)
    }

    /// Report a call that was REFUSED because an index or a handle named
    /// nothing, and count it.
    ///
    /// A refusal has to be visible or it is just a quieter version of the silent
    /// wrong answer it replaces. But these are called from frame loops, so a
    /// bare `eprintln!` would print sixty times a second and drown the log it is
    /// meant to stand out in. Each DISTINCT message is printed once; the count
    /// keeps rising, so a test can see that a refusal happened without parsing
    /// stderr, and a caller can see it happened many times.
    ///
    /// The set is capped: it is keyed on a message that contains a handle, and a
    /// program that leaks handles would otherwise turn the diagnostic into an
    /// unbounded leak of its own.
    fn refuse(&self, what: std::fmt::Arguments<'_>) {
        use std::hash::{Hash, Hasher};
        self.refusals.set(self.refusals.get() + 1);
        let msg = what.to_string();
        let mut h = std::collections::hash_map::DefaultHasher::new();
        msg.hash(&mut h);
        let key = h.finish();
        let mut seen = self.complained.borrow_mut();
        if seen.len() < 4096 && seen.insert(key) {
            eprintln!("aurora: {msg}");
        }
    }

    /// How many calls this scene has REFUSED because an index or a handle named
    /// nothing.
    ///
    /// Monotonic, never reset. The in-band half of [`Scene::refuse`]: a check
    /// can assert that a bad index was rejected rather than absorbed, without
    /// depending on stderr.
    pub fn refusals(&self) -> u64 {
        self.refusals.get()
    }
}

/// Complain when a model's skeleton poses to a POINT.
///
/// A clip-only FBX has no rest pose and its translation channels are all zero,
/// so `r3d_load_model` + `r3d_anim_play` collapses the entire upper body onto
/// the hip - and then every joint builtin answers plausible finite coordinates
/// about it. Measured on one: joints 4 through 41 (Spine_03, Neck, Head, both
/// clavicles, shoulders, elbows and hands, all twenty fingers, both prop
/// sockets) every one read exactly
/// `(-0.1420970857143402, 0.7104693055152893, -0.11180800199508667)`, while
/// `r3d_joint_dump` showed the parent hierarchy intact. Nothing said anything:
/// the handle is indistinguishable from a real character's, and the one number
/// that could have told a caller - `r3d_model_extent` - answered 0.0, which was
/// also its bad-handle answer.
///
/// `load_character` exists precisely to prevent this (its `translate`
/// allow-list), and `load_model` accepted the same file in silence. So the file
/// is still loaded - refusing would break every legitimate load of a rig that
/// happens to be small - but the load says so, once, with the numbers.
///
/// The pose checked is the one `anim_play(h, 0)` would produce, not the rest
/// pose, because the rest pose is often FINE on exactly these files and the
/// collapse only appears once a clip is playing.
fn warn_if_pose_collapses(what: &str, model: &Model) {
    let Some(skel) = model.skeleton.as_ref() else {
        return;
    };
    // Two joints cannot say anything: a rig with a root and one child that sit
    // on top of each other is unusual but not broken.
    if skel.joints.len() < 3 {
        return;
    }
    let globals = match crate::anim::clip_joint_globals(model, 0, 0.0) {
        Some(g) => g,
        None => return,
    };
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for g in &globals {
        let t = g.w_axis;
        for (k, v) in [t.x, t.y, t.z].into_iter().enumerate() {
            lo[k] = lo[k].min(v);
            hi[k] = hi[k].max(v);
        }
    }
    let span = (0..3).fold(0.0f32, |m, k| m.max(hi[k] - lo[k]));
    // A millimetre. Every real rig spans centimetres at the very least, and a
    // collapsed one spans single-digit MICRONS - the measured case was 0.002 m
    // across the whole body, and that included the two joints that survived.
    const COLLAPSED: f32 = 1e-3;
    if span < COLLAPSED {
        eprintln!(
            "aurora: {what}: this skeleton POSES TO A POINT - all {} joints land within \\
             {span} m of each other. A clip-only export carries no rest pose and zeroed \\
             translation channels, so playing it collapses the body onto its hip. Load the \\
             CHARACTER file with r3d_load_character and gather this file as a clip with \\
             r3d_clip_add, which is what its translate allow-list is for.",
            skel.joints.len()
        );
    }
}

/// One remembered projection: the view-projection and framebuffer size it was
/// taken under, the world point, and the `(x, y, on_screen)` it produced.
///
/// Keyed on every input the answer depends on, so it cannot go stale - there is
/// no second fact (a "camera has moved" flag) that something has to remember to
/// keep in step with the first.
type ScreenMemo = (Mat4, Vec3, (u32, u32), (f32, f32, bool));

/// The transform a host drawn at `x, y, z`, turned by `yaw` and scaled by
/// `scale` composes its model-space geometry with.
///
/// One function because [`Scene::joint_world`], [`Scene::clip_joint_world`] and
/// both batch forms all need the SAME placement, and four copies of a
/// scale-rotate-translate is four chances to get the order wrong in a way that
/// only shows up on a host that is both turned and offset.
fn placement(x: f32, y: f32, z: f32, yaw: f32, scale: f32) -> Mat4 {
    Mat4::from_scale_rotation_translation(
        glam::Vec3::splat(scale),
        glam::Quat::from_rotation_y(yaw),
        glam::Vec3::new(x, y, z),
    )
}

/// A joint's world rotation basis as three NORMALISED columns - X, then Y, then
/// Z - for a host turned by `yaw`.
///
/// A degenerate column (a bone scaled to nothing) is three NaNs. There is no
/// direction there, and every finite triple is a legitimate direction, so the
/// only honest answer is one that is not a direction at all. The single-column
/// readers turn that back into `None`.
fn basis_of(g: &Mat4, yaw: f32) -> [f32; 9] {
    let m = Mat4::from_rotation_y(yaw) * *g;
    let mut out = [0.0f32; 9];
    for (k, c) in [m.x_axis, m.y_axis, m.z_axis].into_iter().enumerate() {
        let v = glam::Vec3::new(c.x, c.y, c.z);
        let u = if v.length() < 1e-9 {
            glam::Vec3::splat(f32::NAN)
        } else {
            v.normalize()
        };
        out[k * 3..k * 3 + 3].copy_from_slice(&[u.x, u.y, u.z]);
    }
    out
}

/// Column `axis` of a [`basis_of`] triple, or `None` for an axis outside 0..=2
/// or a degenerate column.
fn column(b: &[f32; 9], axis: i64) -> Option<[f32; 3]> {
    let a = usize::try_from(axis).ok().filter(|a| *a < 3)?;
    let c = [b[a * 3], b[a * 3 + 1], b[a * 3 + 2]];
    c.iter().all(|v| v.is_finite()).then_some(c)
}

/// Write one world POSITION per joint into `out`, three floats each.
///
/// `Err(needed)` and nothing written when `out` is too small. The refusal is
/// total on purpose: a partial fill hands back a prefix of the skeleton that is
/// indistinguishable from a shorter rig, and silent truncation is the exact
/// shape of defect this pass exists to remove.
fn write_worlds(globals: &[Mat4], host_xform: Mat4, out: &mut [f32]) -> Result<usize, usize> {
    let need = globals.len() * 3;
    if out.len() < need {
        return Err(need);
    }
    for (j, g) in globals.iter().enumerate() {
        let t = g.w_axis;
        let p = host_xform * glam::Vec4::new(t.x, t.y, t.z, 1.0);
        out[j * 3..j * 3 + 3].copy_from_slice(&[p.x, p.y, p.z]);
    }
    Ok(need)
}

/// Write one world BASIS per joint into `out`, nine floats each. Same refusal
/// rule as [`write_worlds`].
fn write_bases(globals: &[Mat4], yaw: f32, out: &mut [f32]) -> Result<usize, usize> {
    let need = globals.len() * 9;
    if out.len() < need {
        return Err(need);
    }
    for (j, g) in globals.iter().enumerate() {
        out[j * 9..j * 9 + 9].copy_from_slice(&basis_of(g, yaw));
    }
    Ok(need)
}

/// `m` with its scale divided out: same translation, same orientation, unit
/// basis vectors.
///
/// Each basis column is divided by its own length. Deliberately NOT a
/// decompose-to-quaternion-and-recompose, which is the obvious way to write this
/// and is wrong: a MIRRORED bone has a negative determinant, no quaternion can
/// represent a reflection, and the round trip silently drops it - the attached
/// prop comes back flipped on the rig's left-hand side only. An earlier attempt
/// at exactly this was reverted for exactly that reason. Dividing a column by
/// its length changes the column's length and nothing else, so a reflection
/// survives untouched.
///
/// A degenerate column (a collapsed bone, length ~0) is left as it is rather
/// than divided by zero: the prop then draws at the bone's own scale, which is
/// wrong but finite, instead of vanishing into NaN.
fn without_scale(m: Mat4) -> Mat4 {
    fn unit(v: glam::Vec4) -> glam::Vec4 {
        let len = glam::Vec3::new(v.x, v.y, v.z).length();
        if len > 1e-9 {
            v / len
        } else {
            v
        }
    }
    Mat4::from_cols(
        unit(m.x_axis),
        unit(m.y_axis),
        unit(m.z_axis),
        // The translation column is a POSITION, not a direction: normalising it
        // would move the socket to within a metre of the origin.
        m.w_axis,
    )
}

#[cfg(test)]
mod tests;
