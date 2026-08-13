//! glTF (.gltf/.glb) and OBJ model loading: meshes, materials (base color +
//! texture), skeletons (joints, inverse-bind matrices, hierarchy), and skeletal
//! animation clips.

use std::collections::{HashMap, HashSet};

use glam::{Mat4, Quat, Vec3};

use crate::mesh::{MeshData, Vertex};

/// A tightly-packed RGBA8 texture: `(pixels, w, h)`.
pub type Tex = (Vec<u8>, u32, u32);

/// Decode an image file (PNG or JPEG) to tightly-packed RGBA8.
///
/// Lives here rather than in the renderer so that decoding art is the asset
/// layer's job wherever it is triggered from, and so a caller that needs a
/// texture without a GPU - a baker, a test - can still get one.
pub fn load_texture_file(path: &str) -> Result<Tex, String> {
    let img = image::open(path).map_err(|e| format!("load texture {path}: {e}"))?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    Ok((rgba.into_raw(), w, h))
}

/// Decode an image already in memory (an embedded texture) to RGBA8.
pub fn decode_texture(bytes: &[u8]) -> Option<Tex> {
    let img = image::load_from_memory(bytes).ok()?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    Some((rgba.into_raw(), w, h))
}

/// A drawable piece of a model: geometry plus a PBR material.
pub struct Primitive {
    pub mesh: MeshData,
    /// The material's name in the source file, or empty when it has none.
    ///
    /// Kept because a stylised pack routinely ships meshes with no texture
    /// bound, expecting the engine to attach a shared atlas chosen by material
    /// name. Discarding the name would leave nothing to choose it by.
    pub material: String,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub texture: Option<Tex>,
    pub normal_tex: Option<Tex>,
    pub mr_tex: Option<Tex>,
    pub emissive_tex: Option<Tex>,
    /// Whether this primitive carries skinning weights.
    pub skinned: bool,
}

/// One bone.
#[derive(Clone)]
pub struct Joint {
    pub parent: Option<usize>,
    pub inverse_bind: Mat4,
    pub t: Vec3,
    pub r: Quat,
    pub s: Vec3,
    /// glTF node name (e.g. "Hand.R") - lets a game find a bone to attach props to.
    pub name: String,
}

/// A skeleton: joints in skinning order with their default local transforms.
#[derive(Clone)]
pub struct Skeleton {
    pub joints: Vec<Joint>,
}

impl Skeleton {
    pub fn joint_count(&self) -> usize {
        self.joints.len()
    }

    /// Index of the joint with this name, under the ONE name rule.
    ///
    /// This compared with `==`, which made it the third rule for one fact: the
    /// renderer resolves a joint through [`find_name`] (trimmed, case-insensitive,
    /// then tail-after-separator), the retarget does too, and this - the door
    /// `merge` builds a modular character's skeleton through - insisted on exact
    /// bytes. Two parts spelling a bone `Spine_01` and `spine_01` would have
    /// become two joints in the union, while `joint_index` reported one, so the
    /// second would be shadowed and never animate.
    ///
    /// Measured on the shipping assets before changing it: the assembled hero is
    /// 49 joints, unique under both exact and case-folded comparison, so this was
    /// latent rather than live. It is still one fact with two answers, and the
    /// audit recorded that unification as done while this said otherwise.
    ///
    /// Exact-first is what keeps it safe: identical names still win outright, and
    /// only a name that matches nothing exactly falls through to the tail rule.
    pub fn index_of(&self, name: &str) -> Option<usize> {
        find_name(self.joints.iter().map(|j| j.name.as_str()), name)
    }

    /// Merge `other` into this skeleton by bone name, appending anything new.
    ///
    /// A modular pack ships no whole body and no skeleton file: every part
    /// carries only the bones it needs, and the chain above them to hang from. A
    /// hand knows its fingers, a helmet knows the spine, and no single file knows
    /// both. The rig they all belong to therefore exists only as the union of the
    /// parts, and this builds it.
    ///
    /// Shared bones must agree on where they sit. They are the same rig or they
    /// are not, and a silent disagreement is a seam that opens only in some
    /// poses - so a bone further than `tolerance` from its counterpart is an
    /// error rather than an average.
    ///
    /// A joint no part deforms with carries a placeholder identity bind matrix
    /// rather than a measured one, so a real measurement always wins over a
    /// placeholder no matter which part contributed it first.
    ///
    /// Returns how many joints were added.
    pub fn merge(&mut self, other: &Skeleton, tolerance: f32) -> Result<usize, String> {
        let other_rest = other.rest_globals();
        let mut added = 0;
        let mut remaining: Vec<usize> = (0..other.joints.len()).collect();

        // Parents must exist before their children can point at them, and a part
        // is not required to list its joints in any particular order, so this
        // takes repeated passes and adds whatever has become resolvable.
        while !remaining.is_empty() {
            let mut deferred = Vec::new();
            let mut progress = false;

            for &i in &remaining {
                let joint = &other.joints[i];
                let parent = match joint.parent {
                    None => None,
                    Some(p) => match self.index_of(&other.joints[p].name) {
                        Some(k) => Some(k),
                        // Parent not merged yet; try again next pass.
                        None => {
                            deferred.push(i);
                            continue;
                        }
                    },
                };

                match self.index_of(&joint.name) {
                    Some(k) => {
                        let here = self.rest_globals()[k].w_axis.truncate();
                        let there = other_rest[i].w_axis.truncate();
                        let delta = (here - there).length();
                        if delta > tolerance {
                            return Err(format!(
                                "bone `{}` sits {delta:.4} apart between parts - these are not the same rig",
                                joint.name
                            ));
                        }
                        if self.joints[k].inverse_bind == Mat4::IDENTITY
                            && joint.inverse_bind != Mat4::IDENTITY
                        {
                            self.joints[k].inverse_bind = joint.inverse_bind;
                        }
                    }
                    None => {
                        let mut merged = joint.clone();
                        merged.parent = parent;
                        self.joints.push(merged);
                        added += 1;
                    }
                }
                progress = true;
            }

            if !progress {
                let orphan = &other.joints[deferred[0]].name;
                return Err(format!(
                    "bone `{orphan}` has a parent that is not reachable from any part"
                ));
            }
            remaining = deferred;
        }
        Ok(added)
    }

    /// The joint that carries the character's TRAVEL rather than any of its
    /// anatomy: the rig's `root` bone, with the whole body hanging off it.
    ///
    /// Every UE-style rig has one - Unreal requires the name, and Synty, Mixamo
    /// and the DCC exporters all write it - and an animation pack authors the
    /// ground a clip is meant to cover on exactly that bone. That is what makes
    /// travel separable from the pose at all, and the whole of root motion: the
    /// body animates in place and the distance becomes a number the simulation
    /// can move a collider by.
    ///
    /// Identified by NAME, and by the structure around it, because nothing else
    /// survives an animation-only export: those ship no bind data, so a clip's
    /// own rest pose is wherever the exporter left the nodes - for a root-motion
    /// clip, somewhere out along the travel itself. A rest position at the origin
    /// looks like the obvious test and is measurably the wrong one.
    ///
    /// `None` when the topmost joint IS a body part (a hips-rooted rig, which is
    /// what most glTF characters ship). There the root's translation is the
    /// character's bob and lean rather than travel, and lifting it out of the
    /// pose would flatten the animation instead of freeing it.
    pub fn motion_root(&self) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None;
        for (i, j) in self.joints.iter().enumerate() {
            if j.parent.is_some() || !is_root_bone(&j.name) {
                continue;
            }
            let body = self.descendants(i);
            if body == 0 {
                continue;
            }
            // A rig can have several parentless bones - `ik_foot_root` and
            // `ik_hand_root` sit beside the real one. The body hangs off exactly
            // one of them, and that is the one whose travel is the character's.
            if best.is_none_or(|(_, n)| body > n) {
                best = Some((i, body));
            }
        }
        best.map(|(i, _)| i)
    }

    /// How many joints descend from `joint`, however deep.
    fn descendants(&self, joint: usize) -> usize {
        let mut n = 0;
        for i in 0..self.joints.len() {
            if i == joint {
                continue;
            }
            let mut up = self.joints[i].parent;
            // Bounded by the joint count so a malformed parent cycle terminates.
            for _ in 0..self.joints.len() {
                match up {
                    Some(p) if p == joint => {
                        n += 1;
                        break;
                    }
                    Some(p) if p != i => up = self.joints[p].parent,
                    _ => break,
                }
            }
        }
        n
    }

    /// How high the body hangs above the ground in the rest pose, in metres:
    /// hip height, the standard proxy for leg length. What a stride scales with
    /// when a clip moves to a body of a different size.
    ///
    /// Hip height rather than total height because a rig assembled from modular
    /// parts is only as tall as the parts it was given: measure the top of it and
    /// a body loaded without its head reports a shorter character and shortens
    /// every step it takes. The hip is in every assembly by construction - every
    /// part carries the chain up to the root, and that chain runs through it.
    pub fn hip_height(&self) -> f32 {
        let Some(body) = self.body_joint() else {
            return 0.0;
        };
        self.rest_globals()[body].w_axis.y
    }

    /// The joint the body hangs from: the motion root's principal child, or the
    /// topmost body joint on a rig that has no motion root.
    fn body_joint(&self) -> Option<usize> {
        let under = self.motion_root();
        let mut best: Option<(usize, usize)> = None;
        for (i, j) in self.joints.iter().enumerate() {
            if j.parent != under || Some(i) == under {
                continue;
            }
            let body = self.descendants(i);
            if best.is_none_or(|(_, n)| body > n) {
                best = Some((i, body));
            }
        }
        best.map(|(i, _)| i)
    }

    /// Model-space transform of every joint in the rest (bind) pose.
    ///
    /// Joints are stored parent-before-child by both importers, but this does
    /// not rely on that: each joint resolves through its parent chain, so a
    /// skeleton in any order gives the same answer.
    pub fn rest_globals(&self) -> Vec<Mat4> {
        let mut out = vec![None; self.joints.len()];
        for i in 0..self.joints.len() {
            resolve_rest(self, i, &mut out);
        }
        out.into_iter()
            .map(|m| m.unwrap_or(Mat4::IDENTITY))
            .collect()
    }

    /// Per-joint matrices that take bind-space geometry to model space in the
    /// rest pose - the identity transform of the skinning pipeline.
    pub fn bind_matrices(&self) -> Vec<Mat4> {
        let globals = self.rest_globals();
        self.joints
            .iter()
            .enumerate()
            .map(|(i, j)| globals[i] * j.inverse_bind)
            .collect()
    }

    /// Per-joint local TRS with `clip` applied at `time`.
    ///
    /// Joints the clip does not drive keep their authored rest transform, which
    /// is what makes a clip authored for part of a body composable with the
    /// rest of it. `None` yields the rest pose unchanged.
    ///
    /// This is the one clip sampler. It is pure math over a skeleton and a
    /// clip - no playback state, no device - so it lives with the data rather
    /// than in the renderer, and the importer's own verification uses exactly
    /// the code that will pose the character on screen.
    pub fn sample(&self, clip: Option<&Clip>, time: f32) -> (Vec<Vec3>, Vec<Quat>, Vec<Vec3>) {
        let n = self.joints.len();
        let mut t: Vec<Vec3> = self.joints.iter().map(|j| j.t).collect();
        let mut r: Vec<Quat> = self.joints.iter().map(|j| j.r).collect();
        let mut s: Vec<Vec3> = self.joints.iter().map(|j| j.s).collect();
        if let Some(clip) = clip {
            for ch in &clip.channels {
                if ch.joint >= n {
                    continue;
                }
                // A channel with no complete key is a HOLE, not a pose, and there is no value to
                // stand in for one: zero is right for travel, ONE for scale, and identity is a
                // real rotation that would throw away the joint's authored orientation. So the
                // joint keeps its rest transform, which is what an undriven joint gets anyway -
                // a keyless channel becomes harmless by construction instead of by every
                // producer remembering not to emit one.
                match ch.path {
                    Path::Translation => t[ch.joint] = sample_vec3(ch, time).unwrap_or(t[ch.joint]),
                    Path::Scale => s[ch.joint] = sample_vec3(ch, time).unwrap_or(s[ch.joint]),
                    Path::Rotation => r[ch.joint] = sample_quat(ch, time).unwrap_or(r[ch.joint]),
                }
            }
        }
        (t, r, s)
    }

    /// Model-space transform of every joint for a local TRS pose.
    pub fn globals(&self, t: &[Vec3], r: &[Quat], s: &[Vec3]) -> Vec<Mat4> {
        let local: Vec<Mat4> = (0..self.joints.len())
            .map(|i| Mat4::from_scale_rotation_translation(s[i], r[i], t[i]))
            .collect();
        let mut out = vec![None; self.joints.len()];
        for i in 0..self.joints.len() {
            resolve_pose(self, &local, i, &mut out);
        }
        out.into_iter()
            .map(|m| m.unwrap_or(Mat4::IDENTITY))
            .collect()
    }
}

/// Resolve one joint's global for a posed skeleton, memoizing into `out`.
///
/// Iterative for the same reason as [`resolve_rest`]: a self-parented joint in a
/// malformed file must not take the stack down with it.
fn resolve_pose(skel: &Skeleton, local: &[Mat4], joint: usize, out: &mut [Option<Mat4>]) {
    let mut chain = Vec::new();
    let mut cur = Some(joint);
    while let Some(i) = cur {
        if out[i].is_some() || chain.contains(&i) {
            break;
        }
        chain.push(i);
        cur = skel.joints[i].parent;
    }
    for &i in chain.iter().rev() {
        // A root joint's local already folds in every non-joint ancestor above
        // it, so it composes against the world rather than against a parent.
        out[i] = Some(match skel.joints[i].parent {
            Some(p) if p != i => out[p].unwrap_or(Mat4::IDENTITY) * local[i],
            _ => local[i],
        });
    }
}

/// Find the key interval `[i, i+1]` containing `time` and the fraction within.
fn locate(times: &[f32], time: f32) -> (usize, usize, f32) {
    if times.is_empty() {
        return (0, 0, 0.0);
    }
    if time <= times[0] {
        return (0, 0, 0.0);
    }
    let last = times.len() - 1;
    if time >= times[last] {
        return (last, last, 0.0);
    }
    let mut i = 0;
    while i + 1 < times.len() && times[i + 1] < time {
        i += 1;
    }
    let (a, b) = (times[i], times[i + 1]);
    let f = if b > a { (time - a) / (b - a) } else { 0.0 };
    (i, i + 1, f)
}

fn sample_vec3(ch: &Channel, time: f32) -> Option<Vec3> {
    sample_track3(&ch.times, &ch.values, ch.interp, time)
}

/// Sample a 3-per-key track. Shared by bone translation/scale channels and by
/// the root motion track, so a clip's travel and its pose can never come to
/// disagree about what a key at a given time means.
///
/// `None` when the track holds no complete key. That is not the same fact as a
/// zero, and the difference is a model on screen or a model collapsed to a
/// point: the caller knows what an absent key means for what it is asking, and
/// this function does not.
fn sample_track3(times: &[f32], values: &[f32], interp: Interp, time: f32) -> Option<Vec3> {
    // A cubic key is THREE entries wide - in-tangent, value, out-tangent - so
    // the shortest complete key is 9 floats, not 3. Asking for 3 here is what
    // let a half-written cubic key through to an indexing panic.
    let stride = stride3(interp);
    if values.len() < stride {
        return None;
    }
    let (i0, i1, f) = locate(times, time);
    // The VALUE sits at the middle of a cubic key and at the start of any other.
    let at = |k: usize| {
        let base = k * stride + if interp == Interp::CubicSpline { 3 } else { 0 };
        Vec3::new(values[base], values[base + 1], values[base + 2])
    };
    if interp == Interp::Step || i0 == i1 {
        return Some(at(i0));
    }
    if interp != Interp::CubicSpline {
        return Some(at(i0).lerp(at(i1), f));
    }
    // glTF's cubic spline is a Hermite between the two keys, with the tangents
    // scaled by the interval - they are authored per unit time, so a key pair
    // an eighth of a second apart contributes an eighth of its tangent.
    let dt = times[i1] - times[i0];
    let out_tangent = |k: usize| {
        let b = k * stride + 6;
        Vec3::new(values[b], values[b + 1], values[b + 2])
    };
    let in_tangent = |k: usize| {
        let b = k * stride;
        Vec3::new(values[b], values[b + 1], values[b + 2])
    };
    Some(hermite(
        at(i0),
        out_tangent(i0) * dt,
        at(i1),
        in_tangent(i1) * dt,
        f,
    ))
}

/// How many floats one key occupies, for a track of `n` components per value.
///
/// One place, because the loader, the samplers and any future validator must
/// agree about it - and the defect this fixes was exactly two of them not
/// agreeing: keys 3 floats wide read out of a channel storing 9.
fn stride_for(interp: Interp, components: usize) -> usize {
    if interp == Interp::CubicSpline {
        components * 3
    } else {
        components
    }
}

fn stride3(interp: Interp) -> usize {
    stride_for(interp, 3)
}

/// The cubic Hermite glTF specifies, per component.
///
/// Written once and used by both samplers rather than inlined twice: a rotation
/// is this same curve on four components, and two copies of a spline basis is
/// two chances to get a sign wrong in a way that looks plausible on screen.
fn hermite(p0: Vec3, m0: Vec3, p1: Vec3, m1: Vec3, t: f32) -> Vec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    p0 * (2.0 * t3 - 3.0 * t2 + 1.0)
        + m0 * (t3 - 2.0 * t2 + t)
        + p1 * (-2.0 * t3 + 3.0 * t2)
        + m1 * (t3 - t2)
}

/// Sample a rotation channel, `None` when it holds no complete key.
fn sample_quat(ch: &Channel, time: f32) -> Option<Quat> {
    let stride = stride_for(ch.interp, 4);
    if ch.values.len() < stride {
        return None;
    }
    let (i0, i1, f) = locate(&ch.times, time);
    let raw = |b: usize| {
        Quat::from_xyzw(
            ch.values[b],
            ch.values[b + 1],
            ch.values[b + 2],
            ch.values[b + 3],
        )
    };
    // NOT normalized here: a TANGENT is not a rotation and normalizing one is
    // meaningless. Only the sampled result is.
    let at = |k: usize| {
        raw(k * stride
            + if ch.interp == Interp::CubicSpline {
                4
            } else {
                0
            })
    };

    if ch.interp == Interp::Step || i0 == i1 {
        return Some(at(i0).normalize());
    }
    if ch.interp != Interp::CubicSpline {
        return Some(at(i0).normalize().slerp(at(i1).normalize(), f));
    }
    // glTF says cubic rotations are interpolated componentwise and normalized
    // afterwards - NOT slerped. Slerping the values while ignoring the tangents
    // would be a different curve that happens to pass through the same keys,
    // which is the kind of wrong that only shows up as a subtly bad arc.
    let dt = times_gap(&ch.times, i0, i1);
    let out_tangent = |k: usize| raw(k * stride + 8);
    let in_tangent = |k: usize| raw(k * stride);
    let p0 = at(i0);
    let p1 = at(i1);
    let m0 = out_tangent(i0);
    let m1 = in_tangent(i1);
    let t2 = f * f;
    let t3 = t2 * f;
    let (a, b, c, d) = (
        2.0 * t3 - 3.0 * t2 + 1.0,
        (t3 - 2.0 * t2 + f) * dt,
        -2.0 * t3 + 3.0 * t2,
        (t3 - t2) * dt,
    );
    Some(
        Quat::from_xyzw(
            p0.x * a + m0.x * b + p1.x * c + m1.x * d,
            p0.y * a + m0.y * b + p1.y * c + m1.y * d,
            p0.z * a + m0.z * b + p1.z * c + m1.z * d,
            p0.w * a + m0.w * b + p1.w * c + m1.w * d,
        )
        .normalize(),
    )
}

fn times_gap(times: &[f32], i0: usize, i1: usize) -> f32 {
    match (times.get(i0), times.get(i1)) {
        (Some(a), Some(b)) => b - a,
        _ => 0.0,
    }
}

/// Resolve one joint's rest global, memoizing into `out`.
///
/// Iterative rather than recursive: a corrupt file can name a joint its own
/// ancestor, and a recursive walk would blow the stack instead of reporting a
/// bad asset. The visited set makes a cycle terminate at identity.
fn resolve_rest(skel: &Skeleton, joint: usize, out: &mut [Option<Mat4>]) {
    let mut chain = Vec::new();
    let mut cur = Some(joint);
    while let Some(i) = cur {
        if out[i].is_some() || chain.contains(&i) {
            break;
        }
        chain.push(i);
        cur = skel.joints[i].parent;
    }
    for &i in chain.iter().rev() {
        let j = &skel.joints[i];
        let local = Mat4::from_scale_rotation_translation(j.s, j.r, j.t);
        out[i] = Some(match j.parent {
            Some(p) => out[p].unwrap_or(Mat4::IDENTITY) * local,
            None => local,
        });
    }
}

/// The name proper, with any exporter decoration stripped: the segment after the
/// last `:` or `|`, trimmed.
///
/// Exporters prefix a bone or clip with the namespace or armature it came from
/// (`mixamorig:Spine_01`, `CharacterArmature|Walk`), and that prefix is an export
/// setting rather than authored intent.
pub fn name_tail(name: &str) -> &str {
    name.rsplit([':', '|']).next().unwrap_or(name).trim()
}

/// Whether two bone or clip names name the same thing: equal ignoring case, or
/// equal once the exporter's decoration is stripped from BOTH.
///
/// Symmetric on purpose. A decorated name can turn up on either side - a source
/// rig's `Armature|Hips` looked up in a target that spells it `Hips`, or a game
/// asking for `mixamorig:Spine_01` on a rig that does not - and a rule that only
/// undecorates one side answers those two questions differently.
///
/// THE one rule. It used to be three that disagreed: this one, a `|`-only copy in
/// the renderer's clip lookup, and an exact-only compare in the retarget - so a
/// decorated bone silently dropped its channel, which is the class of failure the
/// lost root motion already was.
pub fn names_match(a: &str, b: &str) -> bool {
    a.trim().eq_ignore_ascii_case(b.trim()) || name_tail(a).eq_ignore_ascii_case(name_tail(b))
}

/// The position of `want` in `names` under [`names_match`], or `None`.
///
/// Exact matches are searched for across the WHOLE list before any decorated one,
/// so a model that really does have a clip called `Walk` is never beaten by some
/// other armature's `Rig|Walk`.
pub fn find_name<'a, I>(mut names: I, want: &str) -> Option<usize>
where
    I: Iterator<Item = &'a str> + Clone,
{
    let want = want.trim();
    if let Some(i) = names
        .clone()
        .position(|n| n.trim().eq_ignore_ascii_case(want))
    {
        return Some(i);
    }
    let want = name_tail(want);
    names.position(|n| name_tail(n).eq_ignore_ascii_case(want))
}

/// Whether a bone name is the rig's motion root - the same name rule as
/// everything else, because it is the same function.
fn is_root_bone(name: &str) -> bool {
    names_match(name, "root")
}

/// Which transform component an animation channel drives.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Path {
    Translation,
    Rotation,
    Scale,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Interp {
    Linear,
    Step,
    /// Three values per key: in-tangent, VALUE, out-tangent.
    ///
    /// The stride is the whole point of naming it. Folded into `Linear` - which
    /// is what `_ =>` did - the samplers read `values[k * n]` against keys that
    /// are `3 * n` wide, so key 0's sample is key 0's IN-TANGENT. In range,
    /// plausible duration, no diagnostic.
    CubicSpline,
}

#[derive(Clone, Debug)]
pub struct Channel {
    pub joint: usize,
    pub path: Path,
    pub interp: Interp,
    pub times: Vec<f32>,
    /// Flattened values: 3 per key for T/S, 4 per key for R (xyzw).
    pub values: Vec<f32>,
}

/// The ground a clip is authored to cover, as a position over time in the
/// model's own space. Addressed to no joint, because it is the character's
/// travel and not any bone's pose.
#[derive(Clone, Debug)]
pub struct RootMotion {
    pub interp: Interp,
    pub times: Vec<f32>,
    /// Flattened positions, 3 per key.
    pub values: Vec<f32>,
}

/// A named animation: a set of per-joint TRS channels, plus the travel the clip
/// covers.
#[derive(Clone, Debug)]
pub struct Clip {
    pub name: String,
    pub duration: f32,
    pub channels: Vec<Channel>,
    /// The clip's ROOT MOTION: how far the character moves over the clip,
    /// lifted out of the pose at import (see [`Skeleton::motion_root`]).
    ///
    /// The pose and the travel are two different facts and a character needs
    /// both, separately. Left in the pose, a lunge slides the mesh a metre
    /// forward while its collider stays put, and nothing downstream can see how
    /// far it went; taken out, the body animates in place and the distance is a
    /// number the simulation moves the character by - so the mesh, the collider
    /// and the hitbox are still one thing at the end of the swing.
    ///
    /// `None` for a clip that authors no travel, which is most of them: a
    /// locomotion loop is authored in place on purpose, because the game decides
    /// how fast it walks.
    pub root: Option<RootMotion>,
}

/// Everything a retarget needs to move a clip from one rig to another.
pub struct Retarget<'a> {
    /// The skeleton the clip's channel indices address - the one that came out
    /// of the clip's own file.
    pub source: &'a Skeleton,
    /// The source rig's TRUE rest pose, by bone name.
    ///
    /// Usually this is `source`, but not for a clip-only export: those ship no
    /// bind data, so every joint's rest transform is a placeholder and cannot be
    /// used as the reference the motion was authored against. An animation pack
    /// that ships clips without a rig also ships the rig they were authored on,
    /// and that is what belongs here.
    pub source_rest: &'a Skeleton,
    /// The skeleton to retarget onto.
    pub target: &'a Skeleton,
    /// Source bone name to target bone name, for the bones whose names differ.
    pub rename: &'a [(&'a str, &'a str)],
    /// Target bones allowed to take translation from the clip - normally just
    /// the root or the hips.
    pub translate: &'a [&'a str],
}

impl Retarget<'_> {
    /// The target bone a source bone maps to.
    fn target_name<'n>(&self, source_name: &'n str) -> &'n str
    where
        Self: 'n,
    {
        self.rename
            .iter()
            .find(|(a, _)| names_match(a, source_name))
            .map(|(_, b)| *b)
            .unwrap_or(source_name)
    }

    fn joint_by_name<'s>(skel: &'s Skeleton, name: &str) -> Option<(usize, &'s Joint)> {
        find_name(skel.joints.iter().map(|j| j.name.as_str()), name).map(|i| (i, &skel.joints[i]))
    }
}

/// Joint indices ordered so a parent always precedes its children.
///
/// Both importers already emit depth-first order, but composing a chain is not
/// something to leave resting on that: a skeleton assembled by hand or edited by
/// a tool need not be sorted, and the failure would be a silently wrong pose
/// rather than an error.
fn parents_first(skel: &Skeleton) -> Vec<usize> {
    let mut depth = vec![0u32; skel.joints.len()];
    for (i, slot) in depth.iter_mut().enumerate() {
        let mut d = 0;
        let mut p = skel.joints[i].parent;
        // Bounded by the joint count so a parent cycle cannot spin here.
        while let Some(j) = p {
            if j == i || d as usize > skel.joints.len() {
                break;
            }
            d += 1;
            p = skel.joints[j].parent;
        }
        *slot = d;
    }
    let mut order: Vec<usize> = (0..skel.joints.len()).collect();
    order.sort_by_key(|&i| depth[i]);
    order
}

/// Per-joint world-space rotation for a posed skeleton.
fn global_rotations(skel: &Skeleton, r: &[Quat], order: &[usize]) -> Vec<Quat> {
    let mut out = vec![Quat::IDENTITY; skel.joints.len()];
    for &i in order {
        out[i] = match skel.joints[i].parent {
            Some(p) if p != i => out[p] * r[i],
            _ => r[i],
        };
    }
    out
}

/// Per-joint world-space rotation in the rest pose.
fn rest_global_rotations(skel: &Skeleton) -> Vec<Quat> {
    let locals: Vec<Quat> = skel.joints.iter().map(|j| j.r).collect();
    global_rotations(skel, &locals, &parents_first(skel))
}

impl Clip {
    /// Where this clip's root motion stands at `time`, in the model's own space.
    ///
    /// The origin for a clip that authors no travel, so nothing calling this has
    /// to ask first - and the difference between two of these is zero, which is
    /// the right answer for a clip that does not move.
    pub fn root_pos(&self, time: f32) -> Vec3 {
        match &self.root {
            // A track with no keys covers no ground, which is what the origin means here.
            Some(rm) => sample_track3(&rm.times, &rm.values, rm.interp, time).unwrap_or(Vec3::ZERO),
            None => Vec3::ZERO,
        }
    }

    /// The travel one whole pass of this clip covers - what a looping clip adds
    /// each time it comes round.
    pub fn root_pass(&self) -> Vec3 {
        match &self.root {
            Some(_) => self.root_pos(self.duration) - self.root_pos(0.0),
            None => Vec3::ZERO,
        }
    }

    /// Rewrite this clip's channels to address `target`'s joints instead of
    /// `source`'s, matching by bone name.
    ///
    /// This is the whole of retargeting when two rigs share a rest pose - the
    /// usual case for a pack whose animations and characters were built to the
    /// same proportions, and the case worth checking for before reaching for
    /// anything heavier. A channel holds a rotation in its joint's parent frame,
    /// so if the joint sits in the same place on both skeletons the rotation
    /// means the same thing on both and only the addressing has to change. Rigs
    /// that genuinely differ in proportion need rest-relative transfer and limb
    /// scaling; this is not that, and does not pretend to be.
    ///
    /// `rename` maps a source bone name to a target bone name. Names absent from
    /// it are matched as they are, case-insensitively, so a map need only list
    /// the bones whose names actually differ.
    ///
    /// `translate` names the TARGET bones permitted to take their translation
    /// from the clip. Everything else keeps the target skeleton's own bone
    /// offsets, and only rotation transfers.
    ///
    /// That restriction is the difference between an animated character and a
    /// heap. A clip-only export carries no bone offsets at all - every joint's
    /// local translation is zero and the motion lives entirely in rotations,
    /// because the file is meant to drive a skeleton it does not ship. Copying
    /// those translations across replaces a character's real bone lengths with
    /// zero and collapses the whole body onto its hip. Bone offsets belong to
    /// the skeleton; only the root's travel belongs to the clip, which is why
    /// that one bone has to be named explicitly.
    ///
    /// Channels naming a joint the target lacks are dropped - a source rig
    /// routinely drives bones no character has, like a jaw or a weapon socket.
    /// A clip where NOTHING matched is an error rather than an empty clip,
    /// because that means the map is wrong and silence would hide it.
    ///
    /// The clip's ROOT MOTION comes across too, scaled by the proportion between
    /// the two rigs. It is not a bone channel and so cannot be matched by name -
    /// which is exactly how an authored lunge used to be lost here. The source
    /// pack puts the travel on a `Root` bone the target character does not have,
    /// so every distance a moveset was authored to cover was dropped on the floor
    /// and every attack played on the spot.
    pub fn retarget(&self, opts: &Retarget) -> Result<Clip, String> {
        // One timeline for the whole clip.
        //
        // A joint's WORLD rotation depends on its ancestors', so a channel
        // cannot be transformed on its own - the spine has to be known at the
        // same instant as the hip. Every key time in the clip is gathered into a
        // single sorted timeline and the whole pose is resampled at each. For a
        // baked export every channel already shares one set of times, so this
        // costs nothing there.
        let mut times: Vec<f32> = self
            .channels
            .iter()
            .flat_map(|c| c.times.iter().copied())
            .collect();
        times.sort_by(f32::total_cmp);
        times.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
        if times.is_empty() && self.root.is_none() {
            return Err(format!("clip {} has no keyframes", self.name));
        }

        // Source joint -> target joint, for the bones present on both.
        let mut pairs = Vec::new();
        let mut dropped = Vec::new();
        for (si, from) in opts.source.joints.iter().enumerate() {
            let want = opts.target_name(&from.name);
            match Retarget::joint_by_name(opts.target, want) {
                Some((ti, _)) => pairs.push((si, ti, want.to_string())),
                None => dropped.push(from.name.clone()),
            }
        }
        if pairs.is_empty() {
            return Err(format!(
                "clip {} retargeted to nothing: none of its {} joints matched the target \
                 skeleton, so the bone map is wrong",
                self.name,
                dropped.len()
            ));
        }

        // Rest references. The source's comes from the rig the motion was
        // authored on, matched by source name, because a clip-only export's own
        // rest is a placeholder.
        let source_rest_g = rest_global_rotations(opts.source_rest);
        let target_rest_g = rest_global_rotations(opts.target);
        let target_order = parents_first(opts.target);
        let source_order = parents_first(opts.source);

        let mut src_rest_of = vec![None; opts.source.joints.len()];
        for (si, from) in opts.source.joints.iter().enumerate() {
            src_rest_of[si] = Retarget::joint_by_name(opts.source_rest, &from.name).map(|(i, _)| i);
        }

        // Resample: world-space delta from rest, re-expressed on the target.
        let mut rot_tracks: Vec<Vec<f32>> = vec![Vec::with_capacity(times.len() * 4); pairs.len()];
        for &t in &times {
            let (_, src_local_r, _) = opts.source.sample(Some(self), t);
            let src_g = global_rotations(opts.source, &src_local_r, &source_order);

            // Target world rotations at this instant: driven joints take the
            // source's motion, the rest hold their rest orientation so a chain
            // through an undriven bone still composes.
            let mut want_g: Vec<Option<Quat>> = vec![None; opts.target.joints.len()];
            for (si, ti, _) in &pairs {
                if let Some(sr) = src_rest_of[*si] {
                    let delta = src_g[*si] * source_rest_g[sr].inverse();
                    want_g[*ti] = Some((delta * target_rest_g[*ti]).normalize());
                }
            }

            let mut tgt_g = vec![Quat::IDENTITY; opts.target.joints.len()];
            let mut tgt_local = vec![Quat::IDENTITY; opts.target.joints.len()];
            for &ti in &target_order {
                let parent_g = match opts.target.joints[ti].parent {
                    Some(p) if p != ti => tgt_g[p],
                    _ => Quat::IDENTITY,
                };
                tgt_g[ti] = want_g[ti].unwrap_or(parent_g * opts.target.joints[ti].r);
                tgt_local[ti] = (parent_g.inverse() * tgt_g[ti]).normalize();
            }

            for (k, (_, ti, _)) in pairs.iter().enumerate() {
                let q = tgt_local[*ti];
                rot_tracks[k].extend_from_slice(&[q.x, q.y, q.z, q.w]);
            }
        }

        let mut channels = Vec::with_capacity(pairs.len() + 1);
        // A clip that is nothing but travel poses no bone, so it gets no tracks at
        // all rather than keyless ones: a channel with no keys is a hole, not an
        // empty pose. `Skeleton::sample` holds the joint's REST transform for one
        // either way now, so this is tidiness rather than a duty owed to it - the
        // sampler's correctness no longer rests on every producer remembering.
        if !times.is_empty() {
            for (k, (_, ti, _)) in pairs.iter().enumerate() {
                channels.push(Channel {
                    joint: *ti,
                    path: Path::Rotation,
                    interp: Interp::Linear,
                    times: times.clone(),
                    values: std::mem::take(&mut rot_tracks[k]),
                });
            }
        }

        // Root travel, carried over as the same distance relative to the body.
        // Scale is never transferred: a clip that does not author it still
        // reports the source rig's own, and on a rig whose root carries a unit
        // conversion that resizes the character.
        for ch in self.channels.iter().filter(|c| c.path == Path::Translation) {
            let Some(from) = opts.source.joints.get(ch.joint) else {
                continue;
            };
            let want = opts.target_name(&from.name);
            if !opts.translate.iter().any(|n| names_match(n, want)) {
                continue;
            }
            let Some((ti, to_rest)) = Retarget::joint_by_name(opts.target, want) else {
                continue;
            };
            let scale = src_rest_of[ch.joint]
                .map(|i| {
                    let (a, b) = (to_rest.t.length(), opts.source_rest.joints[i].t.length());
                    if b > 1e-6 {
                        a / b
                    } else {
                        1.0
                    }
                })
                .unwrap_or(1.0);
            channels.push(Channel {
                joint: ti,
                path: Path::Translation,
                interp: ch.interp,
                times: ch.times.clone(),
                values: ch.values.iter().map(|v| v * scale).collect(),
            });
        }

        if channels.is_empty() && self.root.is_none() {
            return Err(format!(
                "clip {} retargeted to nothing: none of its {} joints matched the target \
                 skeleton, so the bone map is wrong",
                self.name,
                dropped.len()
            ));
        }

        // The travel, at the target's size. A stride is a proportion of the body
        // that walks it: replayed unscaled on a three-metre troll the same clip
        // would mince, and on a child it would skate.
        let scale = rig_scale(opts.source_rest, opts.target);
        let root = self.root.as_ref().map(|rm| RootMotion {
            interp: rm.interp,
            times: rm.times.clone(),
            values: rm.values.iter().map(|v| v * scale).collect(),
        });

        Ok(Clip {
            name: self.name.clone(),
            duration: self.duration,
            channels,
            root,
        })
    }
}

/// How much longer a stride authored on `source` is when the body walking it is
/// `target`: the ratio of the two rigs' hip heights, 1.0 when either is
/// unmeasurable.
fn rig_scale(source: &Skeleton, target: &Skeleton) -> f32 {
    let (a, b) = (target.hip_height(), source.hip_height());
    if a > 1e-6 && b > 1e-6 {
        a / b
    } else {
        1.0
    }
}

/// A loaded model: drawable primitives, an optional skeleton, and clips.
pub struct Model {
    pub primitives: Vec<Primitive>,
    pub skeleton: Option<Skeleton>,
    pub clips: Vec<Clip>,
}

impl Model {
    /// Axis-aligned bounds of this model as it is actually drawn, in model
    /// space: `[min_x, min_y, min_z, max_x, max_y, max_z]`.
    ///
    /// Use this, not [`MeshData::bounds`], to size anything that must match what
    /// appears on screen - a collider, a culling volume, a camera framing. A
    /// skinned mesh's vertices live in the source file's bind space, which for
    /// an FBX authored in centimetres is a hundred times the model's real size;
    /// only after the bind matrices are applied is the geometry in model space.
    /// Static primitives are already there and are measured as they are.
    pub fn bind_pose_bounds(&self) -> [f32; 6] {
        let bind = self.skeleton.as_ref().map(|s| s.bind_matrices());
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        let mut any = false;

        for prim in &self.primitives {
            for v in &prim.mesh.vertices {
                let p = Vec3::from(v.pos);
                let p = match (prim.skinned, &bind) {
                    (true, Some(bind)) => {
                        let mut acc = Vec3::ZERO;
                        let mut total = 0.0;
                        for k in 0..4 {
                            let w = v.weights[k];
                            let j = v.joints[k] as usize;
                            if w > 0.0 && j < bind.len() {
                                acc += w * bind[j].transform_point3(p);
                                total += w;
                            }
                        }
                        // An unweighted vertex would collapse to the origin and
                        // drag the bounds with it; leave it where it lies.
                        if total > 0.0 {
                            acc / total
                        } else {
                            p
                        }
                    }
                    _ => p,
                };
                lo = lo.min(p);
                hi = hi.max(p);
                any = true;
            }
        }

        if !any {
            return [0.0; 6];
        }
        [lo.x, lo.y, lo.z, hi.x, hi.y, hi.z]
    }

    /// Rebind this model's skinning onto `target`, matching joints by name.
    ///
    /// This is what makes a modular character possible. Each part is authored as
    /// its own file with its own skeleton - a head exports eight joints, a
    /// forearm eight different ones - and its vertices index that private list.
    /// Rewriting those indices into a shared skeleton's order lets one pose
    /// drive every part, so a character assembled from a dozen meshes animates
    /// as one body and costs one pose evaluation rather than a dozen.
    ///
    /// A part may cover any subset of the target's joints; that is the normal
    /// case. What it may not do is disagree about where those joints sit at
    /// bind time, because a shared pose is applied as
    /// `target_global[joint] * inverse_bind[joint]` and only one inverse bind
    /// per joint survives. Parts whose bind pose differs by more than
    /// `tolerance` are rejected by name rather than silently skinned to a
    /// slightly wrong body, which reads on screen as a seam that pulls apart
    /// only in certain poses and is miserable to track down later.
    ///
    /// On success the model adopts `target` as its skeleton and reports how many
    /// influences were rewritten. On failure the model is left untouched.
    pub fn rebind_skin(&mut self, target: &Skeleton, tolerance: f32) -> Result<usize, String> {
        let Some(source) = &self.skeleton else {
            return Err("model has no skeleton to rebind".into());
        };

        // THE one name rule, not a third spelling of it. This built its own
        // `HashMap<&str, usize>` keyed on the raw joint name and queried it with
        // the raw name - byte-exact, so blind to the case and decoration that
        // `find_name` exists to see through. Merge, retarget and the renderer's
        // joint lookup all normalise; this did not, so a part whose bones are
        // spelled `Armature|Pelvis` was refused by a target that spells them
        // `Pelvis`, with "carries weight in this part but is absent from the
        // target skeleton" - a valid part rejected at load.
        //
        // `Skeleton::index_of` is that rule and was itself brought onto it after
        // being one of the three that disagreed; this was the last one off.
        //
        // Linear per joint rather than a map: an assembled body is tens of
        // joints and a part carries a few, once at load. A map would have to be
        // keyed by the same normalisation to be correct, which is the second
        // implementation this removes.
        let remap: Vec<Option<u32>> = source
            .joints
            .iter()
            .map(|j| target.index_of(&j.name).map(|i| i as u32))
            .collect();

        // Which joints this part actually deforms with.
        //
        // Only these matter. A part's skeleton also carries the chain above what
        // it deforms - a head exports the spine and pelvis purely so its neck
        // has somewhere to hang from - and those joints have no skin cluster,
        // hence no bind matrix, only a placeholder identity. Checking them
        // against the target's real bind matrices compares a measurement to a
        // placeholder and rejects every part that is doing nothing wrong.
        let mut weighted = vec![false; source.joints.len()];
        for prim in self.primitives.iter().filter(|p| p.skinned) {
            for v in &prim.mesh.vertices {
                for k in 0..4 {
                    if v.weights[k] > 0.0 {
                        let j = v.joints[k] as usize;
                        if j >= source.joints.len() {
                            return Err(format!(
                                "a vertex is weighted to joint {j}, past the end of this part's \
                                 {}-joint skeleton",
                                source.joints.len()
                            ));
                        }
                        weighted[j] = true;
                    }
                }
            }
        }

        // Validate before touching a vertex, so a rejected part is left exactly
        // as it was.
        for (i, joint) in source.joints.iter().enumerate() {
            if !weighted[i] {
                continue;
            }
            let Some(to) = remap[i] else {
                return Err(format!(
                    "joint {} carries weight in this part but is absent from the target skeleton",
                    joint.name
                ));
            };
            let drift = (joint.inverse_bind - target.joints[to as usize].inverse_bind)
                .to_cols_array()
                .iter()
                .fold(0.0f32, |acc, d| acc.max(d.abs()));
            if drift > tolerance {
                return Err(format!(
                    "joint {} binds differently in this part than in the target skeleton \
                     (largest difference {drift}, tolerance {tolerance})",
                    joint.name
                ));
            }
        }

        let mut rewritten = 0;
        for prim in self.primitives.iter_mut().filter(|p| p.skinned) {
            for v in &mut prim.mesh.vertices {
                for k in 0..4 {
                    if v.weights[k] > 0.0 {
                        v.joints[k] = remap[v.joints[k] as usize].expect("validated above");
                        rewritten += 1;
                    } else {
                        // An unweighted slot indexes nothing meaningful. Point it
                        // at a joint that exists so the palette lookup stays in
                        // bounds whatever the source file left here.
                        v.joints[k] = 0;
                    }
                }
            }
        }

        self.skeleton = Some(target.clone());
        Ok(rewritten)
    }

    /// Load the clips from `path` and add them to this model, retargeted onto
    /// its skeleton.
    ///
    /// A moveset ships as one file per clip, authored against a rig that is not
    /// the character's - a library of a few hundred animations is exported once
    /// and every character in the project is expected to borrow from it. This
    /// reads such a file, discards its geometry and its skeleton, and keeps the
    /// motion addressed to bones this model actually has.
    ///
    /// Returns the number of clips added. Clips that retarget to nothing are
    /// reported and skipped rather than aborting the whole file, so one bad
    /// export does not cost a library.
    pub fn add_clips_from(
        &mut self,
        path: &str,
        source_rest: &Skeleton,
        rename: &[(&str, &str)],
        translate: &[&str],
    ) -> Result<usize, String> {
        let Some(target) = &self.skeleton else {
            return Err(format!("cannot add clips to {path}: model has no skeleton"));
        };
        let added = retargeted_clips(path, source_rest, target, rename, translate)?;
        let n = added.len();
        self.clips.extend(added);
        Ok(n)
    }

    /// Load just the skeleton from a file, for use as a retargeting reference.
    ///
    /// An animation pack ships the rig its clips were authored on precisely so
    /// this is possible; the clips themselves carry no usable rest pose.
    pub fn load_skeleton(path: &str) -> Result<Skeleton, String> {
        Model::load(path)?
            .skeleton
            .ok_or_else(|| format!("{path} has no skeleton"))
    }

    /// Load a model by file extension (`.gltf`/`.glb`, `.obj`, or `.fbx`),
    /// PREFERRING a baked one when there is a current one beside it.
    ///
    /// The bake is the whole point: an interchange file has to be walked, and a
    /// baked one is read. See [`crate::bake`] for what that is worth.
    ///
    /// Here, at the one door every format comes through, so nothing can bypass
    /// it and nothing has to remember to ask for it. `aurorac asset import`
    /// writes the bakes; a source with none, or one older than itself, is
    /// parsed exactly as before.
    ///
    /// A bake that exists and will not READ is a hard error rather than a quiet
    /// fall back to the source. It is a generated file, so a corrupt or
    /// half-written one is a broken build step, and silently parsing the FBX
    /// instead would hide that behind nothing worse than a slow load - until the
    /// day the source is not shipped.
    pub fn load(path: &str) -> Result<Model, String> {
        let baked = crate::bake::baked_path(path);
        if crate::bake::usable(path, &baked) {
            let bytes = std::fs::read(&baked)
                .map_err(|e| format!("read baked model {}: {e}", baked.display()))?;
            return crate::bake::read(&bytes).map_err(|e| format!("{}: {e}", baked.display()));
        }
        Self::parse(path)
    }

    /// Read a SOURCE model, whatever bakes exist.
    ///
    /// What `aurorac asset import` calls to produce a bake, and the only caller
    /// that should: everything else wants [`Model::load`], which is this plus
    /// the bake it may already have.
    pub fn parse(path: &str) -> Result<Model, String> {
        let lower = path.to_ascii_lowercase();
        let mut model = if lower.ends_with(".obj") {
            Self::load_obj(path)
        } else if lower.ends_with(".fbx") {
            crate::fbx::load(path)
        } else {
            Self::load_gltf(path)
        }?;
        model.split_root_motion();
        Ok(model)
    }

    /// Lift each clip's travel off the rig's motion root and onto the clip's own
    /// [`Clip::root`] track.
    ///
    /// Here, at the one door every format comes through, so the rule holds for
    /// everything Aurora can read: TRAVEL IS NEVER IN THE POSE. A character
    /// animates in place and the game moves it, which is the only arrangement in
    /// which the mesh, the collider and the hitbox stay one object. Two
    /// arrangements - some clips travelling in the pose, some reporting a delta -
    /// is how a character ends up moving twice as far as it was animated to.
    ///
    /// Rigs with no dedicated motion root are left exactly as they are, because
    /// there the root's translation is anatomy rather than travel.
    fn split_root_motion(&mut self) {
        let Some(root) = self.skeleton.as_ref().and_then(|s| s.motion_root()) else {
            return;
        };
        for clip in &mut self.clips {
            let found = clip
                .channels
                .iter()
                .position(|c| c.joint == root && c.path == Path::Translation);
            if let Some(k) = found {
                let ch = clip.channels.remove(k);
                clip.root = Some(RootMotion {
                    interp: ch.interp,
                    times: ch.times,
                    values: ch.values,
                });
            }
        }
    }

    /// Load a static OBJ mesh (no skeleton/animation).
    pub fn load_obj(path: &str) -> Result<Model, String> {
        let (models, materials) = tobj::load_obj(
            path,
            &tobj::LoadOptions {
                triangulate: true,
                single_index: true,
                ..Default::default()
            },
        )
        .map_err(|e| format!("load obj {path}: {e}"))?;
        let materials = materials.unwrap_or_default();

        let mut primitives = Vec::new();
        for m in &models {
            let mesh = &m.mesh;
            let mut data = MeshData::default();
            let count = mesh.positions.len() / 3;
            let has_normals = mesh.normals.len() == mesh.positions.len();
            let has_uv = mesh.texcoords.len() / 2 == count;
            for i in 0..count {
                let pos = [
                    mesh.positions[i * 3],
                    mesh.positions[i * 3 + 1],
                    mesh.positions[i * 3 + 2],
                ];
                let normal = if has_normals {
                    [
                        mesh.normals[i * 3],
                        mesh.normals[i * 3 + 1],
                        mesh.normals[i * 3 + 2],
                    ]
                } else {
                    [0.0, 1.0, 0.0]
                };
                let uv = if has_uv {
                    [mesh.texcoords[i * 2], 1.0 - mesh.texcoords[i * 2 + 1]]
                } else {
                    [0.0, 0.0]
                };
                data.vertices.push(Vertex::new(pos, normal, uv));
            }
            data.indices = mesh.indices.clone();
            if !has_normals {
                data.compute_flat_normals();
            }
            data.compute_tangents();
            let base_color = mesh
                .material_id
                .and_then(|id| materials.get(id))
                .and_then(|mat| mat.diffuse)
                .map(|d| [d[0], d[1], d[2], 1.0])
                .unwrap_or([0.8, 0.8, 0.8, 1.0]);
            primitives.push(Primitive {
                mesh: data,
                material: mesh
                    .material_id
                    .and_then(|id| materials.get(id))
                    .map(|m| m.name.clone())
                    .unwrap_or_default(),
                base_color,
                metallic: 0.0,
                roughness: 0.9,
                emissive: [0.0; 3],
                texture: None,
                normal_tex: None,
                mr_tex: None,
                emissive_tex: None,
                skinned: false,
            });
        }
        Ok(Model {
            primitives,
            skeleton: None,
            clips: Vec::new(),
        })
    }

    /// Load a glTF/GLB model with materials, skeleton, and animation clips.
    pub fn load_gltf(path: &str) -> Result<Model, String> {
        let (doc, buffers, images) =
            gltf::import(path).map_err(|e| format!("load gltf {path}: {e}"))?;
        let buf = |b: gltf::Buffer| buffers.get(b.index()).map(|d| &d.0[..]);

        // Node world transforms, needed both for baking static geometry and for
        // the transform above the joint hierarchy (see Skeleton::root).
        let globals = node_global_transforms(&doc);

        // --- skeleton (first skin) ---
        // Map glTF node index -> joint index, and record each joint's parent.
        let mut node_to_joint: HashMap<usize, usize> = HashMap::new();
        let mut skeleton = None;
        if let Some(skin) = doc.skins().next() {
            let joints_nodes: Vec<gltf::Node> = skin.joints().collect();
            for (ji, n) in joints_nodes.iter().enumerate() {
                node_to_joint.insert(n.index(), ji);
            }
            // Parent of each node (only matters within the joint set).
            let mut node_parent: HashMap<usize, usize> = HashMap::new();
            for n in doc.nodes() {
                for c in n.children() {
                    node_parent.insert(c.index(), n.index());
                }
            }
            let reader = skin.reader(buf);
            let ibm: Vec<Mat4> = reader
                .read_inverse_bind_matrices()
                .map(|it| it.map(|m| Mat4::from_cols_array_2d(&m)).collect())
                .unwrap_or_else(|| vec![Mat4::IDENTITY; joints_nodes.len()]);

            // Local transform of one node, as a matrix.
            let node_local = |ni: usize| -> (Vec3, Quat, Vec3) {
                let (t, r, sc) = doc
                    .nodes()
                    .nth(ni)
                    .map(|n| n.transform().decomposed())
                    .unwrap_or(([0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3]));
                (Vec3::from(t), Quat::from_array(r), Vec3::from(sc))
            };
            let node_name = |ni: usize| -> String {
                doc.nodes()
                    .nth(ni)
                    .and_then(|n| n.name().map(String::from))
                    .unwrap_or_default()
            };

            // The skeleton spans the FULL BONE TREE, not just the skin's joint list.
            //
            // A skin lists only the joints that deform vertices. Real rigs put other
            // nodes in between: an exporter emits L_Foot under L_Calf under L_Thigh under
            // Pelvis while weighting vertices only to the twist bones, so L_Thigh and
            // L_Calf are absent from the joint list. Building the skeleton from that list
            // alone left every limb bone a SIBLING of the hip - the chain was gone, so an
            // animation channel on L_Thigh had nowhere to go and posing a thigh could not
            // carry its calf and foot.
            //
            // Skin joints keep indices 0..N-1 exactly as the skin orders them, because
            // that is what the mesh's JOINTS_0 attribute indexes. Intermediate and
            // ancestor nodes are APPENDED after them, so skinning is untouched while the
            // parent chain becomes real and every bone is addressable by name.
            let mut order: Vec<usize> = joints_nodes.iter().map(|n| n.index()).collect();
            let mut seen: HashSet<usize> = order.iter().copied().collect();
            let mut queue: Vec<usize> = order.clone();
            while let Some(ni) = queue.pop() {
                let mut up = node_parent.get(&ni).copied();
                while let Some(pi) = up {
                    if !seen.insert(pi) {
                        break;
                    }
                    order.push(pi);
                    up = node_parent.get(&pi).copied();
                }
            }
            let index_of: HashMap<usize, usize> =
                order.iter().enumerate().map(|(i, n)| (*n, i)).collect();
            // Animation channels are resolved through this map too. It held only the
            // SKIN's joints, so a channel targeting a bone that deforms nothing itself -
            // an upper arm or a thigh, whose twist children carry the weights - was
            // silently dropped and that limb never moved. The skeleton spans those bones,
            // so the channel map must span them as well or the clip is half applied.
            node_to_joint = index_of.clone();

            let mut joints = Vec::with_capacity(order.len());
            for (ji, ni) in order.iter().enumerate() {
                let (t, r, sc) = node_local(*ni);
                joints.push(Joint {
                    parent: node_parent.get(ni).and_then(|pi| index_of.get(pi)).copied(),
                    // Only skin joints deform anything; the appended bones exist to carry
                    // the chain, so their bind matrix is never read.
                    inverse_bind: if ji < joints_nodes.len() {
                        ibm.get(ji).copied().unwrap_or(Mat4::IDENTITY)
                    } else {
                        Mat4::IDENTITY
                    },
                    t,
                    r,
                    s: sc,
                    name: node_name(*ni),
                });
            }

            skeleton = Some(Skeleton { joints });
        }

        // --- primitives ---
        let mut primitives = Vec::new();
        for node in doc.nodes() {
            let Some(mesh) = node.mesh() else { continue };
            let is_skinned = node.skin().is_some();
            let world = globals
                .get(&node.index())
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            let normal_world = Mat4::from_mat3(glam::Mat3::from_mat4(world).inverse().transpose());
            for prim in mesh.primitives() {
                let reader = prim.reader(buf);
                let positions: Vec<[f32; 3]> = match reader.read_positions() {
                    Some(p) => p.collect(),
                    None => continue,
                };
                let normals: Vec<[f32; 3]> = reader
                    .read_normals()
                    .map(|n| n.collect())
                    .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);
                let uvs: Vec<[f32; 2]> = reader
                    .read_tex_coords(0)
                    .map(|t| t.into_f32().collect())
                    .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);
                let joints_attr: Option<Vec<[u16; 4]>> =
                    reader.read_joints(0).map(|j| j.into_u16().collect());
                let weights_attr: Option<Vec<[f32; 4]>> =
                    reader.read_weights(0).map(|w| w.into_f32().collect());

                let mut data = MeshData::default();
                for i in 0..positions.len() {
                    let (pos, normal) = if is_skinned {
                        (positions[i], normals[i])
                    } else {
                        // Bake the node's world transform into static geometry so
                        // the model sits where the file places it; the caller's
                        // object matrix is then applied on top.
                        let p = world.transform_point3(Vec3::from(positions[i]));
                        let n = normal_world
                            .transform_vector3(Vec3::from(normals[i]))
                            .normalize_or_zero();
                        (p.into(), n.into())
                    };
                    let mut v = Vertex::new(pos, normal, uvs[i]);
                    if let (Some(j), Some(w)) = (&joints_attr, &weights_attr) {
                        v.joints = [
                            j[i][0] as u32,
                            j[i][1] as u32,
                            j[i][2] as u32,
                            j[i][3] as u32,
                        ];
                        // Remap glTF skin-local joint indices: read_joints already
                        // indexes into the skin's joint list, which is our order.
                        let ww = w[i];
                        let sum = ww[0] + ww[1] + ww[2] + ww[3];
                        v.weights = if sum > 0.0 {
                            [ww[0] / sum, ww[1] / sum, ww[2] / sum, ww[3] / sum]
                        } else {
                            [1.0, 0.0, 0.0, 0.0]
                        };
                    }
                    data.vertices.push(v);
                }
                data.indices = match reader.read_indices() {
                    Some(idx) => idx.into_u32().collect(),
                    None => (0..positions.len() as u32).collect(),
                };
                // Read tangents if present; otherwise compute them from UVs.
                match reader.read_tangents() {
                    Some(ts) => {
                        for (v, t) in data.vertices.iter_mut().zip(ts) {
                            v.tangent = t;
                        }
                    }
                    None => data.compute_tangents(),
                }

                let material = prim.material();
                let pbr = material.pbr_metallic_roughness();
                let tex_of = |info: gltf::texture::Texture| -> Option<crate::model::Tex> {
                    rgba_from_gltf(images.get(info.source().index())?)
                };
                let texture = pbr.base_color_texture().and_then(|i| tex_of(i.texture()));
                let mr_tex = pbr
                    .metallic_roughness_texture()
                    .and_then(|i| tex_of(i.texture()));
                let normal_tex = material.normal_texture().and_then(|i| tex_of(i.texture()));
                let emissive_tex = material
                    .emissive_texture()
                    .and_then(|i| tex_of(i.texture()));
                primitives.push(Primitive {
                    mesh: data,
                    material: material.name().unwrap_or_default().to_string(),
                    base_color: pbr.base_color_factor(),
                    metallic: pbr.metallic_factor(),
                    roughness: pbr.roughness_factor(),
                    emissive: material.emissive_factor(),
                    texture,
                    normal_tex,
                    mr_tex,
                    emissive_tex,
                    skinned: is_skinned,
                });
            }
        }

        // --- animation clips ---
        let mut clips = Vec::new();
        for anim in doc.animations() {
            let mut channels = Vec::new();
            let mut duration = 0.0f32;
            for ch in anim.channels() {
                let target = ch.target();
                let Some(&joint) = node_to_joint.get(&target.node().index()) else {
                    continue;
                };
                let path = match target.property() {
                    gltf::animation::Property::Translation => Path::Translation,
                    gltf::animation::Property::Rotation => Path::Rotation,
                    gltf::animation::Property::Scale => Path::Scale,
                    gltf::animation::Property::MorphTargetWeights => continue,
                };
                // Named exhaustively, so a glTF interpolation this does not
                // understand is a compile error here rather than a silent
                // Linear. `_ =>` is what made CUBICSPLINE pose from tangents.
                let interp = match ch.sampler().interpolation() {
                    gltf::animation::Interpolation::Step => Interp::Step,
                    gltf::animation::Interpolation::Linear => Interp::Linear,
                    gltf::animation::Interpolation::CubicSpline => Interp::CubicSpline,
                };
                let reader = ch.reader(buf);
                let times: Vec<f32> = match reader.read_inputs() {
                    Some(t) => t.collect(),
                    None => continue,
                };
                let values: Vec<f32> = match reader.read_outputs() {
                    Some(gltf::animation::util::ReadOutputs::Translations(it)) => {
                        it.flat_map(|v| v.into_iter()).collect()
                    }
                    Some(gltf::animation::util::ReadOutputs::Scales(it)) => {
                        it.flat_map(|v| v.into_iter()).collect()
                    }
                    Some(gltf::animation::util::ReadOutputs::Rotations(it)) => {
                        it.into_f32().flat_map(|v| v.into_iter()).collect()
                    }
                    _ => continue,
                };
                if let Some(&last) = times.last() {
                    duration = duration.max(last);
                }
                channels.push(Channel {
                    joint,
                    path,
                    interp,
                    times,
                    values,
                });
            }
            let name = anim.name().unwrap_or("clip").to_string();
            clips.push(Clip {
                name,
                duration,
                channels,
                // Split off the rig's motion root once the whole model is in
                // hand: see `Model::split_root_motion`.
                root: None,
            });
        }

        Ok(Model {
            primitives,
            skeleton,
            clips,
        })
    }
}

/// Compute every node's global transform by walking the scene hierarchy.
fn node_global_transforms(doc: &gltf::Document) -> HashMap<usize, Mat4> {
    let mut out = HashMap::new();
    for scene in doc.scenes() {
        for node in scene.nodes() {
            walk(&node, Mat4::IDENTITY, &mut out);
        }
    }
    out
}

fn walk(node: &gltf::Node, parent: Mat4, out: &mut HashMap<usize, Mat4>) {
    let local = Mat4::from_cols_array_2d(&node.transform().matrix());
    let global = parent * local;
    out.insert(node.index(), global);
    for child in node.children() {
        walk(&child, global, out);
    }
}

/// Convert a decoded glTF image to tightly-packed RGBA8.
fn rgba_from_gltf(img: &gltf::image::Data) -> Option<(Vec<u8>, u32, u32)> {
    use gltf::image::Format;
    let (w, h) = (img.width, img.height);
    let px = &img.pixels;
    let rgba = match img.format {
        Format::R8G8B8A8 => px.clone(),
        Format::R8G8B8 => px
            .chunks_exact(3)
            .flat_map(|c| [c[0], c[1], c[2], 255])
            .collect(),
        Format::R8 => px.iter().flat_map(|&v| [v, v, v, 255]).collect(),
        Format::R8G8 => px
            .chunks_exact(2)
            .flat_map(|c| [c[0], c[0], c[0], c[1]])
            .collect(),
        _ => return None,
    };
    Some((rgba, w, h))
}

/// Read a clip library and retarget every clip in it onto `target`.
///
/// Split out of [`Model::add_clips_from`] so a CALLER CAN CACHE THE RESULT. The
/// work here is a full FBX parse plus one retarget per clip, and it depends on
/// exactly two things: the file, and the skeleton being retargeted onto. A game
/// whose cast shares one rig - which is the normal case, and the only case a
/// shared animation library makes sense in - was paying for both once per
/// character. Poly Souls loads 43 clip files onto each of five bodies in a room
/// and every one of those 215 parses produced identical output for the last four
/// characters.
///
/// Clips that retarget to nothing are reported and skipped rather than aborting
/// the file, so one bad export does not cost a library.
pub fn retargeted_clips(
    path: &str,
    source_rest: &Skeleton,
    target: &Skeleton,
    rename: &[(&str, &str)],
    translate: &[&str],
) -> Result<Vec<Clip>, String> {
    let library = Model::load(path)?;
    retarget_clips_from(&library, path, source_rest, target, rename, translate)
}

/// The same, from a library ALREADY PARSED.
///
/// The parse depends only on the file; the retarget depends on the file and the
/// target rig. Splitting them is what lets a caller parse a clip once and
/// retarget it onto every rig that wants it - and a modular cast does have
/// several rigs, because a body assembled from fewer parts carries fewer bones,
/// so a retarget cache keyed on the rig misses across characters while the parse
/// behind it would have hit every time. Measured on Poly Souls: 43 clip files
/// read three times each for one room.
pub fn retarget_clips_from(
    library: &Model,
    path: &str,
    source_rest: &Skeleton,
    target: &Skeleton,
    rename: &[(&str, &str)],
    translate: &[&str],
) -> Result<Vec<Clip>, String> {
    let Some(source) = &library.skeleton else {
        return Err(format!("{path} has no skeleton to retarget from"));
    };
    let opts = Retarget {
        source,
        source_rest,
        target,
        rename,
        translate,
    };
    let mut added = Vec::new();
    for clip in &library.clips {
        match clip.retarget(&opts) {
            Ok(c) => added.push(c),
            Err(e) => eprintln!("aurora: {e}"),
        }
    }
    Ok(added)
}
