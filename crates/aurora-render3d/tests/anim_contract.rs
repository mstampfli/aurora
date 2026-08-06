//! WHAT THE ANIMATION SURFACE REFUSES.
//!
//! One rule, applied everywhere: an index or a handle that names nothing is
//! refused - loudly, or with a sentinel that cannot be a real answer - never
//! with the most plausible number available.
//!
//! Every check here states the spec in a vocabulary the code under test does not
//! own: the model is built in this file, so how many clips it has and how many
//! joints is something this file knows independently of anything the renderer
//! says about it. A check that asks the renderer how many clips there are and
//! then asks it about clip N+1 would agree with itself when both are wrong.
//!
//! NO FIXTURES. `Scene::add_model` registers a model built in code, so the
//! contract is checkable on any machine with a GPU rather than only on one with
//! the licensed pack.

use aurora_render3d::model::{Channel, Clip, Interp, Joint, Path, Skeleton};
use aurora_render3d::{headless_device, AnimPlayer, JointMask, Mat4, Model, Quat, Scene, Vec3};

/// A GPU, or a loud failure.
///
/// NOT a silent `return`: eight tests in this workspace once passed for months
/// without executing an assertion because a missing fixture made them return
/// early, and the same shape applies to a missing adapter. Set
/// `AURORA_SKIP_GPU_TESTS=1` to say on purpose that this machine has no GPU.
fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    match headless_device() {
        Some(d) => Some(d),
        None if std::env::var("AURORA_SKIP_GPU_TESTS").as_deref() == Ok("1") => None,
        None => panic!(
            "no GPU adapter, so this test cannot check anything.\n\
             Set AURORA_SKIP_GPU_TESTS=1 to declare that on purpose."
        ),
    }
}

fn scene(device: &wgpu::Device, queue: &wgpu::Queue) -> Scene {
    Scene::new(device, queue, wgpu::TextureFormat::Rgba8Unorm, 320, 180, 1)
}

fn joint(name: &str, parent: Option<usize>, t: Vec3) -> Joint {
    Joint {
        parent,
        inverse_bind: Mat4::from_translation(-t),
        t,
        r: Quat::IDENTITY,
        s: Vec3::ONE,
        name: name.to_string(),
    }
}

/// The number of joints THIS FILE builds. Stated here, not read back from the
/// renderer, so an off-by-one in the renderer cannot make the test agree with it.
const JOINTS: usize = 70;
/// The number of clips THIS FILE builds.
const CLIPS: usize = 2;

/// A rig deliberately WIDER THAN 64 BONES, because that was the width of the
/// hidden-joint mask and Mixamo's full-finger rig is 65. Joint 0 is the root and
/// every other joint hangs off it one unit further out, so a joint's index is
/// visible in its position and a wrong index is a wrong number rather than a
/// plausible one.
fn rig() -> Model {
    let mut joints = vec![joint("root", None, Vec3::ZERO)];
    for i in 1..JOINTS {
        joints.push(joint(
            &format!("bone{i}"),
            Some(i - 1),
            Vec3::new(1.0, 0.0, 0.0),
        ));
    }
    // Clip 0 moves the LAST joint on y over a second; clip 1 moves it the other
    // way, so "which clip is playing" is readable off the pose.
    let track = |to: f32| Channel {
        joint: JOINTS - 1,
        path: Path::Translation,
        interp: Interp::Linear,
        times: vec![0.0, 1.0],
        values: vec![1.0, 0.0, 0.0, 1.0, to, 0.0],
    };
    Model {
        primitives: Vec::new(),
        skeleton: Some(Skeleton { joints }),
        clips: vec![
            Clip {
                name: "up".into(),
                duration: 1.0,
                channels: vec![track(5.0)],
                root: None,
            },
            Clip {
                name: "down".into(),
                duration: 2.0,
                channels: vec![track(-5.0)],
                root: None,
            },
        ],
    }
}

fn tip(s: &Scene, h: i64) -> [f32; 3] {
    s.joint_pos(h, JOINTS as i64 - 1)
        .expect("the rig has a tip")
}

// A CLIP INDEX THE MODEL DOES NOT HAVE IS REFUSED, and the refusal is visible.
//
// It used to be accepted. `clip.max(0) as usize` reached `Skeleton::sample(None,
// t)`, which is the REST POSE, while every reader agreed the animation was
// running: `anim_clip` echoed the bad index back so a state machine's "am I
// already playing this?" answered yes about a clip that does not exist,
// `anim_done` never became 1 so a one-shot never completed, and the clock ran
// unbounded.
#[test]
fn a_clip_the_model_does_not_have_is_not_played() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut s = scene(&device, &queue);
    let h = s.add_model(&device, &queue, rig());

    // The control: a clip this model DOES have plays, and moves the body.
    s.anim_play(h, 0, false, 1.0, 0.0);
    s.anim_update(h, 0.5);
    let real = tip(&s, h);
    assert_eq!(s.anim_clip(h), 0);
    assert!(real[1] > 1.0, "clip 0 should have moved the tip: {real:?}");

    let refusals = s.refusals();
    s.anim_play(h, CLIPS as i64 + 7, false, 1.0, 0.0);
    assert_eq!(
        s.anim_clip(h),
        0,
        "a clip index the model does not have was accepted and echoed back"
    );
    assert!(
        s.refusals() > refusals,
        "the bad clip index was absorbed silently"
    );
    // And nothing about the body changed - it is still on clip 0 where it was.
    assert_eq!(tip(&s, h), real);
}

// A NEGATIVE CLIP INDEX IS NOT CLIP 0.
//
// `r3d_clip_index` answers -1 for a name the model does not have, and that -1
// went straight into `anim_play`, where `.max(0)` turned it into clip 0. So a
// typo'd or re-exported clip NAME animated the character with a real, plausible,
// entirely different move, and every reader reported clip 0 as if it had been
// asked for.
#[test]
fn a_negative_clip_index_does_not_become_clip_zero() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut s = scene(&device, &queue);
    let h = s.add_model(&device, &queue, rig());

    // This is exactly how the -1 arises in a real program.
    let missing = s.clip_index(h, "NoSuchMove");
    assert_eq!(missing, -1, "the premise of this test");

    s.anim_play(h, 1, true, 1.0, 0.0);
    s.anim_update(h, 0.25);
    let before = tip(&s, h);
    assert_eq!(s.anim_clip(h), 1);

    s.anim_play(h, missing, false, 1.0, 0.0);
    assert_eq!(s.anim_clip(h), 1, "a -1 clip index played clip 0");
    assert_eq!(tip(&s, h), before, "a -1 clip index moved the body");
}

// EVERY clip-taking entry point refuses, not just `anim_play`. Six of them
// shared one `.max(0)`, so a fix applied to one is a fix applied to none.
#[test]
fn every_clip_taking_call_refuses_an_index_that_names_nothing() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut s = scene(&device, &queue);
    let h = s.add_model(&device, &queue, rig());
    let bad = CLIPS as i64 + 1;
    s.anim_play(h, 0, true, 1.0, 0.0);
    s.anim_update(h, 0.3);
    let base = tip(&s, h);

    let mut n = s.refusals();
    let mut refused = |s: &Scene, what: &str| {
        assert!(
            s.refusals() > n,
            "{what} accepted a clip that does not exist"
        );
        n = s.refusals();
    };
    s.anim_restart(h, bad, false, 1.0, 0.0);
    refused(&s, "anim_restart");
    s.anim_play_upper(h, bad, false, 1.0, 0.0, 0);
    refused(&s, "anim_play_upper");
    s.anim_blend(h, 0, bad, 0.5, 1.0, 0.0, true);
    refused(&s, "anim_blend");
    s.anim_blend_space(h, 0, bad, 0, 1, 0.0, 0.5, 1.0, 0.0, true);
    refused(&s, "anim_blend_space");
    s.anim_aim_upper(h, 0, bad, 0.5, 1.0, 0.0, 0);
    refused(&s, "anim_aim_upper");

    assert_eq!(s.anim_clip(h), 0, "a refused call still changed the clip");
    assert_eq!(tip(&s, h), base, "a refused call still moved the body");

    // The asset-side readers refuse the same index, which is the point of there
    // being ONE validator: `r3d_clip_joint_ok` is the escape hatch the docs
    // prescribe for exactly this, and it used to answer 1 for a clip that does
    // not exist because it went through the same clamp.
    assert_eq!(s.clip_joint_pos(h, bad, 0.0, 3), None);
    assert_eq!(s.clip_joint_basis(h, bad, 0.0, 3, 0, 0.0), None);
    assert_eq!(
        s.clip_joint_world(h, bad, 0.0, 3, 0.0, 0.0, 0.0, 0.0, 1.0),
        None
    );
    assert_eq!(s.clip_joint_pos(h, -1, 0.0, 3), None, "-1 became clip 0");
}

// A HANDLE THAT IS NOT A MODEL IS NOT AN ANIMATION.
//
// `Scene::items` is ONE `SlotMap` holding loaded models and code-built
// primitives together, so a primitive's handle is live, current, and carries a
// default `AnimPlayer` - clip 0, speed 1.0. Every reader that stopped at
// `Scene::item` therefore answered "clip 0, playing at normal speed" about a
// cube: not a sentinel, the most plausible animation state there is. A
// generation tag structurally cannot separate the two, which is why the check
// has to be "does this item have a model".
#[test]
fn a_primitive_handle_is_not_playing_clip_zero() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut s = scene(&device, &queue);
    let box_h = s.make_box(&device, &queue, [1.0, 1.0, 1.0, 1.0]);

    assert_eq!(s.anim_clip(box_h), -1, "a box reported playing clip 0");
    assert_eq!(s.anim_speed(box_h), -1.0, "a box reported a playback rate");
    assert_eq!(s.anim_clip_upper(box_h), -1);
    assert_eq!(s.anim_blend_clip(box_h), -1);
    assert_eq!(s.anim_blend_weight(box_h), -1.0);
    assert_eq!(s.anim_time(box_h), -1.0, "a box reported a clock reading");
    assert_eq!(s.joint_count(box_h), 0);
    assert_eq!(s.joint_pos(box_h, 0), None);

    // And a real model answers all of them for real, so the test is not passing
    // by everything being -1 everywhere.
    let h = s.add_model(&device, &queue, rig());
    s.anim_play(h, 1, true, 2.0, 0.0);
    s.anim_update(h, 0.1);
    assert_eq!(s.anim_clip(h), 1);
    assert_eq!(s.anim_speed(h), 2.0);
    assert!(s.anim_time(h) > 0.0);
    assert_eq!(s.joint_count(h), JOINTS as i64);
}

// `clip_duration` USED 0.0 FOR THREE DIFFERENT THINGS: a stale handle, an index
// the model does not have, and a legitimate single-frame clip. It was the only
// number a program could have used to validate a clip index before playing it,
// and it could not distinguish the three.
#[test]
fn a_clip_duration_of_zero_means_a_clip_that_is_zero_long() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut s = scene(&device, &queue);
    let mut m = rig();
    m.clips.push(Clip {
        name: "single_frame".into(),
        duration: 0.0,
        channels: Vec::new(),
        root: None,
    });
    let h = s.add_model(&device, &queue, m);

    assert_eq!(s.clip_duration(h, 0), 1.0);
    assert_eq!(s.clip_duration(h, 1), 2.0);
    assert_eq!(
        s.clip_duration(h, 2),
        0.0,
        "a real zero-length clip must still answer zero"
    );
    assert_eq!(
        s.clip_duration(h, 3),
        -1.0,
        "an index the model does not have answered like a real clip"
    );
    assert_eq!(s.clip_duration(h, -1), -1.0);
    let box_h = s.make_box(&device, &queue, [1.0; 4]);
    assert_eq!(s.clip_duration(box_h, 0), -1.0);
}

// A JOINT INDEX THE RIG DOES NOT HAVE ANSWERS "NO JOINT", NOT THE ORIGIN.
//
// The origin is a place a joint really can be, so the two cannot share an
// answer: a hitbox built on a missing joint sat at the body's feet and read as a
// weapon that misses rather than as a broken build. And a NEGATIVE index used to
// be clamped to 0, so it answered about the root.
#[test]
fn a_joint_the_rig_does_not_have_is_refused() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut s = scene(&device, &queue);
    let h = s.add_model(&device, &queue, rig());

    assert!(s.joint_pos(h, 0).is_some(), "the control: joint 0 exists");
    assert_eq!(s.joint_pos(h, JOINTS as i64), None);
    assert_eq!(s.joint_pos(h, -1), None, "-1 answered about the root");
    assert_eq!(s.joint_global_mat(h, -1), None);
    assert_eq!(s.joint_basis(h, JOINTS as i64, 0, 0.0), None);
    // An axis outside 0..=2 is refused rather than clamped to the nearest
    // column: `axis.clamp(0, 2)` answered about Z for axis 3 and about X for -1.
    assert!(s.joint_basis(h, 1, 0, 0.0).is_some(), "the control");
    assert_eq!(s.joint_basis(h, 1, 3, 0.0), None);
    assert_eq!(s.joint_basis(h, 1, -1, 0.0), None);
}

// A POSE IS AS WIDE AS ITS AUTHOR MADE IT.
//
// `set_pose` kept `[(u32, Quat); 8]` and dropped the NINTH distinct joint on the
// floor with no diagnostic, so a game authoring across nine bones got eight of
// them - the character posed WRONG rather than not posed, which is the harder
// failure to see.
#[test]
fn every_authored_pose_override_is_kept() {
    let mut p = AnimPlayer::new();
    for j in 0..40 {
        p.set_pose(j, Quat::from_rotation_x(0.1 * j as f32));
    }
    assert_eq!(p.pose_len(), 40, "authored pose overrides were dropped");
    // Setting the same joint again REPLACES rather than appends.
    p.set_pose(7, Quat::IDENTITY);
    assert_eq!(p.pose_len(), 40);
    p.clear_pose();
    assert_eq!(p.pose_len(), 0);
}

// AND THE POSE ACTUALLY REACHES THE BONE past the old eighth slot.
#[test]
fn the_ninth_pose_override_moves_its_bone() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut s = scene(&device, &queue);
    let h = s.add_model(&device, &queue, rig());
    let target = 12; // well past the old cap of 8
    let before = s.joint_pos(h, target as i64 + 1).unwrap();
    for j in 0..=target {
        s.pose_bone(h, j as i64, 0.0, 0.0, std::f32::consts::FRAC_PI_2);
    }
    s.anim_update(h, 0.0);
    let after = s.joint_pos(h, target as i64 + 1).unwrap();
    assert_ne!(
        before, after,
        "the 13th pose override never reached its bone"
    );
}

// A RIG IS AS WIDE AS ITS AUTHOR MADE IT TOO.
//
// `hide_joint` was `if (0..64).contains(&joint)` with no `else`, so joint 64 and
// up could not be hidden on any rig with more than 64 bones - and Mixamo's rig
// with fingers is 65.
#[test]
fn a_joint_past_sixty_four_can_be_hidden() {
    let mut m = JointMask::new();
    assert!(m.is_empty());
    m.insert(64);
    m.insert(200);
    assert!(m.contains(64), "joint 64 could not be hidden");
    assert!(m.contains(200));
    assert!(!m.contains(63));
    assert_eq!(m.len(), 2);
    m.clear();
    assert!(m.is_empty());
}

#[test]
fn hide_joint_reaches_past_sixty_four_and_refuses_past_the_rig() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut s = scene(&device, &queue);
    let h = s.add_model(&device, &queue, rig());
    // 64..70 exist on this rig and must be hideable.
    let n = s.refusals();
    for j in 64..JOINTS as i64 {
        s.hide_joint(h, j);
    }
    assert_eq!(s.refusals(), n, "a joint the rig HAS was refused");
    // ...and one past the end is refused rather than ignored.
    s.hide_joint(h, JOINTS as i64);
    assert!(
        s.refusals() > n,
        "a joint the rig does not have was accepted"
    );
}

// THE SENTINEL FOR "NOT VISIBLE" MUST NOT BE A COORDINATE.
//
// `r3d_screen_x`/`_y` answered -1.0 for "not visible", and -1.0 is inside the
// continuous range of real answers: bisected on a 320x180 surface, world
// x = -10.32815408706665 projects to -0.9999847412109375 and
// x = -10.328154087066652 to -1.0000038146972656. And an off-screen point was
// reported VISIBLE, contradicting the builtin's own doc, because the only test
// was `w > 0`.
#[test]
fn a_point_behind_the_camera_has_no_screen_coordinate() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut s = scene(&device, &queue);
    s.set_camera(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, 60.0);

    // In front, centred: a real coordinate, and on screen.
    let (x, y, on) = s.project(Vec3::ZERO);
    assert!(x.is_finite() && y.is_finite());
    assert!(on, "the point the camera is aimed at is not on screen");
    assert!((x - 160.0).abs() < 0.5 && (y - 90.0).abs() < 0.5, "{x} {y}");

    // Behind: NO coordinate at all.
    let (bx, by, bon) = s.project(Vec3::new(0.0, 0.0, 50.0));
    assert!(
        bx.is_nan(),
        "a point behind the camera got a coordinate: {bx}"
    );
    assert!(by.is_nan());
    assert!(!bon);
    assert_eq!(s.world_to_screen(Vec3::new(0.0, 0.0, 50.0)), None);

    // Far to the left: a REAL coordinate, off the framebuffer. Both facts
    // matter and they are different facts - an off-screen indicator needs the
    // coordinate, and a "should I draw a nameplate" needs the flag.
    let (lx, _, lon) = s.project(Vec3::new(-50.0, 0.0, 0.0));
    assert!(lx.is_finite(), "an off-screen point lost its coordinate");
    assert!(lx < 0.0, "a point 50m to the left projected to {lx}");
    assert!(
        !lon,
        "a point 50 metres off the left edge was reported visible"
    );

    // The sentinel that used to be used is a perfectly ordinary answer.
    assert!(
        s.on_screen(Vec3::ZERO) && !s.on_screen(Vec3::new(-50.0, 0.0, 0.0)),
        "visibility does not discriminate"
    );
}

// A CYCLE IN THE PARENT CHAIN MUST NOT TAKE THE PROCESS DOWN.
//
// Found while collapsing the four copies of the skeleton resolve onto one, and
// it is the reason that collapse was worth doing on its own. The renderer's
// `resolve_global` was RECURSIVE and its only cycle guard was `Some(p) if p != i`
// - a joint parented to ITSELF was handled, and a two-joint cycle `i -> j -> i`
// recursed until the stack ran out. A malformed or hostile asset could crash the
// process with no diagnostic at all, from three call sites.
//
// `aurora-asset`'s resolve, which every path goes through now, is iterative and
// guards with `chain.contains(&i)`.
#[test]
fn a_cycle_in_the_parent_chain_resolves_instead_of_overflowing() {
    let mut m = rig();
    {
        let skel = m.skeleton.as_mut().unwrap();
        // Neither joint is its own parent, so the old `p != i` guard never fired.
        skel.joints[1].parent = Some(2);
        skel.joints[2].parent = Some(1);
    }
    let p = AnimPlayer::new();
    let globals = p.joint_globals(&m).expect("the rig has a skeleton");
    assert_eq!(globals.len(), JOINTS, "every joint still gets an answer");
    for (i, g) in globals.iter().enumerate() {
        assert!(
            g.w_axis.is_finite(),
            "joint {i} resolved to a non-finite transform: {:?}",
            g.w_axis
        );
    }
    // The same through the asset-side sampler, which is the other caller.
    let clip = aurora_render3d::anim_clip_joint_globals(&m, 0, 0.5).expect("has a skeleton");
    assert_eq!(clip.len(), JOINTS);
}
