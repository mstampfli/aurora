//! ASKING ABOUT A WHOLE RIG AT ONCE, and refusing a buffer that cannot hold it.
//!
//! A joint's global transform is the product of every ancestor's local, and those
//! locals come from sampling the whole clip - so there is no such thing as posing
//! ONE joint. Every per-joint, per-axis read therefore re-posed the entire
//! skeleton to produce a single float: reading a 70-bone rig completely cost 210
//! full poses for 210 numbers, and reading its orientations cost 630 more. AUDIT
//! 17 modelled that as "N x 21 ns" and concluded it barely mattered; the model
//! was built on a doc comment claiming only the chain from the root was resolved,
//! which was never true of the function it described.
//!
//! Two properties here, and the second is the one that makes the first safe:
//!
//! 1. The batch answers exactly what the per-joint readers answer. A faster path
//!    that disagrees with the slow one is not an optimisation, it is a second
//!    implementation.
//! 2. An `out` too small for the rig is REFUSED WHOLE - `Err(needed)`, nothing
//!    written. A partial fill hands back a prefix of the skeleton that is
//!    indistinguishable from a shorter rig, and silent truncation is the exact
//!    shape of defect this audit keeps finding.

use aurora_render3d::{
    model::Clip, model::Joint, model::Skeleton, shared_headless_device, Mat4, Model, Quat, Scene,
    Vec3,
};

fn device() -> Option<&'static (wgpu::Device, wgpu::Queue)> {
    match shared_headless_device() {
        Some(d) => Some(d),
        None if std::env::var("AURORA_SKIP_GPU_TESTS").as_deref() == Ok("1") => None,
        None => panic!(
            "no GPU adapter, so this test cannot check anything.\n\
             Set AURORA_SKIP_GPU_TESTS=1 to declare that on purpose."
        ),
    }
}

/// How many joints THIS FILE builds. Stated here rather than read back from the
/// renderer, so the test cannot agree with the renderer about a wrong count.
const JOINTS: usize = 24;

/// A rig whose joints are all in DIFFERENT places and at different orientations,
/// so a batch that silently wrote the same joint N times, or wrote them in the
/// wrong order, produces wrong numbers rather than plausible ones.
fn rig() -> Model {
    let mut joints = Vec::new();
    for i in 0..JOINTS {
        let t = if i == 0 {
            Vec3::ZERO
        } else {
            Vec3::new(0.3, 0.7, -0.2)
        };
        joints.push(Joint {
            parent: i.checked_sub(1),
            inverse_bind: Mat4::IDENTITY,
            // A per-joint twist, so the BASIS of each joint differs from its
            // neighbours' and a mis-indexed column is visible.
            r: Quat::from_rotation_z(0.11 * i as f32),
            t,
            s: Vec3::ONE,
            name: format!("j{i}"),
        });
    }
    Model {
        primitives: Vec::new(),
        skeleton: Some(Skeleton { joints }),
        clips: vec![Clip {
            name: "rest".into(),
            duration: 1.0,
            channels: Vec::new(),
            root: None,
        }],
    }
}

fn scene(device: &wgpu::Device, queue: &wgpu::Queue) -> Scene {
    Scene::new(device, queue, wgpu::TextureFormat::Rgba8Unorm, 320, 180, 1)
}

/// The placement the batch and the per-joint reader are both asked about. Not the
/// identity: a bug in composing scale, rotation and translation is invisible at
/// the origin with no turn and unit scale.
const PLACE: (f32, f32, f32, f32, f32) = (2.5, -1.25, 7.0, 0.9, 1.7);

#[test]
fn the_batch_positions_are_the_per_joint_positions() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut s = scene(device, queue);
    let h = s.add_model(device, queue, rig());
    s.anim_play(h, 0, true, 1.0, 0.0);
    s.anim_update(h, 0.25);

    let (x, y, z, yaw, scale) = PLACE;
    let mut out = vec![f32::NAN; JOINTS * 3];
    let n = s
        .joint_worlds(h, x, y, z, yaw, scale, &mut out)
        .expect("the buffer is exactly the right size");
    assert_eq!(n, JOINTS * 3, "three floats per joint");

    for j in 0..JOINTS {
        let one = s
            .joint_world(h, j as i64, x, y, z, yaw, scale)
            .unwrap_or_else(|| panic!("joint {j} must answer"));
        assert_eq!(
            &out[j * 3..j * 3 + 3],
            &one[..],
            "the batch and the per-joint reader disagree about joint {j}"
        );
    }
    // And the rig really is spread out, so the comparison above had something to
    // discriminate: joint 0 and the tip are not in the same place.
    assert!(
        (out[0] - out[(JOINTS - 1) * 3]).abs() > 0.5,
        "the test rig collapsed, so agreeing proves nothing"
    );
}

#[test]
fn the_batch_bases_are_the_per_joint_bases() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut s = scene(device, queue);
    let h = s.add_model(device, queue, rig());
    let yaw = PLACE.3;

    let mut out = vec![f32::NAN; JOINTS * 9];
    let n = s.joint_bases(h, yaw, &mut out).expect("right-sized buffer");
    assert_eq!(n, JOINTS * 9, "nine floats per joint - three columns");

    for j in 0..JOINTS {
        for axis in 0..3 {
            let one = s
                .joint_basis(h, j as i64, axis, yaw)
                .unwrap_or_else(|| panic!("joint {j} axis {axis} must answer"));
            let got = &out[j * 9 + axis as usize * 3..j * 9 + axis as usize * 3 + 3];
            assert_eq!(
                got,
                &one[..],
                "the batch and the per-joint reader disagree about joint {j} axis {axis}"
            );
        }
    }
    // The twist per joint means neighbouring joints must NOT share an X column,
    // or a batch that wrote one joint N times would pass.
    assert_ne!(
        &out[0..3],
        &out[9..12],
        "the test rig has no per-joint twist"
    );
}

/// The asset-side twins, which take a clip and a time instead of the live pose.
#[test]
fn the_clip_batches_are_the_per_joint_clip_readers() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut s = scene(device, queue);
    let h = s.add_model(device, queue, rig());
    let (x, y, z, yaw, scale) = PLACE;
    let t = 0.4;

    let mut pos = vec![f32::NAN; JOINTS * 3];
    s.clip_joint_worlds(h, 0, t, x, y, z, yaw, scale, &mut pos)
        .expect("right-sized buffer");
    let mut bas = vec![f32::NAN; JOINTS * 9];
    s.clip_joint_bases(h, 0, t, yaw, &mut bas)
        .expect("right-sized buffer");

    for j in 0..JOINTS {
        let one = s
            .clip_joint_world(h, 0, t, j as i64, x, y, z, yaw, scale)
            .expect("joint must answer");
        assert_eq!(&pos[j * 3..j * 3 + 3], &one[..], "clip position, joint {j}");
        for axis in 0..3 {
            let b = s
                .clip_joint_basis(h, 0, t, j as i64, axis, yaw)
                .expect("joint must answer");
            let a = axis as usize;
            assert_eq!(&bas[j * 9 + a * 3..j * 9 + a * 3 + 3], &b[..], "clip basis");
        }
    }
}

/// A BUFFER TOO SMALL IS REFUSED WHOLE.
///
/// `Err(needed)`, and NOTHING written - not a prefix. A caller handed a short
/// buffer must not get the first few joints of the rig, because that is
/// indistinguishable from a rig that small.
#[test]
fn a_short_buffer_is_refused_and_nothing_is_written() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut s = scene(device, queue);
    let h = s.add_model(device, queue, rig());
    let (x, y, z, yaw, scale) = PLACE;

    for short in [0usize, 3, JOINTS * 3 - 1] {
        let mut out = vec![-77.0f32; short];
        let r = s.joint_worlds(h, x, y, z, yaw, scale, &mut out);
        assert_eq!(
            r,
            Err(JOINTS * 3),
            "a {short}-float buffer must be refused, naming the size needed"
        );
        assert!(
            out.iter().all(|v| *v == -77.0),
            "a refused batch wrote a partial answer into the buffer"
        );
    }

    let mut out = vec![-77.0f32; JOINTS * 9 - 1];
    assert_eq!(s.joint_bases(h, yaw, &mut out), Err(JOINTS * 9));
    assert!(out.iter().all(|v| *v == -77.0));

    // A buffer LARGER than needed is fine, and the tail is untouched.
    let mut big = vec![-77.0f32; JOINTS * 3 + 5];
    assert_eq!(
        s.joint_worlds(h, x, y, z, yaw, scale, &mut big),
        Ok(JOINTS * 3)
    );
    assert!(big[JOINTS * 3..].iter().all(|v| *v == -77.0));
}

/// A handle that is not a skinned model, and a clip index that names nothing,
/// are refused by the batch exactly as by the single readers - `Err(0)`, because
/// there is no rig, so nothing is needed and nothing is written.
#[test]
fn the_batch_refuses_what_the_single_readers_refuse() {
    let Some((device, queue)) = device() else {
        return;
    };
    let mut s = scene(device, queue);
    let h = s.add_model(device, queue, rig());
    let box_h = s.make_box(device, queue, [1.0; 4]);
    let (x, y, z, yaw, scale) = PLACE;
    let mut out = vec![-77.0f32; JOINTS * 9];

    assert_eq!(
        s.joint_worlds(box_h, x, y, z, yaw, scale, &mut out),
        Err(0),
        "a code-built primitive answered about joints"
    );
    assert_eq!(s.joint_bases(box_h, yaw, &mut out), Err(0));
    assert_eq!(
        s.clip_joint_worlds(h, 99, 0.0, x, y, z, yaw, scale, &mut out),
        Err(0),
        "a clip index the model does not have was accepted by the batch"
    );
    assert_eq!(s.clip_joint_bases(h, -1, 0.0, yaw, &mut out), Err(0));
    assert!(out.iter().all(|v| *v == -77.0), "a refused batch wrote");

    // The control: the same calls on the real handle and a real clip succeed.
    assert!(s.joint_worlds(h, x, y, z, yaw, scale, &mut out).is_ok());
}
