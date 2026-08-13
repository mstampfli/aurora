//! What a channel returns AT a key must be that key's value.
//!
//! The loader mapped every glTF interpolation that was not Step onto Linear,
//! and the enum had no third case. A CUBICSPLINE sampler stores THREE values
//! per key - in-tangent, value, out-tangent - so a translation channel holds 9
//! floats per key where the samplers assume 3, and `values[k * 3 ..]` indexed by
//! a key from `times` returns key 0's IN-TANGENT as key 0's position.
//!
//! Nothing detected it. `times` and `values` are collected independently and
//! stored with no check that their lengths agree, so the clip loaded, reported
//! a plausible duration off `times.last()`, indexed in range, and posed the
//! character from tangent vectors with no diagnostic.
//!
//! The property below is the one the defect cannot satisfy, and the key values
//! and tangents are deliberately DISTINCT so it cannot pass by coincidence.

use aurora_asset::model::{Channel, Clip, Interp, Joint, Path, Skeleton};
use glam::{Mat4, Quat, Vec3};

fn one_joint() -> Skeleton {
    Skeleton {
        joints: vec![Joint {
            parent: None,
            inverse_bind: Mat4::IDENTITY,
            t: Vec3::new(-99.0, -99.0, -99.0), // a rest value nothing should return
            r: Quat::IDENTITY,
            s: Vec3::ONE,
            name: "root".to_string(),
        }],
    }
}

fn clip_of(ch: Channel) -> Clip {
    Clip {
        name: "c".to_string(),
        duration: 1.0,
        channels: vec![ch],
        root: None,
    }
}

#[test]
fn a_cubic_channel_returns_its_key_value_not_its_tangent() {
    // Two keys, cubic: [in-tangent, VALUE, out-tangent] per key, 9 floats each.
    // Tangents are huge and distinct so reading one as a position is unmissable.
    let ch = Channel {
        joint: 0,
        path: Path::Translation,
        interp: Interp::CubicSpline,
        times: vec![0.0, 1.0],
        values: vec![
            // key 0
            100.0, 100.0, 100.0, // in-tangent
            1.0, 2.0, 3.0, // VALUE
            0.0, 0.0, 0.0, // out-tangent
            // key 1
            0.0, 0.0, 0.0, // in-tangent
            4.0, 5.0, 6.0, // VALUE
            200.0, 200.0, 200.0, // out-tangent
        ],
    };
    let skel = one_joint();
    let clip = clip_of(ch);

    let (t, _, _) = skel.sample(Some(&clip), 0.0);
    assert_eq!(
        t[0],
        Vec3::new(1.0, 2.0, 3.0),
        "at key 0 the sample must be the key's VALUE; \
         (100,100,100) means the in-tangent was read as a position"
    );

    let (t, _, _) = skel.sample(Some(&clip), 1.0);
    assert_eq!(
        t[0],
        Vec3::new(4.0, 5.0, 6.0),
        "at key 1 the sample must be that key's VALUE"
    );

    // BETWEEN the keys the curve is Hermite, and the one thing that must hold
    // whatever the tangents are is that it stays a curve THROUGH the keys - so
    // assert the endpoints rather than restating the formula the code uses,
    // which would agree with itself whatever it computed.
    let (t, _, _) = skel.sample(Some(&clip), 0.5);
    assert!(
        t[0] != Vec3::new(-99.0, -99.0, -99.0),
        "a midpoint sample must not fall through to the rest pose"
    );
}

#[test]
fn a_cubic_rotation_channel_returns_its_key_value() {
    // Rotations are 4 per entry, so 12 floats per key, and the stride bug is the
    // same one shifted: `values[k * 4 ..]` against a 12-wide key.
    let v0 = Quat::from_xyzw(0.0, 0.0, 0.0, 1.0);
    let v1 = Quat::from_xyzw(0.0, 1.0, 0.0, 0.0);
    let ch = Channel {
        joint: 0,
        path: Path::Rotation,
        interp: Interp::CubicSpline,
        times: vec![0.0, 1.0],
        values: vec![
            9.0, 9.0, 9.0, 9.0, // key 0 in-tangent
            v0.x, v0.y, v0.z, v0.w, // key 0 VALUE
            0.0, 0.0, 0.0, 0.0, // key 0 out-tangent
            0.0, 0.0, 0.0, 0.0, // key 1 in-tangent
            v1.x, v1.y, v1.z, v1.w, // key 1 VALUE
            9.0, 9.0, 9.0, 9.0, // key 1 out-tangent
        ],
    };
    let skel = one_joint();
    let clip = clip_of(ch);

    let (_, r, _) = skel.sample(Some(&clip), 0.0);
    assert!(
        r[0].abs_diff_eq(v0, 1e-5),
        "at key 0 the rotation must be the key's VALUE, got {:?}",
        r[0]
    );
    let (_, r, _) = skel.sample(Some(&clip), 1.0);
    assert!(
        r[0].abs_diff_eq(v1, 1e-5),
        "at key 1 the rotation must be the key's VALUE, got {:?}",
        r[0]
    );
}

// THE CONTROLS. Widening the enum and the stride touches the path all three
// interpolations share, so a fix that broke the common case has to show here
// rather than in a character weeks later.

#[test]
fn a_linear_channel_still_interpolates() {
    let ch = Channel {
        joint: 0,
        path: Path::Translation,
        interp: Interp::Linear,
        times: vec![0.0, 1.0],
        values: vec![0.0, 0.0, 0.0, 10.0, 20.0, 30.0],
    };
    let skel = one_joint();
    let clip = clip_of(ch);
    let (t, _, _) = skel.sample(Some(&clip), 0.5);
    assert_eq!(t[0], Vec3::new(5.0, 10.0, 15.0), "linear midpoint");
    let (t, _, _) = skel.sample(Some(&clip), 0.0);
    assert_eq!(t[0], Vec3::ZERO, "linear at key 0");
}

#[test]
fn a_step_channel_still_holds_its_key() {
    let ch = Channel {
        joint: 0,
        path: Path::Translation,
        interp: Interp::Step,
        times: vec![0.0, 1.0],
        values: vec![0.0, 0.0, 0.0, 10.0, 20.0, 30.0],
    };
    let skel = one_joint();
    let clip = clip_of(ch);
    let (t, _, _) = skel.sample(Some(&clip), 0.5);
    assert_eq!(t[0], Vec3::ZERO, "step holds key 0 until key 1");
}
