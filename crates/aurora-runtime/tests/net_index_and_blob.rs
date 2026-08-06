//! A netcode index is REFUSED when it is negative, and a blob move is refused
//! when it would be short.
//!
//! # What was wrong
//!
//! Eighty-three netcode builtins wrote `i.max(0) as usize`. A negative index - an
//! underflowed counter, a `-1` that meant "none", a subtraction that went the
//! wrong way - silently became element 0. A READ then answered about the wrong
//! object, and a WRITE corrupted it, and neither said anything at all.
//!
//! The blob accessors on this same machine already aborted on that exact input
//! (`f32_load(b, -1)` is a diagnostic, not a clamp), so the two halves of one job
//! disagreed about whether a negative index is a bug. This is the half that was
//! wrong.
//!
//! # Why the tests look like this
//!
//! `fatal()` calls `exit(101)`, which would take the test binary with it, so each
//! check runs its body in a child process through `aurora-fault`. Every refusal is
//! paired with the SAME call at a legal index, so the checks cannot be satisfied
//! by a netcode that refuses everything - which would be a worse defect than the
//! one being fixed.

use aurora_runtime as rt;

const STATE_LEN: i64 = 7;
const INPUT_LEN: i64 = 3;

/// A host session in the thread-local slot, which is what the builtins reach.
fn host() {
    assert_eq!(rt::aurora_net_host(0), 1);
    rt::aurora_net_set_world_len(0, 4);
    rt::aurora_net_set_object_count(2);
}

/// The child side. One entry per case; a name with no body here is a hard failure
/// in the child, so a renamed case breaks loudly.
#[test]
fn faults() {
    aurora_fault::dispatch(&[
        // --- negative indices, and the legal call beside each one ---
        ("player_x_negative_id", || {
            host();
            rt::aurora_net_player_x(-1);
        }),
        ("player_x_legal_id", || {
            host();
            rt::aurora_net_player_x(0);
        }),
        ("set_world_negative_index", || {
            host();
            rt::aurora_net_set_world(0, -1, 5.0);
        }),
        ("set_world_legal_index", || {
            host();
            rt::aurora_net_set_world(0, 3, 5.0);
        }),
        ("set_world_negative_channel", || {
            host();
            rt::aurora_net_set_world(-1, 0, 5.0);
        }),
        ("object_x_negative_index", || {
            host();
            rt::aurora_net_object_x(-1);
        }),
        ("object_x_legal_index", || {
            host();
            rt::aurora_net_object_x(1);
        }),
        ("player_state_negative_slot", || {
            host();
            rt::aurora_net_player_state(0, -3);
        }),
        ("set_bot_count_negative", || {
            host();
            rt::aurora_net_set_bot_count(-2);
        }),
        // A weapon id past 255 was TRUNCATED to a different weapon, which is not an
        // error message anyone would ever see.
        ("weapon_id_past_the_byte", || {
            host();
            rt::aurora_net_weapon(256, 1.0, 90.0, 10.0);
        }),
        ("weapon_id_legal", || {
            host();
            rt::aurora_net_weapon(255, 1.0, 90.0, 10.0);
        }),
        // --- blob moves ---
        ("state_into_a_short_blob", || {
            host();
            unsafe { rt::aurora_net_sim(std::ptr::null(), std::ptr::null(), STATE_LEN, INPUT_LEN) };
            let b = rt::aurora_f32_blob(STATE_LEN - 1);
            rt::aurora_net_local_state_into(b);
        }),
        ("state_into_an_exact_blob", || {
            host();
            unsafe { rt::aurora_net_sim(std::ptr::null(), std::ptr::null(), STATE_LEN, INPUT_LEN) };
            let b = rt::aurora_f32_blob(STATE_LEN);
            assert_eq!(rt::aurora_net_local_state_into(b), STATE_LEN);
        }),
        ("state_from_a_short_blob", || {
            host();
            unsafe { rt::aurora_net_sim(std::ptr::null(), std::ptr::null(), STATE_LEN, INPUT_LEN) };
            let b = rt::aurora_f32_blob(STATE_LEN - 1);
            rt::aurora_net_set_local_state_from(b);
        }),
        ("state_blob_round_trip", || {
            host();
            unsafe { rt::aurora_net_sim(std::ptr::null(), std::ptr::null(), STATE_LEN, INPUT_LEN) };
            let src = rt::aurora_f32_blob(STATE_LEN);
            for (i, v) in [3.5f64, 1.0, -2.25, 0.5, 9.0, 0.0, -1.0].iter().enumerate() {
                rt::aurora_f32_store(src, i as i64, *v);
            }
            assert_eq!(rt::aurora_net_set_local_state_from(src), STATE_LEN);
            let out = rt::aurora_f32_blob(STATE_LEN);
            assert_eq!(rt::aurora_net_local_state_into(out), STATE_LEN);
            for i in 0..STATE_LEN {
                assert_eq!(
                    rt::aurora_f32_load(out, i),
                    rt::aurora_f32_load(src, i),
                    "slot {i} did not survive the round trip"
                );
            }
            rt::aurora_f32_blob_free(src);
            rt::aurora_f32_blob_free(out);
        }),
        ("world_blob_round_trip", || {
            host();
            let src = rt::aurora_f32_blob(5);
            for i in 0..5 {
                rt::aurora_f32_store(src, i, (i * 11 + 3) as f64);
            }
            // The blob's own length becomes the array's length.
            assert_eq!(rt::aurora_net_set_world_from(1, src), 5);
            assert_eq!(rt::aurora_net_world_len(1), 5);
            let out = rt::aurora_f32_blob(5);
            assert_eq!(rt::aurora_net_world_into(1, out), 5);
            for i in 0..5 {
                assert_eq!(rt::aurora_f32_load(out, i), (i * 11 + 3) as f64);
            }
        }),
        ("world_into_a_short_blob", || {
            host();
            let src = rt::aurora_f32_blob(5);
            rt::aurora_net_set_world_from(1, src);
            let out = rt::aurora_f32_blob(4);
            rt::aurora_net_world_into(1, out);
        }),
        ("object_state_blob_round_trip", || {
            host();
            let src = rt::aurora_f32_blob(6);
            for i in 0..6 {
                rt::aurora_f32_store(src, i, (i as f64) - 2.0);
            }
            assert_eq!(rt::aurora_net_set_object_state_from(1, src), 6);
            let out = rt::aurora_f32_blob(6);
            assert_eq!(rt::aurora_net_object_state_into(1, out), 6);
            for i in 0..6 {
                assert_eq!(rt::aurora_f32_load(out, i), (i as f64) - 2.0);
            }
        }),
        ("input_blob_reaches_the_session", || {
            host();
            unsafe { rt::aurora_net_sim(std::ptr::null(), std::ptr::null(), STATE_LEN, INPUT_LEN) };
            let b = rt::aurora_f32_blob(INPUT_LEN);
            rt::aurora_f32_store(b, 0, 4.0);
            rt::aurora_f32_store(b, 1, -1.0);
            rt::aurora_f32_store(b, 2, 0.5);
            rt::aurora_net_send_input_blob(b);
            // The host reads back what it was just given, for every peer including
            // itself - which is the whole point of `net_player_input`.
            assert_eq!(rt::aurora_net_player_input(0, 0), 4.0);
            assert_eq!(rt::aurora_net_player_input(0, 1), -1.0);
        }),
    ]);
}

// --- negative indices are refused, and legal ones still work ---

#[test]
fn a_negative_player_id_is_refused() {
    aurora_fault::run("faults", "player_x_negative_id")
        .aborted_with("net_player_x")
        .aborted_with("-1");
}
/// THE CONTROL. Without it the check above is satisfied by a `net_player_x` that
/// refuses every id.
#[test]
fn a_legal_player_id_still_answers() {
    aurora_fault::run("faults", "player_x_legal_id").returned_normally();
}

#[test]
fn a_negative_world_index_is_refused() {
    aurora_fault::run("faults", "set_world_negative_index")
        .aborted_with("net_set_world")
        .aborted_with("-1");
}
#[test]
fn a_negative_world_channel_is_refused() {
    aurora_fault::run("faults", "set_world_negative_channel").aborted_with("net_set_world");
}
#[test]
fn a_legal_world_write_still_lands() {
    aurora_fault::run("faults", "set_world_legal_index").returned_normally();
}

#[test]
fn a_negative_object_index_is_refused() {
    aurora_fault::run("faults", "object_x_negative_index")
        .aborted_with("net_object_x")
        .aborted_with("-1");
}
#[test]
fn a_legal_object_index_still_answers() {
    aurora_fault::run("faults", "object_x_legal_index").returned_normally();
}

#[test]
fn a_negative_state_slot_is_refused() {
    aurora_fault::run("faults", "player_state_negative_slot")
        .aborted_with("net_player_state")
        .aborted_with("-3");
}

#[test]
fn a_negative_count_is_refused() {
    aurora_fault::run("faults", "set_bot_count_negative")
        .aborted_with("net_set_bot_count")
        .aborted_with("-2");
}

/// `.max(0) as u8` turned weapon 256 into weapon 0 - a DIFFERENT weapon, applied
/// as authoritative damage, with nothing to see.
#[test]
fn a_weapon_id_past_the_byte_is_refused() {
    aurora_fault::run("faults", "weapon_id_past_the_byte")
        .aborted_with("net_weapon")
        .aborted_with("256");
}
#[test]
fn the_last_legal_weapon_id_is_still_accepted() {
    aurora_fault::run("faults", "weapon_id_legal").returned_normally();
}

// --- a blob move is whole or it is refused ---

/// A SHORT move is the dangerous one: the caller cannot tell a 7-float state from
/// the first 6 floats of one, because both come back as "success".
#[test]
fn reading_a_state_into_a_short_blob_is_refused() {
    aurora_fault::run("faults", "state_into_a_short_blob").aborted_with("net_local_state_into");
}
#[test]
fn reading_a_state_into_an_exact_blob_works() {
    aurora_fault::run("faults", "state_into_an_exact_blob").returned_normally();
}
#[test]
fn writing_a_state_from_a_short_blob_is_refused() {
    aurora_fault::run("faults", "state_from_a_short_blob").aborted_with("net_set_local_state_from");
}
#[test]
fn a_state_blob_round_trips_exactly() {
    aurora_fault::run("faults", "state_blob_round_trip").returned_normally();
}

#[test]
fn a_world_blob_round_trips_exactly() {
    aurora_fault::run("faults", "world_blob_round_trip").returned_normally();
}
#[test]
fn reading_a_world_into_a_short_blob_is_refused() {
    aurora_fault::run("faults", "world_into_a_short_blob").aborted_with("net_world_into");
}

#[test]
fn an_object_state_blob_round_trips_exactly() {
    aurora_fault::run("faults", "object_state_blob_round_trip").returned_normally();
}

/// The converse of `net_set_bot_input` that never existed: a game had to
/// hand-roll a per-float loop to get an input blob onto the wire.
#[test]
fn an_input_blob_reaches_the_session() {
    aurora_fault::run("faults", "input_blob_reaches_the_session").returned_normally();
}
