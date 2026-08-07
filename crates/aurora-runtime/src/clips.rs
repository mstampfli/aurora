//! CLIP DATA THE SIMULATION MAY ASK ABOUT.
//!
//! How far a clip's root travels between two times is a fact about an ASSET.
//! `Clip::root_pos` answers it from the track and nothing else - no frame, no
//! device, no pose. But the only copy of that track lived inside the renderer's
//! `Scene`, behind `with_gfx`, which is thread-local and answers with a DEFAULT
//! off the frontend thread. So every animation builtin had to be declared
//! `owner`, `E0204` refused a system that called one, and the question "how far
//! did this tick's animation carry the body" could not be asked from the tick.
//!
//! What the game did instead: the FRAME advanced the animation once per tick
//! drained, then read one `r3d_root_dx` - "how far did the LAST update move
//! me" - and posted it. A frame that drained three ticks produced three deltas
//! and read the third; the other two were the animator's authored travel and
//! they were dropped. Measured on the tape's roll: 3.765m at one tick per frame
//! against 3.238m at two, so 14% of a dodge's distance depended on the frame
//! rate - and it was gone, not merely delayed, which is why a sweep looking for
//! redistribution could not name it.
//!
//! The models here are the SAME `Arc` the scene holds - one parse, one owner,
//! two readers - so this costs a refcount and no memory.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use aurora_render3d::model::Model;

#[derive(Default)]
pub(crate) struct Clips {
    models: HashMap<i64, Arc<Model>>,
}

thread_local! {
    static CLIPS_OWN: RefCell<Clips> = RefCell::new(Clips::default());
}

/// This thread's own clip store, for handing to workers. See `ROUTED_CELLS`.
pub(crate) fn own_cell() -> *const () {
    CLIPS_OWN.with(|c| c as *const _ as *const ())
}

struct ClipsSlot;

impl ClipsSlot {
    fn with<R>(&self, f: impl FnOnce(&RefCell<Clips>) -> R) -> R {
        let batch = crate::par_batch();
        if batch.is_null() {
            return CLIPS_OWN.with(f);
        }
        // SAFETY: as for every other routed cell - the owner is blocked in
        // `Latch::wait` until this job reports done, so its cell is alive.
        unsafe {
            crate::with_par_cell(
                batch,
                crate::par_cell(batch, crate::CELL_CLIPS) as *const RefCell<Clips>,
                f,
            )
        }
    }
}

const CLIPS: ClipsSlot = ClipsSlot;

/// Keep the clips of a model that just loaded.
pub(crate) fn remember(handle: i64, model: Arc<Model>) {
    CLIPS.with(|c| {
        c.borrow_mut().models.insert(handle, model);
    });
}

/// How long clip `clip` of `model` runs, in seconds, and **-1.0** when there is
/// no such clip.
///
/// NEGATIVE, NOT ZERO, and that is the documented contract rather than a choice
/// made here: `docs/04` spells out why. A duration is never negative, so -1.0
/// can only mean "no such clip" - while 0.0 would mean a stale handle, an index
/// the model does not have, AND a legitimate single-frame clip all at once,
/// which is what made the one number able to validate an index useless for it.
/// Answering 0.0 from this store would have quietly repealed that.
///
/// The simulation needs this to own the clock it advances: "has this clip
/// finished" is a question about a time and a duration, and answering it from
/// `r3d_anim_done` asks the RENDERER instead - the same borrowed clock that made
/// authored travel depend on the frame rate.
pub(crate) fn duration(model: i64, clip: i64) -> f64 {
    CLIPS.with(|c| {
        let c = c.borrow();
        let Some(m) = c.models.get(&model) else {
            return -1.0;
        };
        let Ok(i) = usize::try_from(clip) else {
            return -1.0;
        };
        m.clips.get(i).map(|cl| cl.duration as f64).unwrap_or(-1.0)
    })
}

/// How far clip `clip` of `model` carries its root from `t0` to `t1`, in the
/// model's own space.
///
/// A WRAP IS A LAP, not a leap backwards. A clip advanced past its end comes
/// back round with `t1 < t0`, and the plain difference of two positions then
/// reads as the whole cycle travelled in reverse - which is the shape of bug
/// that sends a looping runner sliding backwards once per stride. One pass of
/// the clip's own travel is added instead, which is what `AnimPlayer::advance`
/// does with its lap count.
///
/// Zero for a handle that never loaded, a clip index that does not exist, or a
/// clip authored in place - every locomotion loop is authored in place, and the
/// travel is lifted out of the pose at import precisely so the SIMULATION is
/// what moves the body.
pub(crate) fn root_between(model: i64, clip: i64, t0: f64, t1: f64) -> [f64; 3] {
    CLIPS.with(|c| {
        let c = c.borrow();
        let Some(m) = c.models.get(&model) else {
            return [0.0; 3];
        };
        let Ok(i) = usize::try_from(clip) else {
            return [0.0; 3];
        };
        let Some(cl) = m.clips.get(i) else {
            return [0.0; 3];
        };
        let mut d = cl.root_pos(t1 as f32) - cl.root_pos(t0 as f32);
        if t1 < t0 {
            d += cl.root_pass();
        }
        [d.x as f64, d.y as f64, d.z as f64]
    })
}
