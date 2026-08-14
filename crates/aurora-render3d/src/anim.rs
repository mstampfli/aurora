//! Skeletal animation: sample a clip's TRS channels at a time, pose the
//! skeleton, and produce per-joint skinning matrices for the vertex shader.

use glam::{Mat4, Quat, Vec3, Vec4};

use crate::model::{Model, Skeleton};

/// Below this, a requested fade DURATION counts as instant.
///
/// `1.0 / fade` stops being a meaningful rate long before `fade` reaches zero,
/// so the cutoff is a real decision and not a guard against division by zero.
const FADE_EPSILON: f32 = 0.0001;

/// "Instant" expressed as a rate: large enough to finish a fade inside one
/// frame at any dt the engine runs at.
const INSTANT_FADE_RATE: f32 = 1_000_000.0;

/// The per-second rate that carries a fade from 0 to 1 over `fade` seconds.
///
/// One function because it was five copies of the same two bare literals, in
/// `play_upper`, `aim_upper` and `stop_upper`. With the rule written out at
/// every site, changing what counts as an instant fade meant finding all five
/// and getting all five right; missing one leaves an overlay easing in beside
/// an overlay that snaps.
///
/// NOT every `0.0001` in this file is this question, and the two that are not
/// stay where they are. `restart` and `blend_space` test `fade > FADE_EPSILON
/// && self.posed` to decide whether to crossfade AT ALL, and answer "no" with
/// `blend = 1.0, blend_rate = 0.0` - the fade already COMPLETE, which is the
/// opposite of finishing quickly - so they share the epsilon and nothing more.
/// `sample_pair` tests a WEIGHT, not a duration - and pairs it with a `0.9999`
/// cutoff at the other end, which is what a weight epsilon looks like and what
/// a duration never has. The digits agreeing is a coincidence, and tying them
/// together would mean a change to one silently moving the other.
fn fade_rate(fade: f32) -> f32 {
    if fade > FADE_EPSILON {
        1.0 / fade
    } else {
        INSTANT_FADE_RATE
    }
}

/// Which skin joints are HIDDEN on one body.
///
/// A rig has as many joints as the artist authored it with, so the only bound
/// that can be right is the skeleton's own. This was a bare `u64` and
/// `hide_joint` silently ignored every joint from 64 up - and the rig the engine
/// is most often pointed at, Mixamo's with full fingers, is 65 bones. Asking to
/// hide the last one did nothing and said nothing, which is the shape of defect
/// this whole pass exists to remove.
///
/// No allocation until something is actually hidden, so an ordinary body pays
/// nothing for the generality.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JointMask {
    words: Vec<u64>,
}

impl JointMask {
    /// An empty mask: nothing hidden, nothing allocated.
    pub const fn new() -> JointMask {
        JointMask { words: Vec::new() }
    }

    /// Hide `joint`. Any index is representable - the mask grows to hold it.
    pub fn insert(&mut self, joint: usize) {
        let w = joint / 64;
        if w >= self.words.len() {
            self.words.resize(w + 1, 0);
        }
        self.words[w] |= 1u64 << (joint % 64);
    }

    /// Is `joint` hidden?
    pub fn contains(&self, joint: usize) -> bool {
        self.words
            .get(joint / 64)
            .is_some_and(|w| (w >> (joint % 64)) & 1 == 1)
    }

    /// Show everything again.
    pub fn clear(&mut self) {
        self.words.clear();
    }

    /// Is nothing hidden?
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|w| *w == 0)
    }

    /// How many joints are hidden.
    pub fn len(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }
}

/// Tracks playback of a clip on a model, with crossfade blending from the
/// previously-playing clip.
#[derive(Clone)]
pub struct AnimPlayer {
    pub clip: usize,
    pub time: f32,
    pub speed: f32,
    pub looping: bool,
    // Crossfade source (the clip we're blending out of). A WHOLE playback state - clip, clock,
    // loop flag and rate - because those four decide together where the outgoing clip stands
    // while it fades, and three of them cannot answer it. Captured with `prev_clip`, never apart.
    prev_clip: usize,
    prev_time: f32,
    prev_looping: bool,
    prev_speed: f32,
    blend: f32,      // 0 = fully prev, 1 = fully current
    blend_rate: f32, // blend units per second (1/fade_seconds)
    // Has this body EVER been posed? A crossfade needs something to fade FROM, and before the
    // first state is declared there is nothing: the fields above still hold their defaults, which
    // read as "clip 0 at time 0". Clip 0 is whatever the file happened to ship first - on an
    // assembled character that is the model's own embedded clip, a rest pose - so a first
    // `restart`/`blend` carrying a fade crossfaded every body IN FROM ITS BIND POSE.
    //
    // That is the T-pose flash. Measured on the player's own walk: the right hand starts at
    // -0.784 with the rest pose at -0.800 and the walking pose at -0.294, and takes the whole
    // fade to arrive. Every creature did it on spawn, every body did it on a room change, and
    // the player did it at startup.
    //
    // The upper-body layer never had this bug because it already asks: `play_upper` skips the
    // clip crossfade while `!self.upper` and lets the overlay's own weight fade in from the base.
    // This is the base layer being told the same thing structurally, so that no caller has to
    // prime a body with a throwaway `play` before declaring its real state.
    posed: bool,
    // Sustained two-clip BASE blend (e.g. idle <-> run by movement speed): when `bblend_on`, the
    // full-body base pose is lerp(clip, bclip2, bblend). `btime2` advances bclip2 independently, so
    // both loops play at their own cadence. Call blend() every frame to track a continuous value.
    // THE DIRECTION AXIS. Each base slot is a PAIR of clips sampled at that
    // slot's own clock and mixed by `bdir`, so locomotion is a 2x2 blend space:
    // idle/walk or walk/run on one axis, and the two directional cycles either
    // side of where the stick is pointing on the other.
    //
    // A pair rather than a wider set with its own phase model, because the
    // clips in a tier have IDENTICAL durations - every walk in the pack is
    // 1.0333s and every run is 0.7s - so two cycles started together on one
    // clock stay in phase exactly. There is nothing to synchronise.
    //
    // Equal to their partners when nothing is asking for a direction, which is
    // what makes the plain two-clip `blend` the same mechanism rather than a
    // second one.
    aclip2: usize,
    bclip2b: usize,
    bdir: f32,
    bclip2: usize,
    btime2: f32,
    bblend: f32,
    bblend_on: bool,
    // Optional upper-body overlay: a second clip applied only to `umask_root` and its
    // descendants (e.g. shoot/reload on the arms while the legs keep running). `uweight`
    // fades the overlay in/out so it never pops.
    pub upper: bool,
    pub uclip: usize,
    pub utime: f32,
    uspeed: f32,
    pub ulooping: bool,
    umask_root: usize,
    uweight: f32,
    uweight_target: f32,
    uweight_rate: f32,
    // Optional AIM BLEND: when `ublend_on`, the upper overlay is a weighted blend of `uclip` and
    // `uclip2` (ublend 0 = uclip, 1 = uclip2) BEFORE it is masked in - e.g. lerp a look-down aim
    // pose into a look-up one by the player's pitch. Both clips share `utime`.
    uclip2: usize,
    ublend: f32,
    ublend_on: bool,
    // Upper-overlay CROSSFADE: when the overlay clip changes (e.g. aim -> katana swing -> aim), the
    // old overlay pose (uprev_clip @ uprev_time) is crossfaded into the new one over `ufade` 0->1, so
    // overlay-to-overlay transitions blend instead of popping. Separate from `uweight` (overlay-vs-base).
    // The same whole state as `prev_*`, for the overlay's own crossfade source.
    uprev_clip: usize,
    uprev_time: f32,
    uprev_looping: bool,
    uprev_speed: f32,
    ufade: f32,
    ufade_rate: f32,
    // Per-bone POSE overrides: an extra local rotation pre-multiplied onto a joint after the clip
    // pose is sampled (and after the upper overlay). Lets game code author a pose the clips don't
    // have - e.g. bend the thighs forward into a slide while the spine keeps its upright clip pose.
    // Set each frame by the caller; cleared with clear_pose().
    //
    // This was `[(u32, Quat); 8]` with a count, and `set_pose` dropped the NINTH distinct joint on
    // the floor - no diagnostic, no refusal. A game authoring a pose across nine bones got eight of
    // them, so the character was posed WRONG rather than not posed, which is the harder failure to
    // see. A pose is as wide as the author made it; the storage now is too. Empty by default, so a
    // body that never poses a bone allocates nothing (which is nearly all of them), and it is the
    // reason `AnimPlayer` is no longer `Copy` - nothing outside this file ever copied one.
    pose: Vec<(u32, Quat)>,
    // ROOT MOTION: the ground the base layer covered during the LAST advance, in the model's own
    // space. A per-update delta and never a running total, because the caller integrates it into a
    // position it owns - a total would have to be reset by hand and the first caller to forget
    // would teleport.
    root_delta: Vec3,
}

impl Default for AnimPlayer {
    fn default() -> Self {
        AnimPlayer {
            clip: 0,
            time: 0.0,
            speed: 1.0,
            looping: true,
            prev_clip: 0,
            prev_time: 0.0,
            prev_looping: true,
            prev_speed: 1.0,
            blend: 1.0,
            blend_rate: 0.0,
            posed: false,
            aclip2: 0,
            bclip2b: 0,
            bdir: 0.0,
            bclip2: 0,
            btime2: 0.0,
            bblend: 0.0,
            bblend_on: false,
            upper: false,
            uclip: 0,
            utime: 0.0,
            uspeed: 1.0,
            ulooping: true,
            umask_root: 0,
            uweight: 0.0,
            uweight_target: 0.0,
            uweight_rate: 0.0,
            uclip2: 0,
            ublend: 0.0,
            ublend_on: false,
            uprev_clip: 0,
            uprev_time: 0.0,
            uprev_looping: true,
            uprev_speed: 1.0,
            ufade: 1.0,
            ufade_rate: 0.0,
            pose: Vec::new(),
            root_delta: Vec3::ZERO,
        }
    }
}

impl AnimPlayer {
    pub fn new() -> AnimPlayer {
        AnimPlayer::default()
    }

    /// Switch to `clip`, crossfading from the current pose over `fade` seconds
    /// (0 = instant). Restarts the clip at time 0.
    /// Ensure `clip` is the clip playing. Idempotent: calling this every frame
    /// with what is already running adjusts the speed and otherwise does
    /// NOTHING.
    ///
    /// This used to restart unconditionally - `time = 0.0` on every call - which
    /// made it unusable from the place games actually drive animation: a frame
    /// loop that says what state a character is in. Every caller had to
    /// remember to guard it, ten call sites hand-rolled three different guards
    /// (`anim_clip` comparisons, a `fell` flag on a component, nothing at all),
    /// and the ones that forgot re-seeded time every frame. That is a character
    /// frozen on frame 0, jittering, with no transition ever completing - which
    /// is exactly how it looked.
    ///
    /// "Play" is a statement about what SHOULD be on screen. Use
    /// [`Player::restart`] for the rare case that genuinely means "again from
    /// the top", such as the second swing of a combo reusing one clip.
    pub fn play(&mut self, clip: usize, looping: bool, speed: f32, fade: f32) {
        if self.clip == clip && self.looping == looping && !self.bblend_on {
            // Already what is asked for. Speed may still be tuned live (a
            // windup stretched to its frame data), so take that and leave the
            // clock alone.
            self.speed = speed;
            // A fresh player's default IS clip 0 at time 0, so asking for clip 0
            // first lands here rather than in `restart` - and the body is then
            // genuinely showing what was asked for. Say so, or the NEXT
            // transition would find `posed` false and snap when it should fade.
            self.posed = true;
            return;
        }
        self.restart(clip, looping, speed, fade);
    }

    /// Start `clip` from the top, even if it is already the clip playing.
    pub fn restart(&mut self, clip: usize, looping: bool, speed: f32, fade: f32) {
        // `posed`: there is nothing to fade out of before the first state is declared. See the
        // field's comment - fading from the defaults means fading from clip 0's rest pose.
        if fade > FADE_EPSILON && self.posed {
            // Crossfade out of what the base layer is SHOWING.
            //
            // Captured before `looping`/`speed` below are overwritten with the INCOMING clip's,
            // and in one group so the four cannot be captured apart.
            //
            // Through `base_dominant`, because when the base is a sustained blend the pose on
            // screen is a composed one and `self.clip` is only its FIRST half. Leaving a sprint
            // for a swing faded out of the WALK clip - the other half of the pair, at a different
            // phase - so the transition started by snapping to a pose the body was not in.
            // `blend` and `play_upper` both already took the dominant half; this was the third
            // site and it answered the question its own way.
            let (c, t, looping, spd) = self.base_dominant();
            self.prev_clip = c;
            self.prev_time = t;
            self.prev_looping = looping;
            self.prev_speed = spd;
            self.blend = 0.0;
            self.blend_rate = 1.0 / fade;
        } else {
            self.blend = 1.0;
            self.blend_rate = 0.0;
        }
        self.clip = clip;
        self.time = 0.0;
        self.looping = looping;
        self.speed = speed;
        self.bblend_on = false; // a single base clip again, not a sustained blend
        self.posed = true;
    }

    /// Drive the FULL-BODY base as a sustained weighted blend of two clips (`clip_a` at weight 0,
    /// `clip_b` at weight 1) - e.g. idle <-> run by movement speed, so the legs ease smoothly into
    /// standing still instead of snapping. Call every frame to update the weight.
    ///
    /// Changing the PAIR is a transition and is treated as one. This used to
    /// assign the two clip indices straight over the old ones and leave both
    /// clocks alone, which produced two distinct failures in one line:
    ///
    /// - the new clip was sampled at the OUTGOING clip's phase, so a walk cycle
    ///   caught mid-stride resumed wherever the idle happened to stand. Every
    ///   change of direction popped, and the pair changes on a threshold - so
    ///   walking at the speed where idle<->walk becomes walk<->run popped on
    ///   every frame the speed crossed it.
    /// - a shorter incoming clip wrapped that stale clock (`advance_time` takes
    ///   `rem_euclid` of a looping clip), so the animation clock went BACKWARDS
    ///   with no state change - indistinguishable, in a still frame, from a clip
    ///   playing normally.
    ///
    /// Both are answered here rather than by asking callers to notice: a clip
    /// carried across the swap keeps its own clock exactly (so idle<->walk
    /// becoming walk<->run is seamless, the walk simply moves slots), a clip
    /// being replaced hands over its normalised PHASE (so the feet of a forward
    /// stride land where the feet of a strafe would), and the composed outgoing
    /// pose is crossfaded out over `fade` like any other transition.
    /// `looping` is whether the PAIR loops. Locomotion does; a pair of one-shots -
    /// two directional rolls blended to point a dodge between them - does not, and
    /// forcing it wrapped the roll back to its first frame and rolled again forever.
    /// It is a property of the clips, so it is stated by the caller rather than
    /// assumed here.
    // Mirrors `r3d_anim_blend`'s row in `aurora-abi`, the single source of truth
    // for its signature.
    #[allow(clippy::too_many_arguments)]
    pub fn blend(
        &mut self,
        model: &Model,
        clip_a: usize,
        clip_b: usize,
        weight: f32,
        speed: f32,
        fade: f32,
        looping: bool,
    ) {
        self.blend_space(
            model, clip_a, clip_a, clip_b, clip_b, 0.0, weight, speed, fade, looping,
        )
    }

    /// A 2x2 BLEND SPACE: two tiers, two directions in each, one weight along
    /// each axis.
    ///
    /// `a0`/`a1` are the lower tier and `b0`/`b1` the upper - idle and walk, or
    /// walk and run - and `dir` mixes within BOTH tiers at once, because a stick
    /// pointing half-right points half-right whether you are walking or running.
    ///
    /// This exists because locomotion was quantised: six directional clips
    /// chosen by thresholding the stick, so walking thirty degrees right showed
    /// either a pure forward stride or a pure sideways one and never the mix.
    /// The crossfade between them was correct and it is not what "too snappy"
    /// means - a fade smooths the JOIN between two poses that are both wrong for
    /// where the player is actually going.
    ///
    /// `blend` is this with both tiers collapsed, so there is one mechanism.
    #[allow(clippy::too_many_arguments)]
    pub fn blend_space(
        &mut self,
        model: &Model,
        a0: usize,
        a1: usize,
        b0: usize,
        b1: usize,
        dir: f32,
        weight: f32,
        speed: f32,
        fade: f32,
        looping: bool,
    ) {
        let clip_a = a0;
        let clip_b = b0;
        let entering = !self.bblend_on;
        // The DIRECTION weight moving is not a swap. It is the axis this exists
        // to make continuous, and treating it as a clip change would crossfade
        // on every frame the stick moves - which is the snap, restored.
        let swapped = !entering
            && (self.clip != clip_a
                || self.bclip2 != clip_b
                || self.aclip2 != a1
                || self.bclip2b != b1);
        if entering || swapped {
            // Crossfade out of whatever the base layer is SHOWING - which, when
            // already blending, is a composed pose rather than one clip. Its
            // dominant half is the source, exactly as `play_upper` takes the
            // dominant half of an aim blend.
            if fade > FADE_EPSILON && self.posed {
                let (c, t, looping, spd) = self.base_dominant();
                self.prev_clip = c;
                self.prev_time = t;
                self.prev_looping = looping;
                self.prev_speed = spd;
                self.blend = 0.0;
                self.blend_rate = 1.0 / fade;
            } else {
                self.blend = 1.0;
                self.blend_rate = 0.0;
            }
        }
        if entering {
            // A fresh pair starts at the top of both cycles. The crossfade above
            // covers the join, and inheriting the phase of whatever one-shot was
            // playing is meaningless.
            self.time = 0.0;
            self.btime2 = 0.0;
        } else if swapped {
            let (ta, tb) = self.reclocked(model, clip_a, clip_b);
            self.time = ta;
            self.btime2 = tb;
        }
        self.bblend_on = true;
        self.clip = clip_a;
        self.bclip2 = clip_b;
        self.aclip2 = a1;
        self.bclip2b = b1;
        self.bdir = dir.clamp(0.0, 1.0);
        self.bblend = weight.clamp(0.0, 1.0);
        self.looping = looping;
        self.speed = speed;
        self.posed = true;
    }

    /// The second clip of a sustained base blend, or -1 when the base is one clip.
    pub fn blend_clip(&self) -> i64 {
        if self.bblend_on {
            self.bclip2 as i64
        } else {
            -1
        }
    }

    /// How far through a sustained base blend the base layer is, or -1 when it
    /// is not blending. See [`Scene::anim_blend_weight`] for why this is asked.
    pub fn blend_weight(&self) -> f32 {
        if self.bblend_on {
            self.bblend
        } else {
            -1.0
        }
    }

    /// Where each half of an incoming blend pair should pick up the cycle.
    ///
    /// Called with the pair about to be installed, while `self` still holds the
    /// outgoing one. Three cases, in order of how much continuity they preserve:
    /// the same clip in the other slot hands over its clock untouched, the same
    /// clip in the same slot keeps its own, and a genuinely new clip enters at
    /// the phase - the fraction through the cycle - its predecessor had reached.
    fn reclocked(&self, model: &Model, clip_a: usize, clip_b: usize) -> (f32, f32) {
        let dur = |c: usize| model.clips.get(c).map(|c| c.duration).unwrap_or(0.0);
        let ta = if clip_a == self.clip {
            self.time
        } else if clip_a == self.bclip2 {
            self.btime2
        } else {
            phase_across(self.time, dur(self.clip), dur(clip_a))
        };
        let tb = if clip_b == self.bclip2 {
            self.btime2
        } else if clip_b == self.clip {
            self.time
        } else {
            phase_across(self.btime2, dur(self.bclip2), dur(clip_b))
        };
        (ta, tb)
    }

    /// The single clip + playback state currently dominating the BASE layer (the
    /// crossfade source): the higher-weighted half of a sustained blend, else the
    /// base clip. The mirror of [`AnimPlayer::upper_dominant`] for the full body.
    fn base_dominant(&self) -> (usize, f32, bool, f32) {
        if self.bblend_on && self.bblend >= 0.5 {
            // A sustained blend always loops both halves, and its halves run at
            // their own cadence with `speed` applied to the second - which is
            // what `advance` gives `bclip2`.
            (self.bclip2, self.btime2, true, self.speed)
        } else if self.bblend_on {
            (self.clip, self.time, true, self.base_speed())
        } else {
            (self.clip, self.time, self.looping, self.base_speed())
        }
    }

    /// Start (or swap) an upper-body overlay clip, masked to `mask_root` + its descendants,
    /// fading the overlay weight in over `fade` seconds. The lower body keeps the base clip.
    pub fn play_upper(
        &mut self,
        clip: usize,
        looping: bool,
        speed: f32,
        fade: f32,
        mask_root: usize,
    ) {
        if self.upper {
            // Already overlaying: crossfade FROM the current overlay pose into the new clip.
            let (dc, dtime) = self.upper_dominant();
            self.uprev_clip = dc;
            self.uprev_time = dtime;
            self.uprev_looping = self.ulooping;
            self.uprev_speed = self.uspeed;
            self.ufade = 0.0;
            self.ufade_rate = fade_rate(fade);
        } else {
            self.uweight = 0.0;
            self.ufade = 1.0; // coming from the base; the uweight fade-in covers it, no clip crossfade
        }
        self.upper = true;
        self.ublend_on = false; // a plain single-clip overlay (reload/recoil/swing), not an aim blend
        self.uclip = clip;
        self.utime = 0.0;
        self.ulooping = looping;
        self.uspeed = speed;
        self.umask_root = mask_root;
        self.uweight_target = 1.0;
        self.uweight_rate = fade_rate(fade);
    }

    /// Drive the upper-body overlay as a weighted BLEND of two clips (`clip_a` at weight 0,
    /// `clip_b` at weight 1), masked to `mask_root`. Built to be called EVERY frame to track a
    /// continuous value (e.g. aim pitch): only the first call that enters blend mode fades the
    /// overlay in, so updating the weight/clips per frame stays smooth and never re-pops.
    pub fn aim_upper(
        &mut self,
        clip_a: usize,
        clip_b: usize,
        weight: f32,
        speed: f32,
        fade: f32,
        mask_root: usize,
    ) {
        let was_blend = self.ublend_on;
        if !self.upper {
            self.uweight = 0.0;
            self.utime = 0.0;
            self.ufade = 1.0;
        } else if !was_blend {
            // Transitioning INTO the aim blend from a single-clip overlay (katana/reload/recoil): crossfade.
            self.uprev_clip = self.uclip;
            self.uprev_time = self.utime;
            self.uprev_looping = self.ulooping;
            self.uprev_speed = self.uspeed;
            self.ufade = 0.0;
            self.ufade_rate = fade_rate(fade);
        }
        self.upper = true;
        self.ublend_on = true;
        self.uclip = clip_a;
        self.uclip2 = clip_b;
        self.ublend = weight.clamp(0.0, 1.0);
        self.ulooping = true;
        self.uspeed = speed;
        self.umask_root = mask_root;
        self.uweight_target = 1.0;
        if !was_blend {
            self.uweight_rate = fade_rate(fade);
        }
    }

    /// Fade the upper-body overlay back out over `fade` seconds (arms return to the base clip).
    pub fn stop_upper(&mut self, fade: f32) {
        self.uweight_target = 0.0;
        self.uweight_rate = fade_rate(fade);
    }

    /// The single clip + time currently dominating the upper overlay (the crossfade source): the
    /// higher-weighted clip of an aim blend, else the single overlay clip.
    fn upper_dominant(&self) -> (usize, f32) {
        if self.ublend_on && self.ublend >= 0.5 {
            (self.uclip2, self.utime)
        } else {
            (self.uclip, self.utime)
        }
    }

    /// Jump the upper-overlay playback to `t` seconds (e.g. skip a clip's wind-up). Clamped >= 0.
    pub fn seek_upper(&mut self, t: f32) {
        self.utime = t.max(0.0);
    }

    /// Jump the BASE clip to `t` seconds, cancelling any crossfade in progress.
    ///
    /// For state that is already true when you first see it: a player who went down ten seconds
    /// ago should be lying on the floor, not starting to fall over again, and a replicated body
    /// arrives mid-animation by definition. Playing from zero is a lie about when it happened.
    ///
    /// The crossfade is cancelled because a fade blends from where the PREVIOUS clip was, and
    /// after a deliberate jump that is a pose the game explicitly did not ask for.
    pub fn seek(&mut self, t: f32) {
        self.time = t.max(0.0);
        self.blend = 1.0;
    }

    /// Advance playback (and any crossfade) by `dt` seconds.
    /// Set a per-bone pose override: an extra local rotation pre-multiplied onto `joint` after the
    /// clip pose. Replaces any existing override for that joint. Call each frame; clear_pose() resets.
    ///
    /// Every joint the caller names is kept. There is no cap, because a cap here
    /// could only be enforced by discarding a pose the game asked for, and a
    /// character posed on eight of its nine authored bones looks like a bug in
    /// the animation rather than like a limit that was hit.
    pub fn set_pose(&mut self, joint: usize, q: Quat) {
        let j = joint as u32;
        match self.pose.iter_mut().find(|(k, _)| *k == j) {
            Some(slot) => slot.1 = q,
            None => self.pose.push((j, q)),
        }
    }

    /// How many distinct joints currently carry a pose override.
    ///
    /// The observable that makes "no override is silently dropped" a question
    /// with an answer: a test can author N and read N back.
    pub fn pose_len(&self) -> usize {
        self.pose.len()
    }

    /// Drop all per-bone pose overrides (back to the pure clip pose).
    pub fn clear_pose(&mut self) {
        self.pose.clear();
    }

    /// The ground the base layer covered during the last [`AnimPlayer::advance`],
    /// in the model's own space. Zero before the first one.
    pub fn root_delta(&self) -> Vec3 {
        self.root_delta
    }

    /// The rate the BASE clip's own clock runs at.
    ///
    /// In a sustained base blend, clip A (e.g. idle) keeps its natural cadence while clip B (e.g.
    /// run) is SPEED-WARPED by `speed`, so its footfalls track ground speed and don't slide. Plain
    /// single-clip playback uses `speed` directly. One function because [`AnimPlayer::advance`]
    /// and the crossfade snapshot must mean the same thing by it: the snapshot records the rate
    /// the outgoing clip WAS running at, and a second copy of this rule is how that would drift.
    ///
    /// Public because [`Scene::anim_speed`] hands it to game code, which needs to be able to ask
    /// what rate a body is ACTUALLY animating at rather than recomputing the rate it asked for.
    /// It answers about the same clip [`AnimPlayer::clip`] and the animation clock do, so the
    /// three readers describe one layer.
    pub fn base_speed(&self) -> f32 {
        if self.bblend_on {
            1.0
        } else {
            self.speed
        }
    }

    pub fn advance(&mut self, model: &Model, dt: f32) {
        let base_spd = self.base_speed();
        // Root motion is taken per clip over exactly the step each clip took, then blended by the
        // same weights the POSE is blended by. Measuring the blended root position instead would
        // fold the weight's own movement into the travel, and a crossfade between two clips whose
        // travel stands in different places would fling the character across the room in one frame.
        let step = advance_time(
            &mut self.time,
            model.clips.get(self.clip),
            dt * base_spd,
            self.looping,
        );
        let d = self.bdir.clamp(0.0, 1.0);
        let mut moved = travel(model, self.clip, step, self.time);
        if self.aclip2 != self.clip {
            moved = moved.lerp(travel(model, self.aclip2, step, self.time), d);
        }
        // Weighted the same way, and in the same ORDER, as `sample_base_blend` composes the pose:
        // the sustained two-clip blend first, then the crossfade in from whatever came before it.
        if self.bblend_on {
            let step = advance_time(
                &mut self.btime2,
                model.clips.get(self.bclip2),
                dt * self.speed,
                self.looping,
            );
            let mut b = travel(model, self.bclip2, step, self.btime2);
            if self.bclip2b != self.bclip2 {
                b = b.lerp(travel(model, self.bclip2b, step, self.btime2), d);
            }
            moved = moved.lerp(b, self.bblend.clamp(0.0, 1.0));
        }
        if self.blend < 1.0 {
            // Keep the outgoing clip moving for a smooth blend - on ITS OWN terms. Hard-coding the
            // loop flag wrapped a played-out one-shot back to frame 0 (`d.rem_euclid(d)` is 0), so
            // the finished clip re-covered its opening ground every fade and the mesh visibly
            // restarted mid-blend. Held non-looping it clamps at its end and travels nothing.
            let step = advance_time(
                &mut self.prev_time,
                model.clips.get(self.prev_clip),
                dt * self.prev_speed,
                self.prev_looping,
            );
            self.blend = (self.blend + self.blend_rate * dt).min(1.0);
            let out = travel(model, self.prev_clip, step, self.prev_time);
            moved = out.lerp(moved, self.blend);
        }
        self.root_delta = moved;
        // The upper-body overlay takes no part in it: it is masked to the upper body by definition,
        // so a clip that cannot move the legs must not move the character either.
        if self.upper {
            advance_time(
                &mut self.utime,
                model.clips.get(self.uclip),
                dt * self.uspeed,
                self.ulooping,
            );
            if self.ufade < 1.0 {
                // Keep the outgoing overlay clip moving while it crossfades out, on its own loop
                // flag and rate for the same reason as the base layer above.
                advance_time(
                    &mut self.uprev_time,
                    model.clips.get(self.uprev_clip),
                    dt * self.uprev_speed,
                    self.uprev_looping,
                );
                self.ufade = (self.ufade + self.ufade_rate * dt).min(1.0);
            }
            if self.uweight < self.uweight_target {
                self.uweight = (self.uweight + self.uweight_rate * dt).min(self.uweight_target);
            } else if self.uweight > self.uweight_target {
                self.uweight = (self.uweight - self.uweight_rate * dt).max(self.uweight_target);
            }
            if self.uweight_target <= 0.0 && self.uweight <= 0.0 {
                self.upper = false;
            }
        }
    }

    /// Sample the sustained two-clip base blend (e.g. idle<->run by speed), additionally crossfading
    /// IN from the previous single clip while `blend` < 1 so entering the blend (e.g. on landing from
    /// a jump) eases in instead of popping.
    fn sample_base_blend(
        &self,
        skel: &Skeleton,
        model: &Model,
    ) -> (Vec<Vec3>, Vec<Quat>, Vec<Vec3>) {
        let d = self.bdir.clamp(0.0, 1.0);
        let (ta, ra, sa) = sample_pair(skel, model, self.clip, self.aclip2, self.time, d);
        let (tb, rb, sb) = sample_pair(skel, model, self.bclip2, self.bclip2b, self.btime2, d);
        let w = self.bblend.clamp(0.0, 1.0);
        let mut t = ta;
        let mut r = ra;
        let mut s = sa;
        for i in 0..r.len() {
            t[i] = t[i].lerp(tb[i], w);
            r[i] = r[i].slerp(rb[i], w);
            s[i] = s[i].lerp(sb[i], w);
        }
        if self.blend < 1.0 {
            let (pt, pr, ps) = sample_locals(skel, model.clips.get(self.prev_clip), self.prev_time);
            let b = self.blend;
            for i in 0..r.len() {
                t[i] = pt[i].lerp(t[i], b);
                r[i] = pr[i].slerp(r[i], b);
                s[i] = ps[i].lerp(s[i], b);
            }
        }
        (t, r, s)
    }

    /// The skinning matrices for the current (possibly blended) pose. Empty if
    /// the model has no skeleton.
    /// The character's final LOCAL pose: base layer, upper-body overlay, and any
    /// per-bone overrides, in that order.
    ///
    /// One copy. This was written out twice - in `matrices`, which skins it, and
    /// in `joint_global`, which walks one joint of it to place a weapon - and the
    /// two were identical except that the second had lost the comments explaining
    /// what it did.
    ///
    /// They agree today, and agreeing is not the point: `joint_global` is what
    /// `r3d_joint_world` and `r3d_joint_basis` answer from, so a third animation
    /// layer added to one and not the other would leave the SWORD following a
    /// different pose from the ARM holding it - and nothing would report it,
    /// because both would still be producing a perfectly valid transform.
    fn posed_locals(&self, skel: &Skeleton, model: &Model) -> (Vec<Vec3>, Vec<Quat>, Vec<Vec3>) {
        let (mut t, mut r, mut s) = if self.bblend_on {
            self.sample_base_blend(skel, model)
        } else if self.blend >= 1.0 {
            sample_locals(skel, model.clips.get(self.clip), self.time)
        } else {
            blended_locals(
                skel,
                model.clips.get(self.prev_clip),
                self.prev_time,
                model.clips.get(self.clip),
                self.time,
                self.blend,
            )
        };
        // Upper-body overlay: replace the masked joints' local TRS with the overlay clip's,
        // weighted by the fade. Lower body is untouched, so the legs keep the base locomotion.
        if self.upper && self.uweight > 0.001 {
            let (mut ut, mut ur, mut us) =
                sample_locals(skel, model.clips.get(self.uclip), self.utime);
            if self.ublend_on {
                // Blend a SECOND upper clip in (aim look up/down) before masking onto the body.
                let (ut2, ur2, us2) = sample_locals(skel, model.clips.get(self.uclip2), self.utime);
                let b = self.ublend.clamp(0.0, 1.0);
                for i in 0..ur.len() {
                    ut[i] = ut[i].lerp(ut2[i], b);
                    ur[i] = ur[i].slerp(ur2[i], b);
                    us[i] = us[i].lerp(us2[i], b);
                }
            }
            if self.ufade < 1.0 {
                // Crossfade FROM the previous overlay clip into this one (smooth katana<->aim<->reload).
                let (pt, pr, ps) =
                    sample_locals(skel, model.clips.get(self.uprev_clip), self.uprev_time);
                let f = self.ufade.clamp(0.0, 1.0);
                for i in 0..ur.len() {
                    ut[i] = pt[i].lerp(ut[i], f);
                    ur[i] = pr[i].slerp(ur[i], f);
                    us[i] = ps[i].lerp(us[i], f);
                }
            }
            let mask = upper_mask(skel, self.umask_root);
            let w = self.uweight.clamp(0.0, 1.0);
            for i in 0..skel.joints.len() {
                if mask[i] {
                    t[i] = t[i].lerp(ut[i], w);
                    r[i] = r[i].slerp(ur[i], w);
                    s[i] = s[i].lerp(us[i], w);
                }
            }
        }
        // Per-bone pose overrides (e.g. a slide): rotate each named joint further in its parent frame.
        for &(j, q) in &self.pose {
            let j = j as usize;
            if j < r.len() {
                r[j] = q * r[j];
            }
        }
        (t, r, s)
    }

    pub fn matrices(&self, model: &Model, hidden: &JointMask) -> Vec<Mat4> {
        let Some(skel) = &model.skeleton else {
            return Vec::new();
        };
        // Base (full-body) local pose, crossfaded if mid-transition.
        let (t, r, s) = self.posed_locals(skel, model);
        locals_to_skin(skel, &t, &r, &s, hidden)
    }

    /// Model-space global transform of EVERY joint in the CURRENT pose (NOT
    /// skinned - no inverse-bind), or `None` when the model has no skeleton.
    ///
    /// This is what a caller asking about more than one joint should use, and
    /// what [`Anim::joint_global`] is a single-element view of. Answering about
    /// one joint costs a full pose sample and a full resolve - the pose is not
    /// separable, because a joint's global transform is the product of every
    /// ancestor's local, and the locals come from sampling every channel of the
    /// clip. So N questions about one body at one instant used to cost N poses;
    /// asked this way they cost one.
    pub fn joint_globals(&self, model: &Model) -> Option<Vec<Mat4>> {
        let skel = model.skeleton.as_ref()?;
        let (t, r, s) = self.posed_locals(skel, model);
        Some(skel.globals(&t, &r, &s))
    }

    /// Model-space global transform of one joint in the CURRENT pose (NOT skinned - no
    /// inverse-bind). For attaching a prop (a weapon) to a bone: world = draw * this.
    ///
    /// This answers about the pose ON SCREEN, which makes it a question only the
    /// presentation layer may ask. When the caller is a rule - "where is the
    /// blade on this tick of this swing" - it wants [`clip_joint_global`], which
    /// is the same arithmetic over the asset instead of over the controller.
    ///
    /// `None` for a joint this rig does not have, rather than the origin: a
    /// joint really can sit at the model origin, so the two must not share an
    /// answer.
    pub fn joint_global(&self, model: &Model, joint: usize) -> Option<Mat4> {
        let skel = model.skeleton.as_ref()?;
        if joint >= skel.joints.len() {
            return None;
        }
        self.joint_globals(model)?.get(joint).copied()
    }
}

/// The same point in the CYCLE, expressed on a different clip's clock.
///
/// Locomotion clips are the same walk cycle authored in different directions and
/// at different lengths, so what has to be continuous when one replaces another
/// is the fraction through the stride - not the seconds, which would land the
/// feet wherever the two durations happened to differ.
///
/// A clip with no duration (a missing index, a single-pose clip) has no phase to
/// carry, so the incoming clock starts at the top rather than at a fabricated
/// offset into a cycle that does not exist.
fn phase_across(time: f32, from: f32, to: f32) -> f32 {
    if from <= 0.0 || to <= 0.0 {
        return 0.0;
    }
    (time.rem_euclid(from) / from) * to
}

/// Advance `time` by `dt`, wrapping a looping clip.
///
/// Returns the step it took: `(from, laps)`, where `from` is the point on the clip the step STARTED
/// at and `laps` is how many times the clip's end was crossed (negative when played backwards).
///
/// Both are here rather than recomputed by the caller because this is the function that decides
/// where the clock lands, and root motion has to measure the same step the pose took. A wrap makes
/// the time jump backwards; read off the two clock readings alone that is a character yanked back to
/// the start of the clip, and the lap count is what turns it into the extra pass of travel it really
/// is. `from` is normalised for the same reason: a seek can leave the clock a hundred laps past the
/// end of a loop, and a step measured from there is a teleport.
fn advance_time(
    time: &mut f32,
    clip: Option<&crate::model::Clip>,
    dt: f32,
    looping: bool,
) -> (f32, f32) {
    let mut from = *time;
    let mut laps = 0.0;
    match clip.map(|c| c.duration) {
        Some(d) if d > 0.0 && looping => {
            from = from.rem_euclid(d);
            *time = from + dt;
            laps = (*time / d).floor();
            *time = time.rem_euclid(d);
        }
        Some(d) if d > 0.0 => {
            *time = (*time + dt).min(d);
        }
        _ => *time += dt,
    }
    (from, laps)
}

/// Whole passes of a clip that one update may pay out as travel.
///
/// `dt` is a delta in the caller's hands - a stalled frame, a script fast-forwarding a clip to pose
/// it - so the lap count is unbounded input, and a looping clip multiplies it by a whole stride. A
/// hitch that lands a character slightly short of where the clock says is recoverable; a character
/// flung through a wall and out of the level is not. Four passes is far past any real frame time at
/// any sane playback rate, so nothing that is merely slow is ever clipped by it.
const MAX_PASSES_PER_UPDATE: f32 = 4.0;

/// The root motion `clip` covered over the `step` [`advance_time`] just took, ending at `to`.
///
/// Zero for a clip that authors no travel, which is most of them.
///
/// The bound is applied HERE and not in [`advance_time`]: the clock stays truthful about where the
/// animation really is, only the distance paid out is capped. The partial-lap term is untouched, so
/// every normal step is exactly what it always was.
fn travel(model: &Model, clip: usize, step: (f32, f32), to: f32) -> Vec3 {
    let (from, laps) = step;
    let Some(c) = model.clips.get(clip) else {
        return Vec3::ZERO;
    };
    if c.root.is_none() {
        return Vec3::ZERO;
    }
    let laps = laps.clamp(-MAX_PASSES_PER_UPDATE, MAX_PASSES_PER_UPDATE);
    c.root_pos(to) - c.root_pos(from) + c.root_pass() * laps
}

/// Sample a clip at `time` into per-joint local TRS, starting from the
/// skeleton's defaults.
fn sample_locals(
    skel: &Skeleton,
    clip: Option<&crate::model::Clip>,
    time: f32,
) -> (Vec<Vec3>, Vec<Quat>, Vec<Vec3>) {
    skel.sample(clip, time)
}

/// Two clips sampled at ONE clock and mixed - the direction axis of a blend
/// space.
///
/// One clock rather than two because the members of a tier are the same cycle
/// authored in different directions and share a duration exactly, so a single
/// phase is not an approximation. `w` of 0 is the first clip alone, and the
/// common case - a base slot that is not blending directions - passes the same
/// clip twice and costs one extra sample of a pose that is then lerped with
/// itself.
fn sample_pair(
    skel: &Skeleton,
    model: &Model,
    c0: usize,
    c1: usize,
    time: f32,
    w: f32,
) -> (Vec<Vec3>, Vec<Quat>, Vec<Vec3>) {
    let (mut t, mut r, mut s) = sample_locals(skel, model.clips.get(c0), time);
    // Deliberately NOT FADE_EPSILON, despite the same digits: `w` is a blend
    // WEIGHT, paired with the 0.9999 cutoff just below. Folding the two together
    // would let a change to the fade-duration cutoff silently move the weight at
    // which the second clip stops being sampled.
    if c1 == c0 || w <= 0.0001 {
        return (t, r, s);
    }
    let (t1, r1, s1) = sample_locals(skel, model.clips.get(c1), time);
    if w >= 0.9999 {
        return (t1, r1, s1);
    }
    for i in 0..r.len() {
        t[i] = t[i].lerp(t1[i], w);
        r[i] = r[i].slerp(r1[i], w);
        s[i] = s[i].lerp(s1[i], w);
    }
    (t, r, s)
}

/// Model-space global transform of EVERY joint, sampled from a CLIP at a TIME -
/// with no reference to whatever that model happens to be playing.
///
/// A free function over the asset rather than a method on the controller, and
/// that is the whole point of it. [`AnimPlayer::joint_globals`] answers about
/// the pose on screen: a caller using it to decide something is asking the
/// animator what is true, and gets the rest pose when a clip fails to load.
/// This one is a pure function of authored data - a clip and a time in it - so a
/// simulation that already owns which move is out and how far through it can ask
/// where the weapon is without inverting the layers.
///
/// It is whole-skeleton because there is no cheaper shape. The single-joint form
/// this replaces claimed there was: "only the chain from the root to `joint` is
/// resolved, so the cost is the depth of that chain and not the size of the
/// skeleton". That was never true of it. `sample_locals` walks every channel of
/// the clip and builds an n-element pose BEFORE anything is resolved, so the
/// skeleton's size was paid in full whichever joint was asked about; the
/// chain-only resolve saved a fraction of the smaller half, and AUDIT 17's cost
/// model was built on the sentence rather than on the code. Returning the whole
/// answer at once is what actually removes the repetition.
///
/// `None` when the model has no skeleton. A clip index that names nothing is
/// NOT this function's business - it is refused by the caller that owns the
/// handle, before the index gets here - because a `Model` alone cannot say
/// whether a bare `usize` came from a validated name or from a typo.
pub fn clip_joint_globals(model: &Model, clip: usize, time: f32) -> Option<Vec<Mat4>> {
    let skel = model.skeleton.as_ref()?;
    let (t, r, s) = sample_locals(skel, model.clips.get(clip), time);
    Some(skel.globals(&t, &r, &s))
}

/// One joint of [`clip_joint_globals`]. `None` for a joint this rig does not
/// have.
///
/// A view of the whole answer rather than a cheaper path to part of it: see the
/// cost note above. A caller wanting several joints of one clip at one instant
/// must use the plural form, or it pays a full pose per question.
pub fn clip_joint_global(model: &Model, clip: usize, time: f32, joint: usize) -> Option<Mat4> {
    let skel = model.skeleton.as_ref()?;
    if joint >= skel.joints.len() {
        return None;
    }
    clip_joint_globals(model, clip, time)?.get(joint).copied()
}

/// Turn per-joint local TRS into skinning matrices (`global * inverse_bind`). Joints whose bit is
/// set in `hidden` are COLLAPSED: their matrix maps every bound vertex to the joint's own world
/// position, so geometry exclusive to them shrinks to a point AT THE BONE (a nearby spot in the
/// body), and seam vertices shared with a visible joint only pull a little toward that bone -
/// instead of streaking to the far model origin. Used for first-person arms (hide torso/head/legs).
fn locals_to_skin(
    skel: &Skeleton,
    t: &[Vec3],
    r: &[Quat],
    s: &[Vec3],
    hidden: &JointMask,
) -> Vec<Mat4> {
    let global = skel.globals(t, r, s);
    global
        .into_iter()
        .enumerate()
        .map(|(i, g)| {
            if hidden.contains(i) {
                // Collapse to the bone position: zero linear part, translation = bone world pos.
                Mat4::from_cols(Vec4::ZERO, Vec4::ZERO, Vec4::ZERO, g.w_axis)
            } else {
                g * skel.joints[i].inverse_bind
            }
        })
        .collect()
}

/// Pose `skel` from `clip` at `time` and return per-joint skinning matrices.
pub fn skin_matrices(skel: &Skeleton, clip: Option<&crate::model::Clip>, time: f32) -> Vec<Mat4> {
    let (t, r, s) = sample_locals(skel, clip, time);
    locals_to_skin(skel, &t, &r, &s, &JointMask::new())
}

/// Blend two clips' poses by weight `w` (0 = clip a, 1 = clip b) and return the
/// skinning matrices. Blends in local TRS space (correct), not matrix space.
/// Blend two clips' poses into per-joint local TRS by weight `w` (0 = a, 1 = b).
fn blended_locals(
    skel: &Skeleton,
    a: Option<&crate::model::Clip>,
    ta: f32,
    b: Option<&crate::model::Clip>,
    tb: f32,
    w: f32,
) -> (Vec<Vec3>, Vec<Quat>, Vec<Vec3>) {
    let (at, ar, asc) = sample_locals(skel, a, ta);
    let (bt, br, bsc) = sample_locals(skel, b, tb);
    let w = w.clamp(0.0, 1.0);
    let n = skel.joints.len();
    let t: Vec<Vec3> = (0..n).map(|i| at[i].lerp(bt[i], w)).collect();
    let r: Vec<Quat> = (0..n).map(|i| ar[i].slerp(br[i], w)).collect();
    let s: Vec<Vec3> = (0..n).map(|i| asc[i].lerp(bsc[i], w)).collect();
    (t, r, s)
}

/// Blend two clips' poses by weight `w` (0 = clip a, 1 = clip b) and return the skinning
/// matrices. Blends in local TRS space (correct), not matrix space.
pub fn skin_matrices_blended(
    skel: &Skeleton,
    a: Option<&crate::model::Clip>,
    ta: f32,
    b: Option<&crate::model::Clip>,
    tb: f32,
    w: f32,
) -> Vec<Mat4> {
    let (t, r, s) = blended_locals(skel, a, ta, b, tb, w);
    locals_to_skin(skel, &t, &r, &s, &JointMask::new())
}

/// Mask of joints that are `root` or descend from it (the upper-body overlay set).
fn upper_mask(skel: &Skeleton, root: usize) -> Vec<bool> {
    let n = skel.joints.len();
    let mut mask = vec![false; n];
    for (i, slot) in mask.iter_mut().enumerate() {
        let mut j = i;
        loop {
            if j == root {
                *slot = true;
                break;
            }
            match skel.joints[j].parent {
                Some(p) if p != j => j = p,
                _ => break,
            }
        }
    }
    mask
}

// Clip sampling and key interpolation live in `aurora-asset`, beside the clip
// format itself: see `Skeleton::sample`. Keeping a second copy here is how a
// renderer and an importer quietly start disagreeing about what a clip means.

#[cfg(test)]
mod play_is_idempotent {
    use super::*;
    use crate::model::{Joint, Model};

    /// Two looping clips of a second each, which is all a fade-source test needs:
    /// `blend` only reads durations through `reclocked`, and nothing here swaps
    /// a pair.
    // A rig whose HAND actually moves, and two clips that move it differently.
    //
    // `two_clip_model` cannot pin anything about sampling: it has one joint and
    // no channels, so every clip at every time answers the same identity, and a
    // sampler that ignored its arguments entirely would pass.
    fn swinging_model() -> Model {
        use crate::model::{Channel, Interp, Path};
        let hand_track = |x_at_end: f32| Channel {
            joint: 1,
            path: Path::Translation,
            interp: Interp::Linear,
            times: vec![0.0, 1.0],
            values: vec![0.0, 0.0, 0.0, x_at_end, 0.0, 0.0],
        };
        Model {
            primitives: Vec::new(),
            skeleton: Some(Skeleton {
                joints: vec![
                    Joint {
                        parent: None,
                        inverse_bind: Mat4::IDENTITY,
                        t: Vec3::ZERO,
                        r: Quat::IDENTITY,
                        s: Vec3::ONE,
                        name: "Root".into(),
                    },
                    Joint {
                        parent: Some(0),
                        inverse_bind: Mat4::IDENTITY,
                        t: Vec3::ZERO,
                        r: Quat::IDENTITY,
                        s: Vec3::ONE,
                        name: "Hand".into(),
                    },
                ],
            }),
            clips: vec![
                crate::model::Clip {
                    name: "swing".into(),
                    duration: 1.0,
                    channels: vec![hand_track(4.0)],
                    root: None,
                },
                crate::model::Clip {
                    name: "other".into(),
                    duration: 1.0,
                    channels: vec![hand_track(0.0 - 9.0)],
                    root: None,
                },
            ],
        }
    }

    // Where the blade is on a frame of a swing is a question about the CLIP, and
    // this is what makes that true rather than merely stated: the controller is
    // playing something else entirely, and the answer does not move.
    //
    // Without it, a hitbox on the weapon would be reading the pose on screen -
    // the layer inversion this project deletes on sight - and would quietly
    // answer about the rest pose for any body whose clip failed to load.
    #[test]
    fn a_clip_joint_is_read_from_the_clip_and_not_from_what_is_playing() {
        let m = swinging_model();
        let hand = 1;
        let at = |clip: usize, t: f32| {
            clip_joint_global(&m, clip, t, hand)
                .expect("the rig has that joint")
                .w_axis
                .x
        };

        // The swing moves the hand out to 4 over its length.
        assert!((at(0, 0.0) - 0.0).abs() < 1e-5);
        assert!((at(0, 0.5) - 2.0).abs() < 1e-5);
        assert!((at(0, 1.0) - 4.0).abs() < 1e-5);
        // And the other clip takes it the other way, at the same times.
        assert!((at(1, 1.0) + 9.0).abs() < 1e-5);

        // Now put the controller on the OTHER clip and run it to the end. What
        // is on screen is the hand at -9.
        let mut p = AnimPlayer::default();
        p.play(1, false, 1.0, 0.0);
        p.advance(&m, 2.0);
        let on_screen = p
            .joint_global(&m, hand)
            .expect("the rig has that joint")
            .w_axis
            .x;
        assert!((on_screen + 9.0).abs() < 1e-4, "on screen: {on_screen}");
        // The clip query is unmoved by any of that.
        assert!((at(0, 1.0) - 4.0).abs() < 1e-5);
    }

    // A blend space's DIRECTION axis has to move the pose continuously, which is
    // the whole reason it exists: quantised locomotion showed a pure forward
    // stride or a pure sideways one and never the mix, and a crossfade between
    // them smooths the join between two poses that are both wrong.
    //
    // Asserted on the POSE, not on the weight that produces it - the weight
    // being stored is what was already true of the old two-clip blend.
    #[test]
    fn the_direction_axis_moves_the_pose_continuously() {
        let m = swinging_model();
        let hand = 1;
        let at = |dir: f32| {
            let mut p = AnimPlayer::default();
            // Both tiers the same pair, so `weight` cannot influence the answer
            // and what is measured is the direction axis alone.
            p.blend_space(&m, 0, 1, 0, 1, dir, 0.0, 1.0, 0.0, true);
            // Half a cycle, not a whole one: these clips are a second long and
            // loop, so advancing exactly their duration wraps them back to the
            // pose they started in and measures nothing.
            p.advance(&m, 0.5);
            p.joint_global(&m, hand)
                .expect("the rig has that joint")
                .w_axis
                .x
        };
        // Clip 0 takes the hand to +4 over its length and clip 1 to -9, so at
        // half a cycle they stand at +2 and -4.5.
        let ends = at(0.0);
        let other = at(1.0);
        assert!((ends - 2.0).abs() < 1e-4, "pure first: {ends}");
        assert!((other + 4.5).abs() < 1e-4, "pure second: {other}");
        // And halfway is halfway, rather than one or the other.
        let mid = at(0.5);
        assert!((mid + 1.25).abs() < 1e-4, "half and half: {mid}");
        // Monotone across the sweep, with no step: this is what "lerp between
        // them" asks for and what six thresholded clips cannot do.
        let mut last = at(0.0);
        for i in 1..=20 {
            let now = at(i as f32 / 20.0);
            let step = (now - last).abs();
            assert!(step < 1.0, "a jump of {step} at {i}/20");
            assert!(now < last, "not monotone at {i}/20: {last} -> {now}");
            last = now;
        }
    }

    // And the plain two-clip blend is the same mechanism with the axis collapsed,
    // so there is one blend and not two that can drift apart.
    #[test]
    fn a_two_clip_blend_is_a_blend_space_with_no_direction() {
        let m = swinging_model();
        let mut a = AnimPlayer::default();
        a.blend(&m, 0, 1, 0.25, 1.0, 0.0, true);
        a.advance(&m, 1.0);
        let mut b = AnimPlayer::default();
        b.blend_space(&m, 0, 0, 1, 1, 0.0, 0.25, 1.0, 0.0, true);
        b.advance(&m, 1.0);
        let pa = a.joint_global(&m, 1).unwrap().w_axis.x;
        let pb = b.joint_global(&m, 1).unwrap().w_axis.x;
        assert!((pa - pb).abs() < 1e-6, "{pa} vs {pb}");
    }

    // A missing clip must be TELLABLE from a joint that really is at the origin.
    #[test]
    fn a_clip_that_is_not_there_is_not_a_pose_at_the_origin() {
        let m = swinging_model();
        assert!(clip_joint_global(&m, 0, 0.0, 1).is_some());
        assert!(clip_joint_global(&m, 0, 0.0, 99).is_none());
    }

    fn two_clip_model() -> Model {
        Model {
            primitives: Vec::new(),
            skeleton: Some(Skeleton {
                joints: vec![Joint {
                    parent: None,
                    inverse_bind: Mat4::IDENTITY,
                    t: Vec3::ZERO,
                    r: Quat::IDENTITY,
                    s: Vec3::ONE,
                    name: "Root".into(),
                }],
            }),
            clips: (0..3)
                .map(|i| crate::model::Clip {
                    name: format!("clip{i}"),
                    duration: 1.0,
                    channels: Vec::new(),
                    root: None,
                })
                .collect(),
        }
    }

    // The bug this pins: `play` restarted unconditionally, so a frame loop that
    // said "the character is idle" every frame re-seeded the clock every frame.
    // The character stood frozen on frame 0, jittering, and no crossfade ever
    // finished. Every symptom of a broken animation layer from one line.
    #[test]
    fn replaying_the_current_clip_does_not_rewind_it() {
        let mut p = AnimPlayer::default();
        p.play(3, true, 1.0, 0.0);
        p.time = 0.4;
        p.play(3, true, 1.0, 0.0);
        assert_eq!(
            p.time, 0.4,
            "a frame loop restating its state must not rewind"
        );
    }

    #[test]
    fn a_live_speed_change_still_takes_effect() {
        let mut p = AnimPlayer::default();
        p.play(3, true, 1.0, 0.0);
        p.time = 0.4;
        p.play(3, true, 2.0, 0.0);
        assert_eq!(
            p.speed, 2.0,
            "a windup stretched to its frame data must retune"
        );
        assert_eq!(p.time, 0.4);
    }

    #[test]
    fn a_different_clip_does_start_from_the_top() {
        let mut p = AnimPlayer::default();
        p.play(3, true, 1.0, 0.0);
        p.time = 0.4;
        p.play(5, true, 1.0, 0.0);
        assert_eq!(p.clip, 5);
        assert_eq!(p.time, 0.0);
    }

    // Changing looping is a different state, not the same one: a one-shot death
    // and a looping idle on one clip must not be confused.
    #[test]
    fn changing_looping_restarts() {
        let mut p = AnimPlayer::default();
        p.play(3, true, 1.0, 0.0);
        p.time = 0.4;
        p.play(3, false, 1.0, 0.0);
        assert_eq!(p.time, 0.0);
    }

    // A blended PAIR of one-shots ends, rather than looping forever.
    //
    // `blend` was built for locomotion and forced both halves to loop, which is
    // right for idle/walk/run and wrong for the thing that wanted it next: a
    // dodge roll pointed between two of its four directional clips. Forced to
    // loop, the roll wrapped back to its first frame and rolled again for as
    // long as the state was held.
    //
    // Whether a pair loops is a property of the clips, so the caller states it.
    #[test]
    fn a_blended_pair_of_one_shots_does_not_loop() {
        let m = two_clip_model();
        let mut p = AnimPlayer::default();
        p.blend(&m, 0, 1, 0.5, 1.0, 0.0, false);
        assert!(!p.looping, "a pair asked for as one-shots must not loop");

        // Past the end of both - the clips are a second each.
        for _ in 0..90 {
            p.advance(&m, 1.0 / 60.0);
        }
        assert!(
            p.time >= 1.0 - 1e-3,
            "a one-shot pair clamps at its end; it wrapped to {}",
            p.time
        );
        assert!(
            p.btime2 >= 1.0 - 1e-3,
            "the SECOND half wrapped to {} - it was advanced with a hard-coded loop flag rather than the pair's own",
            p.btime2
        );

        // And locomotion still loops, which is the case that made it hard-coded.
        let mut q = AnimPlayer::default();
        q.blend(&m, 0, 1, 0.5, 1.0, 0.0, true);
        for _ in 0..90 {
            q.advance(&m, 1.0 / 60.0);
        }
        assert!(
            q.time < 1.0,
            "a looping pair wraps; it clamped at {}",
            q.time
        );
    }

    // Leaving a sustained blend fades out of the half that is actually SHOWING.
    //
    // A sprint is `blend(walk, run, weight ~1)`, where `clip` is the walk and
    // `bclip2` is the run. Swinging out of a sprint used to capture `clip` as
    // the fade source, so the transition crossfaded from a walk pose the body
    // had not been in for as long as the player had been sprinting - it snapped
    // to the walk, then faded from there.
    #[test]
    fn leaving_a_blend_fades_from_the_half_on_screen() {
        let m = two_clip_model();
        let mut p = AnimPlayer::default();

        // Sprinting: the run half dominates.
        p.blend(&m, 0, 1, 1.0, 1.0, 0.0, true);
        p.btime2 = 0.3;
        p.time = 0.7;
        p.restart(2, false, 1.0, 0.1);
        assert_eq!(
            p.prev_clip, 1,
            "the fade source must be the RUN - the half at weight 1 - not the walk"
        );
        assert_eq!(p.prev_time, 0.3, "and at the run's own phase");

        // Walking: the first half dominates, and that one was always right.
        let mut q = AnimPlayer::default();
        q.blend(&m, 0, 1, 0.0, 1.0, 0.0, true);
        q.time = 0.5;
        q.btime2 = 0.2;
        q.restart(2, false, 1.0, 0.1);
        assert_eq!(q.prev_clip, 0);
        assert_eq!(q.prev_time, 0.5);
    }

    // And the deliberate replay still works - the combo case.
    #[test]
    fn restart_replays_the_same_clip_from_the_top() {
        let mut p = AnimPlayer::default();
        p.play(3, false, 1.0, 0.0);
        p.time = 0.4;
        p.restart(3, false, 1.0, 0.0);
        assert_eq!(
            p.time, 0.0,
            "the second swing of a combo must actually replay"
        );
    }
}

#[cfg(test)]
mod root_motion {
    use super::*;
    use crate::model::{Interp, Joint, Model, RootMotion};

    /// A model with one clip per entry: `(duration, travel over the clip)`.
    /// `None` is a clip authored in place, like every locomotion loop.
    fn model(clips: &[(f32, Option<Vec3>)]) -> Model {
        Model {
            primitives: Vec::new(),
            skeleton: Some(Skeleton {
                joints: vec![Joint {
                    parent: None,
                    inverse_bind: Mat4::IDENTITY,
                    t: Vec3::ZERO,
                    r: Quat::IDENTITY,
                    s: Vec3::ONE,
                    name: "Root".into(),
                }],
            }),
            clips: clips
                .iter()
                .enumerate()
                .map(|(i, (duration, travel))| crate::model::Clip {
                    name: format!("clip{i}"),
                    duration: *duration,
                    channels: Vec::new(),
                    // A straight line from the origin over the clip's length, so
                    // the travel expected of any interval is exactly its share.
                    root: travel.map(|v| RootMotion {
                        interp: Interp::Linear,
                        times: vec![0.0, *duration],
                        values: vec![0.0, 0.0, 0.0, v.x, v.y, v.z],
                    }),
                })
                .collect(),
        }
    }

    fn close(a: Vec3, b: Vec3) -> bool {
        (a - b).length() < 1e-4
    }

    #[test]
    fn nothing_has_moved_before_the_first_update() {
        let mut p = AnimPlayer::default();
        assert_eq!(p.root_delta(), Vec3::ZERO, "a fresh player has not moved");
        // Nor does asking for a travelling clip move anything on its own: the
        // delta is what an UPDATE covered, so it stays zero until one happens.
        p.play(0, false, 1.0, 0.0);
        assert_eq!(
            p.root_delta(),
            Vec3::ZERO,
            "playing a clip is not advancing it"
        );
    }

    // The number the game acts on: over a known slice of the clip, the delta is
    // the ground the animator laid down over that slice. Not a fraction of it,
    // not a speed guessed to match.
    #[test]
    fn the_delta_is_the_ground_the_clip_covers() {
        let m = model(&[(2.0, Some(Vec3::new(0.0, 0.0, 3.0)))]);
        let mut p = AnimPlayer::default();
        p.play(0, false, 1.0, 0.0);
        p.advance(&m, 0.5);
        assert!(
            close(p.root_delta(), Vec3::new(0.0, 0.0, 0.75)),
            "a quarter of a 3 m clip is 0.75 m, got {:?}",
            p.root_delta()
        );
        p.advance(&m, 1.5);
        assert!(
            close(p.root_delta(), Vec3::new(0.0, 0.0, 2.25)),
            "the rest of it is 2.25 m, got {:?}",
            p.root_delta()
        );
    }

    // The whole clip, integrated one frame at a time, is the whole distance -
    // and a clip played at double speed covers it in half the time.
    #[test]
    fn the_steps_sum_to_the_authored_distance() {
        let m = model(&[(1.0, Some(Vec3::new(1.0, 0.0, 4.0)))]);
        for speed in [0.5, 1.0, 2.0] {
            let mut p = AnimPlayer::default();
            p.play(0, false, speed, 0.0);
            let mut total = Vec3::ZERO;
            for _ in 0..200 {
                p.advance(&m, 1.0 / 60.0);
                total += p.root_delta();
            }
            assert!(
                close(total, Vec3::new(1.0, 0.0, 4.0)),
                "at speed {speed} the clip should still cover its 4 m, got {total:?}"
            );
        }
    }

    // A DELTA, not a total. It is added to a position the caller owns, so a
    // running total would double every distance from the second frame on.
    #[test]
    fn each_update_reports_only_its_own_step() {
        let m = model(&[(4.0, Some(Vec3::new(0.0, 0.0, 4.0)))]);
        let mut p = AnimPlayer::default();
        p.play(0, false, 1.0, 0.0);
        for step in 1..=3 {
            p.advance(&m, 1.0);
            assert!(
                close(p.root_delta(), Vec3::new(0.0, 0.0, 1.0)),
                "step {step} covered one metre, got {:?}",
                p.root_delta()
            );
        }
    }

    // An update that moves nothing reports nothing, rather than repeating the
    // last step for ever.
    #[test]
    fn a_clip_that_has_played_out_stops_reporting_travel() {
        let m = model(&[(1.0, Some(Vec3::new(0.0, 0.0, 1.0)))]);
        let mut p = AnimPlayer::default();
        p.play(0, false, 1.0, 0.0);
        p.advance(&m, 1.0);
        p.advance(&m, 1.0);
        assert_eq!(
            p.root_delta(),
            Vec3::ZERO,
            "a finished one-shot travels no further"
        );
    }

    // The reader `Scene::anim_speed` hands to game code, pinned against what the
    // playback actually DOES rather than against the number that was passed in.
    //
    // A game that retimes an attack clip to meet a tick budget can only check the
    // result honestly if it can ask the renderer; if `base_speed` reported a
    // constant, or reported the rate asked for while the clock ran at another,
    // every such check would hold anyway. So this asserts the three agree: the
    // rate reported, the clock advanced, and the ground covered.
    #[test]
    fn the_reported_rate_is_the_rate_the_clip_is_actually_played_at() {
        let m = model(&[(1.0, Some(Vec3::new(0.0, 0.0, 4.0)))]);
        let mut slow = AnimPlayer::default();
        let mut fast = AnimPlayer::default();
        slow.play(0, true, 1.0, 0.0);
        fast.play(0, true, 1.25, 0.0);

        assert_eq!(
            slow.base_speed(),
            1.0,
            "a clip played as authored reports 1.0"
        );
        assert_eq!(
            fast.base_speed(),
            1.25,
            "a retimed clip reports the rate it was retimed to"
        );

        slow.advance(&m, 0.4);
        fast.advance(&m, 0.4);
        assert!(
            (fast.time - slow.time * 1.25).abs() < 1e-5,
            "the clock has to run at the rate that was reported: {} vs {}",
            fast.time,
            slow.time
        );
        assert!(
            close(fast.root_delta(), slow.root_delta() * 1.25),
            "and the ground covered with it: {:?} vs {:?}",
            fast.root_delta(),
            slow.root_delta()
        );
    }

    // The documented exception, and the reason this is `base_speed` rather than
    // the `speed` field: in a sustained blend the base clip keeps its authored
    // cadence and `speed` warps the SECOND half only. A reader returning the raw
    // field would tell a walking character's base layer it was running at the
    // run clip's rate.
    #[test]
    fn a_sustained_blend_reports_the_base_clips_own_cadence() {
        let m = model(&[(1.0, None), (1.0, None)]);
        let mut p = AnimPlayer::default();
        p.blend(&m, 0, 1, 0.5, 1.7, 0.0, true);
        assert_eq!(
            p.speed, 1.7,
            "the field still holds the warp applied to the second half"
        );
        assert_eq!(
            p.base_speed(),
            1.0,
            "but the base clip runs at the cadence it was authored at"
        );
        let before = p.time;
        p.advance(&m, 0.25);
        assert!(
            (p.time - (before + 0.25)).abs() < 1e-5,
            "so its clock advances in real time, not warped"
        );
    }

    #[test]
    fn a_clip_authored_in_place_never_moves_the_character() {
        let m = model(&[(1.0, None)]);
        let mut p = AnimPlayer::default();
        p.play(0, true, 1.0, 0.0);
        for _ in 0..120 {
            p.advance(&m, 1.0 / 60.0);
            assert_eq!(
                p.root_delta(),
                Vec3::ZERO,
                "a walk cycle's ground speed is the game's"
            );
        }
    }

    // The bug a naive difference of two times would produce: at the wrap the
    // clock jumps back to zero, and the character would be yanked a whole clip's
    // travel BACKWARDS in a single frame.
    #[test]
    fn a_loop_carries_travel_forward_across_the_wrap() {
        let m = model(&[(1.0, Some(Vec3::new(0.0, 0.0, 2.0)))]);
        let mut p = AnimPlayer::default();
        p.play(0, true, 1.0, 0.0);
        p.advance(&m, 0.75);
        p.advance(&m, 0.5); // 0.75 -> 1.25, wrapping to 0.25
        assert!(
            close(p.root_delta(), Vec3::new(0.0, 0.0, 1.0)),
            "half a lap is a metre forward however the clock wrapped, got {:?}",
            p.root_delta()
        );
        // Several laps in one step count every one of them.
        let mut q = AnimPlayer::default();
        q.play(0, true, 1.0, 0.0);
        q.advance(&m, 2.5);
        assert!(
            close(q.root_delta(), Vec3::new(0.0, 0.0, 5.0)),
            "two and a half laps of a 2 m loop is 5 m, got {:?}",
            q.root_delta()
        );
    }

    // Played backwards, the character backs up: the same wrap arithmetic with
    // the sign the clock actually took.
    #[test]
    fn a_clip_played_backwards_travels_backwards() {
        let m = model(&[(1.0, Some(Vec3::new(0.0, 0.0, 2.0)))]);
        let mut p = AnimPlayer::default();
        p.play(0, true, -1.0, 0.0);
        p.advance(&m, 0.25); // 0.0 -> -0.25, wrapping to 0.75
        assert!(
            close(p.root_delta(), Vec3::new(0.0, 0.0, -0.5)),
            "a quarter lap backwards is half a metre back, got {:?}",
            p.root_delta()
        );
    }

    // A crossfade weights the travel the way it weights the pose. Measuring the
    // blended root POSITION instead would read the gap between two clips' root
    // tracks as one frame of movement, and fling the character across the room.
    #[test]
    fn a_crossfade_weights_travel_like_it_weights_the_pose() {
        let m = model(&[
            (1.0, Some(Vec3::new(0.0, 0.0, 10.0))),
            (1.0, Some(Vec3::new(0.0, 0.0, 0.0))),
        ]);
        let mut p = AnimPlayer::default();
        p.play(0, true, 1.0, 0.0);
        p.advance(&m, 0.5); // stands half a lap along clip 0's track
        p.play(1, true, 1.0, 1.0); // fade to a clip whose track sits at the origin
        p.advance(&m, 0.5);
        // The authored answer, not a band: the outgoing loop covers its second half-lap (5 m)
        // and the fade is half done, so half of it lands. A band wide enough to be safe is
        // wide enough to pass with the travel fabricated, which is exactly what happened.
        assert!(
            close(p.root_delta(), Vec3::new(0.0, 0.0, 2.5)),
            "half of the outgoing loop's 5 m half-lap is 2.5 m, got {:?}",
            p.root_delta()
        );
    }

    // A one-shot that has PLAYED OUT is standing still, and standing still is worth no ground -
    // during its fade least of all.
    //
    // The bug: the crossfade advanced the outgoing clip with `looping` hard-coded true, because
    // the player recorded the incoming clip's flag and nothing else. A finished one-shot sits at
    // `time == duration`, and the looping arm normalises that to 0.0, so a played-out roll spent
    // the whole fade re-covering its own opening ground - weighted in, compounding once per
    // action. Before root motion this only mis-posed a fading mesh; it moves the character now.
    #[test]
    fn a_played_out_one_shot_pays_no_travel_while_it_fades() {
        let m = model(&[(0.8, Some(Vec3::new(0.0, 0.0, 3.0))), (1.0, None)]);
        let mut p = AnimPlayer::default();
        p.play(0, false, 1.0, 0.0);
        let mut total = Vec3::ZERO;
        for _ in 0..60 {
            p.advance(&m, 1.0 / 60.0);
            total += p.root_delta();
        }
        assert!(
            close(total, Vec3::new(0.0, 0.0, 3.0)),
            "the roll arrives: {total:?}"
        );

        // Now fade it into a clip authored in place. Every frame of that fade must be zero -
        // exactly zero, because the idle covers no ground and the roll has none left to give.
        p.play(1, true, 1.0, 0.2);
        for frame in 0..24 {
            p.advance(&m, 1.0 / 60.0);
            total += p.root_delta();
            assert_eq!(
                p.root_delta(),
                Vec3::ZERO,
                "frame {frame} of the fade out of a finished roll fabricated travel"
            );
            // The same fact the POSE is sampled from: the outgoing clip holds its last frame
            // instead of restarting at frame 0 halfway through the blend.
            assert_eq!(p.prev_time, 0.8, "the fading clip must hold its end");
        }
        assert!(
            close(total, Vec3::new(0.0, 0.0, 3.0)),
            "one roll is one roll's distance however it was faded out, got {total:?}"
        );
    }

    // The rest of the same defect, which travel alone cannot see. A crossfade source is a whole
    // playback state, and two of its four facts show only in where the fading MESH stands: the
    // outgoing clip runs at ITS OWN speed rather than the incoming clip's, and the overlay layer
    // has the identical crossfade with the identical hole in it.
    #[test]
    fn the_crossfade_source_keeps_its_own_speed_and_loop_flag() {
        let m = model(&[(1.0, None), (1.0, None)]);
        let mut p = AnimPlayer::default();
        p.play(0, true, 2.0, 0.0);
        p.advance(&m, 0.1); // 0.2 s in, because it is running at double speed
        assert!((p.time - 0.2).abs() < 1e-6, "got {}", p.time);
        p.play(1, true, 0.5, 1.0); // fade into a clip playing at half speed
        p.advance(&m, 0.1);
        assert!(
            (p.prev_time - 0.4).abs() < 1e-6,
            "the outgoing clip must keep its own 2x while it fades, got {}",
            p.prev_time
        );

        // The overlay: a played-out one-shot (a swing) crossfading back to a looping aim must
        // hold its last frame, not snap back to frame 0 halfway through the blend.
        let mut q = AnimPlayer::default();
        q.play(0, true, 1.0, 0.0);
        q.play_upper(1, false, 1.0, 0.0, 0);
        q.advance(&m, 1.5);
        assert_eq!(q.utime, 1.0, "the overlay one-shot has played out");
        q.play_upper(0, true, 1.0, 0.2, 0);
        q.advance(&m, 1.0 / 60.0);
        assert_eq!(
            q.uprev_time, 1.0,
            "the fading overlay must hold its end, not restart at frame 0"
        );
    }

    // The other half of that: an INTERRUPTED one-shot has ground left, and must still pay it,
    // weighted by the fade. "Outgoing clips contribute nothing" would be a different bug.
    #[test]
    fn an_interrupted_one_shot_still_pays_its_remaining_travel() {
        let m = model(&[(1.0, Some(Vec3::new(0.0, 0.0, 4.0))), (1.0, None)]);
        let mut p = AnimPlayer::default();
        p.play(0, false, 1.0, 0.0);
        p.advance(&m, 0.25); // a quarter in, 1 m covered
        p.play(1, true, 1.0, 1.0); // cancelled into an in-place clip over a 1 s fade
        p.advance(&m, 0.5);
        // The roll covers 0.25 -> 0.75 of its track (2 m) and the fade is half done: 1 m.
        assert!(
            close(p.root_delta(), Vec3::new(0.0, 0.0, 1.0)),
            "half of the cancelled roll's remaining 2 m step is 1 m, got {:?}",
            p.root_delta()
        );
    }

    // One long dt must not teleport the character. `dt` belongs to the caller - a stalled frame,
    // a script fast-forwarding a clip - so the lap count is unbounded input, and a looping clip
    // multiplies it by a whole stride.
    #[test]
    fn a_hitch_cannot_pay_out_more_than_a_few_whole_passes() {
        let m = model(&[(1.0, Some(Vec3::new(0.0, 0.0, 2.0)))]);
        let mut p = AnimPlayer::default();
        p.play(0, true, 1.0, 0.0);
        p.advance(&m, 100.0); // a hundred laps of a 2 m loop
        assert!(
            close(
                p.root_delta(),
                Vec3::new(0.0, 0.0, 2.0 * MAX_PASSES_PER_UPDATE)
            ),
            "a hitch pays at most {MAX_PASSES_PER_UPDATE} passes, got {:?}",
            p.root_delta()
        );
        // The CLOCK is untouched by the bound: the animation is where the time says it is,
        // only the distance is capped.
        assert_eq!(p.time, 0.0, "a hundred whole laps land back at the start");
        // And backwards, for the same reason and with the sign it took.
        let mut q = AnimPlayer::default();
        q.play(0, true, -1.0, 0.0);
        q.advance(&m, 100.0);
        assert!(
            close(
                q.root_delta(),
                Vec3::new(0.0, 0.0, -2.0 * MAX_PASSES_PER_UPDATE)
            ),
            "backwards too, got {:?}",
            q.root_delta()
        );
    }

    // The same for a sustained idle<->run blend: at weight 1 the character
    // covers the running clip's ground, at 0 it covers none.
    #[test]
    fn a_sustained_blend_weights_travel_by_its_own_weight() {
        let m = model(&[(1.0, None), (1.0, Some(Vec3::new(0.0, 0.0, 4.0)))]);
        let step = 0.25;
        for (weight, want) in [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)] {
            let mut p = AnimPlayer::default();
            p.blend(&m, 0, 1, weight, 1.0, 0.0, true);
            p.advance(&m, step);
            assert!(
                close(p.root_delta(), Vec3::new(0.0, 0.0, 4.0 * step * want)),
                "at weight {weight} the step should be {} m, got {:?}",
                4.0 * step * want,
                p.root_delta()
            );
        }
    }

    // --- changing the PAIR of a sustained blend --------------------------
    //
    // Locomotion is driven as idle<->walk below half pace and walk<->run above
    // it, from clips named per direction. So the pair changes constantly in
    // play: every time the pace crosses the threshold, and every time the
    // character turns. Each of the four tests below is a failure that shipped.

    // A clip that survives a pair change keeps its own clock, whichever slot it
    // lands in. Crossing the pace threshold moves the walk from the second slot
    // to the first, and at that instant the blend is 100% walk on both sides -
    // so anything but an untouched clock is a visible hitch at exactly the pace
    // a player spends most of their time at.
    #[test]
    fn a_clip_carried_across_a_pair_change_keeps_its_clock() {
        // idle 4 s, walk 1 s, run 0.8 s - three different lengths, as authored
        // clips are.
        let m = model(&[(4.0, None), (1.0, None), (0.8, None)]);
        let mut p = AnimPlayer::default();
        p.blend(&m, 0, 1, 1.0, 1.0, 0.0, true);
        p.advance(&m, 0.3);
        let walk_was = p.btime2;
        assert!(walk_was > 0.0, "the walk clock has to have moved at all");
        p.blend(&m, 1, 2, 0.0, 1.0, 0.15, true);
        assert_eq!(
            p.time, walk_was,
            "the walk moved slots, not phase - it must not restart or wrap"
        );
    }

    // And the clock may never go BACKWARDS across the change. This is the exact
    // shipped bug: the stale seconds of a 4 s idle were handed to a 1 s walk,
    // and `advance_time` wrapped them - so the animation clock rewound with no
    // state change, which in a still frame is indistinguishable from a clip
    // playing normally.
    #[test]
    fn a_pair_change_to_a_shorter_clip_does_not_rewind_the_clock() {
        let m = model(&[(4.0, None), (1.0, None), (0.8, None)]);
        let mut p = AnimPlayer::default();
        p.blend(&m, 0, 1, 0.0, 1.0, 0.0, true);
        p.advance(&m, 3.0); // 3 s into a 4 s idle: 75% through
        p.blend(&m, 2, 1, 0.0, 1.0, 0.15, true);
        // 75% of the 0.8 s clip, not 3.0 wrapped into it.
        assert!(
            (p.time - 0.6).abs() < 1e-5,
            "phase, not seconds: 75% of 0.8 s is 0.6, got {}",
            p.time
        );
        assert!(
            p.time < 0.8,
            "and it is inside the new clip, so the next advance cannot wrap it"
        );
    }

    // A pair change is a transition and crossfades like one. Without this the
    // pose jumps between two clips in a single frame - a strafe becoming a
    // forward stride with no join, which is what "no crossfade between walk
    // directions" looked like.
    #[test]
    fn a_pair_change_crossfades_out_of_the_composed_pose() {
        let m = model(&[(1.0, None), (1.0, None), (1.0, None)]);
        let mut p = AnimPlayer::default();
        p.blend(&m, 0, 1, 0.8, 1.0, 0.0, true);
        p.advance(&m, 0.2);
        assert_eq!(p.blend, 1.0, "settled before the change");
        p.blend(&m, 2, 1, 0.8, 1.0, 0.2, true);
        assert_eq!(p.blend, 0.0, "the change starts a fade");
        // From the DOMINANT half of the outgoing blend. At weight 0.8 that is
        // the second clip, and taking the first would fade out of a pose the
        // character was not in.
        assert_eq!(p.prev_clip, 1, "faded out of what was actually on screen");
        p.advance(&m, 0.1);
        assert!(
            p.blend > 0.0 && p.blend < 1.0,
            "and it is still mid-fade half way through, got {}",
            p.blend
        );
    }

    // Restating the SAME pair is free. A frame loop says what the character is
    // doing every frame, so a blend that treated each restatement as a change
    // would fade from itself forever and never advance - the same class of bug
    // `play` was made idempotent to kill.
    #[test]
    fn restating_the_same_pair_disturbs_nothing() {
        let m = model(&[(4.0, None), (1.0, None), (1.0, None)]);
        let mut p = AnimPlayer::default();
        // A real first state, so the pair change below has something to fade
        // OUT of. A body's first state does not fade in - see
        // `a_bodys_first_state_does_not_fade_in_from_its_bind_pose` - so
        // entering straight into the pair under test would leave nothing
        // running for the restatements to disturb.
        p.play(2, true, 1.0, 0.0);
        p.blend(&m, 0, 1, 0.3, 1.0, 0.2, true);
        assert_eq!(p.blend, 0.0, "the pair change starts a fade");
        // Restated every frame WHILE the entering fade is still running, which
        // is the case that would deadlock: a fade reset each frame never
        // finishes, and the character stays half way into the pose it left.
        let mut fade_was = p.blend;
        for _ in 0..10 {
            p.advance(&m, 1.0 / 60.0);
            p.blend(&m, 0, 1, 0.3, 1.0, 0.2, true);
            assert!(
                p.blend > fade_was,
                "restating the pair must not reset the fade in progress: {} then {}",
                fade_was,
                p.blend
            );
            fade_was = p.blend;
        }
        for _ in 0..20 {
            p.advance(&m, 1.0 / 60.0);
            p.blend(&m, 0, 1, 0.3, 1.0, 0.2, true);
        }
        assert_eq!(p.blend, 1.0, "and it does finish");
        let (t, t2) = (p.time, p.btime2);
        p.blend(&m, 0, 1, 0.9, 1.0, 0.2, true); // weight moves, pair does not
        assert_eq!((p.time, p.btime2), (t, t2), "the clocks are untouched");
        assert_eq!(p.blend, 1.0, "and no new fade was started");
        assert!(t > 0.45, "the clock really did run: {t}");
    }

    // An upper-body overlay is masked to the upper body: it cannot move the legs,
    // so it must not move the character either.
    #[test]
    fn an_upper_body_overlay_contributes_no_travel() {
        let m = model(&[(1.0, None), (1.0, Some(Vec3::new(0.0, 0.0, 6.0)))]);
        let mut p = AnimPlayer::default();
        p.play(0, true, 1.0, 0.0);
        p.play_upper(1, true, 1.0, 0.0, 0);
        p.advance(&m, 0.5);
        assert_eq!(p.root_delta(), Vec3::ZERO, "the arms do not carry the body");
    }

    // A seek can leave the clock far past the end of a loop. The step taken from
    // there is one frame of a clip, not the hundred laps the raw clock readings
    // would suggest - which as root motion would be a teleport across the level.
    #[test]
    fn a_seek_past_the_end_of_a_loop_still_steps_once() {
        let m = model(&[(1.0, Some(Vec3::new(0.0, 0.0, 2.0)))]);
        let mut p = AnimPlayer::default();
        p.play(0, true, 1.0, 0.0);
        p.seek(100.0);
        p.advance(&m, 0.25);
        assert!(
            close(p.root_delta(), Vec3::new(0.0, 0.0, 0.5)),
            "a quarter lap is half a metre wherever the clock was, got {:?}",
            p.root_delta()
        );
    }

    // A handle whose clip index is stale must not panic or invent movement.
    #[test]
    fn a_clip_that_is_not_there_reports_no_travel() {
        let m = model(&[(1.0, Some(Vec3::new(0.0, 0.0, 1.0)))]);
        let mut p = AnimPlayer::default();
        p.play(7, false, 1.0, 0.0);
        p.advance(&m, 0.5);
        assert_eq!(p.root_delta(), Vec3::ZERO);
    }

    // THE T-POSE FLASH. A body's FIRST state has nothing to crossfade out of, and the fields a
    // crossfade reads still hold their defaults - clip 0 at time 0. Clip 0 is whatever the file
    // shipped first, which on an assembled character is its own embedded rest pose, so a first
    // state carrying a fade faded the body in from its bind pose. Every creature on spawn, every
    // body on a room change, the player at startup.
    #[test]
    fn a_bodys_first_state_does_not_fade_in_from_its_bind_pose() {
        let m = model(&[(1.0, None), (1.0, None), (1.0, None)]);

        // Through the sustained blend, which is how locomotion is driven.
        let mut p = AnimPlayer::default();
        p.blend(&m, 1, 2, 0.5, 1.0, 0.2, true);
        assert_eq!(
            p.blend, 1.0,
            "a first state must be shown, not faded in from clip 0"
        );
        assert_eq!(p.blend_rate, 0.0, "and no fade may be left running");

        // And through a single clip, which is how everything else is.
        let mut q = AnimPlayer::default();
        q.play(1, true, 1.0, 0.2);
        assert_eq!(q.blend, 1.0, "same for a first single clip");

        // The fade is not disabled, only the fabricated one. The SECOND state
        // has a real pose behind it and must still crossfade.
        q.advance(&m, 0.3);
        q.play(2, true, 1.0, 0.2);
        assert_eq!(q.blend, 0.0, "a later transition still fades");
        assert_eq!(q.prev_clip, 1, "out of what was actually on screen");
    }

    // The early-out in `play` is the same question wearing a different hat: a fresh player's
    // default IS clip 0, so asking for clip 0 first never reaches `restart` - and if that left the
    // body marked unposed, the next transition would snap instead of fading.
    #[test]
    fn asking_a_fresh_body_for_clip_zero_still_counts_as_posed() {
        let m = model(&[(1.0, None), (1.0, None)]);
        let mut p = AnimPlayer::default();
        p.play(0, true, 1.0, 0.2);
        p.advance(&m, 0.1);
        p.play(1, true, 1.0, 0.2);
        assert_eq!(p.blend, 0.0, "the second state fades out of the first");
        assert_eq!(p.prev_clip, 0);
    }
}

#[cfg(test)]
mod fade_duration_to_rate {
    use super::*;

    #[test]
    fn a_real_duration_becomes_its_reciprocal() {
        assert_eq!(fade_rate(0.5), 2.0, "half a second is two units per second");
        assert_eq!(fade_rate(0.25), 4.0);
    }

    #[test]
    fn a_zero_duration_is_instant_rather_than_infinite() {
        assert_eq!(fade_rate(0.0), INSTANT_FADE_RATE);
        assert!(
            fade_rate(0.0).is_finite(),
            "an instant fade must be a usable rate, not 1.0/0.0"
        );
    }

    /// What INSTANT_FADE_RATE is FOR, rather than what it currently equals.
    ///
    /// A fade advances by `rate * dt` each update, so "instant" means the fade
    /// completes within a single update. Asserting the number would only restate
    /// the constant; this fails if the value is ever lowered to something that
    /// no longer finishes in one frame, which is the way it could actually go
    /// wrong. 1/1000s is far shorter than any frame this engine renders.
    #[test]
    fn instant_really_does_finish_inside_one_frame() {
        let shortest_plausible_dt = 1.0 / 1000.0;
        assert!(
            fade_rate(0.0) * shortest_plausible_dt >= 1.0,
            "an instant fade did not complete in one update at dt = {shortest_plausible_dt}"
        );
    }

    /// The rule has ONE home, so the five collapsed sites cannot quietly return.
    ///
    /// The needle is assembled rather than written out: as a literal it would
    /// occur in this file and the scan would count itself.
    #[test]
    fn the_instant_rate_is_written_in_exactly_one_place() {
        let src = include_str!("anim.rs");
        let code = src
            .lines()
            .map(|l| l.find("//").map_or(l, |i| &l[..i]))
            .collect::<Vec<_>>()
            .join("\n");
        let needle = format!("1_000_{}", "000.0");
        let sites = code.matches(&needle).count();
        assert_eq!(
            sites, 1,
            "the instant fade rate is spelled out at {sites} places in anim.rs; it belongs only \
             to INSTANT_FADE_RATE. It was written out five times before, so changing what \
             instant means meant changing five sites and getting all five right."
        );
    }
}
