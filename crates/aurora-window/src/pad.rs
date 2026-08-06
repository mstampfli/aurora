//! Gamepads.
//!
//! The state of up to `PAD_MAX` controllers, polled once per frame at the same
//! boundary the keyboard's edge snapshot is taken, and readable as either raw
//! per-pad values or - the way a game should - as named INPUT CODES that the
//! action layer binds exactly like keys.
//!
//! # Why an input has a VALUE and not just a state
//!
//! A key is down or it is not. A stick is 0.37 of the way forward, and a game
//! that reads it as a boolean has thrown away the only thing a stick is for.
//! So the unit here is not "is this held" but "how much is this input giving",
//! in 0..1 - a key or a button answers 1.0 or 0.0, a trigger answers its pull,
//! a stick direction answers its lean.
//!
//! That is what makes analog movement fall out of the existing action layer
//! rather than being a second mechanism beside it: `input_axis(back, forward)`
//! subtracts two VALUES, so binding "PadLeftStickUp" as an alternate for
//! forward makes the same call analog with no change at the call site and no
//! branch anywhere asking "is this a controller".
//!
//! # Half-axes
//!
//! A stick axis is bipolar and an action is not, so a stick appears as four
//! named directions rather than two signed axes: `PadLeftStickUp` is the
//! positive half of the Y axis and gives 0 when the stick is pulled back. This
//! is also what a rebind screen wants - a player binds "push the stick up", not
//! "the Y axis".
//!
//! # Deadzones belong here
//!
//! Every stick rests slightly off centre, so raw values drift a character
//! across the room while nobody is touching it. The correction is a RADIAL
//! deadzone with the remainder rescaled to the full range, applied once, in the
//! engine - not in each game, where it is written differently every time and
//! usually per-axis, which is the version that lets a diagonal through the
//! corner of a square deadzone.

use std::cell::RefCell;

/// How many controllers are tracked. Four is what the console conventions and
/// every "press start" screen assume, and it is what local co-op will want.
pub const PAD_MAX: usize = 4;

/// The raw axes, in the order `pad_axis` takes.
pub const AXIS_LEFT_X: usize = 0;
pub const AXIS_LEFT_Y: usize = 1;
pub const AXIS_RIGHT_X: usize = 2;
pub const AXIS_RIGHT_Y: usize = 3;
pub const AXIS_LEFT_TRIGGER: usize = 4;
pub const AXIS_RIGHT_TRIGGER: usize = 5;
pub const PAD_AXES: usize = 6;

/// The digital buttons, in the order `pad_button` takes.
///
/// Named by POSITION, not by letter: the face buttons are south/east/west/north
/// because the same physical button is A on an Xbox pad and B on a Nintendo
/// one, and a game that binds "A" has bound different buttons on the two. The
/// input-code names below are the Xbox letters, because that is what a player
/// reads on the pad in their hands and what a prompt has to say - but the thing
/// underneath is a position.
pub const BTN_SOUTH: usize = 0;
pub const BTN_EAST: usize = 1;
pub const BTN_WEST: usize = 2;
pub const BTN_NORTH: usize = 3;
pub const BTN_LEFT_BUMPER: usize = 4;
pub const BTN_RIGHT_BUMPER: usize = 5;
pub const BTN_SELECT: usize = 6;
pub const BTN_START: usize = 7;
pub const BTN_LEFT_STICK: usize = 8;
pub const BTN_RIGHT_STICK: usize = 9;
pub const BTN_DPAD_UP: usize = 10;
pub const BTN_DPAD_DOWN: usize = 11;
pub const BTN_DPAD_LEFT: usize = 12;
pub const BTN_DPAD_RIGHT: usize = 13;
pub const PAD_BUTTONS: usize = 14;

/// How far a stick must lean before it counts as leaning at all, and how far a
/// trigger must be pulled before it counts as pressed.
///
/// The stick figure is XInput's own recommendation (7849/32767) rounded, and it
/// is applied RADIALLY - the magnitude of the whole stick, not each axis - so a
/// diagonal cannot slip through the corner of a square deadzone. Past it the
/// remainder is rescaled to 0..1, so the first movement past the deadzone is a
/// crawl rather than a jump to a quarter speed.
pub const STICK_DEADZONE: f64 = 0.24;
/// A trigger's rest position is cleaner than a stick's and its useful travel is
/// shorter, so it gets its own, smaller number rather than sharing one.
pub const TRIGGER_DEADZONE: f64 = 0.12;
/// How far an analog input must be giving before a DIGITAL read of it says
/// "held". Well past the deadzone: a light rest of the thumb should not fire an
/// action bound to the stick, and a trigger bound to attack should need a
/// deliberate pull.
pub const DIGITAL_THRESHOLD: f64 = 0.5;

/// One controller's state, as of the last poll.
#[derive(Clone, Copy)]
pub struct Pad {
    pub connected: bool,
    /// One bit per `BTN_*`.
    pub buttons: u32,
    /// Sticks in -1..1 with the deadzone already applied, triggers in 0..1.
    pub axes: [f64; PAD_AXES],
}

impl Pad {
    const fn new() -> Self {
        Pad {
            connected: false,
            buttons: 0,
            axes: [0.0; PAD_AXES],
        }
    }
}

/// The shared pad state, as the runtime's parallel scheduler needs to see it.
pub type PadCell = RefCell<[Pad; PAD_MAX]>;

thread_local! {
    /// THIS thread's pad state.
    static PADS_OWN: PadCell = const { RefCell::new([Pad::new(); PAD_MAX]) };
    /// While non-null, every read and write on this thread goes HERE instead -
    /// to the cell of the thread that owns the input, handed over by the
    /// runtime's parallel scheduler for the duration of a layer.
    ///
    /// Without it a system running in a parallel layer sees NO GAMEPAD AT ALL:
    /// `pad_connected` answers 0 and every stick answers 0.0, which are legal
    /// values every caller already handles, so it is silent. It is the same hole
    /// the physics world and the navigation grid already had, and it is closed
    /// the same way - see `routed_cells` in `aurora-runtime`.
    static PADS_ROUTED: std::cell::Cell<*const PadCell> =
        const { std::cell::Cell::new(std::ptr::null()) };
    // NEVER DROPPED, and that is not laziness.
    //
    // gilrs runs a force-feedback server thread, and dropping the `Gilrs` blocks
    // waiting for it. In a thread_local that destructor runs at THREAD EXIT, so
    // the process hangs on the way out with every piece of work already done -
    // measured exactly that way: the pad test printed its last line and then
    // never returned, and the whole suite sat there.
    //
    // A driver handle legitimately lives for the process, so it is leaked
    // rather than dropped. `ManuallyDrop` says that in the type instead of in a
    // comment somebody has to find.
    static BACKEND: RefCell<Option<std::mem::ManuallyDrop<Backend>>> =
        const { RefCell::new(None) };
}

/// Reach the pad state this thread should be reading: its own, or the owner's
/// while this thread is a worker inside a parallel layer.
///
/// EVERY access goes through here, which is what makes the routing a property of
/// the state rather than of the caller that remembered.
fn pads<R>(f: impl FnOnce(&PadCell) -> R) -> R {
    let routed = PADS_ROUTED.with(|c| c.get());
    if routed.is_null() {
        return PADS_OWN.with(f);
    }
    // SAFETY: `routed` was installed by `route`, whose contract is that the
    // owning thread is blocked for the whole lifetime of the guard, so the cell
    // is alive and no other thread is inside it.
    f(unsafe { &*routed })
}

/// This thread's own pad cell, for the runtime's `routed_cells` table.
///
/// THE SEAM. `aurora-window` sits BELOW `aurora-runtime`, so pad.rs cannot call
/// the parallel scheduler and ask which cell to use; the scheduler has to hand
/// it one. This is the half that can live down here: an opaque pointer to the
/// owner's state, and [`route`] to install it.
pub fn own_cell() -> *const () {
    PADS_OWN.with(|c| c as *const _ as *const ())
}

/// Point this thread's pad reads at `cell` until the returned guard is dropped.
///
/// # Safety
///
/// `cell` must be an [`own_cell`] from a thread that is BLOCKED for the whole
/// lifetime of the guard - which is what `std::thread::scope` guarantees for the
/// runtime's parallel batches. Nothing else may be inside that cell meanwhile:
/// `RefCell` would catch a same-thread overlap and cannot see another thread's.
pub unsafe fn route(cell: *const ()) -> RouteGuard {
    let prev = PADS_ROUTED.with(|c| c.replace(cell as *const PadCell));
    RouteGuard { prev }
}

/// Restores the previous routing when dropped, including on unwind - a worker
/// that panicked with a foreign cell still installed would leave every later
/// read on that thread pointed at freed memory.
pub struct RouteGuard {
    prev: *const PadCell,
}

impl Drop for RouteGuard {
    fn drop(&mut self) {
        PADS_ROUTED.with(|c| c.set(self.prev));
    }
}

/// Apply a radial deadzone to a stick and rescale the remainder to 0..1.
///
/// Both axes together, which is the whole point: `x` alone past the deadzone
/// while `y` is inside it must not zero `y`, or a diagonal push becomes an
/// axis-aligned one and a character cannot walk north-east slowly.
pub fn stick_deadzone(x: f64, y: f64) -> (f64, f64) {
    let m = (x * x + y * y).sqrt();
    if m <= STICK_DEADZONE {
        return (0.0, 0.0);
    }
    // Rescaled from the deadzone edge, and clamped: a stick that reads slightly
    // past 1.0 at full lean - most of them do - must not hand the game a speed
    // multiplier above its maximum.
    let scaled = ((m - STICK_DEADZONE) / (1.0 - STICK_DEADZONE)).min(1.0);
    (x / m * scaled, y / m * scaled)
}

/// The same for a unipolar trigger.
pub fn trigger_deadzone(v: f64) -> f64 {
    if v <= TRIGGER_DEADZONE {
        return 0.0;
    }
    ((v - TRIGGER_DEADZONE) / (1.0 - TRIGGER_DEADZONE)).min(1.0)
}

/// Is pad `i` connected?
pub fn connected(i: usize) -> bool {
    pads(|p| p.borrow().get(i).map(|p| p.connected).unwrap_or(false))
}

/// How many pads are connected.
pub fn count() -> usize {
    pads(|p| p.borrow().iter().filter(|p| p.connected).count())
}

/// Is button `b` held on pad `i`?
pub fn button(i: usize, b: usize) -> bool {
    if b >= PAD_BUTTONS {
        return false;
    }
    pads(|p| {
        p.borrow()
            .get(i)
            .map(|p| p.buttons >> b & 1 == 1)
            .unwrap_or(false)
    })
}

/// Axis `a` of pad `i`, deadzoned.
pub fn axis(i: usize, a: usize) -> f64 {
    if a >= PAD_AXES {
        return 0.0;
    }
    pads(|p| p.borrow().get(i).map(|p| p.axes[a]).unwrap_or(0.0))
}

/// Is button `b` held on ANY connected pad?
///
/// What the action layer asks. A game with one player does not care which pad a
/// press came from, and asking "any" is what makes plugging a second controller
/// in mid-session simply work. Per-pad reads stay available for the day local
/// co-op needs to tell them apart.
pub fn any_button(b: usize) -> bool {
    (0..PAD_MAX).any(|i| connected(i) && button(i, b))
}

/// The largest magnitude any connected pad is giving on axis `a`, keeping its
/// sign. Sticks disagree when two pads are plugged in; the one being pushed
/// hardest is the one somebody is holding.
pub fn any_axis(a: usize) -> f64 {
    let mut best = 0.0f64;
    for i in 0..PAD_MAX {
        if !connected(i) {
            continue;
        }
        let v = axis(i, a);
        if v.abs() > best.abs() {
            best = v;
        }
    }
    best
}

/// Set pad `i`'s state directly, marking it connected.
///
/// For headless tests, and it writes the SAME state a real poll writes - the
/// rule `inject_key` follows, because a test that drives a private shadow of
/// the input state is testing the shadow. `poll` leaves an index alone when no
/// physical device is at it, so an injected pad is not clobbered by a machine
/// with nothing plugged in.
pub fn inject_button(i: usize, b: usize, down: bool) {
    if b >= PAD_BUTTONS {
        return;
    }
    pads(|p| {
        if let Some(pad) = p.borrow_mut().get_mut(i) {
            pad.connected = true;
            if down {
                pad.buttons |= 1 << b;
            } else {
                pad.buttons &= !(1 << b);
            }
        }
    });
}

/// Set an axis directly. The value is taken as ALREADY deadzoned, because a
/// test asking for "half forward" means half, not "half, less whatever the
/// deadzone takes off".
pub fn inject_axis(i: usize, a: usize, v: f64) {
    if a >= PAD_AXES {
        return;
    }
    pads(|p| {
        if let Some(pad) = p.borrow_mut().get_mut(i) {
            pad.connected = true;
            pad.axes[a] = v.clamp(-1.0, 1.0);
        }
    });
}

/// Disconnect a pad and forget its state. For a test that wants "no controller".
pub fn inject_disconnect(i: usize) {
    pads(|p| {
        if let Some(pad) = p.borrow_mut().get_mut(i) {
            *pad = Pad::new();
        }
    });
}

/// Shake pad `i` for `seconds`: `strong` is the heavy low-frequency motor,
/// `weak` the light high-frequency one, both 0..1. Answers whether it shook.
///
/// The DURATION goes to the driver, not to a countdown here. A motor set
/// spinning keeps spinning until something sets it to zero, and every design
/// where that something is the game remembering to is a design where one
/// dropped frame leaves the pad buzzing until it is unplugged. gilrs runs a
/// scheduler for exactly this, so the effect is built with `Repeat::For` and
/// ends on its own.
///
/// The effect is KEPT, one per pad: dropping an `Effect` stops it, so a handle
/// that goes out of scope at the end of this function is a rumble that never
/// happens. Replacing the previous one is also what makes a second hit during
/// the first shake restart it rather than queue behind it.
pub fn rumble(i: usize, strong: f64, weak: f64, seconds: f64) -> bool {
    if seconds <= 0.0 {
        stop_rumble(i);
        return false;
    }
    let mag = |v: f64| (v.clamp(0.0, 1.0) * u16::MAX as f64) as u16;
    with_backend(|b| {
        let Some(id) = b.slots.get(i).copied().flatten() else {
            return false;
        };
        if !b.gilrs.gamepad(id).is_ff_supported() {
            return false;
        }
        let play_for = gilrs::ff::Ticks::from_ms((seconds * 1000.0) as u32);
        let replay = gilrs::ff::Replay {
            play_for,
            ..Default::default()
        };
        let built = gilrs::ff::EffectBuilder::new()
            .add_effect(gilrs::ff::BaseEffect {
                kind: gilrs::ff::BaseEffectType::Strong {
                    magnitude: mag(strong),
                },
                scheduling: replay,
                ..Default::default()
            })
            .add_effect(gilrs::ff::BaseEffect {
                kind: gilrs::ff::BaseEffectType::Weak {
                    magnitude: mag(weak),
                },
                scheduling: replay,
                ..Default::default()
            })
            // Not `Infinitely`, which is the builder's default and would leave
            // the pad shaking for the rest of the session.
            .repeat(gilrs::ff::Repeat::For(play_for))
            .add_gamepad(&b.gilrs.gamepad(id))
            .finish(&mut b.gilrs);
        match built {
            Ok(e) => {
                if e.play().is_err() {
                    return false;
                }
                b.effects[i] = Some(e);
                true
            }
            Err(_) => false,
        }
    })
    .unwrap_or(false)
}

/// Stop pad `i` shaking now. Dropping the effect is what stops it.
pub fn stop_rumble(i: usize) {
    with_backend(|b| {
        if let Some(e) = b.effects[i].take() {
            let _ = e.stop();
        }
    });
}

// --- the backend ------------------------------------------------------------

struct Backend {
    gilrs: gilrs::Gilrs,
    /// The effect currently shaking each pad, held because dropping one stops
    /// it. See `rumble`.
    effects: [Option<gilrs::ff::Effect>; PAD_MAX],
    /// Which gilrs id sits at each of our slots, so a pad keeps its index for
    /// as long as it is plugged in. gilrs ids are stable but not small and not
    /// ordered; a game says "player 2" and means a slot.
    slots: [Option<gilrs::GamepadId>; PAD_MAX],
}

fn with_backend<R>(f: impl FnOnce(&mut Backend) -> R) -> Option<R> {
    BACKEND.with(|b| {
        let mut b = b.borrow_mut();
        if b.is_none() {
            // A machine with no gamepad support at all is not an error: it is a
            // machine with no gamepads, which every read below already answers
            // correctly. Silent here and loud nowhere, because "no controller
            // plugged in" is the ordinary case.
            match gilrs::Gilrs::new() {
                Ok(g) => {
                    *b = Some(std::mem::ManuallyDrop::new(Backend {
                        gilrs: g,
                        effects: [const { None }; PAD_MAX],
                        slots: [None; PAD_MAX],
                    }))
                }
                Err(_) => return None,
            }
        }
        b.as_mut().map(|b| f(b))
    })
}

/// Read every connected pad into `PADS`.
///
/// Called from the frame boundary - the same one that advances the keyboard
/// edge snapshot - so a pad button gets `input_pressed` for free and cannot
/// change state halfway through a frame's logic.
/// Forget every PHYSICAL pad, keeping injected ones.
///
/// Called when this process should not be receiving hardware input - it is
/// headless, or its window does not have focus. Clearing rather than freezing,
/// because a button held at the moment focus was lost would otherwise stay held
/// forever: alt-tab out mid-roll and come back to a character still rolling.
///
/// Injected pads are deliberately untouched. They are not hardware, nothing
/// outside the process can be pressing them, and they are the only pads a
/// headless test has.
pub fn release_hardware() {
    let Some(had) = with_backend(|b| {
        let mut had = [false; PAD_MAX];
        for (i, s) in b.slots.iter_mut().enumerate() {
            had[i] = s.is_some();
            *s = None;
        }
        had
    }) else {
        return;
    };
    apply_presence(&[None; PAD_MAX], &had);
}

/// Apply one reading of device presence to the shared pad state.
///
/// `fresh[i]` is what the device in slot `i` is doing RIGHT NOW. `departed[i]`
/// says slot `i` HELD a device and no longer does. A slot that is neither is
/// left exactly as it was, which is what keeps an INJECTED pad alive on a
/// machine with nothing plugged in - every headless test.
///
/// This exists because the two transitions were written twice and only one of
/// them was right. `release_hardware` recorded which slots had held a device and
/// reset precisely those. `poll` cleared the BACKEND slot for a device that was
/// no longer live and then hit `let Some(fresh) = fresh else { continue }`,
/// which is the branch an unplugged pad takes - so `PADS[i]` kept the last state
/// the device gave. `pad_connected` went on answering 1 and the stick went on
/// answering whatever it was giving when the cable came out: a character walking
/// forward forever with no controller attached.
///
/// Forgetting a slot is ONE fact - the device binding and the state that binding
/// was producing go together - so it is one function, and it is pure over the
/// pad state, which is what makes both transitions testable on a machine with no
/// gamepad at all.
fn apply_presence(fresh: &[Option<Pad>; PAD_MAX], departed: &[bool; PAD_MAX]) {
    pads(|p| {
        let mut pads = p.borrow_mut();
        for i in 0..PAD_MAX {
            match fresh[i] {
                Some(f) => pads[i] = f,
                None if departed[i] => pads[i] = Pad::new(),
                None => {}
            }
        }
    });
}

pub fn poll() {
    let seen = with_backend(|b| {
        // gilrs caches state only as its event queue is drained, so this is not
        // optional bookkeeping: without it every read below answers whatever
        // was true when the process started.
        while b.gilrs.next_event().is_some() {}

        // Assign a slot to anything new, and let go of anything unplugged.
        // Which slots LOST a device is recorded, because that is the fact the
        // shared pad state needs and the one this loop used to throw away.
        let live: Vec<gilrs::GamepadId> = b
            .gilrs
            .gamepads()
            .filter(|(_, g)| g.is_connected())
            .map(|(id, _)| id)
            .collect();
        let mut departed = [false; PAD_MAX];
        for (i, s) in b.slots.iter_mut().enumerate() {
            if let Some(id) = *s {
                if !live.contains(&id) {
                    *s = None;
                    departed[i] = true;
                }
            }
        }
        for id in &live {
            if b.slots.contains(&Some(*id)) {
                continue;
            }
            if let Some(free) = b.slots.iter_mut().find(|s| s.is_none()) {
                *free = Some(*id);
            }
        }

        let mut out = [None; PAD_MAX];
        for (i, slot) in b.slots.iter().enumerate() {
            let Some(id) = slot else { continue };
            let g = b.gilrs.gamepad(*id);
            let mut pad = Pad::new();
            pad.connected = true;
            let mut set = |bit: usize, on: bool| {
                if on {
                    pad.buttons |= 1 << bit;
                }
            };
            use gilrs::Button;
            set(BTN_SOUTH, g.is_pressed(Button::South));
            set(BTN_EAST, g.is_pressed(Button::East));
            set(BTN_WEST, g.is_pressed(Button::West));
            set(BTN_NORTH, g.is_pressed(Button::North));
            set(BTN_LEFT_BUMPER, g.is_pressed(Button::LeftTrigger));
            set(BTN_RIGHT_BUMPER, g.is_pressed(Button::RightTrigger));
            set(BTN_SELECT, g.is_pressed(Button::Select));
            set(BTN_START, g.is_pressed(Button::Start));
            set(BTN_LEFT_STICK, g.is_pressed(Button::LeftThumb));
            set(BTN_RIGHT_STICK, g.is_pressed(Button::RightThumb));
            set(BTN_DPAD_UP, g.is_pressed(Button::DPadUp));
            set(BTN_DPAD_DOWN, g.is_pressed(Button::DPadDown));
            set(BTN_DPAD_LEFT, g.is_pressed(Button::DPadLeft));
            set(BTN_DPAD_RIGHT, g.is_pressed(Button::DPadRight));

            use gilrs::Axis;
            let (lx, ly) = stick_deadzone(
                g.value(Axis::LeftStickX) as f64,
                g.value(Axis::LeftStickY) as f64,
            );
            let (rx, ry) = stick_deadzone(
                g.value(Axis::RightStickX) as f64,
                g.value(Axis::RightStickY) as f64,
            );
            pad.axes[AXIS_LEFT_X] = lx;
            pad.axes[AXIS_LEFT_Y] = ly;
            pad.axes[AXIS_RIGHT_X] = rx;
            pad.axes[AXIS_RIGHT_Y] = ry;
            // gilrs reports the triggers as buttons with an analog value, which
            // is exactly what they are - `LeftTrigger2` is the pull, and the
            // bumper above is `LeftTrigger`. Reading the wrong one of that pair
            // gives a trigger that is only ever 0 or 1.
            pad.axes[AXIS_LEFT_TRIGGER] = trigger_deadzone(
                g.button_data(Button::LeftTrigger2)
                    .map_or(0.0, |d| d.value()) as f64,
            );
            pad.axes[AXIS_RIGHT_TRIGGER] = trigger_deadzone(
                g.button_data(Button::RightTrigger2)
                    .map_or(0.0, |d| d.value()) as f64,
            );
            out[i] = Some(pad);
        }
        (out, departed)
    });

    let Some((seen, departed)) = seen else { return };
    apply_presence(&seen, &departed);
}

#[cfg(test)]
mod tests {
    use super::*;

    // A stick at rest gives NOTHING, and that is the whole reason a deadzone
    // exists: 0.15 of drift on both axes is a character walking across the room
    // while the pad sits on the table.
    #[test]
    fn a_resting_stick_asks_for_no_movement() {
        let (x, y) = stick_deadzone(0.15, 0.15);
        assert_eq!((x, y), (0.0, 0.0));
    }

    // And the deadzone is RADIAL, not per-axis. Each of these is inside the
    // deadzone on its own axis while the stick as a whole is well past it - a
    // square deadzone answers zero and eats every slow diagonal.
    #[test]
    fn a_slow_diagonal_survives_the_deadzone() {
        let (x, y) = stick_deadzone(0.22, 0.22);
        assert!(
            x > 0.0 && y > 0.0,
            "a diagonal push at 0.31 magnitude was eaten"
        );
        assert!((x - y).abs() < 1e-9, "the diagonal was bent off 45 degrees");
    }

    // Past the deadzone the value starts from ZERO, not from the deadzone.
    // Without the rescale the slowest walk a player can ask for is a quarter of
    // full speed, and a stealth pace is unreachable.
    #[test]
    fn the_first_movement_past_the_deadzone_is_a_crawl() {
        let (_, y) = stick_deadzone(0.0, STICK_DEADZONE + 0.001);
        assert!(y > 0.0 && y < 0.01, "expected a crawl, got {y}");
    }

    // Full lean is exactly 1.0, and an over-travelling stick does not hand the
    // game a speed multiplier above its maximum.
    #[test]
    fn full_lean_is_one_and_never_more() {
        let (_, y) = stick_deadzone(0.0, 1.0);
        assert!((y - 1.0).abs() < 1e-9, "expected 1.0, got {y}");
        let (_, over) = stick_deadzone(0.0, 1.4);
        assert!((over - 1.0).abs() < 1e-9, "a stick past 1.0 gave {over}");
    }

    #[test]
    fn a_resting_trigger_is_not_pulled() {
        assert_eq!(trigger_deadzone(0.05), 0.0);
        assert!(trigger_deadzone(1.0) > 0.999);
    }

    // An injected pad is a connected pad, and reads back what was injected.
    // This is the whole basis of a headless controller test.
    #[test]
    fn an_injected_pad_reads_back() {
        inject_disconnect(0);
        assert!(!connected(0), "a fresh slot claims a controller");
        inject_button(0, BTN_SOUTH, true);
        assert!(connected(0));
        assert!(button(0, BTN_SOUTH));
        assert!(!button(0, BTN_NORTH));
        inject_axis(0, AXIS_LEFT_Y, 0.5);
        assert!((axis(0, AXIS_LEFT_Y) - 0.5).abs() < 1e-9);
        inject_button(0, BTN_SOUTH, false);
        assert!(!button(0, BTN_SOUTH));
        inject_disconnect(0);
        assert!(!connected(0));
        assert!(
            !button(0, BTN_SOUTH),
            "a disconnected pad still holds a button"
        );
    }

    // Out-of-range indexes answer "nothing" rather than panicking: an input
    // layer that can be crashed by a number is worse than one that says no.
    #[test]
    fn a_button_that_does_not_exist_is_not_held() {
        assert!(!button(0, PAD_BUTTONS));
        assert!(!button(PAD_MAX, BTN_SOUTH));
        assert_eq!(axis(0, PAD_AXES), 0.0);
        assert_eq!(axis(PAD_MAX, AXIS_LEFT_X), 0.0);
        // And injecting into one is a no-op, not a panic.
        inject_button(PAD_MAX, BTN_SOUTH, true);
        inject_axis(0, PAD_AXES, 1.0);
    }

    // `any_*` is what the action layer reads, and it must ignore a pad that is
    // not plugged in even if stale state is sitting in its slot.
    #[test]
    fn any_reads_only_connected_pads() {
        for i in 0..PAD_MAX {
            inject_disconnect(i);
        }
        assert!(!any_button(BTN_SOUTH));
        assert_eq!(count(), 0);
        inject_button(1, BTN_SOUTH, true);
        assert!(any_button(BTN_SOUTH), "a pad in slot 1 was not read");
        assert_eq!(count(), 1);
        inject_axis(1, AXIS_LEFT_X, 0.4);
        inject_axis(2, AXIS_LEFT_X, -0.9);
        // The pad being pushed hardest wins, sign kept.
        assert!((any_axis(AXIS_LEFT_X) + 0.9).abs() < 1e-9);
        inject_disconnect(2);
        assert!((any_axis(AXIS_LEFT_X) - 0.4).abs() < 1e-9);
        for i in 0..PAD_MAX {
            inject_disconnect(i);
        }
    }
}

#[cfg(test)]
mod presence_tests {
    use super::*;

    // AN UNPLUGGED PAD MUST STOP ANSWERING.
    //
    // `poll` cleared the backend's slot for a device that was no longer live and
    // then skipped `PADS[i]` entirely, so the pad state froze at whatever the
    // device was giving when the cable came out: `pad_connected` kept answering
    // 1 and the stick kept walking the character forward with no controller
    // attached. `release_hardware`, twenty lines above it, did the same
    // transition correctly, which is what two implementations of one rule looks
    // like from the inside.
    //
    // This box has NO GAMEPAD (nothing under /dev/input/js*, nothing matching
    // joystick/gamepad/controller in /proc/bus/input/devices), so the hardware
    // transition itself cannot be produced here. That is exactly why the fix put
    // the transition in `apply_presence`, a pure function over the pad state:
    // "a device was here and is gone" is a value, so it can be stated without a
    // device. The stick reading below is what a real pad leaves behind.
    #[test]
    fn an_unplugged_pad_stops_walking_the_character() {
        for i in 0..PAD_MAX {
            inject_disconnect(i);
        }
        let mut live = Pad::new();
        live.connected = true;
        live.axes[AXIS_LEFT_Y] = -1.0;
        live.buttons = 1 << BTN_SOUTH;
        apply_presence(&[Some(live), None, None, None], &[false; PAD_MAX]);
        assert!(connected(0), "a polled pad is connected");
        assert_eq!(axis(0, AXIS_LEFT_Y), -1.0);
        assert!(button(0, BTN_SOUTH));

        // The cable comes out: no fresh reading for slot 0, and the slot is
        // reported as having lost its device.
        apply_presence(&[None; PAD_MAX], &[true, false, false, false]);
        assert!(!connected(0), "an unplugged pad still claims a controller");
        assert_eq!(
            axis(0, AXIS_LEFT_Y),
            0.0,
            "an unplugged pad still walks the character forward"
        );
        assert!(
            !button(0, BTN_SOUTH),
            "an unplugged pad still holds a button"
        );
        assert_eq!(count(), 0);
    }

    // And the slot that never had hardware is LEFT ALONE, which is the whole
    // reason `poll` skipped it in the first place. An injected pad is the only
    // pad a headless test has, and a poll on a machine with nothing plugged in
    // must not erase it.
    #[test]
    fn a_poll_that_sees_no_hardware_keeps_an_injected_pad() {
        for i in 0..PAD_MAX {
            inject_disconnect(i);
        }
        inject_axis(1, AXIS_LEFT_X, 0.5);
        inject_button(1, BTN_EAST, true);
        apply_presence(&[None; PAD_MAX], &[false; PAD_MAX]);
        assert!(connected(1), "a poll erased an injected pad");
        assert_eq!(axis(1, AXIS_LEFT_X), 0.5);
        assert!(button(1, BTN_EAST));
        for i in 0..PAD_MAX {
            inject_disconnect(i);
        }
    }
}

#[cfg(test)]
mod focus_tests {
    use super::*;

    // A pad this process should not be reading is RELEASED, not frozen.
    //
    // The bug: gilrs reads the device, not the window, so a headless test - or a
    // game sitting behind another one - sees whatever the player is doing on the
    // pad in whatever they are ACTUALLY playing. It was found with a DualSense
    // being used for a different game on the same machine while the suite ran,
    // and it made six scripts fail intermittently with messages that all looked
    // like gameplay regressions.
    //
    // Released rather than frozen, because a button held at the moment focus was
    // lost would otherwise stay held forever: alt-tab out mid-roll and come back
    // to a character still rolling.
    #[test]
    fn releasing_the_hardware_keeps_injected_pads() {
        // An injected pad is not hardware. Nothing outside this process can be
        // pressing it, and in a headless run it is the only pad there is - so it
        // has to survive, or every scripted controller test goes dark.
        inject_button(0, BTN_SOUTH, true);
        inject_axis(0, AXIS_LEFT_X, 0.75);
        assert!(connected(0), "an injected pad reports connected");
        assert!(button(0, BTN_SOUTH));

        release_hardware();

        assert!(
            connected(0),
            "an injected pad is not hardware and must survive losing focus"
        );
        assert!(button(0, BTN_SOUTH), "and keeps the state it was given");
        assert!((axis(0, AXIS_LEFT_X) - 0.75).abs() < 1e-9);

        inject_disconnect(0);
        assert!(!connected(0));
        assert!(!button(0, BTN_SOUTH), "unplugging clears the state too");
    }
}

#[cfg(test)]
mod routing_tests {
    use super::*;

    /// A cell pointer that may cross a thread boundary.
    ///
    /// The runtime carries its routed cells inside its own `Send` batch handle,
    /// so the pointer never needs this in production; a test that hands one to
    /// `thread::scope` by hand does. The safety argument is the same one
    /// `route` documents and each use restates: the owner is blocked in `scope`
    /// for the whole lifetime of the borrow.
    #[derive(Clone, Copy)]
    struct CellPtr(*const ());
    unsafe impl Send for CellPtr {}
    unsafe impl Sync for CellPtr {}

    impl CellPtr {
        /// Read the pointer back. A METHOD, not a field access: Rust 2021
        /// captures closure state disjointly, so `move || .. owner.0 ..` would
        /// capture the bare `*const ()` - which is not `Send` - and defeat the
        /// wrapper entirely.
        fn get(self) -> *const () {
            self.0
        }
    }

    // A THREAD POINTED AT ANOTHER'S CELL READS THAT CELL.
    //
    // The seam the runtime's `routed_cells` needs. A system running in a
    // parallel layer runs on a worker thread, and `PADS` is thread-local, so
    // without this it sees NO gamepad at all - `pad_connected` answers 0 and
    // every stick answers 0.0, which are legal values every caller already
    // handles. Silent, exactly like the physics and navigation holes that were
    // closed the same way.
    //
    // Proved WITHOUT the runtime, because `aurora-window` sits below it: a
    // second thread does by hand what the scheduler will do, and the owner
    // blocks for the whole of it, which is the contract `route` documents.
    #[test]
    fn a_routed_thread_reads_the_owner_pads() {
        for i in 0..PAD_MAX {
            inject_disconnect(i);
        }
        inject_axis(0, AXIS_LEFT_X, 0.75);
        inject_button(0, BTN_SOUTH, true);
        let owner = CellPtr(own_cell());

        // A worker with NO routing sees nothing: its own thread_local is empty.
        // This is the defect, stated as the control for the case below.
        let bare = std::thread::scope(|s| {
            s.spawn(|| (connected(0), axis(0, AXIS_LEFT_X), button(0, BTN_SOUTH)))
                .join()
                .unwrap()
        });
        assert_eq!(bare, (false, 0.0, false), "a fresh thread has its own pads");

        // Routed, it sees the owner's - and can write to them.
        let seen = std::thread::scope(|s| {
            s.spawn(move || {
                // SAFETY: this thread is blocked in `scope` until the worker
                // joins, so `owner` is alive and nothing else is inside it.
                let _g = unsafe { route(owner.get()) };
                let seen = (connected(0), axis(0, AXIS_LEFT_X), button(0, BTN_SOUTH));
                inject_axis(0, AXIS_LEFT_Y, -0.5);
                seen
            })
            .join()
            .unwrap()
        });
        assert_eq!(
            seen,
            (true, 0.75, true),
            "a routed thread did not see the owner's pads"
        );
        assert_eq!(
            axis(0, AXIS_LEFT_Y),
            -0.5,
            "a routed thread's write did not land in the owner's pads"
        );
        for i in 0..PAD_MAX {
            inject_disconnect(i);
        }
    }

    // AND THE ROUTING IS PUT BACK, even when the worker unwinds. A thread left
    // pointing at a foreign cell reads freed memory on its next call.
    #[test]
    fn the_routing_is_restored_after_a_panic() {
        let owner = CellPtr(own_cell());
        let caught = std::thread::scope(|s| {
            s.spawn(move || {
                let out = std::panic::catch_unwind(move || {
                    // SAFETY: as above - the owner is blocked in `scope`.
                    let _g = unsafe { route(owner.get()) };
                    panic!("a system panicked mid-layer");
                });
                (out.is_err(), PADS_ROUTED.with(|c| c.get()).is_null())
            })
            .join()
            .unwrap()
        });
        assert!(caught.0, "the panic did not happen, so this proves nothing");
        assert!(
            caught.1,
            "a panicking worker left the pad routing installed"
        );
    }
}
