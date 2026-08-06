//! Generic multiplayer framework for games built in Aurora. The engine owns the
//! reusable machinery - UDP transport, an authoritative server, client-side
//! prediction + reconciliation, snapshot interpolation, lag compensation,
//! interest management, and delta compression - but it does NOT contain any
//! gameplay. Each tick it runs the GAME's own simulation step, registered from
//! Aurora with [`aurora_net_sim`], over an opaque per-player state blob.
//!
//! Contract: a player's state is `f32` floats; the engine reads only `state[0..3]`
//! = x,y,z and `state[3]` = yaw (for transforms, interpolation, lag-comp). Every
//! other float is game-defined (velocity, flags, timers, ...). The same sim
//! function is run by client prediction (and its rollback replay) and by the
//! authoritative server, which is what structurally prevents drift.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::net::{SocketAddr, ToSocketAddrs, UdpSocket};

use aurora_net::{InterpBuffer, LagComp};

const TAG_INPUT: u8 = 1;
const TAG_SNAPSHOT: u8 = 2;
const TAG_FIRE: u8 = 3;
const TAG_HIT: u8 = 4;
const TAG_REJECT: u8 = 5; // host -> a joiner it can't fit: the lobby is full
const TAG_OBJECTS: u8 = 6; // host -> clients: authoritative world-object (crate) positions
const TAG_KILL: u8 = 7; // host -> clients: an authoritative kill event (killer, victim) net ids
const TAG_PROJECTILE: u8 = 8; // client -> host: I LAUNCHED a rocket/grenade (intent only; the
                              // host simulates it and decides where + how hard it detonates)
const TAG_FX: u8 = 9; // host -> clients: transient visuals (loot drops + in-flight projectiles)
const TAG_SHOTFX: u8 = 10; // host -> clients: a shot was fired (shooter, origin, endpoint, weapon)
                           // so every machine can draw the tracer + play the fire sound.
const TAG_LEAVE: u8 = 11; // client -> host: I'm leaving the lobby (remove me now, don't wait for timeout)
const TAG_WORLD: u8 = 13; // host -> clients: the authoritative WORLD-STATE array, in chunks
const TAG_BOOM: u8 = 12; // host -> clients: an explosion detonated (source, point, intensity) so every
                         // machine renders the blast flash + sparks + boom sound. The machine that
                         // CAUSED it (source == my id) skips its own (it predicted the blast locally).
const TAG_MELEE: u8 = 14; // client -> host: I SWUNG (origin, facing, reach, arc) at a view tick.
                          // Validated the way a shot is, but as a reach-and-arc sweep: a blade is
                          // not a ray, and one swing may cleave several targets at once.

/// Reserved id range for host-controlled bots. They ride the SAME player
/// replication channel as humans (state + meta + name), so a guest receives and
/// renders a bot exactly like a remote player - the guest never runs the AI and
/// needs no "bot" concept. Ids `BOT_ID_BASE + i` stay clear of client ids (1..).
const BOT_ID_BASE: u32 = 1000;
/// Reserved lag-comp id range for world objects (crates). Recorded each tick so
/// the host rewinds them for shot validation; never collides with players/bots.
const OBJ_ID_BASE: u64 = 2000;
/// Lag-comp sphere radius approximating a crate (half-extent ~0.4). The default
/// for an object that never states its own size.
const OBJ_RADIUS: f32 = 0.45;

/// Layout of one replicated world object.
///
/// Objects began as crates - a pose and a velocity - and are the channel for any
/// server-owned thing that is not a player. A boss is exactly that: nobody
/// predicts it, one machine decides what it is doing, and every other machine
/// has to agree. What a boss needs beyond a pose is its own gameplay state, so
/// objects carry a small block of it, the same way players already do through
/// `net_state`. Naming the layout rather than indexing 10 by hand is what makes
/// widening it safe.
///
/// `0..3` position, `3..7` orientation, `7..10` linear velocity,
/// `10..12` lag-comp collider (radius, half-height), `12..18` game state.
const OBJ_LEN: usize = 18;
/// First slot of the collider description.
const OBJ_COLLIDER: usize = 10;
/// First slot a game may write freely.
const OBJ_STATE: usize = 12;
/// How many game-state floats an object carries.
const OBJ_STATE_LEN: usize = OBJ_LEN - OBJ_STATE;
/// Wire size of one object.
const OBJ_BYTES: usize = OBJ_LEN * 4;

/// A fresh object: at the origin, upright, still, and crate-sized.
///
/// Upright specifically - an identity quaternion - because an object that never
/// sets a rotation would otherwise render collapsed onto a zero quaternion.
fn blank_object() -> [f32; OBJ_LEN] {
    let mut o = [0.0f32; OBJ_LEN];
    o[6] = 1.0; // qw
    o[OBJ_COLLIDER] = OBJ_RADIUS;
    o
}

const STATE_MAX: usize = 32; // max floats in a player state blob
const INPUT_MAX: usize = 24; // max floats in an input blob
const META_LEN: usize = 24; // per-player metadata floats (hp/shield/oc/respawn/cells/heal/kills/
                            // deaths in 0..7; 8 = melee-swing flag; 9 = respawn-ack; 10/11 = round
                            // timer/over; 12..14 = grapple anchor xyz; 15 = grapple active; 16 =
                            // shield-up channel active (holding the blue cube); 17 = melee-swing
                            // counter (server applies katana dmg); 18 = ammo-pickup counter (server
                            // confirms ammo collection); 19 = spare) -
                            // replicated SEPARATELY from the sim state, so never touch reconciliation.
const NAME_MAX: usize = 20; // per-player display name: a fixed byte field (NOT chars packed into
                            // floats), re-sent on the input/snapshot stream so UDP loss self-heals.
/// How far behind the server a remote player is rendered, in seconds.
///
/// The host rewinds a target to exactly the moment we rendered it, so a clean
/// shot on a moving enemy registers where it looked like it should.
const INTERP_DELAY: f32 = 0.05;

/// The rate the server ticks its simulation at, in Hz.
const SERVER_HZ: f32 = 60.0;

/// The same delay, in server ticks - DERIVED, not written down twice.
///
/// The comment here used to say "these two MUST agree", which is an admission
/// that nothing made them: two numbers, one fact, and a drift between them
/// rewinds a target to a moment nobody rendered - a clean shot that misses and
/// a phantom hit that lands, neither of which looks like a constant.
///
/// Rounded to the nearest tick, so a delay that is not a whole number of them
/// picks the closer one rather than silently truncating toward zero.
const INTERP_TICKS: u32 = (INTERP_DELAY * SERVER_HZ + 0.5) as u32;

/// A client is considered disconnected once it has gone this long (seconds) without
/// a snapshot. `connected()` reports it and the game bails to the menu on it.
const SNAPSHOT_TIMEOUT: f32 = 5.0;

/// Hard cap on the client's unacknowledged-input queue (`Session::pending`).
///
/// `pending` drains only when a snapshot acknowledges an input sequence, so a host
/// that stops acking - a hang, a partition, a NAT timeout, or an uplink that loses
/// our packets while its downlink still delivers snapshots - would otherwise grow it
/// by one entry (100 bytes) per frame forever: ~21 MB/hour at 60 Hz. Worse, a
/// reconcile REPLAYS every queued input, so in the uplink-loss case the per-snapshot
/// replay grows with the queue and the client gets slower the further behind it is.
/// Bounded here at 256 entries = 25.6 KB, which is 4.3 s of input at 60 Hz and 1.8 s
/// at 144 Hz; a healthy session sits at round-trip depth (a handful of entries) and
/// never comes near it. It also caps the worst-case reconcile at 256 sim steps.
///
/// POLICY on overflow: drop the OLDEST entry, and report the session as no longer
/// connected. Oldest rather than newest because
///   (a) the drain loop relies on `pending` being ONE ascending run of sequence
///       numbers, which a front-drop preserves and a back-drop silently breaks;
///   (b) the oldest entries are precisely the ones an ack would have removed first,
///       so when the loss is one-way (our inputs never arrive, snapshots do) the
///       host is not simulating them either and discarding them agrees with the
///       authoritative state instead of fighting it;
///   (c) the newest entry is the input local prediction was just computed from, so
///       discarding that guarantees divergence on the very frame it happens.
///
/// The deeper question is whether to drop the CONNECTION instead, since a client
/// 256 frames without an acknowledgement is gone. It is - and `connected()` now says
/// so, which is the signal the game already acts on. But this code does NOT tear the
/// socket down itself: a stall shorter than the disconnect window must still recover,
/// `Session` has no re-join path, so closing would turn a recoverable hiccup into a
/// permanent failure. Bounding memory is the engine's job; ending the session is the
/// game's, and it now has an honest input to decide on. Note this catches a case the
/// snapshot-freshness timeout structurally cannot: when snapshots keep arriving but
/// none of them ever acks an input, the session is dead in the direction that matters
/// and only the unacked depth reveals it.
const PENDING_MAX: usize = 256;

/// World-state entries per datagram. 240 f32s is 960 bytes of payload plus an 11-byte header,
/// comfortably inside a 1200-byte safe MTU, so a chunk is never fragmented by the network.
const WORLD_CHUNK: usize = 240;
/// Hard cap on one world array: 64 chunks, which is what the completeness mask holds.
const WORLD_MAX: usize = WORLD_CHUNK * 64;
/// How many independent world arrays a game gets.
///
/// One array would force everything the host owns to be re-published whenever any of it moved:
/// MARROW's warren is ~900 entries that change a few times a round, and its horde is ~170 that
/// change every frame, so sharing an array would send the warren sixty times a second to carry
/// the horde. Separate channels, one mechanism.
const WORLD_CH: usize = 4;

/// The Aurora sim closure's native ABI: `(env, state_ptr_bits, input_ptr_bits)`,
/// matching how compiled Aurora closures are called (see `aurora_par_for`).
type SimFn = extern "C" fn(i64, i64, i64) -> i64;

/// One player's opaque state. `s[0..3]` = position, `s[3]` = yaw; rest is the
/// game's (set/read entirely by the Aurora sim).
#[derive(Clone, Copy)]
struct Player {
    s: [f32; STATE_MAX],
    /// Game-owned metadata (hp/shield/etc.), replicated separately from `s` and NOT run
    /// through the sim, so it can never clobber local-only state slots on reconciliation.
    meta: [f32; META_LEN],
    /// Display name, UTF-8 bytes, null-padded (len = bytes up to the first 0).
    name: [u8; NAME_MAX],
    /// One EXACT 64-bit token per player, replicated verbatim.
    ///
    /// `meta` is f32 on the wire, which is right for gameplay scalars and wrong for anything
    /// that must survive the trip bit-for-bit. A 32-bit world fingerprint sent through an f32
    /// slot comes back rounded to a multiple of 128, so a peer comparing it against its own
    /// reports a desync that never happened - and a game cannot tell that from a real one.
    /// Ids, seeds, bitmasks and checksums go here instead.
    tag: u64,
}
impl Player {
    fn spawn() -> Player {
        Player {
            s: [0.0; STATE_MAX],
            meta: [0.0; META_LEN],
            name: [0u8; NAME_MAX],
            tag: 0,
        }
    }
}

type InputBlob = [f32; INPUT_MAX];

struct SClient {
    /// Network address, or 0.0.0.0:0 for a LOCAL actor (a bot): a bot is just a client whose input
    /// is produced by the host's AI brain and pushed into `inbox`, instead of arriving over `addr`.
    /// Everything else - state, the sim step, spawn/impulse overrides, broadcast, lag-comp - is
    /// identical. There is ONE actor array; "bot" is only an input source, not a separate type.
    addr: SocketAddr,
    local: bool,
    /// Local actors only: false = dead, skip the sim step so the corpse stays frozen where the game
    /// parked it. Network clients are always alive here (their own client predicts their death).
    alive: bool,
    id: u32,
    state: Player,
    inbox: VecDeque<(u32, InputBlob)>,
    /// The most recent input blob received from this actor, kept whatever the movement model is.
    ///
    /// The host needs a client's INTENT for things that are not movement - opening a door,
    /// buying, reviving - and those are the authority's to perform. Relaying intent through the
    /// sim's state blob only worked while the host re-simulated every client, so it is read
    /// straight from the input here instead: one answer, and it survives both movement models.
    last_input: InputBlob,
    acked_seq: u32,
    /// server_tick when we last heard from this client - used to drop it gracefully when it
    /// leaves/times out (so a flaky or reconnecting player doesn't leave a ghost that lingers).
    last_seen: u64,
    last_sent: std::collections::HashMap<u32, Player>,
    /// Per-meta-slot: true once the host has taken authority over it (hp/shield), so the
    /// client's self-reported value is no longer relayed into it - the host's value wins.
    meta_owned: [bool; META_LEN],
    /// Server-chosen respawn position for THIS client. The re-sim overwrites the game's spawn input
    /// slots with this, so the host decides where each client (re)spawns (set via net_respawn_client).
    respawn_pos: [f32; 3],
    /// Pending server-authoritative blast impulse for THIS client (set via net_push_impulse). The
    /// re-sim overwrites the game's impulse input slots with this for ONE tick, then it clears - so
    /// the SERVER decides knockback (a client can't withhold its own to ignore a blast). [0;3] = none.
    impulse: [f32; 3],
    /// Server-forced respawn TRIGGER for THIS actor (set via net_force_respawn). When true, the re-sim
    /// forces the game's respawn-request slot high for ONE tick, then it clears - so the SERVER decides
    /// WHEN every actor (player + bot, identically) teleports back, not the client/brain. The client
    /// still predicts its own respawn for feel; this is the authority that actually lands it.
    respawn_pending: bool,
}

struct Remote {
    interp: InterpBuffer,
    last: Player,
    last_seen: u32,
}

/// A client's hitscan shot the host has VALIDATED with lag compensation (rewound
/// to the shooter's view tick). The host's game drains these each frame and applies
/// the damage authoritatively - the client only predicted the hitmarker.
#[derive(Clone, Copy)]
struct ServerHit {
    shooter: u32,
    victim: i64,
    point: [f32; 3],
    weapon: u8,
}

/// A client's projectile LAUNCH (intent only). The host simulates the flight in its own
/// world to decide where it detonates - the client never states the explosion result, so a
/// cheat can't blow up arbitrary points. `kind`: 0 = rocket (straight), 1 = grenade (arc).
#[derive(Clone, Copy)]
struct ServerProjectile {
    shooter: u32,
    kind: u8,
    origin: [f32; 3],
    vel: [f32; 3],
}

/// A SHOT-effect event: the host announces every shot (its own, its bots', and relayed client
/// shots) so all machines draw the tracer + play the fire sound. Purely cosmetic - rare UDP loss
/// just drops a tracer. `shooter` is the net id (so each machine skips its own predicted shot).
#[derive(Clone, Copy)]
struct ShotFx {
    shooter: u32,
    o: [f32; 3],
    e: [f32; 3],
    weapon: u8,
}

/// An EXPLOSION event: the host announces every detonation (its own + each client's re-simulated
/// rocket/grenade) so all machines render the blast + play the boom sound. `source` is the net id
/// that caused it, so the machine that fired skips its own (it already predicted the blast).
#[derive(Clone, Copy)]
struct Boom {
    source: u32,
    p: [f32; 3],
    intensity: f32,
}

/// One networking session (server or client).
pub struct Session {
    sock: UdpSocket,
    is_server: bool,
    server_addr: Option<SocketAddr>,
    my_id: u32,
    tick: f32,
    buf: Vec<u8>,
    ids: Vec<u32>,
    interest: f32,
    hit_radius: f32,
    /// Capsule cylinder half-height for the lag-comp character hitbox (the
    /// matching shape to `hit_radius`). Players/bots are vertical capsules.
    hit_half: f32,
    trace_ticks: u64,
    // The game's simulation step (registered from Aurora).
    sim_fn: usize,
    sim_env: usize,
    state_len: usize, // floats replicated per player
    input_len: usize, // floats per input blob
    // Server. ONE actor array: networked players AND local bots both live here as SClient. A bot is
    // just an SClient with local=true whose input the host's brain pushes into its inbox.
    clients: Vec<SClient>,
    host: Player,
    /// How many leading `clients` ids in the BOT_ID_BASE range the host wants (set via set_bot_count).
    bot_count: usize,
    /// World objects (crate position + orientation: x,y,z, qx,qy,qz,qw). Host: authoritative,
    /// written each frame + replicated + recorded in lag-comp. Client: last received host pose.
    /// The host's authoritative WORLD-STATE array, replicated to every client whole or not at
    /// all. This is the channel for level layout: state a client must agree on exactly, that
    /// changes rarely, and that cannot be derived from the players.
    ///
    /// State and not events, deliberately. An event stream ("room 7 opened") needs reliability,
    /// ordering and replay-on-join, and gets all three wrong the first time. Re-publishing the
    /// whole array is idempotent: a lost chunk self-heals on the next keyframe, a client that
    /// joins late is not a special case, and there is no acknowledgement to get wrong.
    world: [Vec<f32>; WORLD_CH],
    /// Bumped on every change, so a client can tell a complete new version from a torn mix of
    /// two. Chunks of different generations are never combined.
    world_gen: [u32; WORLD_CH],
    last_sent_world: [Vec<f32>; WORLD_CH],
    /// CLIENT: the generation being assembled, its buffer, and which chunks have arrived. The
    /// array is published to the game only once every chunk of one generation is in - a warren
    /// built from half of one version and half of another is not a warren.
    world_stage_gen: [u32; WORLD_CH],
    world_stage: [Vec<f32>; WORLD_CH],
    world_stage_got: [u64; WORLD_CH],
    objects: Vec<[f32; OBJ_LEN]>,
    /// Host change-detection: objects are static until shot/bumped, so we only resend when moved.
    last_sent_objects: Vec<[f32; OBJ_LEN]>,
    /// Transient visuals (loot drops + in-flight projectiles): host fills + replicates each
    /// frame; clients render. Each entry is [x, y, z, kind] (kind 0-2 drops, 3 rocket, 4 grenade).
    fx: Vec<[f32; 4]>,
    /// Was the last fx broadcast empty? (so we send exactly one empty list to clear, then stop).
    last_fx_empty: bool,
    /// Kill events (killer, victim net ids). Host: pushed by its game when the death sweep
    /// credits a kill, broadcast to clients. Client: received kills, drained by the game to
    /// drive the red kill-marker/sound/feed (NOT the predicted per-hit hitmarker).
    kill_out: Vec<(u32, u32)>,
    kill_in: Vec<(u32, u32)>,
    /// Shot effects. Host: filled each frame (own + bot + relayed client shots), broadcast, then
    /// cleared. Client: received shots, drained by the game each frame to spawn tracers + sounds.
    shots_out: Vec<ShotFx>,
    shots_in: Vec<ShotFx>,
    /// Explosion events. Host: pushed each frame (own + each client's re-simmed detonation),
    /// broadcast, then cleared. Client: received booms, drained by the game to render others' blasts.
    booms_out: Vec<Boom>,
    booms_in: Vec<Boom>,
    next_id: u32,
    lag: LagComp,
    server_tick: u64,
    /// Validated client shots awaiting the host game's authoritative damage (drained per frame).
    server_hits: Vec<ServerHit>,
    /// Client projectile launches awaiting the host game's simulation + authoritative damage.
    server_projectiles: Vec<ServerProjectile>,
    // Client.
    pred: Player,
    /// Visual error easing for the local camera: when a reconcile shifts our predicted position,
    /// we leave the physics body authoritative but carry the correction here and DECAY it, so the
    /// camera glides to the corrected spot over a few frames instead of snapping. A big jump (teleport
    /// / respawn) zeroes it so those still snap.
    smooth_err: [f32; 3],
    pending: VecDeque<(u32, InputBlob)>,
    next_seq: u32,
    last_server_tick: u32,
    /// Client: whether we've received any snapshot yet, and our local clock when the last one
    /// arrived - for net_connected() (join handshake "spawn only once initialised" + clean
    /// "host disconnected" detection).
    got_snap: bool,
    last_snap_tick: f32,
    last_snap_players: usize,
    remotes: Vec<(u32, Remote)>,
    last_hit: (i64, [f32; 3]),
    /// Monotonic count of authoritative hit CONFIRMATIONS received from the host
    /// (TAG_HIT with a real victim). The client watches this change to know a fresh
    /// server-validated hit landed - hit feedback follows the authority, not the
    /// client's own 1-frame-stale local raycast.
    hit_seq: u64,
    /// Spawn point new players start at (set via net_spawn_at); used so the
    /// server places joining clients here instead of the origin.
    spawn: [f32; 3],
    /// Base index of the 3 input slots (x,y,z) the game uses as its respawn point (set via
    /// net_spawn_input_slot). -1 = unset. When set, the SERVER overwrites those slots in every
    /// client's input before re-simulating, so the respawn POSITION is server-authoritative (a
    /// client can't choose where it teleports to on respawn) and matches the host's spawn config.
    spawn_in: i32,
    /// Base index of the 3 input slots the game uses for blast knockback (set via
    /// net_impulse_input_slot). -1 = unset. When set, the SERVER overwrites those slots in each
    /// client's input with its authoritative per-client impulse before re-simulating, so blast
    /// knockback is server-originated (a client can't withhold its own to dodge a blast).
    impulse_in: i32,
    /// Index of the single input slot the game reads as its respawn REQUEST/trigger (set via
    /// net_respawn_trigger_slot). -1 = unset. When an actor's respawn_pending is set (net_force_respawn),
    /// the SERVER forces this slot high for ONE re-sim tick, so WHEN an actor respawns is server-owned
    /// and identical for players and bots (the sim teleports it to the server-chosen respawn_pos).
    respreq_in: i32,
    /// The local player's outgoing metadata (set via net_set_meta), broadcast each frame.
    local_meta: [f32; META_LEN],
    /// The LOCAL player's exact 64-bit tag (see `Player::tag`).
    local_tag: u64,
    /// This peer's own most recent input blob, so `player_input` answers for everyone.
    local_input: InputBlob,
    /// HOST: trust a client's reported transform rather than re-simulating it. See
    /// [`Session::set_owned_movement`].
    owned_movement: bool,
    /// The local player's outgoing display name (set via net_set_name).
    local_name: [u8; NAME_MAX],
    /// Max simultaneously-connected clients the host accepts (set via net_max_clients).
    max_clients: usize,
    /// Client-side: the host rejected our join (lobby full).
    rejected: bool,
    /// Dedicated server: there is no local "host player" - the machine running this Session does
    /// not play, it only simulates + broadcasts. When set, the phantom id-0 host slot is omitted
    /// from the player list, lag-comp and the id set, so every participant (including whoever runs
    /// the host) is a plain client. This is the foundation of the host-as-pure-client architecture.
    dedicated: bool,
}

/// Run the registered Aurora sim on `state` with `input` (mutating `state`).
fn run_sim(sim_fn: usize, sim_env: usize, state: &mut [f32; STATE_MAX], input: &InputBlob) {
    if sim_fn == 0 {
        return;
    }
    // SAFETY: `sim_fn` is finalized JIT/AOT Aurora code; we lend it our own
    // buffers, which the sim reads/writes in place.
    let f: SimFn = unsafe { std::mem::transmute(sim_fn) };
    // AS BLOBS, not as raw addresses. The sim used to receive two bare pointers
    // and reach them with `f32_load`, which meant that builtin had to accept an
    // arbitrary integer and could check neither the address nor the index - so a
    // sim reading one float past its state segfaulted. Lending them makes both
    // sides the same checked handle, and unlending afterwards means a handle
    // kept past the call names nothing instead of a buffer that has moved on.
    // Lending per call, not once per session, because these are different
    // buffers at different call sites (the host's, a client's prediction, a
    // replay) and their addresses are not stable across a reconcile.
    //
    // It cycles one slot's generation twice a tick. A slot retires at
    // MAX_GENERATION rather than wrapping, so that costs one retired slot per
    // ~2.1 billion cycles - about 205 days of continuous 60Hz play per slot, or
    // some tens of slots over a decade of uptime. Bounded, and the alternative
    // is caching an address that a reconcile can move.
    //
    // The PHYSICAL buffers, which is the honest memory bound. The declared
    // `state_len`/`input_len` say how much gets replicated, not how much exists.
    let (sn, inn) = (state.len(), input.len());
    let sh = unsafe { crate::blob_lend(state.as_mut_ptr(), sn) };
    let ih = unsafe { crate::blob_lend(input.as_ptr() as *mut f32, inn) };
    f(sim_env as i64, sh, ih);
    crate::blob_unlend(ih);
    crate::blob_unlend(sh);
}

/// The address a host binds to.
///
/// Defaults to the wildcard `0.0.0.0` so real LAN and Internet clients can reach
/// the host. `AURORA_NET_BIND` overrides it, which exists for one specific case:
/// binding the wildcard trips the OS firewall prompt every time a fresh binary
/// hosts, and an automated test loop that hosts hundreds of times is unusable
/// when each run raises a dialog. Setting `AURORA_NET_BIND=127.0.0.1` keeps a
/// same-machine test entirely on loopback and silent.
///
/// The default is deliberately NOT loopback. A loopback-bound host is reachable
/// only from its own machine, and the failure is silent: clients simply never
/// arrive, which looks like a firewall or routing problem rather than a bind
/// choice. That has cost real debugging time before, so the safe value is the
/// default and the convenient one is opt-in.
///
/// Applies to the CLIENT's socket too. It used to be host-only, which made the
/// override useless for silencing the firewall: a same-machine session sets it,
/// the host goes quiet, and then `join` binds the wildcard anyway and raises the
/// dialog from the other side.
fn bind_addr() -> String {
    match std::env::var("AURORA_NET_BIND") {
        Ok(v) if !v.trim().is_empty() => v.trim().to_string(),
        _ => "0.0.0.0".to_string(),
    }
}

impl Session {
    pub fn host(port: u16) -> std::io::Result<Session> {
        // Bind ALL interfaces by default so real LAN / Internet clients can reach the host (not
        // just loopback). Same-machine clients still connect via 127.0.0.1:port. NOTE: this trips
        // the OS firewall prompt the first time you host - allow it (UDP) so joins get through, or
        // set AURORA_NET_BIND=127.0.0.1 for a silent same-machine session.
        let sock = UdpSocket::bind((bind_addr().as_str(), port))?;
        sock.set_nonblocking(true)?;
        if std::env::var("AURORA_NET_TRACE").is_ok() {
            eprintln!("net trace: host bound to {:?}", sock.local_addr());
        }
        Ok(Session::base(sock, true, None))
    }
    pub fn join(addr: SocketAddr) -> std::io::Result<Session> {
        // Bind the wildcard 0.0.0.0 (not 127.0.0.1) so the OS routes our packets OUT the real
        // network interface to a remote host - a loopback-bound socket can only reach itself, so a
        // 127.0.0.1 bind made joining a non-local host impossible. Sending to 127.0.0.1 still works
        // from a wildcard socket, so same-machine play is unaffected.
        //
        // `AURORA_NET_BIND` overrides it here too. It used to be honoured only
        // by the host, which made the whole override pointless for its one
        // purpose: the host would go quiet and the client would raise the
        // firewall dialog from the other side of the same session.
        let sock = UdpSocket::bind((bind_addr().as_str(), 0))?;
        sock.set_nonblocking(true)?;
        Ok(Session::base(sock, false, Some(addr)))
    }
    fn base(sock: UdpSocket, is_server: bool, server_addr: Option<SocketAddr>) -> Session {
        let d = DECL.with(|d| *d.borrow());
        Session {
            sock,
            is_server,
            server_addr,
            my_id: 0,
            tick: 0.0,
            buf: vec![0u8; 2048],
            ids: vec![0],
            interest: 80.0,
            // Match the character capsule the game builds (phys3d_add_character r=0.6, half=0.3)
            // so the rewound server hitbox is the SAME shape the client raycasts - a side graze
            // that used to clip a fat 1.0 sphere on the server but miss on the client now agrees.
            hit_radius: 0.6,
            hit_half: 0.3,
            trace_ticks: 0,
            // Whatever the game declared before it knew it would host or join.
            sim_fn: d.sim_fn,
            sim_env: d.sim_env,
            state_len: d.state_len.clamp(4, STATE_MAX),
            input_len: d.input_len.clamp(1, INPUT_MAX),
            owned_movement: d.owned_movement,
            clients: Vec::new(),
            host: Player::spawn(),
            bot_count: 0,
            world: std::array::from_fn(|_| Vec::new()),
            world_gen: [0; WORLD_CH],
            last_sent_world: std::array::from_fn(|_| Vec::new()),
            world_stage_gen: [0; WORLD_CH],
            world_stage: std::array::from_fn(|_| Vec::new()),
            world_stage_got: [0; WORLD_CH],
            objects: Vec::new(),
            last_sent_objects: Vec::new(),
            fx: Vec::new(),
            last_fx_empty: true,
            kill_out: Vec::new(),
            kill_in: Vec::new(),
            shots_out: Vec::new(),
            shots_in: Vec::new(),
            booms_out: Vec::new(),
            booms_in: Vec::new(),
            next_id: 1,
            lag: LagComp::new(64),
            server_tick: 0,
            server_hits: Vec::new(),
            server_projectiles: Vec::new(),
            pred: Player::spawn(),
            smooth_err: [0.0; 3],
            pending: VecDeque::new(),
            next_seq: 1,
            last_server_tick: 0,
            got_snap: false,
            last_snap_tick: 0.0,
            last_snap_players: 0,
            remotes: Vec::new(),
            last_hit: (-1, [0.0; 3]),
            hit_seq: 0,
            spawn: [0.0, 0.0, 0.0],
            spawn_in: -1,
            impulse_in: -1,
            respreq_in: -1,
            local_meta: [0.0; META_LEN],
            local_tag: 0,
            local_input: [0.0; INPUT_MAX],
            local_name: [0u8; NAME_MAX],
            max_clients: 8,
            rejected: false,
            dedicated: false,
        }
    }

    pub fn local_addr(&self) -> SocketAddr {
        let a = self.sock.local_addr().unwrap();
        // The host binds the wildcard 0.0.0.0 (so LAN/Internet clients can reach it). Report a
        // CONNECTABLE loopback address in that case so same-machine clients (and the tests) can
        // actually send to it - you can't send a datagram to 0.0.0.0.
        if a.ip().is_unspecified() {
            SocketAddr::new(std::net::IpAddr::from([127, 0, 0, 1]), a.port())
        } else {
            a
        }
    }

    /// Register the game's simulation step and the replicated/input float counts.
    pub fn set_sim(&mut self, sim_fn: usize, sim_env: usize, state_len: usize, input_len: usize) {
        self.sim_fn = sim_fn;
        self.sim_env = sim_env;
        self.state_len = state_len.clamp(4, STATE_MAX);
        self.input_len = input_len.clamp(1, INPUT_MAX);
    }
    pub fn set_interest(&mut self, radius: f32) {
        self.interest = radius.max(0.0);
    }
    pub fn set_hit_radius(&mut self, r: f32) {
        self.hit_radius = r.max(0.01);
    }
    /// Max connected clients the host will admit (joins past this get a clear rejection).
    pub fn set_max_clients(&mut self, n: usize) {
        self.max_clients = n.max(1);
    }
    /// Mark this server as dedicated: no local host player. Call right after net_host on a server
    /// thread so the machine that hosts joins back as an ordinary client (host == remote).
    pub fn set_dedicated(&mut self) {
        self.dedicated = true;
    }
    /// Client-side: did the host reject our join because the lobby was full?
    pub fn rejected(&self) -> bool {
        self.rejected
    }
    /// Are we still in contact? The host is always connected; a client is connected once it has
    /// received a snapshot AND heard from the host within the last 5s AND the host is still
    /// acknowledging our input. The game uses this to (a) hold a guest in "joining..." until its
    /// first snapshot, and (b) show "disconnected" + bail to the menu if the host vanishes.
    ///
    /// The unacked-depth term is not redundant with the freshness term: snapshots can keep
    /// arriving while none of them ever acks an input (our uplink is the half that died), and
    /// then we are being replicated but not simulated - dead in the direction that matters.
    /// It is derived, not sticky, so the moment an ack drains the queue we are connected again.
    pub fn connected(&self) -> bool {
        self.is_server
            || (self.got_snap
                && (self.tick - self.last_snap_tick) < SNAPSHOT_TIMEOUT
                && self.pending.len() < PENDING_MAX)
    }
    pub fn set_spawn(&mut self, x: f32, y: f32, z: f32) {
        // Set the local player's starting position, and remember it as the spawn
        // for any clients that join (so the server doesn't place them at origin).
        self.spawn = [x, y, z];
        let p = if self.is_server {
            &mut self.host
        } else {
            &mut self.pred
        };
        p.s[0] = x;
        p.s[1] = y;
        p.s[2] = z;
    }

    /// Submit this frame's input blob (`input[0..input_len]`). Predicts locally on
    /// a client (and sends it); authoritative on the host. Returns the input seq.
    pub fn send_input(&mut self, input: &[f32]) -> u32 {
        let mut blob = [0.0f32; INPUT_MAX];
        for (i, v) in input.iter().take(self.input_len).enumerate() {
            blob[i] = *v;
        }
        self.local_input = blob;
        if self.is_server {
            // The host's own body is owned too - by the host's game. Same reason as the client
            // branch below: one simulator per body.
            if !self.owned_movement {
                run_sim(self.sim_fn, self.sim_env, &mut self.host.s, &blob);
            }
            self.host.meta = self.local_meta; // host owns its own metadata + name
            self.host.name = self.local_name;
            self.host.tag = self.local_tag;
            0
        } else {
            let seq = self.next_seq;
            self.next_seq += 1;
            // Under owned movement the GAME moves this body and publishes it with
            // set_local_state; running the prediction sim here would be a second writer of the
            // same slots, which is precisely the drift the model exists to remove.
            if !self.owned_movement {
                run_sim(self.sim_fn, self.sim_env, &mut self.pred.s, &blob);
            }
            // NOTE: do NOT copy local_meta into pred.meta here. The client's own metadata
            // (hp/shield/kills/deaths/respawn-ack/...) is HOST-AUTHORITATIVE and arrives via the
            // snapshot reconcile. Overwriting it each frame with our outgoing local_meta (whose
            // host-owned slots are stale 0s) made any direct read of it FLICKER between 0 and the
            // real value (visible as the scoreboard showing 0/0 for yourself). local_meta is still
            // sent on the wire below, so our intent signals (respawn/heal/melee/grapple) reach the host.
            self.pred.name = self.local_name;
            self.pending.push_back((seq, blob));
            // Hard bound: see PENDING_MAX for the cap and the drop-oldest reasoning. A `while`
            // (not an `if`) so the invariant holds however this queue is fed in future; one
            // push per call means it is a single O(1) pop in practice.
            while self.pending.len() > PENDING_MAX {
                self.pending.pop_front();
            }
            if let Some(addr) = self.server_addr {
                let pkt = encode_input(
                    seq,
                    &blob,
                    self.input_len,
                    &self.local_meta,
                    &self.local_name,
                    &self.pred.s,
                    self.state_len,
                    self.local_tag,
                );
                let sent = self.sock.send_to(&pkt, addr);
                if std::env::var("AURORA_NET_TRACE").is_ok() {
                    eprintln!(
                        "net trace: client seq={seq} -> {addr} bytes={} result={:?} local={:?}",
                        pkt.len(),
                        sent,
                        self.sock.local_addr()
                    );
                }
            }
            seq
        }
    }

    /// Fire a hitscan ray. On the host it resolves now; on a client it sends the
    /// shot with the view tick so the server can lag-compensate.
    // The parameter list mirrors this builtin's row in `aurora-abi`, which is
    // the single source of truth for its signature; grouping the arguments
    // would break the 1:1 correspondence the table is built on.
    #[allow(clippy::too_many_arguments)]
    pub fn fire(&mut self, ox: f32, oy: f32, oz: f32, dx: f32, dy: f32, dz: f32, weapon: u8) {
        let o = [ox, oy, oz];
        let d = [dx, dy, dz];
        if self.is_server {
            // The host's own shot resolves immediately against the live world (it IS the
            // authority); its game applies that damage locally, so we don't enqueue it.
            self.last_hit = match self.lag.raycast_at_tick(o, d, self.server_tick, 0) {
                Some(h) => (
                    h.entity as i64,
                    [
                        o[0] + d[0] * h.distance,
                        o[1] + d[1] * h.distance,
                        o[2] + d[2] * h.distance,
                    ],
                ),
                None => (-1, [0.0; 3]),
            };
        } else if let Some(addr) = self.server_addr {
            // Rewind the host to the SAME moment we render remotes at: the interp buffer shows them
            // INTERP_DELAY behind, which at ~62.5 Hz is INTERP_TICKS ticks. Sending a smaller offset
            // (the old -2) rewound to a more-recent position than we aimed at, so a fast-moving target's
            // hitbox sat ahead of where we saw it. Keep this in lockstep with InterpBuffer's delay.
            let vt = self.last_server_tick.saturating_sub(INTERP_TICKS);
            let _ = self.sock.send_to(&encode_fire(vt, o, d, weapon), addr);
        }
    }
    /// Swing a melee weapon: everything within `reach` of `o` and inside an arc
    /// of `arc` degrees about `facing`. On the host it resolves now; on a client
    /// it goes to the host with the view tick, so the swing is judged against
    /// where targets were on this screen rather than where latency left them.
    ///
    /// Cleaves. `last_hit` reports the nearest for the swinger's own hitmarker,
    /// but every target the swing covered is queued for authoritative damage:
    /// how many one swing may hit is the weapon's business, not the netcode's.
    #[allow(clippy::too_many_arguments)]
    pub fn melee(
        &mut self,
        ox: f32,
        oy: f32,
        oz: f32,
        fx: f32,
        fy: f32,
        fz: f32,
        reach: f32,
        arc: f32,
        weapon: u8,
    ) {
        let o = [ox, oy, oz];
        let f = [fx, fy, fz];
        if self.is_server {
            // The host's own swing resolves against the live world: it IS the
            // authority, and its game applies that damage locally, so nothing is
            // enqueued for it.
            let hits = self
                .lag
                .melee_at_tick(o, f, reach, arc, self.server_tick, 0);
            self.last_hit = match hits.first() {
                Some(h) => (h.entity as i64, contact_point(o, f, h.distance)),
                None => (-1, [0.0; 3]),
            };
        } else if let Some(addr) = self.server_addr {
            // The same rewind a shot uses: remotes are rendered INTERP_TICKS
            // behind, so that is the moment a swing has to be judged at too.
            let vt = self.last_server_tick.saturating_sub(INTERP_TICKS);
            let _ = self
                .sock
                .send_to(&encode_melee(vt, o, f, reach, arc, weapon), addr);
        }
    }

    /// Client: tell the host we're leaving the lobby so it drops us immediately (no ghost). Sent a
    /// few times since UDP can lose a single packet; harmless on the host (no server_addr).
    pub fn leave(&mut self) {
        if let Some(addr) = self.server_addr {
            for _ in 0..3 {
                let _ = self.sock.send_to(&[TAG_LEAVE], addr);
            }
        }
    }
    /// A client LAUNCHED a projectile (kind 0 rocket / 1 grenade) from `o` with velocity `v`.
    /// INTENT only - sent to the host, which simulates the flight and decides the detonation.
    /// The host's own projectiles run locally (it is the authority), so they aren't sent.
    pub fn projectile_intent(&mut self, kind: u8, o: [f32; 3], v: [f32; 3]) {
        if self.is_server {
            return;
        }
        if let Some(addr) = self.server_addr {
            let _ = self.sock.send_to(&encode_projectile(kind, o, v), addr);
        }
    }
    pub fn hit_player(&self) -> i64 {
        self.last_hit.0
    }
    pub fn hit_seq(&self) -> i64 {
        self.hit_seq as i64
    }
    pub fn hit_point(&self) -> [f32; 3] {
        self.last_hit.1
    }

    pub fn update(&mut self, dt: f32) {
        if std::env::var("AURORA_NET_TRACE").is_ok() {
            self.trace_ticks += 1;
            if self.trace_ticks % 200000 == 1 {
                eprintln!(
                    "net trace: update tick={} server={} local={:?}",
                    self.trace_ticks,
                    self.is_server,
                    self.sock.local_addr()
                );
            }
        }
        loop {
            match self.sock.recv_from(&mut self.buf) {
                Ok((n, from)) => {
                    let pkt = self.buf[..n].to_vec();
                    if std::env::var("AURORA_NET_TRACE").is_ok() {
                        eprintln!(
                            "net trace: recv {} bytes tag={:?} from {} server={}",
                            n,
                            pkt.first(),
                            from,
                            self.is_server
                        );
                    }
                    if self.is_server {
                        self.on_server_packet(&pkt, from);
                    } else {
                        self.on_client_packet(&pkt);
                    }
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(e) => {
                    if std::env::var("AURORA_NET_TRACE").is_ok() {
                        eprintln!("net trace: recv error {e:?}");
                    }
                    break;
                }
            }
        }

        if self.is_server {
            // HOST-AUTHORITATIVE movement: re-simulate each client's queued inputs in order on the
            // host's own state (c.state.s), so the host - not the client - decides where everyone is.
            // Clients still predict locally and reconcile against this.
            let (sim_fn, sim_env) = (self.sim_fn, self.sim_env);
            let owned = self.owned_movement;
            let sp_in = self.spawn_in;
            let imp_in = self.impulse_in;
            let rr_in = self.respreq_in;
            for c in &mut self.clients {
                // Dead LOCAL actor (a bot corpse): skip the step so it stays frozen where the game
                // parked it. A networked client is always alive here (its own client predicts death).
                if c.local && !c.alive {
                    continue;
                }
                // SERVER-AUTHORITATIVE BLAST IMPULSE: the host decides this actor's knockback (set
                // via net_push_impulse - bots included, by id). Consumed here, applied to the FIRST
                // re-sim this update and zeroed for the rest - one shove, server-originated.
                let mut imp = c.impulse;
                c.impulse = [0.0; 3];
                // SERVER-FORCED RESPAWN: the host owns WHEN every actor comes back (net_force_respawn).
                // Forced into the FIRST re-sim this update and cleared - one teleport, server-decided,
                // identical for a player and a bot.
                let mut do_resp = c.respawn_pending;
                c.respawn_pending = false;
                while let Some((seq, mut inp)) = c.inbox.pop_front() {
                    // SERVER-AUTHORITATIVE SPAWN: overwrite the game's respawn-point input slots with
                    // the host-chosen respawn_pos for THIS client. The client only PREDICTS its respawn
                    // position; the host decides WHERE it lands (and a forged input can't teleport it).
                    if sp_in >= 0 {
                        let b = sp_in as usize;
                        if b + 2 < INPUT_MAX {
                            inp[b] = c.respawn_pos[0];
                            inp[b + 1] = c.respawn_pos[1];
                            inp[b + 2] = c.respawn_pos[2];
                        }
                    }
                    // Overwrite the impulse slots with the host's authoritative value (the client's
                    // own predicted blast_i is replaced, so it can't withhold its knockback). Zeroed
                    // after the first input so only one tick gets the shove.
                    if imp_in >= 0 {
                        let b = imp_in as usize;
                        if b + 2 < INPUT_MAX {
                            inp[b] = imp[0];
                            inp[b + 1] = imp[1];
                            inp[b + 2] = imp[2];
                        }
                    }
                    imp = [0.0; 3];
                    // Force the respawn-request slot high for this one tick (server-owned WHEN).
                    if do_resp && rr_in >= 0 && (rr_in as usize) < INPUT_MAX {
                        inp[rr_in as usize] = 1.0;
                    }
                    do_resp = false;
                    // Under owned movement a NETWORKED client's body has exactly one simulator -
                    // itself - and its report was already taken in on_server_packet. Re-running
                    // the sim here would be a second simulator writing the same slots, which is
                    // the drift this model exists to remove. Local actors (bots) are the host's
                    // own and always stepped.
                    if !owned || c.local {
                        run_sim(sim_fn, sim_env, &mut c.state.s, &inp);
                    }
                    c.acked_seq = seq;
                }
            }
            self.server_tick += 1;
            // GRACEFUL LEAVE: drop clients we haven't heard from in ~3s (quit / timed out). Without
            // this they linger forever as ghosts the host keeps re-simulating (they fall + respawn-
            // loop = "remote players keep dying"), and their slot never frees for a bot to return.
            let cutoff = self.server_tick.saturating_sub(180);
            // never time out a local bot; drop_actors also sheds the departed id from every
            // surviving client's delta baseline and from lag-comp.
            self.drop_actors(|c| !c.local && c.last_seen < cutoff);
            let st = self.server_tick;
            let r = self.hit_radius;
            let hh = self.hit_half;
            if !self.dedicated {
                self.lag.record(
                    st,
                    0,
                    [self.host.s[0], self.host.s[1], self.host.s[2]],
                    r,
                    hh,
                );
            }
            // Lag-comp record EVERY actor (networked players + local bots - they're all in `clients`).
            for c in &self.clients {
                self.lag.record(
                    st,
                    c.id as u64,
                    [c.state.s[0], c.state.s[1], c.state.s[2]],
                    r,
                    hh,
                );
            }
            // Record world objects (crates) so a rewound shot is blocked by where a box WAS.
            // A crate is a plain sphere (half_h 0), not a capsule.
            for (i, o) in self.objects.iter().enumerate() {
                self.lag.record(
                    st,
                    OBJ_ID_BASE + i as u64,
                    [o[0], o[1], o[2]],
                    // The object's own collider, so a boss is hit where a boss
                    // looks, rather than only within a crate's radius of its
                    // centre.
                    o[OBJ_COLLIDER],
                    o[OBJ_COLLIDER + 1],
                );
            }
            self.tick += dt;
            self.broadcast();
            // player_count / player_id_at expose only the NETWORKED players (the game uses them to
            // count humans). Local bots are in `clients` too but are NOT players in this sense.
            self.ids = if self.dedicated {
                self.clients
                    .iter()
                    .filter(|c| !c.local)
                    .map(|c| c.id)
                    .collect()
            } else {
                std::iter::once(0u32)
                    .chain(self.clients.iter().filter(|c| !c.local).map(|c| c.id))
                    .collect()
            };
        } else {
            self.tick += dt;
            // Ease the reconcile error toward 0 (~0.82/frame ~= gone in ~80 ms). Below 1 mm just clear it.
            for i in 0..3 {
                self.smooth_err[i] *= 0.82;
                if self.smooth_err[i].abs() < 0.001 {
                    self.smooth_err[i] = 0.0;
                }
            }
            let now = self.last_server_tick;
            self.remotes
                .retain(|(_, r)| now.saturating_sub(r.last_seen) <= 90);
            self.ids = std::iter::once(self.my_id)
                .chain(self.remotes.iter().map(|(id, _)| *id))
                .collect();
        }
    }

    fn broadcast(&mut self) {
        let mut all: Vec<(u32, Player)> = Vec::with_capacity(self.clients.len() + 1);
        if !self.dedicated {
            all.push((0, self.host));
        }
        // EVERY actor on one channel - networked players AND local bots are all in `clients` (a bot
        // is an SClient with local=true, id BOT_ID_BASE+i), so a guest receives them identically.
        for c in &self.clients {
            all.push((c.id, c.state));
        }
        let interest2 = self.interest * self.interest;
        let keyframe = self.server_tick.is_multiple_of(30);
        let (tick, stick, slen) = (self.tick, self.server_tick as u32, self.state_len);

        for ci in 0..self.clients.len() {
            let (cid, cpos, acked) = {
                let c = &self.clients[ci];
                (
                    c.id,
                    [c.state.s[0], c.state.s[1], c.state.s[2]],
                    c.acked_seq,
                )
            };
            let mut included: Vec<(u32, Player)> = Vec::new();
            for (id, st) in &all {
                if *id != cid {
                    let d = [st.s[0] - cpos[0], st.s[1] - cpos[1], st.s[2] - cpos[2]];
                    if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > interest2 {
                        continue;
                    }
                }
                let changed = self.clients[ci]
                    .last_sent
                    .get(id)
                    .map(|p| {
                        state_differs(&p.s, &st.s, slen)
                            || meta_differs(&p.meta, &st.meta)
                            || p.name != st.name
                            || p.tag != st.tag
                    })
                    .unwrap_or(true);
                if changed || keyframe {
                    included.push((*id, *st));
                    self.clients[ci].last_sent.insert(*id, *st);
                }
            }
            let c = &self.clients[ci];
            let pkt = encode_snapshot(cid, acked, tick, stick, slen, &included);
            let _ = self.sock.send_to(&pkt, c.addr);
        }
        // The world arrays: each sent whole (in chunks) whenever it changes, and again on every
        // keyframe so a lost chunk and a late joiner are the same non-problem.
        for ch in 0..WORLD_CH {
            if self.world[ch] == self.last_sent_world[ch] && !keyframe {
                continue;
            }
            if self.world[ch] != self.last_sent_world[ch] {
                self.world_gen[ch] = self.world_gen[ch].wrapping_add(1);
                self.last_sent_world[ch] = self.world[ch].clone();
            }
            let total = self.world[ch].len();
            if total == 0 {
                // An emptied array still has to be announced, or clients keep the last one.
                let pkt = encode_world(ch, self.world_gen[ch], 0, 0, &[]);
                for c in &self.clients {
                    let _ = self.sock.send_to(&pkt, c.addr);
                }
                continue;
            }
            let mut off = 0;
            while off < total {
                let end = (off + WORLD_CHUNK).min(total);
                let pkt = encode_world(
                    ch,
                    self.world_gen[ch],
                    total,
                    off,
                    &self.world[ch][off..end],
                );
                for c in &self.clients {
                    let _ = self.sock.send_to(&pkt, c.addr);
                }
                off = end;
            }
        }
        // Replicate world-object (crate) positions to every client when they move (boxes are
        // static until shot, so change-detection keeps this near-zero traffic) or on a keyframe.
        if objects_differ(&self.objects, &self.last_sent_objects) || keyframe {
            let opkt = encode_objects(&self.objects);
            for c in &self.clients {
                let _ = self.sock.send_to(&opkt, c.addr);
            }
            self.last_sent_objects = self.objects.clone();
        }
        // Transient visuals (drops + in-flight projectiles) move every frame, so send them each
        // frame when present (small) and an empty list once to clear, so they don't linger.
        if !self.fx.is_empty() || !self.last_fx_empty {
            let fpkt = encode_fx(&self.fx);
            for c in &self.clients {
                let _ = self.sock.send_to(&fpkt, c.addr);
            }
            self.last_fx_empty = self.fx.is_empty();
        }
        // Broadcast authoritative kill events to every client (drives their kill feed + the
        // killer's red marker/sound). Sent once each; transient, so rare UDP loss is acceptable.
        if !self.kill_out.is_empty() {
            for (killer, victim) in self.kill_out.drain(..) {
                let kpkt = encode_kill(killer, victim);
                for c in &self.clients {
                    let _ = self.sock.send_to(&kpkt, c.addr);
                }
            }
        }
        // Shot effects are flushed separately at END of frame (flush_shots), after the host's
        // combat has pushed its own + bots' + relayed client shots for this frame.
    }

    /// Remove every actor `gone` selects, and shed all trace of it from the structures
    /// keyed by its net id. THE one departure path: a timeout, an explicit leave and a
    /// retired bot slot all funnel through here rather than each hand-rolling a `retain`,
    /// so a future exit route cannot forget half the cleanup.
    ///
    /// Net ids are monotonic and never recycled, so anything keyed by one and not shed
    /// on departure grows forever on a server that stays up while players rotate:
    ///   - every surviving client's `last_sent` delta baseline keeps a ~250-byte `Player`
    ///     for each actor that ever entered its interest range;
    ///   - the lag-comp ring keeps the departed actor's history, which is also a phantom
    ///     hitbox that rewound shots keep hitting (see `LagComp::remove`).
    ///
    /// Departure is rare and this is O(surviving clients x departed) only when something
    /// actually left; the guard makes the common no-op frame a single cheap scan with no
    /// allocation, which matters because `set_bot_count` calls this every frame.
    fn drop_actors(&mut self, gone: impl Fn(&SClient) -> bool) {
        if !self.clients.iter().any(&gone) {
            return;
        }
        let ids: Vec<u32> = self
            .clients
            .iter()
            .filter(|c| gone(c))
            .map(|c| c.id)
            .collect();
        self.clients.retain(|c| !gone(c));
        for c in &mut self.clients {
            for id in &ids {
                c.last_sent.remove(id);
            }
        }
        for id in ids {
            self.lag.remove(id as u64);
        }
    }

    /// Find (or admit) a client by address. Returns None if it is NEW and the lobby is
    /// already full (caller then rejects it) - so presized game arrays can never overflow.
    fn ensure_client(&mut self, from: SocketAddr) -> Option<usize> {
        if let Some(i) = self.clients.iter().position(|c| c.addr == from) {
            return Some(i);
        }
        // The lobby cap counts only NETWORKED players - local bots share the clients array now but
        // don't take a human slot. (Before the merge this counted clients.len(), which is just humans;
        // with bots in the array that wrongly read "full" at the bot count - even the host's own
        // loopback join. The game frees a bot slot per human via set_bot_count = lobby_bots - humans.)
        if self.clients.iter().filter(|c| !c.local).count() >= self.max_clients {
            return None;
        }
        let id = self.next_id;
        self.next_id += 1;
        let mut state = Player::spawn();
        // Offset each client along x so players don't spawn stacked.
        state.s[0] = self.spawn[0] + id as f32 * 2.0;
        state.s[1] = self.spawn[1];
        state.s[2] = self.spawn[2];
        self.clients.push(SClient {
            addr: from,
            local: false,
            alive: true,
            id,
            state,
            inbox: VecDeque::new(),
            last_input: [0.0; INPUT_MAX],
            acked_seq: 0,
            last_sent: std::collections::HashMap::new(),
            meta_owned: [false; META_LEN],
            last_seen: self.server_tick,
            respawn_pos: [
                self.spawn[0] + id as f32 * 2.0,
                self.spawn[1],
                self.spawn[2],
            ],
            impulse: [0.0; 3],
            respawn_pending: false,
        });
        Some(self.clients.len() - 1)
    }

    fn on_server_packet(&mut self, pkt: &[u8], from: SocketAddr) {
        match pkt.first().copied() {
            Some(TAG_INPUT) => {
                let sl = self.state_len;
                if let Some((seq, blob, meta, name, cstate, tag)) =
                    decode_input(pkt, self.input_len, sl)
                {
                    let Some(idx) = self.ensure_client(from) else {
                        // Lobby full: tell the joiner clearly instead of silently dropping it.
                        let _ = self.sock.send_to(&[TAG_REJECT], from);
                        return;
                    };
                    self.clients[idx].last_seen = self.server_tick; // alive: reset the leave timer
                                                                    // HOST-AUTHORITATIVE movement: queue the input to be re-simulated on the host's
                                                                    // own copy of this client's state (in update()). The client's reported movement
                                                                    // state (_cstate) is NOT trusted - only its inputs are.
                    if seq > self.clients[idx].acked_seq {
                        self.clients[idx].inbox.push_back((seq, blob));
                        self.clients[idx].last_input = blob;
                    }
                    // Owned movement: this client simulates its own body, so its report IS the
                    // truth about where that body is and the host's job is to relay it. Only the
                    // replicated slots are taken; the rest of the blob stays the host's.
                    if self.owned_movement && seq >= self.clients[idx].acked_seq {
                        self.clients[idx].state.s[..sl].copy_from_slice(&cstate[..sl]);
                    }
                    // Relay the client's self-reported metadata, EXCEPT slots the host has taken
                    // authority over (hp/shield) - those keep the host's authoritative value.
                    // The slot index selects across THREE arrays (the incoming
                    // `meta`, the client's `meta_owned` mask, and its live
                    // state); a zip of all three reads worse than the index.
                    #[allow(clippy::needless_range_loop)]
                    for s in 0..META_LEN {
                        if !self.clients[idx].meta_owned[s] {
                            self.clients[idx].state.meta[s] = meta[s];
                        }
                    }
                    self.clients[idx].state.name = name;
                    // The tag is the client's own exact token (its world fingerprint, say). The
                    // host relays it verbatim - it is the client's claim ABOUT itself, and the
                    // point of it is that peers can compare claims byte-for-byte.
                    self.clients[idx].state.tag = tag;
                }
            }
            Some(TAG_MELEE) => {
                let Some((vt, o, f, reach, arc, weapon)) = decode_melee(pkt) else {
                    return;
                };
                let Some(swinger) = self.clients.iter().find(|c| c.addr == from).map(|c| c.id)
                else {
                    return;
                };
                // Clamped to the present: a client claiming a future view tick
                // would be asking the host to rewind forwards.
                let tick = (vt as u64).min(self.server_tick);
                let hits = self
                    .lag
                    .melee_at_tick(o, f, reach, arc, tick, swinger as u64);

                // The nearest goes back for the swinger's hitmarker; every one
                // of them is queued, because a swing that cleaves two enemies has
                // hit two enemies.
                let echo = match hits.first() {
                    Some(h) => (h.entity as i64, contact_point(o, f, h.distance)),
                    None => (-1, [0.0; 3]),
                };
                let _ = self.sock.send_to(&encode_hit(echo.0, echo.1), from);
                for h in &hits {
                    self.server_hits.push(ServerHit {
                        shooter: swinger,
                        victim: h.entity as i64,
                        point: contact_point(o, f, h.distance),
                        weapon,
                    });
                }
            }
            Some(TAG_FIRE) => {
                let Some((vt, o, d, weapon)) = decode_fire(pkt) else {
                    return;
                };
                let Some(shooter) = self.clients.iter().find(|c| c.addr == from).map(|c| c.id)
                else {
                    return;
                };
                let tick = (vt as u64).min(self.server_tick);
                let (id, point) = match self.lag.raycast_at_tick(o, d, tick, shooter as u64) {
                    Some(h) => (
                        h.entity as i64,
                        [
                            o[0] + d[0] * h.distance,
                            o[1] + d[1] * h.distance,
                            o[2] + d[2] * h.distance,
                        ],
                    ),
                    None => (-1, [0.0; 3]),
                };
                // Echo the hit back so the shooter confirms its predicted hitmarker, AND queue
                // it for the host's game to apply authoritative damage to the victim.
                let _ = self.sock.send_to(&encode_hit(id, point), from);
                if id >= 0 {
                    self.server_hits.push(ServerHit {
                        shooter,
                        victim: id,
                        point,
                        weapon,
                    });
                }
                // Announce the SHOT effect (tracer + fire sound) to every machine - hit OR miss,
                // so a remote player's shots are always seen/heard. Endpoint = the hit point, else
                // far along the aim. (The shooter skips its own when rendering - it predicted it.)
                let end = if id >= 0 {
                    point
                } else {
                    [
                        o[0] + d[0] * 120.0,
                        o[1] + d[1] * 120.0,
                        o[2] + d[2] * 120.0,
                    ]
                };
                self.shots_out.push(ShotFx {
                    shooter,
                    o,
                    e: end,
                    weapon,
                });
            }
            Some(TAG_PROJECTILE) => {
                let Some((kind, origin, vel)) = decode_projectile(pkt) else {
                    return;
                };
                let Some(shooter) = self.clients.iter().find(|c| c.addr == from).map(|c| c.id)
                else {
                    return;
                };
                self.server_projectiles.push(ServerProjectile {
                    shooter,
                    kind,
                    origin,
                    vel,
                });
            }
            Some(TAG_LEAVE) => {
                // The client quit: remove it immediately so its slot frees (a bot returns) and it
                // doesn't linger until the timeout.
                self.drop_actors(|c| c.addr == from);
            }
            _ => {}
        }
    }

    fn on_client_packet(&mut self, pkt: &[u8]) {
        if pkt.first().copied() == Some(TAG_REJECT) {
            self.rejected = true; // the host's lobby is full
            return;
        }
        if pkt.first().copied() == Some(TAG_HIT) {
            if let Some((id, p)) = decode_hit(pkt) {
                self.last_hit = (id, p);
                // A real victim = a fresh authoritative confirmation; bump the seq the client
                // watches. Misses (id < 0) update last_hit but don't count as a confirmation.
                if id >= 0 {
                    self.hit_seq = self.hit_seq.wrapping_add(1);
                }
            }
            return;
        }
        if pkt.first().copied() == Some(TAG_WORLD) {
            if let Some((ch, gen, total, offset, vals)) = decode_world(pkt) {
                self.take_world_chunk(ch, gen, total, offset, &vals);
            }
            return;
        }
        if pkt.first().copied() == Some(TAG_OBJECTS) {
            if let Some(objs) = decode_objects(pkt) {
                self.objects = objs; // authoritative crate positions from the host
            }
            return;
        }
        if pkt.first().copied() == Some(TAG_FX) {
            if let Some(fx) = decode_fx(pkt) {
                self.fx = fx; // authoritative drops + in-flight projectiles from the host
            }
            return;
        }
        if pkt.first().copied() == Some(TAG_KILL) {
            if let Some((killer, victim)) = decode_kill(pkt) {
                self.kill_in.push((killer, victim));
            }
            return;
        }
        if pkt.first().copied() == Some(TAG_SHOTFX) {
            if let Some(shots) = decode_shots(pkt) {
                self.shots_in.extend(shots); // accumulated; the game drains them each frame
            }
            return;
        }
        if pkt.first().copied() == Some(TAG_BOOM) {
            if let Some(booms) = decode_booms(pkt) {
                self.booms_in.extend(booms); // accumulated; the game drains them each frame
            }
            return;
        }
        let Some((your_id, acked, tick, stick, players)) = decode_snapshot(pkt) else {
            return;
        };
        self.got_snap = true;
        self.last_snap_tick = self.tick; // freshness for net_connected()
        self.my_id = your_id;
        self.tick = tick;
        self.last_server_tick = stick;
        self.last_snap_players = players.len();
        for (id, st) in players {
            if id == your_id {
                // RECONCILE against the host's authoritative state. Snap the REPLICATED movement
                // slots (0..state_len) to authoritative, but PRESERVE the local-only working slots
                // (state_len..STATE_MAX) - slot 21 there holds the client's OWN physics-body handle,
                // and a full snap would zero it (the snapshot only carries state_len slots), forcing
                // sim_step to re-create the body every reconcile (a body LEAK + perpetually-fresh
                // body). meta/name are authoritative too.
                // The position the camera is currently showing (physics + the error still easing out).
                let shown = [
                    self.pred.s[0] + self.smooth_err[0],
                    self.pred.s[1] + self.smooth_err[1],
                    self.pred.s[2] + self.smooth_err[2],
                ];
                // Owned movement: the host's copy of THIS body is our own report relayed back,
                // so snapping to it and replaying inputs would fight the game for control of a
                // body only the game moves. Metadata and name are still host-authoritative.
                if !self.owned_movement {
                    for i in 0..self.state_len {
                        self.pred.s[i] = st.s[i];
                    }
                }
                self.pred.meta = st.meta;
                self.pred.name = st.name;
                // Drop acked inputs, then REPLAY the still-unacked ones on top of the authoritative
                // base so local prediction stays ahead of the last server snapshot.
                while self
                    .pending
                    .front()
                    .map(|(s, _)| *s <= acked)
                    .unwrap_or(false)
                {
                    self.pending.pop_front();
                }
                // Replay IN PLACE. This used to collect the whole deque into a fresh Vec first
                // (a heap allocation plus a 100-byte-per-entry copy, on every single snapshot)
                // purely to get around borrowing `self` twice; splitting the two fields apart
                // borrows them disjointly and does the identical replay with neither.
                if !self.owned_movement {
                    let Session {
                        pending,
                        pred,
                        sim_fn,
                        sim_env,
                        ..
                    } = &mut *self;
                    for (_, inp) in pending.iter() {
                        run_sim(*sim_fn, *sim_env, &mut pred.s, inp);
                    }
                }
                // Re-base the easing offset so the camera stays exactly where it was this frame, then
                // glides to the freshly reconciled physics position (decayed in update()). A big
                // correction (teleport / respawn) is too far to smooth - snap it.
                // x/y/z across three separate arrays; a triple zip reads worse.
                #[allow(clippy::needless_range_loop)]
                for i in 0..3 {
                    self.smooth_err[i] = shown[i] - self.pred.s[i];
                }
                let m2 = self.smooth_err[0] * self.smooth_err[0]
                    + self.smooth_err[1] * self.smooth_err[1]
                    + self.smooth_err[2] * self.smooth_err[2];
                if m2 > 4.0 {
                    self.smooth_err = [0.0; 3];
                }
            } else {
                let slot = match self.remotes.iter_mut().find(|(rid, _)| *rid == id) {
                    Some((_, r)) => r,
                    None => {
                        self.remotes.push((
                            id,
                            Remote {
                                interp: InterpBuffer::new(INTERP_DELAY),
                                last: st,
                                last_seen: stick,
                            },
                        ));
                        &mut self.remotes.last_mut().unwrap().1
                    }
                };
                slot.interp.push(tick, [st.s[0], st.s[1], st.s[2]]);
                slot.last = st;
                slot.last_seen = stick;
            }
        }
    }

    // --- accessors ---
    pub fn my_id(&self) -> u32 {
        self.my_id
    }
    pub fn is_server(&self) -> bool {
        self.is_server
    }
    pub fn player_count(&self) -> usize {
        self.ids.len()
    }
    pub fn player_id_at(&self, i: usize) -> i64 {
        self.ids.get(i).map(|&id| id as i64).unwrap_or(-1)
    }
    fn player_blob(&self, id: u32) -> (Player, Option<[f32; 3]>) {
        if self.is_server {
            if id == 0 {
                (self.host, None)
            } else if let Some(c) = self.clients.iter().find(|c| c.id == id) {
                (c.state, None)
            } else {
                (Player::spawn(), None)
            }
        } else if id == self.my_id {
            (self.pred, None)
        } else if let Some((_, r)) = self.remotes.iter().find(|(rid, _)| *rid == id) {
            // Sample at the client's render clock `self.tick` - the SAME time base the samples
            // were pushed with (the snapshot's `tick` seconds). Sampling at `last_server_tick`
            // (a tick COUNT, different scale) put render time past every sample, so it clamped to
            // the latest one => remotes teleported between snapshots + froze (slow fall) between.
            (r.last, r.interp.sample(self.tick))
        } else {
            (Player::spawn(), None)
        }
    }
    pub fn px(&self, id: u32) -> f64 {
        let (p, i) = self.player_blob(id);
        i.map(|q| q[0]).unwrap_or(p.s[0]) as f64
    }
    pub fn py(&self, id: u32) -> f64 {
        let (p, i) = self.player_blob(id);
        i.map(|q| q[1]).unwrap_or(p.s[1]) as f64
    }
    pub fn pz(&self, id: u32) -> f64 {
        let (p, i) = self.player_blob(id);
        i.map(|q| q[2]).unwrap_or(p.s[2]) as f64
    }
    pub fn pyaw(&self, id: u32) -> f64 {
        self.player_blob(id).0.s[3] as f64
    }
    /// Read any state float of a player (game-defined fields beyond the transform).
    pub fn state(&self, id: u32, i: usize) -> f64 {
        if i >= STATE_MAX {
            return 0.0;
        }
        self.player_blob(id).0.s[i] as f64
    }
    /// Set the LOCAL player's metadata slot (broadcast next frame).
    pub fn set_meta(&mut self, slot: usize, v: f64) {
        if slot < META_LEN {
            self.local_meta[slot] = v as f32;
        }
    }
    /// Write one slot of the LOCAL player's own replicated state.
    ///
    /// The counterpart to reading `state(id, i)`: a peer publishing where its own body actually
    /// is, rather than leaving that to the registered sim. A game whose movement runs in a
    /// physics world - where a body cannot be re-simulated without its colliders resident - has
    /// no way to express its transform through the sim blob alone, and this is that way.
    ///
    /// Call it BEFORE `send_input`, which is what puts a client's blob on the wire.
    pub fn set_local_state(&mut self, slot: usize, v: f64) {
        if slot >= STATE_MAX {
            return;
        }
        if self.is_server {
            self.host.s[slot] = v as f32;
        } else {
            self.pred.s[slot] = v as f32;
        }
    }

    /// Declare the movement model. EVERY peer in the session must declare the same one, so this
    /// is called at startup, before host/join, and never changed mid-session.
    ///
    /// Off - the default, and what a competitive game wants - the host re-simulates every client
    /// from its inputs and its own state is the truth; clients predict and reconcile. On, every
    /// peer OWNS its own body: it simulates it, publishes it with
    /// [`set_local_state`](Self::set_local_state), and the host relays it to the others. A client
    /// then neither predicts nor reconciles its own body, because there is nothing to predict -
    /// it already knows where it is.
    ///
    /// Owned movement is the right answer when the mover lives in a physics world the host cannot
    /// faithfully re-run for a remote body, and when there is no adversary to cheat - co-op PvE.
    /// It also cannot drift, because a body has exactly one simulator. Combat is unaffected:
    /// hits, health and death stay host-authoritative either way.
    pub fn set_owned_movement(&mut self, on: bool) {
        self.owned_movement = on;
    }

    /// Set the LOCAL player's exact 64-bit tag, replicated verbatim (broadcast next frame).
    ///
    /// Use this, not a meta slot, for anything that must arrive bit-for-bit: a world
    /// fingerprint, a seed, an id, a bitmask. Meta slots are f32 on the wire.
    pub fn set_tag(&mut self, v: u64) {
        self.local_tag = v;
        if self.is_server {
            self.host.tag = v;
        } else {
            self.pred.tag = v;
        }
    }
    /// Read a slot of a player's most recent INPUT - what that player is trying to do.
    ///
    /// The authority needs this for everything that is not movement: opening a door, buying,
    /// reviving. Those are the authority's to perform on behalf of the player who asked, so the
    /// intent has to arrive as intent rather than as a result. Relaying it through the sim's
    /// state blob only worked while the host re-simulated every client, and stopped meaning
    /// anything under owned movement; this reads it straight from the input instead.
    ///
    /// Answers for the local player too, so a game can drive every squad member - local and
    /// remote - through one code path instead of two.
    pub fn player_input(&self, id: u32, i: usize) -> f64 {
        if i >= INPUT_MAX {
            return 0.0;
        }
        let me = if self.is_server { 0 } else { self.my_id };
        if id == me {
            return self.local_input[i] as f64;
        }
        self.clients
            .iter()
            .find(|c| c.id == id)
            .map(|c| c.last_input[i] as f64)
            .unwrap_or(0.0)
    }

    /// Read a player's replicated 64-bit tag. 0 when that player has not set one.
    pub fn tag(&self, id: u32) -> u64 {
        self.player_blob(id).0.tag
    }
    /// Read a player's replicated metadata slot (hp/shield/etc.).
    ///
    /// Slots are f32 on the wire: they carry gameplay scalars (hp, shield, kills), and a value
    /// needing more than 24 bits of mantissa comes back rounded. See [`Session::set_tag`] for
    /// the exact channel.
    pub fn meta(&self, id: u32, slot: usize) -> f64 {
        if slot >= META_LEN {
            return 0.0;
        }
        self.player_blob(id).0.meta[slot] as f64
    }
    /// HOST: override ANY player's replicated metadata slot (e.g. authoritative hp/shield the
    /// host owns for a client). Re-applied each frame AFTER the client's self-report is relayed,
    /// so the host's value wins. The client reads it back as its own meta on the next snapshot.
    pub fn set_player_meta(&mut self, id: u32, slot: usize, v: f64) {
        if slot >= META_LEN || !self.is_server {
            return;
        }
        if id == 0 {
            self.host.meta[slot] = v as f32;
        } else if let Some(c) = self.clients.iter_mut().find(|c| c.id == id) {
            c.state.meta[slot] = v as f32;
            c.meta_owned[slot] = true; // from now on the host owns this slot for this client
        }
    }
    /// Set the LOCAL player's display name (UTF-8 bytes, truncated to NAME_MAX).
    pub fn set_name(&mut self, bytes: &[u8]) {
        self.local_name = [0u8; NAME_MAX];
        let n = bytes.len().min(NAME_MAX);
        self.local_name[..n].copy_from_slice(&bytes[..n]);
    }
    /// Length (bytes) of a player's replicated name.
    pub fn name_len(&self, id: u32) -> i64 {
        let p = self.player_blob(id).0;
        p.name.iter().position(|&b| b == 0).unwrap_or(NAME_MAX) as i64
    }
    /// The `i`-th byte of a player's replicated name (char code), or 0.
    pub fn name_char(&self, id: u32, i: usize) -> i64 {
        if i >= NAME_MAX {
            return 0;
        }
        self.player_blob(id).0.name[i] as i64
    }
    pub fn local_state(&self, i: usize) -> f64 {
        self.state(self.my_id, i)
    }

    // --- LOCAL actors (bots): they live in the SAME `clients` array as networked players (local=true,
    // ids BOT_ID_BASE+i). The host's brain produces their input; everything downstream - the sim step,
    // the spawn/impulse overrides, broadcast, lag-comp - is the shared client path. No separate type. ---
    /// Find local actor `i` (id BOT_ID_BASE+i) in the unified clients array.
    fn local_mut(&mut self, i: usize) -> Option<&mut SClient> {
        let id = BOT_ID_BASE + i as u32;
        self.clients.iter_mut().find(|c| c.local && c.id == id)
    }
    /// Declare how many local actors the host owns: add/remove local SClients so there are exactly
    /// `n` (ids BOT_ID_BASE+0..n) alongside the networked clients in the one array.
    pub fn set_bot_count(&mut self, n: usize) {
        self.bot_count = n;
        // A retired bot slot is a departure like any other (and bot ids ARE reused, so a stale
        // delta baseline would also make the next bot in that slot look "unchanged").
        self.drop_actors(|c| c.local && ((c.id - BOT_ID_BASE) as usize) >= n);
        for i in 0..n {
            let id = BOT_ID_BASE + i as u32;
            if !self.clients.iter().any(|c| c.local && c.id == id) {
                self.clients.push(SClient {
                    addr: std::net::SocketAddr::from(([0, 0, 0, 0], 0)),
                    local: true,
                    alive: true,
                    id,
                    state: Player::spawn(),
                    inbox: VecDeque::new(),
                    last_input: [0.0; INPUT_MAX],
                    acked_seq: 0,
                    last_sent: std::collections::HashMap::new(),
                    meta_owned: [false; META_LEN],
                    last_seen: self.server_tick,
                    respawn_pos: [0.0; 3],
                    impulse: [0.0; 3],
                    respawn_pending: false,
                });
            }
        }
    }
    pub fn bot_count(&self) -> usize {
        self.bot_count
    }
    /// Seed local actor `i`'s full sim STATE from the game's blob (incl. the phys3d body handle in
    /// slot 21), so the netcode steps the SAME body the game made. Called at spawn + respawn.
    pub fn set_bot_state(&mut self, i: usize, state: &[f32]) {
        let n = state.len().min(STATE_MAX);
        if let Some(c) = self.local_mut(i) {
            c.state.s[..n].copy_from_slice(&state[..n]);
        }
    }
    /// Mark local actor `i` alive/dead: a dead one is not sim-stepped (corpse stays put).
    pub fn set_bot_alive(&mut self, i: usize, alive: bool) {
        if let Some(c) = self.local_mut(i) {
            c.alive = alive;
        }
    }
    /// Push local actor `i`'s INPUT into its inbox - the SAME queue a networked client's inputs land
    /// in, drained by the SAME update loop. One per frame (clear any stale one so a hitch can't pile).
    pub fn set_bot_input(&mut self, i: usize, inp: &[f32]) {
        let mut blob = [0.0f32; INPUT_MAX];
        let n = inp.len().min(INPUT_MAX);
        blob[..n].copy_from_slice(&inp[..n]);
        if let Some(c) = self.local_mut(i) {
            c.inbox.clear();
            let seq = c.acked_seq.wrapping_add(1);
            c.inbox.push_back((seq, blob));
        }
    }
    /// Set local actor `i`'s transform - seeds where it starts before its first sim.
    pub fn set_bot(&mut self, i: usize, x: f64, y: f64, z: f64, yaw: f64) {
        if let Some(c) = self.local_mut(i) {
            c.state.s[0] = x as f32;
            c.state.s[1] = y as f32;
            c.state.s[2] = z as f32;
            c.state.s[3] = yaw as f32;
        }
    }
    /// Set local actor `i`'s replicated metadata slot (hp/shield/oc), same channel as humans.
    pub fn set_bot_meta(&mut self, i: usize, slot: usize, v: f64) {
        if let Some(c) = self.local_mut(i) {
            if slot < META_LEN {
                c.state.meta[slot] = v as f32;
            }
        }
    }
    /// Set local actor `i`'s display name (UTF-8 bytes, truncated to NAME_MAX).
    pub fn set_bot_name(&mut self, i: usize, bytes: &[u8]) {
        let n = bytes.len().min(NAME_MAX);
        if let Some(c) = self.local_mut(i) {
            c.state.name = [0u8; NAME_MAX];
            c.state.name[..n].copy_from_slice(&bytes[..n]);
        }
    }

    // --- world state: the host publishes an array; clients read it whole or not at all ---

    /// HOST: set the length of world array `ch` (entries beyond the old length are 0).
    pub fn set_world_len(&mut self, ch: usize, n: usize) {
        if !self.is_server || ch >= WORLD_CH {
            return;
        }
        self.world[ch].resize(n.min(WORLD_MAX), 0.0);
    }
    /// HOST: write one entry. Out-of-range indices are ignored, not silently resized: a write
    /// past the end is a bug in the caller's layout, and growing behind its back would hide it.
    pub fn set_world(&mut self, ch: usize, i: usize, v: f64) {
        if !self.is_server || ch >= WORLD_CH {
            return;
        }
        if let Some(slot) = self.world[ch].get_mut(i) {
            *slot = v as f32;
        }
    }
    /// Length of world array `ch` as this peer knows it. On a client this is 0 until a COMPLETE
    /// generation has arrived, so a game can use it as the "do I have this yet?" question without
    /// a second flag.
    pub fn world_len(&self, ch: usize) -> usize {
        self.world.get(ch).map(|w| w.len()).unwrap_or(0)
    }
    /// Read one entry; 0 outside the array.
    pub fn world(&self, ch: usize, i: usize) -> f64 {
        self.world
            .get(ch)
            .and_then(|w| w.get(i))
            .copied()
            .unwrap_or(0.0) as f64
    }
    /// How many complete generations of `ch` this peer has adopted. A client watches this to
    /// notice "it changed" without diffing the array itself.
    pub fn world_gen(&self, ch: usize) -> u32 {
        self.world_gen.get(ch).copied().unwrap_or(0)
    }

    /// CLIENT: fold one chunk into the generation being assembled, publishing it once whole.
    fn take_world_chunk(&mut self, ch: usize, gen: u32, total: usize, offset: usize, vals: &[f32]) {
        if ch >= WORLD_CH {
            return;
        }
        if gen != self.world_stage_gen[ch] || self.world_stage[ch].len() != total {
            self.world_stage_gen[ch] = gen;
            self.world_stage[ch] = vec![0.0; total];
            self.world_stage_got[ch] = 0;
        }
        let end = (offset + vals.len()).min(total);
        self.world_stage[ch][offset..end].copy_from_slice(&vals[..end - offset]);
        let chunk = offset / WORLD_CHUNK;
        if chunk < 64 {
            self.world_stage_got[ch] |= 1u64 << chunk;
        }
        let want = total.div_ceil(WORLD_CHUNK);
        let full = if want == 0 {
            0
        } else if want >= 64 {
            u64::MAX
        } else {
            (1u64 << want) - 1
        };
        if self.world_stage_got[ch] == full {
            self.world[ch] = self.world_stage[ch].clone();
            self.world_gen[ch] = gen;
        }
    }

    // --- world objects: host writes + replicates; clients read ---
    //
    // The channel for anything server-owned that is not a player - a crate, or a
    // boss. Nobody predicts these: one machine decides what they are doing and
    // every other machine is told, which is what makes a boss's telegraph the
    // same telegraph on every screen.
    pub fn set_object_count(&mut self, n: usize) {
        if n > self.objects.len() {
            self.objects.resize(n, blank_object());
        } else {
            // Retiring a crate is a departure too: drop its lag-comp ring, or its last recorded
            // sphere stays forever, both as memory and as a phantom blocker rewound shots hit.
            // Empty (so free) on the overwhelmingly common frame where the count is unchanged.
            for i in n..self.objects.len() {
                self.lag.remove(OBJ_ID_BASE + i as u64);
            }
            self.objects.truncate(n);
        }
    }
    pub fn set_object(&mut self, i: usize, x: f64, y: f64, z: f64) {
        // position only - leaves the orientation (set separately via set_object_rot) intact
        if let Some(o) = self.objects.get_mut(i) {
            o[0] = x as f32;
            o[1] = y as f32;
            o[2] = z as f32;
        }
    }
    pub fn set_object_rot(&mut self, i: usize, qx: f64, qy: f64, qz: f64, qw: f64) {
        if let Some(o) = self.objects.get_mut(i) {
            o[3] = qx as f32;
            o[4] = qy as f32;
            o[5] = qz as f32;
            o[6] = qw as f32;
        }
    }
    pub fn set_object_vel(&mut self, i: usize, vx: f64, vy: f64, vz: f64) {
        // Linear velocity (slots 7..10) - replicated so the client drives its crate at the SAME
        // velocity the host's body has, so it tracks a flung box exactly instead of lerp-trailing it.
        if let Some(o) = self.objects.get_mut(i) {
            o[7] = vx as f32;
            o[8] = vy as f32;
            o[9] = vz as f32;
        }
    }
    pub fn object_vel(&self, i: usize, axis: usize) -> f64 {
        self.objects
            .get(i)
            .map(|o| o[7 + axis.min(2)] as f64)
            .unwrap_or(0.0)
    }
    /// Size this object's lag-compensation collider: a vertical capsule of
    /// `radius` and `half_h` (0 = a sphere, which is what a crate is).
    ///
    /// A boss is not crate-sized. Leaving every object at the default meant a
    /// swing had to reach the centre of something two metres tall to touch it,
    /// so hits that visibly connected did nothing.
    pub fn set_object_size(&mut self, i: usize, radius: f64, half_h: f64) {
        if let Some(o) = self.objects.get_mut(i) {
            o[OBJ_COLLIDER] = (radius as f32).max(0.0);
            o[OBJ_COLLIDER + 1] = (half_h as f32).max(0.0);
        }
    }

    /// Write one of this object's game-state floats.
    ///
    /// What the slots mean is the game's business - for a boss, which attack is
    /// out and how far into it - exactly as `net_set_local_state` leaves a
    /// player's state to the game. Replicated with the pose, so every peer reads
    /// the same value for the same tick.
    pub fn set_object_state(&mut self, i: usize, slot: usize, v: f64) {
        if slot >= OBJ_STATE_LEN {
            return;
        }
        if let Some(o) = self.objects.get_mut(i) {
            o[OBJ_STATE + slot] = v as f32;
        }
    }

    pub fn object_state(&self, i: usize, slot: usize) -> f64 {
        if slot >= OBJ_STATE_LEN {
            return 0.0;
        }
        self.objects
            .get(i)
            .map(|o| o[OBJ_STATE + slot] as f64)
            .unwrap_or(0.0)
    }

    pub fn object_count(&self) -> usize {
        self.objects.len()
    }
    pub fn object_pos(&self, i: usize, axis: usize) -> f64 {
        self.objects
            .get(i)
            .map(|o| o[axis.min(2)] as f64)
            .unwrap_or(0.0)
    }
    /// Orientation component: comp 0..3 = qx,qy,qz,qw. Defaults to identity (qw = 1) if absent.
    pub fn object_rot(&self, i: usize, comp: usize) -> f64 {
        let c = comp.min(3);
        self.objects
            .get(i)
            .map(|o| o[3 + c] as f64)
            .unwrap_or(if c == 3 { 1.0 } else { 0.0 })
    }

    // --- transient visuals (drops + projectiles): host writes + replicates; clients read ---
    pub fn set_fx_count(&mut self, n: usize) {
        if n > self.fx.len() {
            self.fx.resize(n, [0.0; 4]);
        } else {
            self.fx.truncate(n);
        }
    }
    pub fn set_fx(&mut self, i: usize, x: f64, y: f64, z: f64, kind: f64) {
        if let Some(f) = self.fx.get_mut(i) {
            *f = [x as f32, y as f32, z as f32, kind as f32];
        }
    }
    pub fn fx_count(&self) -> usize {
        self.fx.len()
    }
    pub fn fx_field(&self, i: usize, field: usize) -> f64 {
        self.fx
            .get(i)
            .map(|f| f[field.min(3)] as f64)
            .unwrap_or(0.0)
    }

    // --- host: validated client shots awaiting authoritative damage (drained per frame) ---
    pub fn server_hit_count(&self) -> usize {
        self.server_hits.len()
    }
    pub fn server_hit_shooter(&self, i: usize) -> i64 {
        self.server_hits
            .get(i)
            .map(|h| h.shooter as i64)
            .unwrap_or(-1)
    }
    pub fn server_hit_victim(&self, i: usize) -> i64 {
        self.server_hits.get(i).map(|h| h.victim).unwrap_or(-1)
    }
    pub fn server_hit_weapon(&self, i: usize) -> i64 {
        self.server_hits
            .get(i)
            .map(|h| h.weapon as i64)
            .unwrap_or(0)
    }
    pub fn server_hit_x(&self, i: usize) -> f64 {
        self.server_hits
            .get(i)
            .map(|h| h.point[0] as f64)
            .unwrap_or(0.0)
    }
    pub fn server_hit_y(&self, i: usize) -> f64 {
        self.server_hits
            .get(i)
            .map(|h| h.point[1] as f64)
            .unwrap_or(0.0)
    }
    pub fn server_hit_z(&self, i: usize) -> f64 {
        self.server_hits
            .get(i)
            .map(|h| h.point[2] as f64)
            .unwrap_or(0.0)
    }
    /// The host game calls this after draining the queue each frame.
    pub fn clear_server_hits(&mut self) {
        self.server_hits.clear();
    }

    // --- host: client projectile launches awaiting simulation + authoritative damage ---
    pub fn server_projectile_count(&self) -> usize {
        self.server_projectiles.len()
    }
    pub fn server_projectile_shooter(&self, i: usize) -> i64 {
        self.server_projectiles
            .get(i)
            .map(|p| p.shooter as i64)
            .unwrap_or(-1)
    }
    pub fn server_projectile_kind(&self, i: usize) -> i64 {
        self.server_projectiles
            .get(i)
            .map(|p| p.kind as i64)
            .unwrap_or(0)
    }
    pub fn server_projectile_origin(&self, i: usize, axis: usize) -> f64 {
        self.server_projectiles
            .get(i)
            .map(|p| p.origin[axis.min(2)] as f64)
            .unwrap_or(0.0)
    }
    pub fn server_projectile_vel(&self, i: usize, axis: usize) -> f64 {
        self.server_projectiles
            .get(i)
            .map(|p| p.vel[axis.min(2)] as f64)
            .unwrap_or(0.0)
    }
    pub fn clear_server_projectiles(&mut self) {
        self.server_projectiles.clear();
    }

    // --- kill events: host announces, clients consume (kill confirm only, never hits) ---
    /// Host: announce an authoritative kill (killer + victim net ids), broadcast next frame.
    pub fn push_kill(&mut self, killer: u32, victim: u32) {
        self.kill_out.push((killer, victim));
    }
    /// Client: how many kill events arrived since the last drain.
    pub fn kill_count(&self) -> usize {
        self.kill_in.len()
    }
    pub fn kill_killer(&self, i: usize) -> i64 {
        self.kill_in.get(i).map(|k| k.0 as i64).unwrap_or(-1)
    }
    pub fn kill_victim(&self, i: usize) -> i64 {
        self.kill_in.get(i).map(|k| k.1 as i64).unwrap_or(-1)
    }
    /// Client: the game calls this after rendering the kill events this frame.
    pub fn clear_kills(&mut self) {
        self.kill_in.clear();
    }

    // --- shot effects: host announces every shot; clients draw the tracer + play the sound ---
    /// Host: announce a shot (net-id shooter, origin, endpoint, weapon), broadcast this frame.
    // One argument per field of the wire record this pushes; grouping them
    // would only move the same list one level out.
    #[allow(clippy::too_many_arguments)]
    pub fn push_shot(
        &mut self,
        shooter: u32,
        ox: f64,
        oy: f64,
        oz: f64,
        ex: f64,
        ey: f64,
        ez: f64,
        weapon: i64,
    ) {
        self.shots_out.push(ShotFx {
            shooter,
            o: [ox as f32, oy as f32, oz as f32],
            e: [ex as f32, ey as f32, ez as f32],
            weapon: weapon as u8,
        });
    }
    // Read accessors source from shots_out on the HOST (it fills + renders + broadcasts its own
    // list) and shots_in on a CLIENT (it renders the received list) - so the game render code is
    // identical on both.
    fn shots_view(&self) -> &[ShotFx] {
        if self.is_server {
            &self.shots_out
        } else {
            &self.shots_in
        }
    }
    /// How many shot effects to render this frame.
    pub fn shot_count(&self) -> usize {
        self.shots_view().len()
    }
    pub fn shot_shooter(&self, i: usize) -> i64 {
        self.shots_view()
            .get(i)
            .map(|s| s.shooter as i64)
            .unwrap_or(-1)
    }
    /// field 0-2 = origin x/y/z, 3-5 = endpoint x/y/z.
    pub fn shot_field(&self, i: usize, field: usize) -> f64 {
        self.shots_view()
            .get(i)
            .map(|s| if field < 3 { s.o[field] } else { s.e[(field - 3).min(2)] } as f64)
            .unwrap_or(0.0)
    }
    pub fn shot_weapon(&self, i: usize) -> i64 {
        self.shots_view()
            .get(i)
            .map(|s| s.weapon as i64)
            .unwrap_or(0)
    }
    /// End of frame: the HOST broadcasts this frame's shots to clients then clears; a CLIENT just
    /// clears the rendered batch. Called once per frame after the game has drawn the shot effects.
    pub fn flush_shots(&mut self) {
        if self.is_server {
            if !self.shots_out.is_empty() {
                let spkt = encode_shots(&self.shots_out);
                for c in &self.clients {
                    let _ = self.sock.send_to(&spkt, c.addr);
                }
                self.shots_out.clear();
            }
        } else {
            self.shots_in.clear();
        }
    }

    // --- explosion events: host announces every detonation; all machines render others' blasts ---
    /// Host: announce an explosion (the net id that caused it, world point, intensity).
    pub fn push_boom(&mut self, source: u32, x: f64, y: f64, z: f64, intensity: f64) {
        self.booms_out.push(Boom {
            source,
            p: [x as f32, y as f32, z as f32],
            intensity: intensity as f32,
        });
    }
    fn booms_view(&self) -> &[Boom] {
        if self.is_server {
            &self.booms_out
        } else {
            &self.booms_in
        }
    }
    pub fn boom_count(&self) -> usize {
        self.booms_view().len()
    }
    pub fn boom_source(&self, i: usize) -> i64 {
        self.booms_view()
            .get(i)
            .map(|b| b.source as i64)
            .unwrap_or(-1)
    }
    /// field 0-2 = point x/y/z, 3 = intensity.
    pub fn boom_field(&self, i: usize, field: usize) -> f64 {
        self.booms_view()
            .get(i)
            .map(|b| if field < 3 { b.p[field] } else { b.intensity } as f64)
            .unwrap_or(0.0)
    }
    /// End of frame: the HOST broadcasts this frame's booms then clears; a CLIENT clears its batch.
    pub fn flush_booms(&mut self) {
        if self.is_server {
            if !self.booms_out.is_empty() {
                let bpkt = encode_booms(&self.booms_out);
                for c in &self.clients {
                    let _ = self.sock.send_to(&bpkt, c.addr);
                }
                self.booms_out.clear();
            }
        } else {
            self.booms_in.clear();
        }
    }
}

// --- wire format (big-endian) ---

fn put_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_be_bytes());
}
fn put_f32(b: &mut Vec<u8>, v: f32) {
    b.extend_from_slice(&v.to_be_bytes());
}
fn put_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_be_bytes());
}
fn rd_u64(b: &[u8], o: usize) -> u64 {
    u64::from_be_bytes([
        b[o],
        b[o + 1],
        b[o + 2],
        b[o + 3],
        b[o + 4],
        b[o + 5],
        b[o + 6],
        b[o + 7],
    ])
}
fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_be_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn rd_f32(b: &[u8], o: usize) -> f32 {
    f32::from_be_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

fn state_differs(a: &[f32; STATE_MAX], b: &[f32; STATE_MAX], len: usize) -> bool {
    (0..len).any(|i| (a[i] - b[i]).abs() > 1e-3)
}
fn meta_differs(a: &[f32; META_LEN], b: &[f32; META_LEN]) -> bool {
    (0..META_LEN).any(|i| (a[i] - b[i]).abs() > 1e-3)
}

#[allow(clippy::too_many_arguments)]
fn encode_input(
    seq: u32,
    blob: &InputBlob,
    len: usize,
    meta: &[f32; META_LEN],
    name: &[u8; NAME_MAX],
    state: &[f32; STATE_MAX],
    slen: usize,
    tag: u64,
) -> Vec<u8> {
    let mut b = Vec::with_capacity(13 + len * 4 + META_LEN * 4 + NAME_MAX + slen * 4);
    b.push(TAG_INPUT);
    put_u32(&mut b, seq);
    for v in blob.iter().take(len) {
        put_f32(&mut b, *v);
    }
    for v in meta.iter() {
        put_f32(&mut b, *v);
    }
    b.extend_from_slice(name);
    // The client's PREDICTED movement state (the replicated slots). Movement is client-predicted
    // and the host trusts this (it can't re-simulate a remote body in its own physics world), so
    // the guest moves exactly like the local player. Combat (hits/hp) stays host-authoritative.
    for v in state.iter().take(slen) {
        put_f32(&mut b, *v);
    }
    put_u64(&mut b, tag);
    b
}
/// One decoded client->server input packet, in the order [`encode_input`] wrote
/// it: the input sequence number, the input blob, the client's self-reported
/// metadata, its display name, and its own predicted movement state (which the
/// host does NOT trust - see `on_server_packet`), and its exact 64-bit tag.
type DecodedInput = (
    u32,
    InputBlob,
    [f32; META_LEN],
    [u8; NAME_MAX],
    [f32; STATE_MAX],
    u64,
);

fn decode_input(b: &[u8], len: usize, slen: usize) -> Option<DecodedInput> {
    if b.len() < 13 + len * 4 + META_LEN * 4 + NAME_MAX + slen * 4 || b[0] != TAG_INPUT {
        return None;
    }
    let seq = rd_u32(b, 1);
    let mut blob = [0.0f32; INPUT_MAX];
    // The index IS the wire offset here, and `blob[i]` asserts loudly that the
    // sender's `len` really is within INPUT_MAX (`set_sim` clamps it); an
    // iterator with `.take(len)` would silently decode a short blob instead.
    #[allow(clippy::needless_range_loop)]
    for i in 0..len {
        blob[i] = rd_f32(b, 5 + i * 4);
    }
    let mut meta = [0.0f32; META_LEN];
    for (i, slot) in meta.iter_mut().enumerate() {
        *slot = rd_f32(b, 5 + len * 4 + i * 4);
    }
    let no = 5 + len * 4 + META_LEN * 4;
    let mut name = [0u8; NAME_MAX];
    name.copy_from_slice(&b[no..no + NAME_MAX]);
    let so = no + NAME_MAX;
    let mut state = [0.0f32; STATE_MAX];
    // Same as `blob` above: `state[i]` is the bounds check on the sender's `slen`.
    #[allow(clippy::needless_range_loop)]
    for i in 0..slen {
        state[i] = rd_f32(b, so + i * 4);
    }
    let tag = rd_u64(b, so + slen * 4);
    Some((seq, blob, meta, name, state, tag))
}

fn encode_snapshot(
    your_id: u32,
    acked: u32,
    tick: f32,
    stick: u32,
    slen: usize,
    players: &[(u32, Player)],
) -> Vec<u8> {
    let mut b = Vec::with_capacity(19 + players.len() * (12 + (slen + META_LEN) * 4 + NAME_MAX));
    b.push(TAG_SNAPSHOT);
    put_u32(&mut b, your_id);
    put_u32(&mut b, acked);
    put_f32(&mut b, tick);
    put_u32(&mut b, stick);
    b.extend_from_slice(&(players.len() as u16).to_be_bytes());
    b.push(slen as u8);
    for (id, p) in players {
        put_u32(&mut b, *id);
        for i in 0..slen {
            put_f32(&mut b, p.s[i]);
        }
        for i in 0..META_LEN {
            put_f32(&mut b, p.meta[i]);
        }
        b.extend_from_slice(&p.name);
        put_u64(&mut b, p.tag);
    }
    b
}
/// One decoded server->client snapshot, in the order [`encode_snapshot`] wrote
/// it: the receiver's own net id, the input sequence the server has acked, the
/// simulation time, the server tick, and every replicated player it carries
/// (each keyed by net id).
type DecodedSnapshot = (u32, u32, f32, u32, Vec<(u32, Player)>);

fn decode_snapshot(b: &[u8]) -> Option<DecodedSnapshot> {
    if b.len() < 20 || b[0] != TAG_SNAPSHOT {
        return None;
    }
    let your_id = rd_u32(b, 1);
    let acked = rd_u32(b, 5);
    let tick = rd_f32(b, 9);
    let stick = rd_u32(b, 13);
    let count = u16::from_be_bytes([b[17], b[18]]) as usize;
    let slen = (b[19] as usize).min(STATE_MAX);
    let stride = 12 + (slen + META_LEN) * 4 + NAME_MAX;
    let mut players = Vec::with_capacity(count);
    let mut o = 20;
    for _ in 0..count {
        if o + stride > b.len() {
            break;
        }
        let id = rd_u32(b, o);
        let mut p = Player::spawn();
        for i in 0..slen {
            p.s[i] = rd_f32(b, o + 4 + i * 4);
        }
        for i in 0..META_LEN {
            p.meta[i] = rd_f32(b, o + 4 + slen * 4 + i * 4);
        }
        let no = o + 4 + (slen + META_LEN) * 4;
        p.name.copy_from_slice(&b[no..no + NAME_MAX]);
        p.tag = rd_u64(b, no + NAME_MAX);
        players.push((id, p));
        o += stride;
    }
    Some((your_id, acked, tick, stick, players))
}

fn encode_fx(fx: &[[f32; 4]]) -> Vec<u8> {
    let mut b = Vec::with_capacity(3 + fx.len() * 16);
    b.push(TAG_FX);
    b.extend_from_slice(&(fx.len() as u16).to_be_bytes());
    for f in fx {
        for v in f {
            put_f32(&mut b, *v);
        }
    }
    b
}
fn decode_fx(b: &[u8]) -> Option<Vec<[f32; 4]>> {
    if b.len() < 3 || b[0] != TAG_FX {
        return None;
    }
    let count = u16::from_be_bytes([b[1], b[2]]) as usize;
    let mut fx = Vec::with_capacity(count);
    let mut o = 3;
    for _ in 0..count {
        if o + 16 > b.len() {
            break;
        }
        fx.push([
            rd_f32(b, o),
            rd_f32(b, o + 4),
            rd_f32(b, o + 8),
            rd_f32(b, o + 12),
        ]);
        o += 16;
    }
    Some(fx)
}
/// One chunk of the world-state array: which generation, how long the whole array is, where this
/// piece starts, and the piece itself.
fn encode_world(ch: usize, gen: u32, total: usize, offset: usize, vals: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(12 + vals.len() * 4);
    b.push(TAG_WORLD);
    b.push(ch as u8);
    put_u32(&mut b, gen);
    b.extend_from_slice(&(total as u16).to_be_bytes());
    b.extend_from_slice(&(offset as u16).to_be_bytes());
    b.extend_from_slice(&(vals.len() as u16).to_be_bytes());
    for v in vals {
        put_f32(&mut b, *v);
    }
    b
}
/// `(channel, generation, total length, offset, values)` as [`encode_world`] wrote it.
type DecodedWorld = (usize, u32, usize, usize, Vec<f32>);

fn decode_world(b: &[u8]) -> Option<DecodedWorld> {
    if b.len() < 12 || b[0] != TAG_WORLD {
        return None;
    }
    let ch = b[1] as usize;
    let gen = rd_u32(b, 2);
    let total = u16::from_be_bytes([b[6], b[7]]) as usize;
    let offset = u16::from_be_bytes([b[8], b[9]]) as usize;
    let count = u16::from_be_bytes([b[10], b[11]]) as usize;
    if ch >= WORLD_CH || total > WORLD_MAX || offset + count > total || 12 + count * 4 > b.len() {
        return None;
    }
    let vals = (0..count).map(|i| rd_f32(b, 12 + i * 4)).collect();
    Some((ch, gen, total, offset, vals))
}

fn encode_objects(objs: &[[f32; OBJ_LEN]]) -> Vec<u8> {
    let mut b = Vec::with_capacity(3 + objs.len() * OBJ_BYTES);
    b.push(TAG_OBJECTS);
    b.extend_from_slice(&(objs.len() as u16).to_be_bytes());
    for o in objs {
        for v in o {
            put_f32(&mut b, *v);
        }
    }
    b
}
fn decode_objects(b: &[u8]) -> Option<Vec<[f32; OBJ_LEN]>> {
    if b.len() < 3 || b[0] != TAG_OBJECTS {
        return None;
    }
    let count = u16::from_be_bytes([b[1], b[2]]) as usize;
    let mut objs = Vec::with_capacity(count);
    let mut at = 3;
    for _ in 0..count {
        if at + OBJ_BYTES > b.len() {
            break;
        }
        // Read by the named length rather than as an unrolled list: widening the
        // layout must not mean remembering to add another `rd_f32` down here.
        let mut o = [0.0f32; OBJ_LEN];
        for (k, slot) in o.iter_mut().enumerate() {
            *slot = rd_f32(b, at + k * 4);
        }
        objs.push(o);
        at += OBJ_BYTES;
    }
    Some(objs)
}
fn encode_projectile(kind: u8, o: [f32; 3], v: [f32; 3]) -> Vec<u8> {
    let mut b = Vec::with_capacity(26);
    b.push(TAG_PROJECTILE);
    b.push(kind);
    for x in o.iter().chain(v.iter()) {
        put_f32(&mut b, *x);
    }
    b
}
fn decode_projectile(b: &[u8]) -> Option<(u8, [f32; 3], [f32; 3])> {
    if b.len() < 26 || b[0] != TAG_PROJECTILE {
        return None;
    }
    let kind = b[1];
    let o = [rd_f32(b, 2), rd_f32(b, 6), rd_f32(b, 10)];
    let v = [rd_f32(b, 14), rd_f32(b, 18), rd_f32(b, 22)];
    Some((kind, o, v))
}
fn encode_kill(killer: u32, victim: u32) -> Vec<u8> {
    let mut b = Vec::with_capacity(9);
    b.push(TAG_KILL);
    put_u32(&mut b, killer);
    put_u32(&mut b, victim);
    b
}
fn decode_kill(b: &[u8]) -> Option<(u32, u32)> {
    if b.len() < 9 || b[0] != TAG_KILL {
        return None;
    }
    Some((rd_u32(b, 1), rd_u32(b, 5)))
}
fn encode_shots(shots: &[ShotFx]) -> Vec<u8> {
    // tag + u16 count, then per shot: u32 shooter, 6*f32 (o,e), u8 weapon = 29 bytes.
    let mut b = Vec::with_capacity(3 + shots.len() * 29);
    b.push(TAG_SHOTFX);
    b.extend_from_slice(&(shots.len() as u16).to_be_bytes());
    for s in shots {
        put_u32(&mut b, s.shooter);
        for v in s.o.iter().chain(s.e.iter()) {
            put_f32(&mut b, *v);
        }
        b.push(s.weapon);
    }
    b
}
fn decode_shots(b: &[u8]) -> Option<Vec<ShotFx>> {
    if b.len() < 3 || b[0] != TAG_SHOTFX {
        return None;
    }
    let count = u16::from_be_bytes([b[1], b[2]]) as usize;
    let mut shots = Vec::with_capacity(count);
    let mut o = 3;
    for _ in 0..count {
        if o + 29 > b.len() {
            break;
        }
        shots.push(ShotFx {
            shooter: rd_u32(b, o),
            o: [rd_f32(b, o + 4), rd_f32(b, o + 8), rd_f32(b, o + 12)],
            e: [rd_f32(b, o + 16), rd_f32(b, o + 20), rd_f32(b, o + 24)],
            weapon: b[o + 28],
        });
        o += 29;
    }
    Some(shots)
}
fn encode_booms(booms: &[Boom]) -> Vec<u8> {
    // tag + u16 count, then per boom: u32 source, 4*f32 (point xyz + intensity) = 20 bytes.
    let mut b = Vec::with_capacity(3 + booms.len() * 20);
    b.push(TAG_BOOM);
    b.extend_from_slice(&(booms.len() as u16).to_be_bytes());
    for bm in booms {
        put_u32(&mut b, bm.source);
        for v in bm.p.iter() {
            put_f32(&mut b, *v);
        }
        put_f32(&mut b, bm.intensity);
    }
    b
}
fn decode_booms(b: &[u8]) -> Option<Vec<Boom>> {
    if b.len() < 3 || b[0] != TAG_BOOM {
        return None;
    }
    let count = u16::from_be_bytes([b[1], b[2]]) as usize;
    let mut booms = Vec::with_capacity(count);
    let mut o = 3;
    for _ in 0..count {
        if o + 20 > b.len() {
            break;
        }
        booms.push(Boom {
            source: rd_u32(b, o),
            p: [rd_f32(b, o + 4), rd_f32(b, o + 8), rd_f32(b, o + 12)],
            intensity: rd_f32(b, o + 16),
        });
        o += 20;
    }
    Some(booms)
}
fn objects_differ(a: &[[f32; OBJ_LEN]], b: &[[f32; OBJ_LEN]]) -> bool {
    if a.len() != b.len() {
        return true;
    }
    // Every slot, not just the pose.
    //
    // Orientation counts because a tumbling crate rotates while barely moving.
    // Game state counts for a sharper reason: a boss winding up does not move at
    // all, so comparing only the pose would suppress the packet that carries its
    // phase, and every other machine would show a statue until it stepped. The
    // telegraph is the state, not the position.
    a.iter()
        .zip(b.iter())
        .any(|(x, y)| (0..OBJ_LEN).any(|i| (x[i] - y[i]).abs() > 1e-3))
}

fn encode_fire(view_tick: u32, o: [f32; 3], d: [f32; 3], weapon: u8) -> Vec<u8> {
    let mut b = Vec::with_capacity(30);
    b.push(TAG_FIRE);
    put_u32(&mut b, view_tick);
    for v in o.iter().chain(d.iter()) {
        put_f32(&mut b, *v);
    }
    b.push(weapon); // the shooter's weapon, so the host computes damage game-side
    b
}
fn decode_fire(b: &[u8]) -> Option<(u32, [f32; 3], [f32; 3], u8)> {
    if b.len() < 30 || b[0] != TAG_FIRE {
        return None;
    }
    let vt = rd_u32(b, 1);
    let o = [rd_f32(b, 5), rd_f32(b, 9), rd_f32(b, 13)];
    let d = [rd_f32(b, 17), rd_f32(b, 21), rd_f32(b, 25)];
    let weapon = b[29];
    Some((vt, o, d, weapon))
}
/// Where a swing met its target, for the hitmarker.
///
/// Along the facing at the reported distance. That distance is measured to the
/// capsule's surface, so this lands on the body rather than inside it - which is
/// what a hit spark wants, and what a point taken from the target's centre would
/// get wrong on anything large.
fn contact_point(o: [f32; 3], f: [f32; 3], distance: f32) -> [f32; 3] {
    let len = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
    if len <= 1e-6 {
        return o;
    }
    [
        o[0] + f[0] / len * distance,
        o[1] + f[1] / len * distance,
        o[2] + f[2] / len * distance,
    ]
}

fn encode_melee(
    view_tick: u32,
    o: [f32; 3],
    f: [f32; 3],
    reach: f32,
    arc: f32,
    weapon: u8,
) -> Vec<u8> {
    let mut b = Vec::with_capacity(38);
    b.push(TAG_MELEE);
    put_u32(&mut b, view_tick);
    for v in o.iter().chain(f.iter()) {
        put_f32(&mut b, *v);
    }
    put_f32(&mut b, reach);
    put_f32(&mut b, arc);
    b.push(weapon);
    b
}

fn decode_melee(b: &[u8]) -> Option<(u32, [f32; 3], [f32; 3], f32, f32, u8)> {
    if b.len() < 38 || b[0] != TAG_MELEE {
        return None;
    }
    let vt = rd_u32(b, 1);
    let o = [rd_f32(b, 5), rd_f32(b, 9), rd_f32(b, 13)];
    let f = [rd_f32(b, 17), rd_f32(b, 21), rd_f32(b, 25)];
    let reach = rd_f32(b, 29);
    let arc = rd_f32(b, 33);
    Some((vt, o, f, reach, arc, b[37]))
}

fn encode_hit(id: i64, p: [f32; 3]) -> Vec<u8> {
    let mut b = Vec::with_capacity(17);
    b.push(TAG_HIT);
    b.extend_from_slice(&(id as i32).to_be_bytes());
    for v in p {
        put_f32(&mut b, v);
    }
    b
}
fn decode_hit(b: &[u8]) -> Option<(i64, [f32; 3])> {
    if b.len() < 17 || b[0] != TAG_HIT {
        return None;
    }
    let id = i32::from_be_bytes([b[1], b[2], b[3], b[4]]) as i64;
    Some((id, [rd_f32(b, 5), rd_f32(b, 9), rd_f32(b, 13)]))
}

// --- thread-local session + C-ABI builtins ---

thread_local! {
    static NET: RefCell<Option<Session>> = const { RefCell::new(None) };
}

/// Declarations a game makes BEFORE it hosts or joins.
///
/// `net_sim` and `net_owned_movement` describe the session's shape - how long the state and input
/// blobs are, and who owns a body - and a game naturally states them once at startup, before it
/// knows whether it will host or join. They used to be written straight into the live Session,
/// which does not exist yet at that point, so they were silently dropped: the wire fell back to
/// the default 4 state floats and 8 input floats, and every declared slot past those went out as
/// a zero. Silently, because a no-op has nothing to report.
///
/// So they are recorded here and applied when the Session is built - and to the live one too, so
/// declaring mid-session still works.
#[derive(Clone, Copy)]
struct NetDecl {
    sim_fn: usize,
    sim_env: usize,
    state_len: usize,
    input_len: usize,
    owned_movement: bool,
}

thread_local! {
    static DECL: RefCell<NetDecl> = const {
        RefCell::new(NetDecl {
            sim_fn: 0,
            sim_env: 0,
            state_len: 4,
            input_len: 8,
            owned_movement: false,
        })
    };
}

fn decl(f: impl FnOnce(&mut NetDecl)) {
    DECL.with(|d| f(&mut d.borrow_mut()));
}

fn with<R>(default: R, f: impl FnOnce(&mut Session) -> R) -> R {
    NET.with(|n| n.borrow_mut().as_mut().map(f).unwrap_or(default))
}
fn read<R>(default: R, f: impl FnOnce(&Session) -> R) -> R {
    NET.with(|n| n.borrow().as_ref().map(f).unwrap_or(default))
}

#[no_mangle]
pub extern "C" fn aurora_net_host(port: i64) -> i64 {
    match Session::host(port.clamp(0, 65535) as u16) {
        Ok(s) => {
            NET.with(|n| *n.borrow_mut() = Some(s));
            1
        }
        Err(_) => 0,
    }
}

/// # Safety
/// `ptr` must point to `len` initialized bytes.
#[no_mangle]
pub unsafe extern "C" fn aurora_net_join(ptr: *const u8, len: i64, port: i64) -> i64 {
    let host = {
        let s = unsafe { std::slice::from_raw_parts(ptr, len.max(0) as usize) };
        String::from_utf8_lossy(s).into_owned()
    };
    let addr = match (host.as_str(), port.clamp(0, 65535) as u16).to_socket_addrs() {
        Ok(mut it) => match it.next() {
            Some(a) => a,
            None => return 0,
        },
        Err(_) => return 0,
    };
    match Session::join(addr) {
        Ok(s) => {
            NET.with(|n| *n.borrow_mut() = Some(s));
            1
        }
        Err(_) => 0,
    }
}

/// Register the game's Aurora simulation step (a closure `|state, input|`) plus
/// how many state floats to replicate and how many input floats per blob.
/// Register the Aurora simulation step. The `[sim_fn, sim_env]` pair is STORED and invoked on
/// every later tick - long after the Aurora call site returns. The closure must therefore capture
/// nothing on the caller's stack (Aurora stack-allocates closure envs, so a capture would dangle);
/// codegen enforces this for `net_sim`. Pass per-tick data through the state/input blob instead.
///
/// # Safety
/// `sim_fn` must be a live `extern "C" fn(i64, i64) -> i64` (a
/// lambda-lifted Aurora closure) and `sim_env` its matching environment.
/// both are STORED and invoked on every later tick, so both must outlive
/// the netcode session, not just this call.
#[no_mangle]
pub unsafe extern "C" fn aurora_net_sim(
    sim_fn: *const u8,
    sim_env: *const u8,
    state_len: i64,
    input_len: i64,
) {
    let (f, e) = (sim_fn as usize, sim_env as usize);
    let (sl, il) = (state_len.max(4) as usize, input_len.max(1) as usize);
    // Recorded for a session that does not exist yet, and applied to one that does. A game
    // declares this at startup, before it knows whether it will host or join.
    decl(|d| {
        d.sim_fn = f;
        d.sim_env = e;
        d.state_len = sl;
        d.input_len = il;
    });
    with((), |s| s.set_sim(f, e, sl, il));
}

/// Run the authoritative SERVER loop on a dedicated thread. The thread gets its OWN thread-local
/// physics world + netcode (so it's a real, isolated server), and the closure runs the headless
/// server forever. The main thread then runs the rendered CLIENT (which joins 127.0.0.1), so the
/// host receives the exact same stream as any remote.
///
/// SAFETY/CONTRACT for the closure (`server_main`): it must (1) capture nothing - it runs on
/// another thread, so it takes only by-value args, never closed-over stack state; (2) never call
/// render/window builtins (the GFX context lives on the main thread); (3) set up its own world via
/// phys3d_init + net_host inside itself. The fn-pointer + env are just an immutable code address.
///
/// # Safety
/// `fn_ptr` must be a live `extern "C" fn(i64) -> i64` (a lambda-lifted
/// Aurora closure) and `env_ptr` its matching environment. both are handed
/// to a server thread that outlives this call, so both must stay valid for
/// the rest of the process.
#[no_mangle]
pub unsafe extern "C" fn aurora_net_serve(fn_ptr: *const u8, env_ptr: *const u8) {
    let f = fn_ptr as usize;
    let e = env_ptr as usize;
    let _ = std::thread::Builder::new()
        .name("aurora-server".into())
        .stack_size(32 * 1024 * 1024)
        .spawn(move || {
            // The closure ABI is f(env_ptr) -> i64 for a zero-parameter Aurora closure.
            let server_fn: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(f) };
            server_fn(e as i64);
        });
}

/// Submit this frame's input blob from an Aurora `[f64; len]` array; returns the
/// input seq. Floats are narrowed to `f32` for the wire / sim blob.
///
/// # Safety
/// `input` must point to `len` initialized `f64`s.
#[no_mangle]
pub unsafe extern "C" fn aurora_net_send_input(input: *const f64, len: i64) -> i64 {
    if input.is_null() || len <= 0 {
        return 0;
    }
    let n = len.min(INPUT_MAX as i64) as usize;
    let src = unsafe { std::slice::from_raw_parts(input, n) };
    let mut blob = [0.0f32; INPUT_MAX];
    for (i, v) in src.iter().enumerate() {
        blob[i] = *v as f32;
    }
    with(0, |s| s.send_input(&blob[..n]) as i64)
}

#[no_mangle]
pub extern "C" fn aurora_net_update(dt: f64) {
    with((), |s| s.update(dt as f32));
}
#[no_mangle]
pub extern "C" fn aurora_net_leave() {
    with((), |s| s.leave());
}
#[no_mangle]
pub extern "C" fn aurora_net_interest(radius: f64) {
    with((), |s| s.set_interest(radius as f32));
}
#[no_mangle]
pub extern "C" fn aurora_net_hit_radius(r: f64) {
    with((), |s| s.set_hit_radius(r as f32));
}
/// Host: max clients to admit (joins past this are rejected with a clear signal).
#[no_mangle]
pub extern "C" fn aurora_net_max_clients(n: i64) {
    with((), |s| s.set_max_clients(n.max(1) as usize));
}
/// Server thread: mark this server dedicated (no local host player; host joins back as a client).
#[no_mangle]
pub extern "C" fn aurora_net_dedicated() {
    with((), |s| s.set_dedicated());
}

/// Cross-thread server config (the host -> server control channel). The host (main thread) writes
/// lobby settings here BEFORE launching the server thread via net_serve, and may keep updating them;
/// server_main reads them. A plain global (NOT thread_local), so it crosses the thread boundary that
/// net_serve creates. Slot meaning is game-defined (e.g. 0 bot_count, 1 kill_target, 2 round_len).
static SERVER_CFG: std::sync::Mutex<[f64; 16]> = std::sync::Mutex::new([0.0; 16]);
/// Host: set a server-config slot (read by the dedicated server thread).
#[no_mangle]
pub extern "C" fn aurora_net_cfg_set(i: i64, v: f64) {
    if let Ok(mut c) = SERVER_CFG.lock() {
        let idx = i.max(0) as usize;
        if idx < 16 {
            c[idx] = v;
        }
    }
}
/// Read a server-config slot (the server thread, or anyone).
#[no_mangle]
pub extern "C" fn aurora_net_cfg_get(i: i64) -> f64 {
    SERVER_CFG
        .lock()
        .map(|c| {
            let idx = i.max(0) as usize;
            if idx < 16 {
                c[idx]
            } else {
                0.0
            }
        })
        .unwrap_or(0.0)
}
/// Client: 1 if the host rejected our join (lobby full), else 0.
#[no_mangle]
pub extern "C" fn aurora_net_rejected() -> i64 {
    read(0, |s| s.rejected() as i64)
}
/// 1 if still in contact with the host (or we ARE the host), 0 if not yet joined / disconnected.
#[no_mangle]
pub extern "C" fn aurora_net_connected() -> i64 {
    read(0, |s| s.connected() as i64)
}
#[no_mangle]
pub extern "C" fn aurora_net_spawn_at(x: f64, y: f64, z: f64) {
    with((), |s| s.set_spawn(x as f32, y as f32, z as f32));
}
#[no_mangle]
pub extern "C" fn aurora_net_spawn_input_slot(base: i64) {
    with((), |s| s.spawn_in = base as i32);
}
#[no_mangle]
pub extern "C" fn aurora_net_respawn_client(id: i64, x: f64, y: f64, z: f64) {
    with((), |s| {
        if let Some(c) = s.clients.iter_mut().find(|c| c.id as i64 == id) {
            c.respawn_pos = [x as f32, y as f32, z as f32];
        }
    })
}
#[no_mangle]
pub extern "C" fn aurora_net_impulse_input_slot(base: i64) {
    with((), |s| s.impulse_in = base as i32);
}
#[no_mangle]
pub extern "C" fn aurora_net_push_impulse(id: i64, ix: f64, iy: f64, iz: f64) {
    with((), |s| {
        if let Some(c) = s.clients.iter_mut().find(|c| c.id as i64 == id) {
            c.impulse = [ix as f32, iy as f32, iz as f32];
        }
    })
}
/// Configure which single input slot the game reads as its respawn request/trigger (so the server
/// can force WHEN any actor respawns - see net_force_respawn). Pairs with net_spawn_input_slot (WHERE).
#[no_mangle]
pub extern "C" fn aurora_net_respawn_trigger_slot(base: i64) {
    with((), |s| s.respreq_in = base as i32);
}
/// Server: force actor `id` (player or bot, identically) to respawn NOW - the next re-sim forces the
/// respawn-request slot high for one tick, teleporting it to its server-chosen respawn_pos.
#[no_mangle]
pub extern "C" fn aurora_net_force_respawn(id: i64) {
    with((), |s| {
        if let Some(c) = s.clients.iter_mut().find(|c| c.id as i64 == id) {
            c.respawn_pending = true;
        }
    })
}

#[no_mangle]
pub extern "C" fn aurora_net_my_id() -> i64 {
    read(0, |s| s.my_id() as i64)
}
#[no_mangle]
pub extern "C" fn aurora_net_is_server() -> i64 {
    read(0, |s| s.is_server() as i64)
}
#[no_mangle]
pub extern "C" fn aurora_net_player_count() -> i64 {
    read(0, |s| s.player_count() as i64)
}
#[no_mangle]
pub extern "C" fn aurora_net_player_id_at(i: i64) -> i64 {
    read(-1, |s| s.player_id_at(i.max(0) as usize))
}
#[no_mangle]
pub extern "C" fn aurora_net_player_x(id: i64) -> f64 {
    read(0.0, |s| s.px(id.max(0) as u32))
}
#[no_mangle]
pub extern "C" fn aurora_net_player_y(id: i64) -> f64 {
    read(0.0, |s| s.py(id.max(0) as u32))
}
#[no_mangle]
pub extern "C" fn aurora_net_player_z(id: i64) -> f64 {
    read(0.0, |s| s.pz(id.max(0) as u32))
}
#[no_mangle]
pub extern "C" fn aurora_net_player_yaw(id: i64) -> f64 {
    read(0.0, |s| s.pyaw(id.max(0) as u32))
}
/// Read any replicated state float of a player (game-defined fields beyond the
/// transform, e.g. hp/shield a client writes into free state slots). Safe + additive.
#[no_mangle]
pub extern "C" fn aurora_net_player_state(id: i64, slot: i64) -> f64 {
    read(0.0, |s| s.state(id.max(0) as u32, slot.max(0) as usize))
}
/// Set the local player's metadata slot (hp/shield/etc.), replicated to everyone next frame.
#[no_mangle]
pub extern "C" fn aurora_net_set_meta(slot: i64, v: f64) {
    with((), |s| s.set_meta(slot.max(0) as usize, v))
}
/// HOST: override a specific player's metadata slot (authoritative hp/shield the host owns).
#[no_mangle]
pub extern "C" fn aurora_net_set_player_meta(id: i64, slot: i64, v: f64) {
    with((), |s| {
        s.set_player_meta(id.max(0) as u32, slot.max(0) as usize, v)
    })
}
/// Read a player's replicated metadata slot (works on host AND clients).
///
/// Metadata slots are f32 on the wire, so they carry gameplay scalars faithfully and anything
/// wider than 24 bits of mantissa comes back rounded. Use `net_set_tag`/`net_player_tag` for a
/// value that must arrive exactly.
#[no_mangle]
pub extern "C" fn aurora_net_player_meta(id: i64, slot: i64) -> f64 {
    read(0.0, |s| s.meta(id.max(0) as u32, slot.max(0) as usize))
}
/// Read a slot of a player's latest INPUT - what that player is trying to do, as opposed to where
/// they are. The authority acts on this for everything that is not movement: doors, purchases,
/// revives. Answers for the local player too, so one code path can drive the whole squad.
#[no_mangle]
pub extern "C" fn aurora_net_player_input(id: i64, i: i64) -> f64 {
    read(0.0, |s| s.player_input(id.max(0) as u32, i.max(0) as usize))
}
/// Write one slot of the LOCAL player's own replicated state - where this peer says its body is.
///
/// For a game whose mover lives in a physics world: a remote body cannot be faithfully
/// re-simulated without its colliders resident, so the peer that owns it publishes it. Call this
/// before `net_send_input`, which is what puts the blob on the wire.
#[no_mangle]
pub extern "C" fn aurora_net_set_local_state(slot: i64, v: f64) {
    with((), |s| s.set_local_state(slot.max(0) as usize, v))
}
/// Declare the movement model - 1 = every peer owns its own body (it simulates and publishes it,
/// the host relays it); 0 = the host re-simulates every client and decides where everyone is.
/// Default 0. EVERY peer must declare the same value, at startup, before host/join.
///
/// Owned movement suits co-op PvE, where there is no adversary to cheat and the mover is a physics
/// character the host cannot re-run for a remote. It cannot drift, because a body has exactly one
/// simulator. Combat stays host-authoritative either way.
#[no_mangle]
pub extern "C" fn aurora_net_owned_movement(on: i64) {
    decl(|d| d.owned_movement = on != 0);
    with((), |s| s.set_owned_movement(on != 0));
}
/// HOST: set the length of the replicated world-state array.
///
/// This is the channel for level layout - state every peer must agree on exactly, that changes
/// rarely, and that no player's transform implies. It is published as STATE rather than as
/// events: re-sending the whole array is idempotent, so a lost packet self-heals on the next
/// keyframe and a client that joins late is not a special case.
#[no_mangle]
pub extern "C" fn aurora_net_set_world_len(ch: i64, n: i64) {
    with((), |s| {
        s.set_world_len(ch.max(0) as usize, n.max(0) as usize)
    })
}
/// HOST: write one entry of the world-state array.
#[no_mangle]
pub extern "C" fn aurora_net_set_world(ch: i64, i: i64, v: f64) {
    with((), |s| {
        s.set_world(ch.max(0) as usize, i.max(0) as usize, v)
    })
}
/// Length of the world-state array. On a client this stays 0 until a COMPLETE version has
/// arrived, so it doubles as "do I have the world yet?".
#[no_mangle]
pub extern "C" fn aurora_net_world_len(ch: i64) -> i64 {
    read(0, |s| s.world_len(ch.max(0) as usize) as i64)
}
/// Read one entry of the world-state array; 0 outside it.
#[no_mangle]
pub extern "C" fn aurora_net_world(ch: i64, i: i64) -> f64 {
    read(0.0, |s| s.world(ch.max(0) as usize, i.max(0) as usize))
}
/// How many complete world versions this peer has adopted - watch it to notice a change without
/// diffing the array.
#[no_mangle]
pub extern "C" fn aurora_net_world_gen(ch: i64) -> i64 {
    read(0, |s| s.world_gen(ch.max(0) as usize) as i64)
}
/// Publish this player's EXACT 64-bit tag, replicated verbatim to every peer.
///
/// This exists because metadata slots are f32: a 32-bit world fingerprint sent through one
/// comes back rounded to a multiple of 128, and a peer comparing it with its own then reports a
/// desync that never happened. Fingerprints, seeds, ids and bitmasks belong here.
#[no_mangle]
pub extern "C" fn aurora_net_set_tag(v: i64) {
    with((), |s| s.set_tag(v as u64))
}
/// Read a player's replicated 64-bit tag; 0 if that player has not published one.
#[no_mangle]
pub extern "C" fn aurora_net_player_tag(id: i64) -> i64 {
    read(0, |s| s.tag(id.max(0) as u32) as i64)
}
/// Set the local player's display name (broadcast + replicated to everyone).
///
/// # Safety
/// `ptr` must point to `len` initialized bytes.
#[no_mangle]
pub unsafe extern "C" fn aurora_net_set_name(ptr: *const u8, len: i64) {
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len.max(0) as usize) };
    with((), |s| s.set_name(bytes))
}
/// Byte length of a player's replicated name (read char-by-char with net_player_name_char).
#[no_mangle]
pub extern "C" fn aurora_net_player_name_len(id: i64) -> i64 {
    read(0, |s| s.name_len(id.max(0) as u32))
}
/// The `i`-th byte (char code) of a player's replicated name.
#[no_mangle]
pub extern "C" fn aurora_net_player_name_char(id: i64, i: i64) -> i64 {
    read(0, |s| s.name_char(id.max(0) as u32, i.max(0) as usize))
}
// --- host-controlled bots: the host writes these each frame from its local AI;
// they replicate to clients as ordinary players (the guest renders them as remotes). ---
/// Host: declare how many bots exist this frame.
#[no_mangle]
pub extern "C" fn aurora_net_set_bot_count(n: i64) {
    with((), |s| s.set_bot_count(n.max(0) as usize))
}
/// Host: set bot `i`'s transform (x,y,z,yaw) - what a guest renders.
#[no_mangle]
pub extern "C" fn aurora_net_set_bot(i: i64, x: f64, y: f64, z: f64, yaw: f64) {
    with((), |s| s.set_bot(i.max(0) as usize, x, y, z, yaw))
}
/// Read up to `max` floats out of a blob, into a fixed buffer.
///
/// These two used to take a raw POINTER and read `INPUT_MAX` / `STATE_MAX`
/// floats from it unconditionally - so a game that passed a blob shorter than
/// the netcode's own buffer had the rest of the read come from whatever
/// followed it in the heap. The blob's own length bounds it now.
fn blob_into<const N: usize>(h: i64, out: &mut [f32; N]) -> bool {
    let Some((ptr, len)) = crate::blob_parts(h) else {
        return false;
    };
    let n = len.min(N);
    // SAFETY: `blob_parts` gives the blob's own pointer and length, and `n` is
    // inside both that and the destination.
    out[..n].copy_from_slice(unsafe { std::slice::from_raw_parts(ptr, n) });
    true
}

/// Host: set bot `i`'s INPUT blob for this frame (the game's f32 input blob, same
/// layout a player sends). Opts bots into the local-input sim path - the netcode then steps the
/// bot with the SAME sim it runs for networked clients, so a bot is just a locally-driven player.
#[no_mangle]
pub extern "C" fn aurora_net_set_bot_input(i: i64, input: i64) {
    let mut buf = [0.0f32; INPUT_MAX];
    if !blob_into(input, &mut buf) {
        return;
    }
    with((), |s| s.set_bot_input(i.max(0) as usize, &buf))
}
/// Host: seed bot `i`'s sim state from the game's state blob (shares the body handle so the netcode
/// steps the SAME body the game created). Call at spawn + respawn.
#[no_mangle]
pub extern "C" fn aurora_net_set_bot_state(i: i64, state: i64) {
    let mut buf = [0.0f32; STATE_MAX];
    if !blob_into(state, &mut buf) {
        return;
    }
    with((), |s| s.set_bot_state(i.max(0) as usize, &buf))
}
/// Host: mark bot `i` alive (1) or dead (0). A dead bot is not sim-stepped.
#[no_mangle]
pub extern "C" fn aurora_net_set_bot_alive(i: i64, alive: i64) {
    with((), |s| s.set_bot_alive(i.max(0) as usize, alive != 0))
}
/// Host: set bot `i`'s metadata slot (hp/shield/oc), same channel humans use.
#[no_mangle]
pub extern "C" fn aurora_net_set_bot_meta(i: i64, slot: i64, v: f64) {
    with((), |s| {
        s.set_bot_meta(i.max(0) as usize, slot.max(0) as usize, v)
    })
}
/// Host: set bot `i`'s display name.
///
/// # Safety
/// `ptr` must point to `len` initialized bytes.
#[no_mangle]
pub unsafe extern "C" fn aurora_net_set_bot_name(i: i64, ptr: *const u8, len: i64) {
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len.max(0) as usize) };
    with((), |s| s.set_bot_name(i.max(0) as usize, bytes))
}
/// Number of bots the host currently owns (0 on a pure client).
#[no_mangle]
pub extern "C" fn aurora_net_bot_count() -> i64 {
    read(0, |s| s.bot_count() as i64)
}
// --- world objects (crates): host writes its authoritative positions; clients read them ---
#[no_mangle]
pub extern "C" fn aurora_net_set_object_count(n: i64) {
    with((), |s| s.set_object_count(n.max(0) as usize))
}
#[no_mangle]
pub extern "C" fn aurora_net_set_object(i: i64, x: f64, y: f64, z: f64) {
    with((), |s| s.set_object(i.max(0) as usize, x, y, z))
}
#[no_mangle]
pub extern "C" fn aurora_net_set_object_rot(i: i64, qx: f64, qy: f64, qz: f64, qw: f64) {
    with((), |s| s.set_object_rot(i.max(0) as usize, qx, qy, qz, qw))
}
#[no_mangle]
pub extern "C" fn aurora_net_object_count() -> i64 {
    read(0, |s| s.object_count() as i64)
}
#[no_mangle]
pub extern "C" fn aurora_net_object_x(i: i64) -> f64 {
    read(0.0, |s| s.object_pos(i.max(0) as usize, 0))
}
#[no_mangle]
pub extern "C" fn aurora_net_object_y(i: i64) -> f64 {
    read(0.0, |s| s.object_pos(i.max(0) as usize, 1))
}
#[no_mangle]
pub extern "C" fn aurora_net_object_z(i: i64) -> f64 {
    read(0.0, |s| s.object_pos(i.max(0) as usize, 2))
}
#[no_mangle]
pub extern "C" fn aurora_net_object_qx(i: i64) -> f64 {
    read(0.0, |s| s.object_rot(i.max(0) as usize, 0))
}
#[no_mangle]
pub extern "C" fn aurora_net_object_qy(i: i64) -> f64 {
    read(0.0, |s| s.object_rot(i.max(0) as usize, 1))
}
#[no_mangle]
pub extern "C" fn aurora_net_object_qz(i: i64) -> f64 {
    read(0.0, |s| s.object_rot(i.max(0) as usize, 2))
}
#[no_mangle]
pub extern "C" fn aurora_net_object_qw(i: i64) -> f64 {
    read(1.0, |s| s.object_rot(i.max(0) as usize, 3))
}
#[no_mangle]
pub extern "C" fn aurora_net_set_object_vel(i: i64, vx: f64, vy: f64, vz: f64) {
    with((), |s| s.set_object_vel(i.max(0) as usize, vx, vy, vz))
}
/// Size an object's lag-compensation collider (capsule; `half_h` 0 = a sphere).
#[no_mangle]
pub extern "C" fn aurora_net_set_object_size(i: i64, radius: f64, half_h: f64) {
    with((), |s| s.set_object_size(i.max(0) as usize, radius, half_h))
}
/// Write one of an object's game-state floats (host), replicated with its pose.
#[no_mangle]
pub extern "C" fn aurora_net_set_object_state(i: i64, slot: i64, v: f64) {
    with((), |s| {
        s.set_object_state(i.max(0) as usize, slot.max(0) as usize, v)
    })
}
/// Read one of an object's game-state floats: the host's own, or the last the
/// host published to this client.
#[no_mangle]
pub extern "C" fn aurora_net_object_state(i: i64, slot: i64) -> f64 {
    read(0.0, |s| {
        s.object_state(i.max(0) as usize, slot.max(0) as usize)
    })
}
#[no_mangle]
pub extern "C" fn aurora_net_object_vx(i: i64) -> f64 {
    read(0.0, |s| s.object_vel(i.max(0) as usize, 0))
}
#[no_mangle]
pub extern "C" fn aurora_net_object_vy(i: i64) -> f64 {
    read(0.0, |s| s.object_vel(i.max(0) as usize, 1))
}
#[no_mangle]
pub extern "C" fn aurora_net_object_vz(i: i64) -> f64 {
    read(0.0, |s| s.object_vel(i.max(0) as usize, 2))
}
// --- transient visuals (host writes drops + projectiles; clients render) ---
#[no_mangle]
pub extern "C" fn aurora_net_set_fx_count(n: i64) {
    with((), |s| s.set_fx_count(n.max(0) as usize))
}
#[no_mangle]
pub extern "C" fn aurora_net_set_fx(i: i64, x: f64, y: f64, z: f64, kind: f64) {
    with((), |s| s.set_fx(i.max(0) as usize, x, y, z, kind))
}
#[no_mangle]
pub extern "C" fn aurora_net_fx_count() -> i64 {
    read(0, |s| s.fx_count() as i64)
}
#[no_mangle]
pub extern "C" fn aurora_net_fx_x(i: i64) -> f64 {
    read(0.0, |s| s.fx_field(i.max(0) as usize, 0))
}
#[no_mangle]
pub extern "C" fn aurora_net_fx_y(i: i64) -> f64 {
    read(0.0, |s| s.fx_field(i.max(0) as usize, 1))
}
#[no_mangle]
pub extern "C" fn aurora_net_fx_z(i: i64) -> f64 {
    read(0.0, |s| s.fx_field(i.max(0) as usize, 2))
}
#[no_mangle]
pub extern "C" fn aurora_net_fx_kind(i: i64) -> f64 {
    read(0.0, |s| s.fx_field(i.max(0) as usize, 3))
}
#[no_mangle]
pub extern "C" fn aurora_net_local_x() -> f64 {
    read(0.0, |s| s.px(s.my_id()) + s.smooth_err[0] as f64)
}
#[no_mangle]
pub extern "C" fn aurora_net_local_y() -> f64 {
    read(0.0, |s| s.py(s.my_id()) + s.smooth_err[1] as f64)
}
#[no_mangle]
pub extern "C" fn aurora_net_local_z() -> f64 {
    read(0.0, |s| s.pz(s.my_id()) + s.smooth_err[2] as f64)
}
#[no_mangle]
pub extern "C" fn aurora_net_local_yaw() -> f64 {
    read(0.0, |s| s.pyaw(s.my_id()))
}
#[no_mangle]
pub extern "C" fn aurora_net_state(id: i64, i: i64) -> f64 {
    read(0.0, |s| s.state(id.max(0) as u32, i.max(0) as usize))
}
#[no_mangle]
pub extern "C" fn aurora_net_local_state(i: i64) -> f64 {
    read(0.0, |s| s.local_state(i.max(0) as usize))
}

#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn aurora_net_fire(
    ox: f64,
    oy: f64,
    oz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    weapon: i64,
) {
    with((), |s| {
        s.fire(
            ox as f32,
            oy as f32,
            oz as f32,
            dx as f32,
            dy as f32,
            dz as f32,
            weapon.max(0) as u8,
        )
    });
}
// --- host: drain the validated-shot queue and apply authoritative damage game-side ---
/// Swing a melee weapon: reach and arc rather than a ray, lag-compensated the
/// same way a shot is. One swing may cleave several targets; each arrives in the
/// host's validated-hit queue.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn aurora_net_melee(
    ox: f64,
    oy: f64,
    oz: f64,
    fx: f64,
    fy: f64,
    fz: f64,
    reach: f64,
    arc_degrees: f64,
    weapon: i64,
) {
    with((), |s| {
        s.melee(
            ox as f32,
            oy as f32,
            oz as f32,
            fx as f32,
            fy as f32,
            fz as f32,
            reach as f32,
            arc_degrees as f32,
            weapon.max(0) as u8,
        )
    });
}

#[no_mangle]
pub extern "C" fn aurora_net_server_hit_count() -> i64 {
    read(0, |s| s.server_hit_count() as i64)
}
#[no_mangle]
pub extern "C" fn aurora_net_server_hit_shooter(i: i64) -> i64 {
    read(-1, |s| s.server_hit_shooter(i.max(0) as usize))
}
#[no_mangle]
pub extern "C" fn aurora_net_server_hit_victim(i: i64) -> i64 {
    read(-1, |s| s.server_hit_victim(i.max(0) as usize))
}
#[no_mangle]
pub extern "C" fn aurora_net_server_hit_weapon(i: i64) -> i64 {
    read(0, |s| s.server_hit_weapon(i.max(0) as usize))
}
#[no_mangle]
pub extern "C" fn aurora_net_server_hit_x(i: i64) -> f64 {
    read(0.0, |s| s.server_hit_x(i.max(0) as usize))
}
#[no_mangle]
pub extern "C" fn aurora_net_server_hit_y(i: i64) -> f64 {
    read(0.0, |s| s.server_hit_y(i.max(0) as usize))
}
#[no_mangle]
pub extern "C" fn aurora_net_server_hit_z(i: i64) -> f64 {
    read(0.0, |s| s.server_hit_z(i.max(0) as usize))
}
#[no_mangle]
pub extern "C" fn aurora_net_server_hits_clear() {
    with((), |s| s.clear_server_hits());
}
// --- projectiles: client announces a LAUNCH (intent); host drains, simulates, applies damage ---
#[no_mangle]
pub extern "C" fn aurora_net_projectile_intent(
    kind: i64,
    ox: f64,
    oy: f64,
    oz: f64,
    vx: f64,
    vy: f64,
    vz: f64,
) {
    with((), |s| {
        s.projectile_intent(
            kind.max(0) as u8,
            [ox as f32, oy as f32, oz as f32],
            [vx as f32, vy as f32, vz as f32],
        )
    });
}
#[no_mangle]
pub extern "C" fn aurora_net_server_projectile_count() -> i64 {
    read(0, |s| s.server_projectile_count() as i64)
}
#[no_mangle]
pub extern "C" fn aurora_net_server_projectile_shooter(i: i64) -> i64 {
    read(-1, |s| s.server_projectile_shooter(i.max(0) as usize))
}
#[no_mangle]
pub extern "C" fn aurora_net_server_projectile_kind(i: i64) -> i64 {
    read(0, |s| s.server_projectile_kind(i.max(0) as usize))
}
#[no_mangle]
pub extern "C" fn aurora_net_server_projectile_ox(i: i64) -> f64 {
    read(0.0, |s| s.server_projectile_origin(i.max(0) as usize, 0))
}
#[no_mangle]
pub extern "C" fn aurora_net_server_projectile_oy(i: i64) -> f64 {
    read(0.0, |s| s.server_projectile_origin(i.max(0) as usize, 1))
}
#[no_mangle]
pub extern "C" fn aurora_net_server_projectile_oz(i: i64) -> f64 {
    read(0.0, |s| s.server_projectile_origin(i.max(0) as usize, 2))
}
#[no_mangle]
pub extern "C" fn aurora_net_server_projectile_vx(i: i64) -> f64 {
    read(0.0, |s| s.server_projectile_vel(i.max(0) as usize, 0))
}
#[no_mangle]
pub extern "C" fn aurora_net_server_projectile_vy(i: i64) -> f64 {
    read(0.0, |s| s.server_projectile_vel(i.max(0) as usize, 1))
}
#[no_mangle]
pub extern "C" fn aurora_net_server_projectile_vz(i: i64) -> f64 {
    read(0.0, |s| s.server_projectile_vel(i.max(0) as usize, 2))
}
#[no_mangle]
pub extern "C" fn aurora_net_server_projectiles_clear() {
    with((), |s| s.clear_server_projectiles());
}
// --- kill events: host announces (push), clients consume (count/killer/victim/clear) ---
#[no_mangle]
pub extern "C" fn aurora_net_push_kill(killer: i64, victim: i64) {
    with((), |s| {
        s.push_kill(killer.max(0) as u32, victim.max(0) as u32)
    });
}
#[no_mangle]
pub extern "C" fn aurora_net_kill_count() -> i64 {
    read(0, |s| s.kill_count() as i64)
}
#[no_mangle]
pub extern "C" fn aurora_net_kill_killer(i: i64) -> i64 {
    read(-1, |s| s.kill_killer(i.max(0) as usize))
}
#[no_mangle]
pub extern "C" fn aurora_net_kill_victim(i: i64) -> i64 {
    read(-1, |s| s.kill_victim(i.max(0) as usize))
}
#[no_mangle]
pub extern "C" fn aurora_net_kills_clear() {
    with((), |s| s.clear_kills());
}
#[no_mangle]
pub extern "C" fn aurora_net_push_shot(
    shooter: i64,
    ox: f64,
    oy: f64,
    oz: f64,
    ex: f64,
    ey: f64,
    ez: f64,
    weapon: i64,
) {
    with((), |s| {
        s.push_shot(shooter.max(0) as u32, ox, oy, oz, ex, ey, ez, weapon)
    });
}
#[no_mangle]
pub extern "C" fn aurora_net_shot_count() -> i64 {
    read(0, |s| s.shot_count() as i64)
}
#[no_mangle]
pub extern "C" fn aurora_net_shot_shooter(i: i64) -> i64 {
    read(-1, |s| s.shot_shooter(i.max(0) as usize))
}
#[no_mangle]
pub extern "C" fn aurora_net_shot_field(i: i64, field: i64) -> f64 {
    read(0.0, |s| {
        s.shot_field(i.max(0) as usize, field.max(0) as usize)
    })
}
#[no_mangle]
pub extern "C" fn aurora_net_shot_weapon(i: i64) -> i64 {
    read(0, |s| s.shot_weapon(i.max(0) as usize))
}
#[no_mangle]
pub extern "C" fn aurora_net_shots_clear() {
    // End-of-frame: host broadcasts this frame's shots then clears; client clears the rendered batch.
    with((), |s| s.flush_shots());
}
// --- explosion events: host announces every detonation; all machines render others' blasts ---
#[no_mangle]
pub extern "C" fn aurora_net_push_boom(source: i64, x: f64, y: f64, z: f64, intensity: f64) {
    with((), |s| {
        s.push_boom(source.max(0) as u32, x, y, z, intensity)
    });
}
#[no_mangle]
pub extern "C" fn aurora_net_boom_count() -> i64 {
    read(0, |s| s.boom_count() as i64)
}
#[no_mangle]
pub extern "C" fn aurora_net_boom_source(i: i64) -> i64 {
    read(-1, |s| s.boom_source(i.max(0) as usize))
}
#[no_mangle]
pub extern "C" fn aurora_net_boom_field(i: i64, field: i64) -> f64 {
    read(0.0, |s| {
        s.boom_field(i.max(0) as usize, field.max(0) as usize)
    })
}
#[no_mangle]
pub extern "C" fn aurora_net_booms_clear() {
    // End-of-frame: host broadcasts this frame's booms then clears; client clears the rendered batch.
    with((), |s| s.flush_booms());
}
#[no_mangle]
pub extern "C" fn aurora_net_hit_player() -> i64 {
    read(-1, |s| s.hit_player())
}
#[no_mangle]
pub extern "C" fn aurora_net_hit_seq() -> i64 {
    read(0, |s| s.hit_seq())
}
#[no_mangle]
pub extern "C" fn aurora_net_hit_x() -> f64 {
    read(0.0, |s| s.hit_point()[0] as f64)
}
#[no_mangle]
pub extern "C" fn aurora_net_hit_y() -> f64 {
    read(0.0, |s| s.hit_point()[1] as f64)
}
#[no_mangle]
pub extern "C" fn aurora_net_hit_z() -> f64 {
    read(0.0, |s| s.hit_point()[2] as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    // A Rust stand-in for an Aurora sim: integrate position by an input velocity.
    // State layout: [x,y,z,yaw, vx,vy,vz]. Input: [vx,vz, dt].
    // Through the blob accessors, exactly as compiled Aurora code reaches its
    // state and input. These stood in for a game's sim by casting the two
    // arguments back to raw pointers, which stopped being what they are.
    extern "C" fn test_sim(_env: i64, state: i64, input: i64) -> i64 {
        let ld = |b: i64, i: i64| crate::aurora_f32_load(b, i) as f32;
        let st = |i: i64, v: f32| crate::aurora_f32_store(state, i, v as f64);
        let (vx, vz, dt) = (ld(input, 0), ld(input, 1), ld(input, 2));
        st(0, ld(state, 0) + vx * dt); // x
        st(2, ld(state, 2) + vz * dt); // z
        st(4, vx);
        st(6, vz);
        0
    }
    fn install(s: &mut Session) {
        s.set_sim(test_sim as *const () as usize, 0, 7, 3);
    }

    #[test]
    fn prediction_reconciles_with_a_registered_sim() {
        let mut server = Session::host(0).unwrap();
        install(&mut server);
        let saddr = server.local_addr();
        let mut client = Session::join(saddr).unwrap();
        install(&mut client);
        let dt = 1.0 / 60.0;
        for _ in 0..120 {
            client.send_input(&[3.0, 0.0, dt]); // move +x
            client.update(dt);
            server.update(dt);
            std::thread::sleep(std::time::Duration::from_micros(300));
            client.update(dt);
        }
        let cid = client.my_id();
        assert!(cid >= 1);
        let sx = server.px(cid);
        assert!(sx > 1.0, "server moved the client, got {sx}");
        assert!(
            (client.px(cid) - sx).abs() < 0.5,
            "client {} converges to server {sx}",
            client.px(cid)
        );
    }

    #[test]
    fn lag_compensated_shot_hits_with_a_sim() {
        let mut server = Session::host(0).unwrap();
        install(&mut server);
        let saddr = server.local_addr();
        let mut a = Session::join(saddr).unwrap();
        let mut b = Session::join(saddr).unwrap();
        install(&mut a);
        install(&mut b);
        let dt = 1.0 / 60.0;
        for _ in 0..90 {
            server.send_input(&[-4.0, 0.0, dt]); // host moves -x out of the way
            a.send_input(&[0.0, 0.0, dt]);
            b.send_input(&[4.0, 0.0, dt]); // B moves +x
            a.update(dt);
            b.update(dt);
            server.update(dt);
            std::thread::sleep(std::time::Duration::from_micros(300));
            a.update(dt);
            b.update(dt);
        }
        let bid = b.my_id();
        a.fire(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0);
        for _ in 0..10 {
            a.update(dt);
            server.update(dt);
            std::thread::sleep(std::time::Duration::from_micros(300));
            a.update(dt);
        }
        assert_eq!(a.hit_player(), bid as i64, "rewound shot should hit B");
    }

    #[test]
    fn interest_culls_distant_players() {
        let mut server = Session::host(0).unwrap();
        install(&mut server);
        server.set_interest(5.0);
        let saddr = server.local_addr();
        let mut a = Session::join(saddr).unwrap();
        let mut b = Session::join(saddr).unwrap();
        install(&mut a);
        install(&mut b);
        let dt = 1.0 / 60.0;
        for _ in 0..150 {
            server.send_input(&[-14.0, 0.0, dt]); // host leaves A's radius too
            a.send_input(&[0.0, 0.0, dt]);
            b.send_input(&[14.0, 0.0, dt]); // B leaves A's interest radius decisively
            a.update(dt);
            b.update(dt);
            server.update(dt);
            std::thread::sleep(std::time::Duration::from_micros(300));
            a.update(dt);
            b.update(dt);
        }
        assert_eq!(a.player_count(), 1, "A should cull the distant B");
    }
}

#[cfg(test)]
mod meta_replication_test {
    use super::*;
    // Two real Sessions (host + client) over the loopback UDP socket - a HEADLESS 2-player
    // test that the metadata channel replicates BOTH ways.
    /// Under owned movement a peer's own transform IS the truth, and it must reach everyone else.
    ///
    /// MARROW moves players with a physics character controller, so the host cannot re-simulate a
    /// remote body faithfully - it would need that body's colliders resident and its own
    /// collision resolution to agree step for step. Instead each peer simulates its own body and
    /// publishes it. This asserts both directions and, importantly, that the host does NOT
    /// re-simulate over the top: a second simulator writing the same slots is exactly the drift
    /// the model removes.
    #[test]
    fn owned_movement_relays_each_peer_own_transform() {
        let mut host = Session::host(0).expect("host bind");
        host.set_owned_movement(true);
        let host_addr = host.local_addr();
        let mut a = Session::join(host_addr).expect("a bind");
        let mut b = Session::join(host_addr).expect("b bind");
        // A sim that WOULD clobber the transform if the host re-ran it, so "the host left it
        // alone" is a real assertion rather than a coincidence of an empty sim.
        extern "C" fn clobber(_env: i64, state: i64, _input: i64) -> i64 {
            for i in 0..3 {
                crate::aurora_f32_store(state, i, -999.0);
            }
            0
        }
        for s in [&mut host, &mut a, &mut b] {
            s.set_sim(clobber as *const () as usize, 0, 4, 3);
            // Every peer declares the same model, which is the contract.
            s.set_owned_movement(true);
        }
        let input = [0.0f32; 3];
        for i in 0..60 {
            let t = i as f64;
            host.set_local_state(0, 10.0 + t * 0.0);
            host.set_local_state(1, 1.5);
            host.set_local_state(2, -3.0);
            a.set_local_state(0, 20.0);
            a.set_local_state(1, 2.5);
            a.set_local_state(2, 7.0);
            b.set_local_state(0, 30.0);
            b.set_local_state(1, 3.5);
            b.set_local_state(2, 9.0);
            a.send_input(&input);
            b.send_input(&input);
            host.send_input(&input);
            a.update(0.016);
            b.update(0.016);
            host.update(0.016);
            std::thread::sleep(std::time::Duration::from_micros(300));
            a.update(0.016);
            b.update(0.016);
        }
        let aid = a.my_id();
        let bid = b.my_id();
        assert!(aid >= 1 && bid >= 1 && aid != bid, "ids {aid} {bid}");
        // The host relays what each client reported, and did not re-simulate over it.
        assert!(
            (host.px(aid) - 20.0).abs() < 0.01,
            "host has A at x={}, expected 20 (was it re-simulated?)",
            host.px(aid)
        );
        assert!(
            (host.px(bid) - 30.0).abs() < 0.01,
            "host has B at x={}, expected 30",
            host.px(bid)
        );
        // A sees B where B says it is, and the host where the host says it is. Remotes are
        // interpolated, so this is a tolerance and not an equality.
        assert!(
            (a.px(bid) - 30.0).abs() < 0.5,
            "A sees B at x={}, expected about 30",
            a.px(bid)
        );
        assert!(
            (a.px(0) - 10.0).abs() < 0.5,
            "A sees the host at x={}, expected about 10",
            a.px(0)
        );
        // A's own body is its own: nobody overwrote it.
        assert!(
            (a.px(aid) - 20.0).abs() < 0.01,
            "A's own x is {}, expected 20",
            a.px(aid)
        );
    }

    /// With owned movement OFF - the default - the host still re-simulates, so an existing
    /// host-authoritative game is unaffected by the new switch.
    #[test]
    fn host_authority_is_still_the_default() {
        let mut host = Session::host(0).expect("host bind");
        let host_addr = host.local_addr();
        let mut a = Session::join(host_addr).expect("a bind");
        extern "C" fn park(_env: i64, state: i64, _input: i64) -> i64 {
            crate::aurora_f32_store(state, 0, 4.25);
            0
        }
        host.set_sim(park as *const () as usize, 0, 4, 3);
        a.set_sim(park as *const () as usize, 0, 4, 3);
        let input = [0.0f32; 3];
        for _ in 0..60 {
            a.set_local_state(0, 77.0); // a claim the host must ignore
            a.send_input(&input);
            host.send_input(&input);
            a.update(0.016);
            host.update(0.016);
            std::thread::sleep(std::time::Duration::from_micros(300));
            a.update(0.016);
        }
        let aid = a.my_id();
        assert!(
            (host.px(aid) - 4.25).abs() < 0.01,
            "the host trusted a client's claim with owned movement off: x={}",
            host.px(aid)
        );
    }

    /// A game declares the session's shape BEFORE it hosts or joins, and that must survive.
    ///
    /// net_sim and net_owned_movement used to write straight into a Session that did not exist
    /// yet, so a game stating them at startup - the natural place, before it knows which it will
    /// be - had them silently dropped. The wire then used the default 4 state floats and 8 input
    /// floats, so MARROW's fifteenth input slot (the held-interact bit) went out as a zero and a
    /// teammate could hold a barricade forever without boarding it. Nothing reported anything,
    /// because a no-op has nothing to report.
    #[test]
    fn declarations_made_before_hosting_survive_into_the_session() {
        extern "C" fn nop(_env: i64, _state: i64, _input: i64) -> i64 {
            0
        }
        // Declared with no session in existence, exactly as a game's startup does it.
        unsafe { aurora_net_sim(nop as *const u8, std::ptr::null(), 6, 15) };
        aurora_net_owned_movement(1);
        assert_eq!(aurora_net_host(0), 1);
        let (sl, il, owned) = read((0, 0, false), |s| {
            (s.state_len, s.input_len, s.owned_movement)
        });
        assert_eq!(sl, 6, "the declared state length was dropped");
        assert_eq!(il, 15, "the declared input length was dropped");
        assert!(owned, "the declared movement model was dropped");
        // And the far slots really do travel, which is the thing the default lengths broke.
        let input: [f64; 15] = {
            let mut v = [0.0f64; 15];
            v[14] = 1.0;
            v
        };
        unsafe { aurora_net_send_input(input.as_ptr(), 15) };
        let held = read(0.0, |s| s.player_input(0, 14));
        assert_eq!(held, 1.0, "the fifteenth input slot did not survive");
        aurora_net_leave();
        // Leave the declaration as the other tests expect it.
        aurora_net_owned_movement(0);
        unsafe { aurora_net_sim(std::ptr::null(), std::ptr::null(), 4, 8) };
    }

    /// The world-state array must arrive COMPLETE, or not at all.
    ///
    /// This is the channel MARROW's warren travels on, and a half-applied warren is worse than
    /// none: the client would build rooms from one version and passages from another and then
    /// walk through a wall that exists on the host. So the array is longer than one datagram on
    /// purpose here - the point is that a client publishes it only once every chunk of ONE
    /// generation has landed.
    #[test]
    fn the_world_array_replicates_whole() {
        let n = WORLD_CHUNK * 2 + 37; // three chunks, the last one short
        let mut host = Session::host(0).expect("host bind");
        let host_addr = host.local_addr();
        let mut client = Session::join(host_addr).expect("client bind");
        host.set_world_len(0, n);
        for i in 0..n {
            host.set_world(0, i, (i * 3 + 1) as f64);
        }
        // A second channel, changing on its own: channels must not share a generation or a
        // staging buffer, or a horde updating every frame would re-send the warren with it.
        host.set_world_len(1, 3);
        for i in 0..3 {
            host.set_world(1, i, (900 + i) as f64);
        }
        let input = [0.0f32; 4];
        for _ in 0..60 {
            client.send_input(&input);
            host.send_input(&input);
            client.update(0.016);
            host.update(0.016);
            client.update(0.016);
        }
        assert_eq!(client.world_len(0), n, "the client never adopted the world");
        for i in 0..n {
            assert_eq!(
                client.world(0, i),
                (i * 3 + 1) as f64,
                "entry {i} did not survive the trip"
            );
        }
        assert_eq!(client.world_len(1), 3, "channel 1 never arrived");
        assert_eq!(client.world(1, 2), 902.0);

        // A CHANGED world must replace it wholesale, not patch it - and touching channel 0 must
        // leave channel 1's generation alone, which is the whole point of separate channels.
        for i in 0..n {
            host.set_world(0, i, (i * 7 + 2) as f64);
        }
        let gen_before = client.world_gen(0);
        let other_gen_before = client.world_gen(1);
        for _ in 0..60 {
            client.send_input(&input);
            host.send_input(&input);
            client.update(0.016);
            host.update(0.016);
            client.update(0.016);
        }
        assert!(
            client.world_gen(0) != gen_before,
            "the client did not notice a new world version"
        );
        assert_eq!(
            client.world_gen(1),
            other_gen_before,
            "changing channel 0 bumped channel 1"
        );
        for i in 0..n {
            assert_eq!(client.world(0, i), (i * 7 + 2) as f64, "entry {i} is stale");
        }

        // And a client must never adopt a MIX of two versions. Feeding it one chunk of the new
        // generation and none of the rest has to leave the old array standing.
        let old: Vec<f64> = (0..n).map(|i| client.world(0, i)).collect();
        client.take_world_chunk(
            0,
            client.world_gen(0).wrapping_add(9),
            n,
            0,
            &[42.0; WORLD_CHUNK],
        );
        for i in 0..n {
            assert_eq!(
                client.world(0, i),
                old[i],
                "entry {i} came from an incomplete version"
            );
        }
    }

    /// A client that joins after the world was set must still get it. The host re-publishes on a
    /// keyframe, so "late joiner" is not a case anyone has to remember to handle.
    #[test]
    fn a_late_joiner_receives_the_world() {
        let mut host = Session::host(0).expect("host bind");
        let host_addr = host.local_addr();
        host.set_world_len(0, 5);
        for i in 0..5 {
            host.set_world(0, i, (100 + i) as f64);
        }
        let input = [0.0f32; 4];
        // The host runs alone long enough for the array to be old news.
        for _ in 0..90 {
            host.send_input(&input);
            host.update(0.016);
        }
        let mut client = Session::join(host_addr).expect("client bind");
        for _ in 0..120 {
            client.send_input(&input);
            host.send_input(&input);
            client.update(0.016);
            host.update(0.016);
            client.update(0.016);
        }
        assert_eq!(client.world_len(0), 5, "a late joiner never got the world");
        assert_eq!(client.world(0, 3), 103.0);
    }

    /// The tag must arrive BIT-FOR-BIT, both ways.
    ///
    /// This is the channel a desync check needs, and the reason it exists: MARROW published a
    /// 32-bit warren fingerprint (1443110647) through an f32 meta slot, the peer read back
    /// 1443110656 - the same number rounded to a multiple of 128 - and every frame reported a
    /// desync in a session whose warrens were identical. So the values here are chosen to be
    /// unrepresentable in both f32 AND f64-via-f32: if either end ever routes the tag through a
    /// float, this fails.
    #[test]
    fn the_tag_replicates_exactly_both_ways() {
        let host_tag: u64 = 0x0123_4567_89AB_CDEF;
        let client_tag: u64 = 1_443_110_647; // the real fingerprint that started this
        let mut host = Session::host(0).expect("host bind");
        let host_addr = host.local_addr();
        let mut client = Session::join(host_addr).expect("client bind");
        host.set_tag(host_tag);
        client.set_tag(client_tag);
        let input = [0.0f32; 4];
        for _ in 0..40 {
            client.send_input(&input);
            host.send_input(&input);
            client.update(0.016);
            host.update(0.016);
            client.update(0.016);
        }
        let client_id = client.my_id();
        assert_eq!(
            client.tag(0),
            host_tag,
            "client read the host tag as {:#x}, expected {host_tag:#x}",
            client.tag(0)
        );
        assert_eq!(
            host.tag(client_id),
            client_tag,
            "host read the client tag as {}, expected {client_tag}",
            host.tag(client_id)
        );
        // Premise: an f32 round-trip really would have lost these, so passing means the tag is
        // not merely lucky.
        assert_ne!(client_tag as f32 as u64, client_tag);
        assert_ne!(host_tag as f32 as u64, host_tag);
        // And a CHANGED tag has to propagate, or a fingerprint would freeze at its first value
        // and a warren that diverged later would never be caught.
        host.set_tag(host_tag ^ 0xFFFF);
        for _ in 0..40 {
            client.send_input(&input);
            host.send_input(&input);
            client.update(0.016);
            host.update(0.016);
            client.update(0.016);
        }
        assert_eq!(
            client.tag(0),
            host_tag ^ 0xFFFF,
            "a changed tag did not replicate"
        );
    }

    #[test]
    fn metadata_replicates_host_and_client() {
        let mut host = Session::host(0).expect("host bind");
        let host_addr = host.local_addr();
        let mut client = Session::join(host_addr).expect("client bind");
        host.set_meta(0, 75.0); // host hp = 75
        client.set_meta(0, 42.0); // client hp = 42
        client.set_meta(16, 1.0); // client raises its shield-up flag (new slot 16, needs META_LEN >= 17)
        host.set_name(b"REAPER");
        client.set_name(b"NOVA");
        let input = [0.0f32; 4];
        for _ in 0..40 {
            client.send_input(&input); // client joins + sends its meta
            host.send_input(&input); // host steps + sets host.meta
            client.update(0.016);
            host.update(0.016); // host receives client input + sends a snapshot
            client.update(0.016); // client receives the snapshot (host + client meta)
        }
        let host_hp_seen_by_client = client.meta(0, 0);
        assert!(
            (host_hp_seen_by_client - 75.0).abs() < 0.01,
            "client saw host hp = {host_hp_seen_by_client}, expected 75"
        );
        let client_id = client.my_id();
        let client_hp_seen_by_host = host.meta(client_id, 0);
        assert!(
            (client_hp_seen_by_host - 42.0).abs() < 0.01,
            "host saw client hp = {client_hp_seen_by_host}, expected 42"
        );
        // the new shield-up flag (slot 16) replicates client -> host like any other meta
        let shield_seen_by_host = host.meta(client_id, 16);
        assert!(
            (shield_seen_by_host - 1.0).abs() < 0.01,
            "host saw client shield-up flag = {shield_seen_by_host}, expected 1"
        );
        // NAMES replicate both ways too (read char-by-char from the replicated byte field).
        let read_name = |s: &Session, id: u32| -> String {
            (0..s.name_len(id))
                .map(|i| s.name_char(id, i as usize) as u8 as char)
                .collect()
        };
        assert_eq!(
            read_name(&client, 0),
            "REAPER",
            "client should see the host's name"
        );
        assert_eq!(
            read_name(&host, client_id),
            "NOVA",
            "host should see the client's name"
        );
    }

    // RECONCILE must not inflate the client's position. A trivial deterministic sim (fall 1
    // unit per step, no physics) makes any "flying / infinite jump" purely a reconcile artifact
    // (the user's clue: when the host left, the client fell correctly -> reconcile was lifting it).
    #[test]
    fn reconcile_does_not_inflate_position() {
        extern "C" fn fall_sim(_env: i64, state: i64, _input: i64) {
            // "gravity": fall one unit per sim step
            let y = crate::aurora_f32_load(state, 1);
            crate::aurora_f32_store(state, 1, y - 1.0);
        }
        let mut host = Session::host(0).unwrap();
        let host_addr = host.local_addr();
        let mut client = Session::join(host_addr).unwrap();
        host.set_sim(fall_sim as *const () as usize, 0, 21, 17);
        client.set_sim(fall_sim as *const () as usize, 0, 21, 17);
        let input = [0.0f32; INPUT_MAX];
        let mut sends = 0;
        for f in 0..25 {
            client.send_input(&input);
            sends += 1;
            host.update(0.016);
            client.update(0.016);
            let cid = client.my_id();
            eprintln!(
                "frame {f}: client_sends={sends} client_pred_y={:.1} host_auth_y={:.1} acked seen",
                client.py(cid),
                host.py(cid),
            );
        }
        let cy = client.py(client.my_id());
        assert!(
            cy < -10.0,
            "client should have fallen well below 0 after 25 steps, got {cy}"
        );
    }

    // FAITHFUL repro: the reconcile REPLAYS each pending input through the REAL sim_step, which
    // teleports the body (set_pos), applies manual gravity, moves, and steps phys3d + does
    // edge-triggered jump logic. This mirrors sim_step's core so we can see if replay makes the
    // client fly even though the linear test above is clean. (host + client share one phys3d world
    // here, as two instances on one machine effectively would for the shared static arena.)
    #[test]
    fn reconcile_with_physics_does_not_fly() {
        use crate::phys3d::*;
        // A body handle is an i64 and does not survive an f32: it carries a
        // generation above bit 32, and f32 only holds integers exactly to 2^24.
        // The state blob is f32, so the blob carries a small dense ACTOR SLOT
        // and the real handle lives here. That is the pattern a game needs too;
        // truncating a handle into a float gets it rejected (not silently
        // aimed at another actor's body), which is the whole point of the
        // generation tag.
        thread_local! {
            static BODIES: RefCell<Vec<i64>> = const { RefCell::new(Vec::new()) };
        }
        extern "C" fn phys_fall_sim(_env: i64, state: i64, input: i64) {
            let ld = |b: i64, i: i64| crate::aurora_f32_load(b, i) as f32;
            let st = |i: i64, v: f32| crate::aurora_f32_store(state, i, v as f64);
            let dt = 0.016f64;
            let mut slot = ld(state, 21) as usize;
            if slot == 0 {
                let body = aurora_phys3d_add_character(
                    ld(state, 0) as f64,
                    ld(state, 1) as f64,
                    ld(state, 2) as f64,
                    0.6,
                    0.3,
                );
                slot = BODIES.with(|b| {
                    let mut b = b.borrow_mut();
                    b.push(body);
                    b.len() // slot = index + 1, so 0 stays "not spawned yet"
                });
                st(21, slot as f32);
            }
            let player = BODIES.with(|b| b.borrow()[slot - 1]);
            let (px, py, pz) = (
                ld(state, 0) as f64,
                ld(state, 1) as f64,
                ld(state, 2) as f64,
            );
            aurora_phys3d_set_pos(player, px, py, pz);
            let grounded =
                aurora_phys3d_raycast_world(player, px, py, pz, 0.0, -1.0, 0.0, 1.2) >= 0;
            let mut vy = ld(state, 5);
            let jump = ld(input, 3) > 0.5;
            let last_jump = ld(state, 10) > 0.5;
            if jump && !last_jump && grounded {
                vy = 8.0;
            }
            st(10, ld(input, 3));
            let mut g = 16.0f32;
            if vy < 0.0 {
                g = 16.0 * 1.6;
            }
            vy -= g * dt as f32;
            aurora_phys3d_move_character(player, 0.0, (vy as f64) * dt, 0.0, dt);
            aurora_phys3d_step(dt);
            st(0, aurora_phys3d_x(player) as f32);
            st(1, aurora_phys3d_y(player) as f32);
            st(2, aurora_phys3d_z(player) as f32);
            let landed = aurora_phys3d_grounded(player) == 1;
            if (landed || grounded) && vy < 0.0 {
                vy = 0.0;
            }
            st(5, vy);
        }
        aurora_phys3d_init(0.0, -9.81, 0.0);
        aurora_phys3d_add_box(0.0, -0.5, 0.0, 100.0, 0.5, 100.0, 0); // ground, top y=0
        let mut host = Session::host(0).unwrap();
        let host_addr = host.local_addr();
        let mut client = Session::join(host_addr).unwrap();
        host.set_sim(phys_fall_sim as *const () as usize, 0, 21, 17);
        client.set_sim(phys_fall_sim as *const () as usize, 0, 21, 17);
        host.set_spawn(0.0, 8.0, 0.0); // host grounds quickly
        client.set_spawn(20.0, 8.0, 0.0); // client falls from y=8
        let no_jump = [0.0f32; INPUT_MAX];
        for f in 0..120 {
            client.send_input(&no_jump);
            host.update(0.016);
            client.update(0.016);
            if f % 15 == 0 {
                let cid = client.my_id();
                eprintln!(
                    "frame {f}: client_pred_y={:.2} host_auth_y={:.2}",
                    client.py(cid),
                    host.py(cid)
                );
            }
        }
        let cy = client.py(client.my_id());
        assert!(
            cy < 1.5 && cy > 0.4,
            "client should rest on the floor (~0.9), got {cy}"
        );
    }

    // A join past the host's cap is REJECTED with a clear signal (presized game arrays
    // can never overflow), not silently dropped.
    #[test]
    fn lobby_full_rejects_extra_client() {
        let mut host = Session::host(0).expect("host bind");
        host.set_max_clients(1); // admit exactly ONE client
        let addr = host.local_addr();
        let mut c1 = Session::join(addr).expect("c1 bind");
        let mut c2 = Session::join(addr).expect("c2 bind");
        let input = [0.0f32; 4];
        // Admit c1 first.
        for _ in 0..8 {
            c1.send_input(&input);
            host.send_input(&input);
            c1.update(0.016);
            host.update(0.016);
            c1.update(0.016);
        }
        // Now c2 tries to join - the lobby is full.
        for _ in 0..12 {
            c2.send_input(&input);
            c2.update(0.016);
            host.update(0.016);
            c2.update(0.016);
        }
        assert!(!c1.rejected(), "the first client should be admitted");
        assert!(
            c2.rejected(),
            "the second client should be rejected (lobby full)"
        );
    }

    // Host-controlled bots replicate to a client as ORDINARY players: the client reads
    // their position / hp / name through the same net_player_* path it uses for humans,
    // with no "bot" concept of its own. This is what lets the AI brain live only on the host.
    #[test]
    fn bots_replicate_as_players() {
        let mut host = Session::host(0).expect("host bind");
        let host_addr = host.local_addr();
        let mut client = Session::join(host_addr).expect("client bind");
        let input = [0.0f32; 4];
        for _ in 0..40 {
            // Host writes its bots each frame from its (here, fake) AI.
            host.set_bot_count(2);
            host.set_bot(0, 33.0, 1.0, 5.0, 0.5);
            host.set_bot_meta(0, 0, 88.0); // bot 0 hp
            host.set_bot_name(0, b"BOT-A");
            host.set_bot(1, 44.0, 1.0, -5.0, 1.2);
            host.set_bot_meta(1, 0, 70.0); // bot 1 hp
            host.set_bot_name(1, b"BOT-B");
            client.send_input(&input);
            host.send_input(&input);
            client.update(0.016);
            host.update(0.016);
            client.update(0.016);
        }
        // The client sees the two bots as remote players at ids BOT_ID_BASE + i.
        let b0 = BOT_ID_BASE;
        let b1 = BOT_ID_BASE + 1;
        assert!(
            (client.px(b0) - 33.0).abs() < 0.5,
            "client saw bot0 x = {}",
            client.px(b0)
        );
        assert!(
            (client.px(b1) - 44.0).abs() < 0.5,
            "client saw bot1 x = {}",
            client.px(b1)
        );
        assert!(
            (client.meta(b0, 0) - 88.0).abs() < 0.01,
            "client saw bot0 hp = {}",
            client.meta(b0, 0)
        );
        assert!(
            (client.meta(b1, 0) - 70.0).abs() < 0.01,
            "client saw bot1 hp = {}",
            client.meta(b1, 0)
        );
        let read_name = |s: &Session, id: u32| -> String {
            (0..s.name_len(id))
                .map(|i| s.name_char(id, i as usize) as u8 as char)
                .collect()
        };
        assert_eq!(
            read_name(&client, b0),
            "BOT-A",
            "client should read bot0's name"
        );
        // And the client lists them among its players (self + host + 2 bots).
        let ids: Vec<i64> = (0..client.player_count())
            .map(|i| client.player_id_at(i))
            .collect();
        assert!(
            ids.contains(&(b0 as i64)) && ids.contains(&(b1 as i64)),
            "bots in player list: {ids:?}"
        );
    }

    // A client's hitscan shot is VALIDATED by the host's lag-compensated raycast and queued
    // for the host's game to apply authoritative damage - the client can only predict, not
    // assert, a hit. Here the client fires straight at a host bot and the host queues that bot
    // as the victim, with the shooter id and weapon intact.
    #[test]
    fn host_applies_validated_client_shot() {
        let mut host = Session::host(0).expect("host bind");
        let host_addr = host.local_addr();
        let mut client = Session::join(host_addr).expect("client bind");
        let input = [0.0f32; 4];
        // Warm up: connect, and record the bot at (5,5,0) across many ticks so lag-comp has it.
        for _ in 0..24 {
            host.set_bot_count(1);
            host.set_bot(0, 5.0, 5.0, 0.0, 0.0);
            host.set_bot_meta(0, 0, 100.0);
            client.send_input(&input);
            host.send_input(&input);
            client.update(0.016);
            host.update(0.016);
            client.update(0.016);
        }
        host.clear_server_hits();
        // Client fires straight at the bot (weapon 2). Origin y=5 clears the host/client bodies.
        client.fire(0.0, 5.0, 0.0, 1.0, 0.0, 0.0, 2);
        for _ in 0..6 {
            host.set_bot_count(1);
            host.set_bot(0, 5.0, 5.0, 0.0, 0.0);
            client.update(0.016);
            host.update(0.016);
            client.update(0.016);
        }
        assert!(host.server_hit_count() >= 1, "host queued no validated hit");
        assert_eq!(
            host.server_hit_victim(0),
            BOT_ID_BASE as i64,
            "victim should be the bot"
        );
        let cid = client.my_id();
        assert_eq!(
            host.server_hit_shooter(0),
            cid as i64,
            "shooter should be the client"
        );
        assert_eq!(host.server_hit_weapon(0), 2, "weapon should round-trip");
        // The shooter also got its predicted hit echoed back (same bot).
        assert_eq!(
            client.hit_player(),
            BOT_ID_BASE as i64,
            "client should confirm its hitmarker"
        );
    }

    // World objects (crates) replicate host -> client: the host owns the authoritative
    // positions, and a moved crate (as if shot) updates on the client via change-detection.
    #[test]
    fn objects_replicate_to_client() {
        let mut host = Session::host(0).expect("host bind");
        let host_addr = host.local_addr();
        let mut client = Session::join(host_addr).expect("client bind");
        let input = [0.0f32; 4];
        for _ in 0..30 {
            host.set_object_count(3);
            host.set_object(0, 10.0, 0.5, -4.0);
            host.set_object(1, 11.0, 0.5, -4.0);
            host.set_object(2, 12.0, 0.5, -4.0);
            client.send_input(&input);
            host.send_input(&input);
            client.update(0.016);
            host.update(0.016);
            client.update(0.016);
        }
        assert_eq!(client.object_count(), 3, "client should see 3 crates");
        assert!(
            (client.object_pos(1, 0) - 11.0).abs() < 0.01,
            "crate 1 x = {}",
            client.object_pos(1, 0)
        );
        // an unrotated crate reports identity (qw = 1) so it renders upright by default
        assert!(
            (client.object_rot(1, 3) - 1.0).abs() < 0.01,
            "default crate qw = {}",
            client.object_rot(1, 3)
        );
        // Move + TUMBLE crate 2 (as if shot) and confirm both position and orientation replicate.
        for _ in 0..20 {
            host.set_object_count(3);
            host.set_object(0, 10.0, 0.5, -4.0);
            host.set_object(1, 11.0, 0.5, -4.0);
            host.set_object(2, 18.0, 1.5, -2.0);
            host.set_object_rot(2, 0.0, 0.70710677, 0.0, 0.70710677); // 90deg about Y
            host.set_object_vel(2, 4.0, -2.0, 1.5); // a flung crate's authoritative linear velocity
            client.send_input(&input);
            host.send_input(&input);
            client.update(0.016);
            host.update(0.016);
            client.update(0.016);
        }
        assert!(
            (client.object_pos(2, 0) - 18.0).abs() < 0.01,
            "moved crate 2 x = {}",
            client.object_pos(2, 0)
        );
        assert!(
            (client.object_pos(2, 1) - 1.5).abs() < 0.01,
            "moved crate 2 y = {}",
            client.object_pos(2, 1)
        );
        assert!(
            (client.object_rot(2, 1) - 0.70710677).abs() < 0.01,
            "tumbled crate 2 qy = {}",
            client.object_rot(2, 1)
        );
        assert!(
            (client.object_rot(2, 3) - 0.70710677).abs() < 0.01,
            "tumbled crate 2 qw = {}",
            client.object_rot(2, 3)
        );
        // The flung crate's VELOCITY replicates too, so the client drives its body at the host's speed.
        assert!(
            (client.object_vel(2, 0) - 4.0).abs() < 0.01,
            "crate 2 vx = {}",
            client.object_vel(2, 0)
        );
        assert!(
            (client.object_vel(2, 1) - (-2.0)).abs() < 0.01,
            "crate 2 vy = {}",
            client.object_vel(2, 1)
        );
        assert!(
            (client.object_vel(2, 2) - 1.5).abs() < 0.01,
            "crate 2 vz = {}",
            client.object_vel(2, 2)
        );
    }

    // Kill events announced by the host reach the client (which drives its kill feed + the
    // killer's red marker/sound) - distinct from the predicted per-hit hitmarker.
    #[test]
    fn kill_events_reach_client() {
        let mut host = Session::host(0).expect("host bind");
        let host_addr = host.local_addr();
        let mut client = Session::join(host_addr).expect("client bind");
        let input = [0.0f32; 4];
        // Connect.
        for _ in 0..10 {
            client.send_input(&input);
            host.send_input(&input);
            client.update(0.016);
            host.update(0.016);
            client.update(0.016);
        }
        let cid = client.my_id();
        // Host announces: this client killed bot 0 (net id BOT_ID_BASE).
        host.push_kill(cid, BOT_ID_BASE);
        let mut total = 0;
        for _ in 0..6 {
            host.send_input(&input);
            host.update(0.016);
            client.update(0.016);
            total += client.kill_count();
            client.clear_kills();
        }
        assert!(total >= 1, "client received no kill event");
    }

    // player_count() on the host = itself + connected CLIENTS only (bots ride a separate list),
    // so the game's "active_bots = bot_count - (player_count-1)" correctly drops a bot per joiner.
    #[test]
    fn bots_do_not_inflate_player_count() {
        let mut host = Session::host(0).expect("host bind");
        let host_addr = host.local_addr();
        let mut client = Session::join(host_addr).expect("client bind");
        host.set_bot_count(3); // host runs 3 bots
        let input = [0.0f32; 4];
        for _ in 0..15 {
            client.send_input(&input);
            host.send_input(&input);
            client.update(0.016);
            host.update(0.016);
            client.update(0.016);
        }
        assert_eq!(
            host.player_count(),
            2,
            "host should count itself + 1 client, NOT the 3 bots"
        );
    }

    // The host announces a SHOT effect (shooter, origin, endpoint, weapon); the client receives it
    // so it can draw the tracer + play the fire sound for a remote player's shot.
    #[test]
    fn shots_reach_client() {
        let mut host = Session::host(0).expect("host bind");
        let host_addr = host.local_addr();
        let mut client = Session::join(host_addr).expect("client bind");
        let input = [0.0f32; 4];
        for _ in 0..10 {
            client.send_input(&input);
            host.send_input(&input);
            client.update(0.016);
            host.update(0.016);
            client.update(0.016);
        }
        let mut got = 0;
        for _ in 0..6 {
            host.push_shot(BOT_ID_BASE, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0);
            host.flush_shots(); // broadcast this frame's shots, then clears the host's list
            client.update(0.016);
            if client.shot_count() > 0 {
                got += 1;
                assert_eq!(client.shot_shooter(0), BOT_ID_BASE as i64, "shooter id");
                assert!((client.shot_field(0, 0) - 1.0).abs() < 0.01, "origin x");
                assert!((client.shot_field(0, 5) - 6.0).abs() < 0.01, "endpoint z");
            }
            client.flush_shots();
        }
        assert!(got >= 1, "client received no shot effect");
        // The HOST reads its own pushed shots (shots_out) so it can render them locally too.
        host.push_shot(7, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0);
        assert_eq!(
            host.shot_count(),
            1,
            "host should see its own queued shot for local render"
        );
        host.flush_shots();
        assert_eq!(host.shot_count(), 0, "flush clears the host list");
    }

    // A client's projectile LAUNCH (intent: kind + origin + velocity) is queued on the host,
    // which will simulate it to decide the detonation. The client never states the result.
    #[test]
    fn projectile_intent_queues_on_host() {
        let mut host = Session::host(0).expect("host bind");
        let host_addr = host.local_addr();
        let mut client = Session::join(host_addr).expect("client bind");
        let input = [0.0f32; 4];
        for _ in 0..10 {
            client.send_input(&input);
            host.send_input(&input);
            client.update(0.016);
            host.update(0.016);
            client.update(0.016);
        }
        host.clear_server_projectiles();
        client.projectile_intent(0, [2.0, 1.5, 0.0], [1.0, 0.0, 0.0]); // rocket east
        for _ in 0..6 {
            client.update(0.016);
            host.update(0.016);
        }
        assert!(
            host.server_projectile_count() >= 1,
            "host queued no projectile"
        );
        let cid = client.my_id();
        assert_eq!(host.server_projectile_shooter(0), cid as i64, "shooter id");
        assert_eq!(host.server_projectile_kind(0), 0, "kind = rocket");
        assert!(
            (host.server_projectile_origin(0, 0) - 2.0).abs() < 0.01,
            "origin x"
        );
        assert!(
            (host.server_projectile_vel(0, 0) - 1.0).abs() < 0.01,
            "vel x"
        );
    }

    // The host can OWN a client's hp: it overrides the client's replicated meta, and the
    // client reads that authoritative value back as its own (host-authoritative health).
    #[test]
    fn host_owns_client_hp() {
        let mut host = Session::host(0).expect("host bind");
        let host_addr = host.local_addr();
        let mut client = Session::join(host_addr).expect("client bind");
        client.set_meta(0, 100.0); // the client THINKS it has 100
        let input = [0.0f32; 4];
        for _ in 0..30 {
            client.send_input(&input);
            host.send_input(&input);
            client.update(0.016);
            // Host overrides this client's hp to 37 AFTER the relay each frame (authoritative).
            let cid = client.my_id();
            host.set_player_meta(cid, 0, 37.0);
            host.update(0.016);
            client.update(0.016);
        }
        // The client reads its OWN hp as the host's authoritative value, not its self-report.
        assert!(
            (client.meta(client.my_id(), 0) - 37.0).abs() < 0.01,
            "client hp = {}",
            client.meta(client.my_id(), 0)
        );
    }

    // Transient visuals (loot drops + in-flight projectiles) replicate host -> client so a guest
    // sees others' rockets fly + the loot on the ground.
    #[test]
    fn fx_replicate_to_client() {
        let mut host = Session::host(0).expect("host bind");
        let host_addr = host.local_addr();
        let mut client = Session::join(host_addr).expect("client bind");
        let input = [0.0f32; 4];
        for _ in 0..20 {
            host.set_fx_count(2);
            host.set_fx(0, 4.0, 0.6, -2.0, 1.0); // a shield-cell drop
            host.set_fx(1, 9.0, 1.5, 0.0, 3.0); // a rocket in flight
            client.send_input(&input);
            host.send_input(&input);
            client.update(0.016);
            host.update(0.016);
            client.update(0.016);
        }
        assert_eq!(client.fx_count(), 2, "client should see 2 fx");
        assert!((client.fx_field(0, 0) - 4.0).abs() < 0.01, "drop x");
        assert!((client.fx_field(0, 3) - 1.0).abs() < 0.01, "drop kind");
        assert!((client.fx_field(1, 0) - 9.0).abs() < 0.01, "rocket x");
        assert!((client.fx_field(1, 3) - 3.0).abs() < 0.01, "rocket kind");
    }
}

/// Growth bounds. Every structure here is keyed by something that only ever grows
/// (a frame, a net id), so each test drives the leaking path for many iterations and
/// asserts the structure PLATEAUS. Failing means a persistent server leaks.
#[cfg(test)]
mod growth_bounds_tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// One queued input, in bytes: the unit every `pending` measurement is reported in.
    const PENDING_ENTRY: usize = std::mem::size_of::<(u32, InputBlob)>();

    /// Counts sim invocations so a test can MEASURE per-snapshot replay work directly
    /// rather than timing it - the replay is one sim call per queued input, so the count
    /// is the cost, and it is deterministic so it cannot flake on a loaded machine.
    /// Used by exactly one test, which is what makes a process-global counter sound.
    static SIM_CALLS: AtomicU64 = AtomicU64::new(0);
    extern "C" fn counting_sim(_env: i64, state: i64, input: i64) -> i64 {
        SIM_CALLS.fetch_add(1, Ordering::Relaxed);
        let sum = crate::aurora_f32_load(state, 0) as f32 + crate::aurora_f32_load(input, 0) as f32;
        crate::aurora_f32_store(state, 0, sum as f64);
        0
    }

    // LEAK 1: `Session::pending` grows one entry per frame and is drained only by an ack.
    //
    // The scenario is a host that keeps SENDING but never acknowledges: our uplink is the
    // half that died (loss, a NAT that stopped forwarding, a stalled server input thread).
    // That is the worst case on purpose, because snapshots still arrive, so the reconcile
    // replays the whole queue every single one of them - the queue is a memory leak AND a
    // per-frame cost that grows with it. Snapshots are injected directly instead of coming
    // off a socket so the measurement is exact and the test cannot flake.
    #[test]
    fn unacked_input_queue_is_bounded_and_replay_cost_stays_flat() {
        // Port 9 is discard; nothing on the far end will ever ack, which is the point.
        let dead = SocketAddr::from(([127, 0, 0, 1], 9));
        let mut client = Session::join(dead).expect("client bind");
        client.set_sim(counting_sim as *const () as usize, 0, 4, 3);

        const FRAMES: usize = 3000;
        let mut depth = Vec::with_capacity(FRAMES);
        let mut replay = Vec::with_capacity(FRAMES);
        for f in 0..FRAMES {
            client.send_input(&[1.0, 0.0, 0.0]);
            // The host answers every frame, but `acked` never advances past 0.
            let snap =
                encode_snapshot(1, 0, f as f32 * 0.016, f as u32, 4, &[(1, Player::spawn())]);
            let before = SIM_CALLS.load(Ordering::Relaxed);
            client.on_client_packet(&snap);
            replay.push(SIM_CALLS.load(Ordering::Relaxed) - before);
            depth.push(client.pending.len());
        }

        let peak = *depth.iter().max().unwrap();
        eprintln!(
            "pending after {FRAMES} unacked frames: {} entries = {} bytes (peak {peak}); \
             unbounded would be {FRAMES} entries = {} bytes",
            depth[FRAMES - 1],
            depth[FRAMES - 1] * PENDING_ENTRY,
            FRAMES * PENDING_ENTRY
        );
        eprintln!(
            "replay sim-calls per snapshot: frame 100 = {}, frame 1000 = {}, frame {} = {}",
            replay[100],
            replay[1000],
            FRAMES - 1,
            replay[FRAMES - 1]
        );

        // MEMORY: the queue plateaus at the cap instead of growing with the frame count.
        assert!(
            peak <= PENDING_MAX,
            "pending grew to {peak} entries ({} bytes); cap is {PENDING_MAX}",
            peak * PENDING_ENTRY
        );
        assert_eq!(
            depth[FRAMES - 1],
            PENDING_MAX,
            "a permanently unacked queue should sit exactly at the cap"
        );

        // PER-FRAME COST: the replay is one sim call per queued input, so a bounded queue
        // means a FLAT per-snapshot cost. Once past the cap every frame must cost the same;
        // unbounded, frame N costs N and the run is quadratic.
        let tail = &replay[PENDING_MAX + 1..];
        let (lo, hi) = (tail.iter().min().unwrap(), tail.iter().max().unwrap());
        assert_eq!(
            (lo, hi),
            (&(PENDING_MAX as u64), &(PENDING_MAX as u64)),
            "per-snapshot replay must be flat at {PENDING_MAX}, measured {lo}..{hi}"
        );
        assert!(
            replay[FRAMES - 1] <= replay[PENDING_MAX + 1],
            "per-snapshot cost still scales with elapsed frames"
        );

        // POLICY: a queue pinned at the cap means the host has acknowledged nothing for
        // hundreds of frames, so the session is reported dead even though snapshots keep
        // arriving (the freshness timeout alone cannot see a one-way failure).
        assert!(
            !client.connected(),
            "a client the host never acks must not report as connected"
        );
        // ...and it is derived, not sticky: one real ack and we are live again.
        let last_seq = client.next_seq - 1;
        let snap = encode_snapshot(
            1,
            last_seq,
            FRAMES as f32 * 0.016,
            FRAMES as u32,
            4,
            &[(1, Player::spawn())],
        );
        client.on_client_packet(&snap);
        assert_eq!(client.pending.len(), 0, "a full ack should drain the queue");
        assert!(
            client.connected(),
            "the session must recover the moment the host acks again"
        );
    }

    /// Drive a host and its clients for `frames` lockstep frames over real loopback UDP.
    fn pump(host: &mut Session, clients: &mut [&mut Session], frames: usize) {
        let input = [0.0f32; 4];
        for _ in 0..frames {
            for c in clients.iter_mut() {
                c.send_input(&input);
            }
            host.send_input(&input);
            for c in clients.iter_mut() {
                c.update(0.016);
            }
            host.update(0.016);
            for c in clients.iter_mut() {
                c.update(0.016);
            }
        }
    }

    /// Rotate `visitors` clients through the lobby one at a time, each joining, being
    /// replicated to the long-lived resident, then leaving explicitly. The shape of a
    /// persistent server: one structure keyed by a never-recycled net id per departure.
    /// Returns the resident's net id.
    fn rotate_visitors(host: &mut Session, resident: &mut Session, visitors: usize) -> u32 {
        let addr = host.local_addr();
        pump(host, &mut [resident], 10);
        let rid = resident.my_id();
        assert!(rid >= 1, "the resident should have been admitted");
        for _ in 0..visitors {
            let mut visitor = Session::join(addr).expect("visitor bind");
            pump(host, &mut [resident, &mut visitor], 8);
            visitor.leave();
            pump(host, &mut [resident], 6);
        }
        // Absorb any visitor whose LEAVE datagram was lost, via the 180-tick timeout, so
        // what we measure is the steady state and not packets still in flight.
        pump(host, &mut [resident], 200);
        rid
    }

    // LEAK 2: `SClient::last_sent` is the per-client delta baseline, keyed by a monotonic
    // net id that is never recycled. Every actor that ever entered a client's interest
    // range leaves a Player behind in it, so a long-lived client on a server with rotating
    // players accumulates one forever. Cleanup has to ride the DEPARTURE, which is what
    // `drop_actors` is for.
    #[test]
    fn departed_players_are_shed_from_the_delta_baselines() {
        const BASELINE_ENTRY: usize = std::mem::size_of::<(u32, Player)>();
        const VISITORS: usize = 40;
        let mut host = Session::host(0).expect("host bind");
        let mut resident = Session::join(host.local_addr()).expect("resident bind");
        let rid = rotate_visitors(&mut host, &mut resident, VISITORS);
        let baseline = |h: &Session| -> usize {
            h.clients
                .iter()
                .find(|c| c.id == rid)
                .map(|c| c.last_sent.len())
                .expect("the resident should still be connected")
        };

        // Steady state is the host plus the resident itself; every visitor must be gone.
        let live = host.clients.len() + 1;
        let after = baseline(&host);
        eprintln!(
            "resident delta baseline after {VISITORS} join/leave cycles: {after} entries \
             = {} bytes ({live} actors are actually live); unshed would be {} entries = {} bytes",
            after * BASELINE_ENTRY,
            live + VISITORS,
            (live + VISITORS) * BASELINE_ENTRY
        );
        assert!(
            after <= live,
            "the delta baseline holds {after} entries ({} bytes) but only {live} actors are live",
            after * BASELINE_ENTRY
        );

        // A RETIRED BOT SLOT is the third departure route, and the one that fires most
        // often in a real match (the host frees a bot per human that joins). Bot ids are
        // reused, so a stale baseline here is a correctness bug on top of the leak: the
        // next bot in the slot would read as "unchanged" and not be sent.
        for _ in 0..5 {
            host.set_bot_count(5);
            pump(&mut host, &mut [&mut resident], 1);
        }
        let with_bots = baseline(&host);
        for _ in 0..5 {
            host.set_bot_count(0);
            pump(&mut host, &mut [&mut resident], 1);
        }
        let after_bots = baseline(&host);
        eprintln!(
            "resident delta baseline with 5 bots: {with_bots}; after retiring them: {after_bots}"
        );
        assert_eq!(
            with_bots,
            after + 5,
            "the five bots should have entered the baseline"
        );
        assert_eq!(
            after_bots, after,
            "retiring the bots must take their baseline entries with them"
        );
    }

    // LEAK 3: `LagComp::hist` keeps a snapshot ring per entity and only ever evicts inside
    // a ring it is actively writing, so an entity that departs keeps its whole Vec - and,
    // because the rewound raycast scans every ring, its last capsule stays in the world as
    // an invisible hitbox. Same departure hook as leak 2.
    #[test]
    fn departed_players_are_shed_from_lag_compensation() {
        const VISITORS: usize = 40;
        let mut host = Session::host(0).expect("host bind");
        let mut resident = Session::join(host.local_addr()).expect("resident bind");
        rotate_visitors(&mut host, &mut resident, VISITORS);

        // The host records itself (id 0) plus every live client each tick.
        let live = host.clients.len() + 1;
        let tracked = host.lag.tracked_entities();
        eprintln!(
            "lag-comp rings after {VISITORS} join/leave cycles: {tracked} \
             ({live} actors are actually live); unshed would be {}",
            live + VISITORS
        );
        assert!(
            tracked <= live,
            "lag-comp tracks {tracked} entities but only {live} are live"
        );

        // Retiring a world object is a departure too: its ring must go with it.
        host.set_object_count(6);
        for i in 0..6 {
            host.set_object(i, i as f64 * 3.0, 0.5, 0.0);
        }
        pump(&mut host, &mut [&mut resident], 4);
        let with_objects = host.lag.tracked_entities();
        host.set_object_count(1);
        pump(&mut host, &mut [&mut resident], 4);
        let after_objects = host.lag.tracked_entities();
        eprintln!(
            "lag-comp rings with 6 crates: {with_objects}; after retiring 5: {after_objects}"
        );
        assert_eq!(
            after_objects,
            with_objects - 5,
            "five retired crates must take five rings with them"
        );

        // And a retired BOT slot, the departure route that fires most often in a real
        // match (the host frees a bot per human that joins).
        for _ in 0..5 {
            host.set_bot_count(5);
            pump(&mut host, &mut [&mut resident], 1);
        }
        let with_bots = host.lag.tracked_entities();
        for _ in 0..5 {
            host.set_bot_count(0);
            pump(&mut host, &mut [&mut resident], 1);
        }
        let after_bots = host.lag.tracked_entities();
        eprintln!("lag-comp rings with 5 bots: {with_bots}; after retiring them: {after_bots}");
        assert_eq!(
            with_bots,
            after_objects + 5,
            "the five bots should have been recorded"
        );
        assert_eq!(
            after_bots, after_objects,
            "retiring the bots must take their rings with them"
        );
    }

    /// A deterministic integrator whose f32 arithmetic is EXACT (integer-valued adds), so
    /// the settled result does not depend on how the reconcile happened to group the replay.
    /// That is what makes a bit-exact before/after fingerprint meaningful over a real socket.
    extern "C" fn exact_sim(_env: i64, state: i64, input: i64) -> i64 {
        let ld = |b: i64, i: i64| crate::aurora_f32_load(b, i) as f32;
        let st = |i: i64, v: f32| crate::aurora_f32_store(state, i, v as f64);
        st(0, ld(state, 0) + ld(input, 0));
        st(2, ld(state, 2) + ld(input, 1));
        0
    }

    // Bounding `pending` and dropping the per-snapshot copy must be INERT for a healthy
    // session: client prediction and server reconciliation both run through that queue, so
    // any change here would show up in play as rubber-banding rather than as a red test.
    // This drives a deterministic 3-client session, prints every resulting position as raw
    // f32 bits so a before/after run diffs exactly, and pins the two properties that make
    // the change inert: prediction still lands EXACTLY on the host's authority, and a
    // healthy queue never comes near the cap that would drop anything.
    #[test]
    fn healthy_multi_client_session_behaviour_is_unchanged() {
        const CLIENTS: usize = 3;
        // Deliberately coprime with both input cycles (7 and 5) so no client's displacement
        // sums back to a trivial zero - a fingerprint of 0.0 would prove nothing.
        const FRAMES: usize = 303;
        let mut host = Session::host(0).expect("host bind");
        host.set_sim(exact_sim as *const () as usize, 0, 4, 3);
        let addr = host.local_addr();
        let mut cs: Vec<Session> = (0..CLIENTS)
            .map(|_| {
                let mut c = Session::join(addr).expect("client bind");
                c.set_sim(exact_sim as *const () as usize, 0, 4, 3);
                c
            })
            .collect();

        let mut peak_pending = 0usize;
        for f in 0..FRAMES {
            for (i, c) in cs.iter_mut().enumerate() {
                // A fixed per-client cycle: deterministic, zero-mean, and small enough that
                // every actor stays inside the default interest radius (so culling is live).
                let vx = ((f + i) % 7) as f32 - 3.0;
                let vz = ((f + 2 * i) % 5) as f32 - 2.0;
                c.send_input(&[vx, vz, 0.0]);
                peak_pending = peak_pending.max(c.pending.len());
            }
            host.send_input(&[0.0, 0.0, 0.0]);
            for c in cs.iter_mut() {
                c.update(0.016);
            }
            host.update(0.016);
            for c in cs.iter_mut() {
                c.update(0.016);
            }
        }
        // Settle with no further input so every outstanding ack lands. Prediction and
        // authority are then the same sum of the same inputs, which is a fingerprint of the
        // whole predict/reconcile path that does not depend on packet timing.
        for _ in 0..60 {
            for c in cs.iter_mut() {
                c.update(0.016);
            }
            host.update(0.016);
            for c in cs.iter_mut() {
                c.update(0.016);
            }
        }

        for c in cs.iter() {
            let id = c.my_id();
            let auth = (
                (host.px(id) as f32).to_bits(),
                (host.pz(id) as f32).to_bits(),
            );
            let pred = ((c.px(id) as f32).to_bits(), (c.pz(id) as f32).to_bits());
            eprintln!(
                "FINGERPRINT id={id} authority=({:#010x},{:#010x}) predicted=({:#010x},{:#010x})",
                auth.0, auth.1, pred.0, pred.1
            );
            assert_eq!(
                auth, pred,
                "client {id} prediction must land exactly on the host's authority"
            );
            assert_eq!(c.pending.len(), 0, "a settled queue should be empty");
        }
        eprintln!("FINGERPRINT peak_pending={peak_pending} entries (cap {PENDING_MAX})");
        assert!(
            peak_pending * 8 < PENDING_MAX,
            "a healthy session must sit far below the cap, saw {peak_pending}"
        );
    }
}
