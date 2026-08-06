//! The netcode against a HOSTILE or LOSSY peer.
//!
//! Every test here is a defect that was measured first: a forged datagram that
//! moved somebody else's body, a duplicated packet that moved a client twice as
//! far, one absurd sequence number that froze a player for the life of the
//! session, a swing whose reach came off the wire, a shot that started 59 m from
//! the shooter, forty objects of which twenty-eight arrived.
//!
//! They forge bytes BY HAND rather than calling the module's own encoders. That
//! is deliberate: a check that shares the bug's source cannot see the bug. The
//! wire layout is written out here in full, so if the module changes what it
//! sends, these fail loudly instead of agreeing with it.

use std::net::{SocketAddr, UdpSocket};
use std::time::{Duration, Instant};

use aurora_runtime::Session;

// --- the wire, spelled out independently of the implementation ---

const TAG_INPUT: u8 = 1;
const TAG_SNAPSHOT: u8 = 2;
const TAG_FIRE: u8 = 3;
const TAG_LEAVE: u8 = 11;
const TAG_MELEE: u8 = 14;
const TAG_HELLO: u8 = 15;
const TAG_COOKIE: u8 = 16;
const PROTO_VERSION: u8 = 1;

/// tag + token + cookie.
const CLIENT_HDR: usize = 17;
const META_LEN: usize = 24;
const NAME_MAX: usize = 20;
/// The largest datagram the protocol may put on the wire.
const MAX_DATAGRAM: usize = 1200;

fn be32(v: u32) -> [u8; 4] {
    v.to_be_bytes()
}
fn bef32(v: f32) -> [u8; 4] {
    v.to_be_bytes()
}
fn be64(v: u64) -> [u8; 8] {
    v.to_be_bytes()
}

/// A Rust stand-in for an Aurora sim: integrate x/z by an input velocity.
/// State: [x, y, z, yaw, vx, _, vz]. Input: [vx, vz, dt].
extern "C" fn sim(_env: i64, state: i64, input: i64) -> i64 {
    let ld = |b: i64, i: i64| aurora_runtime::aurora_f32_load(b, i) as f32;
    let st = |i: i64, v: f32| aurora_runtime::aurora_f32_store(state, i, v as f64);
    let (vx, vz, dt) = (ld(input, 0), ld(input, 1), ld(input, 2));
    st(0, ld(state, 0) + vx * dt);
    st(2, ld(state, 2) + vz * dt);
    st(4, vx);
    st(6, vz);
    0
}
const STATE_LEN: usize = 7;
const INPUT_LEN: usize = 3;
const DT_SLOT: i32 = 2;

fn install(s: &mut Session) {
    s.set_sim(sim as *const () as usize, 0, STATE_LEN, INPUT_LEN);
    s.set_dt_input_slot(DT_SLOT);
}

fn new_host() -> Session {
    let mut h = Session::host(0).unwrap();
    install(&mut h);
    h
}

const DT: f32 = 1.0 / 60.0;

/// One round of the loop a game runs. The sleep is what lets loopback deliver.
fn pump(host: &mut Session, clients: &mut [&mut Session]) {
    for c in clients.iter_mut() {
        c.update(DT);
    }
    host.update(DT);
    std::thread::sleep(Duration::from_micros(300));
    for c in clients.iter_mut() {
        c.update(DT);
    }
}

/// Run a real client until the host has admitted it, or fail saying so.
fn handshake(host: &mut Session, c: &mut Session) -> u32 {
    for _ in 0..200 {
        c.send_input(&[0.0, 0.0, DT]);
        pump(host, &mut [c]);
        if c.my_id() >= 1 {
            return c.my_id();
        }
    }
    panic!("the client never completed the join handshake");
}

/// Every networked id the host currently holds.
fn client_ids(host: &Session) -> Vec<i64> {
    (0..host.player_count())
        .map(|i| host.player_id_at(i))
        .filter(|&id| id >= 1)
        .collect()
}
/// The first networked id the host holds.
fn first_client_id(host: &Session) -> u32 {
    *client_ids(host)
        .first()
        .expect("the host holds no networked client") as u32
}

// --- a hand-rolled client, which is how a hostile peer actually looks ---

/// A raw socket that speaks the protocol itself, so a test can send exactly what
/// it wants: a duplicate, an absurd sequence number, a forged token, a swing.
struct RawClient {
    sock: UdpSocket,
    host: SocketAddr,
    token: u64,
    cookie: u64,
    seq: u32,
}

impl RawClient {
    /// Bind, complete the cookie round trip against a live host, and return.
    fn join(host_sess: &mut Session, token: u64) -> RawClient {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        sock.set_nonblocking(true).unwrap();
        let host = host_sess.local_addr();
        let mut hello = vec![TAG_HELLO, PROTO_VERSION];
        hello.extend_from_slice(&be64(token));
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            assert!(Instant::now() < deadline, "no cookie from the host");
            sock.send_to(&hello, host).unwrap();
            host_sess.update(DT);
            std::thread::sleep(Duration::from_micros(500));
            let mut buf = [0u8; MAX_DATAGRAM + 1];
            while let Ok((n, _)) = sock.recv_from(&mut buf) {
                if n >= 17
                    && buf[0] == TAG_COOKIE
                    && u64::from_be_bytes(buf[1..9].try_into().unwrap()) == token
                {
                    return RawClient {
                        sock,
                        host,
                        token,
                        cookie: u64::from_be_bytes(buf[9..17].try_into().unwrap()),
                        seq: 0,
                    };
                }
            }
        }
    }

    fn hdr(&self, tag: u8) -> Vec<u8> {
        let mut b = vec![tag];
        b.extend_from_slice(&be64(self.token));
        b.extend_from_slice(&be64(self.cookie));
        b
    }

    /// One TAG_INPUT with an explicit sequence number and input blob, so a test can
    /// duplicate it, reorder it, or make it absurd.
    fn input_at(&self, seq: u32, blob: &[f32]) -> Vec<u8> {
        let mut b = self.hdr(TAG_INPUT);
        b.extend_from_slice(&be32(seq));
        for v in blob {
            b.extend_from_slice(&bef32(*v));
        }
        for _ in 0..META_LEN {
            b.extend_from_slice(&bef32(0.0));
        }
        b.extend_from_slice(&[0u8; NAME_MAX]);
        for _ in 0..STATE_LEN {
            b.extend_from_slice(&bef32(0.0));
        }
        b.extend_from_slice(&be64(0));
        b
    }

    fn send_move(&mut self, vx: f32, vz: f32) {
        self.seq += 1;
        let pkt = self.input_at(self.seq, &[vx, vz, DT]);
        self.send(&pkt);
    }

    fn send(&self, pkt: &[u8]) {
        self.sock.send_to(pkt, self.host).unwrap();
    }

    /// Drive the host until it has a body for this raw client, and return THAT
    /// client's net id.
    ///
    /// The id has to be the one that APPEARED, not the first the host holds. It was
    /// the latter, and the mutation suite caught it: with two raw clients both
    /// `establish` calls returned id 1, so a test comparing an honest client against
    /// a cheating one was measuring the same body twice and could not have failed.
    fn establish(&mut self, host: &mut Session) -> u32 {
        let before = client_ids(host);
        for _ in 0..30 {
            self.send_move(0.0, 0.0);
            host.update(DT);
            std::thread::sleep(Duration::from_micros(300));
        }
        let after = client_ids(host);
        *after
            .iter()
            .find(|id| !before.contains(id))
            .expect("the host never admitted this raw client") as u32
    }
}

// =====================================================================
// 1. The client accepts nothing from anyone but its host.
// =====================================================================

/// A forged snapshot from an unrelated socket used to be authoritative over the
/// receiving client: the recv loop read `from` and then threw it away, and the
/// socket was unconnected, so the kernel filtered nothing. Measured: one
/// hand-forged datagram moved the local player from x=2.33 to x=999.
#[test]
fn an_off_path_datagram_cannot_move_the_local_player() {
    let mut host = new_host();
    let mut client = Session::join(host.local_addr()).unwrap();
    install(&mut client);
    let id = handshake(&mut host, &mut client);
    for _ in 0..20 {
        client.send_input(&[1.0, 0.0, DT]);
        pump(&mut host, &mut [&mut client]);
    }
    let before = client.px(id);

    // A snapshot claiming this client is at x=999, from a socket the client has
    // never heard of.
    let attacker = UdpSocket::bind("127.0.0.1:0").unwrap();
    let mut pkt = vec![TAG_SNAPSHOT];
    pkt.extend_from_slice(&be32(id)); // your_id
    pkt.extend_from_slice(&be32(9999)); // acked
    pkt.extend_from_slice(&bef32(100.0)); // tick
    pkt.extend_from_slice(&(1u16).to_be_bytes()); // count
    pkt.push(STATE_LEN as u8);
    pkt.extend_from_slice(&be32(id));
    for v in [999.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] {
        pkt.extend_from_slice(&bef32(v));
    }
    for _ in 0..META_LEN {
        pkt.extend_from_slice(&bef32(7.5));
    }
    pkt.extend_from_slice(&[0u8; NAME_MAX]);
    pkt.extend_from_slice(&be64(0));
    for _ in 0..5 {
        attacker.send_to(&pkt, client.local_addr()).unwrap();
        std::thread::sleep(Duration::from_micros(500));
        client.update(DT);
    }

    let after = client.px(id);
    assert!(
        (after - before).abs() < 5.0,
        "an off-path datagram moved the local player from {before} to {after}"
    );
    assert!(
        client.meta(id, 0).abs() < 0.001,
        "an off-path datagram rewrote the local player's metadata: {}",
        client.meta(id, 0)
    );
}

// =====================================================================
// 2. Input rate is not movement rate, and a duplicate is simulated once.
// =====================================================================

/// A link that duplicates every datagram - no attacker at all - used to move a
/// client exactly twice as far, because the dedupe compared against the APPLIED
/// high-water mark and that only moves at drain.
#[test]
fn a_duplicated_input_datagram_is_simulated_once() {
    let mut host = new_host();
    let mut raw = RawClient::join(&mut host, 0x1111_2222_3333_4444);
    let id = raw.establish(&mut host);
    let start = host.px(id);

    // 30 inputs of 6 m/s for 1/60 s, each put on the wire TWICE.
    for _ in 0..30 {
        raw.seq += 1;
        let pkt = raw.input_at(raw.seq, &[6.0, 0.0, DT]);
        raw.send(&pkt);
        raw.send(&pkt);
        host.update(DT);
        std::thread::sleep(Duration::from_micros(400));
    }
    for _ in 0..20 {
        host.update(DT);
        std::thread::sleep(Duration::from_micros(100));
    }
    let moved = host.px(id) - start;
    let once = 30.0 * 6.0 * DT as f64;
    assert!(
        moved > once * 0.7,
        "the honest half of the stream did not arrive: {moved:.4} m of {once:.4} m"
    );
    assert!(
        moved < once * 1.5,
        "a duplicating link moved the client {moved:.4} m; one application is {once:.4} m"
    );
}

/// A client that sends ten inputs per host frame used to travel exactly ten times
/// as far as one that sent one. The host now spends a budget of simulated time
/// that only the real clock refills.
#[test]
fn input_rate_is_not_movement_rate() {
    let mut host = new_host();
    let mut honest = RawClient::join(&mut host, 0xAAAA_0000_0000_0001);
    let hid = honest.establish(&mut host);
    let mut cheat = RawClient::join(&mut host, 0xAAAA_0000_0000_0002);
    let cid = cheat.establish(&mut host);
    let (h0, c0) = (host.px(hid), host.px(cid));

    for _ in 0..60 {
        honest.send_move(6.0, 0.0);
        for _ in 0..10 {
            cheat.send_move(6.0, 0.0);
        }
        host.update(DT);
        std::thread::sleep(Duration::from_micros(500));
    }
    for _ in 0..30 {
        host.update(DT);
        std::thread::sleep(Duration::from_micros(100));
    }
    let honest_d = host.px(hid) - h0;
    let cheat_d = host.px(cid) - c0;
    assert!(honest_d > 1.0, "the honest client must move: {honest_d:.3}");
    assert!(
        cheat_d < honest_d * 2.0,
        "10x input bought {cheat_d:.3} m against the honest {honest_d:.3} m"
    );
}

// =====================================================================
// 3. One absurd sequence number does not freeze a body forever.
// =====================================================================

/// `acked_seq` was a high-water mark and the guard was `seq > acked_seq`, so ONE
/// packet claiming u32::MAX discarded every honest input for the life of the
/// session. Measured: 180 inputs after it moved the client 0.0000 m.
#[test]
fn one_absurd_sequence_number_does_not_freeze_the_client() {
    let mut host = new_host();
    let mut raw = RawClient::join(&mut host, 0x5555_6666_7777_8888);
    let id = raw.establish(&mut host);

    for _ in 0..20 {
        raw.send_move(6.0, 0.0);
        host.update(DT);
        std::thread::sleep(Duration::from_micros(400));
    }
    for _ in 0..20 {
        host.update(DT);
    }
    let after_20 = host.px(id);

    // ONE packet from the far end of the sequence space.
    let poison = raw.input_at(u32::MAX, &[6.0, 0.0, DT]);
    raw.send(&poison);
    host.update(DT);
    std::thread::sleep(Duration::from_micros(600));
    host.update(DT);

    for _ in 0..60 {
        raw.send_move(6.0, 0.0);
        host.update(DT);
        std::thread::sleep(Duration::from_micros(400));
    }
    for _ in 0..30 {
        host.update(DT);
    }
    let moved_after = host.px(id) - after_20;
    assert!(
        moved_after > 1.0,
        "after one seq=u32::MAX packet the client moved {moved_after:.4} m further"
    );
}

// =====================================================================
// 4. The host's decisions land on a frame with no input.
// =====================================================================

/// `impulse` and `respawn_pending` were consumed into locals ABOVE the drain
/// loop, so on any frame where a client's inbox was empty the loop body never ran
/// and the authority's decision was silently gone. One lost datagram was enough.
#[test]
fn a_forced_respawn_lands_on_a_frame_with_no_input() {
    // The sim teleports to the spawn slots when the trigger slot is high.
    // Input layout: [vx, vz, dt, trigger, sx, sy, sz].
    extern "C" fn resp_sim(_env: i64, state: i64, input: i64) -> i64 {
        let ld = |b: i64, i: i64| aurora_runtime::aurora_f32_load(b, i) as f32;
        let st = |i: i64, v: f32| aurora_runtime::aurora_f32_store(state, i, v as f64);
        if ld(input, 3) > 0.5 {
            st(0, ld(input, 4));
            st(1, ld(input, 5));
            st(2, ld(input, 6));
            return 0;
        }
        let (vx, vz, dt) = (ld(input, 0), ld(input, 1), ld(input, 2));
        st(0, ld(state, 0) + vx * dt);
        st(2, ld(state, 2) + vz * dt);
        0
    }
    let mut host = Session::host(0).unwrap();
    host.set_sim(resp_sim as *const () as usize, 0, STATE_LEN, 7);
    host.set_dt_input_slot(DT_SLOT);
    host.set_respawn_trigger_slot(3);
    host.set_spawn_input_slot(4);

    let mut raw = RawClient::join(&mut host, 0x9999_0000_0000_0001);
    let idle = [0.0f32, 0.0, DT, 0.0, 0.0, 0.0, 0.0];
    for s in 1..=30u32 {
        let pkt = raw.input_at(s, &idle);
        raw.send(&pkt);
        host.update(DT);
        std::thread::sleep(Duration::from_micros(400));
    }
    raw.seq = 30;
    let id = first_client_id(&host);

    host.respawn_client(id, [50.0, 60.0, 70.0]);
    host.force_respawn(id);
    // ...and now the client goes SILENT. Not one datagram.
    for _ in 0..40 {
        host.update(DT);
        std::thread::sleep(Duration::from_micros(150));
    }
    assert!(
        (host.px(id) - 50.0).abs() < 0.01 && (host.pz(id) - 70.0).abs() < 0.01,
        "a forced respawn to (50,60,70) left the client at ({:.2}, {:.2})",
        host.px(id),
        host.pz(id)
    );
}

// =====================================================================
// 5. The host owns the weapon.
// =====================================================================

/// `reach` and `arc` used to come off the wire straight into the rewound sweep,
/// which bounds the arc and does not bound the reach at all: one swing sent with
/// reach = 1e9 queued authoritative damage against every player on the map.
///
/// Two halves, and both are needed. The wire cannot DESCRIBE a swing any more -
/// a melee datagram is a fixed 46 bytes with no room for a reach - and the host's
/// own table is what decides, which the same swing resolving differently after
/// `set_weapon` proves.
#[test]
fn the_reach_of_a_swing_is_the_hosts_not_the_wires() {
    let mut host = new_host();
    host.set_dedicated(); // no host body sitting on the swing's origin
    host.set_shot_tolerance(50.0); // this test is about reach, not the origin check
    let mut raw = RawClient::join(&mut host, 0x0BAD_0BAD_0BAD_0001);
    let swinger = raw.establish(&mut host);

    // A second body, parked 4 m from the origin the swing will claim.
    host.set_bot_count(1);
    host.set_bot(0, 4.0, 0.0, 0.0, 0.0);
    for _ in 0..5 {
        host.update(DT);
    }

    // The swing: from the origin, facing +x, weapon 7.
    let mut swing = raw.hdr(TAG_MELEE);
    swing.extend_from_slice(&bef32(host.session_time())); // view time
    for v in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0] {
        swing.extend_from_slice(&bef32(v));
    }
    swing.push(7);
    assert_eq!(
        swing.len(),
        CLIENT_HDR + 29,
        "a swing carries a view time, an origin, a facing and a weapon id - nothing else"
    );

    // Weapon 7 reaches 1 m: the body 4 m away is out of reach.
    host.set_weapon(7, 1.0, 180.0, 100.0);
    host.clear_server_hits();
    for _ in 0..3 {
        raw.send(&swing);
        host.update(DT);
        std::thread::sleep(Duration::from_micros(400));
        host.update(DT);
    }
    assert_eq!(
        host.server_hit_count(),
        0,
        "a 1 m weapon reached a body 4 m away"
    );

    // The SAME datagram, after the host says weapon 7 reaches 6 m: it connects.
    // Nothing about the swing changed, which is what makes this discriminating.
    host.set_weapon(7, 6.0, 180.0, 100.0);
    host.clear_server_hits();
    for _ in 0..4 {
        raw.send(&swing);
        host.update(DT);
        std::thread::sleep(Duration::from_micros(400));
        host.update(DT);
        if host.server_hit_count() > 0 {
            break;
        }
    }
    assert!(
        host.server_hit_count() > 0,
        "a 6 m weapon did not reach a body 4 m away"
    );
    assert_eq!(host.server_hit_shooter(0), swinger as i64);
}

// =====================================================================
// 6. A shot must start near the shooter's own body.
// =====================================================================

/// The origin was never compared with anything. Measured: the host held A at
/// x=2.00 and validated a shot from A that started at x=61.00, queueing
/// authoritative damage.
#[test]
fn a_shot_that_starts_far_from_the_shooter_is_refused() {
    let mut host = new_host();
    host.set_dedicated();
    let mut raw = RawClient::join(&mut host, 0x0F1F_2F3F_4F5F_6F70);
    let shooter = raw.establish(&mut host);
    let sx = host.px(shooter) as f32;

    // A target directly ahead, reachable from either origin.
    host.set_bot_count(1);
    host.set_bot(0, (sx + 64.0) as f64, 0.0, 0.0, 0.0);
    for _ in 0..5 {
        host.update(DT);
    }

    let fire_from = |c: &RawClient, ox: f32, t: f32| {
        let mut b = c.hdr(TAG_FIRE);
        b.extend_from_slice(&bef32(t));
        for v in [ox, 0.0f32, 0.0, 1.0, 0.0, 0.0] {
            b.extend_from_slice(&bef32(v));
        }
        b.push(0);
        b
    };

    // The far shot: 59 m from where the host believes the shooter is.
    host.clear_server_hits();
    for _ in 0..3 {
        let t = host.session_time();
        raw.send(&fire_from(&raw, sx + 59.0, t));
        host.update(DT);
        std::thread::sleep(Duration::from_micros(400));
        host.update(DT);
    }
    assert_eq!(
        host.server_hit_count(),
        0,
        "a shot starting 59 m from the shooter was validated"
    );

    // The CONTROL, which is what makes the refusal mean something: the same aim
    // from the shooter's own body is accepted.
    host.clear_server_hits();
    for _ in 0..4 {
        let t = host.session_time();
        raw.send(&fire_from(&raw, sx, t));
        host.update(DT);
        std::thread::sleep(Duration::from_micros(400));
        host.update(DT);
        if host.server_hit_count() > 0 {
            break;
        }
    }
    assert!(
        host.server_hit_count() > 0,
        "an honest shot from the shooter's own position was refused too"
    );
}

// =====================================================================
// 7. Identity is a token, not a source address.
// =====================================================================

/// `TAG_LEAVE` was keyed on `c.addr == from`, so one forged datagram kicked
/// whoever it named. It carries a token now, and an attacker does not have it.
#[test]
fn a_forged_leave_cannot_kick_another_player() {
    let mut host = new_host();
    let mut client = Session::join(host.local_addr()).unwrap();
    install(&mut client);
    let id = handshake(&mut host, &mut client);

    let attacker = UdpSocket::bind("127.0.0.1:0").unwrap();
    for guess in 0..64u64 {
        let mut b = vec![TAG_LEAVE];
        b.extend_from_slice(&be64(guess));
        b.extend_from_slice(&be64(guess.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        attacker.send_to(&b, host.local_addr()).unwrap();
    }
    for _ in 0..10 {
        host.update(DT);
        std::thread::sleep(Duration::from_micros(200));
    }
    assert!(
        (0..host.player_count()).any(|i| host.player_id_at(i) == id as i64),
        "a forged TAG_LEAVE removed player {id}"
    );
}

/// Eight throwaway sockets sending ONE input each used to fill an eight-slot
/// lobby, because a slot was allocated on the first datagram from an unseen
/// address. A slot now costs a completed round trip.
#[test]
fn stray_datagrams_cannot_exhaust_the_lobby() {
    let mut host = new_host();
    host.set_max_clients(4);

    // Eight senders that never read a reply, each with a token and a made-up cookie.
    let mut socks = Vec::new();
    for i in 0..8u64 {
        let s = UdpSocket::bind("127.0.0.1:0").unwrap();
        let mut b = vec![TAG_INPUT];
        b.extend_from_slice(&be64(0xDEAD_0000 + i));
        b.extend_from_slice(&be64(0xBEEF_0000 + i)); // a cookie it cannot know
        b.extend_from_slice(&be32(1));
        for v in [0.0f32, 0.0, DT] {
            b.extend_from_slice(&bef32(v));
        }
        for _ in 0..META_LEN {
            b.extend_from_slice(&bef32(0.0));
        }
        b.extend_from_slice(&[0u8; NAME_MAX]);
        for _ in 0..STATE_LEN {
            b.extend_from_slice(&bef32(0.0));
        }
        b.extend_from_slice(&be64(0));
        s.send_to(&b, host.local_addr()).unwrap();
        socks.push(s);
    }
    for _ in 0..20 {
        host.update(DT);
        std::thread::sleep(Duration::from_micros(200));
    }

    let mut real = Session::join(host.local_addr()).unwrap();
    install(&mut real);
    let id = handshake(&mut host, &mut real);
    assert!(
        !real.rejected(),
        "a real player was rejected: stray datagrams had taken the lobby"
    );
    assert!(id >= 1);
}

// =====================================================================
// 8. One datagram size, and nothing silently truncated.
// =====================================================================

/// `encode_objects` was one unchunked datagram of `3 + n*72` bytes. Measured: a
/// host published 40 objects and its client saw 28, with no error anywhere.
#[test]
fn an_object_list_larger_than_one_datagram_arrives_whole() {
    let mut host = new_host();
    let mut client = Session::join(host.local_addr()).unwrap();
    install(&mut client);
    handshake(&mut host, &mut client);

    const N: usize = 40;
    host.set_object_count(N);
    for i in 0..N {
        host.set_object(i, i as f64, 0.0, -(i as f64));
    }
    for _ in 0..60 {
        client.send_input(&[0.0, 0.0, DT]);
        pump(&mut host, &mut [&mut client]);
    }
    assert_eq!(
        client.object_count(),
        N,
        "the client received {} of {N} objects",
        client.object_count()
    );
    assert_eq!(client.object_pos(N - 1, 0), (N - 1) as f64);
    assert_eq!(client.object_pos(N - 1, 2), -((N - 1) as f64));
}

/// A nine-actor snapshot at `state_len = 32` is 2324 bytes; the receive buffer was
/// 2048, and two actors vanished from every snapshot the client ever saw. The
/// SMALL case is the control - it passed before and must still pass - and that is
/// what makes the large case discriminating.
#[test]
fn a_snapshot_larger_than_one_datagram_carries_every_actor() {
    for state_len in [4usize, 32usize] {
        let mut host = Session::host(0).unwrap();
        host.set_sim(sim as *const () as usize, 0, state_len, INPUT_LEN);
        host.set_dt_input_slot(DT_SLOT);
        let mut client = Session::join(host.local_addr()).unwrap();
        client.set_sim(sim as *const () as usize, 0, state_len, INPUT_LEN);
        client.set_dt_input_slot(DT_SLOT);
        handshake(&mut host, &mut client);

        host.set_bot_count(8);
        for i in 0..8 {
            host.set_bot(i, i as f64 * 0.5, 0.0, 0.0, 0.0);
        }
        for _ in 0..60 {
            client.send_input(&[0.0, 0.0, DT]);
            pump(&mut host, &mut [&mut client]);
        }
        // the host + 8 bots + itself = 10 ids on the client.
        assert_eq!(
            client.player_count(),
            10,
            "at state_len={state_len} the client sees {} of 10 actors",
            client.player_count()
        );
        for i in 0..8u32 {
            let x = client.px(1000 + i);
            assert!(
                (x - i as f64 * 0.5).abs() < 0.01,
                "at state_len={state_len} bot {i} is at {x}, not {}",
                i as f64 * 0.5
            );
        }
    }
}

/// The boundary, at n and n+1 entries, where the small case passing is exactly
/// what makes the large case mean something.
#[test]
fn a_world_array_at_and_past_one_datagram_arrives_whole() {
    // A chunk holds (1200 - 12) / 4 = 297 floats.
    for n in [297usize, 298usize, 1000usize] {
        let mut host = new_host();
        let mut client = Session::join(host.local_addr()).unwrap();
        install(&mut client);
        handshake(&mut host, &mut client);
        host.set_world_len(0, n);
        for i in 0..n {
            host.set_world(0, i, (i * 3 + 1) as f64);
        }
        for _ in 0..60 {
            client.send_input(&[0.0, 0.0, DT]);
            pump(&mut host, &mut [&mut client]);
        }
        assert_eq!(client.world_len(0), n, "n={n}: the client never adopted it");
        assert_eq!(
            client.world(0, n - 1),
            ((n - 1) * 3 + 1) as f64,
            "n={n}: last entry"
        );
    }
}

// =====================================================================
// 9. The rewind is a TIME, so it does not depend on anyone's frame rate.
// =====================================================================

/// The identical physical situation at two host frame rates. It used to hit at
/// 60 Hz and miss at 240 Hz, because the rewind was three TICKS and a tick was
/// however long the caller's frame happened to be.
#[test]
fn the_rewind_does_not_depend_on_the_host_frame_rate() {
    /// A target crossing +Z at 20 m/s, 60 m ahead of the shooter. The shot is
    /// aimed at where an interpolating client SEES it - one INTERP_DELAY (0.05 s)
    /// behind - so it hits exactly when the rewind is that long, and misses when
    /// it is not: 1 m of target travel against a 0.6 m capsule.
    fn run(host_dt: f32) -> bool {
        let mut host = new_host();
        host.set_dedicated();
        let mut raw = RawClient::join(&mut host, 0xC10C_C10C_0000_0001);
        let shooter = raw.establish(&mut host);
        let sx = host.px(shooter) as f32;

        host.set_bot_count(1);
        let mut z = 0.0f32;
        for _ in 0..(0.5 / host_dt) as usize {
            z += 20.0 * host_dt;
            host.set_bot(0, (sx + 60.0) as f64, 0.0, z as f64, 0.0);
            host.update(host_dt);
        }
        let t_shot = host.session_time();
        let z_seen = z - 20.0 * 0.05;
        let (dx, dz) = (60.0f32, z_seen);
        let l = (dx * dx + dz * dz).sqrt();

        let mut b = raw.hdr(TAG_FIRE);
        b.extend_from_slice(&bef32(t_shot - 0.05));
        for v in [sx, 0.0, 0.0, dx / l, 0.0, dz / l] {
            b.extend_from_slice(&bef32(v));
        }
        b.push(0);
        host.clear_server_hits();
        for _ in 0..4 {
            raw.send(&b);
            host.update(host_dt);
            std::thread::sleep(Duration::from_micros(400));
            host.update(host_dt);
            if host.server_hit_count() > 0 {
                return true;
            }
        }
        false
    }
    let slow = run(1.0 / 60.0);
    let fast = run(1.0 / 240.0);
    assert!(
        slow && fast,
        "the same aimed shot resolved differently by host frame rate: 60 Hz {slow}, 240 Hz {fast}"
    );
}

// =====================================================================
// 10. An oversize datagram is refused, not silently truncated.
// =====================================================================

/// `recv_from` fills the buffer and throws the rest away with no error, so a
/// datagram longer than the protocol can legally send used to arrive looking like
/// a short, valid one. The buffer is one byte longer than legal now, so the
/// difference is visible - and an oversize datagram is refused whole.
#[test]
fn an_oversize_datagram_is_refused_whole() {
    let mut host = new_host();
    let mut raw = RawClient::join(&mut host, 0x7777_0000_0000_0001);
    let id = raw.establish(&mut host);
    let start = host.px(id);

    // 30 legal-looking inputs, each padded past the limit.
    for _ in 0..30 {
        raw.seq += 1;
        let mut pkt = raw.input_at(raw.seq, &[6.0, 0.0, DT]);
        pkt.resize(MAX_DATAGRAM + 200, 0);
        raw.send(&pkt);
        host.update(DT);
        std::thread::sleep(Duration::from_micros(400));
    }
    for _ in 0..20 {
        host.update(DT);
    }
    let moved = host.px(id) - start;
    assert!(
        moved.abs() < 0.05,
        "an oversize datagram was decoded anyway: the client moved {moved:.4} m"
    );

    // The CONTROL: the identical input at a legal size does move it, so the
    // refusal above is about the SIZE and not about anything else.
    let base = host.px(id);
    for _ in 0..30 {
        raw.send_move(6.0, 0.0);
        host.update(DT);
        std::thread::sleep(Duration::from_micros(400));
    }
    for _ in 0..20 {
        host.update(DT);
    }
    assert!(
        host.px(id) - base > 1.0,
        "the legal-size control did not move either: {:.4} m",
        host.px(id) - base
    );
}

// =====================================================================
// 11. A client may not fire as fast as it can send.
// =====================================================================

/// Nothing bounded how many shots or swings a client could ask the host to
/// validate. Each accepted one costs a lag-comp sweep over every recorded entity
/// and pushes a record the host's game drains and applies DAMAGE from, so a
/// client firing every datagram it can send was a frame-budget hazard and a
/// damage amplifier at the same time.
///
/// The control matters as much as the cap: one shot must still land, or a netcode
/// that refuses every shot would pass.
#[test]
fn a_client_cannot_fire_faster_than_the_rate_limit() {
    let mut host = new_host();
    host.set_dedicated();
    let mut raw = RawClient::join(&mut host, 0x2222_3333_4444_5555);
    let shooter = raw.establish(&mut host);
    let sx = host.px(shooter) as f32;

    let shot = |c: &RawClient, t: f32| {
        let mut b = c.hdr(TAG_FIRE);
        b.extend_from_slice(&bef32(t));
        for v in [sx, 0.0f32, 0.0, 1.0, 0.0, 0.0] {
            b.extend_from_slice(&bef32(v));
        }
        b.push(0);
        b
    };

    // THE CONTROL first, while the bucket is full: one honest shot is announced.
    let t = host.session_time();
    raw.send(&shot(&raw, t));
    host.update(DT);
    std::thread::sleep(Duration::from_micros(500));
    host.update(DT);
    assert!(
        host.shot_count() >= 1,
        "an honest single shot was refused; the cap below would then mean nothing"
    );
    host.flush_shots();

    // Now 200 of them between two host frames.
    let t = host.session_time();
    for _ in 0..200 {
        raw.send(&shot(&raw, t));
    }
    host.update(DT);
    std::thread::sleep(Duration::from_millis(2));
    host.update(DT);
    let announced = host.shot_count();
    assert!(
        announced <= 12,
        "200 shots in two host frames were validated {announced} times"
    );
}

// =====================================================================
// 12. A player whose ADDRESS moves is the same player.
// =====================================================================

/// Identity was the source address, so a peer whose NAT mapping timed out became
/// a NEW player: `PROBE11 the same human is id 1 then id 2; the host now lists 3
/// players, with the ghost still at x=2.499999523162842` - and the ghost stayed in
/// the lag-comp ring as a phantom hitbox for the whole timeout. Identity is the
/// token now, and the address follows it.
#[test]
fn a_player_whose_address_moves_keeps_its_id() {
    let mut host = new_host();
    const TOKEN: u64 = 0x1234_5678_9ABC_DEF0;
    let mut first = RawClient::join(&mut host, TOKEN);
    let id = first.establish(&mut host);
    for _ in 0..20 {
        first.send_move(6.0, 0.0);
        host.update(DT);
        std::thread::sleep(Duration::from_micros(300));
    }
    let before = client_ids(&host);
    let x_before = host.px(id);

    // The same human, a new socket - which is what a NAT rebind looks like from
    // the host's side. Same token, different address.
    drop(first);
    let mut moved = RawClient::join(&mut host, TOKEN);
    moved.seq = 10_000; // a fresh client's sequence numbering, still ahead
    for _ in 0..20 {
        moved.send_move(6.0, 0.0);
        host.update(DT);
        std::thread::sleep(Duration::from_micros(300));
    }

    assert_eq!(
        client_ids(&host),
        before,
        "the same token became a second player when its address moved"
    );
    assert!(
        host.px(id) > x_before,
        "the reconnected player's own body did not keep moving: {} then {}",
        x_before,
        host.px(id)
    );
}
