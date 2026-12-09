//! Replay is ByteExact at the recorded words; sensor-time mode releases each packet at its sensor time on the pacer,
//! returns Pending at a deadline that comes first, publishes the same packets as freewheel, and counts from the start
//! of each run: open, restart and resume. A resume takes only an origin the recording declares.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use unievent_backend::{Backend, Poll};
use unievent_backend_replay::{Mode, Options, Origin, Pacer, Replay};
use unievent_contract::Record;
use unievent_core::{BootId, Geometry, StreamId};
use unievent_stream::EventBatch;
use unievent_evt::encode::encode_evt21;
use unievent_evt::WordOrder;

/// EVT 2.1 words from 1.5 ms before the 2^34 us wrap to 1.5 ms after, one CD word before the first TIME_HIGH, and a
/// 3-byte partial word at the end.
fn recording() -> Vec<u8> {
    let (mut x, mut y, mut t, mut p) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut r = 0x9E37_79B9_7F4A_7C15u64;
    let start = (1i64 << 34) - 1500;
    for i in 0..1200i64 {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        x.push((r % 320) as u16);
        y.push((r >> 16) as u16 % 320);
        t.push(start + i * 5 / 2);
        p.push((r >> 40) as u8 & 1);
    }
    let batch = EventBatch::from_columns(x, y, t, p, Geometry::new(320, 320)).unwrap();
    let mut words = 0x0000_0001_0000_0001u64.to_le_bytes().to_vec();
    words.extend(encode_evt21(&batch.as_slice(), WordOrder::Native).unwrap());
    words.extend_from_slice(&[1, 2, 3]);
    words
}

fn options(mode: Mode) -> Options<'static> {
    Options { stream: StreamId(4), boot: BootId(40), sensor: "GenX320", window: 400, max_packet: 512, mode }
}

/// A clock that moves only when slept on; it logs every sleep's target.
#[derive(Clone)]
struct Virtual(Arc<Mutex<(Instant, Vec<Instant>)>>);

impl Virtual {
    fn new() -> Self {
        Virtual(Arc::new(Mutex::new((Instant::now(), Vec::new()))))
    }
    fn now(&self) -> Instant {
        self.0.lock().unwrap().0
    }
    fn advance(&self, d: Duration) {
        self.0.lock().unwrap().0 += d;
    }
    fn sleeps(&self) -> Vec<Instant> {
        std::mem::take(&mut self.0.lock().unwrap().1)
    }
}

impl Pacer for Virtual {
    fn now(&self) -> Instant {
        self.0.lock().unwrap().0
    }
    fn sleep_until(&mut self, t: Instant) {
        let mut s = self.0.lock().unwrap();
        s.1.push(t);
        s.0 = s.0.max(t);
    }
}

/// Every packet until End, as text, and the first tick of each RawPacket; the deadline is an hour of virtual time on.
fn drain(r: &mut Replay, clock: &Virtual) -> (Vec<String>, Vec<u64>) {
    let (mut out, mut firsts) = (Vec::new(), Vec::new());
    while let Poll::Packet(p) = r.poll(clock.now() + Duration::from_secs(3600)).unwrap() {
        if let (Record::RawPacket(_), Some((lo, _))) = (p.record, p.ticks) {
            firsts.push(lo);
        }
        out.push(format!("{p:?}"));
    }
    (out, firsts)
}

/// The sleep targets a run starting at `at` must log: each RawPacket's first tick past the run's first.
fn due(at: Instant, firsts: &[u64]) -> Vec<Instant> {
    firsts.iter().map(|lo| at + Duration::from_micros(lo - firsts[0])).collect()
}

#[test]
fn byte_exact_at_the_recorded_words() {
    let words = recording();
    let mut replay = Replay::open(&words, options(Mode::Freewheel)).unwrap();
    let mut out = Vec::new();
    while let Poll::Packet(p) = replay.poll(Instant::now()).unwrap() {
        if let Record::RawPacket(b) = p.record {
            assert_eq!(p.source_bytes(), Some(out.len() as u64..(out.len() + b.len()) as u64), "seq {}", p.seq);
            out.extend_from_slice(b);
        }
    }
    assert_eq!(out, words);
}

#[test]
fn today_sensor_time_paces_the_same_packets() {
    let words = recording();
    let mut runs = Vec::new();
    for mode in [Mode::Freewheel, Mode::SensorTime] {
        let clock = Virtual::new();
        let start = clock.now();
        let mut replay = Replay::open(&words, options(mode)).unwrap().with_pacer(Box::new(clock.clone()));
        let (packets, firsts) = drain(&mut replay, &clock);
        assert!(firsts.len() > 10);
        assert_eq!(clock.sleeps(), if mode == Mode::Freewheel { vec![] } else { due(start, &firsts) }, "{mode:?}"); // mutation anchor: paced-clock truth
        runs.push(packets);
    }
    assert_eq!(runs[0], runs[1]);
}

#[test]
fn sensor_time_returns_pending_at_the_deadline() {
    let words = recording();
    let clock = Virtual::new();
    let mut replay = Replay::open(&words, options(Mode::SensorTime)).unwrap().with_pacer(Box::new(clock.clone()));
    let (mut firsts, mut pending) = (Vec::new(), 0);
    while firsts.len() < 2 {
        let deadline = clock.now() + Duration::from_micros(10);
        match replay.poll(deadline).unwrap() {
            Poll::Packet(p) => firsts.extend(p.ticks.filter(|_| matches!(p.record, Record::RawPacket(_))).map(|t| t.0)),
            Poll::Pending => pending += 1,
            Poll::Ended => panic!("ended early"),
        }
        assert!(clock.now() <= deadline, "a poll returned past its deadline");
    }
    assert!(pending * 10 >= firsts[1] - firsts[0] - 10, "{pending} Pending polls before a packet due {} us on", firsts[1] - firsts[0]);
}

#[test]
fn today_sensor_time_counts_from_restart_and_resume() {
    let words = recording();
    let clock = Virtual::new();
    let mut replay = Replay::open(&words, options(Mode::SensorTime)).unwrap().with_pacer(Box::new(clock.clone()));
    let (_, firsts) = drain(&mut replay, &clock);
    clock.sleeps();
    clock.advance(Duration::from_secs(5));
    replay.restart().unwrap();
    let at = clock.now();
    let (_, again) = drain(&mut replay, &clock);
    assert_eq!((clock.sleeps(), again), (due(at, &firsts), firsts.clone()), "restart");

    let origin = replay.origins()[3];
    clock.advance(Duration::from_secs(5));
    replay.resume(&origin).unwrap();
    let at = clock.now();
    let (_, from) = drain(&mut replay, &clock);
    // The first raw packet is CD-only and has no declared origin, so origin index need not equal packet index.
    let start = firsts.iter().position(|&tick| tick == origin.tick).expect("origin tick in uninterrupted run");
    assert!(!from.is_empty() && from == firsts[start..], "resume must publish the exact declared suffix: {from:?} vs {:?}", &firsts[start..]);
    assert_eq!(clock.sleeps(), due(at, &from), "resume");
}

#[test]
fn resume_takes_only_a_declared_origin() {
    let words = recording();
    let mut replay = Replay::open(&words, options(Mode::Freewheel)).unwrap();
    let o = replay.origins()[2];
    let altered = [
        Origin { progress: o.progress.map(|p| p + 1), ..o },
        Origin { tick: o.tick + 64, ..o },
        Origin { seq: o.seq + 2, ..o },
        Origin { offset: o.offset + 8, ..o },
    ];
    for a in &altered {
        assert!(replay.resume(a).is_err(), "{a:?} accepted");
    }
    assert_eq!(replay.resume(&o), Ok(()));
}
