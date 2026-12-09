//! Regression reproductions for capture accounting. Each test names the finding it falsifies;
//! each failed (or, for a new API, had no way to express the case) on tree 64800a8f.

use std::io;
use unievent_capture::csi2::Snapshot;
use unievent_capture::replay::ReplaySource;
use unievent_capture::{add_csi2, Capture, CaptureAccounting, Csi2Read, Csi2Reads, Frame, FrameMeta, FrameSource, RunEnd};
use unievent_core::{CountSink, Geometry};
use unievent_stream::EventBatch;
use unievent_evidence::{Cause, LossLedger, LossRecord, Stage};
use unievent_evt::WordOrder;

fn synthetic(n: usize) -> Vec<u8> {
    let mut b = EventBatch::new(Geometry::new(320, 320));
    let (mut s, mut t) = (0x9E37_79B9u64, 0i64);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        t += (s % 7) as i64;
        b.push((s % 320) as u16, ((s >> 20) % 320) as u16, ((s >> 40) & 1) as u8, t);
    }
    unievent_evt::encode::encode_evt21(&b.as_slice(), WordOrder::Native).unwrap()
}

fn rec(l: &LossLedger, stage: Stage, cause: Cause) -> Option<LossRecord> {
    l.records().into_iter().find(|r| r.stage == stage && r.cause == cause)
}

/// Regression: replay must not sanitize a ragged tail away; the ledger shows the bytes that do not form a word.
#[test]
fn replay_keeps_a_ragged_tail_in_the_ledger() {
    let p = synthetic(50_000);
    for extra in 1..8usize {
        let mut q = p.clone();
        q.extend(std::iter::repeat(0xABu8).take(extra));
        let mut src = ReplaySource::new(&q, 3, 4096);
        src.min_words = 512;
        let mut cap = Capture::new(src);
        while cap.step(&mut CountSink::default(), &mut |_: &[u8]| {}).unwrap().is_some() {}
        let (l, _) = cap.ledger();
        assert!(!l.is_clean(), "{extra} trailing bytes vanished: {}", l.to_json());
        let tail: u64 = l.records().iter().map(|r| r.bytes).sum();
        assert_eq!(tail, extra as u64, "{}", l.to_json());
    }
}

/// A source whose buffers claim more bytes than they hold (V4L2 `bytesused` past the mapping, clamped by the adapter).
struct Oversized<'a>(ReplaySource<'a>);
impl FrameSource for Oversized<'_> {
    fn next_frame(&mut self) -> io::Result<Option<Frame<'_>>> {
        Ok(self.0.next_frame()?.map(|mut f| {
            f.meta.bytesused += 100;
            f
        }))
    }
}

/// Regression: a `bytesused` larger than the delivered slice must be reported, not silently clamped.
#[test]
fn today_oversized_bytesused_is_reported() {
    let p = synthetic(20_000);
    let mut src = ReplaySource::new(&p, 1, 2048);
    src.min_words = 512;
    let mut cap = Capture::new(Oversized(src));
    while cap.step(&mut CountSink::default(), &mut |_: &[u8]| {}).unwrap().is_some() {}
    let (l, _) = cap.ledger();
    let r = rec(&l, Stage::Capture, Cause::InvalidLength).expect("oversized bytesused needs InvalidLength");
    assert_eq!(r.frames, cap.acct.frames, "InvalidLength frame count");
    assert_eq!(r.bytes, 100 * cap.acct.frames, "InvalidLength byte count");
    assert_eq!(r.events, unievent_core::count::Count::at_least(unievent_core::Unit::Events, 0), "InvalidLength event uncertainty");
}

/// Regression: frames lost before the first dequeue (first sequence above 0 after STREAMON) are a sequence gap.
#[test]
fn first_frame_sequence_gap_is_counted() {
    let mut a = CaptureAccounting::default();
    for i in 0..20u32 {
        a.on_frame(&FrameMeta { sequence: 5 + i, timestamp_us: i as i64 * 4000, error: false, bytesused: 0 }, 0);
    }
    assert_eq!(a.sequence_gap_frames, 5);
}

fn steady(a: &mut CaptureAccounting, n: u32, step: impl Fn(u32) -> (u32, i64)) {
    let (mut seq, mut ts) = (0u32, 0i64);
    for i in 0..n {
        let (ds, dt) = if i == 0 { (0, 0) } else { step(i) };
        seq += ds;
        ts += dt;
        a.on_frame(&FrameMeta { sequence: seq, timestamp_us: ts, error: false, bytesused: 0 }, 0);
    }
}

/// Regression: a sequence gap of one frame plus one more frame lost silently in the same step (host step of
/// three periods, sensor hole of two frames) is two lost frames: one SequenceGap, one FrameGap.
#[test]
fn sequence_and_silent_loss_in_one_step_are_both_counted() {
    let mut a = CaptureAccounting::default();
    steady(&mut a, 100, |i| if i == 50 { (2, 12_000) } else { (1, 4000) });
    a.on_hole(50, 7_952);
    let t = a.timing();
    assert_eq!(a.sequence_gap_frames, 1);
    assert_eq!((t.frame_gap_frames, t.jitter_steps), (1, 0), "{t:?}");
}

/// Regression: a one-frame sensor hole together with a late host timestamp (host step of three periods)
/// is one lost frame, not two.
#[test]
fn late_timestamp_does_not_inflate_a_one_frame_hole() {
    let mut a = CaptureAccounting::default();
    steady(&mut a, 100, |i| match i {
        50 => (1, 12_000),
        51 => (1, 100),
        _ => (1, 4000),
    });
    a.on_hole(50, 3_952);
    let t = a.timing();
    assert_eq!(t.frame_gap_frames, 1, "{t:?}");
}

/// Regression: an injected drop explains only its own frame; a loss right after it must still count (with no host gap,
/// as a sensor hole).
#[test]
fn injected_drop_does_not_hide_an_adjacent_loss() {
    let mut a = CaptureAccounting::default();
    steady(&mut a, 100, |_| (1, 4000));
    a.on_injected_drop(40, 3_984); // the dropped frame covered 3984 us of sensor time
    a.on_hole(41, 3_984 + 4_000 - 48); // its time plus one more frame
    let t = a.timing();
    assert_eq!((t.frame_gap_frames, t.sensor_holes), (0, 1), "{t:?}");
    // the drop alone: nothing beyond it
    let mut b = CaptureAccounting::default();
    steady(&mut b, 100, |_| (1, 4000));
    b.on_injected_drop(40, 3_984);
    b.on_hole(41, 3_984 - 48);
    let t = b.timing();
    assert_eq!((t.frame_gap_frames, t.sensor_holes), (0, 0), "{t:?}");
}

fn snap(unmatched: u32) -> Snapshot {
    Snapshot([0, 0, 0x2a00_0000 | unmatched, 0])
}

fn reads(v: [u32; 5], times: [f64; 5]) -> Csi2Reads {
    let r = |i: usize| Csi2Read { at_s: times[i], snap: Ok(snap(v[i])) };
    Csi2Reads { pre: r(0), on: r(1), first: r(2), mid: Vec::new(), last: r(3), post: r(4), timed: true }
}

/// Regression: an UNMATCHED discard after STREAMON and before the first-frame read is inside the acquisition.
#[test]
fn unmatched_discard_before_the_first_read_is_counted() {
    let mut l = LossLedger::new();
    add_csi2(&mut l, &reads([10, 10, 13, 13, 17], [0.0, 1.2, 1.205, 1.21, 1.25]));
    let r = rec(&l, Stage::Capture, Cause::ReceiverDiscard).unwrap_or_else(|| panic!("startup discard hidden: {}", l.to_json()));
    assert_eq!(r.packets, 3, "shutdown discards (last -> post) stay reported, not counted: {}", l.to_json());
}

/// Regression: equal counter values over an interval long enough for a full 2^24 wrap prove nothing.
#[test]
fn counter_interval_longer_than_a_wrap_is_unknown() {
    let mut l = LossLedger::new();
    add_csi2(&mut l, &reads([10; 5], [0.0, 1.2, 1.205, 1.205 + 0.5, 1.75]));
    assert!(rec(&l, Stage::Capture, Cause::Unknown).is_some(), "0.5 s between reads cannot exclude a wrap: {}", l.to_json());
    let mut l = LossLedger::new();
    let mut r = reads([10; 5], [0.0, 1.2, 1.205, 1.205 + 0.5, 1.75]);
    r.mid = (1..25).map(|k| Csi2Read { at_s: 1.205 + 0.02 * k as f64, snap: Ok(snap(10)) }).collect();
    add_csi2(&mut l, &r);
    assert!(l.is_clean(), "reads every 20 ms exclude a wrap: {}", l.to_json());
}

/// Regression: a counter that saturates mid-capture keeps its known lower bound; discards are packets, not words.
#[test]
fn saturated_counter_keeps_its_lower_bound_in_packets() {
    let mut l = LossLedger::new();
    add_csi2(&mut l, &reads([0x00ff_fff0, 0x00ff_fff0, 0x00ff_fff0, 0x00ff_ffff, 0x00ff_ffff], [0.0, 1.2, 1.205, 1.21, 1.25]));
    let r = rec(&l, Stage::Capture, Cause::ReceiverDiscard).unwrap_or_else(|| panic!("{}", l.to_json()));
    assert_eq!((r.packets, r.words), (15, 0), "{}", l.to_json());
    assert!(rec(&l, Stage::Capture, Cause::Unknown).is_some());
}

/// A source that delivers `ok` frames, then fails.
struct Failing<'a> {
    inner: ReplaySource<'a>,
    ok: u64,
    n: u64,
}
impl FrameSource for Failing<'_> {
    fn next_frame(&mut self) -> io::Result<Option<Frame<'_>>> {
        self.n += 1;
        if self.n > self.ok {
            return Err(io::Error::other("DQBUF failed"));
        }
        self.inner.next_frame()
    }
}

/// A writer that accepts `cap` bytes, then fails.
struct FullDisk {
    cap: usize,
    got: usize,
}
impl io::Write for FullDisk {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        if self.got + b.len() > self.cap {
            return Err(io::Error::new(io::ErrorKind::StorageFull, "no space"));
        }
        self.got += b.len();
        Ok(b.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Regression: a source error or a write failure ends the run with a ledger that records it.
#[test]
fn source_and_write_failures_still_produce_a_ledger() {
    let p = synthetic(50_000);
    let mut src = ReplaySource::new(&p, 2, 1024);
    src.min_words = 512;
    let mut cap = Capture::new(Failing { inner: src, ok: 10, n: 0 });
    let end = cap.run(&mut CountSink::default(), None::<&mut FullDisk>, |_| true);
    assert!(matches!(end, RunEnd::SourceError(_)), "{end:?}");
    let (l, _) = cap.ledger();
    assert!(rec(&l, Stage::Capture, Cause::SourceError).is_some(), "{}", l.to_json());
    assert_eq!(cap.acct.frames, 10);

    let mut src = ReplaySource::new(&p, 2, 1024);
    src.min_words = 512;
    let mut cap = Capture::new(src);
    let mut disk = FullDisk { cap: 20_000, got: 0 };
    let end = cap.run(&mut CountSink::default(), Some(&mut disk), |_| true);
    assert!(matches!(end, RunEnd::WriteError(_)), "{end:?}");
    let (l, _) = cap.ledger();
    let r = rec(&l, Stage::Io, Cause::WriteError).unwrap_or_else(|| panic!("{}", l.to_json()));
    assert!(r.bytes > 0, "{}", l.to_json());
    assert!(r.events.hi().is_none());
}
