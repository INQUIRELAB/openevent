//! Capture accounting without a camera: replayed frames through the full capture path, with injected and
//! simulated faults whose ground truth is known. Real recordings are used when present
//! (`EVENT_VISION_SDK_RECORDINGS` dir, default `$HOME/.cache/openevent/recordings`), else a synthetic EVT 2.1 stream.

use std::time::Duration;
use unievent_capture::csi2::{self, Snapshot};
use unievent_capture::replay::{ReplayFaults, ReplaySource};
use unievent_capture::{add_csi2, Capture, Csi2Read, Csi2Reads, FrameSource, Injection};
use unievent_core::count::{Certainty, Count, Unit};
use unievent_core::{Geometry, Sink};
use unievent_stream::EventBatch;
use unievent_evidence::{Cause, LossLedger, LossRecord, Stage};
use unievent_evt::{Decoder, Evt21Decoder, WordOrder};

#[derive(Default)]
struct Hash {
    n: u64,
    h: u64,
}

impl Sink for Hash {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, mut mask: u32) {
        while mask != 0 {
            let x = x0 + mask.trailing_zeros() as u16;
            mask &= mask - 1;
            // genx_rs_bench `equiv` mix
            let v = (x as u64) | (y as u64) << 16 | (p as u64) << 32;
            self.h = (self.h ^ v).wrapping_mul(0x100_0000_01B3).rotate_left(5) ^ (t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            self.n += 1;
        }
    }
    fn trigger(&mut self, _: i64, _: u8, _: bool) {}
    fn others(&mut self, _: i64, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

fn synthetic_with_truth() -> (Vec<u8>, Hash) {
    let g = Geometry::new(320, 320);
    let mut b = EventBatch::new(g);
    let mut s = 0x9E37_79B9u64;
    let mut t = 0i64;
    let mut truth = Hash::default();
    for _ in 0..400_000 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        t += (s % 7) as i64;
        let (x, y, p) = ((s % 320) as u16, ((s >> 20) % 320) as u16, ((s >> 40) & 1) as u8);
        b.push(x, y, p, t);
        truth.cd_vector(x, y, p, t, 1);
    }
    (unievent_evt::encode::encode_evt21(&b.as_slice(), WordOrder::Native).unwrap(), truth)
}

fn synthetic() -> Vec<u8> {
    synthetic_with_truth().0
}

fn recordings() -> Vec<(String, Vec<u8>)> {
    let dir = std::env::var("EVENT_VISION_SDK_RECORDINGS").unwrap_or_else(|_| format!("{}/.cache/openevent/recordings", std::env::var("HOME").unwrap_or_default()));
    let mut out = Vec::new();
    for name in ["hand_wave2.raw", "fan.raw"] {
        let p = format!("{dir}/{name}");
        if let Ok(all) = std::fs::read(&p) {
            let rd = unievent_raw::RawReader::new(&all[..], unievent_evt::TimeBase::FirstTimeHigh).unwrap();
            out.push((name.to_string(), all[rd.header.header_bytes as usize..].to_vec()));
        }
    }
    if out.is_empty() {
        out.push(("synthetic".into(), synthetic()));
    }
    out
}

fn whole(payload: &[u8]) -> Hash {
    let mut d = Evt21Decoder::new().with_geometry(320, 320);
    let mut h = Hash::default();
    d.decode(payload, &mut h);
    assert_eq!(d.counters().exact_events_lost(), 0);
    let (built, truth) = synthetic_with_truth();
    if payload == built {
        assert_eq!((h.n, h.h), (truth.n, truth.h), "whole decode must match generated source events");
    }
    h
}

fn run(payload: &[u8], seed: u64, faults: ReplayFaults, inject: Injection) -> (Hash, LossLedger, u64, u64) {
    let mut src = ReplaySource::new(payload, seed, 4096);
    src.end_proven = true;
    // Frames of at least 512 words always span a TIME_HIGH step, like a sensor's 4 ms window, so a lost frame
    // leaves a hole in sensor time.
    src.min_words = 512;
    src.faults = faults;
    let mut cap = Capture::new(src);
    cap.inject = inject;
    let mut h = Hash::default();
    let mut raw_bytes = 0u64;
    while cap.step(&mut h, &mut |b: &[u8]| raw_bytes += b.len() as u64).unwrap().is_some() {}
    let (l, _) = cap.ledger();
    (h, l, raw_bytes, cap.source.lost_bytes)
}

fn rec(l: &LossLedger, stage: Stage, cause: Cause) -> Option<LossRecord> {
    l.records().into_iter().find(|r| r.stage == stage && r.cause == cause)
}

/// Events in the CD words before the first TIME_HIGH of frame `k` as `run` cuts the payload, read from the words.
fn leading_events(payload: &[u8], seed: u64, k: u64) -> u64 {
    let mut src = ReplaySource::new(payload, seed, 4096);
    src.end_proven = true;
    src.min_words = 512;
    for _ in 0..k {
        src.next_frame().unwrap().expect("frame k exists");
    }
    let f = src.next_frame().unwrap().expect("frame k exists");
    let words = f.data.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap()));
    words.take_while(|w| w >> 60 != 0x8).filter(|w| w >> 61 == 0).map(|w| (w as u32).count_ones() as u64).sum()
}

#[test]
fn clean_replay_is_identical_and_ledger_is_zero() {
    for (name, p) in recordings() {
        let w = whole(&p);
        for seed in [1u64, 7, 12345] {
            let (h, l, raw, _) = run(&p, seed, ReplayFaults::default(), Injection::default());
            assert_eq!((h.n, h.h), (w.n, w.h), "{name} seed {seed}");
            assert!(l.is_clean(), "{name}: {}", l.to_json());
            assert_eq!(raw, (p.len() & !7) as u64, "{name}: recorded bytes");
        }
    }
}

#[test]
fn today_injected_drop_is_counted_exactly() {
    for (name, p) in recordings() {
        let w = whole(&p);
        for k in [3u64, 50, 150] {
            let (h, l, raw, _) = run(&p, 99, ReplayFaults::default(), Injection { drop_frame: Some(k), ..Default::default() });
            let r = rec(&l, Stage::Transport, Cause::QueueOverflow).expect("drop recorded");
            assert_eq!(r.frames, 1, "{name}");
            assert_eq!(r.events.certainty(), Certainty::Exact, "drop must be exact");
            let lost = r.events.lo();
            let mut source = ReplaySource::new(&p, 99, 4096);
            source.end_proven = true;
            source.min_words = 512;
            for _ in 0..k { source.next_frame().unwrap().expect("drop frame exists"); }
            let dropped = source.next_frame().unwrap().expect("drop frame exists");
            let expected: u64 = dropped.data.chunks_exact(8).map(|w| u64::from_le_bytes(w.try_into().unwrap()))
                .filter(|w| w >> 61 == 0).map(|w| (w as u32).count_ones() as u64).sum();
            assert!(expected > 0 && lost == expected, "{name}: frame {k}: ledger {lost}, source CD bits {expected}");
            // the decoder never saw frame k: frame k + 1's words before its first TIME_HIGH are counted, not placed
            let unplaced = leading_events(&p, 99, k + 1);
            let counted = rec(&l, Stage::Decode, Cause::BeforeTimeBase).map_or(Count::exact(Unit::Events, 0), |r| r.events);
            assert_eq!(counted, Count::exact(Unit::Events, unplaced), "{name} frame {k}: unplaced words after the drop: {}", l.to_json());
            assert_eq!(h.n + lost + unplaced, w.n, "{name} frame {k}: delivered + dropped + unplaced == total");
            assert_eq!(raw + r.bytes, (p.len() & !7) as u64, "{name}: written + dropped bytes == payload");
            // the dropped frame and the unplaced words lie in two source frames: their events add exactly
            assert_eq!(l.events_lost(), Count::exact(Unit::Events, lost + unplaced), "{name}: {}", l.to_json());
            println!(
                "{name}: dropped frame {k}: delivered {} + dropped {lost} + unplaced {unplaced} = {} (whole-file decode {}), ledger {}",
                h.n,
                h.n + lost + unplaced,
                w.n,
                l.to_json()
            );
        }
    }
}

/// Regression: two and three host drops. Each drop lies in its own source frame, as the words set aside
/// after it do in theirs: every count adds exactly.
#[test]
fn repeated_injected_drops_add_exactly() {
    for (name, p) in recordings() {
        let w = whole(&p);
        for ks in [&[3u64, 50][..], &[3, 50, 150]] {
            let mut src = ReplaySource::new(&p, 99, 4096);
            src.end_proven = true;
            src.min_words = 512;
            let mut cap = Capture::new(src);
            cap.inject.drop_frame = Some(ks[0]);
            let mut h = Hash::default();
            while cap.step(&mut h, &mut |_: &[u8]| {}).unwrap().is_some() {
                cap.inject.drop_frame = ks.iter().copied().find(|&k| k >= cap.acct.frames);
            }
            let l = cap.ledger().0;
            let r = rec(&l, Stage::Transport, Cause::QueueOverflow).expect("drops recorded");
            let unplaced: u64 = ks.iter().map(|&k| leading_events(&p, 99, k + 1)).sum();
            let lost = r.events.lo();
            assert_eq!((r.frames, r.events.certainty(), h.n + lost + unplaced), (ks.len() as u64, Certainty::Exact, w.n), "{name} drops {ks:?}: {}", l.to_json());
            assert_eq!(l.events_lost(), Count::exact(Unit::Events, lost + unplaced), "{name} drops {ks:?}: {}", l.to_json());
        }
    }
}

#[test]
fn simulated_receiver_faults_land_in_the_ledger() {
    let p = synthetic();
    let cases: [(ReplayFaults, Stage, Cause, &[&[Cause]]); 4] = [
        // the hole where the decoder resumes after a sequence gap is a witness of its own: the sequence gap does not
        // carry its sensor time
        (ReplayFaults { lose_counted: Some(20), ..Default::default() }, Stage::Transport, Cause::SequenceGap, &[&[Cause::SequenceGap], &[Cause::SensorTimeHole]]),
        // a silent loss is also a boundary the receiver did not vouch for: one loss, two witnesses
        (ReplayFaults { lose_silent: Some(20), ..Default::default() }, Stage::Capture, Cause::FrameGap, &[&[Cause::CoverageGap, Cause::FrameGap]]),
        // a frame flagged with an error is withheld whole: the hole it leaves at the next frame stays a witness of its
        // own, never set against the flagged frame
        (ReplayFaults { error_at: Some(20), ..Default::default() }, Stage::Capture, Cause::BufferError, &[&[Cause::BufferError], &[Cause::SensorTimeHole]]),
        (ReplayFaults { no_marker_at: Some(20), ..Default::default() }, Stage::Capture, Cause::MissingFrameMarker, &[&[Cause::MissingFrameMarker]]),
    ];
    for (f, stage, cause, witnesses) in cases {
        let (_, l, _, _) = run(&p, 5, f, Injection::default());
        let r = rec(&l, stage, cause).unwrap_or_else(|| panic!("{cause:?} missing: {}", l.to_json()));
        assert_eq!(r.frames, 1, "{cause:?}: {}", l.to_json());
        // exactly one frame-level incident for the fault (a lost frame may also cut a word sequence, which the
        // decoder may see as a TIME_HIGH step; nothing else may appear at capture or transport stage)
        let others: Vec<Vec<Cause>> = l
            .incidents()
            .iter()
            .filter(|i| i.witnesses.iter().any(|w| w.record.stage != Stage::Decode))
            .map(|i| i.witnesses.iter().map(|w| w.record.cause).collect())
            .collect();
        assert_eq!(others, witnesses, "{cause:?}: {}", l.to_json());
    }
}

/// A late host timestamp with no hole in sensor time is jitter, not a lost frame; a hole with no host gap is a loss
/// no receiver witness shows, so it is not a lost frame. Falsifies: "FrameGap counts host-timestamp gaps that the
/// sensor clock does not confirm".
#[test]
fn host_jitter_is_not_a_loss_and_sensor_holes_are() {
    use unievent_capture::{CaptureAccounting, FrameMeta};
    let mut a = CaptureAccounting::default();
    let mut ts = 0;
    for i in 0..100u32 {
        ts += match i {
            40 => 6100, // late frame-start timestamp (rounds to 2 periods) ...
            41 => 1900, // ... and the early one after it; the sensor clock shows no hole
            _ => 4000,
        };
        a.on_frame(&FrameMeta { sequence: i, timestamp_us: ts, error: false, bytesused: 0 }, 0);
    }
    let t = a.timing();
    assert_eq!((t.frame_gap_frames, t.jitter_steps), (0, 1));
    // the same data with a sensor-time hole at frame 40: a lost frame
    a.on_hole(40, 3968);
    let t = a.timing();
    assert_eq!((t.frame_gap_frames, t.jitter_steps), (1, 0));
    // a hole with contiguous host timestamps is still counted, as a sensor hole, not as lost frames
    let mut b = CaptureAccounting::default();
    for i in 0..100u32 {
        b.on_frame(&FrameMeta { sequence: i, timestamp_us: i as i64 * 4000, error: false, bytesused: 0 }, 0);
    }
    b.on_hole(70, 8000);
    let t = b.timing();
    assert_eq!((t.frame_gap_frames, t.sensor_holes, t.sensor_only.len()), (0, 1, 1));
}

#[test]
fn today_injected_sleep_preserves_replay_accounting() {
    let p = synthetic();
    let w = whole(&p);
    // The same step requests the configured host stall through a recording sleeper.
    // Verify the operation directly, then check the complete replay accounting.
    let stall = Duration::from_millis(20);
    let tiny: Vec<u8> = [0x8000_0001_0000_0000u64, 0x1000_0001_0000_0001].into_iter().flat_map(u64::to_le_bytes).collect();
    let mut src = ReplaySource::new(&tiny, 3, 512);
    src.end_proven = true;
    let mut cap = Capture::new(src);
    cap.inject = Injection { stall_at: Some(0), stall, ..Default::default() };
    let mut requested = Vec::new();
    assert!(cap.step_with_sleep(&mut Hash::default(), &mut |_: &[u8]| {}, &mut |delay| requested.push(delay)).unwrap().is_some());
    assert_eq!(requested, [stall], "configured injected sleep was skipped");
    let (h, l, _, _) = run(&p, 3, ReplayFaults::default(), Injection { stall_at: Some(2), stall, ..Default::default() });
    assert_eq!(h.n, w.n);
    assert!(l.is_clean());
}

#[test]
fn csi2_counters_parse_and_delta() {
    let txt = "CSI2_STATUS 0x00000000\nCSI2_DISCARDS_OVERFLOW 0x00000000\nCSI2_DISCARDS_INACTIVE 0x0012d000\nCSI2_DISCARDS_UNMATCHED 0x2a000005\nCSI2_DISCARDS_LEN_LIMIT 0x00000000\n";
    let a = Snapshot::parse(txt).unwrap();
    assert_eq!(a.count(1), 0x12d000);
    assert_eq!(a.count(2), 5);
    // count wraps at 2^24
    let b = Snapshot([0, 0x0000_0003, 0x2a00_0005, 0]);
    let a2 = Snapshot([0, 0x00ff_fffe, 0x2a00_0005, 0]);
    assert_eq!(a2.delta(&b, 1).new, 5);
    assert!(a2.delta(&b, 1).saturated == false);
    // DT changed with no count change = at least one new discard
    let c = Snapshot([0, 0x0000_0003, 0x1e00_0005, 0]);
    assert_eq!(b.delta(&c, 2).new, 1);
    // saturated count cannot prove zero
    let s = Snapshot([0x00ff_ffff, 0, 0, 0]);
    assert!(s.delta(&s, 0).saturated);
    assert!(Snapshot::parse("CSI2_DISCARDS_OVERFLOW 0x0\n").is_err());

    // ledger: clean when nothing moved; Unknown when unreadable; ReceiverDiscard otherwise
    // reads 5 ms apart through the acquisition (a counter wrap is excluded)
    let rd = |at_s: f64, s: Result<Snapshot, String>| Csi2Read { at_s, snap: s };
    let reads4 = |pre: Result<Snapshot, String>, first: Snapshot, last: Snapshot, post: Snapshot| Csi2Reads {
        pre: rd(0.0, pre),
        on: rd(1.2, Ok(first)),
        first: rd(1.205, Ok(first)),
        mid: Vec::new(),
        last: rd(1.21, Ok(last)),
        post: rd(1.25, Ok(post)),
        timed: true,
    };
    let reads = |pre: Snapshot, post: Snapshot| reads4(Ok(pre), pre, pre, post);
    let mut l = LossLedger::new();
    add_csi2(&mut l, &reads(a, a));
    assert!(l.is_clean(), "{}", l.to_json());
    let mut moved = a;
    moved.0[1] += 7;
    let mut l = LossLedger::new();
    add_csi2(&mut l, &reads(a, moved));
    assert_eq!(l.records()[0].cause, Cause::ReceiverDiscard);
    assert_eq!(l.records()[0].packets, 7);
    let mut l = LossLedger::new();
    add_csi2(&mut l, &reads4(Err("denied".into()), a, a, a));
    assert!(l.records().iter().any(|r| r.cause == Cause::Unknown), "unreadable must not be zero");
    // UNMATCHED: shutdown (last -> post) is reported, not counted
    let mut un = a;
    un.0[2] += 2;
    let mut l = LossLedger::new();
    add_csi2(&mut l, &reads4(Ok(a), a, a, un));
    assert!(l.is_clean(), "stream-stop UNMATCHED is reported, not a loss");
    let _ = csi2::DEFAULT_PATH;
}

#[test]
fn today_stopping_tail_needs_every_withheld_byte_proven() {
    use unievent_capture::{stopping_tail_proven, CaptureAccounting};
    use unievent_contract::StreamTail;
    let mut a = CaptureAccounting::default();
    for k in 1..=2 {
        a.frames = k;
        a.record_stopping_word_capacity(Some(8));
    }
    a.record_withheld_population(16, 0);
    let tail = |hi| StreamTail::Uncertain(Count::between(Unit::Bytes, 0, hi).unwrap());
    assert!(stopping_tail_proven(tail(16), Some(16), &a, true), "STOP_TAIL_PROVEN_BASELINE");
    let mut unproven = a.clone();
    unproven.record_withheld_population(0, 8);
    assert!(!stopping_tail_proven(tail(16), Some(16), &unproven, true), "STOP_TAIL_UNPROVEN_BYTES");
    assert!(!stopping_tail_proven(tail(24), Some(16), &a, true), "STOP_TAIL_WIDER_THAN_ANNOUNCED");
    assert!(!stopping_tail_proven(tail(24), Some(24), &a, true), "STOP_TAIL_ANNOUNCED_PAST_BOUND");
    assert!(!stopping_tail_proven(StreamTail::Uncertain(Count::at_least(Unit::Bytes, 0)), Some(16), &a, true), "STOP_TAIL_UNBOUNDED");
    assert!(!stopping_tail_proven(StreamTail::Complete, Some(16), &a, true), "STOP_TAIL_COMPLETE_HIDES_WITHHELD");
    assert!(!stopping_tail_proven(tail(16), None, &a, true), "STOP_TAIL_UNANNOUNCED");
    let mut gap = a.clone();
    gap.sequence_gap_frames = 1;
    assert!(!stopping_tail_proven(tail(16), Some(16), &gap, true), "STOP_TAIL_SEQUENCE_GAP");
}
