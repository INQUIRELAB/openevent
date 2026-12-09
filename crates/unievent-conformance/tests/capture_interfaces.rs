//! The capture interfaces asked for by the file-reader accounting work. Each truth is the construction.

use unievent_capture::replay::{ReplayFaults, ReplaySource};
use unievent_capture::{Capture, CaptureAccounting, FrameMeta};
use unievent_conformance::words::{cd, le, th};
use unievent_core::ids::ClockEpochId;
use unievent_core::CountSink;
use unievent_evidence::{Cause, LossLedger};
use unievent_evt::Evt21Decoder;

/// A sequence reset recorded only an anomaly. The source restarted its numbering (a new boot), so frames between
/// the two numberings may be missing with no witness: a coverage gap at the reset's host step.
#[test]
fn today_capture_sequence_reset_is_a_coverage_gap() {
    let run = |seqs: &[u32]| {
        let mut a = CaptureAccounting::default();
        a.startup_continuous = true;
        for (k, &sequence) in seqs.iter().enumerate() {
            a.on_frame(&FrameMeta { sequence, timestamp_us: 4000 * k as i64, error: false, bytesused: 0 }, 0);
        }
        let mut l = LossLedger::new();
        a.finish(&mut l);
        l
    };
    let gaps = |l: &LossLedger| -> Vec<(u64, Option<(u64, u64)>)> {
        l.incidents().iter().flat_map(|i| &i.witnesses).filter(|w| w.record.cause == Cause::CoverageGap).map(|w| (w.record.frames, w.spans.poll.map(|p| (p.start, p.end)))).collect()
    };
    let (steady, reset) = (run(&[0, 1, 2, 3, 4, 5]), run(&[0, 1, 2, 0, 1, 2]));
    assert_eq!((gaps(&steady), gaps(&reset)), (vec![], vec![(1, Some((8000, 12000)))]), "a sequence reset is a coverage gap at its host step: {}", reset.to_json());
    let restarted = run(&[u32::MAX, 0, 1]);
    assert_eq!(gaps(&restarted), vec![(1, None)], "a first frame numbered below its expected start is a coverage gap: {}", restarted.to_json());
}

/// The capture placed every sensor-time window in one scope across clock resets, so a hole after a reset could
/// relate to sensor time of the epoch before it. Frames of one 64 us unit each: TIME_HIGH 0, 64, 128, 192 (epoch 1),
/// then the clock falls back to 64 (epoch 2) and runs 128, 192, 256, 320; the frame holding 192 of epoch 2 is lost
/// silently, so the decoder finds a hole from 192 to its TIME_HIGH 256, in epoch 2.
#[test]
fn today_capture_holes_scoped_by_clock_epoch() {
    let unit = |t: u64| [th(t), cd(0, 1, 1, t + 1, 1), cd(32, 2, 0, t + 2, 1), cd(64, 3, 1, t + 3, 1)];
    let words: Vec<u64> = [0, 64, 128, 192, 64, 128, 192, 256, 320].into_iter().flat_map(unit).collect();
    let payload = le(&words);
    let mut src = ReplaySource::new(&payload, 7, 4);
    (src.min_words, src.faults) = (4, ReplayFaults { lose_silent: Some(6), ..ReplayFaults::default() });
    let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320));
    while cap.step(&mut CountSink::default(), &mut |_: &[u8]| {}).unwrap().is_some() {}
    let l = cap.ledger().0;
    let windows: Vec<(Cause, ClockEpochId, u64, u64)> =
        l.incidents().iter().flat_map(|i| &i.witnesses).filter_map(|w| w.spans.ticks.map(|t| (w.record.cause, t.scope, t.start, t.end))).collect();
    assert!(!windows.is_empty() && windows.iter().all(|&(_, e, a, b)| (e, a, b) == (ClockEpochId(2), 192, 256)), "the hole counts in epoch 2's ticks: {windows:?}; ledger {}", l.to_json());
}

/// A frame cut at a false marker after TIME_HIGH 128 (epoch 1), then the clock falls back to 64 (epoch
/// 2). The TIME_HIGH regained after the cut is another clock's: it bounds nothing in epoch 1, so the cut's missing
/// data runs to the end of epoch 1. A decoder restart, by contrast, continues the clock (`inv_i7`, restart across wrap).
#[test]
fn today_capture_cut_closes_only_in_its_clock() {
    let m = 0xE000_0019_0000_0000;
    let unit = |t: u64| [th(t), cd(0, 1, 1, t + 1, 1), cd(32, 2, 0, t + 2, 1), cd(64, 3, 1, t + 3, 1)];
    let words: Vec<u64> = [vec![th(128), cd(0, 1, 1, 129, 1), m, cd(32, 2, 1, 130, 1)], unit(64).to_vec(), unit(128).to_vec()].concat();
    let payload = le(&words);
    let mut src = ReplaySource::new(&payload, 7, 4);
    src.min_words = 4;
    let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320));
    while cap.step(&mut CountSink::default(), &mut |_: &[u8]| {}).unwrap().is_some() {}
    let l = cap.ledger().0;
    let cut: Vec<(ClockEpochId, u64, u64)> = l.incidents().iter().flat_map(|i| &i.witnesses).filter(|w| w.record.cause == Cause::MarkerUnresolved).filter_map(|w| w.spans.ticks.map(|t| (t.scope, t.start, t.end))).collect();
    assert_eq!(cut, vec![(ClockEpochId(1), 128, i64::MAX as u64)], "the cut runs to its epoch's end: ledger {}", l.to_json());
}
