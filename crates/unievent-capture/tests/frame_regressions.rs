//! Regression reproductions for capture accounting. Each test names the
//! finding it falsifies; each failed before its fix.

use unievent_capture::replay::ReplaySource;
use unievent_capture::Capture;
use unievent_core::CountSink;
use unievent_evidence::{Cause, Stage};
use unievent_evt::Evt21Decoder;

/// 2000 steps of 64 us: a TIME_HIGH and three CD words each, as little-endian bytes, with `marker` inserted at word
/// `at`.
fn stream_with_marker(at: usize) -> Vec<u8> {
    let mut w: Vec<u64> = (0..2000u64)
        .flat_map(|i| {
            let cd = |j: u64| (1 << 60) | ((16 * j) << 54) | ((32 * ((i + j) % 10)) << 43) | (((13 * i + j) % 320) << 32) | 1;
            [(0x8 << 60) | (i << 32), cd(0), cd(1), cd(2)]
        })
        .collect();
    w.insert(at, 0xE000_0019_0000_0000);
    w.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Regression: a false marker cuts a frame across TIME_HIGH steps, so the decoder's cut and the capture's hole in
/// sensor time witness the same missing data. The overlap is shown as unresolved, and the hole is not blamed on the
/// receiver.
#[test]
fn marker_cut_and_sensor_hole_overlap_is_marked() {
    let p = stream_with_marker(10);
    let mut src = ReplaySource::new(&p, 7, 256);
    src.min_words = 256;
    let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320));
    while cap.step(&mut CountSink::default(), &mut |_: &[u8]| {}).unwrap().is_some() {}
    let (l, _) = cap.ledger();
    let has = |s, c| l.records().iter().any(|r| r.stage == s && r.cause == c);
    assert!(has(Stage::Decode, Cause::MarkerMidFrame) && has(Stage::Capture, Cause::SensorTimeHole), "{}", l.to_json());
    assert!(l.anomalies().contains(&(Stage::Capture, "marker_cut_overlaps_hole", 1)), "overlap not marked: {}", l.to_json());
}

/// Regression: a cut stays correlated with the next hole in sensor time until the decoder's next TIME_HIGH, however
/// many frames without one come first.
#[test]
fn overlap_is_marked_after_frames_without_time_high() {
    const MARKER: u64 = 0xE000_0019_0000_0000;
    let (th, cd) = (|t: u64| (0x8 << 60) | ((t >> 6) << 32), |t: u64| (1 << 60) | ((t & 63) << 54) | 1);
    // Frames of 8 words. Frame 0 is cut at a false marker with CD words after it; frames 1 to 3 hold CD words only;
    // frame 4's TIME_HIGH is 640 us past frame 0's.
    let mut w = vec![th(6400), cd(6401), cd(6402), MARKER, cd(6403), cd(6404), cd(6405), cd(6406)];
    w.extend((0..24).map(|i| cd(6407 + i)));
    w.extend([th(7040)].into_iter().chain((0..15).map(|i| cd(7041 + i))));
    let p: Vec<u8> = w.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut src = ReplaySource::new(&p, 7, 8);
    src.min_words = 8;
    let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320));
    while cap.step(&mut CountSink::default(), &mut |_: &[u8]| {}).unwrap().is_some() {}
    let (l, _) = cap.ledger();
    let has = |s, c| l.records().iter().any(|r| r.stage == s && r.cause == c);
    assert!(has(Stage::Decode, Cause::MarkerUnresolved) && has(Stage::Capture, Cause::SensorTimeHole), "{}", l.to_json());
    assert!(l.anomalies().contains(&(Stage::Capture, "marker_cut_overlaps_hole", 1)), "overlap not marked: {}", l.to_json());
}
