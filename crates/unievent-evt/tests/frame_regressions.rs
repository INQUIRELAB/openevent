//! Regression reproductions for the EVT 2.1 frame decoder. Each test names
//! the finding it falsifies; each failed before its fix.

use unievent_core::Sink;
use unievent_evidence::{Cause, LossLedger};
use unievent_evt::evt21::MARKER_SCAN_WORDS;
use unievent_evt::{Decoder, Evt21Decoder, TimeBase};

const MARKER: u64 = 0xE000_0019_0000_0000;

fn th(t: u64) -> u64 {
    (0x8 << 60) | ((t >> 6) << 32)
}

/// CD ON at (x, y), low time bits 0, one event.
fn cd(x: u64, y: u64) -> u64 {
    (1 << 60) | (x << 43) | (y << 32) | 1
}

fn le(w: &[u64]) -> Vec<u8> {
    w.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[derive(Default)]
struct Rec(Vec<(u16, u16, u8, i64)>);
impl Sink for Rec {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, mut m: u32) {
        while m != 0 {
            self.0.push((x0 + m.trailing_zeros() as u16, y, p, t));
            m &= m - 1;
        }
    }
    fn trigger(&mut self, _: i64, _: u8, _: bool) {}
    fn others(&mut self, _: i64, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

/// The decode-stage records (cause, bytes) of the frame `TIME_HIGH 6400, CD, TIME_HIGH 6464, marker`, then `after`,
/// from a source that declares zero words never written, or not.
fn after_marker(after: &[u64], unwritten_zero: bool) -> Vec<(Cause, u64)> {
    let mut w = vec![th(6400), cd(0, 1), th(6464), MARKER];
    w.extend_from_slice(after);
    let mut d = Evt21Decoder::new().with_unwritten_zero(unwritten_zero);
    d.decode_frame(&le(&w), &mut Rec::default());
    let mut l = LossLedger::new();
    l.add_decoder(d.counters(), false);
    l.records().iter().map(|r| (r.cause, r.bytes)).collect()
}

/// Regression: the bytes after a marker are judged by their content, never by their place in the
/// buffer. Proven continuation is a cut, proven stale data loses nothing, and anything else is a possible loss naming
/// its whole extent, repeated false markers included; a scan that reaches its budget undecided names the rest. Zero
/// words are never-written only where the source declares it; otherwise they are data.
#[test]
fn marker_outcomes_follow_content_not_position() {
    let cut = vec![(Cause::MarkerMidFrame, 0)];
    let open = |bytes| vec![(Cause::MarkerUnresolved, bytes)];
    let dense = [vec![cd(6, 6)], vec![cd(7, 7); MARKER_SCAN_WORDS], vec![th(64)]].concat();
    let cases: [(&str, Vec<u64>, Vec<(Cause, u64)>); 14] = [
        ("next TIME_HIGH in the frame's unit", vec![th(6480), cd(6, 6), MARKER], cut.clone()),
        ("next TIME_HIGH in the next unit", vec![th(6528), cd(6, 6), MARKER], cut.clone()),
        ("older TIME_HIGH", vec![cd(5, 5), th(64), cd(5, 5)], vec![]),
        ("never-written zeros", vec![0; 4], vec![]),
        ("nothing", vec![], vec![]),
        ("a stale marker, then older data", vec![MARKER, th(64), cd(5, 5)], vec![]),
        ("data up to a marker inside the buffer", vec![cd(6, 6), MARKER, th(64), cd(5, 5)], open(8)),
        ("data up to a marker ending the buffer", vec![cd(6, 6), MARKER], open(8)),
        ("data to the buffer's end", vec![cd(6, 6), cd(7, 7)], open(16)),
        ("TIME_HIGH past the next unit", vec![cd(6, 6), th(6464 + 640), cd(7, 7), MARKER, 0], open(24)),
        ("repeated false markers", vec![cd(6, 6), MARKER, cd(7, 7), MARKER, th(64), cd(5, 5)], open(24)),
        ("a continuing TIME_HIGH past a second marker", vec![cd(6, 6), MARKER, th(6480), cd(7, 7), MARKER], cut),
        ("data, then never-written zeros", vec![cd(6, 6), cd(7, 7), 0, 0], vec![]),
        ("undecided at the scan budget", dense.clone(), open(8 * dense.len() as u64)),
    ];
    for (name, after, want) in cases {
        assert_eq!(after_marker(&after, true), want, "{name}");
    }
    let undeclared: [(&str, Vec<u64>, Vec<(Cause, u64)>); 3] = [
        ("zeros", vec![0; 4], open(32)),
        ("data, then zeros", vec![cd(6, 6), cd(7, 7), 0, 0], open(32)),
        ("data, a zero, data, a marker", vec![cd(6, 6), 0, cd(7, 7), MARKER, th(64)], open(24)),
    ];
    for (name, after, want) in undeclared {
        assert_eq!(after_marker(&after, false), want, "undeclared {name}");
    }
}

/// Regression: `gap()` drops and counts the part of a word carried from `decode`; the data after the gap starts on
/// a word boundary and decodes with its true time.
#[test]
fn gap_counts_and_clears_the_carried_bytes() {
    let mut d = Evt21Decoder::new().with_time_base(TimeBase::Absolute);
    let mut s = Rec::default();
    d.decode(&le(&[th(6400), cd(1, 1)]), &mut s);
    d.decode(&[0xAB; 3], &mut s);
    d.gap();
    d.decode(&le(&[cd(2, 2), th(12800), cd(3, 3)]), &mut s);
    d.finish(&mut s);
    assert_eq!(s.0, [(1, 1, 1, 6400), (3, 3, 1, 12800)]);
    let c = d.counters();
    assert_eq!((c.bytes_in, c.truncated_bytes, c.words_before_base, c.events_before_base), (43, 3, 1, 1));
}

/// Regression: with tolerant wraps, a hole in sensor time across the TIME_HIGH wrap is a hole like any other.
#[test]
fn hole_across_the_wrap_is_counted() {
    let top = ((1u64 << 28) - 1) << 6; // the largest TIME_HIGH
    let mut d = Evt21Decoder::new().with_tolerant_wrap(true);
    d.decode(&le(&[th(top - 128), th(top - 64), th(256)]), &mut Rec::default());
    let c = d.counters();
    // from top - 64 forward to 256 after the wrap is 384 us: 320 us past the next unit
    assert_eq!((c.time_loops, c.time_high_jumps, c.time_high_jump_us), (1, 1, 320));
}
