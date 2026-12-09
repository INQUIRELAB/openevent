//! Regression reproductions for the EVT decoders and encoders. Each test names the finding it
//! falsifies; every one failed on tree 64800a8f before its fix.

use unievent_core::count::{Count, Unit};
use unievent_core::{Geometry, Sink};
use unievent_stream::EventSlice;
use unievent_evidence::LossLedger;
use unievent_evt::encode::{encode_evt2, encode_evt21, encode_evt3};
use unievent_evt::{Decoder, Evt21Decoder, Evt3Decoder, WordOrder};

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

fn b16(w: &[u16]) -> Vec<u8> {
    w.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Regression: an EVT 3.0 ADDR_X on an out-of-geometry row is dropped; the ledger must say so.
#[test]
fn evt3_event_on_invalid_row_reaches_the_ledger() {
    let mut d = Evt3Decoder::new(Geometry::new(10, 10));
    let mut s = Rec::default();
    d.decode(&b16(&[0x8001, 0x0014, 0x2001]), &mut s);
    d.finish(&mut s);
    assert!(s.0.is_empty());
    assert_eq!(d.counters().exact_events_lost(), 1);
    let mut l = LossLedger::new();
    l.add_decoder(d.counters(), true);
    assert!(!l.is_clean(), "dropped event missing from the ledger: {}", l.to_json());
    assert_eq!(l.events_lost(), Count::exact(Unit::Events, 1), "{}", l.to_json());
}

/// Regression: EVT 3.0 ADDR_X with x beyond the width is delivered (OpenEB parity) but must be counted.
#[test]
fn today_evt3_addr_x_beyond_width_is_counted() {
    let mut d = Evt3Decoder::new(Geometry::new(320, 320));
    let mut s = Rec::default();
    d.decode(&b16(&[0x8001, 0x0001, 0x2000 | 500]), &mut s);
    d.finish(&mut s);
    assert_eq!(s.0.len(), 1, "OpenEB delivers it");
    let mut l = LossLedger::new();
    l.add_decoder(d.counters(), true);
    assert_eq!(d.counters().x_beyond_width_events, 1, "exact delivered out-of-width count");
    assert_eq!(l.events_lost(), Count::exact(Unit::Events, 0), "out-of-width event was delivered");
    assert!(!l.is_clean(), "x=500 on a 320-wide sensor delivered without a count: {}", l.to_json());
}

fn slice<'a>(t: &'a [i64], x: &'a [u16], y: &'a [u16], p: &'a [u8], g: Geometry) -> EventSlice<'a> {
    EventSlice { x, y, t, p, geometry: g }
}

/// Regression: EVT 2.x encoders must preserve a first timestamp past the 2^34 us wrap and a jump across several
/// wraps (absolute time base), or refuse them.
#[test]
fn today_evt2x_encoders_preserve_time_past_and_across_wraps() {
    let g = Geometry::new(320, 320);
    let cases: [([i64; 2], &[u32], &[u64]); 2] = [
        ([(1i64 << 34) + 100, (1 << 34) + 164],
         &[0x8fff_ffff, 0x8000_0000, 0x8000_0001, 0x1900_0803, 0x8000_0002, 0x0900_1004],
         &[0x8fff_ffff_0000_0000, 0x8000_0000_0000_0000, 0x8000_0001_0000_0000, 0x1900_0003_0000_0002, 0x8000_0002_0000_0000, 0x0900_0004_0000_0004]),
        ([100, 3 * (1 << 34) + 50],
         &[0x8000_0001, 0x1900_0803, 0x8fff_ffff, 0x8000_0000, 0x8fff_ffff, 0x8000_0000, 0x8fff_ffff, 0x8000_0000, 0x8000_0000, 0x0c80_1004],
         &[0x8000_0001_0000_0000, 0x1900_0003_0000_0002, 0x8fff_ffff_0000_0000, 0x8000_0000_0000_0000, 0x8fff_ffff_0000_0000, 0x8000_0000_0000_0000, 0x8fff_ffff_0000_0000, 0x8000_0000_0000_0000, 0x8000_0000_0000_0000, 0x0c80_0004_0000_0004]),
    ];
    for (ts, words2, words21) in cases {
        let (x, y, p) = ([1u16, 2], [3u16, 4], [1u8, 0]);
        let ev = slice(&ts, &x, &y, &p, g);
        let bytes2: Vec<_> = words2.iter().flat_map(|w| w.to_le_bytes()).collect();
        let bytes21: Vec<_> = words21.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(encode_evt2(&ev).unwrap(), bytes2, "literal EVT 2.0 wrap words");
        assert_eq!(encode_evt21(&ev, WordOrder::Native).unwrap(), bytes21, "literal EVT 2.1 wrap words");
    }
}

/// Regression: a coordinate inside the declared geometry but beyond the format's 11-bit address field must be
/// refused, not spilled into neighbouring fields.
#[test]
fn encoders_refuse_coordinates_their_fields_cannot_hold() {
    let g = Geometry::new(4096, 4096);
    let (t, p) = ([10i64], [1u8]);
    for (x, y) in [(3000u16, 5u16), (5, 3000)] {
        let (xs, ys) = ([x], [y]);
        let ev = slice(&t, &xs, &ys, &p, g);
        assert!(encode_evt2(&ev).is_err(), "EVT 2.0 accepted ({x},{y})");
        assert!(encode_evt21(&ev, WordOrder::Native).is_err(), "EVT 2.1 accepted ({x},{y})");
        assert!(encode_evt3(&ev).is_err(), "EVT 3.0 accepted ({x},{y})");
    }
}

/// Regression: an EVT 2.1 frame whose end-of-frame marker is followed by more data of the same frame (an OTHERS
/// word matching OpenEB's mask mid-frame) is cut there; the cut must be counted.
#[test]
fn today_evt21_marker_followed_by_current_data_is_counted() {
    let th = |t: u64| (0x8u64 << 60) | ((t >> 6) << 32);
    let cd = |x: u64, y: u64| (1u64 << 60) | (x << 43) | (y << 32) | 1;
    let marker = 0xE000_0019_0000_0000u64;
    let frame = |after: &[u64]| -> Vec<u8> {
        let mut w = vec![th(6400), cd(0, 1), th(6464)];
        w.push(marker);
        w.extend_from_slice(after);
        w.iter().flat_map(|w| w.to_le_bytes()).collect()
    };
    // stale bytes after the marker (older time, as in a reused V4L2 buffer): no count
    let mut d = Evt21Decoder::new();
    let end = d.decode_frame(&frame(&[th(64), cd(5, 5)]), &mut Rec::default());
    assert!(end.marker);
    let mut l = LossLedger::new();
    l.add_decoder(d.counters(), false);
    assert!(l.is_clean(), "stale tail must not count: {}", l.to_json());
    // the same frame continuing after the marker (next TIME_HIGH 16 us later): counted
    let mut d = Evt21Decoder::new();
    d.decode_frame(&frame(&[th(6480), cd(6, 6)]), &mut Rec::default());
    let mut l = LossLedger::new();
    l.add_decoder(d.counters(), false);
    assert_eq!(d.counters().marker_mid_frame, 1, "one same-frame marker cut");
    let cuts: Vec<_> = l.records().into_iter().filter(|r| r.cause == unievent_evidence::Cause::MarkerMidFrame).collect();
    assert_eq!(cuts.len(), 1, "exact marker-cut cause");
    assert_eq!(cuts[0].events, Count::at_least(Unit::Events, 0), "marker-cut uncertainty");
}
