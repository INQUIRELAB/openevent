//! All formats: encode random events, decode under random chunk splits, get the same events back (round trip);
//! decode random raw words whole vs split, get identical output and counters (split invariance); and every event
//! is delivered or counted (loss conservation).

use unievent_conformance::gen::{chunks, events, evt21_words, evt2_words, evt3_words, le16, le32, le64, splits, Rng};
use unievent_conformance::Rec;
use unievent_core::Geometry;
use unievent_stream::{EventBatch, Mark, Placed, SoaSink};
use unievent_evt::encode::{encode_evt2, encode_evt21, encode_evt3};
use unievent_evt::{AnyDecoder, Decoder, Evt21Decoder, Evt2Decoder, Evt3Decoder, EvtFormat, TimeBase, WordOrder};

const SEEDS: u64 = 5000;

fn decode_split(d: &mut AnyDecoder, bytes: &[u8], r: &mut Rng, g: Geometry) -> EventBatch {
    let mut b = EventBatch::new(g);
    let mut s = SoaSink::new(&mut b);
    for ch in chunks(bytes, &splits(r, bytes.len())) {
        d.decode(ch, &mut s);
    }
    d.finish(&mut s);
    // The encoders write CD events only: the one mark is the decoder's first clock epoch, before any event.
    assert!(matches!(b.marks(), [] | [Placed { row: 0, mark: Mark::Epoch { .. } }]), "{:?}", b.marks());
    let (x, y, t, p) = b.into_columns();
    EventBatch::from_columns(x, y, t, p, g).unwrap()
}

fn geometry(r: &mut Rng) -> Geometry {
    match r.below(4) {
        0 => Geometry::new(320, 320),
        1 => Geometry::new(1280, 720),
        2 => Geometry::new(2048, 2048),
        _ => Geometry::new(1 + r.below(2048) as u16, 1 + r.below(2048) as u16),
    }
}

#[test]
fn roundtrip_all_formats_absolute_time() {
    for seed in 0..SEEDS {
        let mut r = Rng(seed);
        let g = geometry(&mut r);
        let n = 1 + r.below(4000) as usize;
        let t0 = r.below(1 << 20) as i64;
        let ev = events(&mut r, n, g, t0, 1 << 22);
        let s = ev.as_slice();
        for (fmt, bytes) in [
            (EvtFormat::Evt2, encode_evt2(&s).unwrap()),
            (EvtFormat::Evt21, encode_evt21(&s, WordOrder::Native).unwrap()),
            (EvtFormat::Evt3, encode_evt3(&s).unwrap()),
        ] {
            let mut d = AnyDecoder::new(fmt, Some(g), WordOrder::Native, TimeBase::Absolute);
            let got = decode_split(&mut d, &bytes, &mut r, g);
            assert_eq!(got, ev, "seed {seed} {fmt:?}: round trip differs");
            assert_eq!(d.counters().exact_events_lost(), 0, "seed {seed} {fmt:?}");
            assert_eq!(d.counters().reserved_words, 0, "seed {seed} {fmt:?}");
            assert_eq!(d.pending_bytes(), 0);
        }
        // Legacy (IMX636) word order for EVT 2.1.
        let bytes = encode_evt21(&s, WordOrder::Legacy).unwrap();
        let mut d = AnyDecoder::new(EvtFormat::Evt21, Some(g), WordOrder::Legacy, TimeBase::Absolute);
        assert_eq!(decode_split(&mut d, &bytes, &mut r, g), ev, "seed {seed} legacy");
    }
}

#[test]
fn roundtrip_time_shift_rules() {
    for seed in 0..300 {
        let mut r = Rng(10_000 + seed);
        let g = Geometry::new(640, 480);
        let t0 = r.below(1 << 23) as i64;
        let n = 1 + r.below(500) as usize;
        let ev = events(&mut r, n, g, t0, 1 << 16);
        let s = ev.as_slice();
        // EVT 2.x: shift = first TIME_HIGH = t0 rounded down to 64 us.
        for (fmt, bytes) in [(EvtFormat::Evt2, encode_evt2(&s).unwrap()), (EvtFormat::Evt21, encode_evt21(&s, WordOrder::Native).unwrap())] {
            let mut d = AnyDecoder::new(fmt, Some(g), WordOrder::Native, TimeBase::FirstTimeHigh);
            let got = decode_split(&mut d, &bytes, &mut r, g);
            let shift = (ev.t()[0] >> 6) << 6; // the first event's TIME_HIGH
            assert_eq!(d.time_shift(), Some(shift as u64));
            assert!(got.t().iter().zip(ev.t()).all(|(a, b)| *a == b - shift), "seed {seed} {fmt:?}");
        }
        // EVT 3.0 (OpenEB rule): shift = (first TIME_HIGH - 1) << 12, or 0 when the first TIME_HIGH is 0.
        let mut d = AnyDecoder::new(EvtFormat::Evt3, Some(g), WordOrder::Native, TimeBase::FirstTimeHigh);
        let got = decode_split(&mut d, &encode_evt3(&s).unwrap(), &mut r, g);
        let th = (ev.t()[0] >> 12) as u64;
        let shift = (th.saturating_sub(1) << 12) as i64;
        assert_eq!(d.time_shift(), Some(shift as u64));
        assert!(got.t().iter().zip(ev.t()).all(|(a, b)| *a == b - shift), "seed {seed} evt3");
    }
}

#[test]
fn time_wraps_are_counted() {
    // EVT 2.x: cross the 2^34 us wrap with dense TIME_HIGH; EVT 3.0: cross several 2^24 us wraps.
    let g = Geometry::new(320, 320);
    let mut r = Rng(77);
    let ev = events(&mut r, 20_000, g, (1i64 << 34) - 300_000, 2000);
    assert!(*ev.t().last().unwrap() >= 1i64 << 34);
    for fmt in [EvtFormat::Evt2, EvtFormat::Evt21] {
        // The encoder writes sensor time modulo 2^34; the decoder must count the loop and restore it.
        let bytes = match fmt {
            EvtFormat::Evt2 => encode_evt2(&ev.as_slice()).unwrap(),
            _ => encode_evt21(&ev.as_slice(), WordOrder::Native).unwrap(),
        };
        let mut d = AnyDecoder::new(fmt, Some(g), WordOrder::Native, TimeBase::Absolute);
        let got = decode_split(&mut d, &bytes, &mut r, g);
        assert_eq!(d.counters().time_loops, 1, "{fmt:?}");
        assert_eq!(got, ev, "{fmt:?}");
    }
    let ev3 = events(&mut r, 20_000, g, 1000, 1 << 23);
    assert!(*ev3.t().last().unwrap() > 3 * (1i64 << 24));
    let mut d = AnyDecoder::new(EvtFormat::Evt3, Some(g), WordOrder::Native, TimeBase::Absolute);
    let got = decode_split(&mut d, &encode_evt3(&ev3.as_slice()).unwrap(), &mut r, g);
    assert_eq!(got, ev3);
    assert!(d.counters().time_loops >= 3);
}

fn whole_vs_split<D: Decoder + Clone>(proto: &D, bytes: &[u8], r: &mut Rng) {
    let (mut a, mut b) = (proto.clone(), proto.clone());
    let (mut ra, mut rb) = (Rec::default(), Rec::default());
    a.decode(bytes, &mut ra);
    a.finish(&mut ra);
    for ch in chunks(bytes, &splits(r, bytes.len())) {
        b.decode(ch, &mut rb);
    }
    b.finish(&mut rb);
    assert_eq!(ra.0, rb.0);
    assert_eq!(a.counters(), b.counters());
}

#[test]
fn split_invariance_random_words() {
    for seed in 0..SEEDS {
        let mut r = Rng(50_000 + seed);
        let n = 1 + r.below(3000) as usize;
        let g = geometry(&mut r);
        let mut b2 = le32(&evt2_words(&mut r, n));
        let mut b21 = le64(&evt21_words(&mut r, n));
        let mut b3 = le16(&evt3_words(&mut r, n));
        for b in [&mut b2, &mut b21, &mut b3] {
            b.truncate(b.len() - r.below(3) as usize);
        }
        whole_vs_split(&Evt2Decoder::new(), &b2, &mut r);
        whole_vs_split(&Evt2Decoder::new().with_geometry(g), &b2, &mut r);
        whole_vs_split(&Evt21Decoder::new().with_geometry(g.width, g.height), &b21, &mut r);
        whole_vs_split(&Evt3Decoder::new(g), &b3, &mut r);
        whole_vs_split(&Evt3Decoder::new(g).with_time_base(TimeBase::Absolute), &b3, &mut r);
    }
}

#[test]
fn every_event_delivered_or_counted() {
    // Valid streams with injected faults: words before the first TIME_HIGH, pixels outside a smaller declared
    // geometry, and a truncated tail. delivered + counted == encoded, for every format.
    for seed in 0..SEEDS {
        let mut r = Rng(90_000 + seed);
        let big = Geometry::new(1280, 720);
        let small = Geometry::new(1 + r.below(1280) as u16, 1 + r.below(720) as u16);
        let n = 1 + r.below(3000) as usize;
        let t0 = r.below(1 << 20) as i64;
        let ev = events(&mut r, n, big, t0, 1 << 20);
        let s = ev.as_slice();
        let pre = r.below(20) as usize; // CD events placed before the first TIME_HIGH
        for fmt in [EvtFormat::Evt2, EvtFormat::Evt21, EvtFormat::Evt3] {
            let mut bytes = Vec::new();
            for _ in 0..pre {
                match fmt {
                    EvtFormat::Evt2 => bytes.extend_from_slice(&(1u32 << 28 | 5).to_le_bytes()),
                    EvtFormat::Evt21 => bytes.extend_from_slice(&(1u64 << 60 | 1).to_le_bytes()),
                    EvtFormat::Evt3 => bytes.extend_from_slice(&(0x2u16 << 12 | 7).to_le_bytes()),
                }
            }
            bytes.extend(match fmt {
                EvtFormat::Evt2 => encode_evt2(&s).unwrap(),
                EvtFormat::Evt21 => encode_evt21(&s, WordOrder::Native).unwrap(),
                EvtFormat::Evt3 => encode_evt3(&s).unwrap(),
            });
            let cut = r.below(fmt.word_bytes() as u64) as usize; // ragged tail: a partial final word
            bytes.extend(std::iter::repeat(0xAB).take(cut));
            let mut d = AnyDecoder::new(fmt, Some(small), WordOrder::Native, TimeBase::Absolute);
            let got = decode_split(&mut d, &bytes, &mut r, small);
            let c = d.counters();
            assert_eq!(
                got.len() as u64 + c.exact_events_lost(),
                ev.len() as u64 + pre as u64,
                "seed {seed} {fmt:?}: delivered {} + lost {} != encoded {} + pre {pre}; {c:?}",
                got.len(),
                c.exact_events_lost(),
                ev.len()
            );
            assert_eq!(c.words_before_base, pre as u64);
            assert_eq!(c.truncated_bytes, cut as u64);
            // EVT 2.x drop out-of-geometry pixels; EVT 3.0 (like OpenEB) checks rows and vector bases only.
            if fmt != EvtFormat::Evt3 {
                assert!(got.validate(false).is_ok(), "seed {seed} {fmt:?}");
            } else {
                assert!(got.y().iter().all(|&y| y < small.height));
            }
        }
    }
}
