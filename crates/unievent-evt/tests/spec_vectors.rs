//! Hand-built word sequences from the Prophesee format pages (EVT 2.0, EVT 3.0) with expected output worked out
//! by hand from the bit layouts, plus OpenEB's documented time rules.

use unievent_core::{CountSink, Each, Geometry, Sink};
use unievent_evt::{Decoder, Evt2Decoder, Evt3Decoder, TimeBase};

#[derive(Default)]
struct Rec(Vec<String>);
impl Sink for Rec {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, mut m: u32) {
        while m != 0 {
            let b = m.trailing_zeros() as u16;
            m &= m - 1;
            self.0.push(format!("cd x{} y{y} p{p} t{t}", x0 + b));
        }
    }
    fn trigger(&mut self, t: i64, id: u8, v: bool) {
        self.0.push(format!("trig t{t} id{id} v{v}"));
    }
    fn others(&mut self, t: i64, s: u16, pl: u32) {
        self.0.push(format!("oth t{t} sub{s:#x} pl{pl}"));
    }
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

fn b32(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|w| w.to_le_bytes()).collect()
}
fn b16(w: &[u16]) -> Vec<u8> {
    w.iter().flat_map(|w| w.to_le_bytes()).collect()
}

// EVT 2.0 word builders (bits 31..28 type).
fn th2(v: u32) -> u32 {
    0x8 << 28 | v
}
fn cd2(p: u32, ts: u32, x: u32, y: u32) -> u32 {
    p << 28 | ts << 22 | x << 11 | y
}

#[test]
fn evt2_cd_trigger_others() {
    let words = [
        cd2(1, 0, 1, 1), // before the first TIME_HIGH: dropped, counted
        th2(1),          // base 64 us
        cd2(1, 5, 100, 200),
        cd2(0, 63, 2047, 2047),
        0xA << 28 | 3 << 22 | 2 << 8 | 1,       // trigger id 2 rising at base + 3
        0xE << 28 | 7 << 22 | 0x0014,           // OTHERS subtype 0x14 at base + 7 ...
        0xF << 28 | 1234,                       // ... with a CONTINUED payload
        0xE << 28 | 9 << 22 | 0x0016,           // OTHERS without CONTINUED
        th2(2),
        cd2(0, 1, 7, 8),
        0x3 << 28,                              // reserved type
    ];
    let mut d = Evt2Decoder::new().with_time_base(TimeBase::Absolute);
    let mut r = Rec::default();
    d.decode(&b32(&words), &mut r);
    d.finish(&mut r);
    assert_eq!(
        r.0,
        [
            "cd x100 y200 p1 t69",
            "cd x2047 y2047 p0 t127",
            "trig t67 id2 vtrue",
            "oth t71 sub0x14 pl1234",
            "oth t73 sub0x16 pl0",
            "cd x7 y8 p0 t129",
        ]
    );
    let c = d.counters();
    assert_eq!((c.words_before_base, c.events_before_base, c.reserved_words), (1, 1, 1));
    // Shifted (OpenEB default): time zero at the first TIME_HIGH.
    let mut d = Evt2Decoder::new();
    let mut r = Rec::default();
    d.decode(&b32(&words), &mut r);
    assert_eq!(r.0[0], "cd x100 y200 p1 t5");
    assert_eq!(d.time_shift(), Some(64));
}

#[test]
fn evt2_wrap_and_discrepancy() {
    let max = (1u32 << 28) - 1;
    let words = [th2(max), cd2(1, 0, 0, 0), th2(0), cd2(1, 0, 0, 0), th2(0), th2(100), th2(50), cd2(1, 1, 0, 0)];
    let mut t = Vec::new();
    let mut d = Evt2Decoder::new().with_time_base(TimeBase::Absolute);
    d.decode(&b32(&words), &mut Each(|_, _, _, tt| t.push(tt)));
    assert_eq!(t, [(max as i64) << 6, 1i64 << 34, 50 * 64 + 1]);
    assert_eq!(d.epochs().last().0, 2, "reset opens a fresh raw-tick epoch after the counted wrap");
    assert_eq!(d.counters().time_loops, 1);
    assert_eq!(d.counters().time_high_discrepancies, 1); // 100 -> 50
}

#[test]
fn evt2_others_split_from_its_continued_word() {
    let words = [th2(0), 0xE << 28 | 0x0014, 0xF << 28 | 99];
    let bytes = b32(&words);
    for cut in 0..=bytes.len() {
        let mut d = Evt2Decoder::new();
        let mut r = Rec::default();
        d.decode(&bytes[..cut], &mut r);
        d.decode(&bytes[cut..], &mut r);
        assert_eq!(r.0, ["oth t0 sub0x14 pl99"], "cut {cut}");
    }
}

// EVT 3.0 word builder (bits 15..12 type).
fn w3(ty: u16, c: u16) -> u16 {
    ty << 12 | c
}

#[test]
fn evt3_addr_vectors_time() {
    let g = Geometry::new(1280, 720);
    let words = [
        w3(0x2, 5),                 // before the first TIME_HIGH: dropped
        w3(0x8, 0x001),             // TIME_HIGH 1 -> t = 4096
        w3(0x6, 0x123),             // TIME_LOW -> t = 4096 + 291 = 4387
        w3(0x0, 10),                // y = 10
        w3(0x2, 1 << 11 | 5),       // ON event x=5
        w3(0x3, 64),                // vector base x=64, OFF
        w3(0x4, 0x00F),             // bits 0-3   -> x 64..67
        w3(0x4, 0x001),             // bit 12     -> x 76
        w3(0x5, 0x80),              // bit 31     -> x 95
        w3(0x4, 0x001),             // next group: base advanced to 96 -> x 96
        w3(0x4, 0x000),
        w3(0x5, 0x00),
        w3(0xA, 3 << 8 | 1),        // trigger id 3 value 1
        w3(0xE, 0x014),             // OTHERS subtype 0x14 + CONTINUED_12/12/4 payload
        w3(0xF, 0x001),
        w3(0xF, 0x002),
        w3(0x7, 0x3),
    ];
    let mut d = Evt3Decoder::new(g).with_time_base(TimeBase::Absolute);
    let mut r = Rec::default();
    d.decode(&b16(&words), &mut r);
    let t = 4096 + 0x123;
    let mut want = vec![format!("cd x5 y10 p1 t{t}")];
    for x in [64, 65, 66, 67, 76, 95, 96] {
        want.push(format!("cd x{x} y10 p0 t{t}"));
    }
    want.push(format!("trig t{t} id3 vtrue"));
    want.push(format!("oth t{t} sub0x14 pl{}", 1 | 2 << 12 | 3 << 24));
    assert_eq!(r.0, want);
    assert_eq!(d.counters().words_before_base, 1);
    // OpenEB shift rule: (first TIME_HIGH - 1) << 12 = 0 here, so shifted time equals absolute time.
    let mut d = Evt3Decoder::new(g);
    let mut c = CountSink::default();
    d.decode(&b16(&words), &mut c);
    assert_eq!((c.events, c.last_t), (8, t as i64));
    assert_eq!(d.time_shift(), Some(0));
}

#[test]
fn evt3_drops_are_counted() {
    let g = Geometry::new(1280, 720);
    let words = [
        w3(0x8, 5),
        w3(0x0, 10),
        w3(0x4, 0xFFF), // vector with no VECT_BASE_X seen: dropped (12 events)
        w3(0x4, 0x000),
        w3(0x5, 0x00),
        w3(0x3, 1270),  // base 1270 + 32 > 1280: next vector dropped
        w3(0x4, 0x003),
        w3(0x4, 0x000),
        w3(0x5, 0x00),
        w3(0x0, 800),   // y >= height
        w3(0x2, 3),     // dropped, out of range
        w3(0x1, 4),     // EM row
        w3(0x2, 3),     // dropped, unsupported class
        w3(0x0, 11),
        w3(0x2, 9),     // delivered
    ];
    let mut d = Evt3Decoder::new(g);
    let mut c = CountSink::default();
    d.decode(&b16(&words), &mut c);
    let k = d.counters();
    assert_eq!(c.events, 1);
    assert_eq!((k.invalid_vector_words, k.invalid_vector_events), (2, 14));
    assert_eq!(k.out_of_range_events, 1);
    assert_eq!(k.unsupported_class_events, 1);
}

#[test]
fn evt3_time_high_wrap() {
    let g = Geometry::new(640, 480);
    let words = [w3(0x8, 0xFFF), w3(0x0, 1), w3(0x2, 1), w3(0x8, 0x000), w3(0x2, 2), w3(0x8, 0x7FF), w3(0x8, 0x7FE), w3(0x2, 3)];
    let mut t = Vec::new();
    let mut d = Evt3Decoder::new(g).with_time_base(TimeBase::Absolute);
    d.decode(&b16(&words), &mut Each(|_, _, _, tt| t.push(tt)));
    assert_eq!(t, [0xFFF << 12, 1 << 24, 0x7FE << 12]);
    assert_eq!(d.epochs().last().0, 2, "reset opens a fresh raw-tick epoch after the counted wrap");
    assert_eq!(d.counters().time_loops, 1);
    assert_eq!(d.counters().time_high_discrepancies, 1); // 0x7FF -> 0x7FE
}
