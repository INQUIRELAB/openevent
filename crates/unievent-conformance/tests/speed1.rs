//! The bulk and direct output paths deliver exactly what the generic path delivers. The
//! reference is a sink with only the required methods (`Plain`), so `cd` and `cd_columns` take the trait defaults:
//! the path every sink had before. Every reader feeds every sink (`AosBatch` inline and over caller buffers of 33 to
//! 64 slots, `SoaSink` from capacity 0, 1 and exact, `Each`) over input splits, malformed words and records, and the
//! scalar/vector boundaries; events, marks, counters and ledgers must be equal. Files are built in memory
//! (`accounting_util`, the EVT encoders); the real-file test reads the reference set under `EVENT_VISION_SDK_OPENEB_REF` when present.
//! Falsifies: "the bulk output paths change no event, mark, counter or ledger entry".

mod accounting_util;
mod speed1_ecf;

use accounting_util::{aedat4, aedat4_ordered, body, cd, dat, ev, hdf5, info, trig, Pkt};
use std::io::Cursor;
use std::path::PathBuf;
use unievent_aedat::Aedat4Reader;
use unievent_core::sink::AosBatch;
use unievent_core::{put_cd, ClockEpoch, Each, EventCD, Geometry, Sink};
use unievent_evidence::AcquisitionId;
use unievent_evt::encode::{encode_evt2, encode_evt21, encode_evt3};
use unievent_evt::{AnyDecoder, Decoder, EvtFormat, TimeBase, WordOrder};
use unievent_hdf5::Hdf5Reader;
use unievent_raw::dat::DatReader;
use unievent_raw::RawReader;
use unievent_stream::{EventBatch, EventSlice, Mark, SoaSink};

type Ev = (u16, u16, u8, i64);

/// Delivered events and the non-CD words with the number of events before each.
#[derive(Clone, Debug, Default, PartialEq)]
struct Out {
    ev: Vec<Ev>,
    marks: Vec<(usize, String)>,
}

/// The generic path: only the required methods, a plain bit loop.
#[derive(Default)]
struct Plain(Out);

impl Sink for Plain {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, mut m: u32) {
        while m != 0 {
            self.0.ev.push((x0.wrapping_add(m.trailing_zeros() as u16), y, p, t));
            m &= m - 1;
        }
    }
    fn trigger(&mut self, t: i64, id: u8, value: bool) {
        self.0.marks.push((self.0.ev.len(), format!("{:?}", Mark::Trigger { t, id, value })));
    }
    fn others(&mut self, t: i64, subtype: u16, payload: u32) {
        self.0.marks.push((self.0.ev.len(), format!("{:?}", Mark::Others { t, subtype, payload })));
    }
    fn clock_epoch(&mut self, epoch: ClockEpoch, t: i64) {
        self.0.marks.push((self.0.ev.len(), format!("{:?}", Mark::Epoch { t, epoch })));
    }
    fn flush(&mut self) {}
}

/// A batch's events and marks in `Out` form.
fn of_batch(b: &EventBatch) -> Out {
    let ev = (0..b.len()).map(|i| (b.x()[i], b.y()[i], b.p()[i], b.t()[i])).collect();
    let marks = b.marks().iter().map(|m| (m.row, format!("{:?}", m.mark))).collect();
    Out { ev, marks }
}

fn of_aos(ev: &[EventCD]) -> impl Iterator<Item = Ev> + '_ {
    ev.iter().map(|e| (e.x, e.y, e.p as u8, e.t))
}

/// One file or payload for one reader.
#[derive(Clone)]
enum Input {
    /// A RAW file, read in chunks of the given size, in the given time base.
    Raw(Vec<u8>, usize, TimeBase),
    Dat(Vec<u8>, usize),
    Aedat(Vec<u8>),
    Hdf5(Vec<u8>),
}

const ACQ: u64 = 7;

/// Decodes `input` into `sink`; the reader's ledger (one durable id for every run) and counters.
fn decode<S: Sink>(input: &Input, sink: &mut S) -> (String, String) {
    let acq = AcquisitionId::durable(ACQ).unwrap();
    match input {
        Input::Raw(b, chunk, tb) => {
            let mut r = RawReader::new(Cursor::new(b), *tb).unwrap().with_chunk_size(*chunk).with_acquisition(acq).unwrap();
            r.decode_all(sink).unwrap();
            (r.ledger().to_json(), format!("{:?}", r.decoder.counters()))
        }
        Input::Dat(b, chunk) => {
            let mut r = DatReader::new(Cursor::new(b)).unwrap().with_chunk_size(*chunk).with_acquisition(acq).unwrap();
            r.decode_all(sink).unwrap();
            (r.ledger().to_json(), format!("{:?}", r.counters))
        }
        Input::Aedat(b) => {
            let mut r = Aedat4Reader::new(Cursor::new(b)).unwrap().with_acquisition(acq).unwrap();
            r.decode_all(None, sink).unwrap();
            (r.ledger().to_json(), format!("{:?}", r.counters))
        }
        Input::Hdf5(b) => {
            let mut r = Hdf5Reader::new(Cursor::new(b)).unwrap().with_acquisition(acq).unwrap();
            r.decode_all(sink).unwrap();
            (r.ledger().to_json(), format!("{:?}", r.counters))
        }
    }
}

/// The reader's own whole-file call (`read_all`), as `Out`, with its ledger.
fn read_all(input: &Input) -> (Out, String) {
    let acq = AcquisitionId::durable(ACQ).unwrap();
    let (b, l) = match input {
        Input::Raw(b, chunk, tb) => RawReader::new(Cursor::new(b), *tb).unwrap().with_chunk_size(*chunk).with_acquisition(acq).unwrap().read_all().unwrap(),
        Input::Dat(b, chunk) => DatReader::new(Cursor::new(b)).unwrap().with_chunk_size(*chunk).with_acquisition(acq).unwrap().read_all().unwrap(),
        Input::Aedat(b) => Aedat4Reader::new(Cursor::new(b)).unwrap().with_acquisition(acq).unwrap().read_all(None).unwrap(),
        Input::Hdf5(b) => Hdf5Reader::new(Cursor::new(b)).unwrap().with_acquisition(acq).unwrap().read_all().unwrap(),
    };
    (of_batch(&b), l.to_json())
}

/// Every sink against the generic path on `input`. `name` labels the failure; the reference is returned.
fn every_sink(name: &str, input: &Input) -> Out {
    let mut plain = Plain::default();
    let want_ledger = decode(input, &mut plain);
    let want = plain.0;

    let mut each = Vec::new();
    let got = decode(input, &mut Each(|x: u16, y: u16, p: u8, t: i64| each.push((x, y, p, t))));
    assert_eq!(each, want.ev, "{name}: Each differs from the generic path");
    assert_eq!(got, want_ledger, "{name}: ledger or counters under Each");

    for slots in [0usize, 33, 34, 47, 64] {
        let mut aos = Vec::new();
        let mut most = 0;
        let f = |e: &[EventCD]| {
            most = most.max(e.len());
            aos.extend(of_aos(e));
        };
        let got = if slots == 0 {
            let mut s = AosBatch::new(f);
            let l = decode(input, &mut s);
            s.flush();
            l
        } else {
            let mut s = AosBatch::with_buffer(f, vec![EventCD::default(); slots]);
            let l = decode(input, &mut s);
            s.flush();
            l
        };
        assert_eq!(aos, want.ev, "{name}: AosBatch ({slots} slots, 0 = inline) differs from the generic path");
        assert!(slots == 0 || most < slots, "{name}: AosBatch ({slots} slots) delivered {most} events at once");
        assert_eq!(got, want_ledger, "{name}: ledger or counters under AosBatch ({slots} slots)");
    }

    for cap in [0usize, 1, want.ev.len()] {
        let mut b = EventBatch::with_capacity(Geometry::MAX_EVT, cap);
        let got = decode(input, &mut SoaSink::new(&mut b));
        assert_eq!(of_batch(&b), want, "{name}: SoaSink (capacity {cap}) differs from the generic path");
        assert_eq!(got, want_ledger, "{name}: ledger or counters under SoaSink (capacity {cap})");
    }

    let (whole, l) = read_all(input);
    assert_eq!(whole.ev, want.ev, "{name}: read_all differs from the generic path");
    assert_eq!(l, want_ledger.0, "{name}: read_all ledger");
    want
}

/// Deterministic xorshift.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Time-sorted events on 640 x 480: single pixels and row runs of 1 to 32 pixels at one time (mask widths across the
/// scalar/vector boundary: 1, 4, 5, 31 and 32 bits among them), polarity 0 and 1.
fn events(seed: u64, n: usize) -> (Vec<u16>, Vec<u16>, Vec<i64>, Vec<u8>) {
    let mut r = Rng(seed);
    let (mut x, mut y, mut t, mut p) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut now = 1_000 + r.below(5_000) as i64;
    while t.len() < n {
        now += r.below(90) as i64;
        let run = [1, 1, 1, 2, 4, 5, 31, 32, 3][r.below(9) as usize];
        let (x0, row, pol) = (32 * r.below(18) as u16 + r.below(4) as u16, r.below(480) as u16, r.below(2) as u8);
        for i in 0..run {
            x.push(x0 + i);
            y.push(row);
            t.push(now);
            p.push(pol);
        }
    }
    (x, y, t, p)
}

/// A RAW file: a `% format` header and `payload`.
fn raw_file(format: EvtFormat, payload: &[u8]) -> Vec<u8> {
    let mut f = format!("% evt {}\n% format {};height=480;width=640\n% end\n", format.legacy_evt(), format.header_name()).into_bytes();
    f.extend_from_slice(payload);
    f
}

/// `payload` with malformed words inserted at word boundaries: words of reserved types, IMU and stray CONTINUED (EVT
/// 2.0), reserved types (EVT 2.1), and in EVT 3.0 an orphan VECT_8, a VECT_12 cut by an ADDR_Y, an EM row and an ADDR_X
/// beyond the width.
fn malformed(format: EvtFormat, payload: &[u8], seed: u64) -> Vec<u8> {
    let wb = format.word_bytes();
    let bad: Vec<Vec<u8>> = match format {
        EvtFormat::Evt2 => [0x3000_0000u32, 0xD000_0001, 0xF000_0002, 0x7123_4567].iter().map(|w| w.to_le_bytes().to_vec()).collect(),
        EvtFormat::Evt21 => [0x2000_0000_0000_0001u64, 0x9000_0000_0000_0000, 0xF000_0000_0000_0000].iter().map(|w| w.to_le_bytes().to_vec()).collect(),
        EvtFormat::Evt3 => [vec![0x5003u16], vec![0x4FFF, 0x0010], vec![0x1005, 0x2003], vec![0x07FF], vec![0x2FFF]]
            .iter()
            .map(|ws| ws.iter().flat_map(|w| w.to_le_bytes()).collect())
            .collect(),
    };
    let mut r = Rng(seed);
    let words = payload.len() / wb;
    let mut at: Vec<usize> = (0..6).map(|_| wb * (1 + r.below(words as u64 - 1) as usize)).collect();
    at.sort_unstable();
    let mut out = Vec::new();
    let mut from = 0;
    for (k, &a) in at.iter().enumerate() {
        out.extend_from_slice(&payload[from..a]);
        out.extend_from_slice(&bad[k % bad.len()]);
        from = a;
    }
    out.extend_from_slice(&payload[from..]);
    out
}

/// EVT payloads (2.0, 2.1, 3.0) of about `n` events, clean (with the events they encode) and with malformed words.
fn evt_payloads(n: usize) -> Vec<(String, EvtFormat, Vec<u8>, Option<Vec<Ev>>)> {
    let (x, y, t, p) = events(0x5EED_0001 + n as u64, n);
    let ev = EventSlice { x: &x, y: &y, t: &t, p: &p, geometry: Geometry::new(640, 480) };
    let truth: Vec<Ev> = (0..t.len()).map(|i| (x[i], y[i], p[i], t[i])).collect();
    let mut v = Vec::new();
    for (format, payload) in [
        (EvtFormat::Evt2, encode_evt2(&ev).unwrap()),
        (EvtFormat::Evt21, encode_evt21(&ev, WordOrder::Native).unwrap()),
        (EvtFormat::Evt3, encode_evt3(&ev).unwrap()),
    ] {
        v.push((format!("{format:?} clean"), format, payload.clone(), Some(truth.clone())));
        v.push((format!("{format:?} malformed"), format, malformed(format, &payload, n as u64), None));
    }
    v
}

/// The RAW reader over chunk sizes from 1 byte to 1 MiB, and the decoders over every two-slice split of a small
/// payload, into every sink.
#[test]
fn today_s1_raw_sinks_equal_generic_path() {
    for (name, format, payload, truth) in evt_payloads(700) {
        let file = raw_file(format, &payload);
        for chunk in [1usize, 3, 8, 13, 64, 1000, 1 << 20] {
            let want = every_sink(&format!("{name}, chunk {chunk}"), &Input::Raw(file.clone(), chunk, TimeBase::Absolute));
            assert!(truth.as_ref().map_or(true, |t| *t == want.ev), "{name}, chunk {chunk}: the generic path differs from the encoded events");
        }
    }
    for (name, format, payload, _) in evt_payloads(120) {
        let dec = || AnyDecoder::new(format, Some(Geometry::new(640, 480)), WordOrder::Native, TimeBase::FirstTimeHigh);
        let mut plain = Plain::default();
        let mut d = dec();
        d.decode(&payload, &mut plain);
        d.finish(&mut plain);
        let want = plain.0;
        for k in 0..=payload.len() {
            let (a, b) = payload.split_at(k);
            let mut aos = Vec::new();
            let mut s = AosBatch::with_buffer(|e: &[EventCD]| aos.extend(of_aos(e)), vec![EventCD::default(); 33]);
            let mut d = dec();
            d.decode(a, &mut s);
            d.decode(b, &mut s);
            d.finish(&mut s);
            drop(s);
            assert_eq!(aos, want.ev, "{name}: AosBatch split at byte {k} differs");
            let mut batch = EventBatch::new(Geometry::MAX_EVT);
            let mut s = SoaSink::new(&mut batch);
            let mut d = dec();
            d.decode(a, &mut s);
            d.decode(b, &mut s);
            d.finish(&mut s);
            drop(s);
            assert_eq!(of_batch(&batch), want, "{name}: SoaSink split at byte {k} differs");
        }
    }
}

/// EVT 2.0 words: CD words on random pixels and, every 97 words in turn, the words that end a run written into lent
/// slots or rows: TIME_HIGH one unit on, the same unit, seven units on and three back (a reset), a trigger, OTHERS
/// with CONTINUED, CD words outside 640 x 480 (x, y, both) and on its last pixel; once, a jump to the top of the time
/// range and a wrap.
fn evt2_runs(seed: u64) -> Vec<u8> {
    let mut r = Rng(seed);
    let cd = |r: &mut Rng, x: u32, y: u32| (r.below(2) as u32) << 28 | (r.below(64) as u32) << 22 | x << 11 | y;
    let mut th = 1000u32;
    let mut w = vec![0x8000_0000 | th];
    for i in 0..4000u32 {
        let word = match (i, i % 97) {
            (2000, _) => {
                th = 0x0FFF_FFF0;
                0x8000_0000 | th
            }
            (2010, _) => {
                th = 50;
                0x8000_0000 | th
            }
            (_, 10) => {
                th += 1;
                0x8000_0000 | th
            }
            (_, 20) => 0x8000_0000 | th,
            (_, 30) => {
                th += 7;
                0x8000_0000 | th
            }
            (_, 40) => {
                th -= 3;
                0x8000_0000 | th
            }
            (_, 50) => 0xA000_0000 | (r.below(64) as u32) << 22 | 3 << 8 | 1,
            (_, 60) => {
                w.push(0xE000_0000 | (r.below(64) as u32) << 22 | 0x1234);
                0xF000_0000 | 0x0ABC_DEF
            }
            (_, 70) => cd(&mut r, 640, 5),
            (_, 71) => cd(&mut r, 639, 480),
            (_, 72) => cd(&mut r, 639, 479),
            (_, 73) => cd(&mut r, 2047, 2047),
            _ => {
                let (x, y) = (r.below(640) as u32, r.below(480) as u32);
                cd(&mut r, x, y)
            }
        };
        w.push(word);
    }
    w.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// EVT 2.1 words: CD words of one pixel (most) or a few, and every 89 words in turn the words that end a run: TIME_HIGH
/// one unit on, the same unit, five units on (a hole) and three back (a reset), a trigger, OTHERS, CONTINUED, vectors
/// at the right edge of a `width`-wide sensor (filling it exactly, one pixel inside, one outside, several inside with
/// x0 + 32 past the edge, several across it, one pixel on the edge, a vector one column too wide), a row outside 480,
/// words with no pixel inside and outside, a full mask; once, a jump to the top of the time range, a wrap and a jump on
/// (the steps after a wrap keep its count). Legacy order swaps each word's halves.
fn evt21_runs(seed: u64, width: u64, legacy: bool) -> Vec<u8> {
    let mut r = Rng(seed);
    let cd = |r: &mut Rng, x0: u64, y: u64, mask: u64| r.below(2) << 60 | r.below(64) << 54 | x0 << 43 | y << 32 | mask;
    let th = |t: u64| 0x8u64 << 60 | t << 32;
    let mut t28 = 1000u64;
    let mut w = vec![th(t28)];
    for i in 0..4000u64 {
        let (x0, y) = (r.below(width - 32), r.below(480));
        let word = match (i, i % 89) {
            (2000, _) => {
                t28 = 0x0FFF_FFFF;
                th(t28)
            }
            (2010, _) => {
                t28 = 0;
                th(t28)
            }
            (2011, _) => {
                t28 = 50;
                th(t28)
            }
            (_, 10) => {
                t28 += 1;
                th(t28)
            }
            (_, 20) => th(t28),
            (_, 30) => {
                t28 += 5;
                th(t28)
            }
            (_, 40) => {
                t28 -= 3;
                th(t28)
            }
            (_, 50) => 0xAu64 << 60 | r.below(64) << 54 | 2 << 40 | 1 << 32,
            (_, 60) => 0xEu64 << 60 | r.below(64) << 54 | 0x42 << 32 | 0xDEAD_BEEF,
            (_, 61) => 0xFu64 << 60 | 5,
            (_, 70) => cd(&mut r, width - 32, y, 0xF00F_0001),
            (_, 71) => cd(&mut r, width - 20, y, 1 << 3),
            (_, 72) => cd(&mut r, width - 20, y, 1 << 25),
            (_, 73) => cd(&mut r, width - 20, y, 0x0000_0F0F),
            (_, 74) => cd(&mut r, width - 20, y, 0xF000_0001),
            (_, 75) => cd(&mut r, x0, 480, 1),
            (_, 76) => cd(&mut r, x0, y, 0),
            (_, 77) => cd(&mut r, (width + 3).min(2047), y, 0),
            (_, 78) => cd(&mut r, x0, y, 0xFFFF_FFFF),
            (_, 79) => cd(&mut r, width - 20, y, 1 << 20),
            (_, 80) => cd(&mut r, width - 31, y, 0x8000_0001),
            _ if r.below(5) == 0 => {
                let m = 1u64 << r.below(32) | 1 << r.below(32) | 1 << r.below(32);
                cd(&mut r, x0, y, m)
            }
            _ => {
                let bit = 1u64 << r.below(32);
                cd(&mut r, x0, y, bit)
            }
        };
        w.push(word);
    }
    w.iter().flat_map(|w| if legacy { w.rotate_right(32) } else { *w }.to_le_bytes()).collect()
}

/// EVT 2.0 and 2.1 runs written straight into lent record slots and column rows equal the generic
/// path at every word that ends a run (`evt2_runs`, `evt21_runs`), with a header geometry and without one (2.0: no
/// check; 2.1: 2048 x 2048), in both EVT 2.1 word orders, over chunk sizes from one byte up.
#[test]
fn today_s1_evt_runs_equal_generic_path() {
    let legacy_header = |evt: &str| format!("% evt {evt}\n% end\n").into_bytes();
    let files = [
        ("evt 2.0, 640 x 480", raw_file(EvtFormat::Evt2, &evt2_runs(0xE2))),
        ("evt 2.0, no geometry", [legacy_header("2.0"), evt2_runs(0xE3)].concat()),
        ("evt 2.1, 640 x 480", raw_file(EvtFormat::Evt21, &evt21_runs(0xE21, 640, false))),
        ("evt 2.1, no geometry", [legacy_header("2.1"), evt21_runs(0xE22, 2048, false)].concat()),
        ("evt 2.1 legacy order, 640 x 480", [b"% evt 2.1\n% format EVT21;height=480;width=640\n% endianness legacy\n% end\n".to_vec(), evt21_runs(0xE23, 640, true)].concat()),
    ];
    for (name, file) in files {
        for chunk in [1usize, 7, 64, 1000, 1 << 20] {
            let want = every_sink(&format!("{name}, chunk {chunk}"), &Input::Raw(file.clone(), chunk, TimeBase::FirstTimeHigh));
            assert!(want.ev.len() > 3000 && want.marks.len() > 60, "{name}: the stream decodes to too little ({} events, {} marks)", want.ev.len(), want.marks.len());
        }
    }
}

/// `.dat` records with polarity 2 and 15, pixels outside the header's 640 x 480 (x or y alone, on its edge and past
/// it), time stepping back, and a partial last record, read in chunks of one record up to 1 MiB.
#[test]
fn today_s1_dat_sinks_equal_generic_path() {
    let mut r = Rng(0xDA7);
    let mut recs = Vec::new();
    let mut t = 100u32;
    for i in 0..3000u32 {
        t = if i % 997 == 500 { t - 50 } else { t + r.below(7) as u32 };
        let (x, y) = match i % 301 {
            7 => (700, 2),
            70 => (640, 3),
            140 => (4, 480),
            210 => (5, 900),
            _ => (r.below(640) as u16, r.below(480) as u16),
        };
        let p = match i % 211 { 3 => 2, 9 => 15, _ => (r.below(2)) as u8 };
        recs.push((t, x, y, p));
    }
    let truth: Vec<Ev> = recs.iter().map(|&(t, x, y, p)| (x, y, p, t as i64)).collect();
    let mut file = dat(&recs);
    for chunk in [8usize, 16, 40, 4096, 1 << 20] {
        let want = every_sink(&format!("dat, chunk {chunk}"), &Input::Dat(file.clone(), chunk));
        assert_eq!(want.ev, truth, "dat, chunk {chunk}: the generic path differs from the records");
    }
    file.extend_from_slice(&[1, 2, 3]);
    let want = every_sink("dat with a partial last record", &Input::Dat(file.clone(), 24));
    assert_eq!(want.ev, truth, "dat with a partial last record: every whole record is delivered");
    let mut rd = DatReader::new(Cursor::new(&file)).unwrap().with_chunk_size(40);
    rd.decode_all(&mut AosBatch::new(|_: &[EventCD]| {})).unwrap();
    let c = rd.counters;
    let polarity = recs.iter().filter(|r| r.3 > 1).count() as u64;
    let geometry = recs.iter().filter(|r| r.1 >= 640 || r.2 >= 480).count() as u64;
    let back = recs.windows(2).filter(|w| w[1].0 < w[0].0).count() as u64;
    assert_eq!((c.records, c.polarity_not_binary, c.out_of_geometry, c.time_regressions, c.truncated_bytes), (recs.len() as u64, polarity, geometry, back, 3), "dat counters: {c:?}");
}

/// AEDAT4 packets with negative coordinates (dropped and counted), polarity 2 and pixels outside the stream's 64 x 48
/// (delivered and counted), an empty packet, an untimed table entry and a trigger stream; with and without the table.
#[test]
fn today_s1_aedat4_sinks_equal_generic_path() {
    let xml = info(&[(0, "events", "EVTS"), (1, "triggers", "TRIG")]);
    let mut r = Rng(0xAED4);
    let mut pkts = Vec::new();
    let (mut negative, mut kept, mut t) = (0u64, 0u64, 1000i64);
    let (mut truth, mut polarity, mut geometry) = (Vec::new(), 0u64, 0u64);
    for k in 0..12 {
        let n = [0usize, 1, 5, 31, 32, 33, 200, 2049, 7, 1, 64, 300][k];
        let mut evs = Vec::new();
        for i in 0..n {
            t += r.below(3) as i64;
            let (x, y) = match i % 97 {
                5 => (-1, 3),
                6 => (4, -2),
                7 => (70, 3),
                _ => (r.below(64) as i16, r.below(48) as i16),
            };
            let p = if i % 89 == 11 { 2 } else { r.below(2) as u8 };
            if x < 0 || y < 0 {
                negative += 1;
            } else {
                kept += 1;
                truth.push((x as u16, y as u16, (p != 0) as u8, t));
                polarity += (p > 1) as u64;
                geometry += (x >= 64 || y >= 48) as u64;
            }
            evs.push(ev(t, x, y, p));
        }
        pkts.push(Pkt { stream: 0, body: body(b"EVTS", &evs), elements: n as i64, ts_start: t });
        if k % 4 == 1 {
            pkts.push(Pkt { stream: 1, body: body(b"TRIG", &[trig(t), trig(t + 1)]), elements: 2, ts_start: t });
        }
    }
    pkts.push(Pkt { stream: 0, body: body(b"EVTS", &[ev(t + 5, 1, 1, 1)]), elements: 1, ts_start: -1 });
    for table in [true, false] {
        let file = aedat4(&xml, &pkts, table);
        let want = every_sink(&format!("aedat4, table {table}"), &Input::Aedat(file.clone()));
        assert_eq!(want.ev[..truth.len()], truth[..], "aedat4, table {table}: the generic path differs from the packets' events");
        let mut rd = Aedat4Reader::new(Cursor::new(&file)).unwrap();
        rd.decode_all(None, &mut AosBatch::new(|_: &[EventCD]| {})).unwrap();
        // without a table the untimed entry's packet is found by the scan and read as any other
        let untimed = if table { 0 } else { 1 };
        let c = rd.counters;
        assert_eq!((c.events, c.dropped_negative_coord), (kept + untimed, negative), "aedat4 event counts, table {table}: {c:?}");
        assert_eq!((c.polarity_not_binary, c.out_of_geometry), (polarity, geometry), "aedat4 anomaly counts, table {table}: {c:?}");
        assert_eq!(want.ev.len() as u64, kept + untimed, "aedat4 events delivered, table {table}");
    }
}

/// HDF5 chunks stored raw (filter skipped) with polarity 2 and -1, a short edge chunk and a chunk past the extent.
#[test]
fn today_s1_hdf5_sinks_equal_generic_path() {
    let mut r = Rng(0x4DF5);
    let ce = 50u64;
    let mut chunks = Vec::new();
    let mut t = 10i64;
    for k in 0..5u64 {
        let n = if k == 3 { 20 } else { ce as usize };
        let recs = (0..n)
            .map(|i| {
                t += r.below(4) as i64;
                let p = match i % 23 { 4 => 2, 5 => -1, _ => r.below(2) as i16 };
                cd(t, r.below(640) as u16, r.below(480) as u16, p)
            })
            .collect();
        chunks.push((k * ce, recs));
    }
    let len = 3 * ce + 20;
    let file = hdf5(len, ce as u32, &chunks);
    let want = every_sink("hdf5 raw chunks", &Input::Hdf5(file.clone()));
    let recs: Vec<[u8; 16]> = chunks.iter().flat_map(|c| c.1.iter().copied()).take(len as usize).collect();
    let field = |r: &[u8; 16], a: usize| u16::from_le_bytes([r[a], r[a + 1]]);
    let truth: Vec<Ev> = recs.iter().map(|r| (field(r, 0), field(r, 2), r[4], i64::from_le_bytes(r[8..].try_into().unwrap()))).collect();
    assert_eq!(want.ev, truth, "hdf5 raw chunks: the generic path differs from the stored records");
    let mut rd = Hdf5Reader::new(Cursor::new(&file)).unwrap();
    rd.decode_all(&mut AosBatch::new(|_: &[EventCD]| {})).unwrap();
    let polarity = recs.iter().filter(|r| !matches!(i16::from_le_bytes([r[4], r[5]]), 0 | 1)).count() as u64;
    assert_eq!((rd.counters.events, rd.counters.polarity_not_binary), (len, polarity), "hdf5 counters: {:?}", rd.counters);
}

/// Forwards to `inner` and records how the reader called it: per-event and per-word calls, the blocks it handed over,
/// the rows it asked to write in place and its capacity hints.
#[derive(Default)]
struct Calls<S> {
    inner: S,
    cd: u64,
    vector: u64,
    blocks: Vec<usize>,
    spares: Vec<usize>,
    hints: Vec<usize>,
}

impl<S: Sink> Sink for Calls<S> {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, m: u32) {
        self.vector += 1;
        self.inner.cd_vector(x0, y, p, t, m);
    }
    fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) {
        self.cd += 1;
        self.inner.cd(x, y, p, t);
    }
    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[i64]) {
        self.blocks.push(ts.len());
        self.inner.cd_columns(xs, ys, ps, ts);
    }
    fn reserve_events(&mut self, n: usize) {
        self.hints.push(n);
        self.inner.reserve_events(n);
    }
    fn cd_spare(&mut self, n: usize) -> Option<unievent_core::CdSpare<'_>> {
        self.spares.push(n);
        self.inner.cd_spare(n)
    }
    fn trigger(&mut self, t: i64, id: u8, value: bool) {
        self.inner.trigger(t, id, value);
    }
    fn others(&mut self, t: i64, subtype: u16, payload: u32) {
        self.inner.others(t, subtype, payload);
    }
    fn clock_epoch(&mut self, epoch: ClockEpoch, t: i64) {
        self.inner.clock_epoch(epoch, t);
    }
    fn flush(&mut self) {
        self.inner.flush();
    }
    fn coalesces_flushes(&self) -> bool {
        self.inner.coalesces_flushes()
    }
}

/// The HDF5 reader hands each chunk to its sink as one block of columns, never event by event, after
/// one capacity hint: the dataset length capped by what the stored chunks hold.
#[test]
fn today_s1_hdf5_hands_chunks_over_as_blocks() {
    let chunks: Vec<(u64, Vec<[u8; 16]>)> = (0..5u64).map(|k| (40 * k, (0..if k == 3 { 25 } else { 40 }).map(|i| cd(k as i64 * 100 + i, i as u16, k as u16, (i % 2) as i16)).collect())).collect();
    let mut rd = Hdf5Reader::new(Cursor::new(hdf5(145, 40, &chunks))).unwrap();
    let mut calls = Calls::<Plain>::default();
    rd.decode_all(&mut calls).unwrap();
    assert_eq!((calls.cd, calls.vector), (0, 0), "hdf5 delivered events one at a time");
    assert_eq!(calls.blocks, [40, 40, 40, 25], "hdf5 blocks");
    assert_eq!(calls.hints, [145], "hdf5 capacity hint");
    let (b, _) = Hdf5Reader::new(Cursor::new(hdf5(145, 40, &chunks))).unwrap().read_all().unwrap();
    assert_eq!(of_batch(&b).ev, calls.inner.0.ev, "hdf5 read_all differs from the blocks");
}

#[test]
fn today_s1_hdf5_parallel_hands_chunks_over_as_blocks() {
    let chunks: Vec<(u64, Vec<[u8; 16]>)> = (0..5u64).map(|k| (40 * k, (0..if k == 3 { 25 } else { 40 }).map(|i| cd(k as i64 * 100 + i, i as u16, k as u16, (i % 2) as i16)).collect())).collect();
    let mut serial = Calls::<Plain>::default();
    Hdf5Reader::new(Cursor::new(hdf5(145, 40, &chunks))).unwrap().decode_all(&mut serial).unwrap();
    let cpus = std::thread::available_parallelism().map_or(1, usize::from);
    for workers in [2, 4] {
        if workers > cpus {
            println!("NOT RUN: parallel hdf5 on {workers} workers needs {workers} usable CPUs; this run has {cpus}, so the reader would decode on fewer");
            continue;
        }
        let mut calls = Calls::<Plain>::default();
        Hdf5Reader::new(Cursor::new(hdf5(145, 40, &chunks))).unwrap().decode_all_parallel(&mut calls, workers).unwrap();
        assert_eq!((calls.cd, calls.vector), (0, 0), "parallel hdf5 on {workers} workers delivered events one at a time");
        assert_eq!(calls.blocks, [40, 40, 40, 25], "parallel hdf5 blocks on {workers} workers");
        assert_eq!(calls.inner.0.ev, serial.inner.0.ev, "parallel hdf5 events on {workers} workers differ from serial");
    }
}

/// The `.dat` reader writes each chunk's records straight into a column sink's rows (no call per
/// record) after one capacity hint, the file's whole records; a sink that lends no rows gets one `cd` per record.
#[test]
fn today_s1_dat_writes_records_in_place() {
    let recs: Vec<(u32, u16, u16, u8)> = (0..1000u32).map(|i| (10 + i, (i % 640) as u16, (i % 480) as u16, (i % 3 == 0) as u8)).collect();
    let path = std::env::temp_dir().join(format!("speed1_dat_{}.dat", std::process::id()));
    let mut bytes = dat(&recs);
    bytes.extend_from_slice(&[9, 9]);
    std::fs::write(&path, &bytes).unwrap();
    let mut b = EventBatch::new(Geometry::MAX_EVT);
    let mut lend = Calls { inner: SoaSink::new(&mut b), cd: 0, vector: 0, blocks: Vec::new(), spares: Vec::new(), hints: Vec::new() };
    DatReader::open(&path).unwrap().with_chunk_size(3200).decode_all(&mut lend).unwrap();
    let (cd, spares, hints) = (lend.cd, lend.spares.clone(), lend.hints.clone());
    drop(lend);
    std::fs::remove_file(&path).unwrap();
    assert_eq!(cd, 0, "dat delivered records one at a time to a sink that lends rows");
    assert_eq!(spares, [400, 400, 200], "dat rows asked per chunk");
    assert_eq!(hints, [1000], "dat capacity hint");
    let truth: Vec<Ev> = recs.iter().map(|&(t, x, y, p)| (x, y, p, t as i64)).collect();
    assert_eq!(of_batch(&b).ev, truth, "dat records written in place");
    let mut each = Calls::<Plain>::default();
    DatReader::new(Cursor::new(&bytes)).unwrap().with_chunk_size(3200).decode_all(&mut each).unwrap();
    assert_eq!((each.cd, each.inner.0.ev.len()), (1000, 1000), "dat into a sink that lends no rows");
}

/// AEDAT4 into a sink that lends rows: each packet's records written in place, one capacity hint per traversal (the
/// table's counts, each capped by what its packet's bytes hold), the serial and the parallel traversal alike (the
/// serial one asks no rows for an empty packet; the parallel one asks rows once for the packets the table counts,
/// after the first packet with events); into a sink that lends none, one `cd` each.
#[test]
fn today_s1_aedat4_writes_records_in_place() {
    let xml = info(&[(0, "events", "EVTS"), (1, "triggers", "TRIG")]);
    let (mut pkts, mut truth) = (Vec::new(), Vec::new());
    for (k, n) in [3usize, 40, 0, 17].into_iter().enumerate() {
        let (y, t0) = (k as i16, 100 * k as i64);
        let evs: Vec<[u8; 16]> = (0..n).map(|i| ev(t0 + i as i64, (i % 64) as i16, y, (i % 2) as u8)).collect();
        truth.extend((0..n).map(|i| ((i % 64) as u16, y as u16, (i % 2) as u8, t0 + i as i64)));
        pkts.push(Pkt { stream: 0, body: body(b"EVTS", &evs), elements: n as i64, ts_start: t0 });
    }
    pkts.push(Pkt { stream: 1, body: body(b"TRIG", &[trig(5)]), elements: 1, ts_start: 5 });
    // a table count past what its packet holds is capped by the packet's bytes
    let last = body(b"EVTS", &[ev(900, 1, 1, 1)]);
    pkts.push(Pkt { stream: 0, body: last.clone(), elements: 1 << 40, ts_start: 900 });
    truth.push((1, 1, 1, 900));
    let file = aedat4(&xml, &pkts, true);
    let hint = 3 + 40 + 17 + last.len() / 16;
    for workers in [1usize, 2] {
        let mut b = EventBatch::new(Geometry::MAX_EVT);
        let mut lend = Calls { inner: SoaSink::new(&mut b), cd: 0, vector: 0, blocks: Vec::new(), spares: Vec::new(), hints: Vec::new() };
        let mut rd = Aedat4Reader::new(Cursor::new(&file)).unwrap();
        let s = rd.event_stream(None).unwrap().clone();
        rd.decode_stream_parallel(&s, &mut lend, workers).unwrap();
        let (cd, spares, hints) = (lend.cd, lend.spares.clone(), lend.hints.clone());
        drop(lend);
        assert_eq!(cd, 0, "aedat4 delivered records one at a time to a sink that lends rows ({workers} workers)");
        let asked: &[usize] = if workers == 1 { &[3, 40, 17, 1] } else { &[3, 57, 1] };
        assert_eq!(spares, asked, "aedat4 rows asked per packet ({workers} workers)");
        assert_eq!(hints, [hint], "aedat4 capacity hint ({workers} workers)");
        assert_eq!(of_batch(&b).ev, truth, "aedat4 records written in place ({workers} workers)");
    }
    let mut each = Calls::<Plain>::default();
    Aedat4Reader::new(Cursor::new(&file)).unwrap().decode_all(None, &mut each).unwrap();
    assert_eq!((each.cd, each.inner.0.ev.len()), (truth.len() as u64, truth.len()), "aedat4 into a sink that lends no rows");
}

/// A RAW file opened from disk gives the sink one capacity hint, its payload words; a reader over bytes gives none.
#[test]
fn today_s1_raw_hints_its_capacity_once() {
    for (_, format, payload, truth) in evt_payloads(3000).into_iter().filter(|v| v.3.is_some()) {
        let (file, truth) = (raw_file(format, &payload), truth.unwrap());
        let path = std::env::temp_dir().join(format!("speed1_raw_{format:?}_{}.raw", std::process::id()));
        std::fs::write(&path, &file).unwrap();
        let mut b = EventBatch::new(Geometry::MAX_EVT);
        let mut s = Calls { inner: SoaSink::new(&mut b), cd: 0, vector: 0, blocks: Vec::new(), spares: Vec::new(), hints: Vec::new() };
        RawReader::open_with(&path, TimeBase::Absolute).unwrap().decode_all(&mut s).unwrap();
        let hints = s.hints.clone();
        drop(s);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(hints, [payload.len() / format.word_bytes()], "{format:?}: raw capacity hint");
        assert_eq!(of_batch(&b).ev, truth, "{format:?}: raw file read through the hint");
        let mut each = Calls::<Plain>::default();
        RawReader::new(Cursor::new(&file), TimeBase::Absolute).unwrap().decode_all(&mut each).unwrap();
        assert!(each.hints.is_empty(), "{format:?}: a reader over bytes hinted {:?}", each.hints);
    }
}

/// A long-lived `SoaSink` without a flush: rows written between marks keep their order and the marks their rows, and
/// the batch holds every row when the sink is dropped, whichever entry point came last.
#[test]
fn today_s1_soa_sink_commits_marks_and_drop() {
    for end in 294..300u16 {
        let mut b = EventBatch::new(Geometry::MAX_EVT);
        let mut want = Plain::default();
        {
            let mut s = SoaSink::new(&mut b);
            for k in 0..end {
                let (x, y, t) = (k % 600, k % 400, k as i64);
                match k % 6 {
                    0 => {
                        s.cd(x, y, 1, t);
                        want.cd(x, y, 1, t);
                    }
                    1 => {
                        s.cd_vector(32 * (k % 18), y, 0, t, 0x8001_0011);
                        want.cd_vector(32 * (k % 18), y, 0, t, 0x8001_0011);
                    }
                    2 => {
                        let n = (k % 9) as usize;
                        let (xs, ys, ps, ts) = (vec![x; n], vec![y + 1; n], vec![1u8; n], vec![t; n]);
                        s.cd_columns(&xs, &ys, &ps, &ts);
                        want.cd_columns(&xs, &ys, &ps, &ts);
                    }
                    3 => {
                        s.trigger(t, 2, k % 2 == 0);
                        want.trigger(t, 2, k % 2 == 0);
                    }
                    4 if k % 12 == 4 => s.reserve_events(k as usize * 7),
                    4 => {
                        let n = (k % 13) as usize;
                        let mut sp = s.cd_spare(n + 2).expect("SoaSink lends rows");
                        for i in 0..n as u16 {
                            sp.push(x + i, y, (i % 2) as u8, t + i as i64);
                            want.cd(x + i, y, (i % 2) as u8, t + i as i64);
                        }
                    }
                    _ => {
                        s.others(t, 0x14, k as u32);
                        want.others(t, 0x14, k as u32);
                    }
                }
            }
        }
        assert_eq!(of_batch(&b), want.0, "a SoaSink held across calls and dropped without a flush differs (calls 0..{end})");
    }
}

/// `AosBatch`'s three entry points driven directly, over caller buffers of 33 to 64 slots and the inline one: what
/// it delivers equals the generic path, in order, and never more than its buffer minus one at once.
#[test]
fn today_s1_aos_batch_entry_points_equal_generic_path() {
    struct Step {
        kind: u8,
        xs: Vec<u16>,
        ys: Vec<u16>,
        ps: Vec<u8>,
        ts: Vec<i64>,
        mask: u32,
    }
    let steps: Vec<Step> = (0..400u16)
        .map(|k| {
            let (x, y, t, n) = (32 * (k % 19), k % 480, 10 * k as i64, (k % 70) as usize);
            Step {
                kind: (k % 4) as u8,
                xs: (0..n as u16).map(|i| x + i % 32).collect(),
                ys: vec![y; n],
                ps: (0..n).map(|i| (i % 2) as u8).collect(),
                ts: (0..n as i64).map(|i| t + i).collect(),
                mask: [1u32, 0xF, 0x1F, 0xFFFF_FFFF, 0x8000_0001, 0x0F0F_0F0F][k as usize % 6],
            }
        })
        .collect();
    let play = |s: &mut dyn Sink| {
        for (k, st) in steps.iter().enumerate() {
            match st.kind {
                0 => s.cd(32 * (k as u16 % 19) + 1, 3, (k % 2) as u8, k as i64),
                1 => s.cd_vector(32 * (k as u16 % 19), 5, 1, k as i64, st.mask),
                2 => s.cd_columns(&st.xs, &st.ys, &st.ps, &st.ts),
                _ => {
                    // into lent record slots while the sink lends them, then one `cd` each
                    let mut i = 0;
                    while i < st.ts.len() {
                        let Some(sl) = s.cd_slots(st.ts.len() - i) else { break };
                        let k = sl.len();
                        for (j, slot) in sl.iter_mut().enumerate() {
                            put_cd(slot, st.xs[i + j], st.ys[i + j], st.ps[i + j], st.ts[i + j]);
                        }
                        s.cd_commit(k);
                        i += k;
                    }
                    for j in i..st.ts.len() {
                        s.cd(st.xs[j], st.ys[j], st.ps[j], st.ts[j]);
                    }
                }
            }
            if k % 37 == 0 {
                s.flush();
            }
        }
        s.flush();
    };
    let mut want = Plain::default();
    play(&mut want);
    for slots in [0usize, 33, 34, 35, 47, 64] {
        let mut got = Vec::new();
        let mut most = 0;
        let f = |e: &[EventCD]| {
            most = most.max(e.len());
            got.extend(of_aos(e));
        };
        if slots == 0 {
            play(&mut AosBatch::new(f));
        } else {
            play(&mut AosBatch::with_buffer(f, vec![EventCD::default(); slots]));
        }
        assert_eq!(got, want.0.ev, "AosBatch driven directly ({slots} slots, 0 = inline) differs from the generic path");
        assert!(slots == 0 || most < slots, "AosBatch ({slots} slots) delivered {most} events at once");
    }
}

/// EVT 3.0: an ADDR_X right after its ADDR_Y is decoded as any ADDR_X: delivered on a valid row (x beyond the width
/// delivered and counted), dropped and counted on a row beyond the height or after an EM row, over every split.
#[test]
fn today_s1_evt3_row_then_column() {
    // TIME_HIGH 1, TIME_LOW 5; row 3: x 7 (polarity 1, right after its row), x 700 (beyond 640, after another x); row
    // 600 (beyond 480): x 9; EM row: x 4; row 4, TIME_LOW 6: x 8; row 5: x 650 (beyond 640, right after its row)
    let words = [0x8001u16, 0x6005, 0x0003, 0x2807, 0x2000 | 700, 600, 0x2009, 0x1005, 0x2004, 0x0004, 0x6006, 0x2008, 0x0005, 0x2000 | 650];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let want: Vec<Ev> = vec![(7, 3, 1, 4101), (700, 3, 0, 4101), (8, 4, 0, 4102), (650, 5, 0, 4102)];
    for k in 0..=bytes.len() {
        let mut d = unievent_evt::Evt3Decoder::new(Geometry::new(640, 480)).with_time_base(TimeBase::Absolute);
        let mut s = Plain::default();
        d.decode(&bytes[..k], &mut s);
        d.decode(&bytes[k..], &mut s);
        d.finish(&mut s);
        let c = d.counters();
        assert_eq!(s.0.ev, want, "evt3 row then column, split at byte {k}: events");
        assert_eq!((c.x_beyond_width_events, c.out_of_range_events, c.unsupported_class_events), (2, 1, 1), "evt3 row then column, split at byte {k}: counters");
    }
}

fn refdir() -> PathBuf {
    PathBuf::from(std::env::var("EVENT_VISION_SDK_OPENEB_REF").unwrap_or_default())
}

/// Small files of every format from the reference set (`EVENT_VISION_SDK_OPENEB_REF`: RAW samples, DAT, AEDAT4 and HDF5
/// conversions, iniVation recordings and ECF synthetic files) through every sink; skipped, with a message, when absent.
#[test]
fn today_s1_real_files_sinks_equal_generic_path() {
    let d = refdir();
    let files = [
        "data/sparklers.raw",
        "data/200_jets_at_200hz.raw",
        "out_extra/dat/sparklers_cd.dat",
        "data_extra/aedat4/sparklers_NONE.aedat4",
        "data_extra/aedat4/sparklers_LZ4.aedat4",
        "data_extra/aedat4/sparklers_ZSTD.aedat4",
        "data_extra/aedat4/sample_data.aedat4",
        "data_extra/aedat4/test-minimal.aedat4",
        "data_extra/aedat4/sparklers_LZ4_unclosed.aedat4",
        "data_extra/hdf5/sparklers.hdf5",
        "data_extra/hdf5/200_jets_at_200hz.hdf5",
        "data_extra/hdf5_synth/random_100k.hdf5",
        "data_extra/hdf5_synth/rows_70k.hdf5",
        "data_extra/hdf5_synth/chunk_plus_1.hdf5",
    ];
    let mut ran = 0;
    for f in files {
        let p = d.join(f);
        let Ok(b) = std::fs::read(&p) else {
            eprintln!("SKIP: {} not present", p.display());
            continue;
        };
        let input = match p.extension().and_then(|e| e.to_str()) {
            Some("raw") => Input::Raw(b, 1 << 20, TimeBase::FirstTimeHigh),
            Some("dat") => Input::Dat(b, 1 << 20),
            Some("aedat4") => Input::Aedat(b),
            _ => Input::Hdf5(b),
        };
        let want = every_sink(f, &input);
        assert!(!want.ev.is_empty(), "{f}: no events");
        let reference = if f.contains("sparklers") && !f.contains("unclosed") { Some("out/sparklers.evcd") } else if f.contains("200_jets") { Some("out/200_jets_at_200hz.evcd") } else { None };
        if let Some(Ok(r)) = reference.map(|r| std::fs::read(d.join(r))) {
            let field = |e: &[u8], a: usize| u16::from_le_bytes([e[a], e[a + 1]]);
            let truth: Vec<Ev> = r.chunks_exact(16).map(|e| (field(e, 0), field(e, 2), e[4], i64::from_le_bytes(e[8..].try_into().unwrap()))).collect();
            assert!(want.ev == truth, "{f}: the generic path differs from OpenEB's decode ({} against {} events)", want.ev.len(), truth.len());
        }
        ran += 1;
    }
    eprintln!("{ran} of {} reference files checked", files.len());
}

/// A sink that records the record slots asked of it and the events committed into them, forwarding all to `inner`.
struct Slots<S> {
    inner: S,
    cd: u64,
    asked: u64,
    committed: u64,
}

impl<S: Sink> Sink for Slots<S> {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, m: u32) {
        self.inner.cd_vector(x0, y, p, t, m);
    }
    fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) {
        self.cd += 1;
        self.inner.cd(x, y, p, t);
    }
    fn cd_slots(&mut self, n: usize) -> Option<&mut [EventCD]> {
        self.asked += 1;
        self.inner.cd_slots(n)
    }
    fn cd_commit(&mut self, k: usize) {
        self.committed += k as u64;
        self.inner.cd_commit(k);
    }
    fn trigger(&mut self, t: i64, id: u8, value: bool) {
        self.inner.trigger(t, id, value);
    }
    fn others(&mut self, t: i64, subtype: u16, payload: u32) {
        self.inner.others(t, subtype, payload);
    }
    fn clock_epoch(&mut self, epoch: ClockEpoch, t: i64) {
        self.inner.clock_epoch(epoch, t);
    }
    fn flush(&mut self) {
        self.inner.flush();
    }
    fn coalesces_flushes(&self) -> bool {
        self.inner.coalesces_flushes()
    }
}

/// DAT into an AoS sink converts each chunk's records straight into the sink's record slots, a
/// buffer at a time, never one `cd` each; the events equal the records.
#[test]
fn today_s1_dat_fills_record_slots() {
    let recs: Vec<(u32, u16, u16, u8)> = (0..1000u32).map(|i| (10 + i, (i % 640) as u16, (i % 480) as u16, (i % 3 == 0) as u8)).collect();
    let file = dat(&recs);
    let truth: Vec<Ev> = recs.iter().map(|&(t, x, y, p)| (x, y, p, t as i64)).collect();
    for slots in [33usize, 64, 2080] {
        let mut got = Vec::new();
        let batch = AosBatch::with_buffer(|e: &[EventCD]| got.extend(of_aos(e)), vec![EventCD::default(); slots]);
        let mut s = Slots { inner: batch, cd: 0, asked: 0, committed: 0 };
        DatReader::new(Cursor::new(&file)).unwrap().with_chunk_size(3200).decode_all(&mut s).unwrap();
        s.flush();
        let (cd, committed) = (s.cd, s.committed);
        drop(s);
        assert_eq!((cd, committed), (0, 1000), "dat delivered records one at a time to a sink that lends slots ({slots} slots)");
        assert_eq!(got, truth, "dat records written into slots ({slots} slots)");
    }
}

/// AEDAT4 into an AoS sink converts each packet's records straight into the sink's record slots, a
/// buffer at a time, never one `cd` each, and into a column sink's rows; records with a negative coordinate take no
/// slot or row; the events equal the packets' kept records and the counts equal theirs, for packets with no anomaly,
/// with only a negative x, only a negative y, only out-of-geometry records, only x or only y on the geometry's edge,
/// and only non-binary polarities.
#[test]
fn today_s1_aedat4_fills_record_slots() {
    let xml = info(&[(0, "events", "EVTS"), (1, "triggers", "TRIG")]);
    let (mut pkts, mut truth, mut counts) = (Vec::new(), Vec::new(), (0u64, 0u64, 0u64));
    for (k, n) in [3usize, 90, 0, 41, 50, 60, 20, 20].into_iter().enumerate() {
        let t0 = 100 * k as i64;
        let mut evs = Vec::new();
        for i in 0..n {
            let (mut x, mut y, mut p) = ((i % 64) as i16, (k + i) as i16 % 48, (i % 2) as u8);
            match (k, i % 7) {
                (1, 3) => (x, y) = (-1, 2),
                (3, 3) => (x, y) = (4, -2),
                (4, 2) => (x, y) = (64 + i as i16, 3),
                (4, 5) => y = 48,
                (5, 1) => p = 2 + (i % 3) as u8,
                (6, 4) => x = 64,
                (7, 4) => y = 48,
                _ => {}
            }
            if x < 0 || y < 0 {
                counts.0 += 1;
            } else {
                truth.push((x as u16, y as u16, (p != 0) as u8, t0 + i as i64));
                counts.1 += (x >= 64 || y >= 48) as u64;
                counts.2 += (p > 1) as u64;
            }
            evs.push(ev(t0 + i as i64, x, y, p));
        }
        pkts.push(Pkt { stream: 0, body: body(b"EVTS", &evs), elements: n as i64, ts_start: t0 });
    }
    pkts.push(Pkt { stream: 1, body: body(b"TRIG", &[trig(5)]), elements: 1, ts_start: 5 });
    let file = aedat4(&xml, &pkts, true);
    for slots in [33usize, 64, 2080] {
        let mut got = Vec::new();
        let batch = AosBatch::with_buffer(|e: &[EventCD]| got.extend(of_aos(e)), vec![EventCD::default(); slots]);
        let mut s = Slots { inner: batch, cd: 0, asked: 0, committed: 0 };
        let mut rd = Aedat4Reader::new(Cursor::new(&file)).unwrap();
        rd.decode_all(None, &mut s).unwrap();
        s.flush();
        let (cd, committed) = (s.cd, s.committed);
        drop(s);
        assert_eq!((cd, committed), (0, truth.len() as u64), "aedat4 delivered records one at a time to a sink that lends slots ({slots} slots)");
        assert_eq!(got, truth, "aedat4 records written into slots ({slots} slots)");
        let c = rd.counters;
        assert_eq!((c.dropped_negative_coord, c.out_of_geometry, c.polarity_not_binary), counts, "aedat4 counts through slots ({slots} slots): {c:?}");
    }
    let mut b = EventBatch::new(Geometry::MAX_EVT);
    let mut rd = Aedat4Reader::new(Cursor::new(&file)).unwrap();
    rd.decode_all(None, &mut SoaSink::new(&mut b)).unwrap();
    assert_eq!(of_batch(&b).ev, truth, "aedat4 records written into rows");
    let c = rd.counters;
    assert_eq!((c.dropped_negative_coord, c.out_of_geometry, c.polarity_not_binary), counts, "aedat4 counts through rows: {c:?}");
}

/// Counts the flushes it is given; forwards every call, lent rows included, to `inner`.
struct Flushes<S>(S, usize);

impl<S: Sink> Sink for Flushes<S> {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, m: u32) {
        self.0.cd_vector(x0, y, p, t, m);
    }
    fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) {
        self.0.cd(x, y, p, t);
    }
    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[i64]) {
        self.0.cd_columns(xs, ys, ps, ts);
    }
    fn reserve_events(&mut self, n: usize) {
        self.0.reserve_events(n);
    }
    fn cd_spare(&mut self, n: usize) -> Option<unievent_core::CdSpare<'_>> {
        self.0.cd_spare(n)
    }
    fn cd_slots(&mut self, n: usize) -> Option<&mut [EventCD]> {
        self.0.cd_slots(n)
    }
    fn cd_commit(&mut self, k: usize) {
        self.0.cd_commit(k);
    }
    fn trigger(&mut self, t: i64, id: u8, value: bool) {
        self.0.trigger(t, id, value);
    }
    fn others(&mut self, t: i64, subtype: u16, payload: u32) {
        self.0.others(t, subtype, payload);
    }
    fn clock_epoch(&mut self, epoch: ClockEpoch, t: i64) {
        self.0.clock_epoch(epoch, t);
    }
    fn flush(&mut self) {
        self.1 += 1;
        self.0.flush();
    }
    fn coalesces_flushes(&self) -> bool {
        self.0.coalesces_flushes()
    }
}

/// One AEDAT4 decode on `workers` threads (0: the reader's own choice, `decode_all`) into a column sink, an AoS sink
/// and the generic sink: their events and marks, the ledger, the counters and the flushes (checked equal across the
/// three).
fn aedat4_on(file: &[u8], workers: usize) -> (Out, Vec<Ev>, Out, String, String, usize) {
    let acq = AcquisitionId::durable(ACQ).unwrap();
    let decode = |mut sink: &mut dyn Sink| -> (String, String) {
        let mut rd = Aedat4Reader::new(Cursor::new(file)).unwrap().with_acquisition(acq).unwrap();
        if workers == 0 {
            rd.decode_all(None, &mut sink).unwrap();
        } else {
            let s = rd.event_stream(None).unwrap().clone();
            rd.decode_stream_parallel(&s, &mut sink, workers).unwrap();
        }
        (rd.ledger().to_json(), format!("{:?}", rd.counters))
    };
    let mut b = EventBatch::new(Geometry::MAX_EVT);
    let mut cols = Flushes(SoaSink::new(&mut b), 0);
    let want = decode(&mut cols);
    let flushes = cols.1;
    drop(cols);
    let mut aos = Vec::new();
    let got_aos = decode(&mut AosBatch::new(|e: &[EventCD]| aos.extend(of_aos(e))));
    let mut plain = Flushes(Plain::default(), 0);
    let got_plain = decode(&mut plain);
    assert!(got_aos == want && got_plain == want && plain.1 == flushes, "aedat4 on {workers} workers: the sinks' ledgers, counters or flushes differ");
    (of_batch(&b), aos, plain.0 .0, want.0, want.1, flushes)
}

/// AEDAT4 decoded on 2, 3, 4 and 16 threads equals the calling thread alone, into a sink that lends
/// rows (written by the workers), one that lends record slots and one that takes events one at a time: the same events
/// in order, marks, counters and ledger. Packets: clean ones of many sizes, empty ones, a false and a negative table
/// count, a count past what the packet holds, negative coordinates, non-binary polarity, pixels outside the geometry,
/// a corrupt packet, an untimed entry and trigger packets, first and later; then reference AEDAT4 files when present, also through
/// the reader's own choice of threads.
#[test]
fn today_s1_aedat4_parallel_equals_serial() {
    let xml = info(&[(0, "events", "EVTS"), (1, "triggers", "TRIG")]);
    let mut r = Rng(0x5A11);
    let mut pkts = vec![Pkt { stream: 1, body: body(b"TRIG", &[trig(1), trig(2)]), elements: 2, ts_start: 1 }];
    let mut t = 10i64;
    for k in 0..90 {
        let n = [0usize, 1, 7, 33, 200, 2049, 64, 5][k % 8] + r.below(40) as usize * (k % 3);
        let evs: Vec<[u8; 16]> = (0..n)
            .map(|i| {
                t += r.below(3) as i64;
                let (mut x, mut y, mut p) = (r.below(64) as i16, r.below(48) as i16, r.below(2) as u8);
                match (k, i % 50) {
                    (20, 3) => x = -1,
                    (21, 4) => y = -5,
                    (30, 1) => p = 2,
                    (40, 2) => x = 64,
                    (41, 7) => y = 48,
                    _ => {}
                }
                ev(t, x, y, p)
            })
            .collect();
        let mut b = body(b"EVTS", &evs);
        let elements = match k {
            11 => n as i64 + 1,
            12 => -1,
            13 => 1 << 40,
            _ => n as i64,
        };
        if k == 50 {
            b[4..8].copy_from_slice(b"XXXX");
        }
        pkts.push(Pkt { stream: 0, body: b, elements, ts_start: if k == 60 { -1 } else { t } });
        if k % 25 == 7 {
            pkts.push(Pkt { stream: 1, body: body(b"TRIG", &[trig(t)]), elements: 1, ts_start: t });
        }
    }
    let mut files = vec![("synthetic".to_string(), aedat4(&xml, &pkts, true))];
    let d = refdir();
    for f in ["sparklers_NONE", "sparklers_LZ4", "sparklers_ZSTD", "sample_data", "test-minimal", "sparklers_LZ4_unclosed"] {
        match std::fs::read(d.join(format!("data_extra/aedat4/{f}.aedat4"))) {
            Ok(b) => files.push((f.to_string(), b)),
            Err(_) => eprintln!("SKIP: {f}.aedat4 not present"),
        }
    }
    for (name, file) in &files {
        let (cols, aos, plain, ledger, counters, flushes) = aedat4_on(file, 1);
        assert!(!cols.ev.is_empty() && cols.ev == plain.ev && cols.marks == plain.marks && aos == plain.ev, "{name}: the sinks differ on one thread");
        for workers in [2usize, 3, 4, 16, 0] {
            let got = aedat4_on(file, workers);
            assert!(got.0 == cols, "{name}, {workers} workers: column sink differs from one thread ({} against {} events)", got.0.ev.len(), cols.ev.len());
            assert!(got.1 == aos, "{name}, {workers} workers: AoS sink differs from one thread");
            assert!(got.2 == plain, "{name}, {workers} workers: generic sink differs from one thread");
            assert_eq!((&got.3, &got.4), (&ledger, &counters), "{name}, {workers} workers: ledger or counters differ from one thread");
            assert_eq!(got.5, flushes, "{name}, {workers} workers: flushes differ from one thread");
        }
    }
}

/// What one AEDAT4 table entry holds for the window test.
#[derive(Clone)]
enum Held {
    Events(Vec<Ev>),
    /// An event packet that cannot be read, with its table count.
    Bad(u64),
    Trigger,
    Other,
}

/// Packets for the window test, with what each holds.
struct Lay {
    pkts: Vec<Pkt>,
    held: Vec<Held>,
    t: i64,
    r: Rng,
}

impl Lay {
    fn event(&mut self, n: usize) -> usize {
        let (mut evs, mut truth) = (Vec::new(), Vec::new());
        for _ in 0..n {
            self.t += self.r.below(3) as i64;
            let (x, y, p) = (self.r.below(64) as u16, self.r.below(48) as u16, self.r.below(2) as u8);
            evs.push(ev(self.t, x as i16, y as i16, p));
            truth.push((x, y, p, self.t));
        }
        self.pkts.push(Pkt { stream: 0, body: body(b"EVTS", &evs), elements: n as i64, ts_start: self.t });
        self.held.push(Held::Events(truth));
        self.pkts.len() - 1
    }
    fn other(&mut self, size: usize) {
        self.pkts.push(Pkt { stream: 2, body: vec![0xAB; size], elements: 1, ts_start: self.t });
        self.held.push(Held::Other);
    }
    fn trigger(&mut self) {
        self.pkts.push(Pkt { stream: 1, body: body(b"TRIG", &[trig(self.t)]), elements: 1, ts_start: self.t });
        self.held.push(Held::Trigger);
    }
}

/// A disk over `b`: counts its reads and seeks, and fails every read that touches `bad`.
struct Disk<'a> {
    b: &'a [u8],
    pos: u64,
    reads: std::rc::Rc<std::cell::Cell<(usize, usize)>>,
    bad: std::ops::Range<u64>,
}

impl std::io::Read for Disk<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.reads.set((self.reads.get().0 + 1, self.reads.get().1));
        let start = self.pos.min(self.b.len() as u64) as usize;
        let n = buf.len().min(self.b.len() - start);
        if (start as u64) < self.bad.end && (start + n) as u64 > self.bad.start {
            return Err(std::io::Error::other("unreadable sector"));
        }
        buf[..n].copy_from_slice(&self.b[start..start + n]);
        self.pos += n as u64;
        Ok(n)
    }
}

impl std::io::Seek for Disk<'_> {
    fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
        self.reads.set((self.reads.get().0, self.reads.get().1 + 1));
        self.pos = match to {
            std::io::SeekFrom::Start(o) => o,
            std::io::SeekFrom::End(o) => (self.b.len() as i64 + o) as u64,
            std::io::SeekFrom::Current(o) => (self.pos as i64 + o) as u64,
        };
        Ok(self.pos)
    }
}

/// The events and counters `decode_all` gives over `r`.
fn aedat4_read<R: std::io::Read + std::io::Seek>(r: R) -> (Vec<Ev>, unievent_aedat::AedatCounters) {
    let mut rd = Aedat4Reader::new(r).unwrap();
    let mut b = EventBatch::new(Geometry::MAX_EVT);
    rd.decode_all(None, &mut SoaSink::new(&mut b)).unwrap();
    (of_batch(&b).ev, rd.counters)
}

/// The AEDAT4 reader's read windows return every packet's bytes whatever the layout: packets of other
/// streams between the ones read (gaps of 8 KiB, the most one read spans, and one byte more), more than 256 entries
/// between two, packets larger than a window and ones that would end past it, empty, zero-size and corrupt packets,
/// trigger packets among them, a table out of file order with an entry listed twice; through `decode_packet` as
/// through `decode_all`; a disk that fails inside one packet loses that packet alone; a file without a table is
/// scanned through the same windows. Thousands of small packets take a few dozen reads, not one each.
/// Falsifies: "reading AEDAT4 packets in shared windows changes no event, counter or ledger entry".
#[test]
fn today_s1_aedat4_read_windows_return_every_packet() {
    let xml = info(&[(0, "events", "EVTS"), (1, "triggers", "TRIG"), (2, "imu", "IMUS")]);
    let mut l = Lay { pkts: Vec::new(), held: Vec::new(), t: 100, r: Rng(0x6A6A) };
    for _ in 0..3 {
        l.event(10);
        l.other(100);
        l.event(3);
        l.trigger();
        l.event(20);
    }
    // between two event bodies: the other packet's body and two 8-byte packet headers
    l.event(5);
    l.other(8192 - 16);
    l.event(6);
    l.event(5);
    l.other(8192 - 15);
    l.event(6);
    l.event(4200);
    l.event(2000);
    l.event(2500);
    for _ in 0..300 {
        l.other(10);
    }
    l.event(2);
    l.event(0);
    let k = l.event(30);
    l.pkts[k].body[4..8].copy_from_slice(b"XXXX");
    l.held[k] = Held::Bad(30);
    l.pkts.push(Pkt { stream: 0, body: Vec::new(), elements: 0, ts_start: l.t });
    l.held.push(Held::Bad(0));
    let mut small = Vec::new();
    for _ in 0..2000 {
        small.push(l.event(5));
        l.other(50);
    }
    l.trigger();
    l.event(7);
    let n = l.pkts.len();
    let mut order: Vec<usize> = (0..n).collect();
    order[3..7].reverse();
    order.insert(12, 2);
    // without a table a lost packet's count is unknown
    let truth = |order: &[usize], lost: Option<usize>, table: bool| {
        let (mut ev, mut packets, mut bad, mut lost_events, mut triggers) = (Vec::new(), 0u64, 0u64, 0u64, 0u64);
        for &k in order {
            match (&l.held[k], lost == Some(k)) {
                (Held::Events(e), false) => {
                    ev.extend_from_slice(e);
                    packets += 1;
                }
                (Held::Events(e), true) => (packets, bad, lost_events) = (packets + 1, bad + 1, lost_events + table as u64 * e.len() as u64),
                (Held::Bad(e), _) => (packets, bad, lost_events) = (packets + 1, bad + 1, lost_events + table as u64 * e),
                (Held::Trigger, _) => triggers += 1,
                (Held::Other, _) => {}
            }
        }
        (ev, (packets, bad, lost_events, triggers))
    };
    let counts = |c: unievent_aedat::AedatCounters| (c.packets, c.bad_packets, c.lost_events, c.trigger_events);
    let file = aedat4_ordered(&xml, &l.pkts, &order);
    let (want, want_counts) = truth(&order, None, true);
    let (got, c) = aedat4_read(Cursor::new(&file));
    assert!(got == want, "aedat4 windows: {} events read, {} in the packets", got.len(), want.len());
    assert_eq!(counts(c), want_counts, "aedat4 windows: counters {c:?}");
    // the per-packet path
    let mut rd = Aedat4Reader::new(Cursor::new(&file)).unwrap();
    let s = rd.event_stream(None).unwrap().clone();
    let mut b = EventBatch::new(Geometry::MAX_EVT);
    for i in 0..rd.packets.len() {
        rd.decode_packet(i, &s, &mut SoaSink::new(&mut b)).unwrap();
    }
    assert!(of_batch(&b).ev == want && counts(rd.counters) == want_counts, "aedat4 windows: decode_packet differs from the packets");
    // reads: a few dozen for the whole file
    let io = std::rc::Rc::new(std::cell::Cell::new((0, 0)));
    let (got, _) = aedat4_read(Disk { b: &file, pos: 0, reads: io.clone(), bad: 0..0 });
    assert!(got == want, "aedat4 windows: a disk read differs");
    let (reads, seeks) = io.get();
    assert!(reads < 200, "aedat4 windows: {reads} reads, {seeks} seeks for {n} packets: reads do not take the packets after them along");
    // a disk that cannot read one byte of a small packet in the middle of its window
    let j = small[1000];
    let rd = Aedat4Reader::new(Cursor::new(&file)).unwrap();
    let at = rd.packets.iter().find(|p| p.size as usize == l.pkts[j].body.len() && file[p.offset as usize..].starts_with(&l.pkts[j].body)).unwrap().offset;
    let (want, want_counts) = truth(&order, Some(j), true);
    let (got, c) = aedat4_read(Disk { b: &file, pos: 0, reads: io.clone(), bad: at + 40..at + 41 });
    assert!(got == want && counts(c) == want_counts, "aedat4 windows: an unreadable byte lost more than its packet ({} events, counters {c:?})", got.len());
    // no table: the scan, in file order
    let file = aedat4(&xml, &l.pkts, false);
    let (want, want_counts) = truth(&(0..n).collect::<Vec<_>>(), None, false);
    let (got, c) = aedat4_read(Cursor::new(&file));
    assert!(got == want && counts(c) == want_counts, "aedat4 windows: the scanned file differs ({} events, counters {c:?})", got.len());
}

/// Stream names, types and sources are read with the XML entities replaced, and values without one as
/// they stand. Falsifies: "the XML scan without allocations reads another stream table".
#[test]
fn today_s1_aedat4_info_names_unescape() {
    let xml = info(&[(0, "ev&amp;ents &lt;1&gt;", "EVTS"), (1, "&quot;trig&apos;", "TRIG"), (2, "imu", "IMUS")]);
    let file = aedat4(&xml, &[Pkt { stream: 0, body: body(b"EVTS", &[ev(5, 1, 2, 1)]), elements: 1, ts_start: 5 }], true);
    let rd = Aedat4Reader::new(Cursor::new(&file)).unwrap();
    let got: Vec<(i32, &str, &str, &str)> = rd.streams.iter().map(|s| (s.id, s.name.as_str(), s.type_id.as_str(), s.source.as_str())).collect();
    assert_eq!(got, [(0, "ev&ents <1>", "EVTS", "reader_accounting"), (1, "\"trig'", "TRIG", "reader_accounting"), (2, "imu", "IMUS", "reader_accounting")], "aedat4 stream table read wrong");
}

/// Measured small NONE work stays on the caller. Unusable table counts retain the byte-grain
/// fallback, at most one worker per stored MiB and available core. Explicit counts stand above their size gate;
/// fewer than 16 packets use the caller. Falsifies: "the default ignores work estimates or byte-grain fallback".
#[test]
fn today_s1_aedat4_auto_workers_follow_stream_size() {
    let xml = info(&[(0, "events", "EVTS")]);
    let pkts: Vec<Pkt> = (0..30).map(|k| Pkt { stream: 0, body: body(b"EVTS", &vec![ev(k, 1, 1, 1); 5000]), elements: 5000, ts_start: k }).collect();
    let file = aedat4(&xml, &pkts, true);
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let unknown: Vec<Pkt> = pkts.iter().map(|p| Pkt { stream: p.stream, body: p.body.clone(), elements: -1, ts_start: p.ts_start }).collect();
    let fallback = aedat4(&xml, &unknown, true);
    let rd = Aedat4Reader::new(Cursor::new(&fallback)).unwrap();
    let s = rd.event_stream(None).unwrap().clone();
    assert_eq!(rd.workers_for(&s), cores.min(2), "aedat4: the reader's own thread count for a 2 MiB stream");
    let rd = Aedat4Reader::new(Cursor::new(&file)).unwrap();
    assert_eq!(rd.workers_for(&s), 1, "aedat4: measured NONE work stays on the caller");
    let rd = rd.with_workers(8);
    assert_eq!(rd.workers_for(&s), 8, "aedat4: a thread count set with with_workers is not kept");
    let small = aedat4(&xml, &pkts[..10], true);
    let rd = Aedat4Reader::new(Cursor::new(&small)).unwrap().with_workers(8);
    assert_eq!(rd.workers_for(&s), 1, "aedat4: a stream of 10 packets is decoded on more than one thread");
}

/// A small deterministic generator (splitmix64) for the ECF cases.
struct Mix(u64);
impl Mix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    /// A run length: mostly short (the 8-slot fills), then the escapes' edges (15, 31, 127) and long runs.
    fn run(&mut self) -> usize {
        match self.below(10) {
            0..=5 => 1 + self.below(8) as usize,
            6 | 7 => 9 + self.below(30) as usize,
            8 => [7, 8, 9, 14, 15, 16, 30, 31, 32, 126, 127, 128][self.below(12) as usize],
            _ => 129 + self.below(3000) as usize,
        }
    }
}

/// `n` events whose columns run as an ECF chunk's streams do: x in masked groups (a pixel and up to five to its
/// right), and runs of time (small steps, escaped steps up to 2^39), of rows and of polarity.
fn ecf_events(g: &mut Mix, n: usize) -> Vec<Ev> {
    let mut xs = Vec::with_capacity(n + 6);
    while xs.len() < n {
        let (x, m) = (g.below(2048 - 6) as u16, g.below(32));
        xs.push(x);
        xs.extend((1..=5u16).filter(|o| m & (1 << (5 - o)) != 0).map(|o| x + o));
    }
    fn column(g: &mut Mix, n: usize, next: &mut dyn FnMut(&mut Mix) -> i64) -> Vec<i64> {
        let mut v = Vec::with_capacity(n + 3200);
        while v.len() < n {
            let (val, k) = (next(g), g.run());
            v.extend(std::iter::repeat(val).take(k));
        }
        v.truncate(n);
        v
    }
    let (start, mut t) = (-(1i64 << 39), 0i64);
    let ts = column(g, n, &mut |g| {
        t += match g.below(8) {
            0..=3 => 1 + g.below(14) as i64,
            4 | 5 => 15 + g.below(300) as i64,
            6 => 0,
            _ => 1 << (16 + g.below(24)),
        };
        start + t
    });
    let ys = column(g, n, &mut |g| g.below(2048) as i64);
    let ps = column(g, n, &mut |g| g.below(2) as i64);
    (0..n).map(|i| (xs[i], ys[i] as u16, ps[i] as u8, ts[i])).collect()
}

/// One chunk through the ECF decoder as the reader uses it (into scratch columns, then out as events).
fn ecf_now(s: &mut unievent_hdf5::ecf::Scratch, chunk: &[u8]) -> Result<Vec<Ev>, &'static str> {
    s.decode(chunk).map_err(|e| e.0)?;
    let mut v = Vec::new();
    s.append_aos(&mut v);
    Ok(v.iter().map(|e| (e.x, e.y, e.p as u8, e.t)).collect())
}

/// A copy of `chunk` damaged by one to three edits: a byte overwritten, the chunk cut, a byte inserted, or the
/// header's event count changed.
fn ecf_damage(g: &mut Mix, chunk: &[u8]) -> Vec<u8> {
    let mut c = chunk.to_vec();
    for _ in 0..1 + g.below(3) {
        match g.below(4) {
            0 if !c.is_empty() => {
                let at = g.below(c.len() as u64) as usize;
                c[at] = g.next() as u8;
            }
            1 => c.truncate(g.below(c.len() as u64 + 1) as usize),
            2 => {
                let at = g.below(c.len() as u64 + 1) as usize;
                c.insert(at, g.next() as u8);
            }
            _ if c.len() >= 4 => {
                let h = u32::from_le_bytes(c[..4].try_into().unwrap());
                let n = match g.below(3) {
                    0 => (h >> 2).wrapping_add(1 + g.below(9) as u32),
                    1 => (h >> 2).saturating_sub(1 + g.below(9) as u32),
                    _ => g.below(70_000) as u32,
                };
                c[..4].copy_from_slice(&(n << 2 | h & 3).to_le_bytes());
            }
            _ => {}
        }
    }
    c
}

/// The ECF decoder, rewritten for speed (one bounds check per packed stream, fixed fills for short
/// runs, the x masks through a table), decodes every chunk as the reference codec (`speed1_ecf`) does:
/// chunks encoded from known events in all three layouts (counts at every remainder mod 4, runs at
/// the escapes' edges, steps past the escape, the largest chunk), reference chunks when `EVENT_VISION_SDK_OPENEB_REF` is present,
/// and damaged copies of both, which must give the same events or the same error.
#[test]
fn today_s1_ecf_decoder_equals_reference_codec() {
    use speed1_ecf::{encode, model_decode, Layout};
    let mut g = Mix(0x5EED_ECF1);
    let mut s = unievent_hdf5::ecf::Scratch::default();
    let model = |c: &[u8]| model_decode(c).map_err(|e| e.0);
    let layouts = [Layout::YsXsPsPacked, Layout::XsPsPacked, Layout::Masked];
    let mut chunks = Vec::new();
    for n in [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 128, 129, 130, 1000, 4097, 65_535] {
        // new events for each layout: what the scratch columns hold from the chunk before is never the answer
        for layout in layouts {
            let ev = ecf_events(&mut g, n);
            let c = encode(&ev, layout);
            assert_eq!(model(&c).as_deref(), Ok(&ev[..]), "{n} events, {layout:?}: the encoder or the model is wrong");
            assert_eq!(ecf_now(&mut s, &c).as_deref(), Ok(&ev[..]), "{n} events, {layout:?}: decoded events");
            if n <= 1000 {
                chunks.push(c);
            }
        }
    }
    // runs and steps at their edges, the step changing with each run
    let mut edge: Vec<Ev> = Vec::new();
    for (i, run) in [1usize, 7, 8, 9, 14, 15, 16, 30, 31, 32, 126, 127, 128, 300].into_iter().enumerate() {
        let step = [0i64, 1, 14, 15, 16, 255, 256, 1 << 20, 1 << 39][i % 9];
        let t = edge.last().map_or(-5, |l| l.3) + step;
        edge.extend((0..run).map(|e| ((i * 6 + e % 6) as u16, (2047 - i) as u16, (i % 2) as u8, t)));
    }
    for layout in layouts {
        let c = encode(&edge, layout);
        assert_eq!(model(&c).as_deref(), Ok(&edge[..]), "run edges, {layout:?}: the encoder or the model is wrong");
        assert_eq!(ecf_now(&mut s, &c).as_deref(), Ok(&edge[..]), "run edges, {layout:?}: decoded events");
        chunks.push(c);
    }
    let lab_files = [
        "data_extra/hdf5/sparklers.hdf5",
        "data_extra/hdf5/200_jets_at_200hz.hdf5",
        "data_extra/hdf5_synth/random_100k.hdf5",
        "data_extra/hdf5_synth/rows_70k.hdf5",
        "data_extra/hdf5_synth/gaps_50k.hdf5",
        "data_extra/hdf5_synth/same_40k.hdf5",
        "data_extra/hdf5_synth/chunk_plus_1.hdf5",
        "data_extra/hdf5_synth/exact_chunk.hdf5",
    ];
    let mut lab = 0;
    for f in lab_files {
        let Ok(mut rd) = Hdf5Reader::open(refdir().join(f)) else {
            eprintln!("SKIP: {f} not present");
            continue;
        };
        let mut i = 0;
        while let Ok(c) = rd.raw_chunk(i) {
            let want = model(&c);
            assert!(want.is_ok(), "{f} chunk {i}: the model refuses a lab chunk: {want:?}");
            assert_eq!(ecf_now(&mut s, &c), want, "{f} chunk {i}: decoded events");
            if i % 8 == 0 {
                chunks.push(c);
            }
            i += 1;
        }
        lab += i;
    }
    eprintln!("{lab} lab chunks checked");
    let (rounds, mut errors) = (6000, 0);
    for round in 0..rounds {
        let c = ecf_damage(&mut g, &chunks[round % chunks.len()]);
        let want = model(&c);
        assert_eq!(ecf_now(&mut s, &c), want, "damaged copy {round} of chunk {}: events or error", round % chunks.len());
        errors += want.is_err() as usize;
    }
    assert!(errors > rounds / 10 && errors < rounds, "the damage is too weak or too strong: {errors} errors in {rounds}");
}

/// A column sink that keeps its events in a batch and lends at most `room` rows a loan (`None`: all it is asked); it
/// records the events it holds at every flush, and coalesces flushes when `coalesce` says so.
struct Lender {
    b: EventBatch,
    room: Option<usize>,
    flushes: Vec<usize>,
    coalesce: bool,
}

impl Lender {
    fn new(room: Option<usize>) -> Self {
        Lender { b: EventBatch::new(Geometry::MAX_EVT), room, flushes: Vec::new(), coalesce: false }
    }
}

impl Sink for Lender {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, m: u32) {
        SoaSink::new(&mut self.b).cd_vector(x0, y, p, t, m);
    }
    fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) {
        self.b.push(x, y, p, t);
    }
    fn cd_spare(&mut self, n: usize) -> Option<unievent_core::CdSpare<'_>> {
        let k = self.room.map_or(n, |r| r.min(n));
        let (x, y, p, t) = self.b.spare_rows(k);
        // SAFETY: spare_rows reserved k rows behind each address, and nothing else writes the batch while the spare
        // holds this sink borrowed.
        Some(unsafe { unievent_core::CdSpare::new(x, y, p, t, k, self) })
    }
    fn trigger(&mut self, t: i64, id: u8, value: bool) {
        SoaSink::new(&mut self.b).trigger(t, id, value);
    }
    fn others(&mut self, t: i64, subtype: u16, payload: u32) {
        SoaSink::new(&mut self.b).others(t, subtype, payload);
    }
    fn clock_epoch(&mut self, epoch: ClockEpoch, t: i64) {
        SoaSink::new(&mut self.b).clock_epoch(epoch, t);
    }
    fn flush(&mut self) {
        self.flushes.push(self.b.len());
    }
    fn coalesces_flushes(&self) -> bool {
        self.coalesce
    }
}

impl unievent_core::SpareRows for Lender {
    unsafe fn rows_pushed(&mut self, k: usize) {
        // SAFETY: the caller's contract: the spare of `cd_spare` wrote these k rows through spare_rows' addresses,
        // within its room.
        unsafe { self.b.set_written(k) };
    }
}

/// A sink that lends empty record slots, breaking its promise of at least one, until `left` runs out.
struct NoSlots {
    inner: Plain,
    left: usize,
}

impl Sink for NoSlots {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, m: u32) {
        self.inner.cd_vector(x0, y, p, t, m);
    }
    fn cd_slots(&mut self, _: usize) -> Option<&mut [EventCD]> {
        self.left = self.left.checked_sub(1)?;
        Some(&mut [])
    }
    fn trigger(&mut self, t: i64, id: u8, value: bool) {
        self.inner.trigger(t, id, value);
    }
    fn others(&mut self, t: i64, subtype: u16, payload: u32) {
        self.inner.others(t, subtype, payload);
    }
    fn clock_epoch(&mut self, epoch: ClockEpoch, t: i64) {
        self.inner.clock_epoch(epoch, t);
    }
    fn flush(&mut self) {}
}

/// A sink may lend fewer rows than a reader asks, or none: DAT and AEDAT4 (serial and
/// parallel) then write what each loan holds and ask again, and take the other paths after an empty loan, with the
/// generic path's events, marks, counters and ledger; EVT 2.0 into a sink that lends empty record slots decodes each
/// word the general way after one, never lending again in place. Falsifies: "a short or empty loan panics, spins or
/// changes what a reader delivers".
#[test]
fn today_s1_short_and_empty_loans_equal_generic_path() {
    let mut r = Rng(0x5401);
    let recs: Vec<(u32, u16, u16, u8)> = (0..700u32)
        .map(|i| (100 + i / 3 - if i % 151 == 70 { 9 } else { 0 }, if i % 97 == 5 { 650 } else { r.below(640) as u16 }, r.below(480) as u16, if i % 89 == 3 { 2 } else { r.below(2) as u8 }))
        .collect();
    let mut dat_file = dat(&recs);
    dat_file.extend_from_slice(&[1, 2]);
    let xml = info(&[(0, "events", "EVTS"), (1, "triggers", "TRIG")]);
    let mut pkts = vec![Pkt { stream: 1, body: body(b"TRIG", &[trig(1)]), elements: 1, ts_start: 1 }];
    let mut t = 10i64;
    for k in 0..30 {
        let n = [0usize, 1, 2, 5, 33, 100, 7][k % 7];
        let evs: Vec<[u8; 16]> = (0..n)
            .map(|i| {
                t += r.below(3) as i64;
                let (x, y) = if (k, i) == (9, 1) { (-1, 2) } else if (k, i) == (12, 3) { (70, 2) } else { (r.below(64) as i16, r.below(48) as i16) };
                ev(t, x, y, if (k, i) == (19, 4) { 2 } else { r.below(2) as u8 })
            })
            .collect();
        pkts.push(Pkt { stream: 0, body: body(b"EVTS", &evs), elements: if k == 15 { n as i64 + 1 } else { n as i64 }, ts_start: t });
    }
    let aedat_file = aedat4(&xml, &pkts, true);
    let acq = AcquisitionId::durable(ACQ).unwrap();
    for room in [Some(0usize), Some(1), Some(3), Some(64), None] {
        for chunk in [8usize, 40, 4096] {
            let input = Input::Dat(dat_file.clone(), chunk);
            let mut plain = Plain::default();
            let want = decode(&input, &mut plain);
            let mut lend = Lender::new(room);
            let got = decode(&input, &mut lend);
            assert!(of_batch(&lend.b) == plain.0 && got == want, "dat, chunk {chunk}, loans of {room:?} rows: events, marks, counters or ledger differ");
        }
        for (workers, coalesce) in [(1usize, false), (2, false), (4, false), (2, true), (4, true)] {
            let run = |mut sink: &mut dyn Sink| {
                let mut rd = Aedat4Reader::new(Cursor::new(&aedat_file)).unwrap().with_acquisition(acq).unwrap();
                let s = rd.event_stream(None).unwrap().clone();
                rd.decode_stream_parallel(&s, &mut sink, workers).unwrap();
                (rd.ledger().to_json(), format!("{:?}", rd.counters))
            };
            let mut plain = Plain::default();
            let want = run(&mut plain);
            let mut lend = Lender::new(room);
            lend.coalesce = coalesce;
            let got = run(&mut lend);
            assert!(of_batch(&lend.b) == plain.0 && got == want, "aedat4, {workers} workers, loans of {room:?} rows, coalesce {coalesce}: events, marks, counters or ledger differ");
        }
    }
    let file = raw_file(EvtFormat::Evt2, &evt2_runs(0xE5));
    for chunk in [64usize, 1 << 20] {
        let input = Input::Raw(file.clone(), chunk, TimeBase::FirstTimeHigh);
        let mut plain = Plain::default();
        let want = decode(&input, &mut plain);
        let words = file.len() / 4;
        let mut none = NoSlots { inner: Plain::default(), left: 2 * words + 64 };
        let got = decode(&input, &mut none);
        assert!(none.left > 0, "evt 2.0, chunk {chunk}: lent empty slots again and again without decoding a word");
        assert!(none.inner.0 == plain.0 && got == want, "evt 2.0, chunk {chunk}, empty slots: events, marks, counters or ledger differ");
    }
}

/// AEDAT4 decoded on several threads flushes after each packet's own events, as on one,
/// into a sink that lends rows and tells its flushes apart (a sink whose flush does nothing, `SoaSink`, may take the
/// rows of several packets before their flushes). Falsifies: "the parallel traversal moves a packet boundary".
#[test]
fn today_s1_aedat4_parallel_flushes_follow_each_packet() {
    let xml = info(&[(0, "events", "EVTS")]);
    let mut r = Rng(0xF1);
    let mut pkts = Vec::new();
    let mut t = 5i64;
    for k in 0..40 {
        let n = [1usize, 3, 0, 17, 64, 2][k % 6];
        let evs: Vec<[u8; 16]> = (0..n)
            .map(|_| {
                t += 1;
                ev(t, r.below(64) as i16, r.below(48) as i16, r.below(2) as u8)
            })
            .collect();
        pkts.push(Pkt { stream: 0, body: body(b"EVTS", &evs), elements: n as i64, ts_start: t });
    }
    let file = aedat4(&xml, &pkts, true);
    let run = |workers: usize| {
        let mut lend = Lender::new(None);
        let mut rd = Aedat4Reader::new(Cursor::new(&file)).unwrap();
        let s = rd.event_stream(None).unwrap().clone();
        rd.decode_stream_parallel(&s, &mut lend, workers).unwrap();
        (of_batch(&lend.b), lend.flushes)
    };
    let (events, flushes) = run(1);
    assert_eq!(flushes.len(), pkts.len(), "one flush per packet on one thread");
    for workers in [2usize, 3, 4, 16] {
        let got = run(workers);
        assert!(got.0 == events, "{workers} workers: events differ from one thread");
        assert_eq!(got.1, flushes, "{workers} workers: the events held at each flush differ from one thread");
    }
}

/// An LZ4 frame (independent 64 KB blocks) of `body` in one block: its bytes as literals, but the `len` bytes at `at`
/// (zeros) as a match with offset 0 when `len` is 4 or more.
fn lz4_with_zero_match(body: &[u8], at: usize, len: usize) -> Vec<u8> {
    let run = |b: &mut Vec<u8>, mut n: usize| {
        while n >= 255 {
            b.push(255);
            n -= 255;
        }
        b.push(n as u8);
    };
    let literals = |b: &mut Vec<u8>, lit: &[u8], ml: Option<usize>| {
        b.push(((lit.len().min(15) as u8) << 4) | ml.map_or(0, |m| m.min(15) as u8));
        if lit.len() >= 15 {
            run(b, lit.len() - 15);
        }
        b.extend_from_slice(lit);
    };
    let mut blk = Vec::new();
    if len >= 4 {
        literals(&mut blk, &body[..at], Some(len - 4));
        blk.extend_from_slice(&[0, 0]);
        if len - 4 >= 15 {
            run(&mut blk, len - 4 - 15);
        }
        literals(&mut blk, &body[at + len..], None);
    } else {
        literals(&mut blk, body, None);
    }
    let mut f = vec![0x04, 0x22, 0x4D, 0x18, 0x60, 0x40];
    f.push((twox_hash::XxHash32::oneshot(0, &f[4..6]) >> 8) as u8);
    f.extend_from_slice(&(blk.len() as u32).to_le_bytes());
    f.extend_from_slice(&blk);
    f.extend_from_slice(&0u32.to_le_bytes());
    f
}

/// An LZ4 AEDAT4 file whose packets and table hold matches with offset 0 (an event of
/// zeros written as a match of itself) decodes them as zero bytes, the LZ4 C library's reading, and counts them as an
/// anomaly in the counters and the ledger, the same on one thread and several, into a sink that lends rows (with and
/// without coalesced flushes) and for a packet whose rows the calling thread delivers.
/// Falsifies: "a zero offset is decoded without a trace in the reader's accounting".
#[test]
fn today_s1_aedat4_lz4_zero_offsets_are_counted() {
    let xml = info(&[(0, "events", "EVTS")]);
    let (mut pkts, mut truth, mut zeros, mut matches) = (Vec::new(), Vec::new(), 0u64, Vec::new());
    for k in 0..24usize {
        let n = 3 + k % 5;
        let mut evs: Vec<[u8; 16]> = (0..n).map(|i| ev(100 + (k * 10 + i) as i64, (i % 64) as i16, (k % 48) as i16, (i % 2) as u8)).collect();
        // every third packet holds an event of zeros (time 0, pixel 0, OFF) as its second event
        let zero = k % 3 == 0;
        if zero {
            evs[1] = ev(0, 0, 0, 0);
            zeros += 1;
        }
        truth.extend(evs.iter().map(|e| (u16::from_le_bytes([e[8], e[9]]), u16::from_le_bytes([e[10], e[11]]), e[12], i64::from_le_bytes(e[..8].try_into().unwrap()))));
        let b = body(b"EVTS", &evs);
        let at = b.len() - 16 * (n - 1);
        assert!(!zero || b[at..at + 16] == [0; 16], "the second event's bytes");
        matches.push(if zero { (at, 16) } else { (0, 0) });
        // packet 6's table count is one too many: its rows are not filled, and the calling thread delivers it
        pkts.push(Pkt { stream: 0, body: b, elements: n as i64 + (k == 6) as i64, ts_start: 100 });
    }
    let table_zero = std::cell::Cell::new(false);
    let file = accounting_util::aedat4_of(&xml, &pkts, true, 1, |b| {
        let (at, len) = match pkts.iter().position(|p| p.body == b) {
            Some(k) => matches[k],
            // the table: its first run of four or more zero bytes, as a match with offset 0, when literals follow it
            None => (0..b.len())
                .find(|&i| b[i..].starts_with(&[0; 4]))
                .map(|at| (at, b[at..].iter().take_while(|&&v| v == 0).count()))
                .filter(|&(at, len)| at + len + 5 <= b.len())
                .inspect(|_| table_zero.set(true))
                .unwrap_or((0, 0)),
        };
        lz4_with_zero_match(b, at, len)
    });
    assert!(table_zero.get(), "the table holds no run of zero bytes");
    let zeros = zeros + 1;
    for workers in [1usize, 2, 4] {
        let mut plain = Plain::default();
        let mut rd = Aedat4Reader::new(Cursor::new(&file)).unwrap();
        let s = rd.event_stream(None).unwrap().clone();
        rd.decode_stream_parallel(&s, &mut plain, workers).unwrap();
        assert_eq!(plain.0.ev, truth, "{workers} workers: the events of zero offsets");
        assert_eq!(rd.counters.lz4_zero_offsets, zeros, "{workers} workers: zero offsets counted");
        let ledger = rd.ledger().to_json();
        assert!(ledger.contains("lz4_zero_offset_matches"), "{workers} workers: the ledger has no zero-offset anomaly: {ledger}");
        for coalesce in [false, true] {
            let mut lend = Lender::new(None);
            lend.coalesce = coalesce;
            let mut rd = Aedat4Reader::new(Cursor::new(&file)).unwrap();
            rd.decode_stream_parallel(&s, &mut lend, workers).unwrap();
            let got = (of_batch(&lend.b).ev, rd.counters.lz4_zero_offsets);
            assert!(got.0 == truth && got.1 == zeros, "{workers} workers, a sink that lends rows, coalesce {coalesce}: events or zero offsets ({} counted)", got.1);
        }
    }
}
