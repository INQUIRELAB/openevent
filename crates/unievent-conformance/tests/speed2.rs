//! The read paths added for speed deliver exactly what the paths before them deliver: the same
//! events in the same order, the same marks at the same rows, the same counters and ledgers, and never a byte or a row
//! that nothing wrote. Falsifies: "Speed 2's paths change no event, mark, counter or ledger entry, and expose nothing
//! unwritten".

mod accounting_util;

use accounting_util::{aedat4, body, dat, ev, info, Pkt};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use unievent_aedat::codec::Codecs;
use unievent_aedat::{Aedat4Reader, Compression};
use unievent_core::{CdSpare, ClockEpoch, Geometry, Sink, SpareRows};
use unievent_evidence::AcquisitionId;
use unievent_evt::{AnyDecoder, Decoder, EvtFormat, TimeBase};
use unievent_raw::dat::DatReader;
use unievent_raw::RawReader;
use unievent_stream::{EventBatch, Mark, SoaSink};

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

/// A sink's calls by entry point, around `inner`.
#[derive(Default)]
struct Calls<S> {
    inner: S,
    cd: u64,
    vector: u64,
    spares: Vec<usize>,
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
    fn reserve_events(&mut self, n: usize) {
        self.inner.reserve_events(n);
    }
    fn cd_spare(&mut self, n: usize) -> Option<CdSpare<'_>> {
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

/// A column sink that keeps its events in a batch and lends at most `room` rows a loan (`None`: all it is asked).
struct Lender {
    b: EventBatch,
    room: Option<usize>,
}

impl Lender {
    fn new(room: Option<usize>) -> Self {
        Lender { b: EventBatch::new(Geometry::MAX_EVT), room }
    }
}

impl Sink for Lender {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, m: u32) {
        SoaSink::new(&mut self.b).cd_vector(x0, y, p, t, m);
    }
    fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) {
        self.b.push(x, y, p, t);
    }
    fn cd_spare(&mut self, n: usize) -> Option<CdSpare<'_>> {
        let k = self.room.map_or(n, |r| r.min(n));
        let (x, y, p, t) = self.b.spare_rows(k);
        // SAFETY: spare_rows reserved k rows behind each address, and nothing else writes the batch while the spare
        // holds this sink borrowed.
        Some(unsafe { CdSpare::new(x, y, p, t, k, self) })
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
    fn flush(&mut self) {}
    fn coalesces_flushes(&self) -> bool {
        true
    }
}

impl SpareRows for Lender {
    unsafe fn rows_pushed(&mut self, k: usize) {
        // SAFETY: the caller's contract: the spare of `cd_spare` wrote these k rows through spare_rows' addresses,
        // within its room.
        unsafe { self.b.set_written(k) };
    }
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

const ACQ: u64 = 7;

/// A RAW file: a `% format` header and `payload`.
fn raw_file(format: EvtFormat, payload: &[u8]) -> Vec<u8> {
    let mut f = format!("% evt {}\n% format {};height=480;width=640\n% end\n", format.legacy_evt(), format.header_name()).into_bytes();
    f.extend_from_slice(payload);
    f
}

/// The RAW reader over `file` in chunks of `chunk` bytes into `sink`: its ledger and counters.
fn raw_decode<S: Sink>(file: &[u8], chunk: usize, sink: &mut S) -> (String, String) {
    let acq = AcquisitionId::durable(ACQ).unwrap();
    let mut r = RawReader::new(Cursor::new(file), TimeBase::FirstTimeHigh).unwrap().with_chunk_size(chunk).with_acquisition(acq).unwrap();
    r.decode_all(sink).unwrap();
    (r.ledger().to_json(), format!("{:?}", r.decoder.counters()))
}

/// 800 kB of event-like bytes (slowly varying words with a share of noise).
fn zstd_data() -> Vec<u8> {
    (0..200_000u32).flat_map(|i| (i / 3 ^ i.wrapping_mul(0x9E37_79B9) >> 27).to_le_bytes()).collect()
}

/// One complete ZSTD frame of `data` with its content size, and a checksum when asked.
fn zstd_frame(data: &[u8], checksum: bool) -> Vec<u8> {
    let mut c = zstd::bulk::Compressor::new(3).unwrap();
    c.set_parameter(zstd::zstd_safe::CParameter::ChecksumFlag(checksum)).unwrap();
    c.compress(data).unwrap()
}

/// A complete ZSTD frame of known size decodes straight into the output's spare room, with no fill
/// before it: into an empty buffer, one holding other bytes and one with more room than needed, the frame's bytes
/// exactly; a frame the decoder refuses (a byte flipped under its checksum) leaves the output empty, never holding
/// bytes it did not write; the same retained context then decodes the next frame; a cut frame (no longer complete)
/// is refused by the streaming path.
#[test]
fn today_s2_zstd_frame_decodes_without_unwritten_bytes() {
    let data = zstd_data();
    let mut codec = Codecs::default();
    for checksum in [false, true] {
        let frame = zstd_frame(&data, checksum);
        for (k, start) in [Vec::new(), vec![9u8; 7], Vec::with_capacity(5 << 20)].into_iter().enumerate() {
            let mut out = start;
            let ok = codec.expand(Compression::Zstd, &frame, &mut out, 1 << 30).is_ok();
            assert!(ok && out == data, "zstd frame (checksum {checksum}, output {k}) decodes to {} bytes, not its own", out.len());
        }
    }
    let mut bad = zstd_frame(&data, true);
    let k = bad.len() / 2;
    bad[k] ^= 0x55;
    let mut out = vec![1u8, 2, 3];
    let refused = codec.expand(Compression::Zstd, &bad, &mut out, 1 << 30).is_err();
    assert!(refused && out.is_empty(), "a refused zstd frame left {} bytes the decoder may not have written", out.len());
    let ok = codec.expand(Compression::Zstd, &zstd_frame(&data, false), &mut out, 1 << 30).is_ok();
    assert!(ok && out == data, "the retained zstd context after a refused frame decodes {} bytes", out.len());
    let frame = zstd_frame(&data, false);
    let cut = &frame[..frame.len() - 5];
    assert!(codec.expand(Compression::Zstd, cut, &mut out, 1 << 30).is_err(), "a cut zstd frame was accepted");
}

/// EVT 2.1 words: CD words of one pixel (most) or a few, and every 89 words in turn the words that end a run: TIME_HIGH
/// one unit on, the same unit, five units on (a hole) and three back (a reset), a trigger, OTHERS, CONTINUED, vectors
/// at the right edge of a `width`-wide sensor (filling it exactly, one pixel inside, one outside, several inside with
/// x0 + 32 past the edge, several across it, one pixel on the edge, a vector one column too wide), a row outside 480,
/// words with no pixel inside and outside, a full mask; once, a jump to the top of the time range, a wrap and a jump on.
/// Legacy order swaps each word's halves. (The stream of `speed1.rs`.)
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

/// EVT 2.1 runs go straight into the rows a column sink lends: on a stream of CD words inside the
/// geometry and TIME_HIGH words one unit on, a `SoaSink` gets no call per word but for vector words among the last 31
/// of the input (loans hold at most one row per word left); on streams with every word that ends a run (with a header geometry and without, both word orders), over
/// chunk sizes from one byte up, into loans of 0 to 64 rows and whole ones, and from a decoder fed the payload in
/// slices, the events, marks, counters and ledger equal the generic path's.
#[test]
fn today_s2_evt21_runs_into_column_rows() {
    let mut r = Rng(0x2121);
    let th = |t: u64| 0x8u64 << 60 | t << 32;
    let (mut words, mut t28) = (vec![th(500)], 500u64);
    for i in 0..3000u64 {
        if i % 50 == 49 {
            t28 += 1;
            words.push(th(t28));
        } else {
            let mask = if i % 7 == 0 { 0b1011 } else { 1 << r.below(32) };
            words.push(r.below(2) << 60 | r.below(64) << 54 | (32 * r.below(19)) << 43 | r.below(480) << 32 | mask);
        }
    }
    let clean = raw_file(EvtFormat::Evt21, &words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
    let mut plain = Plain::default();
    raw_decode(&clean, 1 << 20, &mut plain);
    let mut b = EventBatch::new(Geometry::MAX_EVT);
    let mut calls = Calls { inner: SoaSink::new(&mut b), cd: 0, vector: 0, spares: Vec::new() };
    raw_decode(&clean, 1 << 20, &mut calls);
    let (cd, vector, spares) = (calls.cd, calls.vector, calls.spares.clone());
    drop(calls);
    assert!(cd == 0 && vector <= 31, "evt 2.1 runs reached a column sink one word at a time ({cd} cd, {vector} vector calls)");
    assert!(!spares.is_empty() && spares.iter().all(|&n| n <= words.len() && n <= 1 << 16), "evt 2.1 rows asked: {spares:?}");
    assert_eq!(of_batch(&b), plain.0, "evt 2.1 runs written into rows differ from the generic path");

    let files = [
        ("640 x 480", raw_file(EvtFormat::Evt21, &evt21_runs(0x2E1, 640, false))),
        ("no geometry", [b"% evt 2.1\n% end\n".to_vec(), evt21_runs(0x2E2, 2048, false)].concat()),
        ("legacy order", [b"% evt 2.1\n% format EVT21;height=480;width=640\n% endianness legacy\n% end\n".to_vec(), evt21_runs(0x2E3, 640, true)].concat()),
    ];
    for (name, file) in &files {
        for chunk in [1usize, 8, 13, 1000, 1 << 20] {
            let mut plain = Plain::default();
            let want = raw_decode(file, chunk, &mut plain);
            assert!(plain.0.ev.len() > 3000 && plain.0.marks.len() > 60, "{name}: the stream decodes to too little");
            for room in [Some(0usize), Some(1), Some(31), Some(32), Some(33), Some(64), None] {
                let mut lend = Lender::new(room);
                let got = raw_decode(file, chunk, &mut lend);
                assert!(of_batch(&lend.b) == plain.0 && got == want, "evt 2.1 {name}, chunk {chunk}, loans of {room:?} rows: events, marks, counters or ledger differ");
            }
            for cap in [0usize, 1, plain.0.ev.len()] {
                let mut b = EventBatch::with_capacity(Geometry::MAX_EVT, cap);
                let got = raw_decode(file, chunk, &mut SoaSink::new(&mut b));
                assert!(of_batch(&b) == plain.0 && got == want, "evt 2.1 {name}, chunk {chunk}, SoaSink capacity {cap}: events, marks, counters or ledger differ");
            }
        }
        let mut rd = RawReader::new(Cursor::new(file), TimeBase::FirstTimeHigh).unwrap();
        let payload = file[rd.header.header_bytes as usize..].to_vec();
        let (spec, mut plain) = (rd.spec.clone(), Plain::default());
        rd.decode_all(&mut plain).unwrap();
        for slice in [1usize, 24, 4096] {
            let mut d = AnyDecoder::new(spec.format, spec.geometry, spec.word_order, TimeBase::FirstTimeHigh);
            let mut b = EventBatch::new(Geometry::MAX_EVT);
            let mut s = SoaSink::new(&mut b);
            for c in payload.chunks(slice) {
                d.decode(c, &mut s);
            }
            d.finish(&mut s);
            drop(s);
            let same = of_batch(&b) == plain.0 && format!("{:?}", d.counters()) == format!("{:?}", rd.decoder.counters());
            assert!(same, "evt 2.1 {name}, payload in slices of {slice} bytes: events, marks or counters differ");
        }
    }
}

/// The AEDAT4 reader over `file` decoding its event stream on `workers` threads into `sink`: its ledger and counters.
fn aedat4_decode<S: Sink>(file: &[u8], sink: &mut S, workers: usize) -> (String, String) {
    let acq = AcquisitionId::durable(ACQ).unwrap();
    let mut rd = Aedat4Reader::new(Cursor::new(file)).unwrap().with_acquisition(acq).unwrap();
    let s = rd.event_stream(None).unwrap().clone();
    rd.decode_stream_parallel(&s, sink, workers).unwrap();
    (rd.ledger().to_json(), format!("{:?}", rd.counters))
}

/// AEDAT4 packets of `n` records in 64 x 48, record `i` negative when `neg(i)` gives its coordinates; every 13th record
/// outside the geometry and every 11th with polarity 2 (delivered, counted). Returns the packet and its kept events.
fn aedat4_packet(t0: i64, n: usize, neg: impl Fn(usize) -> Option<(i16, i16)>, r: &mut Rng) -> (Pkt, Vec<Ev>) {
    let (mut evs, mut kept) = (Vec::new(), Vec::new());
    for i in 0..n {
        let t = t0 + i as i64;
        let (x, y) = neg(i).unwrap_or(if i % 13 == 12 { (64, 3) } else { (r.below(64) as i16, r.below(48) as i16) });
        let p = if i % 11 == 10 { 2 } else { r.below(2) as u8 };
        if x >= 0 && y >= 0 {
            kept.push((x as u16, y as u16, (p != 0) as u8, t));
        }
        evs.push(ev(t, x, y, p));
    }
    (Pkt { stream: 0, body: body(b"EVTS", &evs), elements: n as i64, ts_start: t0 }, kept)
}

/// An AEDAT4 packet is written into the rows a sink lends in one pass that also checks the signs, and
/// those rows count only for a packet without a negative coordinate. Negative coordinates (x and y at -1 and at
/// i16::MIN, alone and together) at the first record, the last, one in the middle and every record, in packets of 1
/// to 300 records, beside packets with none: the events, counters and ledger equal the generic path's on one thread
/// into loans of 1 to 17 rows and whole ones, and on 2 and 4 threads into a sink that coalesces flushes.
#[test]
fn today_s2_aedat4_signs_checked_in_the_fill() {
    let xml = info(&[(0, "events", "EVTS")]);
    let mut r = Rng(0xA3);
    let negs: [(i16, i16); 5] = [(-1, 2), (5, -1), (i16::MIN, 1), (3, i16::MIN), (-1, -1)];
    let (mut pkts, mut truth, mut t) = (Vec::new(), Vec::new(), 100i64);
    for (k, n) in [1usize, 2, 3, 15, 16, 17, 64, 65, 300].into_iter().enumerate() {
        for place in 0..5usize {
            let neg = negs[(k + place) % negs.len()];
            let at = move |i: usize| match place {
                0 => (i == 0).then_some(neg),
                1 => (i == n - 1).then_some(neg),
                2 => (i == n / 2).then_some(neg),
                3 => Some(neg),
                _ => None,
            };
            let (p, kept) = aedat4_packet(t, n, at, &mut r);
            t += n as i64 + 1;
            truth.extend(kept);
            pkts.push(p);
        }
    }
    let file = aedat4(&xml, &pkts, true);
    let mut plain = Plain::default();
    let want = aedat4_decode(&file, &mut plain, 1);
    assert_eq!(plain.0.ev, truth, "aedat4: the generic path differs from the packets' kept events");
    for room in [Some(1usize), Some(2), Some(15), Some(16), Some(17), None] {
        let mut lend = Lender::new(room);
        let got = aedat4_decode(&file, &mut lend, 1);
        assert!(of_batch(&lend.b) == plain.0 && got == want, "aedat4, one thread, loans of {room:?} rows: events, counters or ledger differ");
    }
    for workers in [2usize, 4] {
        let mut lend = Lender::new(None);
        let got = aedat4_decode(&file, &mut lend, workers);
        assert!(of_batch(&lend.b) == plain.0 && got == want, "aedat4, {workers} threads: events, counters or ledger differ");
    }
}

/// `bytes` as a file named after `name` in the system's temporary directory, for a reader that opens a path.
fn temp_file(name: &str, bytes: &[u8]) -> PathBuf {
    let p = std::env::temp_dir().join(format!("event_vision_sdk_speed2_{}_{name}", std::process::id()));
    std::fs::write(&p, bytes).unwrap();
    p
}

/// The RAW reader that opens `path`, on `workers` threads with ranges of `range` bytes and chunks of `chunk` bytes,
/// into `sink`: its ledger and counters, and the ranges it decoded at once.
fn raw_open_decode<S: Sink>(path: &Path, workers: usize, range: usize, chunk: usize, sink: &mut S) -> ((String, String), usize) {
    let acq = AcquisitionId::durable(ACQ).unwrap();
    let mut r = RawReader::open(path).unwrap().with_workers(workers).with_range_bytes(range).with_chunk_size(chunk).with_acquisition(acq).unwrap();
    r.decode_all(sink).unwrap();
    ((r.ledger().to_json(), format!("{:?}", r.decoder.counters())), r.parallel_ranges())
}

/// EVT 2.0 words: a CD and a reserved word before the first TIME_HIGH, then `n` words of CD events (some outside
/// 640 x 480), TIME_HIGHs stepping 0 to 2 units from near the top of the counter (so it wraps), lone CONTINUED words
/// and reserved words; halfway, a TIME_HIGH jumps forward to near the top again, for a second wrap.
fn evt2_words(seed: u64, n: usize) -> Vec<u32> {
    let mut r = Rng(seed);
    let mut th: u32 = (1 << 28) - 40;
    let mut w = vec![0x1000_0000 | 5 << 11 | 7, 0x2000_0000, 0x8000_0000 | th];
    for i in 0..n {
        if i == n / 2 {
            th = (1 << 28) - 30;
            w.push(0x8000_0000 | th);
        }
        match r.below(100) {
            0..=69 => w.push((r.below(2) as u32) << 28 | (r.below(64) as u32) << 22 | (r.below(700) as u32) << 11 | r.below(500) as u32),
            70..=89 => {
                th = (th + r.below(3) as u32) & 0x0FFF_FFFF;
                w.push(0x8000_0000 | th);
            }
            90..=93 => w.push(0xF000_0000 | r.below(1 << 28) as u32),
            _ => w.push([0x2u32, 0x5, 0x9, 0xD][r.below(4) as usize] << 28 | r.below(1 << 28) as u32),
        }
    }
    w
}

/// An opened EVT 2.0 file decodes on several threads into a sink that lends rows and coalesces flushes,
/// with exactly the serial decode's events, counters and ledger: on 2, 3 and 7 threads, with ranges from one word
/// (a seam after every word) up and by the default rule, after heads read in chunks of 13 bytes (a word split across
/// the head's end) and 64, over two TIME_HIGH wraps, reserved and lone CONTINUED words, words before the first
/// TIME_HIGH, CD events outside the geometry and 0 to 3 trailing bytes. A trigger, an OTHERS word or a TIME_HIGH that
/// steps back without wrapping sends the decode serial, as does a sink that lends fewer rows than the file holds, one
/// that does not coalesce flushes, a small file at the default thread count, and one too small to share among the
/// threads in default ranges; the output is the same. A file read in the default chunks, whose head never ends on a
/// word, decodes on threads too.
#[test]
#[cfg_attr(not(unix), ignore = "the threaded range decode is cfg(unix) in unievent-raw; other systems decode serially")]
fn today_s2_evt2_whole_file_on_threads() {
    let words = evt2_words(0x4E2, 600);
    let at = words.len() * 3 / 8;
    let last = words[..at].iter().rev().find(|w| *w >> 28 == 0x8).unwrap() & 0x0FFF_FFFF;
    assert!(last >= 2, "the stream steps back from {last}");
    let bytes = |w: &[u32]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    let with = |ins: &[u32]| bytes(&[&words[..at], ins, &words[at..]].concat());
    let mut cases: Vec<(String, Vec<u8>, bool)> = (0..4).map(|t| (format!("{t} trailing bytes"), [bytes(&words), vec![0xAB; t]].concat(), true)).collect();
    cases.push(("a trigger".into(), with(&[0xA000_0000 | 3 << 8 | 1]), false));
    cases.push(("an OTHERS word".into(), with(&[0xE000_0012, 0xF000_0042]), false));
    cases.push(("a clock restart".into(), with(&[0x8000_0000 | (last - 2)]), false));
    for (k, (name, payload, parallel)) in cases.iter().enumerate() {
        let path = temp_file(&format!("evt2_{k}.raw"), &raw_file(EvtFormat::Evt2, payload));
        let mut plain = Plain::default();
        let (want, _) = raw_open_decode(&path, 1, 0, 1 << 18, &mut plain);
        for chunk in [13usize, 64] {
            for workers in [2usize, 3, 7] {
                for range in (4..=40).step_by(4).chain([100, 0]) {
                    let mut lend = Lender::new(None);
                    let (got, ranges) = raw_open_decode(&path, workers, range, chunk, &mut lend);
                    assert!(of_batch(&lend.b) == plain.0 && got == want, "{name}: {workers} threads, ranges of {range} bytes, chunks of {chunk}: events, marks, counters or ledger differ");
                    assert!((ranges > 0) == (*parallel && range != 0), "{name}: {workers} threads, ranges of {range} bytes, chunks of {chunk}: {ranges} ranges decoded at once");
                }
            }
        }
        let mut short = Lender::new(Some(17));
        let (got, ranges) = raw_open_decode(&path, 4, 16, 64, &mut short);
        let mut plain_sink = Plain::default();
        let (got_plain, ranges_plain) = raw_open_decode(&path, 4, 16, 64, &mut plain_sink);
        let mut default = Lender::new(None);
        let (got_default, ranges_default) = raw_open_decode(&path, 0, 0, 64, &mut default);
        std::fs::remove_file(&path).unwrap();
        assert!(of_batch(&short.b) == plain.0 && got == want && ranges == 0, "{name}: loans of 17 rows: {ranges} ranges at once, or the output differs");
        assert!(plain_sink.0 == plain.0 && got_plain == want && ranges_plain == 0, "{name}: a sink that does not coalesce flushes: {ranges_plain} ranges at once, or the output differs");
        assert!(of_batch(&default.b) == plain.0 && got_default == want && ranges_default == 0, "{name}: a small file at the default thread count: {ranges_default} ranges at once, or the output differs");
    }
    // A file larger than the reader's 64 KiB buffer, in its default chunks: the head's first read ends where the
    // buffer does, inside a word (the header is not a whole number of words), and every read after it is word-sized,
    // so the head never ends on a word.
    assert!(raw_file(EvtFormat::Evt2, &[]).len() % 4 != 0, "the header ends on a word");
    let path = temp_file("evt2_big.raw", &raw_file(EvtFormat::Evt2, &bytes(&evt2_words(0xB16, 700_000))));
    let mut plain = Plain::default();
    let (want, _) = raw_open_decode(&path, 1, 0, 1 << 18, &mut plain);
    let mut lend = Lender::new(None);
    let (got, ranges) = raw_open_decode(&path, 4, 0, 1 << 18, &mut lend);
    std::fs::remove_file(&path).unwrap();
    assert!(of_batch(&lend.b) == plain.0 && got == want && ranges > 0, "a head that ends inside a word: {ranges} ranges at once, or the output differs");
}

/// The DAT reader that opens `path`, on `workers` threads with ranges of `range` bytes and chunks of `chunk` bytes,
/// into `sink`: its ledger and counters, and the ranges it decoded at once.
fn dat_open_decode<S: Sink>(path: &Path, workers: usize, range: usize, chunk: usize, sink: &mut S) -> ((String, String), usize) {
    let acq = AcquisitionId::durable(ACQ).unwrap();
    let mut r = DatReader::open(path).unwrap().with_workers(workers).with_range_bytes(range).with_chunk_size(chunk).with_acquisition(acq).unwrap();
    r.decode_all(sink).unwrap();
    ((r.ledger().to_json(), format!("{:?}", r.counters)), r.parallel_ranges())
}

/// An opened CD `.dat` file decodes on several threads into a sink that lends rows and coalesces
/// flushes, with exactly the serial decode's events, clock epoch, counters and ledger: on 2, 3 and 7 threads, with
/// ranges from one record (a seam after every record) up and by the default rule, after heads of one and of eight
/// records, over time regressions (each counted once, at a seam too), polarities above 1, pixels outside the header's
/// geometry, and 0 to 7 trailing bytes. A sink that lends fewer rows than the file holds, one that does not coalesce
/// flushes, and a small file at the default thread count decode serially, with the same output.
#[test]
#[cfg_attr(not(unix), ignore = "the threaded range decode is cfg(unix) in unievent-raw; other systems decode serially")]
fn today_s2_dat_whole_file_on_threads() {
    let mut r = Rng(0xDA7);
    let mut t = 100_000u32;
    let recs: Vec<(u32, u16, u16, u8)> = (0..300)
        .map(|i| {
            t = if i % 37 == 36 { t - 500 } else { t + r.below(3) as u32 };
            let x = if i % 23 == 22 { 640 + r.below(100) as u16 } else { r.below(640) as u16 };
            let p = if i % 29 == 28 { 2 + r.below(14) as u8 } else { r.below(2) as u8 };
            (t, x, r.below(480) as u16, p)
        })
        .collect();
    let file = dat(&recs);
    for extra in 0..8usize {
        let path = temp_file(&format!("dat_{extra}.dat"), &[&file[..], &vec![0x5A; extra][..]].concat());
        let mut plain = Plain::default();
        let (want, _) = dat_open_decode(&path, 1, 0, 1 << 18, &mut plain);
        for chunk in [8usize, 64] {
            for workers in [2usize, 3, 7] {
                for range in (8..=64).step_by(8).chain([200, 0]) {
                    let mut lend = Lender::new(None);
                    let (got, ranges) = dat_open_decode(&path, workers, range, chunk, &mut lend);
                    assert!(of_batch(&lend.b) == plain.0 && got == want, "dat, {extra} trailing bytes, {workers} threads, ranges of {range} bytes, chunks of {chunk}: records, epoch, counters or ledger differ");
                    assert!(ranges > 0, "dat, {extra} trailing bytes, {workers} threads, ranges of {range} bytes, chunks of {chunk}: decoded serially");
                }
            }
        }
        let mut short = Lender::new(Some(17));
        let (got, ranges) = dat_open_decode(&path, 4, 16, 64, &mut short);
        let mut plain_sink = Plain::default();
        let (got_plain, ranges_plain) = dat_open_decode(&path, 4, 16, 64, &mut plain_sink);
        let mut default = Lender::new(None);
        let (got_default, ranges_default) = dat_open_decode(&path, 0, 0, 64, &mut default);
        std::fs::remove_file(&path).unwrap();
        assert!(of_batch(&short.b) == plain.0 && got == want && ranges == 0, "dat, {extra} trailing bytes: loans of 17 rows: {ranges} ranges at once, or the output differs");
        assert!(plain_sink.0 == plain.0 && got_plain == want && ranges_plain == 0, "dat, {extra} trailing bytes: a sink that does not coalesce flushes: {ranges_plain} ranges at once, or the output differs");
        assert!(of_batch(&default.b) == plain.0 && got_default == want && ranges_default == 0, "dat, {extra} trailing bytes: a small file at the default thread count: {ranges_default} ranges at once, or the output differs");
    }
}
