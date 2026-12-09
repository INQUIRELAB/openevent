use std::path::{Path, PathBuf};
use unievent_core::{ClockEpoch, Sink, Timestamp};
use unievent_evt::TimeBase;
use unievent_raw::RawReader;
use unievent_stream::{EventBatch, SoaSink};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("event_vision_sdk_evt3_columns_parallel_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

fn evt3_file(path: &Path, seed: u64, words: usize, marks: u32, back: bool, tail: bool, sparse: bool) {
    let mut bytes = b"% format EVT3;width=640;height=480\n% end\n".to_vec();
    let mut g = Rng(seed);
    let mut high = 4000u16;
    let mut w = vec![0x8000 | high];
    while w.len() < words {
        let r = g.next();
        let v = (r >> 4) as u16;
        match r % 1000 {
            0..=99 => {
                high = (high + (r >> 30 & 1) as u16) & 0xFFF;
                w.push(0x8000 | high);
            }
            100..=101 if back && high > 8 => {
                high -= 5;
                w.push(0x8000 | high);
            }
            102..=299 => w.push(0x6000 | v & 0xFFF),
            300..=499 => w.extend([v % 500, 0x2000 | v % 640 | (v & 1) << 11]),
            500..=739 if sparse => {
                let s = g.next() % 30_000;
                if s < 10 {
                    w.extend([0x3000 | v % 640 | (v & 1) << 11, 0x4000 | v & 0xFFF, 0x4000 | (v >> 3) & 0xFFF, 0x5000 | (v >> 5) & 0xFF]);
                } else if s == 10 {
                    w.extend([0x4000 | v & 0xFFF, 0x4000 | (v >> 3) & 0xFFF, 0x5000 | (v >> 5) & 0xFF]);
                } else {
                    w.extend([(v >> 2) % 480, 0x2000 | v % 640 | (v & 2) << 10]);
                }
            }
            500..=699 => w.extend([0x3000 | v % 640 | (v & 1) << 11, 0x4000 | v & 0xFFF, 0x4000 | (v >> 3) & 0xFFF, 0x5000 | (v >> 5) & 0xFF]),
            700..=719 => w.push(0x4000 | v & 0xFFF),
            720..=729 => w.push(0x5000 | v & 0xFF),
            730..=739 => w.extend([0x3000 | v % 640, 0x4000 | v & 0xFFF, 0x2000 | v % 640]),
            740..=749 => w.push(if v & 1 == 0 { 0x7000 | v & 0xF } else { 0xF000 | v & 0xFFF }),
            750..=759 => w.push(0x1000 | v & 0xFFF),
            760..=779 => w.push(0x2000 | v % 700),
            _ if r % 1000 < 780 + marks => match v % 4 {
                0 => w.push(0xA000 | (v & 0xF) << 8 | (v >> 4) & 1),
                1 => w.push(0xE000 | v & 0xFFF),
                2 => w.extend([0xE000 | 0x14, 0xF000 | v & 0xFFF, 0xF000 | (v >> 2) & 0xFFF, 0x7000 | v & 0xF]),
                _ => w.extend([0xE000 | 0x16, 0xF000 | v & 0xFFF, 0x6000 | v & 0xFFF]),
            },
            _ => w.extend([(v >> 2) % 480, 0x2000 | v % 640 | (v & 2) << 10]),
        }
    }
    bytes.extend(w.iter().flat_map(|x| x.to_le_bytes()));
    if tail {
        bytes.push(0x5A);
    }
    std::fs::write(path, bytes).unwrap();
}

type Read = (EventBatch, String, String, usize);

struct Replayed<'a>(SoaSink<'a>);

impl Sink for Replayed<'_> {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mask: u32) {
        self.0.cd_vector(x0, y, p, t, mask)
    }
    fn cd_columns(&mut self, xs: &[u16], ys: &[u16], ps: &[u8], ts: &[Timestamp]) {
        self.0.cd_columns(xs, ys, ps, ts)
    }
    fn cd_spare(&mut self, n: usize) -> Option<unievent_core::CdSpare<'_>> {
        self.0.cd_spare(n)
    }
    fn trigger(&mut self, t: Timestamp, id: u8, value: bool) {
        self.0.trigger(t, id, value)
    }
    fn others(&mut self, t: Timestamp, subtype: u16, payload: u32) {
        self.0.others(t, subtype, payload)
    }
    fn clock_epoch(&mut self, epoch: ClockEpoch, t: Timestamp) {
        self.0.clock_epoch(epoch, t)
    }
    fn flush(&mut self) {
        self.0.flush()
    }
    fn coalesces_flushes(&self) -> bool {
        true
    }
}

fn read_replayed(path: &Path, workers: usize, range: usize) -> Read {
    let mut r = RawReader::open_with(path, TimeBase::FirstTimeHigh).unwrap().with_workers(workers).with_range_bytes(range);
    let mut b = EventBatch::new(r.geometry());
    r.decode_all(&mut Replayed(SoaSink::new(&mut b))).unwrap();
    (b, r.ledger().to_json(), format!("{:?}", r.counters()), r.parallel_ranges())
}

fn read(path: &Path, workers: usize, range: usize) -> Read {
    let mut r = RawReader::open_with(path, TimeBase::FirstTimeHigh).unwrap().with_workers(workers).with_range_bytes(range);
    let (b, l) = r.read_all().unwrap();
    (b, l.to_json(), format!("{:?}", r.counters()), r.parallel_ranges())
}

fn same(a: &Read, b: &Read) -> bool {
    a.0.x() == b.0.x() && a.0.y() == b.0.y() && a.0.p() == b.0.p() && a.0.t() == b.0.t() && a.0.marks() == b.0.marks() && a.0 == b.0 && a.1 == b.1 && a.2 == b.2
}

#[test]
fn today_evt3_column_read_on_threads_equals_serial_with_marks_cuts_and_backward_steps() {
    let cases = [(11u64, 0u32, false, false, false), (12, 40, false, true, false), (13, 200, false, false, false), (14, 40, true, true, false), (15, 40, false, false, true), (16, 0, false, true, true)];
    let (mut ran, mut dense) = (0, 0);
    for (seed, marks, back, tail, sparse) in cases {
        let path = scratch(&format!("s{seed}.raw"));
        evt3_file(&path, seed, 400_000, marks, back, tail, sparse);
        let bytes = std::fs::metadata(&path).unwrap().len() as usize;
        let serial = read(&path, 1, 0);
        assert_eq!(serial.3, 0);
        assert!(serial.0.len() > if sparse { 100_000 } else { 300_000 } && !serial.2.contains("time_loops: 0,") && !serial.2.contains("invalid_vector_words: 0,"), "{}", serial.2);
        assert!(marks == 0 || serial.0.marks().len() > 1000, "{} marks", serial.0.marks().len());
        let mut g = Rng(seed * 7 + 1);
        let mut sizes = vec![2usize, 1000, 4096, 6000, 16384, 65536];
        sizes.extend((0..4).map(|_| 2 * (2048 + g.next() as usize % 40_000)));
        for range in sizes {
            for workers in [2usize, 3, 4, 8, 16] {
                let shared = read(&path, workers, range);
                assert!(same(&shared, &serial), "EVT3_COLUMNS_ON_THREADS_MUST_EQUAL_SERIAL (seed {seed}, {workers} workers, {range} B)");
                if back {
                    assert_eq!(shared.3, 0, "a backward TIME_HIGH step decodes serially");
                } else if range >= 16384 && !cfg!(unix) {
                    assert_eq!(shared.3, 0, "the threaded EVT3 read is built for unix only; elsewhere the read is serial");
                } else if range >= 16384 {
                    assert!(shared.3 > 0, "EVT3_COLUMN_READ_MUST_DECODE_ON_THREADS (seed {seed}, {marks} marks, {workers} workers, {range} B)");
                    ran += 1;
                    if marks > 0 {
                        dense += 1;
                    }
                }
                if marks >= 40 && workers == 4 {
                    let replayed = read_replayed(&path, workers, range);
                    assert!(same(&replayed, &serial), "EVT3_REPLAYED_SINK_MUST_EQUAL_SERIAL (seed {seed}, {range} B)");
                    if range >= 4096 {
                        assert_eq!(replayed.3, 0, "a sink that cannot place marks back keeps a dense-mark file serial (seed {seed}, {range} B)");
                    }
                }
                if sparse && range >= 16384 && cfg!(unix) {
                    assert!(shared.3 * 2 > bytes / range, "EVT3_SPARSE_VECTOR_BASE_SEAMS_MUST_NOT_BE_REDONE (seed {seed}, {} of about {} ranges, {range} B)", shared.3, bytes / range);
                }
            }
        }
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
    assert!(!cfg!(unix) || ran > 0 && dense > 0);
}
