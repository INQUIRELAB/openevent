use std::path::{Path, PathBuf};
use unievent_core::sink::AosBatch;
use unievent_core::{ClockEpoch, EventCD, Sink, Timestamp};
use unievent_evt::{Decoder, TimeBase};
use unievent_raw::dat::DatReader;
use unievent_raw::RawReader;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("event_vision_sdk_records_parallel_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn evt2_file(path: &Path) {
    let mut bytes = b"% format EVT2;width=640;height=480\n% end\n".to_vec();
    let mut th = 0x0FFF_F000u32;
    for i in 0..300_000u32 {
        let w = if i % 40 == 0 {
            th = (th + 1) & 0x0FFF_FFFF;
            0x8000_0000 | th
        } else {
            (i % 2) << 28 | ((i * 7) % 64) << 22 | (i % 640) << 11 | (i % 480)
        };
        bytes.extend(w.to_le_bytes());
    }
    bytes.extend([0x12, 0x34]);
    std::fs::write(path, bytes).unwrap();
}

fn dat_file(path: &Path) {
    let mut b = b"% Data file containing CD events.\n% Version 2\n% Height 480\n% Width 640\n".to_vec();
    b.extend_from_slice(&[0x0C, 8]);
    for i in 0..400_000u64 {
        let t = 1000 + i / 3 - (i % 1777 == 0) as u64 * 50;
        let (x, p) = (if i % 9001 == 0 { 700 } else { i % 640 }, if i % 7919 == 0 { 2 } else { i % 2 });
        b.extend_from_slice(&(t | x << 32 | (i % 480) << 46 | p << 60).to_le_bytes());
    }
    b.extend_from_slice(&[1, 2, 3]);
    std::fs::write(path, b).unwrap();
}

fn evt3_file(path: &Path) {
    let mut bytes = b"% format EVT3;width=640;height=480\n% end\n".to_vec();
    let (mut seed, mut high) = (12345u64, 4000u16);
    let mut w = vec![0x8000 | high];
    for _ in 0..120_000 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let r = (seed >> 33) as u16;
        match r % 10 {
            0 => {
                high = (high + 1 + (r >> 15)) & 0xFFF;
                w.push(0x8000 | high);
            }
            1 | 2 => w.push(0x6000 | (r >> 4) & 0xFFF),
            3..=5 => w.extend([(r >> 4) % 500, 0x2000 | (r >> 3) % 640 | (r & 1) << 11]),
            6 | 7 => w.extend([0x3000 | (r >> 4) % 640 | (r & 1) << 11, 0x4000 | r >> 4, 0x4000 | r & 0xFFF, 0x5000 | r >> 8]),
            8 => w.push(0x2000 | (r >> 4) % 700),
            _ => w.push(if r & 0x100 == 0 { 0x1000 } else { 0x4000 | r >> 4 }),
        }
    }
    bytes.extend(w.iter().flat_map(|x| x.to_le_bytes()));
    bytes.push(0x77);
    std::fs::write(path, bytes).unwrap();
}

type Read = (Vec<[u8; 16]>, String, String, usize);

fn records(mut decode: impl FnMut(&mut AosBatch<&mut dyn FnMut(&[EventCD])>)) -> Vec<[u8; 16]> {
    let mut recs = Vec::new();
    let mut take = |ev: &[EventCD]| recs.extend(ev.iter().map(|e| e.to_le_bytes()));
    let mut sink = AosBatch::new(&mut take as &mut dyn FnMut(&[EventCD]));
    decode(&mut sink);
    drop(sink);
    recs
}

fn raw(path: &Path, workers: usize, range: usize) -> Read {
    let mut r = RawReader::open_with(path, TimeBase::FirstTimeHigh).unwrap().with_workers(workers).with_range_bytes(range);
    let recs = records(|s| r.decode_all(s).unwrap());
    (recs, r.ledger().to_json(), format!("{:?}", r.decoder.counters()), r.parallel_ranges())
}

fn dat(path: &Path, workers: usize, range: usize) -> Read {
    let mut r = DatReader::open(path).unwrap().with_workers(workers).with_range_bytes(range);
    let recs = records(|s| r.decode_all(s).unwrap());
    (recs, r.ledger().to_json(), format!("{:?}", r.counters), r.parallel_ranges())
}

struct Lender {
    slots: Vec<EventCD>,
    lent: usize,
    recs: Vec<[u8; 16]>,
}

impl Sink for Lender {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mut mask: u32) {
        while mask != 0 {
            self.cd(x0 + mask.trailing_zeros() as u16, y, p, t);
            mask &= mask - 1;
        }
    }
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        self.recs.push(EventCD { x, y, p: p as i16, t }.to_le_bytes());
    }
    fn cd_slots(&mut self, n: usize) -> Option<&mut [EventCD]> {
        self.lent = n.min(self.slots.len());
        Some(&mut self.slots[..self.lent])
    }
    fn cd_commit(&mut self, k: usize) {
        assert!(k <= self.lent);
        self.recs.extend(self.slots[..k].iter().map(|e| e.to_le_bytes()));
        self.lent = 0;
    }
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {}
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {}
    fn flush(&mut self) {}
}

fn lent(path: &Path, workers: usize, dat: bool) -> (Vec<[u8; 16]>, usize) {
    let mut s = Lender { slots: vec![EventCD::default(); 100], lent: 0, recs: Vec::new() };
    let parallel = if dat {
        let mut r = DatReader::open(path).unwrap().with_workers(workers).with_range_bytes(4096);
        r.decode_all(&mut s).unwrap();
        r.parallel_ranges()
    } else {
        let mut r = RawReader::open_with(path, TimeBase::FirstTimeHigh).unwrap().with_workers(workers).with_range_bytes(4096);
        r.decode_all(&mut s).unwrap();
        r.parallel_ranges()
    };
    (s.recs, parallel)
}

#[test]
#[cfg_attr(not(unix), ignore = "the threaded range decode is cfg(unix) in unievent-raw; other systems decode serially")]
fn today_a_sink_that_only_lends_slots_takes_records_from_threads_as_serially() {
    let (raw_path, dat_path) = (scratch("lend.raw"), scratch("lend.dat"));
    evt2_file(&raw_path);
    dat_file(&dat_path);
    for (path, dat) in [(&raw_path, false), (&dat_path, true)] {
        let serial = lent(path, 1, dat);
        let shared = lent(path, 4, dat);
        assert!(serial.1 == 0 && shared.1 > 0 && shared.0 == serial.0, "LENT_SLOTS_FROM_THREADS_MUST_EQUAL_SERIAL (dat {dat})");
    }
    for p in [raw_path, dat_path] {
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }
}

#[test]
#[cfg_attr(not(unix), ignore = "the threaded range decode is cfg(unix) in unievent-raw; other systems decode serially")]
fn today_evt2_record_sink_decodes_on_threads_as_serially() {
    let path = scratch("seams.raw");
    evt2_file(&path);
    let serial = raw(&path, 1, 0);
    assert_eq!(serial.3, 0);
    assert!(serial.0.len() > 290_000 && serial.2.contains("time_loops: 1"), "{}", serial.2);
    for (workers, range) in [(2, 4096), (4, 1000), (16, 1 << 16), (3, 4)] {
        let shared = raw(&path, workers, range);
        assert!(shared.0 == serial.0 && shared.1 == serial.1 && shared.2 == serial.2, "EVT2_RECORDS_ON_THREADS_MUST_EQUAL_SERIAL ({workers} workers, {range} B)");
        assert!(shared.3 > 0, "EVT2_RECORD_SINK_MUST_DECODE_ON_THREADS ({workers} workers)");
    }
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[cfg_attr(not(unix), ignore = "the threaded range decode is cfg(unix) in unievent-raw; other systems decode serially")]
fn today_evt3_record_sink_decodes_on_threads_as_serially() {
    let path = scratch("seams.evt3.raw");
    evt3_file(&path);
    let serial = raw(&path, 1, 0);
    assert_eq!(serial.3, 0);
    assert!(serial.0.len() > 100_000 && !serial.2.contains("time_loops: 0,") && !serial.2.contains("cd_time_regressions: 0,") && !serial.2.contains("invalid_vector_words: 0,"), "{}", serial.2);
    for (workers, range) in [(2, 4096), (4, 1000), (16, 1 << 16), (3, 2)] {
        let shared = raw(&path, workers, range);
        assert!(shared.0 == serial.0 && shared.1 == serial.1 && shared.2 == serial.2, "EVT3_RECORDS_ON_THREADS_MUST_EQUAL_SERIAL ({workers} workers, {range} B)");
        assert!(range < 1000 || shared.3 > 0, "EVT3_RECORD_SINK_MUST_DECODE_ON_THREADS ({workers} workers)");
    }
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[cfg_attr(not(unix), ignore = "the threaded range decode is cfg(unix) in unievent-raw; other systems decode serially")]
fn today_dat_record_sink_decodes_on_threads_as_serially() {
    let path = scratch("seams.dat");
    dat_file(&path);
    let serial = dat(&path, 1, 0);
    assert_eq!(serial.3, 0);
    assert!(!serial.2.contains("time_regressions: 0,") && !serial.2.contains("out_of_geometry: 0,") && serial.2.contains("truncated_bytes: 3"), "{}", serial.2);
    for (workers, range) in [(2, 4096), (4, 1000), (16, 1 << 16), (3, 8)] {
        let shared = dat(&path, workers, range);
        assert!(shared.0 == serial.0 && shared.1 == serial.1 && shared.2 == serial.2, "DAT_RECORDS_ON_THREADS_MUST_EQUAL_SERIAL ({workers} workers, {range} B)");
        assert!(shared.3 > 0, "DAT_RECORD_SINK_MUST_DECODE_ON_THREADS ({workers} workers)");
    }
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}
