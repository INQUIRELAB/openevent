use unievent_aedat::Aedat4Reader;
use unievent_core::{put_cd, ClockEpoch, EventCD, Sink, Timestamp};

mod wire {
    include!("../src/persistent_wire.rs");
}

const SENTINEL: EventCD = EventCD { x: 5, y: 5, p: 5, t: 5 };

struct Rows {
    rows: Vec<EventCD>,
    n: usize,
    lent: usize,
    slots: bool,
    flushes: usize,
}

impl Sink for Rows {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mut mask: u32) {
        while mask != 0 {
            self.cd(x0.wrapping_add(mask.trailing_zeros() as u16), y, p, t);
            mask &= mask - 1;
        }
    }
    fn cd(&mut self, x: u16, y: u16, p: u8, t: Timestamp) {
        put_cd(&mut self.rows[self.n], x, y, p, t);
        self.n += 1;
    }
    fn cd_slots(&mut self, k: usize) -> Option<&mut [EventCD]> {
        if !self.slots {
            return None;
        }
        self.lent = (self.rows.len() - self.n).min(k);
        Some(&mut self.rows[self.n..self.n + self.lent])
    }
    fn cd_commit(&mut self, k: usize) {
        assert!(k <= self.lent);
        self.n += k;
        self.lent = 0;
    }
    fn slots_first(&self) -> bool {
        self.slots
    }
    fn coalesces_flushes(&self) -> bool {
        self.slots
    }
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {}
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {}
    fn flush(&mut self) {
        self.flushes += 1;
    }
}

fn decode(path: &std::path::Path, workers: usize, slots: bool, total: usize) -> (Vec<EventCD>, usize, String) {
    let mut r = Aedat4Reader::open(path).unwrap().with_workers(workers);
    let mut sink = Rows { rows: vec![SENTINEL; total + 64], n: 0, lent: 0, slots, flushes: 0 };
    r.decode_all(None, &mut sink).unwrap();
    assert!(sink.rows[sink.n..].iter().all(|e| *e == SENTINEL) || slots);
    sink.rows.truncate(sink.n);
    (sink.rows, sink.flushes, format!("{:?} {:?}", r.counters, r.ledger()))
}

fn record_at(b: &[u8], t: i64) -> usize {
    let key = t.to_le_bytes();
    let at: Vec<usize> = (0..b.len() - 16).filter(|&i| b[i..i + 8] == key).collect();
    assert_eq!(at.len(), 1, "time {t} occurs once");
    at[0]
}

#[test]
fn parallel_slots_match_the_serial_rows_on_clean_and_damaged_packets() {
    let per = 2000usize;
    let packets: Vec<(i32, Vec<i64>)> = (0..40).map(|k| (0, (0..per).map(|i| (k * per + i) as i64 * 2).collect())).collect();
    let clean = wire::file(&packets, false);
    let mut negative = clean.clone();
    let at = record_at(&negative, (20 * per + 17) as i64 * 2);
    negative[at + 8..at + 10].copy_from_slice(&(-1i16).to_le_bytes());
    let mut unordered = clean.clone();
    let at = record_at(&unordered, (30 * per + 5) as i64 * 2);
    unordered[at..at + 8].copy_from_slice(&1i64.to_le_bytes());
    let mut both = negative.clone();
    let at = record_at(&both, (31 * per + 9) as i64 * 2);
    both[at..at + 8].copy_from_slice(&3i64.to_le_bytes());
    let dir = std::env::temp_dir().join(format!("event_vision_sdk_slots_parallel_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, bytes) in [("clean", clean), ("negative", negative), ("unordered", unordered), ("both", both)] {
        let path = dir.join(format!("{name}.aedat4"));
        std::fs::write(&path, &bytes).unwrap();
        let want = decode(&path, 1, false, 40 * per);
        for workers in [1, 2, 4, 7] {
            let got = decode(&path, workers, true, 40 * per);
            assert_eq!(got.0.len(), want.0.len(), "{name} workers={workers}");
            assert!(got.0 == want.0, "{name} workers={workers}: rows differ");
            assert_eq!(got.1, want.1, "{name} workers={workers}: flushes");
            assert_eq!(got.2, want.2, "{name} workers={workers}: counters and ledger");
        }
        std::fs::remove_file(&path).unwrap();
    }
    let _ = std::fs::remove_dir(&dir);
}
