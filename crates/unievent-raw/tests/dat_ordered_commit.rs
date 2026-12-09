use std::io::Cursor;
use unievent_core::{ClockEpoch, EventCD, Sink, Timestamp};
use unievent_raw::dat::DatReader;

fn dat(ts: &[u32]) -> Vec<u8> {
    let mut b = b"% Data file containing CD events.\n% Version 2\n% Height 480\n% Width 640\n".to_vec();
    b.extend_from_slice(&[0x0C, 8]);
    for (i, &t) in ts.iter().enumerate() {
        let w = t as u64 | ((i % 640) as u64) << 32 | ((i % 480) as u64) << 46 | ((i % 2) as u64) << 60;
        b.extend_from_slice(&w.to_le_bytes());
    }
    b
}

struct Lender {
    slots: Vec<EventCD>,
    lent: usize,
    rows: Vec<i64>,
    commits: Vec<(usize, bool, bool)>,
}

impl Sink for Lender {
    fn cd(&mut self, _: u16, _: u16, _: u8, t: Timestamp) {
        self.rows.push(t);
    }
    fn cd_vector(&mut self, _: u16, _: u16, _: u8, _: Timestamp, _: u32) {}
    fn cd_slots(&mut self, n: usize) -> Option<&mut [EventCD]> {
        let n = n.min(self.slots.len());
        self.lent = n;
        Some(&mut self.slots[..n])
    }
    fn cd_commit(&mut self, k: usize) {
        unsafe { self.cd_commit_written(k, false) }
    }
    unsafe fn cd_commit_written(&mut self, k: usize, ordered: bool) {
        assert!(k <= self.lent);
        let rows: Vec<i64> = self.slots[..k].iter().map(|e| e.t).collect();
        self.commits.push((k, ordered, rows.windows(2).all(|w| w[0] <= w[1])));
        self.rows.extend(rows);
        self.lent = 0;
    }
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {}
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {}
    fn flush(&mut self) {}
}

fn stream(ts: &[u32], slots: usize) -> Lender {
    let mut s = Lender { slots: vec![EventCD::default(); slots], lent: 0, rows: Vec::new(), commits: Vec::new() };
    let mut rd = DatReader::new(Cursor::new(dat(ts))).unwrap().with_chunk_size(3200);
    while rd.next_chunk(&mut s).unwrap() {}
    s
}

#[test]
fn today_dat_slot_commits_claim_order_only_when_true() {
    let sorted: Vec<u32> = (0..1000u32).map(|i| 10 + i / 3).collect();
    let mut back = sorted.clone();
    back[517] = 1;
    back[900] = back[899] - 2;
    for slots in [33usize, 64, 2080] {
        let s = stream(&sorted, slots);
        assert_eq!(s.rows, sorted.iter().map(|&t| t as i64).collect::<Vec<_>>());
        assert!(s.commits.iter().all(|c| c.1), "DAT_IN_ORDER_COMMITS_MUST_CLAIM_ORDER ({slots} slots): {:?}", s.commits);
        let s = stream(&back, slots);
        assert_eq!(s.rows, back.iter().map(|&t| t as i64).collect::<Vec<_>>());
        assert!(s.commits.iter().filter(|c| !c.2).count() >= 1);
        assert!(s.commits.iter().all(|c| !c.1 || c.2), "DAT_ORDER_CLAIM_MUST_BE_TRUE ({slots} slots): {:?}", s.commits);
    }
}
