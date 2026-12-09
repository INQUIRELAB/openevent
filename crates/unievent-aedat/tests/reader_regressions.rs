use std::io::Cursor;
use unievent_aedat::Aedat4Reader;
use unievent_core::{put_cd, ClockEpoch, EventCD, Sink, Timestamp};

const SENTINEL: EventCD = EventCD { x: 7, y: 7, p: 7, t: 7 };

struct Kept {
    rows: Vec<EventCD>,
    n: usize,
    lent: usize,
}

impl Sink for Kept {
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
        self.lent = (self.rows.len() - self.n).min(k);
        Some(&mut self.rows[self.n..self.n + self.lent])
    }
    fn cd_commit(&mut self, k: usize) {
        assert!(k <= self.lent);
        self.n += k;
        self.lent = 0;
    }
    fn cd_slots_keep_tail(&self) -> bool {
        true
    }
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {}
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {}
    fn flush(&mut self) {}
}

#[test]
fn a_packet_with_a_negative_coordinate_leaves_a_kept_tail_as_it_was() {
    let mut b = include_bytes!("../fixtures/sample_small.aedat4").to_vec();
    let (events, _) = Aedat4Reader::new(Cursor::new(b.clone())).unwrap().read_all(None).unwrap();
    let ev = events.as_slice();
    assert_eq!(ev.t.len(), 3);
    let mut record = ev.t[2].to_le_bytes().to_vec();
    record.extend_from_slice(&ev.x[2].to_le_bytes());
    record.extend_from_slice(&ev.y[2].to_le_bytes());
    let at: Vec<usize> = (0..b.len() - record.len()).filter(|&i| b[i..i + record.len()] == record[..]).collect();
    assert_eq!(at.len(), 1, "the third record occurs once in the fixture");
    b[at[0] + 8..at[0] + 10].copy_from_slice(&(-1i16).to_le_bytes());
    let mut sink = Kept { rows: vec![SENTINEL; 8], n: 0, lent: 0 };
    Aedat4Reader::new(Cursor::new(b)).unwrap().decode_all(None, &mut sink).unwrap();
    assert_eq!(sink.n, 2, "the record with x = -1 is dropped");
    assert!(sink.rows[2..].iter().all(|e| *e == SENTINEL), "AEDAT4_MUST_WRITE_ONLY_THE_SLOTS_IT_COMMITS: {:?}", &sink.rows[2..4]);
}
