use std::io::Cursor;
use std::path::PathBuf;
use unievent_evidence::{Cause, LossLedger};
use unievent_evt::TimeBase;
use unievent_raw::RawReader;

fn prefix(name: &str, payload: usize) -> Option<(Vec<u8>, usize)> {
    let root = PathBuf::from(std::env::var("EVENT_VISION_SDK_OPENEB_REF").unwrap_or_default());
    let bytes = std::fs::read(root.join("data").join(name)).ok()?;
    let mut at = 0;
    while bytes[at] == b'%' {
        at += bytes[at..].iter().position(|&b| b == b'\n').unwrap() + 1;
    }
    Some((bytes[..at + payload].to_vec(), at))
}

fn read(bytes: &[u8]) -> (usize, LossLedger) {
    let (batch, ledger) = RawReader::new(Cursor::new(bytes), TimeBase::Absolute).unwrap().read_all().unwrap();
    (batch.t().len(), ledger)
}

fn check(name: &str, word: usize, payload: usize) {
    let Some((bytes, header)) = prefix(name, payload) else {
        eprintln!("NOT RUN: data/{name} not under EVENT_VISION_SDK_OPENEB_REF");
        return;
    };
    let mut lost_some = 0;
    for w in (payload / word - 400)..(payload / word) {
        let whole = header + w * word;
        let (full, _) = read(&bytes[..whole + word]);
        for part in 1..word {
            let (n, ledger) = read(&bytes[..whole + part]);
            let truth = (full - n) as u64;
            let r = ledger.records().into_iter().find(|r| r.cause == Cause::TruncatedStream).expect("a cut word is recorded");
            let hi = r.events.hi().expect("a cut tail has a finite upper bound");
            assert!(r.events.lo() <= truth && truth <= hi, "{name} word {w} part {part}: lost {truth} outside {:?}", r.events);
            lost_some += (truth > 0) as u32;
        }
    }
    assert!(lost_some > 0, "{name}: no cut lost an event, so the bound was never tested");
}

#[test]
fn a_cut_evt3_tail_lies_inside_its_finite_bound() {
    check("pedestrians.raw", 2, 1 << 18);
}

#[test]
fn a_cut_evt2_tail_lies_inside_its_finite_bound() {
    check("80_balls.raw", 4, 1 << 18);
}

#[test]
fn a_cut_dat_record_is_one_event_exactly() {
    let mut b = b"% Data file containing CD events.\n% Version 2\n% Height 480\n% Width 640\n".to_vec();
    b.extend_from_slice(&[0x0C, 8]);
    for i in 0..10u64 {
        b.extend_from_slice(&(100 * i | (i % 640) << 32 | (i % 480) << 46 | (i % 2) << 60).to_le_bytes());
    }
    for part in 1..8 {
        let cut = &b[..b.len() - 8 + part];
        let (batch, ledger) = unievent_raw::dat::DatReader::new(Cursor::new(cut)).unwrap().read_all().unwrap();
        assert_eq!(batch.t().len(), 9);
        let r = ledger.records().into_iter().find(|r| r.cause == Cause::TruncatedStream).expect("a cut record is recorded");
        assert_eq!((r.events.lo(), r.events.hi()), (1, Some(1)), "part {part}: {}", ledger.to_json());
    }
}
