use std::io::Cursor;
use std::path::PathBuf;
use unievent_aedat::Aedat4Reader;
use unievent_evidence::{Cause, LossLedger, LossRecord, Stage};

fn load(name: &str) -> Option<Vec<u8>> {
    let root = PathBuf::from(std::env::var("EVENT_VISION_SDK_OPENEB_REF").unwrap_or_default());
    std::fs::read(root.join("data_extra/aedat4").join(name)).ok()
}

fn read(bytes: &[u8]) -> (usize, LossLedger) {
    let (batch, ledger) = Aedat4Reader::new(Cursor::new(bytes.to_vec())).expect("a cut AEDAT4 file opens").read_all(None).expect("a cut AEDAT4 file reads");
    (batch.t().len(), ledger)
}

fn cut(ledger: &LossLedger) -> LossRecord {
    ledger.records().into_iter().find(|r| r.stage == Stage::Io && r.cause == Cause::TruncatedStream).unwrap_or_else(|| panic!("the cut is recorded: {}", ledger.to_json()))
}

fn check(name: &str, finite: bool) {
    let Some(whole) = load(name) else {
        eprintln!("NOT RUN: data_extra/aedat4/{name} not under EVENT_VISION_SDK_OPENEB_REF");
        return;
    };
    let packets = Aedat4Reader::new(Cursor::new(whole.clone())).unwrap().packets.clone();
    for k in [1, packets.len() / 2, packets.len() - 1] {
        let (start, end) = (packets[k].offset - 8, packets[k].offset + packets[k].size as u64);
        let (before, _) = read(&whole[..start as usize]);
        let (through, _) = read(&whole[..end as usize]);
        let truth = (through - before) as u64;
        assert!(truth > 0, "{name} packet {k} holds events");
        for at in [start + 30, (start + end) / 2, end - 1] {
            let (n, ledger) = read(&whole[..at as usize]);
            assert_eq!(n, before, "{name} cut at {at}: the whole packets before the cut are returned");
            let e = cut(&ledger).events;
            assert_eq!(e.hi().is_some(), finite, "{name} cut at {at}: {e:?}");
            assert!(e.lo() <= truth && e.hi().is_none_or(|hi| truth <= hi), "{name} cut at {at}: lost {truth} outside {e:?}");
        }
    }
    let table = packets.iter().map(|p| p.offset + p.size as u64).max().unwrap();
    let (n, ledger) = read(&whole[..(table as usize + whole.len()) / 2]);
    assert_eq!(n, read(&whole).0, "{name}: a cut inside the table keeps every packet");
    let e = cut(&ledger).events;
    assert_eq!((e.lo(), e.hi()), (0, Some(0)), "{name}: a cut table holds no event");
}

#[test]
fn a_cut_uncompressed_packet_has_a_finite_bound() {
    check("sparklers_NONE.aedat4", true);
}

#[test]
fn a_cut_zstd_packet_with_its_content_size_has_a_finite_bound() {
    check("sparklers_ZSTD.aedat4", true);
}

#[test]
fn a_cut_lz4_packet_without_its_content_size_stays_unbounded() {
    check("sparklers_LZ4.aedat4", false);
}
