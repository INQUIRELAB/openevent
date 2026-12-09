use std::path::PathBuf;
use unievent_core::{ClockEpoch, Sink, Timestamp};
use unievent_evidence::LossLedger;
use unievent_evt::TimeBase;
use unievent_raw::RawReader;

const TIME_LOW_REPEAT: &str = "evt3_time_low_repeat";
const SHORT_GAP_LOSS: &str = "evt3_short_gap_loss";

struct Drop;

impl Sink for Drop {
    fn cd_vector(&mut self, _: u16, _: u16, _: u8, _: Timestamp, _: u32) {}
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {}
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: ClockEpoch, _: Timestamp) {}
    fn flush(&mut self) {}
}

fn fixture(root: String, rel: &str) -> Option<PathBuf> {
    let p = PathBuf::from(root).join(rel);
    if p.exists() {
        Some(p)
    } else {
        eprintln!("NOT RUN: {} not found", p.display());
        None
    }
}

fn damaged(name: &str) -> Option<PathBuf> {
    fixture(std::env::var("EVENT_VISION_SDK_FIX_DIR").unwrap_or_default(), name)
}

fn intact(name: &str) -> Option<PathBuf> {
    fixture(std::env::var("EVENT_VISION_SDK_OPENEB_REF").unwrap_or_default(), name)
}

fn lamp(name: &str) -> Option<PathBuf> {
    fixture(std::env::var("EVENT_VISION_SDK_IMX636_DIR").unwrap_or_default(), name)
}

fn ledger(p: &PathBuf) -> LossLedger {
    let mut r = RawReader::open_with(p, TimeBase::Absolute).unwrap();
    r.decode_all(&mut Drop).unwrap();
    r.ledger()
}

fn anomaly(l: &LossLedger, name: &str) -> u64 {
    l.anomalies().iter().filter(|a| a.1 == name).map(|a| a.2).sum()
}

fn site(l: &LossLedger, name: &str) -> Option<(u64, u64)> {
    l.sites().iter().find(|s| &*s.name == name).map(|s| s.bytes)
}

#[test]
fn a_repeated_time_low_is_flagged_at_its_word_and_reads_unproven() {
    let Some(p) = damaged("lamp_ids~tflip1.raw") else { return };
    let l = ledger(&p);
    assert!(anomaly(&l, TIME_LOW_REPEAT) >= 1, "NO_REPEAT: {:?}", l.anomalies());
    let (lo, hi) = site(&l, TIME_LOW_REPEAT).unwrap_or_else(|| panic!("NO_SITE: {:?}", l.sites()));
    let at = 2 * 156_711_232u64;
    assert!(lo <= at + 4 && at <= hi + 4, "SITE_{lo}_{hi}_WORD_AT_{at}");
    assert!(l.is_unproven() && !l.is_clean(), "STATE: {:?}", l.state());
}

#[test]
fn a_dropped_block_is_flagged_as_a_short_gap_loss() {
    for name in ["lamp_ids~blk_drop0.raw", "lamp_ids~blk_drop1.raw", "laser~blk_drop0.raw"] {
        let Some(p) = damaged(name) else { continue };
        let l = ledger(&p);
        assert!(anomaly(&l, SHORT_GAP_LOSS) >= 1, "NO_GAP_{name}: {:?}", l.anomalies());
        assert!(site(&l, SHORT_GAP_LOSS).is_some(), "NO_SITE_{name}: {:?}", l.sites());
        assert!(l.is_unproven() && !l.is_clean(), "STATE_{name}: {:?}", l.state());
    }
}

#[test]
fn intact_evt3_files_carry_neither_anomaly() {
    let files = ["data/pedestrians.raw", "data/laser.raw"].map(intact).into_iter().chain([lamp("jetson_lamp10s.raw")]);
    for p in files {
        let Some(p) = p else { continue };
        let name = p.display();
        let l = ledger(&p);
        for a in [TIME_LOW_REPEAT, SHORT_GAP_LOSS] {
            assert_eq!(anomaly(&l, a), 0, "INTACT_{name}_{a}: {:?}", l.anomalies());
            assert!(site(&l, a).is_none(), "INTACT_{name}_{a}: {:?}", l.sites());
        }
    }
}
