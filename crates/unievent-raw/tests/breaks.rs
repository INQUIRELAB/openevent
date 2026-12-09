use std::path::PathBuf;
use unievent_core::{Sink, Timestamp};
use unievent_evidence::{Cause, Stage};
use unievent_raw::{RawHeader, RawReader};

#[derive(Default)]
struct N(u64);

impl Sink for N {
    fn cd(&mut self, _: u16, _: u16, _: u8, _: Timestamp) {
        self.0 += 1;
    }
    fn cd_vector(&mut self, _: u16, _: u16, _: u8, _: Timestamp, mask: u32) {
        self.0 += u64::from(mask.count_ones());
    }
    fn trigger(&mut self, _: Timestamp, _: u8, _: bool) {}
    fn others(&mut self, _: Timestamp, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

pub fn broken_file() -> Vec<u8> {
    let words: [u16; 8] = [0x8001, 0x0005, 0x2010, 0x2011, 0x2012, 0x8002, 0x0006, 0x2013];
    let mut file = b"% evt 3.0\n% format EVT3;height=720;width=1280\n% event_vision_sdk_breaks sidecar\n% end\n".to_vec();
    file.extend(words.iter().flat_map(|w| w.to_le_bytes()));
    file
}

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("event_vision_sdk_breaks_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn decoded(path: &std::path::Path) -> (u64, unievent_evidence::LossLedger) {
    let mut r = RawReader::open(path).unwrap();
    let mut n = N::default();
    r.decode_all(&mut n).unwrap();
    (n.0, r.ledger())
}

#[test]
fn a_breaks_sidecar_restarts_the_decoder_at_each_loss_boundary() {
    let d = dir("restart");
    let raw = d.join("cut.raw");
    let file = broken_file();
    std::fs::write(&raw, &file).unwrap();
    let head = RawHeader::read(&mut &file[..]).unwrap().header_bytes as usize;
    let sha = unievent_raw::header_sha256(&file[..head]);
    let sidecar = format!("% event-vision-sdk breaks 2\n% header_sha256 {sha}\n% payload_bytes {}\n% tail complete\noffset=6 bytes=128 packets=unknown\n% end\n", file.len() - head);
    std::fs::write(d.join("cut.raw.breaks"), sidecar).unwrap();
    let (events, ledger) = decoded(&raw);
    assert_eq!(events, 2, "RAW_BREAK_MUST_RESTART_THE_DECODER: {}", ledger.to_json());
    assert!(
        ledger.records().iter().any(|r| r.stage == Stage::Transport && r.cause == Cause::QueueOverflow && r.bytes == 128 && r.first_offset == Some(6)),
        "RAW_BREAK_MUST_REACH_THE_LEDGER: {}",
        ledger.to_json()
    );
    assert!(ledger.records().iter().any(|r| r.cause == Cause::BeforeTimeBase && r.words == 2), "{}", ledger.to_json());
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn a_declared_breaks_sidecar_that_is_missing_is_refused_never_a_clean_read() {
    let d = dir("missing");
    let raw = d.join("cut.raw");
    std::fs::write(&raw, broken_file()).unwrap();
    let opened = RawReader::open(&raw).map(|_| ());
    std::fs::remove_dir_all(&d).unwrap();
    assert!(matches!(opened, Err(unievent_raw::RawError::Breaks(_))), "RAW_MISSING_BREAKS_SIDECAR_MUST_BE_REFUSED: {opened:?}");
}
