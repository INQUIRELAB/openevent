use std::path::PathBuf;
use unievent_evidence::{Cause, Count, Note, Unit};
use unievent_raw::RawReader;

const HEADER: &[u8] = b"% evt 3.0\n% format EVT3;height=720;width=1280\n% event_vision_sdk_breaks sidecar\n% end\n";

fn recording(name: &str, words: &[u16], breaks: &str) -> (PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!("raw_complete_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let raw = dir.join("rec.raw");
    let mut file = HEADER.to_vec();
    file.extend(words.iter().flat_map(|w| w.to_le_bytes()));
    std::fs::write(&raw, &file).unwrap();
    let sha = unievent_raw::header_sha256(HEADER);
    let payload = 2 * words.len();
    std::fs::write(dir.join("rec.raw.breaks"), format!("% event-vision-sdk breaks 2\n% header_sha256 {sha}\n% payload_bytes {payload}\n% tail complete\n{breaks}% end\n")).unwrap();
    (dir, raw)
}

#[test]
fn a_complete_recording_with_a_recorded_end_reads_clean() {
    let (dir, raw) = recording("clean", &[0x0004, 0x2010, 0x2011, 0x8001, 0x0005, 0x2010, 0x2011, 0x8002], "");
    let (_, l) = RawReader::open(&raw).unwrap().read_all().unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    assert!(l.is_clean(), "COMPLETE_RECORDED_FILE_READS_CLEAN: {}", l.to_json());
    assert!(l.notes().contains(&Note::BeforeFirstTimeBase { words: 3, events: Count::at_least(Unit::Events, 2) }), "PREFIX_IS_A_NOTE: {:?}", l.notes());
    assert!(l.notes().contains(&Note::EndRecorded { payload_bytes: 16 }), "END_IS_A_NOTE: {:?}", l.notes());
}

#[test]
fn words_before_the_base_after_a_break_stay_a_loss() {
    let (dir, raw) = recording("break", &[0x8001, 0x0005, 0x2010, 0x2011, 0x2012, 0x8002, 0x0006, 0x2013], "offset=6 bytes=128 packets=unknown\n");
    let (_, l) = RawReader::open(&raw).unwrap().read_all().unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    let before = l.records().into_iter().find(|r| r.cause == Cause::BeforeTimeBase).expect("BREAK_PREFIX_IS_A_LOSS");
    assert_eq!(before.words, 2);
    assert!(!l.notes().iter().any(|n| matches!(n, Note::BeforeFirstTimeBase { .. })), "NO_FIRST_PREFIX: {:?}", l.notes());
    assert!(!l.is_clean());
}

#[test]
fn a_bare_file_keeps_its_unprovable_end() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../unievent-backend-genx320/fixtures/hand_wave2_slice.raw");
    let (_, l) = RawReader::open(path).unwrap().read_all().unwrap();
    assert!(!l.records().iter().any(|r| r.cause == Cause::BeforeTimeBase), "SLICE_PREFIX_NOT_A_LOSS: {}", l.to_json());
    assert!(l.notes().iter().any(|n| matches!(n, Note::BeforeFirstTimeBase { words, .. } if *words > 0)));
    assert!(!l.is_clean(), "AN_UNRECORDED_END_IS_NOT_PROVEN");
}
