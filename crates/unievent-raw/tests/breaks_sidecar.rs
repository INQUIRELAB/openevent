use std::path::PathBuf;
use unievent_core::{Sink, Timestamp};
use unievent_raw::RawReader;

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

const HEADER: &[u8] = b"% evt 3.0\n% format EVT3;height=720;width=1280\n% event_vision_sdk_breaks sidecar\n% end\n";
const WORDS: [u16; 8] = [0x8001, 0x0005, 0x2010, 0x2011, 0x2012, 0x8002, 0x0006, 0x2013];

fn recording(name: &str, sidecar: Option<String>) -> (PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!("raw_breaks_sidecar_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let raw = dir.join("drop.raw");
    let mut file = HEADER.to_vec();
    file.extend(WORDS.iter().flat_map(|w| w.to_le_bytes()));
    std::fs::write(&raw, &file).unwrap();
    if let Some(s) = sidecar {
        std::fs::write(dir.join("drop.raw.breaks"), s).unwrap();
    }
    (dir, raw)
}

fn sidecar(sha: &str, payload: u64) -> String {
    format!("% event-vision-sdk breaks 2\n% header_sha256 {sha}\n% payload_bytes {payload}\n% tail complete\noffset=6 bytes=128 packets=unknown\n% end\n")
}

#[test]
fn a_recording_whose_declared_sidecar_is_missing_is_refused() {
    let (dir, raw) = recording("missing", None);
    let opened = RawReader::open(&raw).map(|mut r| r.decode_all(&mut N::default()));
    std::fs::remove_dir_all(dir).unwrap();
    assert!(!matches!(opened, Ok(Ok(()))), "RAW_MUST_REFUSE_A_MISSING_BREAKS_SIDECAR: {opened:?}");
}

#[test]
fn a_sidecar_of_another_recording_is_refused() {
    let other = "0".repeat(64);
    let (dir, raw) = recording("swapped", Some(sidecar(&other, 16)));
    let opened = RawReader::open(&raw).map(|mut r| r.decode_all(&mut N::default()));
    let (dir2, raw2) = recording("short", Some(sidecar(&unievent_raw::header_sha256(HEADER), 14)));
    let short = RawReader::open(&raw2).map(|mut r| r.decode_all(&mut N::default()));
    std::fs::remove_dir_all(dir).unwrap();
    std::fs::remove_dir_all(dir2).unwrap();
    assert!(!matches!(opened, Ok(Ok(()))), "RAW_MUST_REFUSE_A_SIDECAR_OF_ANOTHER_HEADER: {opened:?}");
    assert!(!matches!(short, Ok(Ok(()))), "RAW_MUST_REFUSE_A_SIDECAR_OF_ANOTHER_PAYLOAD_LENGTH: {short:?}");
}

#[test]
fn a_bound_sidecar_restarts_the_decoder_at_each_break() {
    let (dir, raw) = recording("bound", Some(sidecar(&unievent_raw::header_sha256(HEADER), 16)));
    let mut r = RawReader::open(&raw).unwrap();
    let mut n = N::default();
    r.decode_all(&mut n).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    assert_eq!(n.0, 2, "RAW_MUST_RESTART_AT_A_BOUND_BREAK");
}

#[test]
fn a_pathless_reader_refuses_to_decode_across_unknown_boundaries() {
    let mut file = HEADER.to_vec();
    file.extend(WORDS.iter().flat_map(|w| w.to_le_bytes()));
    let mut r = RawReader::new(&file[..], unievent_evt::TimeBase::FirstTimeHigh).unwrap();
    let got = r.decode_all(&mut N::default());
    assert!(got.is_err(), "RAW_PATHLESS_READ_MUST_REFUSE_DECLARED_BREAKS: {got:?}");
}

#[test]
fn a_converted_file_keeps_the_loss_ledger_of_its_input() {
    let dir = std::env::temp_dir().join(format!("raw_input_ledger_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("converted.raw");
    let mut batch = unievent_stream::EventBatch::new(unievent_core::Geometry::new(1280, 720));
    batch.push(1, 2, 1, 100);
    let spec = unievent_raw::FormatSpec { format: unievent_evt::EvtFormat::Evt3, geometry: Some(unievent_core::Geometry::new(1280, 720)), word_order: Default::default() };
    let ledger = r#"{"records":[{"stage":"Transport","cause":"QueueOverflow","frames":0,"packets":0,"words":0,"bytes":128,"events":0,"events_hi":null,"events_kind":"at_least","first_offset":6}],"anomalies":[]}"#;
    unievent_raw::write_raw(&path, &spec, &batch.as_slice(), &[("input_loss_ledger", ledger)]).unwrap();
    let (_, read) = RawReader::open(&path).unwrap().read_all().unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    assert!(!read.is_clean_except_declared(), "RAW_MUST_IMPORT_THE_INPUT_LOSS_LEDGER: {}", read.to_json());
}

#[test]
fn a_v2_sidecar_keeps_exact_break_events_beside_its_payload_identity() {
    use unievent_evidence::{Cause, Count, Stage, Unit};
    use unievent_raw::{read_breaks, write_breaks, Break, Sidecar};
    let breaks = vec![Break { offset: 6, bytes: Some(128), packets: None, events: Some(37) }, Break { offset: 12, bytes: Some(4), packets: None, events: None }];
    let s = Sidecar { header_sha256: unievent_raw::header_sha256(HEADER), payload_bytes: 16, breaks: breaks.clone(), tail_uncertain: false, stopping_tail: Vec::new() };
    let mut text = Vec::new();
    write_breaks(&mut text, &s).unwrap();
    let text = String::from_utf8(text).unwrap();
    assert!(text.starts_with("% event-vision-sdk breaks 2\n") && text.contains("offset=6 bytes=128 packets=unknown events=37\n"), "SIDECAR_V2_MUST_WRITE_BREAK_EVENTS: {text}");
    let back = read_breaks(&text).unwrap();
    assert_eq!((back.breaks, back.header_sha256, back.payload_bytes), (breaks.clone(), s.header_sha256.clone(), 16), "SIDECAR_V2_MUST_READ_BREAK_EVENTS");
    let mut one = Vec::new();
    write_breaks(&mut one, &Sidecar { breaks: breaks[..1].to_vec(), ..s }).unwrap();
    let (dir, raw) = recording("events", Some(String::from_utf8(one).unwrap()));
    let (_, ledger) = RawReader::open(&raw).unwrap().read_all().unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    let drops: Vec<_> = ledger.records().into_iter().filter(|r| (r.stage, r.cause) == (Stage::Transport, Cause::QueueOverflow)).map(|r| (r.bytes, r.events)).collect();
    assert_eq!(drops, [(128, Count::exact(Unit::Events, 37))], "RAW_MUST_READ_A_BREAKS_EVENT_COUNT_EXACTLY");
}
