//! Recorder admission follows a declared source workload before the archive is created.
use std::io;
use unievent_contract::*;
use unievent_core::{BootId, StreamId, Unit};
use unievent_record::{need, recover, Body, CloseReason, Mode, OpenError, Probe, Recorder, Settings, SourceRates, StorageDecl};

struct Fast;
impl Probe for Fast {
    fn elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::from_nanos(1) }
    fn write_all(&mut self, _: &[u8]) -> io::Result<()> { Ok(()) }
    fn sync_data(&mut self) -> io::Result<()> { Ok(()) }
}
struct Slow;
impl Probe for Slow {
    fn elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::from_millis(5) }
    fn write_all(&mut self, _: &[u8]) -> io::Result<()> { Ok(()) }
    fn sync_data(&mut self) -> io::Result<()> { Ok(()) }
}
fn source() -> BackendContract<'static> {
    BackendContract {
        identity: Identity { stream: StreamId(1), boot: BootId(1), sensor: "declared-source", serial: None, versions: &[] },
        acquisition: Acquisition { boundary: Boundary::ReceiverFrames, format: "opaque", preservation: Preservation::ByteExact, aux: &[] },
        observation: Observation { counters: &[], blind_spots: &[] },
        clock: ClockContract { tick_hz: 0, epochs: &[], lateness: None, host_stamps: None },
        configuration: &[],
        resources: Resources { max_rate: Some((100, Unit::Packets)), scratch: &[], bus: "test", memory: "owned", max_packet: 4096 },
        integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
    }
}
fn source_settings(source: &BackendContract<'_>) -> Settings {
    Settings::for_source_rates(source, SourceRates { frame_ceiling: 100, byte_ceiling: 409600 }).unwrap()
}
#[test]
fn default_open_requires_declared_rates() {
    let mut settings = Settings::default(); settings.storage.probe_bytes = 4096;
    let result = Recorder::open(Vec::new(), settings, &mut Fast, [1; 16], 0, 0);
    let message = match result { Err(e) => e.to_string(), Ok(_) => String::new() };
    assert!(message.contains("frame_ceiling") && message.contains("byte_ceiling") && message.contains("source"), "source-less defaults did not explain which rates to declare: {message}");
}
#[test]
fn default_path_refusal_leaves_no_archive() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("capture.mcap");
    let mut settings = Settings::default(); settings.storage.probe_bytes = 4096;
    let result = Recorder::open_file(&path, settings, [1; 16], 0, 0);
    let message = match result { Err(e) => e.to_string(), Ok(_) => String::new() };
    assert!(message.contains("frame_ceiling") && message.contains("byte_ceiling"), "path open admitted undeclared defaults or gave the wrong refusal: {message}");
    assert!(!path.exists(), "source-less refused open left an archive");
    assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 0);
}
#[test]
fn declared_small_source_fits_a_disk_below_the_legacy_default() {
    let _runtime = unievent_record::seam::deterministic();
    let contract = source();
    let mut settings = source_settings(&contract); settings.storage.probe_bytes = 64 << 10;
    let result = Recorder::open(Vec::new(), settings, &mut Slow, [1; 16], 0, 0);
    assert!(result.is_ok(), "default recorder rejected a disk that fits the declared 100 packets/s at 4096 bytes: {}", result.err().map(|e| e.to_string()).unwrap_or_default());
    // A separate open publishes the same declaration, matching the normal public initialization sequence.
    let mut settings = source_settings(&contract); settings.storage.probe_bytes = 64 << 10;
    let mut recorder = Recorder::open(Vec::new(), settings, &mut Slow, [1; 16], 0, 0).unwrap();
    recorder.source(&contract, 0).unwrap();
}

#[test]
fn source_metadata_records_the_complete_twofold_requirement() {
    let _runtime = unievent_record::seam::deterministic();
    let contract = source();
    let mut settings = source_settings(&contract); settings.storage.probe_bytes = 4096;
    let expected = need(&settings.storage, 9) * 2;
    let mut recorder = Recorder::open(Vec::new(), settings, &mut Fast, [1; 16], 0, 0).unwrap();
    recorder.source(&contract, 0).unwrap();
    let (archive, _) = recorder.close(CloseReason::Stop, 1).unwrap();
    let recovered = recover(&archive, Mode::Strict, &[], &[]).unwrap();
    let storage = recovered.records.iter().find_map(|r| match &r.body {
        Body::Meta { name, map } if name == "event_vision_sdk.session" => Some(serde_json::from_str::<serde_json::Value>(&map["storage"]).unwrap()),
        _ => None,
    }).unwrap();
    assert_eq!(storage["frame_ceiling"], "100");
    assert_eq!(storage["byte_ceiling"], "409600");
    assert_eq!(storage["evidence_ceiling"], "1048576");
    assert_eq!(storage["ratio"], "1");
    assert_eq!(storage["rate_margin"], "2");
    assert_eq!(storage["need"], expected.to_string(), "persisted need omitted the complete twofold margin");
}
#[test]
fn byte_declared_source_uses_its_declared_frame_frequency() {
    let _runtime = unievent_record::seam::deterministic();
    struct CameraDisk;
    impl Probe for CameraDisk {
        fn elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::from_secs_f64((16 << 20) as f64 / 298_000_000.0) }
        fn write_all(&mut self, _: &[u8]) -> io::Result<()> { Ok(()) }
        fn sync_data(&mut self) -> io::Result<()> { Ok(()) }
    }
    let mut contract = source(); contract.resources.max_rate = Some((80_000_000, Unit::Bytes));
    contract.resources.max_packet = 128 << 10;
    let mut settings = Settings::for_source_rates(&contract, SourceRates { frame_ceiling: 1000, byte_ceiling: 80_000_000 }).unwrap();
    settings.storage.probe_bytes = 16 << 20;
    let required = 2 * need(&settings.storage, 9);
    let result = Recorder::open(Vec::new(), settings, &mut CameraDisk, [1; 16], 0, 0);
    assert!(result.is_ok(), "camera byte rate plus declared frame rate should fit a 298 MB/s disk with full 2x margin ({required} B/s): {:?}", result.err());
}
#[test]
fn admitted_rate_never_substitutes_for_total_acquisition_rates() {
    let mut contract = source();
    for rate in [None, Some((1, Unit::Bytes)), Some((1, Unit::Words)), Some((1, Unit::Events)), Some((1, Unit::Frames)), Some((1, Unit::Packets))] {
        contract.resources.max_rate = rate;
        let settings = source_settings(&contract);
        assert!(settings.storage.frame_ceiling == 100 && settings.storage.byte_ceiling == 409600 && settings.rate_margin == 2, "admitted-only max_rate changed total acquisition declaration: {settings:?}");
    }
}
#[test]
fn source_defaults_refuse_zero_and_overflowing_rates() {
    let mut contract = source();
    for max_packet in [0, 83] {
        contract.resources.max_packet = max_packet;
        assert!(Settings::for_source_rates(&contract, SourceRates { frame_ceiling: 100, byte_ceiling: 409600 }).is_err(), "invalid full-wire packet maximum accepted: {max_packet}");
    }
    contract = source();
    for (frames, bytes) in [(0, 1), (1, 0), (u64::MAX, 1), (1, u64::MAX)] {
        assert!(Settings::for_source_rates(&contract, SourceRates { frame_ceiling: frames, byte_ceiling: bytes }).is_err(), "invalid explicit source rates accepted: {frames}, {bytes}");
    }
}
#[test]
fn explicit_storage_declaration_retains_legacy_values_and_admission() {
    let _runtime = unievent_record::seam::deterministic();
    let mut settings = Settings { storage: StorageDecl::default(), ..Settings::default() };
    settings.storage.probe_bytes = 4096;
    assert_eq!(settings.rate_margin, 1);
    assert_eq!(settings.storage.frame_ceiling, 65_536);
    assert_eq!(settings.storage.byte_ceiling, 256 << 20);
    let expected_need = need(&settings.storage, 9);
    match Recorder::open(Vec::new(), settings, &mut Fast, [1; 16], 0, 0) {
        Ok(recorder) => assert!(expected_need as f64 <= 0.9 * recorder.rate() as f64, "explicit storage admitted above its legacy measured-rate threshold: need {expected_need}, rate {}", recorder.rate()),
        Err(OpenError::Envelope { need, rate }) => assert!(need == expected_need && need as f64 > 0.9 * rate as f64, "explicit storage refused with a different requirement or threshold: expected {expected_need}, need {need}, rate {rate}"),
        Err(error) => panic!("explicit StorageDecl was not handled by legacy admission: {error}"),
    }
}
#[test]
fn zero_margin_never_disables_admission() {
    let mut settings = source_settings(&source()); settings.rate_margin = 0;
    let result = Recorder::open(Vec::new(), settings, &mut Fast, [1; 16], 0, 0);
    assert!(matches!(result, Err(OpenError::Io(ref e)) if e.kind() == io::ErrorKind::InvalidInput), "zero rate margin disabled admission: {:?}", result.map(|r| r.rate()));
}

#[test]
fn explicit_storage_metadata_omits_source_margin() {
    let _runtime = unievent_record::seam::deterministic();
    let declaration = StorageDecl { probe_bytes: 4096, frame_ceiling: 1, byte_ceiling: 1, evidence_ceiling: 0, ratio: 1.0 };
    let expected_need = need(&declaration, 9);
    let settings = Settings { storage: declaration, ..Settings::default() };
    let recorder = Recorder::open(Vec::new(), settings, &mut Fast, [1; 16], 0, 0).unwrap();
    let (archive, _) = recorder.close(CloseReason::Stop, 1).unwrap();
    let recovered = recover(&archive, Mode::Strict, &[], &[]).unwrap();
    let storage = recovered.records.iter().find_map(|record| match &record.body {
        Body::Meta { name, map } if name == "event_vision_sdk.session" => Some(serde_json::from_str::<serde_json::Value>(&map["storage"]).unwrap()),
        _ => None,
    }).unwrap();
    assert!(storage.get("rate_margin").is_none(), "explicit StorageDecl changed legacy storage metadata: {storage}");
    assert_eq!(storage["need"], expected_need.to_string(), "explicit storage changed the legacy onefold requirement");
    assert_eq!(storage.as_object().unwrap().len(), 7, "explicit storage changed the legacy JSON field set");
}
