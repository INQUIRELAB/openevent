use unievent_core::Geometry;
use unievent_evt::TimeBase;
use unievent_raw::RawReader;
use unievent_stream::{EventBatch, SoaSink};

fn read(path: &std::path::Path, workers: usize) -> (Vec<(u16, u16, u8, i64)>, String, usize) {
    let mut reader = RawReader::open_with(path, TimeBase::FirstTimeHigh).unwrap().with_workers(workers);
    let mut batch = EventBatch::new(Geometry::new(640, 480));
    reader.decode_all(&mut SoaSink::new(&mut batch)).unwrap();
    let rows = (0..batch.len()).map(|i| (batch.x()[i], batch.y()[i], batch.p()[i], batch.t()[i])).collect();
    (rows, reader.ledger().to_json(), reader.parallel_ranges())
}

#[test]
fn today_raw_file_too_small_to_share_decodes_serially_with_workers() {
    let dir = std::env::temp_dir().join(format!("event_vision_sdk_small_parallel_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("small.raw");
    let mut bytes = b"% format EVT2;width=640;height=480\n% end\n".to_vec();
    for i in 0..60_000u32 {
        let w = if i % 50 == 0 { 0x8000_0000 | (i / 50) } else { (i % 2) << 28 | (i % 63) << 22 | (i % 640) << 11 | (i % 480) };
        bytes.extend(w.to_le_bytes());
    }
    std::fs::write(&path, bytes).unwrap();
    let serial = read(&path, 1);
    assert!(serial.0.len() > 50_000);
    for workers in [2, 4, 16] {
        let shared = read(&path, workers);
        assert_eq!((&shared.0, &shared.1), (&serial.0, &serial.1), "{workers} workers changed the events or the ledger");
        assert_eq!(shared.2, 0, "RAW_ONE_PARTICIPANT_MUST_DECODE_SERIALLY ({workers} workers)");
    }
    std::fs::remove_dir_all(dir).unwrap();
}
