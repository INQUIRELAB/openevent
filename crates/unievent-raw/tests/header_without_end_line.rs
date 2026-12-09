use unievent_core::Geometry;
use unievent_evt::TimeBase;
use unievent_raw::{write_raw, FormatSpec, RawReader};
use unievent_stream::EventBatch;

#[test]
fn payload_starting_with_percent_byte_is_not_read_as_header_when_end_line_is_absent() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-noend-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("noend.raw");
    let spec = FormatSpec::parse("EVT2;width=16;height=16").unwrap();
    let mut batch = EventBatch::new(Geometry::new(16, 16));
    for i in 0..50u16 {
        batch.push(i % 10, 0, 1, 2400 + 7 * i as i64);
    }
    write_raw(&path, &spec, &batch.as_slice(), &[]).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let at = bytes.windows(6).position(|w| w == b"% end\n").unwrap();
    let payload = unievent_evt::encode::encode_evt2(&batch.as_slice()).unwrap();
    assert_eq!(payload[0], 0x25, "the first payload byte must be 0x25 for this case");
    let stripped = [&bytes[..at], &payload[..]].concat();
    std::fs::write(&path, &stripped).unwrap();
    if let Ok(mut r) = RawReader::open_with(&path, TimeBase::Absolute) {
        if let Ok((events, ledger)) = r.read_all() {
            assert_eq!(events.len() as u64 + ledger.events_lost().lo(), 50, "events vanished without a ledger record: delivered {}", events.len());
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}
