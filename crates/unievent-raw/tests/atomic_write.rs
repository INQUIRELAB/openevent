use unievent_raw::{FormatSpec, write_raw};
use unievent_stream::EventBatch;
use unievent_core::Geometry;
#[test]
fn today_raw_write_replaces_existing_file_without_truncating_links() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-raw-atomic-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let original = dir.join("original.raw");
    let destination = dir.join("destination.raw");
    std::fs::write(&original, b"old recording").unwrap();
    std::fs::hard_link(&original, &destination).unwrap();
    let mut batch = EventBatch::new(Geometry::new(4, 4));
    batch.push(1, 2, 1, 10);
    let spec = FormatSpec::parse("EVT3;width=4;height=4").unwrap();
    write_raw(&destination, &spec, &batch.as_slice(), &[]).unwrap();
    assert_eq!(std::fs::read(&original).unwrap(), b"old recording", "RAW write truncated an existing inode");
    let (decoded, _) = unievent_raw::RawReader::open(&destination).unwrap().read_all().unwrap();
    assert_eq!(decoded.len(), 1);
    let blocked = dir.join("directory");
    std::fs::create_dir(&blocked).unwrap();
    assert!(write_raw(&blocked, &spec, &batch.as_slice(), &[]).is_err());
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 3, "failed replacement leaked a temporary file");
    std::fs::remove_dir_all(dir).unwrap();
}
