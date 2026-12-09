use unievent_core::Geometry;
use unievent_stream::EventBatch;
use unievent_raw::{write_raw, FormatSpec};

#[test]
fn today_raw_reserved_headers_are_rejected_without_touching_destination() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-headers-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("out.raw");
    let spec = FormatSpec::parse("EVT3;width=4;height=4").unwrap();
    let mut batch = EventBatch::new(Geometry::new(4, 4));
    batch.push(0, 0, 1, 0);
    for key in ["evt", "format", "geometry", "endianness", "format\n% evt", "end"] {
        std::fs::write(&path, b"keep").unwrap();
        let result = write_raw(&path, &spec, &batch.as_slice(), &[(key, "EVT2")]);
        assert!(result.is_err(), "reserved/header-injection key {key:?} accepted");
        assert_eq!(std::fs::read(&path).unwrap(), b"keep");
    }
    assert!(write_raw(&path, &spec, &batch.as_slice(), &[("serial", "abc\n% format EVT2")]).is_err());
    write_raw(&path, &spec, &batch.as_slice(), &[("serial", "abc")]).unwrap();
    let (decoded, _) = unievent_raw::RawReader::open(&path).unwrap().read_all().unwrap();
    assert_eq!(decoded.len(), 1);
    std::fs::remove_dir_all(dir).unwrap();
}
