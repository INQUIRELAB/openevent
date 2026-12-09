use unievent_core::Geometry;
use unievent_evt::TimeBase;
use unievent_raw::{write_raw, FormatSpec, RawReader};
use unievent_stream::EventBatch;

#[test]
fn evt3_write_past_2_pow_24_us_refuses_or_reads_back_exact() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-evt3-t24-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("late.raw");
    let spec = FormatSpec::parse("EVT3;width=4;height=4").unwrap();
    let t0 = 913_716_224;
    let mut batch = EventBatch::new(Geometry::new(4, 4));
    batch.push(1, 2, 1, t0);
    batch.push(3, 1, 0, t0 + 10);
    if write_raw(&path, &spec, &batch.as_slice(), &[]).is_ok() {
        let (back, _) = RawReader::open_with(&path, TimeBase::Absolute).unwrap().read_all().unwrap();
        assert_eq!(back.t(), &[t0, t0 + 10], "EVT3 write accepted a first time >= 2^24 us and read back other times");
    }
    std::fs::remove_dir_all(dir).unwrap();
}
