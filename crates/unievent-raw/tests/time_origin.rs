use unievent_core::Geometry;
use unievent_evt::{EvtFormat, WordOrder};
use unievent_raw::{write_raw, FormatSpec, RawReader};
use unievent_stream::EventBatch;

#[test]
fn today_a_raw_written_from_events_reads_back_with_the_default_time_base() {
    let g = Geometry::new(320, 240);
    let dir = std::env::temp_dir().join(format!("event_vision_sdk_time_origin_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for times in [vec![5_000_123i64, 5_000_200, 7_123_456], vec![70, 135, 4_200], vec![0, 64, 9_000], vec![(1i64 << 34) + 5, (1i64 << 34) + 900]] {
        let mut ev = EventBatch::new(g);
        for (i, &t) in times.iter().enumerate() {
            ev.push(10 + i as u16, 20, (i % 2) as u8, t);
        }
        for (format, word_order) in [(EvtFormat::Evt2, WordOrder::Native), (EvtFormat::Evt21, WordOrder::Native), (EvtFormat::Evt21, WordOrder::Legacy), (EvtFormat::Evt3, WordOrder::Native)] {
            if format == EvtFormat::Evt3 && times[0] >= 1 << 34 {
                continue;
            }
            let path = dir.join(format!("{format:?}_{word_order:?}.raw"));
            write_raw(&path, &FormatSpec { format, geometry: Some(g), word_order }, &ev.as_slice(), &[]).unwrap();
            let (got, _) = RawReader::open(&path).unwrap().read_all().unwrap();
            assert_eq!((got.t(), got.x()), (ev.t(), ev.x()), "RAW_FROM_EVENTS_READS_BACK_EQUAL {format:?} {word_order:?} {times:?}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
