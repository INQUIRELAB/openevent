use std::io::{BufReader, Cursor, ErrorKind};
use unievent_core::Geometry;
use unievent_evt::TimeBase;
use unievent_raw::{write_raw, FormatSpec, RawError, RawHeader, RawReader};
use unievent_stream::EventBatch;

#[test]
fn writers_refuse_a_header_value_with_a_control_character() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-header-text-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let spec = FormatSpec::parse("EVT2;width=4;height=4").unwrap();
    let mut batch = EventBatch::new(Geometry::new(4, 4));
    batch.push(1, 2, 1, 10);
    let refused = write_raw(dir.join("control.raw"), &spec, &batch.as_slice(), &[("note", "a\u{1}b")]);
    assert!(matches!(refused, Err(RawError::BadHeader(_))), "a control character in a header value must be refused: {refused:?}");
    let header = RawHeader { fields: vec![("note".into(), "a\u{7f}b".into())], ..RawHeader::default() };
    assert!(header.write(&mut Vec::new()).is_err(), "RawHeader::write must refuse a control character");
    let path = dir.join("text.raw");
    write_raw(&path, &spec, &batch.as_slice(), &[("converted_from", "/data/caf\u{e9}\tnight.raw")]).unwrap();
    let mut rd = RawReader::open_with(&path, TimeBase::Absolute).unwrap();
    assert_eq!(rd.header.get("converted_from"), Some("/data/caf\u{e9}\tnight.raw"), "a UTF-8 and tab header value must stay in the header");
    let (events, _) = rd.read_all().unwrap();
    assert_eq!((events.x(), events.t()), (&[1u16][..], &[10i64][..]));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn crlf_header_lines_parse_as_before() {
    let h = RawHeader::read(&mut Cursor::new(b"% evt 2.0\r\n% geometry 4x4\r\n% end\r\n".to_vec())).unwrap();
    assert_eq!((h.get("evt"), h.get("geometry"), h.header_bytes), (Some("2.0"), Some("4x4"), 34));
}

#[test]
fn a_percent_without_a_space_ends_the_header_and_stays_payload() {
    let mut r = BufReader::with_capacity(12, Cursor::new(b"% evt 2.0\n%abcdefgh\x01\x02rest".to_vec()));
    let h = RawHeader::read(&mut r).unwrap();
    assert_eq!((h.get("evt"), h.header_bytes), (Some("2.0"), 10), "a line starting with % and no space is payload");
    let mut rest = Vec::new();
    std::io::Read::read_to_end(&mut r, &mut rest).unwrap();
    assert_eq!(rest, b"%abcdefgh\x01\x02rest", "the payload must start at its % byte");
}

#[test]
fn a_percent_that_ends_a_read_buffer_is_refused_unless_a_space_follows() {
    let mut r = BufReader::with_capacity(11, Cursor::new(b"% evt 2.0\n%abc".to_vec()));
    let read = RawHeader::read(&mut r);
    assert!(matches!(&read, Err(e) if e.kind() == ErrorKind::InvalidData), "a consumed payload % must not pass as a header: {read:?}");
    let mut r = BufReader::with_capacity(11, Cursor::new(b"% evt 2.0\n% geometry 4x4\n% end\n".to_vec()));
    let h = RawHeader::read(&mut r).unwrap();
    assert_eq!((h.get("geometry"), h.header_bytes), (Some("4x4"), 31));
}

fn evt2_payload(n: u16, t0: i64) -> Vec<u8> {
    let mut batch = EventBatch::new(Geometry::new(16, 16));
    for i in 0..n {
        batch.push(i % 16, i % 7, (i % 2) as u8, t0 + 3 * i as i64);
    }
    unievent_evt::encode::encode_evt2(&batch.as_slice()).unwrap()
}

fn read_file(file: Vec<u8>) -> (RawReader<Cursor<Vec<u8>>>, unievent_stream::EventBatch, unievent_evidence::LossLedger) {
    let mut rd = RawReader::new(Cursor::new(file), TimeBase::Absolute).unwrap();
    let (events, ledger) = rd.read_all().unwrap();
    (rd, events, ledger)
}

#[test]
fn a_header_line_with_a_byte_that_is_not_utf8_stays_header_as_openeb_reads_it() {
    for value in [&b"Prophes\xE9e"[..], b"Prophes\x1Be"] {
        let file = [&b"% evt 2.0\n% camera_integrator_name "[..], value, b"\n% geometry 16x16\n% end\n", &evt2_payload(50, 2400)].concat();
        let (rd, events, ledger) = read_file(file);
        assert_eq!(rd.spec.geometry, Some(Geometry::new(16, 16)), "the lines after a non-text header value must stay header");
        assert_eq!(rd.header.get("camera_integrator_name"), Some(String::from_utf8_lossy(value).as_ref()));
        assert_eq!((events.len(), ledger.events_lost().lo()), (50, 0), "OpenEB reads every event of this file");
    }
}

#[test]
fn a_payload_whose_first_bytes_read_as_percent_newline_is_not_eaten_as_header() {
    let payload = evt2_payload(40, 0x0C3_0A25 << 6);
    assert_eq!(payload[..4], 0x80C3_0A25u32.to_le_bytes(), "the first payload word must be the TIME_HIGH 0x80C30A25");
    let (_, events, ledger) = read_file([&b"% evt 2.0\n% geometry 16x16\n"[..], &payload].concat());
    assert_eq!((events.len(), ledger.events_lost().lo()), (40, 0), "OpenEB ends the header at a % with no space and reads all 40 events");
}

#[test]
fn a_dat_header_line_with_a_byte_that_is_not_utf8_stays_header() {
    let mut file = b"% Data file containing CD events.\n% Version 2\n% camera_integrator_name Prophes\xE9e\n% Height 16\n% Width 16\n\x0c\x08".to_vec();
    for i in 0..10u64 {
        file.extend_from_slice(&(100 + i | (i % 16) << 32 | (i % 9) << 46 | (i % 2) << 60).to_le_bytes());
    }
    let mut rd = unievent_raw::dat::DatReader::new(Cursor::new(file)).unwrap();
    assert_eq!(rd.geometry, Some(Geometry::new(16, 16)));
    assert_eq!(rd.read_all().unwrap().0.len(), 10);
}
