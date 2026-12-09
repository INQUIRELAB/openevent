use unievent_evt::TimeBase;
use unievent_raw::{Assume, RawHeader, RawReader};

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../unievent-backend-genx320/fixtures/hand_wave2_slice.raw");

fn stripped(dir: &std::path::Path) -> std::path::PathBuf {
    let full = std::fs::read(FIXTURE).unwrap();
    let end = full.windows(6).position(|w| w == b"% end\n").unwrap() + 6;
    let p = dir.join("noheader.raw");
    std::fs::write(&p, &full[end..]).unwrap();
    p
}

#[test]
fn bench_defect_headerless_raw_takes_the_callers_format_and_geometry() {
    let dir = tempfile::tempdir().unwrap();
    let p = stripped(dir.path());
    let tb = TimeBase::FirstTimeHigh;
    let e = RawReader::open_with(&p, tb).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("name it: ue.open(path, format=\"evt21\", geometry=(width, height))"), "HEADERLESS_ERROR_MUST_NAME_THE_CALL: {e}");
    let caller = Assume::named(Some("EVT21"), Some((320, 320)));
    let opened = RawReader::open_assuming(&p, tb, &caller);
    assert!(opened.is_ok(), "HEADERLESS_RAW_MUST_OPEN_AS_NAMED: {:?}", opened.as_ref().err());
    let mut rd = opened.unwrap();
    let (got, _) = rd.read_all().unwrap();
    let (want, _) = RawReader::open_with(FIXTURE, tb).unwrap().read_all().unwrap();
    assert!(got.len() > 1000 && (got.t(), got.x(), got.y(), got.p()) == (want.t(), want.x(), want.y(), want.p()), "HEADERLESS_RAW_MUST_DECODE_AS_NAMED");
    assert_eq!(rd.spec.geometry.map(|g| (g.width, g.height)), Some((320, 320)), "HEADERLESS_RAW_MUST_TAKE_THE_CALLERS_GEOMETRY");
    let format_only = RawReader::open_assuming(&p, tb, &Assume::named(Some("evt21"), None));
    assert!(format_only.is_ok_and(|r| r.spec.geometry.is_none()), "A_GEOMETRY_NOBODY_STATED_STAYS_UNKNOWN");
    assert_eq!(rd.header.caller_fields(&caller), vec![("event_vision_sdk.caller.format".to_string(), "EVT21".to_string()), ("event_vision_sdk.caller.geometry".to_string(), "320x320".to_string())], "CALLER_VALUES_MUST_BE_MARKED");
    let e = RawReader::open_assuming(FIXTURE, tb, &Assume::named(Some("evt3"), None)).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("the header declares EVT21"), "STATED_FORMAT_MUST_MATCH_THE_HEADER: {e}");
    let e = RawReader::open_assuming(FIXTURE, tb, &Assume::named(None, Some((640, 480)))).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("the header declares 320x320"), "STATED_GEOMETRY_MUST_MATCH_THE_HEADER: {e}");
    let same = RawReader::open_assuming(FIXTURE, tb, &Assume::named(Some("evt21"), Some((320, 320)))).unwrap();
    assert_eq!(same.header.caller_fields(&caller), Vec::<(String, String)>::new(), "CALLER_VALUES_ONLY_WHERE_THE_HEADER_IS_SILENT");
    assert_eq!(RawHeader::default().caller_fields(&Assume::default()), Vec::<(String, String)>::new());
}
