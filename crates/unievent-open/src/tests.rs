use super::*;

fn file(name: &str, bytes: &[u8]) -> (std::path::PathBuf, String) {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let k = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-open-{}-{k}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join(name);
    std::fs::write(&p, bytes).unwrap();
    (dir, p.to_str().unwrap().to_string())
}

#[test]
fn scratch_files_never_share_a_directory() {
    let (a, _) = file("same.bin", b"1");
    let (b, _) = file("same.bin", b"2");
    std::fs::remove_dir_all(&a).ok();
    std::fs::remove_dir_all(&b).ok();
    assert_ne!(a, b, "TEST_SCRATCH_MUST_BE_UNIQUE_PER_CALL");
}

fn kind_of(name: &str, bytes: &[u8], format: Option<&str>) -> Kind {
    let (dir, p) = file(name, bytes);
    let k = detect(&p, format).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    k
}

#[test]
fn today_every_test_file_gets_a_directory_of_its_own() {
    let (a, _) = file("x", b"a");
    let (b, _) = file("x", b"b");
    let own = a != b;
    std::fs::remove_dir_all(&a).unwrap();
    if own {
        std::fs::remove_dir_all(&b).unwrap();
    }
    assert!(own, "TEST_FILES_MUST_NOT_SHARE_A_DIRECTORY");
}

#[test]
fn content_decides_before_extension() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let raw = std::fs::read(fixtures.join("unievent-backend-genx320/fixtures/hand_wave2_slice.raw")).unwrap();
    assert_eq!(kind_of("a.dat", &raw, None), Kind::Raw, "a RAW header names its format whatever the extension");
    assert_eq!(kind_of("a.bin", b"% Version 2\n% Height 4\n% Width 4\n", None), Kind::Dat);
    assert_eq!(kind_of("a.dat", b"\x00\x08", None), Kind::Dat, "a headerless .dat falls back to its extension");
    assert_eq!(kind_of("x", b"#!AER-DAT4.0\r\n", None), Kind::Aedat4);
    assert_eq!(kind_of("x", b"#!AER-DAT2.0\r\n", None), Kind::Dataset);
    assert_eq!(kind_of("x", b"#!AER-DAT3.1\r\n", None), Kind::Dataset);
    assert_eq!(kind_of("x", b"\x93NUMPY\x01\x00", None), Kind::Dataset);
    assert_eq!(kind_of("x", b"PK\x03\x04", None), Kind::Dataset);
    assert_eq!(kind_of("x", b"#ROSBAG V2.0\n", None), Kind::Dataset);
    assert_eq!(kind_of("x", b"SQLite format 3\0", None), Kind::Dataset);
    let ecf = std::fs::read(fixtures.join("unievent-hdf5/fixtures/tiny_1.hdf5")).unwrap();
    assert_eq!(kind_of("x.h5", &ecf, None), Kind::Hdf5);
    let archive = std::fs::read(fixtures.join("unievent-conformance/fixtures/archive_v1.mcap")).unwrap();
    assert_eq!(kind_of("x", &archive, None), Kind::Mcap);
    let mut ros = b"\x89MCAP0\r\n\x01".to_vec();
    ros.extend_from_slice(&12u64.to_le_bytes());
    ros.extend_from_slice(&4u32.to_le_bytes());
    ros.extend_from_slice(b"ros2");
    ros.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(kind_of("x.mcap", &ros, None), Kind::Dataset);
}

#[test]
fn a_named_format_decides_except_for_dataset_containers() {
    assert_eq!(kind_of("x", b"anything", Some("atis")), Kind::Dataset);
    assert_eq!(kind_of("x", b"anything", Some("evt3")), Kind::Raw);
    assert_eq!(kind_of("x", b"\x93NUMPY\x01\x00", Some("hdf5")), Kind::Dataset);
    let (dir, p) = file("x", b"anything");
    assert!(detect(&p, Some("jpeg")).is_err());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_missing_file_keeps_its_os_error() {
    assert!(matches!(detect("/nonexistent/unievent-open", None), Err(OpenError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound));
}

fn count(path: &str, req: &Request, time_base: TimeBase) -> Result<u64, OpenError> {
    let mut n = 0u64;
    decode_all(path, req, time_base, &mut unievent_core::Each(|_, _, _, _| n += 1))?;
    Ok(n)
}

fn stream(id: &str) -> Request {
    Request { stream: Some(id.into()), ..Request::default() }
}

fn archive_v1() -> String {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../unievent-conformance/fixtures/archive_v1.mcap").to_str().unwrap().to_string()
}

#[test]
fn a_dat_file_without_a_version_line_is_found_by_content_under_any_name() {
    let mut dat = b"% Date 2026-10-25 00:00:00\n% Height 16\n% Width 16\n\x0c\x08".to_vec();
    for i in 0..9u64 {
        dat.extend_from_slice(&(100 + i | (i % 16) << 32 | (i % 9) << 46 | (i % 2) << 60).to_le_bytes());
    }
    let (dir, p) = file("upload.part", &dat);
    let held = std::fs::File::open(&p).unwrap();
    #[cfg(target_os = "linux")]
    let p = { use std::os::fd::AsRawFd; format!("/proc/self/fd/{}", held.as_raw_fd()) };
    assert_eq!(detect(&p, None).unwrap(), Kind::Dat, "a DAT file opened by a name without .dat must still be DAT");
    assert_eq!(count(&p, &Request::default(), TimeBase::Absolute).unwrap(), 9);
    drop(held);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_file_holding_only_the_mcap_magic_names_what_is_missing() {
    let (dir, p) = file("magic.mcap", b"\x89MCAP0\r\n");
    let e = detect(&p, None).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("MCAP") && e.contains("Header"), "a magic-only MCAP must say what is missing, not {e:?}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_stream_choice_is_refused_by_readers_without_streams() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    for f in ["unievent-backend-genx320/fixtures/hand_wave2_slice.raw", "unievent-hdf5/fixtures/tiny_1.hdf5"] {
        let p = fixtures.join(f);
        let e = count(p.to_str().unwrap(), &stream("1"), TimeBase::Absolute).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(e.contains("holds one"), "{f}: a stream choice must be refused, not ignored: {e}");
    }
}

#[test]
fn a_named_format_that_the_content_contradicts_is_refused() {
    let (dir, p) = file("a.dat", b"% Version 2\n% Height 4\n% Width 4\n\x0c\x08");
    let e = detect(&p, Some("evt3")).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("the file is dat"), "--format evt3 on a DAT file must be refused: {e}");
    std::fs::remove_dir_all(dir).unwrap();
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let raw = fixtures.join("unievent-backend-genx320/fixtures/hand_wave2_slice.raw");
    let e = detect(raw.to_str().unwrap(), Some("evt3")).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("declares EVT21"), "--format evt3 on an EVT 2.1 file must be refused: {e}");
    assert_eq!(detect(raw.to_str().unwrap(), Some("evt21")).unwrap(), Kind::Raw);
}

#[test]
fn an_archive_with_several_streams_needs_a_stream_choice() {
    let e = count(&archive_v1(), &Request::default(), TimeBase::FirstTimeHigh).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("streams 1, 2") && e.contains("--stream"), "MCAP_SEVERAL_STREAMS_NEED_A_CHOICE: {e}");
    assert!(count(&archive_v1(), &stream("2"), TimeBase::FirstTimeHigh).is_ok());
}

#[test]
fn an_archive_over_the_memory_budget_is_refused() {
    let req = Request { memory_budget: Some(64), ..stream("2") };
    let e = count(&archive_v1(), &req, TimeBase::FirstTimeHigh).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("memory budget"), "MCAP_OVER_BUDGET_MUST_BE_REFUSED: {e}");
}

fn one_event_archive(path: &str) {
    use unievent_contract::*;
    use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, StreamId, Unit};
    use unievent_record::{CloseReason, Probe, Recorder, Settings, SourceRates};
    struct Fast;
    impl Probe for Fast {
        fn elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::from_nanos(1) }
        fn write_all(&mut self, _: &[u8]) -> std::io::Result<()> { Ok(()) }
        fn sync_data(&mut self) -> std::io::Result<()> { Ok(()) }
    }
    let decl = BackendContract {
        identity: Identity { stream: StreamId(1), boot: BootId(1), sensor: "GenX320", serial: Some("fixture-serial"), versions: &[] },
        acquisition: Acquisition { boundary: Boundary::SensorWords, format: "EVT3", preservation: Preservation::ByteExact, aux: &[] },
        observation: Observation { counters: &[], blind_spots: &[] },
        clock: ClockContract { tick_hz: 0, epochs: &[], lateness: None, host_stamps: None },
        configuration: &[],
        resources: Resources { max_rate: Some((100, Unit::Packets)), scratch: &[], bus: "test", memory: "owned", max_packet: 4096 },
        integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
    };
    let mut settings = Settings::for_source_rates(&decl, SourceRates { frame_ceiling: 100, byte_ceiling: 409600 }).unwrap();
    settings.storage.probe_bytes = 4096;
    let mut writer = Recorder::open(Vec::new(), settings, &mut Fast, [1; 16], 0, 0).unwrap();
    writer.source(&decl, 0).unwrap();
    let payload = [5, 0x80, 0, 0, 0, 0x28];
    for (seq, record) in [(1, Record::RawPacket(&payload)), (2, Record::End { last_committed_seq: 1, tail: StreamTail::Complete })] {
        let packet = Packet {
            stream: StreamId(1), boot: BootId(1), contract: decl.digest(), seq,
            clock_epoch: ClockEpochId(0), tick_hz: 0, ticks: None,
            config: ConfigRef::Transition(ConfigEpochId(0)), coverage: Coverage::Packet,
            evidence: Entries::from(&[][..]), extensions: Extensions::from(&[][..]), record,
        };
        let mut wire = vec![0; 4096];
        let n = packet.encode(&mut wire).unwrap();
        writer.packet(&wire[..n], seq * 1000).unwrap();
    }
    let (bytes, _) = writer.close(CloseReason::SourceEnd, 3000).unwrap();
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn an_archive_is_decoded_in_the_requested_time_base() {
    let (dir, p) = file("one.mcap", b"");
    one_event_archive(&p);
    let first_t = |time_base| {
        let mut ts = Vec::new();
        decode_all(&p, &Request::default(), time_base, &mut unievent_core::Each(|_, _, _, t| ts.push(t))).unwrap();
        ts
    };
    assert_eq!(first_t(TimeBase::Absolute), [5 << 12], "MCAP_MUST_HONOUR_THE_TIME_BASE: absolute time keeps the TIME_HIGH");
    assert!(first_t(TimeBase::FirstTimeHigh)[0] < 5 << 12, "the first-TIME_HIGH base starts near zero");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn read_into_a_reused_batch_equals_a_fresh_read_of_each_file() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let files = ["unievent-backend-genx320/fixtures/hand_wave2_slice.raw", "unievent-hdf5/fixtures/tiny_1.hdf5"];
    let req = Request::default();
    let mut out = EventBatch::new(Geometry::new(1, 1));
    for _ in 0..2 {
        for f in files {
            let p = fixtures.join(f).to_str().unwrap().to_string();
            let mut fresh = EventBatch::new(Geometry::MAX_EVT);
            let o = decode_all(&p, &req, TimeBase::FirstTimeHigh, &mut SoaSink::new(&mut fresh)).unwrap();
            fresh.geometry = o.geometry.map_or(default_geometry(o.kind), |(w, h)| Geometry::new(w, h));
            let got = read_into(&p, &req, TimeBase::FirstTimeHigh, &mut out).unwrap();
            assert!(!fresh.is_empty());
            assert_eq!(out, fresh, "READ_INTO_MUST_EQUAL_A_FRESH_READ {f}");
            assert_eq!(format!("{:?}", got.ledger), format!("{:?}", o.ledger), "READ_INTO_MUST_KEEP_THE_LEDGER {f}");
        }
    }
}

#[test]
fn a_representation_built_during_decode_equals_one_built_from_the_read() {
    use unievent_repr::{represent, EventCountCfg, Repr, ReprScratch, Tensor, TimeSurfaceCfg, VoxelCfg};
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let req = Request::default();
    let (mut out, mut scratch, mut batch) = (Tensor::default(), ReprScratch::default(), EventBatch::new(Geometry::new(1, 1)));
    for f in ["unievent-backend-genx320/fixtures/hand_wave2_slice.raw", "unievent-hdf5/fixtures/tiny_1.hdf5"] {
        let p = fixtures.join(f).to_str().unwrap().to_string();
        read_into(&p, &req, TimeBase::FirstTimeHigh, &mut batch).unwrap();
        for r in [Repr::EventCount(EventCountCfg::default()), Repr::TimeSurface(TimeSurfaceCfg::default()), Repr::Voxel(VoxelCfg::default()), Repr::Voxel(VoxelCfg::event_vision_sdk_v0())] {
            let (want, report) = represent(&batch.as_slice(), &r).unwrap();
            let (got, _) = represent_into(&p, &req, TimeBase::FirstTimeHigh, &r, None, &mut out, &mut scratch).unwrap();
            assert_eq!((got, &out), (report, &want), "FUSED_FILE_REPR_MUST_EQUAL_READ_THEN_REPRESENT {f} {r:?}");
        }
    }
}

struct Nop;
impl FormatReader for Nop {
    fn decode(&self, _: &str, _: &Request, _: TimeBase, _: &mut dyn unievent_core::Sink) -> Result<Opened, OpenError> { Err("nop".into()) }
}

#[test]
fn registry_names_never_replace_a_builtin() {
    for n in ["raw", "evt3", "npz", "rosbag", "csv", "arrow"] {
        let e = register_reader(Format::new(n), std::sync::Arc::new(Nop)).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(e.contains("already registered"), "REGISTRY_NAME_MUST_NOT_SHADOW: {n}: {e}");
    }
    assert_eq!(parse_format("evt21"), Some(Kind::Raw));
    assert_eq!(parse_format("ncars"), Some(Kind::Dataset));
}

#[test]
fn registry_csv_times_are_exact() {
    assert!(common::exact_micros("0.0000105", "s").is_err(), "CSV_REFUSES_SUB_MICROSECOND");
    assert_eq!(common::exact_micros("0.003811000", "s"), Ok(3811));
    assert_eq!(common::exact_micros("-2.5", "ms"), Ok(-2500));
    assert_eq!(common::exact_micros("2000", "ns"), Ok(2));
    assert!(common::exact_micros("1500", "ns").is_err());
    assert!(common::exact_micros("1e3", "us").is_err());
}

#[test]
fn registry_columns_refuse_what_an_event_cannot_hold() {
    let mut c = common::Columns::with_capacity(1);
    assert!(c.push(0, 1, 1, 2, 5, (8, 8)).is_err(), "REGISTRY_POLARITY_MUST_BE_BINARY");
    assert!(c.push(0, 8, 1, 1, 5, (8, 8)).is_err(), "REGISTRY_COORDINATE_MUST_FIT");
    assert!(c.push(0, 7, 7, 1, 5, (8, 8)).is_ok());
}

#[test]
fn registry_csv_refuses_a_column_it_would_drop() {
    let (dir, p) = file("a.csv", b"x,y,p,t,extra\n1,2,1,10,5\n");
    let req = Request { geometry: Some((8, 8)), drop_columns: Some(Vec::new()), ..Request::default() };
    let e = count(&p, &req, TimeBase::Absolute).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("refusing to discard"), "CSV_MUST_NOT_DISCARD_A_COLUMN: {e}");
    std::fs::remove_dir_all(dir).unwrap();
}

const DND21_LIKE: &[u8] = b"timestamp x y polarity label\n1000 0 0 1 1\n1004 345 259 0 0\n1004 12 200 1 1\n1010 100 5 0 0\n1015 300 100 1 0\n";
const DND21_STRIPPED: &[u8] = b"timestamp x y polarity\n1000 0 0 1\n1004 345 259 0\n1004 12 200 1\n1010 100 5 0\n1015 300 100 1\n";

fn dropped(l: &LossLedger) -> Vec<(String, u64, u64, u64)> {
    l.declaration_records().iter().filter_map(|(_, d)| match d {
        unievent_evidence::Declaration::DroppedColumn { name, index, rows, bytes } => Some((name.to_string(), *index, *rows, *bytes)),
        _ => None,
    }).collect()
}

#[test]
fn registry_csv_drop_columns_edge_cases() {
    let (want, _) = { let (d, q) = file("edge_stripped.txt", DND21_STRIPPED); let r = csv_read(&q, &[]).unwrap(); std::fs::remove_dir_all(d).unwrap(); r };
    let txyp = |c: &Columns| (c.t.clone(), c.x.clone(), c.y.clone(), c.p.clone());
    let (dir, mid) = file("middle.txt", b"timestamp x label y polarity
1000 0 17 0 1
1004 345 3 259 0
1004 12 100 200 1
1010 100 0 5 0
1015 300 22 100 1
");
    let (c, o) = csv_read(&mid, &["label"]).unwrap();
    assert_eq!(txyp(&c), txyp(&want), "CSV_DROP_MIDDLE_COLUMN_KEEPS_T_X_Y_P");
    assert_eq!(dropped(&o.ledger), vec![("label".into(), 2, 5, 9)], "CSV_DROP_COUNTS_DISCARDED_BYTES");
    std::fs::remove_dir_all(dir).unwrap();
    for (name, bytes) in [("dup.txt", &b"timestamp x y polarity label label
1000 0 0 1 1 2
"[..]), ("dup.csv", b"t, x, y, p, label , label
1000,0,0,1,1,2
")] {
        let (dir, p) = file(name, bytes);
        let e = csv_read(&p, &["label"]).err().unwrap_or_default();
        assert!(e.contains("names the column \"label\" twice (again at column 5)"), "CSV_DROP_REFUSES_DUPLICATE_COLUMNS: {e}");
        std::fs::remove_dir_all(dir).unwrap();
    }
    let (dir, short) = file("short.txt", b"timestamp x y polarity label
1000 0 0 1 1
1004 345 259 0
");
    let e = csv_read(&short, &["label"]).err().unwrap_or_default();
    assert!(e.contains("line 3: 4 fields, expected 5"), "CSV_DROP_SHORT_ROW_REFUSED: {e}");
    std::fs::remove_dir_all(dir).unwrap();
    let mut commented = b"# recorded for denoising
# source: dnd21-like
".to_vec();
    commented.extend_from_slice(&DND21_LIKE[..29]);
    commented.extend_from_slice(b"# a comment between rows
");
    commented.extend_from_slice(&DND21_LIKE[29..]);
    let crlf: Vec<u8> = DND21_LIKE.iter().flat_map(|&b| if b == b'\n' { vec![b'\r', b'\n'] } else { vec![b] }).collect();
    for (name, bytes) in [("commented.txt", commented), ("crlf.txt", crlf)] {
        let (dir, p) = file(name, &bytes);
        let (c, o) = csv_read(&p, &["label"]).unwrap();
        assert_eq!(txyp(&c), txyp(&want), "CSV_DROP_COMMENT_AND_CRLF: {name}");
        assert_eq!(dropped(&o.ledger), vec![("label".into(), 4, 5, 5)], "CSV_DROP_COMMENT_AND_CRLF: {name}");
        std::fs::remove_dir_all(dir).unwrap();
    }
}

fn csv_read(path: &str, drop: &[&str]) -> Result<(Columns, Opened), String> {
    let req = Request { geometry: Some((346, 260)), drop_columns: (!drop.is_empty()).then(|| drop.iter().map(|d| d.to_string()).collect()), ..Request::default() };
    let mut c = Columns::default();
    let opened = decode_all(path, &req, TimeBase::Absolute, &mut c).map_err(|e| e.to_string())?;
    Ok((c, opened))
}

#[test]
fn today_csv_assumed_time_unit_is_in_the_ledger_and_an_implausible_one_is_refused() {
    let (dir, p) = file("assumed.csv", b"t,x,y,p\n1000,0,0,1\n1010,1,1,0\n");
    let (_, o) = csv_read(&p, &[]).unwrap();
    assert!(o.ledger.anomalies().contains(&(unievent_evidence::Stage::Decode, "time_unit_assumed_us", 2)), "CSV_ASSUMED_TIME_UNIT_MUST_BE_IN_THE_LEDGER: {}", o.ledger.to_json());
    let stated = Request { geometry: Some((346, 260)), time_unit: Some("us".into()), ..Request::default() };
    let o = decode_all(&p, &stated, TimeBase::Absolute, &mut Columns::default()).unwrap();
    assert!(o.ledger.anomalies().iter().all(|a| a.1 != "time_unit_assumed_us"), "CSV_STATED_TIME_UNIT_IS_NO_ASSUMPTION: {}", o.ledger.to_json());
    let (wide_dir, wide) = file("centuries.csv", b"t,x,y,p\n0,0,0,1\n4000000000000000,1,1,0\n");
    let e = csv_read(&wide, &[]).err().unwrap_or_default();
    assert!(e.contains("over a century") && e.contains("time unit us"), "CSV_CENTURIES_IN_THE_ASSUMED_UNIT_MUST_BE_REFUSED: {e}");
    let (flat_dir, flat) = file("flat.csv", b"t,x,y,p\n5,0,0,1\n5,1,1,0\n5,2,2,1\n");
    let (burst_dir, burst) = file("burst.csv", b"t,x,y,p\n100,0,0,1\n100,1,1,0\n100,2,2,1\n101,3,3,0\n");
    for (p, t) in [(&flat, vec![5i64, 5, 5]), (&burst, vec![100, 100, 100, 101])] {
        let kept = csv_read(p, &[]);
        assert!(kept.as_ref().is_ok_and(|(c, o)| c.t == t && o.ledger.anomalies().contains(&(unievent_evidence::Stage::Decode, "time_unit_assumed_us", t.len() as u64))),
            "CSV_SHARED_TIMESTAMPS_MUST_BE_KEPT_WITH_THE_ASSUMED_UNIT: {p}: {:?}", kept.map(|(c, o)| (c.t, o.ledger.to_json())));
    }
    let (t, x, y, pol) = ([10i64, 20], [1u16, 2], [3u16, 4], [1u8, 0]);
    let ev = EventSlice { x: &x, y: &y, t: &t, p: &pol, geometry: unievent_core::Geometry::new(346, 260) };
    let (out_dir, out) = file("written.csv", b"");
    registry::writer_for(Some("csv"), &out).unwrap().writer.write(&out, &ev, &[]).unwrap();
    let (c, o) = csv_read(&out, &[]).unwrap();
    assert!(c.t == t && o.ledger.anomalies().iter().all(|a| a.1 != "time_unit_assumed_us") && o.header.iter().all(|(k, _)| k != "event_vision_sdk.time_unit"), "CSV_WRITER_MUST_STATE_ITS_TIME_UNIT: {} {:?}", o.ledger.to_json(), o.header);
    for d in [dir, wide_dir, flat_dir, burst_dir, out_dir] {
        std::fs::remove_dir_all(d).unwrap();
    }
}

#[test]
fn registry_csv_drop_columns_declares_the_loss() {
    let (dir, p) = file("dnd21_like.txt", DND21_LIKE);
    let (stripped_dir, q) = file("dnd21_stripped.txt", DND21_STRIPPED);
    let (first_dir, f) = file("label_first.txt", b"label timestamp x y polarity\n1 1000 0 0 1\n0 1004 345 259 0\n1 1004 12 200 1\n0 1010 100 5 0\n0 1015 300 100 1\n");
    let strict = Request { geometry: Some((346, 260)), drop_columns: Some(Vec::new()), ..Request::default() };
    let e = decode_all(&p, &strict, TimeBase::Absolute, &mut Columns::default()).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("CSV column \"label\" is not t, x, y or p; refusing to discard it"), "CSV_LABEL_REFUSED_WITHOUT_DROP_COLUMNS: {e}");
    let (want, plain) = csv_read(&q, &[]).unwrap();
    for path in [&p, &f] {
        let got = csv_read(path, &["label"]).map(|(c, _)| (c.t, c.x, c.y, c.p));
        assert_eq!(got, Ok((want.t.clone(), want.x.clone(), want.y.clone(), want.p.clone())), "CSV_DROP_KEEPS_T_X_Y_P");
    }
    let l = csv_read(&p, &["label"]).unwrap().1.ledger;
    let r = l.records();
    assert!(r.iter().any(|r| (r.stage, r.cause, r.frames, r.packets, r.events) == (unievent_evidence::Stage::Decode, unievent_evidence::Cause::DroppedColumn, 0, 0,
        unievent_core::count::Count::exact(unievent_core::Unit::Events, 0))), "CSV_DROP_RECORDS_THE_LOSS: {r:?}");
    assert_eq!(dropped(&l), vec![("label".into(), 4, 5, 5)], "CSV_DROP_DECLARES_THE_COLUMN");
    assert!(l.anomalies() == plain.ledger.anomalies() && !l.is_clean(), "CSV_DROP_IS_NOT_AN_ANOMALY: {:?}", l.anomalies());
    assert_eq!((l.events_lost(), l.is_clean_except_declared()), (plain.ledger.events_lost(), plain.ledger.is_clean_except_declared()), "CSV_DROP_ADDS_NO_UNDECLARED_LOSS");
    assert!(plain.ledger.declaration_records().is_empty() && plain.ledger.anomalies().iter().all(|a| a.1 == "time_unit_assumed_us"));
    std::fs::remove_dir_all(dir).unwrap();
    std::fs::remove_dir_all(stripped_dir).unwrap();
    std::fs::remove_dir_all(first_dir).unwrap();
}

#[test]
fn bench_defect_csv_reads_past_an_undeclared_column_and_declares_it() {
    let (dir, p) = file("dnd21_like.txt", DND21_LIKE);
    let (stripped_dir, q) = file("dnd21_stripped.txt", DND21_STRIPPED);
    let (want, _) = csv_read(&q, &[]).unwrap();
    let read = csv_read(&p, &[]);
    assert!(read.is_ok(), "CSV_MUST_READ_PAST_AN_EXTRA_COLUMN: {:?}", read.as_ref().err());
    let (got, o) = read.unwrap();
    assert_eq!((got.t, got.x, got.y, got.p), (want.t, want.x, want.y, want.p), "CSV_EXTRA_COLUMN_MUST_KEEP_T_X_Y_P");
    assert_eq!(dropped(&o.ledger), vec![("label".into(), 4, 5, 5)], "CSV_IGNORED_COLUMN_MUST_BE_DECLARED");
    assert!(o.header.iter().any(|(k, v)| k == "csv.ignored_columns" && v == "label"), "CSV_IGNORED_COLUMN_MUST_BE_NAMED: {:?}", o.header);
    std::fs::remove_dir_all(dir).unwrap();
    std::fs::remove_dir_all(stripped_dir).unwrap();
}

#[test]
fn bench_defect_hdf5_writer_needs_no_libhdf5() {
    let hdr = vec![("k".to_string(), "v".to_string())];
    for n in [3usize, 0] {
        let (x, y, t, p) = ([1u16, 7, 300], [2u16, 0, 200], [5i64, 9, 12], [1u8, 0, 1]);
        let ev = EventSlice { x: &x[..n], y: &y[..n], t: &t[..n], p: &p[..n], geometry: unievent_core::Geometry::new(346, 260) };
        let (dir, a) = file("events.hdf5", b"");
        let written = registry::writer_for(Some("hdf5"), &a).unwrap().writer.write(&a, &ev, &hdr);
        assert!(written.is_ok(), "HDF5_WRITER_MUST_NOT_NEED_LIBHDF5: {:?}", written.err());
        let mut c = Columns::default();
        let read = decode_all(&a, &Request::default(), TimeBase::Absolute, &mut c);
        assert!(read.is_ok(), "HDF5_PLAIN_FILE_MUST_OPEN: {:?}", read.as_ref().err());
        let o = read.unwrap();
        assert_eq!((c.t, c.x, c.y, c.p), (t[..n].to_vec(), x[..n].to_vec(), y[..n].to_vec(), p[..n].to_vec()), "HDF5_PLAIN_FILE_MUST_READ_BACK");
        assert_eq!(o.geometry, Some((346, 260)), "HDF5_PLAIN_GEOMETRY_MUST_READ_BACK");
        assert!(o.header.iter().any(|(k, v)| k == "k" && v == "v"), "HDF5_PLAIN_HEADER_MUST_READ_BACK: {:?}", o.header);
        std::fs::remove_dir_all(dir).unwrap();
    }
    if std::env::var_os("EVENT_VISION_SDK_OPEN_PLAIN_HDF5_CHILD").is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "tests::bench_defect_hdf5_writer_needs_no_libhdf5", "--nocapture"])
            .env("EVENT_VISION_SDK_OPEN_PLAIN_HDF5_CHILD", "1")
            .env("EVENT_VISION_SDK_HDF5_LIBRARY", std::env::temp_dir().join("event-vision-sdk-no-libhdf5").join("libhdf5.so"))
            .output()
            .unwrap();
        let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        let child: String = text.lines().map(|l| format!("
  child| {l}")).collect();
        assert!(out.status.success() && text.contains("1 passed"), "HDF5_WITHOUT_LIBHDF5_MUST_ROUND_TRIP:{child}");
    }
}

#[test]
fn registry_csv_drop_columns_drops_only_what_it_names() {
    let (dir, p) = file("two_extra.txt", b"timestamp x y polarity label extra\n1000 0 0 1 1 7\n");
    let e = |drop: &[&str]| csv_read(&p, drop).err().unwrap_or_default();
    assert!(e(&["label"]).contains("CSV column \"extra\" is not t, x, y or p; refusing to discard it"), "CSV_DROP_ONLY_THE_NAMED_COLUMNS");
    assert!(e(&["label", "extra", "x"]).contains("an event column"), "CSV_DROP_NEVER_AN_EVENT_COLUMN");
    assert!(e(&["label", "extra", "score"]).contains("does not hold"), "CSV_DROP_NAME_MUST_BE_IN_THE_HEADER");
    assert_eq!(dropped(&csv_read(&p, &["label", "extra"]).unwrap().1.ledger), vec![("label".into(), 4, 1, 1), ("extra".into(), 5, 1, 1)]);
    let (bare_dir, h) = file("headerless.txt", b"1000 0 0 1\n");
    let e = csv_read(&h, &["label"]).err().unwrap_or_default();
    assert!(e.contains("no header row"), "CSV_DROP_NEEDS_A_HEADER: {e}");
    std::fs::remove_dir_all(dir).unwrap();
    std::fs::remove_dir_all(bare_dir).unwrap();
}

#[test]
fn registry_csv_drop_columns_is_refused_beyond_csv() {
    let raw = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../unievent-backend-genx320/fixtures/hand_wave2_slice.raw");
    let req = Request { drop_columns: Some(vec!["label".into()]), ..Request::default() };
    let e = count(raw.to_str().unwrap(), &req, TimeBase::Absolute).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("drop_columns"), "CSV_DROP_REFUSED_FOR_BUILTIN_FORMATS: {e}");
    let ev = EventSlice { x: &[1], y: &[2], t: &[5], p: &[1], geometry: unievent_core::Geometry::new(8, 8) };
    let (dir, a) = file("events.arrow", b"");
    registry::writer_for(Some("arrow"), &a).unwrap().writer.write(&a, &ev, &[]).unwrap();
    let e = count(&a, &req, TimeBase::Absolute).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("drop_columns"), "CSV_DROP_REFUSED_FOR_OTHER_REGISTERED_READERS: {e}");
    let n = dir.join("events.npy");
    registry::writer_for(Some("npy"), n.to_str().unwrap()).unwrap().writer.write(n.to_str().unwrap(), &ev, &[]).unwrap();
    let options = unievent_datasets::Options { geometry: Some((8, 8)), ..Default::default() };
    assert!(dataset_open(n.to_str().unwrap(), options.clone()).is_ok());
    let options = unievent_datasets::Options { drop_columns: Some(vec!["label".into()]), ..options };
    let e = dataset_open(n.to_str().unwrap(), options).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("drop_columns"), "CSV_DROP_REFUSED_FOR_DATASET_READERS: {e}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn registry_aedat4_refuses_coordinates_it_cannot_hold() {
    let (dir, p) = file("wide.aedat4", b"");
    let ev = EventSlice { x: &[40000], y: &[1], t: &[5], p: &[1], geometry: unievent_core::Geometry::new(8, 8) };
    let e = registry::writer_for(Some("aedat4"), &p).unwrap().writer.write(&p, &ev, &[]).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("16-bit signed"), "AEDAT4_REFUSES_WIDE_COORDINATES: {e}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn the_last_chain_entry_is_the_file_s_own_persisted_losses() {
    use unievent_core::count::{Count, Unit};
    use unievent_evidence::{Cause, LossLedger, Stage};
    let mut unproven = LossLedger::new();
    unproven.record(Stage::Io, Cause::Unknown, 0, 0, Count::at_least(Unit::Events, 0), None);
    assert_eq!(loss_chain::extend(None, Some(&unproven)).unwrap(), None, "AN_UNPROVEN_END_ALONE_STARTS_NO_CHAIN");
    let mut cut = LossLedger::new();
    cut.record(Stage::Decode, Cause::TruncatedStream, 0, 3, Count::at_least(Unit::Events, 0), Some(9));
    let one = loss_chain::extend(None, Some(&cut)).unwrap().unwrap();
    let two = loss_chain::extend(Some(&one), Some(&unproven)).unwrap().unwrap();
    assert_eq!(loss_chain::hops(&two).unwrap().len(), 2, "A_CHAIN_GROWS_ONE_HOP_PER_CONVERSION");
    assert_eq!(loss_chain::own_losses(&one).unwrap().unwrap(), loss_chain::persist(&cut), "OWN_LOSSES_IS_THE_LAST_ENTRY");
    assert_eq!(loss_chain::own_losses(&two).unwrap().unwrap(), loss_chain::persist(&unproven), "OWN_LOSSES_IS_THE_LAST_ENTRY");
    assert_eq!(loss_chain::own_losses("{\"records\":[]}").unwrap().unwrap()["records"], serde_json::json!([]), "A_BARE_LEDGER_IS_ITS_OWN_LAST_ENTRY");
    assert!(loss_chain::declares_uncertain(&{ let mut l = LossLedger::new(); l.record(Stage::Capture, Cause::Unknown, 0, 0, Count::at_least(Unit::Events, 0), None); l }));
    assert!(!loss_chain::damaged(&{ let mut l = LossLedger::new(); l.record(Stage::Capture, Cause::Unknown, 0, 0, Count::at_least(Unit::Events, 0), None); l }), "DECLARED_UNCERTAINTY_IS_NOT_DAMAGE");
    assert!(loss_chain::damaged(&cut));
}

#[test]
fn registry_writers_round_trip_through_the_opener() {
    let (x, y, p, t) = ([1u16, 7, 3, 0, 5, 2], [2u16, 0, 6, 7, 1, 4], [1u8, 0, 1, 1, 0, 0], [10i64, 20, 20, 35, 40, 1000]);
    let ev = EventSlice { x: &x, y: &y, t: &t, p: &p, geometry: unievent_core::Geometry::new(8, 8) };
    let header = vec![("input_loss_ledger".to_string(), "{\"records\":[]}".to_string()), ("converted_from".to_string(), "a & <b>".to_string())];
    for (name, ext) in [("evt2", "raw"), ("evt21", "raw"), ("evt3", "raw"), ("dat", "dat"), ("aedat4", "aedat4"), ("hdf5", "h5"), ("npz", "npz"), ("csv", "csv"), ("arrow", "arrow"), ("aedat2", "aedat"), ("aedat3", "aedat"), ("rosbag", "bag"), ("ros2", "mcap")] {
        let (dir, path) = file(&format!("w.{ext}"), b"");
        match registry::writer_for(Some(name), &path).unwrap().writer.write(&path, &ev, &header) {
            Err(e) if name == "hdf5" && e.to_string().contains("needs libhdf5") => { std::fs::remove_dir_all(dir).unwrap(); continue; }
            r => { r.unwrap(); }
        }
        let mut got = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let opened = decode_all(&path, &Request::default(), TimeBase::Absolute, &mut unievent_core::Each(|a, b, c, d| { got.0.push(a); got.1.push(b); got.2.push(c); got.3.push(d); })).unwrap();
        assert_eq!((got.0.as_slice(), got.1.as_slice(), got.2.as_slice(), got.3.as_slice()), (&x[..], &y[..], &p[..], &t[..]), "REGISTRY_WRITER_ROUND_TRIP: {name}");
        assert_eq!(opened.geometry, Some((8, 8)), "{name}");
        for (k, v) in &header {
            assert!(opened.header.iter().any(|(a, b)| a == k && b == v), "REGISTRY_WRITER_KEEPS_HEADER: {name} lost {k}: {:?}", opened.header);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn registry_new_formats_are_found_by_content_and_extension() {
    let (x, y, p, t) = ([1u16], [2u16], [1u8], [10i64]);
    let ev = EventSlice { x: &x, y: &y, t: &t, p: &p, geometry: unievent_core::Geometry::new(8, 8) };
    let (dir, path) = file("a.arrow", b"");
    registry::writer_for(None, &path).unwrap().writer.write(&path, &ev, &[]).unwrap();
    let renamed = format!("{path}.bin");
    std::fs::copy(&path, &renamed).unwrap();
    assert_eq!(detect(&renamed, None).unwrap(), Kind::Registered, "an Arrow file is found by its magic under any name");
    assert_eq!(count(&renamed, &Request::default(), TimeBase::Absolute).unwrap(), 1);
    std::fs::write(dir.join("b.csv"), "t,x,y,p\n10,1,2,1\n").unwrap();
    assert_eq!(detect(dir.join("b.csv").to_str().unwrap(), None).unwrap(), Kind::Registered);
    std::fs::remove_dir_all(dir).unwrap();
}

fn refusal(writer: &str, x: u16, y: u16, t: &[i64]) -> String {
    let (dir, path) = file(&format!("limit.{writer}"), b"");
    let xs = vec![x; t.len()];
    let ys = vec![y; t.len()];
    let ps = vec![1u8; t.len()];
    let ev = EventSlice { x: &xs, y: &ys, t, p: &ps, geometry: unievent_core::Geometry::new(2048, 2048) };
    let e = registry::writer_for(Some(writer), &path).unwrap().writer.write(&path, &ev, &[]).err().map(|e| e.to_string()).unwrap_or_default();
    std::fs::remove_dir_all(dir).unwrap();
    e
}

#[test]
fn registry_legacy_writers_refuse_what_their_records_cannot_hold() {
    assert!(refusal("atis", 3, 240, &[5]).contains("does not fit"), "ATIS_REFUSES_THE_OVERFLOW_ROW");
    assert!(refusal("atis", 3, 4, &[9_000_000, 10]).contains("runs back"), "ATIS_REFUSES_TIME_BEFORE_A_MARKER");
    assert!(refusal("aedat2", 1024, 4, &[5]).contains("does not fit"), "AEDAT2_REFUSES_WIDE_ADDRESSES");
    assert!(refusal("aedat3", 3, 4, &[-5]).contains("non-negative"), "AEDAT3_REFUSES_NEGATIVE_TIME");
    assert!(refusal("rosbag", 3, 4, &[-5]).contains("does not fit"), "ROS_REFUSES_NEGATIVE_TIME");
}

fn slice<'a>(x: &'a [u16], y: &'a [u16], p: &'a [u8], t: &'a [i64]) -> EventSlice<'a> {
    EventSlice { x, y, t, p, geometry: unievent_core::Geometry::new(8, 8) }
}

#[test]
fn review_dat_writer_never_wraps_a_time() {
    let (x, y, p, t) = ([1u16, 2, 3], [1u16, 1, 1], [1u8, 0, 1], [10i64, 1 << 33, (1 << 33) + 5]);
    let (dir, path) = file("wrap.dat", b"");
    let wrote = registry::writer_for(Some("dat"), &path).unwrap().writer.write(&path, &slice(&x, &y, &p, &t), &[]);
    let mut got = Vec::new();
    if wrote.is_ok() {
        decode_all(&path, &Request::default(), TimeBase::Absolute, &mut unievent_core::Each(|_, _, _, t| got.push(t))).unwrap();
    }
    std::fs::remove_dir_all(dir).unwrap();
    assert!(wrote.is_err() || got == t, "DAT_WRITER_MUST_REFUSE_OR_KEEP_TIME: wrote {t:?}, read {got:?}");
}

#[test]
fn review_aedat2_output_reads_back_whatever_its_source_was_called() {
    let (x, y, p, t) = ([0u16, 7], [0u16, 5], [0u8, 1], [10i64, 20]);
    let header = vec![("converted_from".to_string(), "/data/dvs128_gesture/user01.raw".to_string())];
    let (dir, path) = file("chip.aedat", b"");
    registry::writer_for(Some("aedat2"), &path).unwrap().writer.write(&path, &slice(&x, &y, &p, &t), &header).unwrap();
    let mut got = Vec::new();
    let r = decode_all(&path, &Request::default(), TimeBase::Absolute, &mut unievent_core::Each(|x, y, p, t| got.push((x, y, p, t)))).map(|_| ()).map_err(|e| e.to_string());
    std::fs::remove_dir_all(dir).unwrap();
    assert_eq!((r, got), (Ok(()), vec![(0, 0, 0, 10), (7, 5, 1, 20)]), "AEDAT2_OUTPUT_MUST_READ_BACK");
}

#[test]
fn review_a_damaged_arrow_block_is_an_error_not_a_panic() {
    let (dir, path) = file("damaged.arrow", b"");
    registry::writer_for(Some("arrow"), &path).unwrap().writer.write(&path, &slice(&[1], &[2], &[1], &[10]), &[]).unwrap();
    let mut b = std::fs::read(&path).unwrap();
    let off = 16 + i32::from_le_bytes(b[12..16].try_into().unwrap()) as i64;
    let at = b.windows(8).rposition(|w| w == off.to_le_bytes()).unwrap();
    b[at + 8..at + 12].copy_from_slice(&4i32.to_le_bytes());
    std::fs::write(&path, &b).unwrap();
    let refused = std::panic::catch_unwind(|| count(&path, &Request::default(), TimeBase::Absolute).is_err());
    std::fs::remove_dir_all(dir).unwrap();
    assert_eq!(refused.ok(), Some(true), "ARROW_DAMAGED_BLOCK_MUST_BE_AN_ERROR");
}

#[test]
fn review_atis_writer_bounds_its_overflow_markers() {
    let (dir, path) = file("far.bin", b"");
    let r = registry::writer_for(Some("atis"), &path).unwrap().writer.write(&path, &slice(&[1], &[1], &[1], &[1 << 37]), &[]);
    let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    std::fs::remove_dir_all(dir).unwrap();
    assert!(r.is_err() || size < 1 << 20, "ATIS_ONE_EVENT_MUST_NOT_WRITE_{size}_BYTES");
}

#[test]
fn review_aedat4_table_bounds_every_packet() {
    let (x, y, p, t) = ([1u16, 2, 3], [1u16, 1, 1], [1u8, 0, 1], [5000i64, 10, 6000]);
    let (dir, path) = file("order.aedat4", b"");
    let wrote = registry::writer_for(Some("aedat4"), &path).unwrap().writer.write(&path, &slice(&x, &y, &p, &t), &[]);
    let mut spans = Vec::new();
    if wrote.is_ok() {
        let pos = unievent_aedat::Aedat4Reader::open(&path).unwrap().data_table_position as usize;
        let b = std::fs::read(&path).unwrap();
        for d in fb::T::root(&b[pos + 4..]).unwrap().tables(0).unwrap() {
            spans.push((d.i64(3, 0).unwrap(), d.i64(4, 0).unwrap()));
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
    assert!(wrote.is_err() || spans.iter().all(|&(lo, hi)| t.iter().all(|v| (lo..=hi).contains(v))), "AEDAT4_TABLE_MUST_BOUND_ITS_PACKET: {spans:?} for {t:?}");
}

fn take(b: &mut &[u8]) -> Vec<u8> {
    let n = u32::from_le_bytes(b[..4].try_into().unwrap()) as usize;
    let v = b[4..4 + n].to_vec();
    *b = &b[4 + n..];
    v
}

fn bag_records(mut b: &[u8]) -> Vec<(std::collections::HashMap<String, Vec<u8>>, Vec<u8>)> {
    let mut out = Vec::new();
    while b.len() >= 4 {
        let h = take(&mut b);
        let d = take(&mut b);
        let mut fields = std::collections::HashMap::new();
        let mut f: &[u8] = &h;
        while !f.is_empty() {
            let kv = take(&mut f);
            let eq = kv.iter().position(|&c| c == b'=').unwrap();
            fields.insert(String::from_utf8_lossy(&kv[..eq]).into_owned(), kv[eq + 1..].to_vec());
        }
        out.push((fields, d));
    }
    out
}

#[test]
fn review_rosbag_chunk_info_bounds_its_messages() {
    let n = 8192 * 2;
    let t: Vec<i64> = (0..n as i64).map(|i| if i < 8192 { 5_000_000 + i } else { 1_000_000 + i }).collect();
    let (x, y, p) = (vec![1u16; n], vec![1u16; n], vec![1u8; n]);
    let (dir, path) = file("order.bag", b"");
    registry::writer_for(Some("rosbag"), &path).unwrap().writer.write(&path, &slice(&x, &y, &p, &t), &[]).unwrap();
    let b = std::fs::read(&path).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    let ns = |v: &[u8]| u32::from_le_bytes(v[..4].try_into().unwrap()) as u64 * 1_000_000_000 + u32::from_le_bytes(v[4..8].try_into().unwrap()) as u64;
    let records = bag_records(&b[13..]);
    let times: Vec<u64> = records.iter().filter(|(h, _)| h["op"] == [4]).flat_map(|(_, d)| d.chunks_exact(12).map(|e| ns(&e[..8])).collect::<Vec<_>>()).collect();
    let info = records.iter().find(|(h, _)| h["op"] == [6]).unwrap();
    let (start, end) = (ns(&info.0["start_time"]), ns(&info.0["end_time"]));
    assert!(times.iter().all(|&m| start <= m && m <= end), "ROSBAG_CHUNK_INFO_MUST_BOUND_ITS_MESSAGES: [{start},{end}] vs {times:?}");
}

#[cfg(target_os = "linux")]
#[test]
fn review_a_pinned_proc_fd_path_keeps_its_reader() {
    use std::os::fd::AsRawFd;
    let (dir, path) = file("pinned.csv", b"# event_vision_sdk.geometry: 8x8\nt,x,y,p\n10,1,2,1\n");
    let f = std::fs::File::open(&path).unwrap();
    let pinned = format!("/proc/self/fd/{}", f.as_raw_fd());
    let n = count(&pinned, &Request::default(), TimeBase::Absolute).map_err(|e| e.to_string());
    drop(f);
    std::fs::remove_dir_all(dir).unwrap();
    assert_eq!(n, Ok(1), "STUDIO_PINNED_PATH_MUST_KEEP_THE_READER");
}

#[test]
fn registry_plugins_never_claim_a_builtin_magic_or_extension() {
    struct Nothing;
    impl FormatReader for Nothing {
        fn decode(&self, _: &str, _: &Request, _: TimeBase, _: &mut dyn unievent_core::Sink) -> Result<Opened, OpenError> { Err("nothing".into()) }
    }
    let refused = |f: Format| register_reader(f, std::sync::Arc::new(Nothing)).is_err();
    assert!(refused(Format::new("pct_magic").magic(&[b"%x"])), "PLUGIN_MAGIC_MUST_NOT_TAKE_A_PERCENT");
    assert!(refused(Format::new("hash_magic").magic(&[b"#!AER-DAT9"])), "PLUGIN_MAGIC_MUST_NOT_TAKE_A_HASH");
    assert!(refused(Format::new("dat_magic").magic(&[b"\x0c\x08xyz"])), "PLUGIN_MAGIC_MUST_NOT_TAKE_A_DAT_RECORD");
    assert!(refused(Format::new("npy_prefix").magic(&[b"\x93NUM"])), "PLUGIN_MAGIC_MUST_NOT_PREFIX_A_BUILTIN");
    assert!(refused(Format::new("hdf_longer").magic(&[b"\x89HDF\r\n\x1a\nmore"])), "PLUGIN_MAGIC_MUST_NOT_EXTEND_A_BUILTIN");
    assert!(refused(Format::new("raw_ext").extensions(&["raw"])), "PLUGIN_EXTENSION_MUST_NOT_TAKE_RAW");
    assert!(refused(Format::new("bag_ext").extensions(&["bag"])), "PLUGIN_EXTENSION_MUST_NOT_TAKE_BAG");
    assert!(!refused(Format::new("fresh_claim").magic(&[b"FRESH"]).extensions(&["fresh"])));
}

#[test]
fn ros_message_times_never_run_back() {
    let n = 8192 * 3;
    let t: Vec<i64> = (0..n as i64).map(|i| if (8192..16384).contains(&i) { 1_000_000 + i } else { 5_000_000 + i }).collect();
    let (x, y, p) = (vec![1u16; n], vec![1u16; n], vec![1u8; n]);
    let (dir, path) = file("order.mcap", b"");
    registry::writer_for(Some("ros2"), &path).unwrap().writer.write(&path, &slice(&x, &y, &p, &t), &[]).unwrap();
    let b = std::fs::read(&path).unwrap();
    let mut got = Vec::new();
    decode_all(&path, &Request::default(), TimeBase::Absolute, &mut unievent_core::Each(|_, _, _, t| got.push(t))).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    let mut logs = Vec::new();
    let mut at = 8;
    while at + 9 <= b.len() - 8 {
        let len = u64::from_le_bytes(b[at + 1..at + 9].try_into().unwrap()) as usize;
        if b[at] == 5 {
            logs.push(u64::from_le_bytes(b[at + 15..at + 23].try_into().unwrap()));
        }
        at += 9 + len;
    }
    assert!(logs.len() == 3 && logs.windows(2).all(|w| w[0] <= w[1]), "ROS2_LOG_TIMES_MUST_NOT_RUN_BACK: {logs:?}");
    assert_eq!(got, t, "ROS2_KEEPS_EVENT_TIMES");
}

#[test]
fn rosbag_refuses_a_chunk_past_its_size_field() {
    let n = 8192;
    let (x, y, p, t) = (vec![1u16; n], vec![1u16; n], vec![1u8; n], (0..n as i64).collect::<Vec<_>>());
    let (dir, path) = file("big.bag", b"");
    let small = crate::rosw::Bag(1 << 16).write(&path, &slice(&x, &y, &p, &t), &[]).map_err(|e| e.to_string());
    let fits = crate::rosw::Bag(u32::MAX as u64).write(&path, &slice(&x, &y, &p, &t), &[]).is_ok();
    std::fs::remove_dir_all(dir).unwrap();
    assert!(fits && small.is_err_and(|e| e.contains("at most 65536 bytes")), "ROSBAG_CHUNK_MUST_FIT_ITS_U32_FIELDS");
}

#[cfg(unix)]
mod trust_cases {
    use std::os::unix::fs::PermissionsExt;
    use std::path::{Path, PathBuf};

    fn mode(p: &Path, m: u32) {
        std::fs::set_permissions(p, std::fs::Permissions::from_mode(m)).unwrap();
    }

    fn root(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ue-trust-{name}-{}", std::process::id()));
        std::fs::remove_dir_all(&d).ok();
        std::fs::create_dir_all(&d).unwrap();
        mode(&d, 0o755);
        d
    }

    fn put(p: &Path, body: &str, m: u32) {
        std::fs::write(p, body).unwrap();
        mode(p, m);
    }

    fn loaded(dir: &Path) -> Vec<(String, Result<Vec<u8>, String>)> {
        crate::trust::manifests("TEST_PATH", dir.as_os_str()).into_iter().map(|(p, b, _)| (p.file_name().unwrap().to_string_lossy().into_owned(), b)).collect()
    }

    #[test]
    fn trust_a_group_writable_manifest_is_ignored() {
        let d = root("group");
        put(&d.join("a.json"), "{}", 0o664);
        put(&d.join("b.json"), "{}", 0o644);
        let got = loaded(&d);
        std::fs::remove_dir_all(&d).ok();
        assert!(got.iter().any(|(n, b)| n == "b.json" && b.is_ok()), "{got:?}");
        assert!(got.iter().any(|(n, b)| n == "a.json" && b.as_ref().is_err_and(|e| e.contains("other users"))), "GROUP_WRITABLE_MANIFEST_MUST_BE_IGNORED: {got:?}");
    }

    #[test]
    fn trust_a_manifest_under_a_writable_ancestor_is_ignored() {
        let d = root("ancestor");
        let open = d.join("open");
        let plug = open.join("plug");
        std::fs::create_dir_all(&plug).unwrap();
        mode(&plug, 0o755);
        put(&plug.join("a.json"), "{}", 0o644);
        mode(&open, 0o777);
        let loose = loaded(&plug);
        mode(&open, 0o1777);
        let sticky = loaded(&plug);
        mode(&open, 0o775);
        let group = loaded(&plug);
        std::fs::remove_dir_all(&d).ok();
        assert!(loose.is_empty() && group.is_empty(), "MANIFEST_ANCESTOR_WRITABLE_BY_OTHERS_MUST_BE_IGNORED: {loose:?} {group:?}");
        assert!(sticky.len() == 1 && sticky[0].1.is_ok(), "a sticky ancestor protects its entries: {sticky:?}");
    }

    #[test]
    fn trust_a_manifest_swapped_after_its_check_is_never_read() {
        let d = root("swap");
        put(&d.join("a.json"), "GOOD", 0o644);
        put(&d.join("evil"), "EVIL", 0o666);
        let (from, to) = (d.join("evil"), d.join("a.json"));
        crate::trust::BETWEEN.with(|b| *b.borrow_mut() = Some(Box::new(move || std::fs::rename(from, to).unwrap())));
        let got = loaded(&d);
        let now = std::fs::read(d.join("a.json")).unwrap();
        std::fs::remove_dir_all(&d).ok();
        assert_eq!(now, b"EVIL", "the swap ran");
        assert!(got.len() == 1 && got[0].1.as_deref() != Ok(&b"EVIL"[..]), "MANIFEST_READ_MUST_BE_THE_CHECKED_FILE: {got:?}");
    }

    #[test]
    fn trust_a_plug_in_command_resolves_inside_the_checked_directory() {
        let d = root("redirect");
        let (good, evil, link) = (d.join("good"), d.join("evil"), d.join("link"));
        for (dir, who) in [(&good, "good"), (&evil, "evil")] {
            std::fs::create_dir(dir).unwrap();
            mode(dir, 0o755);
            put(&dir.join("emit"), &format!("#!/bin/sh\nprintf '{{\"events\": 0, \"width\": 4, \"height\": 4, \"header\": {{\"from\": \"{who}\", \"dir\": \"%s\"}}}}\n' \"$1\"\n"), 0o755);
        }
        put(&good.join("a.json"), r#"{"scheme": "redirect", "read": ["./emit", "{dir}"]}"#, 0o644);
        std::os::unix::fs::symlink(&good, &link).unwrap();
        let found = crate::trust::manifests("TEST_PATH", link.as_os_str());
        std::fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink(&evil, &link).unwrap();
        let ran = found.iter().map(|(p, b, h)| {
            let spec = crate::sources::manifest(p, b.as_ref().unwrap(), h).unwrap();
            let mut cols = crate::Columns::default();
            spec.reader.unwrap().decode("x", &crate::Request::default(), unievent_evt::TimeBase::FirstTimeHigh, &mut cols).map(|o| o.header).map_err(|e| e.to_string())
        }).collect::<Vec<_>>();
        let real = std::fs::canonicalize(&good).unwrap();
        std::fs::remove_dir_all(&d).ok();
        let header = ran[0].as_ref().unwrap();
        let has = |k: &str, v: &str| header.iter().any(|(a, b)| a == k && b == v);
        assert!(ran.len() == 1 && has("from", "good") && has("dir", real.to_str().unwrap()), "PLUG_IN_COMMAND_MUST_RESOLVE_IN_THE_CHECKED_DIRECTORY: {ran:?}");
    }
}

#[cfg(windows)]
mod trust_cases_windows {
    use std::path::{Path, PathBuf};

    const EVERYONE: &str = "*S-1-1-0";
    const LOCAL_SERVICE: &str = "*S-1-5-19";
    const NETWORK_SERVICE: &str = "*S-1-5-20";

    fn icacls(p: &Path, args: &[&str]) {
        let o = std::process::Command::new("icacls").arg(p).args(args).output().unwrap();
        assert!(o.status.success(), "icacls {} {args:?}: {}", p.display(), String::from_utf8_lossy(&o.stdout));
    }

    fn me() -> String {
        let o = std::process::Command::new("whoami").args(["/user", "/fo", "csv", "/nh"]).output().unwrap();
        let s = String::from_utf8_lossy(&o.stdout).into_owned();
        format!("*{}", s.trim().rsplit(',').next().unwrap().trim_matches('"'))
    }

    fn root(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ue-trust-{name}-{}", std::process::id()));
        std::fs::remove_dir_all(&d).ok();
        std::fs::create_dir_all(&d).unwrap();
        icacls(&d, &["/inheritance:r", "/grant:r", &format!("{}:(OI)(CI)F", me()), "*S-1-5-18:(OI)(CI)F", "*S-1-5-32-544:(OI)(CI)F"]);
        d
    }

    fn put(p: &Path, body: &str) {
        std::fs::write(p, body).unwrap();
    }

    fn loaded(dir: &Path) -> Vec<(String, Result<Vec<u8>, String>)> {
        crate::trust::manifests("TEST_PATH", dir.as_os_str()).into_iter().map(|(p, b, _)| (p.file_name().unwrap().to_string_lossy().into_owned(), b)).collect()
    }

    #[test]
    fn trust_win_an_owned_manifest_with_a_restrictive_acl_is_read() {
        let d = root("owned");
        put(&d.join("a.json"), "{}");
        let got = loaded(&d);
        std::fs::remove_dir_all(&d).ok();
        assert!(got.len() == 1 && got[0].1.as_deref() == Ok(&b"{}"[..]), "OWNED_RESTRICTIVE_MANIFEST_MUST_BE_READ: {got:?}");
    }

    #[test]
    fn trust_win_owner_rights_write_access_is_the_owners_own() {
        let d = root("owner-rights");
        icacls(&d, &["/grant", "*S-1-3-4:(OI)(CI)F"]);
        put(&d.join("a.json"), "{}");
        let got = loaded(&d);
        std::fs::remove_dir_all(&d).ok();
        assert!(got.len() == 1 && got[0].1.as_deref() == Ok(&b"{}"[..]), "OWNER_RIGHTS_ENTRY_MUST_NOT_COUNT_AS_ANOTHER_USER: {got:?}");
    }

    #[test]
    fn trust_win_a_manifest_others_can_write_is_ignored() {
        let d = root("file");
        for (n, who) in [("a.json", EVERYONE), ("b.json", LOCAL_SERVICE), ("c.json", "")] {
            put(&d.join(n), "{}");
            if !who.is_empty() { icacls(&d.join(n), &["/grant", &format!("{who}:(W)")]) }
        }
        let got = loaded(&d);
        std::fs::remove_dir_all(&d).ok();
        let refused = |n: &str| got.iter().any(|(m, b)| m == n && b.as_ref().is_err_and(|e| e.contains("other users")));
        assert!(refused("a.json") && refused("b.json"), "MANIFEST_WRITABLE_BY_EVERYONE_OR_ANOTHER_ACCOUNT_MUST_BE_IGNORED: {got:?}");
        assert!(got.iter().any(|(m, b)| m == "c.json" && b.is_ok()), "{got:?}");
    }

    #[test]
    fn trust_win_a_directory_others_can_add_to_is_ignored() {
        let d = root("dir");
        put(&d.join("a.json"), "{}");
        icacls(&d, &["/grant", &format!("{LOCAL_SERVICE}:(WD)")]);
        let got = loaded(&d);
        std::fs::remove_dir_all(&d).ok();
        assert!(got.is_empty(), "MANIFEST_DIRECTORY_WRITABLE_BY_ANOTHER_ACCOUNT_MUST_BE_IGNORED: {got:?}");
    }

    #[test]
    fn trust_win_an_ancestor_others_can_replace_entries_of_is_ignored() {
        let d = root("ancestor");
        let open = d.join("open");
        let plug = open.join("plug");
        std::fs::create_dir_all(&plug).unwrap();
        put(&plug.join("a.json"), "{}");
        icacls(&open, &["/grant", &format!("{EVERYONE}:(DC)")]);
        let delete_child = loaded(&plug);
        icacls(&open, &["/remove:g", EVERYONE]);
        icacls(&open, &["/grant", &format!("{EVERYONE}:(WDAC)")]);
        let dac = loaded(&plug);
        icacls(&open, &["/remove:g", EVERYONE]);
        icacls(&open, &["/grant", &format!("{EVERYONE}:(WD,AD)")]);
        let add = loaded(&plug);
        std::fs::remove_dir_all(&d).ok();
        assert!(delete_child.is_empty() && dac.is_empty(), "MANIFEST_ANCESTOR_REPLACEABLE_BY_OTHERS_MUST_BE_IGNORED: {delete_child:?} {dac:?}");
        assert!(add.len() == 1 && add[0].1.is_ok(), "adding entries to an ancestor cannot replace its existing ones: {add:?}");
    }

    #[test]
    fn trust_win_a_manifest_swapped_after_its_check_is_never_read() {
        let d = root("swap");
        put(&d.join("a.json"), "GOOD");
        put(&d.join("evil"), "EVIL");
        let (from, to) = (d.join("evil"), d.join("a.json"));
        crate::trust::BETWEEN.with(|b| *b.borrow_mut() = Some(Box::new(move || std::fs::rename(from, to).unwrap())));
        let got = loaded(&d);
        let now = std::fs::read(d.join("a.json")).unwrap();
        std::fs::remove_dir_all(&d).ok();
        assert_eq!(now, b"EVIL", "the swap ran");
        assert!(got.len() == 1 && got[0].1.as_deref() == Ok(&b"GOOD"[..]), "MANIFEST_READ_MUST_BE_THE_CHECKED_FILE: {got:?}");
    }

    #[test]
    fn trust_win_a_junction_resolves_to_the_checked_directory() {
        let d = root("junction");
        let (good, link) = (d.join("good"), d.join("link"));
        std::fs::create_dir(&good).unwrap();
        put(&good.join("a.json"), "{}");
        let o = std::process::Command::new("cmd").args(["/c", "mklink", "/J"]).arg(&link).arg(&good).output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stdout));
        let found = crate::trust::manifests("TEST_PATH", link.as_os_str());
        let real = std::fs::canonicalize(&good).unwrap();
        let at = found.first().map(|(p, _, _)| std::fs::canonicalize(p.parent().unwrap()).unwrap());
        std::fs::remove_dir(&link).ok();
        std::fs::remove_dir_all(&d).ok();
        assert!(found.len() == 1 && at == Some(real) && found[0].1.is_ok(), "MANIFEST_PATH_MUST_BE_INSIDE_THE_CHECKED_DIRECTORY: {found:?}");
        assert!(!found[0].0.to_string_lossy().starts_with(r"\\?\"), "PLUG_IN_DIR_MUST_BE_A_PLAIN_PATH_COMMANDS_CAN_JOIN: {found:?}");
    }

    #[test]
    fn trust_win_a_deny_before_an_allow_blocks_it() {
        let d = root("deny");
        let (inherited, explicit) = (d.join("inherited"), d.join("explicit"));
        for dir in [&inherited, &explicit] { std::fs::create_dir(dir).unwrap() }
        icacls(&inherited, &["/grant", &format!("{EVERYONE}:(OI)(IO)(W)")]);
        for n in ["a.json", "b.json", "f.json"] { put(&inherited.join(n), "{}") }
        icacls(&inherited.join("a.json"), &["/deny", &format!("{EVERYONE}:(WD,AD,WEA,WA)")]);
        icacls(&inherited.join("b.json"), &["/deny", &format!("{EVERYONE}:(WD)")]);
        icacls(&inherited.join("f.json"), &["/deny", &format!("{LOCAL_SERVICE}:(WD,AD,WEA,WA)")]);
        put(&explicit.join("c.json"), "{}");
        icacls(&explicit.join("c.json"), &["/deny", &format!("{LOCAL_SERVICE}:(WD,AD,WEA,WA)"), "/grant", &format!("{NETWORK_SERVICE}:(W)")]);
        let (got, other) = (loaded(&inherited), loaded(&explicit));
        std::fs::remove_dir_all(&d).ok();
        let ok = |g: &[(String, Result<Vec<u8>, String>)], n: &str| g.iter().any(|(m, b)| m == n && b.is_ok());
        let refused = |g: &[(String, Result<Vec<u8>, String>)], n: &str| g.iter().any(|(m, b)| m == n && b.as_ref().is_err_and(|e| e.contains("other users")));
        assert!(ok(&got, "a.json"), "AN_ALLOW_BEHIND_A_MATCHING_DENY_CANNOT_WRITE: {got:?}");
        assert!(refused(&got, "b.json"), "A_DENY_BLOCKS_ONLY_THE_RIGHTS_IT_NAMES: {got:?}");
        assert!(refused(&got, "f.json") && refused(&other, "c.json"), "A_DENY_FOR_ONE_ACCOUNT_LEAVES_OTHER_ACCOUNTS_ALLOWS: {got:?} {other:?}");
    }

    #[test]
    fn trust_win_only_a_deny_to_the_same_account_or_everyone_blocks_an_allow() {
        let d = root("groupdeny");
        let plug = d.join("plug");
        std::fs::create_dir(&plug).unwrap();
        icacls(&plug, &["/grant", &format!("{LOCAL_SERVICE}:(OI)(IO)(W)")]);
        let cases = [("users.json", "*S-1-5-32-545"), ("authenticated.json", "*S-1-5-11"), ("guests.json", "*S-1-5-32-546"), ("same.json", LOCAL_SERVICE), ("everyone.json", EVERYONE)];
        for (n, deny) in cases {
            put(&plug.join(n), "{}");
            icacls(&plug.join(n), &["/deny", &format!("{deny}:(WD,AD,WEA,WA)")]);
        }
        let got = loaded(&plug);
        std::fs::remove_dir_all(&d).ok();
        let ok = |n: &str| got.iter().any(|(m, b)| m == n && b.is_ok());
        let refused = |n: &str| got.iter().any(|(m, b)| m == n && b.as_ref().is_err_and(|e| e.contains("S-1-5-19 holds write access") && e.contains("a deny entry for a group is not counted")));
        assert!(ok("same.json") && ok("everyone.json"), "A_DENY_TO_THE_SAME_ACCOUNT_OR_EVERYONE_BLOCKS_ITS_ALLOW: {got:?}");
        assert!(refused("users.json") && refused("authenticated.json") && refused("guests.json"), "AN_ALLOW_BEHIND_A_GROUP_DENY_MUST_REFUSE_AND_SAY_THE_GROUP_DENY_IS_NOT_COUNTED: {got:?}");
    }

    fn plug(dir: &Path, who: &str, sep: &str) {
        std::fs::create_dir_all(dir).unwrap();
        put(&dir.join("who.txt"), &format!("{{\"events\": 0, \"width\": 4, \"height\": 4, \"header\": {{\"from\": \"{who}\"}}}}\r\n"));
        put(&dir.join("a.json"), &format!(r#"{{"scheme": "who", "read": ["cmd", "/c", "type", "{{dir}}{sep}who.txt"]}}"#));
    }

    type Reader = Result<std::sync::Arc<dyn crate::registry::FormatReader>, String>;

    fn readers(found: &[crate::trust::Found]) -> Vec<Reader> {
        found.iter().map(|(p, b, h)| Ok(crate::sources::manifest(p, b.as_ref().map_err(String::clone)?, h)?.reader.unwrap())).collect()
    }

    fn run(readers: &[Reader]) -> Vec<Result<String, String>> {
        readers.iter().map(|r| {
            let mut cols = crate::Columns::default();
            let o = r.as_ref()?.decode("x", &crate::Request::default(), unievent_evt::TimeBase::FirstTimeHigh, &mut cols).map_err(|e| e.to_string())?;
            o.header.iter().find(|(k, _)| k == "from").map(|(_, v)| v.clone()).ok_or_else(|| format!("{:?}", o.header))
        }).collect()
    }

    fn ran(found: &[crate::trust::Found]) -> Vec<Result<String, String>> {
        run(&readers(found))
    }

    #[test]
    fn trust_win_a_unc_path_stays_a_unc_path_commands_can_use() {
        let d = root("unc");
        plug(&d.join("plug"), "good", "/");
        let real = std::fs::canonicalize(d.join("plug")).unwrap().to_string_lossy().into_owned();
        let local = real.strip_prefix(r"\\?\").unwrap();
        let unc = format!(r"\\localhost\{}${}", &local[..1], &local[2..]);
        let found = crate::trust::manifests("TEST_PATH", std::ffi::OsStr::new(&unc));
        let out = ran(&found);
        std::fs::remove_dir_all(&d).ok();
        assert!(found.len() == 1 && found[0].0.to_string_lossy().eq_ignore_ascii_case(&format!(r"{unc}\a.json")), "UNC_PLUG_IN_DIR_MUST_BE_A_PLAIN_UNC_PATH: {found:?}");
        assert!(out == [Ok("good".to_string())], "UNC_PLUG_IN_COMMAND_MUST_RUN: {out:?}");
    }

    #[test]
    fn trust_win_a_long_path_command_runs() {
        let d = root("long");
        let deep = (0..6).fold(d.clone(), |p, i| p.join(format!("{i}{}", "x".repeat(48))));
        plug(&deep, "good", "/");
        let found = crate::trust::manifests("TEST_PATH", deep.as_os_str());
        let out = ran(&found);
        std::fs::remove_dir_all(&d).ok();
        assert!(found.len() == 1 && found[0].0.to_string_lossy().len() > 300, "{found:?}");
        assert!(out == [Ok("good".to_string())], "LONG_PATH_PLUG_IN_COMMAND_MUST_RUN: {out:?}");
    }

    #[test]
    fn trust_win_a_command_path_gets_the_extended_form_from_its_expanded_normalized_length() {
        let d = root("boundary");
        let base = std::fs::canonicalize(&d).unwrap().to_string_lossy().strip_prefix(r"\\?\").unwrap().encode_utf16().count();
        let dir = d.join(format!("\u{1D11E}{}", "b".repeat(240 - base - 1 - 2)));
        std::fs::create_dir(&dir).unwrap();
        let cases = [("a_dir247.json", "d".repeat(6), None), ("b_dir248.json", "d".repeat(7), None), ("c_dot259.json", format!(r".\{}", "n".repeat(18)), Some("n".repeat(18))), ("d_file259.json", "n".repeat(18), Some("n".repeat(18))), ("e_file260.json", "n".repeat(19), Some("n".repeat(19))), ("f_path260.json", format!("{}{{path}}", "m".repeat(18)), Some(format!("{}x", "m".repeat(18))))];
        for (m, tail, file) in &cases {
            if let Some(f) = file { put(&dir.join(f), ""); put(&dir.join(f.trim_end_matches('x')), "") }
            let arg = format!(r"{{dir}}\{tail}").replace('\\', r"\\");
            put(&dir.join(m), &format!(r#"{{"scheme": "echo", "read": ["cmd", "/c", "echo", "{arg}", "1>&2", "&", "exit", "1"]}}"#));
        }
        let found = crate::trust::manifests("TEST_PATH", dir.as_os_str());
        let out = ran(&found);
        drop(found);
        std::fs::remove_dir_all(&d).ok();
        let extended: Vec<_> = out.iter().map(|r| r.as_ref().err().map(|e| e.contains(r"\\?\"))).collect();
        assert!(extended == [Some(false), Some(true), Some(false), Some(false), Some(true), Some(true)], "A_DIRECTORY_PATH_OF_247_AND_A_FILE_PATH_OF_259_EXPANDED_NORMALIZED_UTF16_UNITS_STAY_PLAIN_AND_ONE_MORE_GETS_THE_EXTENDED_FORM: {extended:?} {out:?}");
    }

    #[test]
    fn trust_win_a_file_system_without_128_bit_file_ids_is_refused() {
        let d = root("noid");
        plug(&d.join("plug"), "good", r"\\");
        crate::trust::NO_FILE_ID.with(|n| n.set(true));
        let found = crate::trust::manifests("TEST_PATH", d.join("plug").as_os_str());
        crate::trust::NO_FILE_ID.with(|n| n.set(false));
        std::fs::remove_dir_all(&d).ok();
        assert!(found.is_empty(), "A_DIRECTORY_WITHOUT_A_128_BIT_FILE_ID_MUST_BE_REFUSED: {found:?}");
    }

    fn junction(link: &Path, to: &Path) {
        let o = std::process::Command::new("cmd").args(["/c", "mklink", "/J"]).arg(link).arg(to).output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stdout));
    }

    #[test]
    fn trust_win_a_link_or_shared_folder_under_the_plug_in_directory_never_runs() {
        let d = root("below");
        let (plug, open) = (d.join("plug"), d.join("open"));
        for (dir, who) in [(plug.join("real"), "good"), (open.clone(), "evil"), (plug.join("shared"), "shared")] {
            std::fs::create_dir_all(&dir).unwrap();
            put(&dir.join("who.txt"), &format!("{{\"events\": 0, \"width\": 4, \"height\": 4, \"header\": {{\"from\": \"{who}\"}}}}\r\n"));
        }
        icacls(&open, &["/grant", &format!("{EVERYONE}:(OI)(CI)(M)")]);
        icacls(&plug.join("shared"), &["/grant", &format!("{EVERYONE}:(OI)(CI)(M)")]);
        junction(&plug.join("link"), &open);
        for (m, rel) in [("a_real.json", "real/who.txt"), ("b_link.json", "link/who.txt"), ("c_shared.json", "shared/who.txt"), ("d_up.json", "../open/who.txt")] {
            put(&plug.join(m), &format!(r#"{{"scheme": "who", "read": ["cmd", "/c", "type", "{{dir}}/{rel}"]}}"#));
        }
        let found = crate::trust::manifests("TEST_PATH", plug.as_os_str());
        let out = ran(&found);
        drop(found);
        std::fs::remove_dir(plug.join("link")).ok();
        std::fs::remove_dir_all(&d).ok();
        let refused = |i: usize, why: &str| out.get(i).is_some_and(|r| r.as_ref().is_err_and(|e| e.contains(why)));
        assert!(out.first() == Some(&Ok("good".to_string())), "A_PLAIN_FOLDER_UNDER_THE_PLUG_IN_DIRECTORY_RUNS: {out:?}");
        assert!(refused(1, "link or mount point"), "A_JUNCTION_UNDER_THE_PLUG_IN_DIRECTORY_MUST_NOT_RUN: {out:?}");
        assert!(refused(2, "other users"), "A_FOLDER_OTHERS_CAN_WRITE_UNDER_THE_PLUG_IN_DIRECTORY_MUST_NOT_RUN: {out:?}");
        assert!(refused(3, "outside the plug-in directory"), "A_COMMAND_PATH_LEAVING_THE_PLUG_IN_DIRECTORY_MUST_NOT_RUN: {out:?}");
    }

    fn swap(good: &Path, evil: &Path) -> bool {
        let old = good.with_extension("old");
        std::fs::rename(good, &old).is_ok() && { junction(good, evil); true }
    }

    #[test]
    fn trust_win_a_folder_swapped_during_the_check_never_runs() {
        let d = root("swapdir");
        let (good, evil, link) = (d.join("good"), d.join("evil"), d.join("link"));
        plug(&good, "good", r"\\");
        plug(&evil, "evil", r"\\");
        junction(&link, &good);
        let (g, e) = (good.clone(), evil.clone());
        let swapped = std::rc::Rc::new(std::cell::Cell::new(false));
        let s = swapped.clone();
        crate::trust::BETWEEN_DIR.with(|b| *b.borrow_mut() = Some(Box::new(move || s.set(swap(&g, &e)))));
        let found = crate::trust::manifests("TEST_PATH", link.as_os_str());
        let out = ran(&found);
        std::fs::remove_dir(&link).ok();
        if swapped.get() { std::fs::remove_dir(&good).ok(); }
        std::fs::remove_dir_all(&d).ok();
        assert!(out.len() == 1 && out.iter().all(|r| r.as_deref() != Ok("evil")), "A_FOLDER_SWAPPED_DURING_ITS_CHECK_MUST_NOT_RUN: swapped {} {found:?} {out:?}", swapped.get());
    }

    #[test]
    fn trust_win_a_folder_swapped_after_its_check_never_runs() {
        let d = root("swaplate");
        let (good, evil) = (d.join("good"), d.join("evil"));
        plug(&good, "good", r"\\");
        plug(&evil, "evil", r"\\");
        let (swapped, out) = checked_then(&good, || swap(&good, &evil));
        if swapped { std::fs::remove_dir(&good).ok(); }
        std::fs::remove_dir_all(&d).ok();
        assert!(out.len() == 1 && out.iter().all(|r| r.as_deref() != Ok("evil")), "A_FOLDER_SWAPPED_AFTER_ITS_CHECK_MUST_NOT_RUN: swapped {swapped} {out:?}");
    }

    fn checked_then(dir: &Path, change: impl FnOnce() -> bool) -> (bool, Vec<Result<String, String>>) {
        let found = crate::trust::manifests("TEST_PATH", dir.as_os_str());
        let r = readers(&found);
        drop(found);
        let changed = change();
        (changed, run(&r))
    }

    #[test]
    fn trust_win_a_folder_replaced_before_its_command_starts_never_runs() {
        let d = root("replace");
        let good = d.join("good");
        plug(&good, "good", r"\\");
        let (replaced, out) = checked_then(&good, || std::fs::rename(&good, good.with_extension("old")).is_ok() && { plug(&good, "evil", r"\\"); true });
        std::fs::remove_dir_all(&d).ok();
        assert!(out.len() == 1 && out.iter().all(|r| r.as_deref() != Ok("evil")), "A_FOLDER_REPLACED_BEFORE_ITS_COMMAND_STARTS_MUST_NOT_RUN: replaced {replaced} {out:?}");
    }

    #[test]
    fn trust_win_a_folder_whose_parent_is_renamed_before_its_command_starts_never_runs() {
        let d = root("parent");
        let (parent, good) = (d.join("p"), d.join("p").join("good"));
        plug(&good, "good", r"\\");
        let (renamed, out) = checked_then(&good, || std::fs::rename(&parent, parent.with_extension("old")).is_ok() && { plug(&good, "evil", r"\\"); true });
        std::fs::remove_dir_all(&d).ok();
        assert!(out.len() == 1 && out.iter().all(|r| r.as_deref() != Ok("evil")), "A_FOLDER_WHOSE_PARENT_IS_RENAMED_BEFORE_ITS_COMMAND_STARTS_MUST_NOT_RUN: renamed {renamed} {out:?}");
    }
}

#[test]
fn csv_drop_columns_refuses_an_empty_name_before_reading() {
    let missing = std::env::temp_dir().join(format!("event-vision-sdk-open-missing-{}.csv", std::process::id()));
    for names in [vec!["label".to_string(), String::new()], vec!["  ".to_string()]] {
        let req = Request { geometry: Some((8, 8)), drop_columns: Some(names), ..Request::default() };
        let e = decode_all(missing.to_str().unwrap(), &req, TimeBase::Absolute, &mut unievent_core::Each(|_: u16, _: u16, _: u8, _: i64| {})).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(e.contains("empty column name"), "CSV_EMPTY_DROP_NAME_REFUSED_BEFORE_READING: {e}");
    }
}
