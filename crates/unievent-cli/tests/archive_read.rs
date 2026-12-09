#[path = "support/archive.rs"] mod archive;
use std::process::Command;
#[test]
fn today_cli_reads_its_capture_archives() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-cli-mcap-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("capture.mcap");
    archive::fixture(&input);
    let out = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).arg("info").arg(&input).output().unwrap();
    assert!(out.status.success(), "info rejected a capture archive: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("format=MCAP") && text.contains("events=1") && text.contains("ledger="), "{text}");
    let output = dir.join("events.evcd");
    let out = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).arg("dump-evcd").arg(&input).arg(&output).output().unwrap();
    assert!(out.status.success(), "dump rejected a capture archive: {}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(std::fs::read(&output).unwrap(), [0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0]);
    let out = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).arg("info").arg(&input).args(["--stream", "999"]).output().unwrap();
    assert!(!out.status.success(), "unknown stream selection was accepted");
    let mut bytes = std::fs::read(&input).unwrap(); bytes.truncate(bytes.len()/2); std::fs::write(&input, bytes).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).arg("info").arg(&input).output().unwrap();
    assert!(!out.status.success() || String::from_utf8_lossy(&out.stdout).contains("TruncatedStream"), "cut archive was reported complete");
    std::fs::remove_dir_all(dir).unwrap();
}

fn evt21_archive() -> Vec<u8> {
    use unievent_contract::*;
    use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, StreamId, Unit};
    use unievent_record::{CloseReason, Recorder, Settings, SourceRates};
    let decl = BackendContract {
        identity: Identity { stream: StreamId(1), boot: BootId(1), sensor: "GenX320", serial: Some("fixture-serial"), versions: &[] },
        acquisition: Acquisition { boundary: Boundary::SensorWords, format: "EVT21", preservation: Preservation::ByteExact, aux: &[] },
        observation: Observation { counters: &[], blind_spots: &[] },
        clock: ClockContract { tick_hz: 0, epochs: &[], lateness: None, host_stamps: None },
        configuration: &[],
        resources: Resources { max_rate: Some((100, Unit::Packets)), scratch: &[], bus: "test", memory: "owned", max_packet: 1 << 17 },
        integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
    };
    let mut words = Vec::new();
    for i in 0..8192u64 {
        if i % 64 == 0 {
            words.push(8u64 << 60 | (i / 64) << 32);
        }
        words.push((i & 1) << 60 | (i % 64) << 54 | (i * 32 % 320) << 43 | (i * 13 % 320) << 32 | 1 << (i % 32));
    }
    let payload: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let settings = Settings::for_source_rates(&decl, SourceRates { frame_ceiling: 100, byte_ceiling: 1 << 24 }).unwrap();
    struct Quiet;
    impl unievent_record::Probe for Quiet {
        fn elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::from_nanos(1) }
        fn write_all(&mut self, _: &[u8]) -> std::io::Result<()> { Ok(()) }
        fn sync_data(&mut self) -> std::io::Result<()> { Ok(()) }
    }
    let mut writer = Recorder::open(Vec::new(), settings, &mut Quiet, [1; 16], 0, 0).unwrap();
    writer.source(&decl, 0).unwrap();
    for (seq, record) in [(1, Record::RawPacket(&payload)), (2, Record::End { last_committed_seq: 1, tail: StreamTail::Complete })] {
        let packet = Packet {
            stream: StreamId(1), boot: BootId(1), contract: decl.digest(), seq,
            clock_epoch: ClockEpochId(0), tick_hz: 0, ticks: None,
            config: ConfigRef::Transition(ConfigEpochId(0)), coverage: Coverage::Packet,
            evidence: Entries::from(&[][..]), extensions: Extensions::from(&[][..]), record,
        };
        let mut wire = vec![0; 1 << 17];
        let n = packet.encode(&mut wire).unwrap();
        writer.packet(&wire[..n], seq * 1000).unwrap();
    }
    writer.close(CloseReason::SourceEnd, 3000).unwrap().0
}

fn with_body_version(f: &[u8], version: u8) -> Vec<u8> {
    let u64_at = |b: &[u8], i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap()) as usize;
    let (mut out, mut at, mut changed) = (f[..8].to_vec(), 8, 0);
    while at + 9 <= f.len() {
        let (op, end) = (f[at], at + 9 + u64_at(f, at + 1));
        let mut rec = f[at..end].to_vec();
        if op == 0x06 {
            let name = u32::from_le_bytes(rec[37..41].try_into().unwrap()) as usize;
            let start = 41 + name + 8;
            let mut i = start;
            while i < rec.len() {
                let rend = i + 9 + u64_at(&rec, i + 1);
                let m = i + 9 + 22;
                if rec[i] == 0x05 && rec[m] == 1 && rec[m + 1] == 1 {
                    let header = u16::from_le_bytes([rec[m + 30], rec[m + 31]]) as usize;
                    rec[m + 24 + header + 1] = version;
                    changed += 1;
                }
                i = rend;
            }
            let crc = unievent_record::crc32(&rec[start..]);
            rec[33..37].copy_from_slice(&crc.to_le_bytes());
        }
        out.extend_from_slice(&rec);
        at = end;
    }
    out.extend_from_slice(&f[at..]);
    assert!(changed > 0, "the fixture holds no XDC body");
    out
}

#[test]
fn today_cli_names_an_archive_version_it_does_not_read() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-cli-mcap-version-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("future.mcap");
    let good = evt21_archive();
    std::fs::write(&input, &good).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).arg("info").arg(&input).output().unwrap();
    assert!(String::from_utf8_lossy(&out.stdout).contains("events=8192"), "the fixture must read at the current version: {}", String::from_utf8_lossy(&out.stdout));
    std::fs::write(&input, with_body_version(&good, 3)).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).arg("info").arg(&input).output().unwrap();
    let (text, warning) = (String::from_utf8_lossy(&out.stdout).to_string(), String::from_utf8_lossy(&out.stderr).to_string());
    std::fs::remove_dir_all(&dir).unwrap();
    let want = "unsupported archive version 3 (this reader supports up to 2)";
    assert!(text.contains(want), "LEDGER_MUST_NAME_THE_ARCHIVE_VERSION: {text}");
    assert!(warning.contains("warning: ") && warning.contains(want), "CLI_MUST_WARN_OF_THE_ARCHIVE_VERSION: {warning}");
    assert!(!text.contains("TruncatedStream"), "CLI_MUST_NOT_CALL_A_NEWER_ARCHIVE_TRUNCATED: {text}");
}

fn info(path: &std::path::Path) -> (u64, u64, serde_json::Value) {
    let out = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).arg("info").arg(path).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let field = |k: &str| text.split_whitespace().find_map(|w| w.strip_prefix(k)).unwrap_or_else(|| panic!("no {k} in {text}")).to_string();
    (field("records=").parse().unwrap(), field("events=").parse().unwrap(), serde_json::from_str(&field("ledger=")).unwrap())
}

#[test]
fn today_cli_bounds_what_an_archive_read_left_unread() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-cli-mcap-unread-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (good, bad) = (dir.join("good.mcap"), dir.join("bad.mcap"));
    let mut bytes = evt21_archive();
    std::fs::write(&good, &bytes).unwrap();
    let u64_at = |b: &[u8], i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap()) as usize;
    let (mut at, mut chunk) = (8, (0, 0));
    while at + 9 <= bytes.len() {
        let end = at + 9 + u64_at(&bytes, at + 1);
        if bytes[at] == 0x06 && end - at > chunk.1 - chunk.0 { chunk = (at, end); }
        at = end;
    }
    bytes[(chunk.0 + chunk.1) / 2] ^= 1;
    std::fs::write(&bad, &bytes).unwrap();
    let ((records, events, _), (left, read, ledger)) = (info(&good), info(&bad));
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(read < events, "the flipped byte must stop the read: {ledger}");
    let unread = ledger["anomalies"].as_array().unwrap().iter().find(|a| a["name"] == "unread_records").map(|a| a["count"].as_u64().unwrap());
    assert_eq!(unread, Some((records - left) as u64), "CLI_COUNTS_THE_UNREAD_RECORDS: {ledger}");
    let tail = ledger["records"].as_array().unwrap().iter().find(|r| r["cause"] == "TruncatedStream").unwrap();
    assert!(tail["events_hi"].as_u64().is_some_and(|hi| hi >= events - read), "CLI_UNREAD_EVENT_BOUND_HOLDS: {} unread, {tail}", events - read);
}
