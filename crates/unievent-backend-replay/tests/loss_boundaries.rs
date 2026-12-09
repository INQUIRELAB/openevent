//! Streaming and full recovery agree on native supervisor boundaries after End.
use std::io;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use unievent_contract::*;
use unievent_core::{BootId, ClockEpochId, ConfigRef, StreamId};
use unievent_record::{recover, Body, Mode, Probe, Recorder, SessionRecorder, Settings, Storage};
use unievent_session::{LostBy, Reason, Recorder as SessionSink};
static SERIAL: Mutex<()> = Mutex::new(());
struct Fast;
impl Probe for Fast {
    fn elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::from_nanos(1) }
    fn write_all(&mut self, _: &[u8]) -> io::Result<()> { Ok(()) }
    fn sync_data(&mut self) -> io::Result<()> { Ok(()) }
}
fn declaration(boot: u64) -> BackendContract<'static> {
    BackendContract {
        identity: Identity { stream: StreamId(1), boot: BootId(boot), sensor: "sensor", serial: None, versions: &[] },
        acquisition: Acquisition { boundary: Boundary::SensorWords, format: "EVT21", preservation: Preservation::ByteExact, aux: &[] },
        observation: Observation { counters: &[], blind_spots: &[] },
        clock: ClockContract { tick_hz: 0, epochs: &[], lateness: None, host_stamps: None },
        configuration: &[],
        resources: Resources { max_rate: None, scratch: &[], bus: "test", memory: "owned", max_packet: 4096 },
        integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
    }
}
fn wire(d: &BackendContract, seq: u64, record: Record<'_>) -> Vec<u8> {
    let p = Packet { stream: d.identity.stream, boot: d.identity.boot, contract: d.digest(), seq,
        clock_epoch: ClockEpochId(0), tick_hz: 0, ticks: None, config: ConfigRef::Transition(unievent_core::ConfigEpochId(0)), coverage: Coverage::Packet,
        evidence: Entries::from(&[][..]), extensions: Extensions::from(&[][..]), record };
    let mut wire = vec![0; 4096];
    let len = p.encode(&mut wire).unwrap(); wire.truncate(len); wire
}
fn settings(stall: Duration) -> Settings {
    let mut s = Settings { level: unievent_record::Level::Close, sync_stall: stall, ..Settings::default() };
    s.storage.probe_bytes = 4096;
    s.storage.frame_ceiling = 1; s.storage.byte_ceiling = 1; s.storage.evidence_ceiling = 0;
    s
}
fn recorder<S: Storage>(out: S, stall: Duration) -> Recorder<S> {
    let mut r = Recorder::open(out, settings(stall), &mut Fast, [1; 16], 0, 0).unwrap();
    r.source(&declaration(1), 0).unwrap(); r
}
#[derive(Clone)]
struct Shared(Arc<Mutex<Vec<u8>>>);
impl Storage for Shared {
    fn write_elapsed(&self, _: Instant) -> Duration { Duration::ZERO }
    fn sync_elapsed(&self, _: Instant) -> Duration { Duration::ZERO }
    fn write_all(&mut self, b: &[u8]) -> io::Result<()> { self.0.lock().unwrap().extend_from_slice(b); Ok(()) }
    fn sync_data(&mut self) -> io::Result<()> { Ok(()) }
}

struct ArchiveRestart { boot: u64, step: u8, endless: bool, empty_before: u64 }
impl unievent_backend::Backend<'static> for ArchiveRestart {
    fn contract(&self) -> BackendContract<'static> { declaration(self.boot) }
    fn control(&self) -> Arc<dyn unievent_backend::Control> { Arc::new(unievent_backend::NoControl) }
    fn stop(&mut self) { self.step = 1; }
    fn restart(&mut self) -> io::Result<()> { self.boot += 1; self.step = 0; Ok(()) }
    fn poll(&mut self, _: Instant) -> io::Result<unievent_backend::Poll<'_>> {
        if self.boot > 1 && (self.boot <= self.empty_before || self.endless) { return Err(io::Error::new(io::ErrorKind::BrokenPipe, "packetless boot failure")); }
        if self.step > 1 { return Ok(unievent_backend::Poll::Ended); }
        let d = declaration(self.boot);
        let seq = u64::from(self.step) + 1;
        let record = if self.step == 0 { Record::RawPacket(if self.boot == 1 { b"first" } else { b"second" }) }
            else { Record::End { last_committed_seq: 1, tail: if self.boot == 1 { Tail::Uncertain(unievent_core::count::Count::at_least(unievent_core::count::Unit::Packets, 1)) } else { Tail::Complete } } };
        self.step += 1;
        Ok(unievent_backend::Poll::Packet(Packet { stream: d.identity.stream, boot: d.identity.boot,
            contract: d.digest(), seq, clock_epoch: ClockEpochId(0), tick_hz: 0, ticks: None,
            config: ConfigRef::Transition(unievent_core::ConfigEpochId(0)), coverage: Coverage::Packet,
            evidence: Entries::from(&[][..]), extensions: Extensions::from(&[][..]), record }))
    }
}

fn native_archive(empty_before: u64, endless: bool) -> (unievent_session::Health, Vec<u8>) {
    let _runtime = unievent_record::seam::deterministic();
    let now = Instant::now();
    let bytes = Shared(Arc::new(Mutex::new(Vec::new())));
    let sink = SessionRecorder::new(recorder(bytes.clone(), Duration::from_secs(2))).unwrap();
    let mut builder = unievent_session::Builder::new(unievent_session::Config { slots: 64, reserve: 4, ..Default::default() }).unwrap();
    builder.clock(Arc::new(move || now));
    builder.supervise(unievent_session::Supervise { attempts: if endless { 2 } else { 4 }, backoff: Duration::ZERO, max_backoff: Duration::ZERO, silent: None });
    builder.record("archive", unievent_session::Lane { credits: 16, control: 16, policy: unievent_session::Policy::Required { fail: true } }, Box::new(sink)).unwrap();
    let health = builder.start(ArchiveRestart { boot: 1, step: 0, endless, empty_before }).finish(Duration::from_secs(5)).unwrap();
    let archive = bytes.0.lock().unwrap().clone();
    (health, archive)
}

use unievent_backend_replay::{RecordedReplay, ReplayLimits};
fn projection(records: Vec<unievent_record::Rec>) -> Vec<(u64, u64, String, Body)> {
    records.into_iter().map(|r| (r.ord, r.arrival_ns, r.topic, r.body)).collect()
}
#[test]
fn today_native_marked_boundaries_match_recovery() {
    let _serial = SERIAL.lock().unwrap();
    let mut failures = Vec::new();
    for (name, empty_before, endless) in [("uncertain End then restart", 1, false), ("packetless restarts then success", 3, false), ("packetless restarts exhausted", 3, true)] {
        let (_, bytes) = native_archive(empty_before, endless);
        let expected = match recover(&bytes, Mode::Strict, &[], &[]) {
            Ok(recovery) => projection(recovery.records),
            Err(error) => { failures.push(format!("{name}: strict archive invalid: {error:?}")); continue; }
        };
        let mut replay = RecordedReplay::open(&bytes, ReplayLimits::default()).unwrap();
        match replay.by_ref().collect::<io::Result<Vec<_>>>() {
            Ok(records) => if projection(records) != expected { failures.push(format!("{name}: recorded ordinals, bodies or wire bytes changed")); },
            Err(error) => failures.push(format!("{name}: {error}")),
        }
        if replay.uncertain(1, 1) != Some(true) { failures.push(format!("{name}: uncertain boot became complete")); }
    }
    assert!(failures.is_empty(), "native between-boot streaming replay failed: {failures:?}");
}


fn ordinary_gap_archive(terminate: bool) -> Vec<u8> {
    let _runtime = unievent_record::seam::deterministic();
    let now = Instant::now();
    let bytes = Shared(Arc::new(Mutex::new(Vec::new())));
    let mut sink = SessionRecorder::new(recorder(bytes.clone(), Duration::from_secs(2))).unwrap();
    sink.packet(1, &wire(&declaration(1), 1, Record::RawPacket(b"first")), now).unwrap();
    sink.lost(2, 2, LostBy::Source).unwrap();
    sink.packet(3, &wire(&declaration(1), 3, Record::RawPacket(b"third")), now).unwrap();
    if terminate { sink.uncertain(3).unwrap(); }
    else { sink.packet(4, &wire(&declaration(1), 4, Record::End { last_committed_seq: 3, tail: Tail::Complete }), now).unwrap(); }
    sink.close(&Reason::Stopped).unwrap();
    let archive = bytes.0.lock().unwrap().clone();
    assert!(recover(&archive, Mode::Strict, &[], &[]).is_ok());
    archive
}
// Re-sign edited JSON and rebuild chunk/data CRCs. The negative fixtures exercise semantic rejection,
// rather than failing because an edited byte no longer matches its checksum.
fn rewrite_marker(bytes: &[u8], kind: &str, edit: impl Fn(&mut unievent_record::JsonValue)) -> Vec<u8> {
    use unievent_record::{mcap, Crc};
    let mut output = bytes[..8].to_vec();
    let mut at = 8;
    while let Some((op, body, end)) = mcap::record_at(bytes, at) {
        if op == mcap::CHUNK {
            let mut cur = mcap::Cur::new(body);
            let (start, stop) = (cur.u64().unwrap(), cur.u64().unwrap());
            let _ = (cur.u64(), cur.u32()); assert_eq!(cur.str(), Some(""));
            let n = cur.u64().unwrap() as usize; let inside = cur.take(n).unwrap();
            let (mut offset, mut records) = (0, Vec::new());
            while let Some((inner_op, inner, inner_end)) = mcap::record_at(inside, offset) {
                let mut rewritten = None;
                if inner_op == mcap::MESSAGE && inner.get(22) == Some(&b'{') {
                    let mut value: unievent_record::JsonValue = std::str::from_utf8(&inner[22..]).unwrap().parse().unwrap();
                    if value["t"] == kind {
                        edit(&mut value); value.as_object_mut().unwrap().remove("crc32c");
                        let mut prefix = value.to_string(); prefix.pop();
                        let crc = Crc::c().update(&[1; 16]).update(prefix.as_bytes()).value();
                        let signed = format!("{prefix},\"crc32c\":\"{crc:08x}\"}}");
                        rewritten = Some(mcap::Body::default().raw(&inner[..22]).raw(signed.as_bytes()).record(mcap::MESSAGE));
                    }
                }
                records.extend_from_slice(&rewritten.unwrap_or_else(|| inside[offset..inner_end].to_vec()));
                offset = inner_end;
            }
            output.extend_from_slice(&mcap::Body::default().u64(start).u64(stop).u64(records.len() as u64)
                .u32(unievent_record::crc32(&records)).str("").u64(records.len() as u64).raw(&records).record(mcap::CHUNK));
        } else if op == mcap::DATA_END {
            let crc = unievent_record::crc32(&output);
            output.extend_from_slice(&mcap::Body::default().u32(crc).record(mcap::DATA_END));
        } else { output.extend_from_slice(&bytes[at..end]); }
        at = end;
    }
    output
}
#[test]
fn marked_boundary_guards_match_recovery() {
    use unievent_record::JsonValue as Value;
    let _serial = SERIAL.lock().unwrap();
    let (_, single) = native_archive(1, false);
    let (_, exhausted) = native_archive(3, true);
    let before_end_gap = ordinary_gap_archive(false);
    let before_end_termination = ordinary_gap_archive(true);
    let cases = [
        ("unmarked post-End gap", rewrite_marker(&single, "session_gap", |v| { v.as_object_mut().unwrap().remove("between_boots"); })),
        ("wrong gap provenance", rewrite_marker(&single, "session_gap", |v| v["by"] = Value::String("lane".into()))),
        ("nonadjacent boundary", rewrite_marker(&single, "session_gap", |v| { v["first"] = Value::String("4".into()); v["last"] = Value::String("4".into()); })),
        ("nonboolean gap flag", rewrite_marker(&single, "session_gap", |v| v["between_boots"] = Value::String("true".into()))),
        ("boundary before End", rewrite_marker(&before_end_gap, "session_gap", |v| v["between_boots"] = Value::Bool(true))),
        ("unmarked post-End observer", rewrite_marker(&exhausted, "termination", |v| { v.as_object_mut().unwrap().remove("between_boots"); })),
        ("wrong observer", rewrite_marker(&exhausted, "termination", |v| v["observer"] = Value::String("watchdog".into()))),
        ("wrong observer frontier", rewrite_marker(&exhausted, "termination", |v| v["last_admitted_seq"] = Value::String("3".into()))),
        ("nonboolean observer flag", rewrite_marker(&exhausted, "termination", |v| v["between_boots"] = Value::String("true".into()))),
        ("observer before End", rewrite_marker(&before_end_termination, "termination", |v| v["between_boots"] = Value::Bool(true))),
    ];
    for (name, bytes) in cases {
        assert!(matches!(recover(&bytes, Mode::Strict, &[], &[]), Err(unievent_record::ReadError::Strict { what: "admission replay" | "json type", .. })), "strict recovery did not reject the intended marker: {name}");
        let result = RecordedReplay::open(&bytes, ReplayLimits::default()).unwrap().collect::<io::Result<Vec<_>>>();
        assert!(result.is_err(), "streaming accepted invalid marker: {name}");
    }
}
