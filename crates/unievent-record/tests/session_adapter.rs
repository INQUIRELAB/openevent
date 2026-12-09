//! The public session adapter preserves wire packets and explicit losses, bounds waits, and catches sink panics.
use std::io;
use std::sync::{atomic::{AtomicBool, AtomicU64, Ordering}, mpsc, Arc, Mutex};
use std::time::{Duration, Instant};
use unievent_contract::*;
use unievent_core::{BootId, ClockEpochId, ConfigRef, StreamId};
use unievent_record::{recover, Body, Cause, Mode, Probe, Recorder, SessionRecorder, Settings, Storage};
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
    fn write_all(&mut self, b: &[u8]) -> io::Result<()> { self.0.lock().unwrap().extend_from_slice(b); Ok(()) }
    fn sync_data(&mut self) -> io::Result<()> { Ok(()) }
}
#[test]
fn packets_losses_uncertain_and_close_survive_strict_recovery() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let d = declaration(1);
    let bytes = Shared(Arc::new(Mutex::new(Vec::new())));
    let mut r = SessionRecorder::new(recorder(bytes.clone(), Duration::from_secs(2))).unwrap();
    let first = wire(&d, 1, Record::RawPacket(b"original"));
    SessionSink::packet(&mut r, 1, &first, Instant::now()).unwrap();
    r.lost(2, 4, LostBy::Lane).unwrap();
    let end = wire(&d, 5, Record::End { last_committed_seq: 4, tail: Tail::Complete });
    SessionSink::packet(&mut r, 5, &end, Instant::now()).unwrap();
    r.close(&Reason::SourceEnded).unwrap();
    let result = recover(&bytes.0.lock().unwrap(), Mode::Strict, &[], &[]).unwrap();
    assert!(result.records.iter().any(|r| matches!(&r.body, Body::Packet { seq: 1, bytes, .. } if bytes == &first)), "adapter changed or lost packet bytes");
    assert!(result.records.iter().any(|r| matches!(&r.body, Body::Json { t, value } if t == "session_gap" && value["first"] == "2" && value["last"] == "4" && value["by"] == "lane")), "session loss range was not archived");
    assert_eq!(result.boots[0].uncertain, Some(Cause::RecordsMissing), "End incorrectly certified a lossy recording");
    // A trailing source gap and an uncertain tail also survive; no next packet is needed to flush them.
    let bytes = Shared(Arc::new(Mutex::new(Vec::new())));
    let mut r = SessionRecorder::new(recorder(bytes.clone(), Duration::from_secs(2))).unwrap();
    SessionSink::packet(&mut r, 1, &first, Instant::now()).unwrap();
    r.lost(2, 3, LostBy::Source).unwrap();
    r.uncertain(3).unwrap(); r.close(&Reason::Stopped).unwrap();
    let result = recover(&bytes.0.lock().unwrap(), Mode::Strict, &[], &[]).unwrap();
    assert!(result.records.iter().any(|r| matches!(&r.body, Body::Json { t, value } if t == "session_gap" && value["last"] == "3" && value["by"] == "source")), "trailing source gap vanished");
    assert!(result.records.iter().any(|r| matches!(&r.body, Body::Json { t, .. } if t == "termination")), "uncertain tail vanished");
}
struct BlockSync {
    release: mpsc::Receiver<()>,
    expired: Arc<AtomicBool>,
    done: mpsc::Sender<()>,
    entered: mpsc::Sender<()>,
}
impl Drop for BlockSync { fn drop(&mut self) { let _ = self.done.send(()); } }
impl Storage for BlockSync {
    fn write_all(&mut self, _: &[u8]) -> io::Result<()> { Ok(()) }
    fn sync_data(&mut self) -> io::Result<()> {
        if !self.expired.load(Ordering::SeqCst) {
            let _ = self.entered.send(());
            let _ = self.release.recv();
            self.expired.store(true, Ordering::SeqCst);
        }
        Ok(())
    }
}
#[test]
fn stalled_worker_returns_before_storage_is_released_and_then_exits() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let (release, wait) = mpsc::channel(); let (done, exited) = mpsc::channel();
    let expired = Arc::new(AtomicBool::new(false));
    let (entered, blocked) = mpsc::channel();
    let closing = Arc::new(AtomicBool::new(false));
    let stage = closing.clone();
    let blocked = Arc::new(Mutex::new(blocked));
    let now = Instant::now();
    let _deadline = unievent_record::seam::install(Arc::new(move || now), Arc::new(move |_| {
        if stage.load(Ordering::SeqCst) {
            blocked.lock().unwrap().recv().unwrap();
            unievent_record::seam::Receive::Timeout
        } else { unievent_record::seam::Receive::Reply }
    }));
    let waits = unievent_record::seam::observe_waits();
    let storage = BlockSync { release: wait, expired: expired.clone(), done, entered };
    let mut r = SessionRecorder::new(recorder(storage, Duration::from_millis(100))).unwrap();
    closing.store(true, Ordering::SeqCst);
    let result = r.close(&Reason::Stopped);
    let finished_without_release = expired.load(Ordering::SeqCst);
    let _ = release.send(());
    exited.recv().unwrap();
    assert!(matches!(result, Err(ref e) if e.kind() == io::ErrorKind::TimedOut) && waits.within(Duration::from_millis(100)), "stalled recorder did not report TimedOut: {result:?}");
    assert!(!finished_without_release, "facade returned only after storage had completed");
    assert_eq!(r.uncertain(1).unwrap_err().kind(), io::ErrorKind::BrokenPipe);
}
struct PanicSync;
impl Storage for PanicSync {
    fn write_all(&mut self, _: &[u8]) -> io::Result<()> { Ok(()) }
    fn sync_data(&mut self) -> io::Result<()> { panic!("injected sync panic"); }
}
#[test]
fn storage_panic_is_an_error_at_the_session_boundary() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let mut r = SessionRecorder::new(recorder(PanicSync, Duration::from_secs(2))).unwrap();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| r.close(&Reason::Stopped)));
    assert!(matches!(result, Ok(Err(ref e)) if e.to_string().contains("panicked")), "storage panic escaped or was hidden: {result:?}");
}
#[test]
fn restart_requires_new_source_and_preserves_declarations() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let d2 = declaration(2);
    let bytes = Shared(Arc::new(Mutex::new(Vec::new())));
    let mut r = SessionRecorder::new(recorder(bytes.clone(), Duration::from_secs(2))).unwrap();
    r.source(&d2).unwrap();
    let end = wire(&d2, 1, Record::End { last_committed_seq: 0, tail: Tail::Complete });
    SessionSink::packet(&mut r, 1, &end, Instant::now()).unwrap();
    r.close(&Reason::SourceEnded).unwrap();
    let result = recover(&bytes.0.lock().unwrap(), Mode::Strict, &[], &[]).unwrap();
    assert!(result.records.iter().any(|r| matches!(&r.body, Body::Meta { name, map } if name == "event_vision_sdk.source" && map["boot"] == "2")), "restart declaration vanished");
    let mut r = SessionRecorder::new(recorder(Vec::new(), Duration::from_secs(2))).unwrap();
    let error = SessionSink::packet(&mut r, 1, &end, Instant::now()).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData, "unbound boot used stale declaration");
}
#[test]
fn packet_limit_is_checked_before_queueing() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let mut r = SessionRecorder::new(recorder(Vec::new(), Duration::from_secs(2))).unwrap();
    assert_eq!(SessionSink::packet(&mut r, 1, &[0; 4097], Instant::now()).unwrap_err().kind(), io::ErrorKind::InvalidInput);
}

struct WriteGate(Arc<AtomicBool>);
impl Storage for WriteGate {
    fn write_all(&mut self, _: &[u8]) -> io::Result<()> {
        if self.0.load(Ordering::SeqCst) { Err(io::Error::new(io::ErrorKind::PermissionDenied, "injected write denial")) } else { Ok(()) }
    }
    fn sync_data(&mut self) -> io::Result<()> { Ok(()) }
}
#[test]
fn adapter_preserves_io_error_kind() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let flag = Arc::new(AtomicBool::new(false));
    let mut r = SessionRecorder::new(recorder(WriteGate(flag.clone()), Duration::from_secs(2))).unwrap();
    flag.store(true, Ordering::SeqCst);
    let bytes = wire(&declaration(1), 1, Record::RawPacket(b"bytes"));
    let error = SessionSink::packet(&mut r, 1, &bytes, Instant::now()).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::PermissionDenied, "adapter erased the storage IO error kind");
}
#[test]
fn source_history_has_an_explicit_rotation_limit() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let mut r = recorder(Vec::new(), Duration::from_secs(2));
    for boot in 2..=unievent_record::MAX_SOURCES as u64 { r.source(&declaration(boot), boot).unwrap(); }
    let error = r.source(&declaration(unievent_record::MAX_SOURCES as u64 + 1), 0).unwrap_err();
    assert!(error.to_string().contains("rotate archive"), "source limit failed without an explicit rotation request: {error}");
}

#[test]
fn session_loss_does_not_disable_later_admission_checks() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    for after_end in [false, true] {
        let d = declaration(1);
        let bytes = Shared(Arc::new(Mutex::new(Vec::new())));
        let mut r = SessionRecorder::new(recorder(bytes.clone(), Duration::from_secs(2))).unwrap();
        let first = wire(&d, 1, Record::RawPacket(b"original"));
        SessionSink::packet(&mut r, 1, &first, Instant::now()).unwrap();
        r.lost(2, 3, LostBy::Lane).unwrap();
        let next = if after_end { Record::End { last_committed_seq: 3, tail: Tail::Complete } } else { Record::RawPacket(b"next") };
        SessionSink::packet(&mut r, 4, &wire(&d, 4, next), Instant::now()).unwrap();
        let seq = if after_end { 5 } else { 4 };
        SessionSink::packet(&mut r, seq, &wire(&d, seq, Record::RawPacket(b"impossible")), Instant::now()).unwrap();
        r.close(&Reason::Stopped).unwrap();
        let result = recover(&bytes.0.lock().unwrap(), Mode::Strict, &[], &[]);
        assert!(matches!(result, Err(unievent_record::ReadError::Strict { what: "admission replay", .. })),
            "session gap disabled admission checks (after_end={after_end}): {result:?}");
    }
}

#[test]
fn exact_clock_pair_preserves_arrival_stamp() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let bytes = Shared(Arc::new(Mutex::new(Vec::new())));
    let origin = Instant::now() - Duration::from_secs(1);
    let mut r = SessionRecorder::with_clock(recorder(bytes.clone(), Duration::from_secs(2)), origin, 1000).unwrap();
    let arrived = origin + Duration::from_millis(37);
    SessionSink::packet(&mut r, 1, &wire(&declaration(1), 1, Record::RawPacket(b"bytes")), arrived).unwrap();
    r.close(&Reason::Stopped).unwrap();
    let result = recover(&bytes.0.lock().unwrap(), Mode::Strict, &[], &[]).unwrap();
    assert!(result.records.iter().any(|r| matches!(&r.body, Body::Packet { seq: 1, .. }) && r.arrival_ns == 37_001_000), "exact arrival clock pair was shifted");
}

struct SignalExit(mpsc::Sender<()>);
impl Drop for SignalExit { fn drop(&mut self) { let _ = self.0.send(()); } }
impl Storage for SignalExit {
    fn write_all(&mut self, _: &[u8]) -> io::Result<()> { Ok(()) }
    fn sync_data(&mut self) -> io::Result<()> { Ok(()) }
}
#[test]
fn blocked_factory_times_out_and_releases_its_worker_after_returning() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let (release, wait) = mpsc::channel();
    let (entered, starting) = mpsc::channel();
    let (done, exited) = mpsc::channel();
    let expired = Arc::new(AtomicBool::new(false));
    let timeout_flag = expired.clone();
    let starting = Arc::new(Mutex::new(starting));
    let now = Instant::now();
    let _deadline = unievent_record::seam::install(Arc::new(move || now), Arc::new(move |_| {
        starting.lock().unwrap().recv().unwrap();
        unievent_record::seam::Receive::Timeout
    }));
    let waits = unievent_record::seam::observe_waits();
    let result = SessionRecorder::from_factory(Duration::from_millis(100), 4096, (Instant::now(), 0), move || {
        entered.send(()).unwrap();
        let _ = wait.recv();
        timeout_flag.store(true, Ordering::SeqCst);
        Ok(recorder(SignalExit(done), Duration::from_millis(100)))
    });
    let timed_out = matches!(result, Err(ref e) if e.kind() == io::ErrorKind::TimedOut);
    drop(result);
    let waited_for_factory = expired.load(Ordering::SeqCst);
    let _ = release.send(());
    let worker_exited = exited.recv().is_ok();
    assert!(timed_out && !waited_for_factory && worker_exited && waits.within(Duration::from_millis(100)),
        "startup waited for factory release or failed to retire: timeout={timed_out}, expired={waited_for_factory}, exited={worker_exited}");
}
#[test]
fn factory_checks_actual_packet_bound_and_preserves_open_errors() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let result = SessionRecorder::from_factory(Duration::from_secs(2), 1024, (Instant::now(), 0), || Ok(recorder(Vec::new(), Duration::from_secs(2))));
    assert!(matches!(result, Err(ref e) if e.kind() == io::ErrorKind::InvalidInput), "factory exceeded the promised packet bound");
    let result = SessionRecorder::<Vec<u8>>::from_factory(Duration::from_secs(2), 4096, (Instant::now(), 0), || Err(io::Error::new(io::ErrorKind::PermissionDenied, "denied")));
    assert!(matches!(result, Err(ref e) if e.kind() == io::ErrorKind::PermissionDenied), "factory erased open error kind");
}

struct KindSync;
impl Storage for KindSync {
    fn write_all(&mut self, _: &[u8]) -> io::Result<()> { Ok(()) }
    fn sync_data(&mut self) -> io::Result<()> { Err(io::Error::new(io::ErrorKind::PermissionDenied, "injected sync denial without errno")) }
}
#[test]
fn adapter_preserves_sync_error_kind_without_errno() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let mut r = SessionRecorder::new(recorder(KindSync, Duration::from_secs(2))).unwrap();
    let error = r.close(&Reason::Stopped).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::PermissionDenied, "adapter erased final sync IO kind");
}

fn archive_after_explicit_loss(seq: u64, record: Record<'_>, finish: bool) -> Vec<u8> {
    let d = declaration(1);
    let bytes = Shared(Arc::new(Mutex::new(Vec::new())));
    let mut s = settings(Duration::from_secs(2)); s.chunk_raw_bytes = 1;
    let mut writer = Recorder::open(bytes.clone(), s, &mut Fast, [1; 16], 0, 0).unwrap();
    writer.source(&d, 0).unwrap();
    let mut r = SessionRecorder::new(writer).unwrap();
    SessionSink::packet(&mut r, 1, &wire(&d, 1, Record::RawPacket(b"first")), Instant::now()).unwrap();
    r.lost(2, 5, LostBy::Lane).unwrap();
    SessionSink::packet(&mut r, seq, &wire(&d, seq, record), Instant::now()).unwrap();
    if finish {
        SessionSink::packet(&mut r, 6, &wire(&d, 6, Record::RawPacket(b"later")), Instant::now()).unwrap();
        SessionSink::packet(&mut r, 7, &wire(&d, 7, Record::End { last_committed_seq: 6, tail: Tail::Complete }), Instant::now()).unwrap();
    }
    r.close(&Reason::Stopped).unwrap();
    let result = bytes.0.lock().unwrap().clone(); result
}
#[test]
fn session_gap_frontier_rejects_overlapping_owned_packets_and_behind_heartbeats() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    for (seq, record) in [(3, Record::RawPacket(b"inside")), (5, Record::RawPacket(b"at lost boundary")), (3, Record::Progress(Progress::Heartbeat))] {
        let bytes = archive_after_explicit_loss(seq, record, false);
        let result = recover(&bytes, Mode::Strict, &[], &[]);
        assert!(matches!(result, Err(unievent_record::ReadError::Strict { what: "admission replay", .. })),
            "explicit loss frontier accepted contradictory packet at seq {seq}: {result:?}");
    }
}
#[test]
fn session_gap_frontier_allows_bare_heartbeat_at_boundary_without_ownership() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let bytes = archive_after_explicit_loss(5, Record::Progress(Progress::Heartbeat), true);
    let result = recover(&bytes, Mode::Strict, &[], &[]);
    assert!(result.is_ok(), "loss frontier equality rejected a bare heartbeat: {result:?}");
    let result = result.unwrap();
    assert_eq!(result.boots[0].uncertain, Some(Cause::RecordsMissing));
    assert_eq!(result.boots[0].last_seq.get("control"), None, "bare heartbeat acquired a sequence in archive recovery");
    assert_eq!(result.boots[0].last_seq.get("raw"), Some(&6));
}
#[test]
fn complete_end_cannot_commit_before_explicit_loss_frontier() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let bytes = archive_after_explicit_loss(6, Record::End { last_committed_seq: 1, tail: Tail::Complete }, false);
    let result = recover(&bytes, Mode::Strict, &[], &[]);
    assert!(matches!(result, Err(unievent_record::ReadError::Strict { what: "admission replay", .. })),
        "Complete End committed below explicit loss frontier: {result:?}");
}


#[test]
fn today_packet_copy_is_counted_even_when_storage_fails() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let flag = Arc::new(AtomicBool::new(false));
    let mut recorder = SessionRecorder::new(recorder(WriteGate(flag.clone()), Duration::from_secs(2))).unwrap();
    let copies = Arc::new(unievent_session::Copies::default());
    SessionSink::set_copies(&mut recorder, Arc::clone(&copies));
    flag.store(true, Ordering::SeqCst);
    let bytes = wire(&declaration(1), 1, Record::RawPacket(b"copied before failure"));
    assert!(SessionSink::packet(&mut recorder, 1, &bytes, Instant::now()).is_err());
    let count = copies.counts().into_iter().find(|c| c.0 == unievent_session::RECORDER_COPY).unwrap().1;
    assert_eq!(count, 1, "FAILED_WRITE_PACKET_COPY_UNACCOUNTED");
}

#[test]
fn today_short_closed_archive_has_proven_durability() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let mut r = recorder(Vec::new(), Duration::from_secs(2));
    r.refused(1, 1, b"short", 1).unwrap();
    let (bytes, state) = r.close(unievent_record::CloseReason::Stop, 2).unwrap();
    assert_eq!(state, unievent_record::CloseState::Done);
    let recovery = recover(&bytes, Mode::Strict, &[], &[]).unwrap();
    assert!(recovery.closed);
    assert_eq!(recovery.durability, unievent_record::DurabilityLabel::Covered, "clean short close omitted a real sync acknowledgement");
}

struct NoSpaceSync;
impl Storage for NoSpaceSync {
    fn write_all(&mut self, _: &[u8]) -> io::Result<()> { Ok(()) }
    fn sync_data(&mut self) -> io::Result<()> { Err(io::Error::from_raw_os_error(28)) }
}
#[test]
fn today_periodic_sync_enospc_reaches_adapter_caller() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let mut s = settings(Duration::from_secs(2));
    s.level = unievent_record::Level::Chunk;
    let mut writer = Recorder::open(NoSpaceSync, s, &mut Fast, [1; 16], 0, 0).unwrap();
    writer.source(&declaration(1), 0).unwrap();
    let mut r = SessionRecorder::new(writer).unwrap();
    // A 4 KiB packet limit does not flush this first chunk. Declaring the next boot closes it and syncs.
    SessionSink::packet(&mut r, 1, &wire(&declaration(1), 1, Record::RawPacket(b"bytes")), Instant::now()).unwrap();
    let result = r.source(&declaration(2));
    assert!(matches!(result, Err(ref e) if e.raw_os_error() == Some(28)), "periodic sync ENOSPC was swallowed or changed: {result:?}");
    assert_eq!(r.uncertain(1).unwrap_err().kind(), io::ErrorKind::BrokenPipe);
}


struct SyncTrace {
    bytes: Shared,
    calls: Arc<std::sync::atomic::AtomicUsize>,
    fail_at: usize,
}
impl Storage for SyncTrace {
    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> { self.bytes.write_all(bytes) }
    fn sync_data(&mut self) -> io::Result<()> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        if call == self.fail_at { Err(io::Error::from_raw_os_error(28)) } else { Ok(()) }
    }
}
#[test]
fn close_durability_uses_real_sync_proof_even_when_a_sync_fails() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    for fail_at in [1, 2] {
        let bytes = Shared(Arc::new(Mutex::new(Vec::new())));
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let storage = SyncTrace { bytes: bytes.clone(), calls: calls.clone(), fail_at };
        let mut r = recorder(storage, Duration::from_secs(2));
        r.refused(1, 1, b"short", 1).unwrap();
        let (_, state) = r.close(unievent_record::CloseReason::Stop, 2).unwrap();
        assert_eq!(state, unievent_record::CloseState::DoneUnsynced(28));
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        let recovery = recover(&bytes.0.lock().unwrap(), Mode::Strict, &[], &[]).unwrap();
        assert!(recovery.closed);
        let expected = if fail_at == 1 { unievent_record::DurabilityLabel::None } else { unievent_record::DurabilityLabel::Covered };
        assert_eq!(recovery.durability, expected, "closed fabricated durability or erased surviving proof");
        assert_eq!(recovery.records.iter().filter(|r| matches!(&r.body, Body::Json { t, .. } if t == "durable_up_to")).count(), usize::from(fail_at == 2));
    }
}


struct RestartOnce { boot: u64, step: u8 }
impl unievent_backend::Backend<'static> for RestartOnce {
    fn contract(&self) -> BackendContract<'static> { declaration(self.boot) }
    fn control(&self) -> Arc<dyn unievent_backend::Control> { Arc::new(unievent_backend::NoControl) }
    fn stop(&mut self) { self.step = 1; }
    fn restart(&mut self) -> io::Result<()> { self.boot += 1; self.step = 0; Ok(()) }
    fn poll(&mut self, _: Instant) -> io::Result<unievent_backend::Poll<'_>> {
        if self.boot == 1 && self.step > 0 { return Err(io::Error::new(io::ErrorKind::BrokenPipe, "injected disconnect")); }
        if self.step > 1 { return Ok(unievent_backend::Poll::Ended); }
        let d = declaration(self.boot);
        let seq = u64::from(self.step) + 1;
        let record = if self.step == 0 { Record::RawPacket(if self.boot == 1 { b"first" } else { b"second" }) }
            else { Record::End { last_committed_seq: 1, tail: Tail::Complete } };
        self.step += 1;
        Ok(unievent_backend::Poll::Packet(Packet { stream: d.identity.stream, boot: d.identity.boot,
            contract: d.digest(), seq, clock_epoch: ClockEpochId(0), tick_hz: 0, ticks: None,
            config: ConfigRef::Transition(unievent_core::ConfigEpochId(0)), coverage: Coverage::Packet,
            evidence: Entries::from(&[][..]), extensions: Extensions::from(&[][..]), record }))
    }
}
#[test]
fn today_supervised_archive_preserves_each_boot_and_local_sequence() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let bytes = Shared(Arc::new(Mutex::new(Vec::new())));
    let sink = SessionRecorder::new(recorder(bytes.clone(), Duration::from_secs(2))).unwrap();
    let mut builder = unievent_session::Builder::new(unievent_session::Config { slots: 64, reserve: 4, ..Default::default() }).unwrap();
    let now = Instant::now(); builder.clock(Arc::new(move || now));
    builder.supervise(unievent_session::Supervise { attempts: 3, backoff: Duration::ZERO, max_backoff: Duration::ZERO, silent: None });
    builder.record("archive", unievent_session::Lane { credits: 16, control: 16, policy: unievent_session::Policy::Required { fail: true } }, Box::new(sink)).unwrap();
    let health = builder.start(RestartOnce { boot: 1, step: 0 }).finish(Duration::from_secs(5)).unwrap();
    let result = recover(&bytes.0.lock().unwrap(), Mode::Strict, &[], &[]);
    assert!(result.is_ok(), "supervised restart archive failed strict recovery: {result:?}, health={health:?}");
    let recovery = result.unwrap();
    let sources: Vec<_> = recovery.records.iter().filter_map(|r| match &r.body {
        Body::Meta { name, map } if name == "event_vision_sdk.source" => Some(map["boot"].clone()), _ => None,
    }).collect();
    assert_eq!(sources, ["1", "2"], "initial declaration duplicated or restarted boot missing");
    let packets: Vec<_> = recovery.records.iter().filter_map(|r| match &r.body {
        Body::Packet { boot, seq, bytes, .. } => Some((*boot, *seq, bytes.clone())), _ => None,
    }).collect();
    assert_eq!(packets, vec![(1, 1, wire(&declaration(1), 1, Record::RawPacket(b"first"))),
        (2, 1, wire(&declaration(2), 1, Record::RawPacket(b"second"))),
        (2, 2, wire(&declaration(2), 2, Record::End { last_committed_seq: 1, tail: Tail::Complete }))], "archive rewrote packet identities across restart");
    assert_eq!(health.restarts, 1);
}

struct EndsUncertainThenComplete { boot: u64, step: u8 }
impl unievent_backend::Backend<'static> for EndsUncertainThenComplete {
    fn contract(&self) -> BackendContract<'static> { declaration(self.boot) }
    fn control(&self) -> Arc<dyn unievent_backend::Control> { Arc::new(unievent_backend::NoControl) }
    fn stop(&mut self) { self.step = 1; }
    fn restart(&mut self) -> io::Result<()> { self.boot += 1; self.step = 0; Ok(()) }
    fn poll(&mut self, _: Instant) -> io::Result<unievent_backend::Poll<'_>> {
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
#[test]
fn today_uncertain_end_restart_archive_remains_recoverable() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let bytes = Shared(Arc::new(Mutex::new(Vec::new())));
    let sink = SessionRecorder::new(recorder(bytes.clone(), Duration::from_secs(2))).unwrap();
    let mut builder = unievent_session::Builder::new(unievent_session::Config { slots: 64, reserve: 4, ..Default::default() }).unwrap();
    let now = Instant::now(); builder.clock(Arc::new(move || now));
    builder.supervise(unievent_session::Supervise { attempts: 3, backoff: Duration::ZERO, max_backoff: Duration::ZERO, silent: None });
    builder.record("archive", unievent_session::Lane { credits: 16, control: 16, policy: unievent_session::Policy::Required { fail: true } }, Box::new(sink)).unwrap();
    let health = builder.start(EndsUncertainThenComplete { boot: 1, step: 0 }).finish(Duration::from_secs(5)).unwrap();
    let result = recover(&bytes.0.lock().unwrap(), Mode::Strict, &[], &[]);
    assert!(result.is_ok(), "uncertain-End restart archive failed strict recovery: {result:?}, health={health:?}");
    let recovery = result.unwrap();
    assert!(recovery.records.iter().any(|r| matches!(&r.body, Body::Json { t, value } if t == "session_gap" && value["between_boots"] == true && value["first"] == "3" && value["last"] == "3")), "supervisor boundary count was not recorded explicitly");
    let sources: Vec<_> = recovery.records.iter().filter_map(|r| match &r.body {
        Body::Meta { name, map } if name == "event_vision_sdk.source" => Some(map["boot"].clone()), _ => None,
    }).collect();
    assert_eq!(sources, ["1", "2"], "initial declaration duplicated or restarted boot missing");
    let packets: Vec<_> = recovery.records.iter().filter_map(|r| match &r.body {
        Body::Packet { boot, seq, bytes, .. } => Some((*boot, *seq, bytes.clone())), _ => None,
    }).collect();
    assert_eq!(packets, vec![(1, 1, wire(&declaration(1), 1, Record::RawPacket(b"first"))),
        (1, 2, wire(&declaration(1), 2, Record::End { last_committed_seq: 1, tail: Tail::Uncertain(unievent_core::count::Count::at_least(unievent_core::count::Unit::Packets, 1)) })),
        (2, 1, wire(&declaration(2), 1, Record::RawPacket(b"second"))),
        (2, 2, wire(&declaration(2), 2, Record::End { last_committed_seq: 1, tail: Tail::Complete }))], "archive rewrote packet identities across restart");
    assert_eq!(health.restarts, 1);
}

// This fixture checks individual supervisor boundaries. The runtime may join adjacent queued loss ranges,
// so acknowledge consumption before allowing the fake source to trigger its next packetless restart.
struct BoundaryAcknowledged {
    inner: SessionRecorder<Shared>,
    through: Arc<AtomicU64>,
    ready: mpsc::Sender<()>,
}
impl SessionSink for BoundaryAcknowledged {
    fn set_copies(&mut self, copies: Arc<unievent_session::Copies>) { self.inner.set_copies(copies); }
    fn source(&mut self, declaration: &BackendContract<'_>) -> io::Result<()> { SessionSink::source(&mut self.inner, declaration) }
    fn packet(&mut self, seq: u64, wire: &[u8], arrived: Instant) -> io::Result<()> { SessionSink::packet(&mut self.inner, seq, wire, arrived) }
    fn lost(&mut self, first: u64, last: u64, by: LostBy) -> io::Result<()> {
        self.inner.lost(first, last, by)?;
        if by == LostBy::Source {
            self.through.store(last, Ordering::SeqCst);
            let _ = self.ready.send(());
        }
        Ok(())
    }
    fn uncertain(&mut self, after: u64) -> io::Result<()> { self.inner.uncertain(after) }
    fn close(&mut self, reason: &Reason) -> io::Result<()> { self.inner.close(reason) }
}
struct PacketlessRestarts {
    boot: u64,
    step: u8,
    endless: bool,
    acknowledged: Arc<AtomicU64>,
    ready: mpsc::Receiver<()>,
}
impl unievent_backend::Backend<'static> for PacketlessRestarts {
    fn contract(&self) -> BackendContract<'static> { declaration(self.boot) }
    fn control(&self) -> Arc<dyn unievent_backend::Control> { Arc::new(unievent_backend::NoControl) }
    fn stop(&mut self) { self.step = 1; }
    fn restart(&mut self) -> io::Result<()> { self.boot += 1; self.step = 0; Ok(()) }
    fn poll(&mut self, deadline: Instant) -> io::Result<unievent_backend::Poll<'_>> {
        if self.boot > 1 && self.step == 0 {
            let boundary = self.boot + 1;
            while self.acknowledged.load(Ordering::SeqCst) < boundary {
                match self.ready.try_recv() {
                    Ok(()) => {}
                    // Capture must retry its pending handover before this boundary can be acknowledged.
                    Err(mpsc::TryRecvError::Empty) => return Ok(unievent_backend::Poll::Pending),
                    Err(mpsc::TryRecvError::Disconnected) => return Err(io::Error::new(io::ErrorKind::BrokenPipe, "fixture boundary acknowledgement disconnected")),
                }
            }
        }
        if self.boot > 1 && (self.boot <= 3 || self.endless) { return Err(io::Error::new(io::ErrorKind::BrokenPipe, "packetless boot failure")); }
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

fn packetless_archive(endless: bool) -> (unievent_session::Health, Vec<u8>) {
    let bytes = Shared(Arc::new(Mutex::new(Vec::new())));
    let acknowledged = Arc::new(AtomicU64::new(0));
    let (ready, wait) = mpsc::channel();
    let sink = BoundaryAcknowledged {
        inner: SessionRecorder::new(recorder(bytes.clone(), Duration::from_secs(2))).unwrap(),
        through: acknowledged.clone(), ready,
    };
    let mut builder = unievent_session::Builder::new(unievent_session::Config { slots: 64, reserve: 4, ..Default::default() }).unwrap();
    let now = Instant::now(); builder.clock(Arc::new(move || now));
    builder.supervise(unievent_session::Supervise { attempts: if endless { 2 } else { 4 }, backoff: Duration::ZERO, max_backoff: Duration::ZERO, silent: None });
    builder.record("archive", unievent_session::Lane { credits: 16, control: 16, policy: unievent_session::Policy::Required { fail: true } }, Box::new(sink)).unwrap();
    let health = builder.start(PacketlessRestarts { boot: 1, step: 0, endless, acknowledged, ready: wait }).finish(Duration::from_secs(5)).unwrap();
    let archive = bytes.0.lock().unwrap().clone();
    (health, archive)
}
#[test]
fn today_packetless_restarts_then_success_preserve_archive() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let (health, bytes) = packetless_archive(false);
    let result = recover(&bytes, Mode::Strict, &[], &[]);
    assert!(result.is_ok(), "packetless restart boundaries broke archive: {result:?}, health={health:?}");
    let recovery = result.unwrap();
    let packets: Vec<_> = recovery.records.iter().filter_map(|r| match &r.body { Body::Packet { boot, seq, .. } => Some((*boot, *seq)), _ => None }).collect();
    assert_eq!(packets, [(1, 1), (1, 2), (4, 1), (4, 2)]);
    let boundaries: Vec<_> = recovery.records.iter().filter_map(|r| match &r.body { Body::Json { t, value } if t == "session_gap" && value["between_boots"] == true => Some((value["first"].as_str().unwrap().to_owned(), value["last"].as_str().unwrap().to_owned())), _ => None }).collect();
    assert_eq!(boundaries, [("3".into(), "3".into()), ("4".into(), "4".into()), ("5".into(), "5".into())]);
    assert_eq!(health.restarts, 3);
}
#[test]
fn today_packetless_restarts_exhaustion_preserves_uncertain_archive() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let (health, bytes) = packetless_archive(true);
    let result = recover(&bytes, Mode::Strict, &[], &[]);
    assert!(result.is_ok(), "packetless restart termination broke archive: {result:?}, health={health:?}");
    let recovery = result.unwrap();
    assert!(recovery.records.iter().any(|r| matches!(&r.body, Body::Json { t, value } if t == "termination" && value["between_boots"] == true && value["last_admitted_seq"] == "4")), "terminal observer did not retain the boundary frontier");
    assert_eq!(health.restarts, 2);
    assert!(recovery.boots.iter().all(|boot| boot.uncertain.is_some()));
}

#[test]
fn real_adapter_smoke() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // Exercise real bounded waits while accepting their documented expiry on a busy host.
    let mut writer = match Recorder::open(Vec::new(), settings(Duration::from_secs(2)), &mut Fast, [1; 16], 0, 0) {
        Ok(writer) => writer,
        Err(unievent_record::OpenError::Io(error)) if error.kind() == io::ErrorKind::TimedOut => return,
        Err(error) => panic!("real storage initialization failed: {error}"),
    };
    if let Err(error) = writer.source(&declaration(1), 0) {
        let error: io::Error = error.into(); assert_eq!(error.kind(), io::ErrorKind::TimedOut); return;
    }
    match SessionRecorder::new(writer) {
        Ok(mut adapter) => if let Err(error) = adapter.close(&Reason::Stopped) { assert_eq!(error.kind(), io::ErrorKind::TimedOut); },
        Err(error) => assert_eq!(error.kind(), io::ErrorKind::TimedOut),
    }
}
