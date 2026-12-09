//! The public session adapter preserves wire packets and explicit losses, bounds waits, and catches sink panics.
use std::io;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use unievent_contract::*;
use unievent_core::{BootId, ClockEpochId, ConfigRef, StreamId};
use unievent_record::{recover, Body, Mode, Probe, Recorder, SessionRecorder, Settings, Storage};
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
fn settings(stall: Duration) -> Settings {
    let mut s = Settings { level: unievent_record::Level::Close, sync_stall: stall, ..Settings::default() };
    s.storage.probe_bytes = 4096;
    s.storage.frame_ceiling = 100; s.storage.byte_ceiling = 4096; s.storage.evidence_ceiling = 4096;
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
struct RestartGapped { boot: u64, step: u8 }
impl unievent_backend::Backend<'static> for RestartGapped {
    fn contract(&self) -> BackendContract<'static> { declaration(self.boot) }
    fn control(&self) -> Arc<dyn unievent_backend::Control> { Arc::new(unievent_backend::NoControl) }
    fn stop(&mut self) { self.step = 2; }
    fn restart(&mut self) -> io::Result<()> { self.boot += 1; self.step = 0; Ok(()) }
    fn poll(&mut self, _: Instant) -> io::Result<unievent_backend::Poll<'_>> {
        if self.boot == 1 && self.step > 0 { return Err(io::Error::new(io::ErrorKind::BrokenPipe, "injected disconnect")); }
        if self.step > 2 { return Ok(unievent_backend::Poll::Ended); }
        let d = declaration(self.boot);
        let (seq, record) = match self.step {
            0 => (1, Record::RawPacket(b"first")),
            1 => (3, Record::RawPacket(b"after a skipped packet")),
            _ => (4, Record::End { last_committed_seq: 3, tail: Tail::Complete }),
        };
        self.step += 1;
        Ok(unievent_backend::Poll::Packet(Packet { stream: d.identity.stream, boot: d.identity.boot,
            contract: d.digest(), seq, clock_epoch: ClockEpochId(0), tick_hz: 0, ticks: None,
            config: ConfigRef::Transition(unievent_core::ConfigEpochId(0)), coverage: Coverage::Packet,
            evidence: Entries::from(&[][..]), extensions: Extensions::from(&[][..]), record }))
    }
}
#[test]
fn today_restart_gap_is_boot_local() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let bytes = Shared(Arc::new(Mutex::new(Vec::new())));
    let sink = SessionRecorder::new(recorder(bytes.clone(), Duration::from_secs(2))).unwrap();
    let mut b = unievent_session::Builder::new(unievent_session::Config { slots: 64, reserve: 4, ..Default::default() }).unwrap();
    let now = Instant::now(); b.clock(Arc::new(move || now));
    b.supervise(unievent_session::Supervise { attempts: 3, backoff: Duration::ZERO, max_backoff: Duration::ZERO, silent: None });
    b.record("archive", unievent_session::Lane { credits: 16, control: 16, policy: unievent_session::Policy::Required { fail: true } }, Box::new(sink)).unwrap();
    let health = b.start(RestartGapped { boot: 1, step: 0 }).finish(Duration::from_secs(5)).unwrap();
    let result = recover(&bytes.0.lock().unwrap(), Mode::Strict, &[], &[]);
    assert!(result.is_ok(), "second boot source gap used global frontier: {result:?}, health {health:?}");
    let recovery = result.unwrap();
    assert!(recovery.records.iter().any(|r| matches!(&r.body, Body::Json { t, value } if t == "session_gap" && value["boot"] == "2" && value["first"] == "2" && value["last"] == "2")), "second boot source gap was not boot-local");
    assert!(recovery.records.iter().any(|r| matches!(&r.body, Body::Packet { boot: 2, seq: 3, .. })), "second boot packet after gap vanished");
}

struct RestartFails(RestartGapped);
impl unievent_backend::Backend<'static> for RestartFails {
    fn contract(&self) -> BackendContract<'static> { self.0.contract() }
    fn control(&self) -> Arc<dyn unievent_backend::Control> { self.0.control() }
    fn stop(&mut self) { self.0.stop() }
    fn restart(&mut self) -> io::Result<()> {
        if self.0.boot >= 2 { Err(io::Error::other("restart unavailable")) } else { self.0.restart() }
    }
    fn poll(&mut self, deadline: Instant) -> io::Result<unievent_backend::Poll<'_>> {
        if self.0.boot == 2 && self.0.step > 0 { Err(io::Error::other("second boot failed")) } else { self.0.poll(deadline) }
    }
}
#[test]
fn today_restart_termination_is_boot_local() {
    let _test = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _runtime = unievent_record::seam::deterministic();
    let bytes = Shared(Arc::new(Mutex::new(Vec::new())));
    let mut cfg = settings(Duration::from_secs(2)); cfg.storage.frame_ceiling=100; cfg.storage.byte_ceiling=4096; cfg.storage.evidence_ceiling=4096;
    let mut writer = Recorder::open(bytes.clone(), cfg, &mut Fast, [1;16], 0,0).unwrap(); writer.source(&declaration(1),0).unwrap();
    let sink = SessionRecorder::new(writer).unwrap();
    let mut b = unievent_session::Builder::new(unievent_session::Config { slots: 64, reserve: 4, ..Default::default() }).unwrap();
    let now = Instant::now(); b.clock(Arc::new(move || now));
    b.supervise(unievent_session::Supervise { attempts: 1, backoff: Duration::ZERO, max_backoff: Duration::ZERO, silent: None });
    b.record("archive", unievent_session::Lane { credits: 16, control: 16, policy: unievent_session::Policy::Required { fail: true } }, Box::new(sink)).unwrap();
    let health = b.start(RestartFails(RestartGapped { boot: 1, step: 0 })).finish(Duration::from_secs(5)).unwrap();
    let result = recover(&bytes.0.lock().unwrap(), Mode::Strict, &[], &[]);
    assert!(result.is_ok(), "second boot termination used global frontier: {result:?}, health {health:?}");
    let recovery = result.unwrap();
    assert!(recovery.records.iter().any(|r| matches!(&r.body, Body::Json { t, value } if t == "termination" && value["boot"] == "2" && value["last_admitted_seq"] == "1")), "second boot termination was not boot-local");
}
