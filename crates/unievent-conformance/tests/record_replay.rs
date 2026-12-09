//! Public-path regressions: exact record/replay and bounded codec state.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

// A per-test-thread maximum allocation request. Inputs are constructed before metering.
struct Largest;
thread_local! {
    static METER: Cell<bool> = const { Cell::new(false) };
    static LARGEST: Cell<usize> = const { Cell::new(0) };
    static LIVE: Cell<isize> = const { Cell::new(0) };
}
fn live(d: isize) { let _ = LIVE.try_with(|n| n.set(n.get() + d)); }
fn note(n: usize) {
    let _ = METER.try_with(|m| if m.get() { let _ = LARGEST.try_with(|p| p.set(p.get().max(n))); });
}
unsafe impl GlobalAlloc for Largest {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 { note(l.size()); live(l.size() as isize); unsafe { System.alloc(l) } }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 { note(l.size()); live(l.size() as isize); unsafe { System.alloc_zeroed(l) } }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) { live(-(l.size() as isize)); unsafe { System.dealloc(p, l) } }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 { note(n); live(n as isize - l.size() as isize); unsafe { System.realloc(p, l, n) } }
}
#[global_allocator]
static ALLOC: Largest = Largest;
static ADAPTER_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn measured<T>(f: impl FnOnce() -> T) -> (T, usize) {
    LARGEST.with(|p| p.set(0));
    METER.with(|m| m.set(true));
    let out = f();
    METER.with(|m| m.set(false));
    (out, LARGEST.with(Cell::get))
}

#[test]
fn today_codec_reuses_decoder() {
    use unievent_codec::{decode_into, encode, Error, Workspace};
    const LIMIT: u64 = 2 << 20;
    let payload: Vec<u8> = [0x8000_0001_0000_0000u64, 0x0000_0001_0000_0001, 0xe000_0000_0000_0001]
        .into_iter().cycle().take(1024).flat_map(u64::to_le_bytes).collect();
    let body = encode(&payload, 0, false, 1);
    let ws = Workspace::new(LIMIT);
    let mut out = Vec::with_capacity(payload.len());
    let first = decode_into(&body, payload.len(), false, &ws, &mut out);
    let first_equal = out == payload;
    let retained = matches!(ws.take(LIMIT), Err(Error::Budget));
    let peak = ws.peak();
    // zstd's custom allocator must stay valid even when the workspace moves.
    let ws = Box::new(ws);
    let mut repeated = true;
    for _ in 0..32 {
        out.clear();
        repeated &= decode_into(&body, payload.len(), false, &ws, &mut out).is_ok() && out == payload;
    }
    assert!(first.is_ok() && first_equal && retained && repeated && ws.peak() == peak, "XDC1 decoder was not retained and reused: first={first:?}, retained={retained}, repeat={repeated}, peak={peak}->{}", ws.peak());
}

// One valid CD followed by a y outside XDC1's 11-bit range, with an unaligned lead and tail.
fn bad_y_body() -> Vec<u8> {
    let columns: [&[u8]; 8] = [&[0, 0], &[0, 0], &[0, 0], &[1, 0], &[0, 8], &[], &[], &[]];
    let mut body = vec![3, 0, 0, 0];
    body.extend_from_slice(&2u32.to_le_bytes());
    for col in columns {
        body.extend_from_slice(&(col.len() as u32).to_le_bytes());
        body.extend_from_slice(&(col.len() as u32).to_le_bytes());
    }
    body.extend_from_slice(&[0xa1, 0xa2, 0xa3]);
    for col in columns { body.extend_from_slice(col); }
    body.extend_from_slice(&[0xb1, 0xb2]);
    body
}

#[test]
fn today_codec_failed_words_preserve_output() {
    use unievent_codec::{decode_into, Error, Workspace};
    let prefix = vec![0xc1, 0xc2, 0xc3, 0xc4];
    let mut out = prefix.clone();
    let result = decode_into(&bad_y_body(), 21, true, &Workspace::new(0), &mut out);
    assert!(result == Err(Error::Range) && out == prefix, "failed XDC1 reconstruction published partial output: {result:?}, {out:?}");
}

#[test]
fn today_codec_initializes_successful_output() {
    use unievent_codec::{decode_into, Workspace};
    let mut body = bad_y_body();
    body[72 + 3 + 9] = 0;
    let prefix = [0xc1, 0xc2, 0xc3, 0xc4];
    let mut out = prefix.to_vec();
    let result = decode_into(&body, 21, true, &Workspace::new(0), &mut out);
    let mut expected = prefix.to_vec();
    expected.extend_from_slice(&[0xa1, 0xa2, 0xa3]);
    expected.extend_from_slice(&0x0000_0001_0000_0001u64.to_le_bytes());
    expected.extend_from_slice(&0x0000_0001_0000_0001u64.to_le_bytes());
    expected.extend_from_slice(&[0xb1, 0xb2]);
    assert!(result.is_ok() && out == expected, "XDC1 must initialize every committed byte: result={result:?}, out={out:?}");
}

fn replay_options() -> unievent_backend_replay::Options<'static> {
    unievent_backend_replay::Options { stream: unievent_core::StreamId(4), boot: unievent_core::BootId(40), sensor: "record_replay-test", window: 64, max_packet: 4096, mode: unievent_backend_replay::Mode::Freewheel }
}

#[test]
fn today_replay_open_memory_is_bounded() {
    use unievent_backend_replay::Replay;
    let bytes: Vec<_> = (0..131072u64).flat_map(|i| (0x8000_0000_0000_0000 | i).to_le_bytes()).collect();
    let (opened, largest) = measured(|| Replay::open(&bytes, replay_options()));
    assert!(opened.is_ok() && largest <= 32768, "opening replay retained a file-sized index: largest allocation={largest}, opened={}", opened.is_ok());
}

fn raw_replay(file: &[u8]) -> Result<(String, Vec<u8>, bool), String> {
    use std::time::{Duration, Instant};
    use unievent_backend::{Backend, Poll};
    use unievent_backend_replay::Replay;
    use unievent_contract::{Record, Tail};
    let mut replay = Replay::open_raw(file, replay_options()).map_err(|e| format!("{e:?}"))?;
    let format = replay.contract().acquisition.format.to_string();
    let mut bytes = Vec::new();
    let mut unknown_tail = false;
    for _ in 0..1024 {
        match replay.poll(Instant::now() + Duration::from_secs(1)).map_err(|e| e.to_string())? {
            Poll::Packet(p) => match p.record {
                Record::RawPacket(b) => {
                    if p.source_bytes().map(|x| x.start) != Some(bytes.len() as u64) { return Err("wrong RAW offset".into()); }
                    bytes.extend_from_slice(b);
                }
                Record::End { tail, .. } => unknown_tail = tail == Tail::Uncertain(unievent_core::count::Count::at_least(unievent_core::Unit::Events, 0)),
                _ => {}
            },
            Poll::Ended => return Ok((format, bytes, unknown_tail)),
            Poll::Pending => return Err("freewheel replay was pending".into()),
        }
    }
    Err("replay did not end".into())
}

#[test]
fn today_raw_evt2_and_evt3_are_exact() {
    for (name, payload) in [
        ("EVT2", vec![0x00, 0x00, 0x00, 0x80, 0x01, 0x00, 0x00, 0x00, 0xab]),
        ("EVT3", vec![0x01, 0x80, 0x02, 0x00, 0x03, 0x20, 0xab]),
    ] {
        let mut file = format!("% format {name};width=320;height=320\n% end\n").into_bytes();
        file.extend_from_slice(&payload);
        let got = raw_replay(&file);
        assert!(matches!(&got, Ok((format, bytes, true)) if format == name && bytes == &payload), "RAW {name} replay changed its format, bytes, offsets, partial tail, or unknown tail count: {got:?}");
    }
}

#[test]
fn today_mcap_cannot_be_sensor_words() {
    let result = unievent_backend_replay::Replay::open(&unievent_record::mcap::MAGIC, replay_options());
    assert!(result.is_err(), "MCAP magic was published as EVT21 sensor words");
}

fn exact_archive() -> (Vec<u8>, Vec<unievent_conformance::archive::Logged>) {
    use unievent_conformance::archive::{declaration, end, raw_at, small, Session};
    let d = [declaration(1, 1, true)];
    let payload: Vec<_> = [0x8000_0001_0000_0000u64, 0x0000_0001_0000_0001, 0xe000_0000_0000_0001]
        .into_iter().cycle().take(1024).flat_map(u64::to_le_bytes).collect();
    let mut session = Session::open(small(16384), &d);
    for seq in 1..=4 { let _ = session.deliver(1, &raw_at(&d[0], seq, &payload, (seq - 1) * payload.len() as u64)); }
    let _ = session.deliver(1, &end(&d[0], 5, 4, unievent_contract::Tail::Complete));
    let log = session.log.clone();
    (session.close(), log)
}

#[test]
fn today_recorded_replay_keeps_xdc1_deliveries() {
    use unievent_backend_replay::{RecordedReplay, ReplayLimits};
    use unievent_record::Body;
    let (archive, expected) = exact_archive();
    let mut xdc1 = false;
    let _ = unievent_conformance::archive::rewrite_messages(&archive, &mut |m| { xdc1 |= m.first() == Some(&1) && m.get(1) == Some(&1); None });
    let read = RecordedReplay::open(&archive, ReplayLimits::default()).and_then(|r| r.collect::<std::io::Result<Vec<_>>>());
    let matches = read.as_ref().is_ok_and(|records| {
        let packets: Vec<_> = records.iter().filter_map(|r| if let Body::Packet { bytes, .. } = &r.body { Some((r.ord, r.arrival_ns, bytes)) } else { None }).collect();
        packets.len() == expected.len() && packets.iter().zip(&expected).all(|((ord, arrival, bytes), e)| *ord == e.ord && *arrival == e.arrival_ns && **bytes == e.bytes)
    });
    assert!(xdc1 && matches, "recorded-delivery replay lost XDC1 packet identity, arrival, or ordinal: xdc1={xdc1}, read={read:?}");
}

#[test]
fn today_recorded_replay_enforces_record_budget() {
    use unievent_backend_replay::{RecordedReplay, ReplayLimits};
    let (archive, _) = exact_archive();
    let limits = ReplayLimits { record_bytes: 128, ..ReplayLimits::default() };
    let result = RecordedReplay::open(&archive, limits).and_then(|r| r.collect::<std::io::Result<Vec<_>>>());
    assert!(result.as_ref().is_err_and(|e| e.kind() == std::io::ErrorKind::InvalidData), "recorded replay ignored its per-record memory ceiling: {result:?}");
}

struct TempArchive { dir: std::path::PathBuf }
impl TempArchive {
    fn new() -> std::io::Result<Self> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        loop {
            let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("event-vision-sdk-record_replay-{}-{n}", std::process::id()));
            match std::fs::create_dir(&dir) {
                Ok(()) => return Ok(Self { dir }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
    }
    fn path(&self) -> std::path::PathBuf { self.dir.join("archive.mcap") }
}
impl Drop for TempArchive {
    fn drop(&mut self) { let _ = std::fs::remove_file(self.path()); let _ = std::fs::remove_dir(&self.dir); }
}
fn record_settings(stall: std::time::Duration) -> unievent_record::Settings {
    unievent_record::Settings { level: unievent_record::Level::Close, sync_stall: stall,
        storage: unievent_record::StorageDecl { probe_bytes: 4096, frame_ceiling: 1, byte_ceiling: 1, evidence_ceiling: 0, ..Default::default() }, ..Default::default() }
}
fn make_recorder<S: unievent_record::Storage>(out: S, stall: std::time::Duration) -> unievent_record::Recorder<S> {
    let _runtime = unievent_record::seam::deterministic();
    use unievent_conformance::archive::{declaration, NullProbe};
    let mut r = unievent_record::Recorder::open(out, record_settings(stall), &mut NullProbe, [1; 16], 0, 0).expect("fixture recorder");
    r.source(&declaration(1, 1, true), 0).expect("fixture source");
    r
}

#[test]
fn today_file_adapter_keeps_packets_losses_and_tail() {
    let _adapter = ADAPTER_TESTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    use std::time::{Duration, Instant};
    use unievent_conformance::archive::{declaration, end, raw_at};
    use unievent_record::{recover, Body, Cause, Mode, SessionRecorder};
    use unievent_session::{LostBy, Reason, Recorder as Sink};
    let temp = TempArchive::new().expect("fixture directory");
    let d = declaration(1, 1, true);
    let first = raw_at(&d, 1, b"unaligned original payload", 0);
    let ending = end(&d, 5, 4, unievent_contract::Tail::Complete);
    let result = (|| -> Result<_, String> {
        let file = std::fs::File::create(temp.path()).map_err(|e| e.to_string())?;
        let mut r = deterministic_adapter(make_recorder(file, Duration::from_secs(2))).map_err(|e| e.to_string())?;
        Sink::packet(&mut r, 1, &first, Instant::now()).map_err(|e| e.to_string())?;
        r.lost(2, 4, LostBy::Lane).map_err(|e| e.to_string())?;
        Sink::packet(&mut r, 5, &ending, Instant::now()).map_err(|e| e.to_string())?;
        r.close(&Reason::Stopped).map_err(|e| e.to_string())?;
        let file = std::fs::read(temp.path()).map_err(|e| e.to_string())?;
        recover(&file, Mode::Strict, &[], &[]).map_err(|e| format!("{e:?}"))
    })();
    let kept = result.as_ref().is_ok_and(|r| {
        let packets: Vec<_> = r.records.iter().filter_map(|r| if let Body::Packet { bytes, .. } = &r.body { Some(bytes) } else { None }).collect();
        packets == [&first, &ending]
            && r.records.iter().any(|r| matches!(&r.body, Body::Json { t, value } if t == "session_gap" && value["first"] == "2" && value["last"] == "4" && value["by"] == "lane"))
            && r.closed && r.boots.iter().any(|b| b.uncertain == Some(Cause::RecordsMissing))
    });
    let replayed = std::fs::read(temp.path()).ok().is_some_and(|b| {
        let Ok(mut replay) = unievent_backend_replay::RecordedReplay::open(&b, Default::default()) else { return false };
        let records = replay.by_ref().collect::<std::io::Result<Vec<_>>>();
        replay.uncertain(1, 1) == Some(true) && records.as_ref().is_ok_and(|rs| {
            let packets: Vec<_> = rs.iter().filter_map(|r| if let Body::Packet { bytes, .. } = &r.body { Some(bytes) } else { None }).collect();
            packets == [&first, &ending] && rs.iter().any(|r| matches!(&r.body, Body::Json { t, value } if t == "session_gap" && value["first"] == "2" && value["last"] == "4"))
        })
    });
    // A source gap and uncertain suffix can arrive without a later packet or End to flush them.
    let trailing = TempArchive::new().expect("trailing fixture directory");
    let trailing_result = (|| -> Result<_, String> {
        let file = std::fs::File::create(trailing.path()).map_err(|e| e.to_string())?;
        let mut r = deterministic_adapter(make_recorder(file, Duration::from_secs(2))).map_err(|e| e.to_string())?;
        Sink::packet(&mut r, 1, &first, Instant::now()).map_err(|e| e.to_string())?;
        r.lost(2, 3, LostBy::Source).map_err(|e| e.to_string())?;
        r.uncertain(3).map_err(|e| e.to_string())?;
        r.close(&Reason::Stopped).map_err(|e| e.to_string())?;
        let b = std::fs::read(trailing.path()).map_err(|e| e.to_string())?;
        recover(&b, Mode::Strict, &[], &[]).map_err(|e| format!("{e:?}"))
    })();
    let suffix = trailing_result.as_ref().is_ok_and(|r| r.closed
        && r.records.iter().any(|r| matches!(&r.body, Body::Json { t, value } if t == "session_gap" && value["last"] == "3" && value["by"] == "source"))
        && r.records.iter().any(|r| matches!(&r.body, Body::Json { t, value } if t == "termination" && value["last_admitted_seq"] == "3")));
    let suffix_replayed = std::fs::read(trailing.path()).ok().is_some_and(|b| {
        let Ok(mut replay) = unievent_backend_replay::RecordedReplay::open(&b, Default::default()) else { return false };
        let records = replay.by_ref().collect::<std::io::Result<Vec<_>>>();
        records.is_ok() && replay.uncertain(1, 1) == Some(true)
    });
    assert!(kept && suffix && replayed && suffix_replayed, "File session adapter lost exact packets, loss, suffix, close or recorded replay: kept={kept}, suffix={suffix}, replayed={replayed}, suffix_replayed={suffix_replayed}, result={result:?}, trailing={trailing_result:?}");
}

#[test]
fn today_recorder_index_memory_is_bounded() {
    let _runtime = unievent_record::seam::deterministic();
    use unievent_conformance::archive::{declaration, end, raw_at, NullProbe};
    use unievent_record::{recover, CloseReason, Level, Mode, Recorder};
    let temp = TempArchive::new().expect("fixture directory");
    let file = std::fs::File::create(temp.path()).expect("fixture file");
    let d = declaration(1, 1, true);
    let mut settings = record_settings(std::time::Duration::from_secs(2));
    settings.chunk_raw_bytes = 512;
    settings.level = Level::Close;
    // Storage probing has its own fixed 1 MiB scratch; index metering starts after open/source setup.
    let mut r = Recorder::open(file, settings, &mut NullProbe, [2; 16], 0, 0).expect("fixture recorder");
    r.source(&d, 0).expect("fixture source");
    let (recorded, largest) = measured(|| -> Result<isize, String> {
        let mut warm = 0;
        for seq in 1..=4096 {
            r.packet(&raw_at(&d, seq, &[seq as u8; 80], (seq-1)*80), seq).map_err(|e| format!("{e:?}"))?;
            if seq == 2000 { warm = LIVE.with(Cell::get); }
        }
        let growth = LIVE.with(Cell::get) - warm;
        r.packet(&end(&d, 4097, 4096, unievent_contract::Tail::Complete), 4097).map_err(|e| format!("{e:?}"))?;
        r.close(CloseReason::SourceEnd, 4098).map_err(|e| e.to_string())?;
        Ok(growth)
    });
    let recovered = std::fs::read(temp.path()).ok().and_then(|b| recover(&b, Mode::Strict, &[], &[]).ok());
    assert!(recorded.as_ref().is_ok_and(|growth| *growth <= 32768) && largest <= 32768 && recovered.as_ref().is_some_and(|r| r.closed && r.records.iter().filter(|x| matches!(x.body, unievent_record::Body::Packet { .. })).count() == 4097), "recorder summary/index memory grew with chunks: largest={largest}, recorded={recorded:?}");
}

struct BlockSync {
    release: std::sync::mpsc::Receiver<()>,
    expired: std::sync::Arc<std::sync::atomic::AtomicBool>,
    done: std::sync::mpsc::Sender<()>,
    entered: std::sync::mpsc::Sender<()>,
}
impl Drop for BlockSync { fn drop(&mut self) { let _ = self.done.send(()); } }
impl unievent_record::Storage for BlockSync {
    fn write_all(&mut self, _: &[u8]) -> std::io::Result<()> { Ok(()) }
    fn sync_data(&mut self) -> std::io::Result<()> {
        if !self.expired.load(std::sync::atomic::Ordering::SeqCst) {
            let _ = self.entered.send(());
            let _ = self.release.recv();
            self.expired.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        Ok(())
    }
}
#[test]
fn today_sync_stall_returns_before_release() {
    let _adapter = ADAPTER_TESTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    use std::sync::{atomic::{AtomicBool, Ordering::SeqCst}, mpsc, Arc};
    use std::time::Duration;
    use unievent_session::{Reason, Recorder as Sink};
    let (release, wait) = mpsc::channel();
    let (done, exited) = mpsc::channel();
    let expired = Arc::new(AtomicBool::new(false));
    let waits = unievent_record::seam::observe_waits();
    let (entered, blocked) = mpsc::channel();
    let closing = Arc::new(AtomicBool::new(false));
    let stage = closing.clone(); let blocked = Arc::new(std::sync::Mutex::new(blocked));
    let now = std::time::Instant::now();
    let _deadline = unievent_record::seam::install(Arc::new(move || now), Arc::new(move |_| {
        if stage.load(SeqCst) { blocked.lock().unwrap().recv().unwrap(); unievent_record::seam::Receive::Timeout }
        else { unievent_record::seam::Receive::Reply }
    }));
    let storage = BlockSync { release: wait, expired: Arc::clone(&expired), done, entered };
    let mut r = unievent_record::SessionRecorder::new(make_recorder(storage, Duration::from_millis(100))).expect("fixture adapter");
    closing.store(true, SeqCst);
    let result = r.close(&Reason::Stopped);
    let waited_for_storage = expired.load(SeqCst);
    let _ = release.send(());
    let worker_exited = exited.recv().is_ok();
    let later = r.uncertain(1);
    assert!(result.as_ref().is_err_and(|e| e.kind() == std::io::ErrorKind::TimedOut) && !waited_for_storage && worker_exited && later.as_ref().is_err_and(|e| e.kind() == std::io::ErrorKind::BrokenPipe) && waits.within(Duration::from_millis(100)), "sync_stall did not bound the facade or retire its worker: result={result:?}, expired={waited_for_storage}, exited={worker_exited}, later={later:?}");
}

struct PanicSync;
impl unievent_record::Storage for PanicSync {
    fn write_all(&mut self, _: &[u8]) -> std::io::Result<()> { Ok(()) }
    fn sync_data(&mut self) -> std::io::Result<()> { panic!("injected storage sync panic"); }
}
#[test]
fn today_recorder_panic_reaches_branch_health() {
    let _runtime = unievent_record::seam::deterministic();
    let _adapter = ADAPTER_TESTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    use std::time::Duration;
    use unievent_backend::Backend;
    use unievent_backend_synthetic::{Options, Synthetic};
    use unievent_conformance::archive::NullProbe;
    use unievent_record::{Recorder, SessionRecorder};
    use unievent_session::{Builder, Config, Lane, Policy};
    let backend = Synthetic::new(Options { windows: 1, reset_at: None, ..Options::default() }).expect("fixture source");
    let mut rec = Recorder::open(PanicSync, record_settings(Duration::from_secs(2)), &mut NullProbe, [3; 16], 0, 0).expect("fixture recorder");
    rec.source(&backend.contract(), 0).expect("fixture declaration");
    let rec = deterministic_adapter(rec).expect("fixture adapter");
    let mut builder = Builder::new(Config { slots: 64, reserve: 2, slot_bytes: 4096, ..Config::default() }).expect("fixture session");
    let now = std::time::Instant::now(); builder.clock(std::sync::Arc::new(move || now));
    builder.record("archive", Lane { credits: 16, control: 16, policy: Policy::Required { fail: false } }, Box::new(rec)).expect("fixture branch");
    let health = builder.start(backend).finish(Duration::from_secs(4)).map_err(|e| e.0);
    assert!(health.as_ref().is_ok_and(|h| h.branches.len() == 1 && h.branches[0].failed.as_ref().is_some_and(|s| s.contains("panicked"))), "recorder panic was not reported at the session branch: {health:?}");
}

fn reference_crc(bytes: &[u8], polynomial: u32) -> u32 {
    let mut c = !0u32;
    for &b in bytes {
        c ^= b as u32;
        for _ in 0..8 { c = if c & 1 != 0 { (c >> 1) ^ polynomial } else { c >> 1 }; }
    }
    !c
}
#[test]
fn today_fast_crcs_keep_incremental_values() {
    use unievent_record::Crc;
    let bytes: Vec<_> = (0..513).map(|i| ((i * 173 + 19) & 255) as u8).collect();
    let mut correct = Crc::c().update(b"123456789").value() == 0xe306_9283 && Crc::z().update(b"123456789").value() == 0xcbf4_3926;
    for step in [1, 7, 8, 15, 32, bytes.len()] {
        let (mut c, mut z) = (Crc::c(), Crc::z());
        for chunk in bytes.chunks(step) { c.update(chunk); z.update(chunk); }
        correct &= c.value() == reference_crc(&bytes, 0x82f6_3b78) && z.value() == reference_crc(&bytes, 0xedb8_8320);
    }
    assert!(correct, "accelerated recorder CRCs changed whole/incremental CRC-32C or ISO-HDLC values");
}

struct WriteGate(std::sync::Arc<std::sync::atomic::AtomicBool>);
impl unievent_record::Storage for WriteGate {
    fn write_all(&mut self, _: &[u8]) -> std::io::Result<()> {
        if self.0.load(std::sync::atomic::Ordering::SeqCst) { Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "injected write denial")) } else { Ok(()) }
    }
    fn sync_data(&mut self) -> std::io::Result<()> { Ok(()) }
}
#[test]
fn today_adapter_keeps_io_error_kind() {
    let _adapter = ADAPTER_TESTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    use std::sync::{atomic::{AtomicBool, Ordering::SeqCst}, Arc};
    use std::time::{Duration, Instant};
    use unievent_conformance::archive::{declaration, raw_at};
    use unievent_session::Recorder as Sink;
    let flag = Arc::new(AtomicBool::new(false));
    let mut r = deterministic_adapter(make_recorder(WriteGate(Arc::clone(&flag)), Duration::from_secs(2))).expect("fixture adapter");
    flag.store(true, SeqCst);
    let bytes = raw_at(&declaration(1, 1, true), 1, b"payload", 0);
    let result = Sink::packet(&mut r, 1, &bytes, Instant::now());
    let mut sync = deterministic_adapter(make_recorder(SyncDenied, Duration::from_secs(2))).expect("sync fixture adapter");
    let closed = sync.close(&unievent_session::Reason::Stopped);
    assert!(result.as_ref().is_err_and(|e| e.kind() == std::io::ErrorKind::PermissionDenied) && closed.as_ref().is_err_and(|e| e.kind() == std::io::ErrorKind::PermissionDenied), "adapter erased a storage IO error kind: write={result:?}, close={closed:?}");
}

#[test]
fn today_source_history_requires_rotation() {
    use std::time::Duration;
    use unievent_conformance::archive::declaration;
    let mut r = make_recorder(Vec::new(), Duration::from_secs(2));
    let mut accepted = true;
    for boot in 2..=unievent_record::MAX_SOURCES as u64 { accepted &= r.source(&declaration(1, boot, true), boot).is_ok(); }
    let result = r.source(&declaration(1, unievent_record::MAX_SOURCES as u64 + 1, true), 0);
    assert!(accepted && result.as_ref().is_err_and(|e| e.to_string().contains("rotate archive")), "source identity retention had no rotation ceiling: accepted={accepted}, result={result:?}");
}

struct CompletesLate;
impl unievent_record::Storage for CompletesLate {
    fn write_elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::ZERO }
    fn sync_elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::from_millis(20) }
    fn write_all(&mut self, _: &[u8]) -> std::io::Result<()> { Ok(()) }
    fn sync_data(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
#[test]
fn today_completed_sync_overrun_is_not_durable() {
    use std::time::Duration;
    let mut r = make_recorder(CompletesLate, Duration::from_millis(1));
    let result = r.sync_now(1);
    assert!(result.as_ref().is_err_and(|e| e.kind() == std::io::ErrorKind::TimedOut) && r.is_poisoned() && r.durability(1).is_none(), "completed sync overrun was certified durable: result={result:?}, poisoned={}, durability={:?}", r.is_poisoned(), r.durability(1));
}

#[test]
fn today_recorded_replay_checks_cross_chunk_admission() {
    let _runtime = unievent_record::seam::deterministic();
    use unievent_backend_replay::{RecordedReplay, ReplayLimits};
    use unievent_conformance::archive::{declaration, raw_at, small, NullProbe};
    use unievent_record::{Body, CloseReason, Recorder};
    let d = declaration(1, 1, true);
    let mut rec = Recorder::open(Vec::new(), small(1), &mut NullProbe, [7; 16], 0, 0).expect("fixture recorder");
    rec.source(&d, 0).expect("fixture source");
    let wire = raw_at(&d, 1, b"same valid packet twice", 0);
    rec.packet(&wire, 1).expect("first fixture packet");
    rec.packet(&wire, 2).expect("duplicate fixture packet");
    let archive = rec.close(CloseReason::Stop, 3).expect("fixture close").0;
    let mut packets = 0;
    let mut failure = None;
    match RecordedReplay::open(&archive, ReplayLimits::default()) {
        Ok(replay) => for item in replay {
            match item {
                Ok(r) => packets += matches!(r.body, Body::Packet { .. }) as usize,
                Err(e) => { failure = Some(e); break; }
            }
        },
        Err(e) => failure = Some(e),
    }
    assert!(packets == 1 && failure.as_ref().is_some_and(|e| e.kind() == std::io::ErrorKind::InvalidData), "cross-chunk replay forgot admission and published duplicate sequence: packets={packets}, failure={failure:?}");
}

struct SignalExit(std::sync::mpsc::Sender<()>);
impl Drop for SignalExit { fn drop(&mut self) { let _ = self.0.send(()); } }
impl unievent_record::Storage for SignalExit {
    fn write_all(&mut self, _: &[u8]) -> std::io::Result<()> { Ok(()) }
    fn sync_data(&mut self) -> std::io::Result<()> { Ok(()) }
}
#[test]
fn today_factory_stall_returns_before_release() {
    let _adapter = ADAPTER_TESTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    use std::sync::{atomic::{AtomicBool, Ordering::SeqCst}, mpsc, Arc};
    use std::time::{Duration, Instant};
    let (release, wait) = mpsc::channel();
    let (entered, starting) = mpsc::channel();
    let (done, exited) = mpsc::channel();
    let expired = Arc::new(AtomicBool::new(false));
    let timeout_flag = Arc::clone(&expired);
    let waits = unievent_record::seam::observe_waits();
    let starting = Arc::new(std::sync::Mutex::new(starting));
    let observed_entered = Arc::new(AtomicBool::new(false)); let observed = observed_entered.clone();
    let now = Instant::now();
    let _deadline = unievent_record::seam::install(Arc::new(move || now), Arc::new(move |_| {
        let entered = starting.lock().unwrap().recv().is_ok(); observed.store(entered, SeqCst);
        unievent_record::seam::Receive::Timeout
    }));
    let result = unievent_record::SessionRecorder::from_factory(Duration::from_millis(100), 1 << 20, (Instant::now(), 0), move || {
        let _ = entered.send(());
        let _ = wait.recv();
        timeout_flag.store(true, SeqCst);
        Ok(make_recorder(SignalExit(done), Duration::from_millis(100)))
    });
    let factory_entered = observed_entered.load(SeqCst);
    let timed_out = result.as_ref().is_err_and(|e| e.kind() == std::io::ErrorKind::TimedOut);
    drop(result);
    let waited_for_factory = expired.load(SeqCst);
    let _ = release.send(());
    let worker_exited = exited.recv().is_ok();
    assert!(factory_entered && timed_out && !waited_for_factory && worker_exited && waits.within(Duration::from_millis(100)), "factory startup ignored sync_stall or retained its owner: entered={factory_entered}, timeout={timed_out}, expired={waited_for_factory}, exited={worker_exited}");
}

struct SyncDenied;
impl unievent_record::Storage for SyncDenied {
    fn write_all(&mut self, _: &[u8]) -> std::io::Result<()> { Ok(()) }
    fn sync_data(&mut self) -> std::io::Result<()> { Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "injected sync denial")) }
}

// Real archive fixtures with valid CRCs and deliberately contradictory session evidence.
fn contradictory_gap_archive(scenario: u8) -> Vec<u8> {
    let _runtime = unievent_record::seam::deterministic();
    use unievent_conformance::archive::{declaration, end, heartbeat, raw_at, NullProbe};
    use unievent_record::{Recorder, SessionRecorder};
    use unievent_session::{LostBy, Reason, Recorder as Sink};
    use std::time::Instant;
    let temp = TempArchive::new().expect("regression fixture directory");
    let file = std::fs::File::create(temp.path()).expect("regression fixture file");
    let d = declaration(1, 1, true);
    let mut settings = record_settings(std::time::Duration::from_secs(2));
    settings.chunk_raw_bytes = 1;
    let mut rec = Recorder::open(file, settings, &mut NullProbe, [9; 16], 0, 0).expect("regression fixture recorder");
    rec.source(&d, 0).expect("regression fixture declaration");
    // The public writer deliberately leaves this observer unmarked. The native adapter marks a legitimate
    // between-boot termination after End, which cannot serve as this contradictory fixture.
    if scenario == 5 {
        rec.packet(&raw_at(&d, 1, b"first", 0), 1).expect("regression fixture first packet");
        rec.packet(&end(&d, 2, 1, unievent_contract::Tail::Complete), 2).expect("regression fixture End");
        rec.termination(1, 1, 2, "session", 3).expect("regression fixture unmarked terminal termination");
        rec.close(unievent_record::CloseReason::Stop, 4).expect("regression fixture close");
        return std::fs::read(temp.path()).expect("regression fixture archive");
    }
    let mut rec = deterministic_adapter(rec).expect("regression fixture adapter");
    Sink::packet(&mut rec, 1, &raw_at(&d, 1, b"first", 0), Instant::now()).expect("regression fixture first packet");
    match scenario {
        0 | 1 | 2 | 3 | 6 => {
            rec.lost(2, 5, LostBy::Lane).expect("regression fixture gap");
            let wire = match scenario {
                0 => raw_at(&d, 3, b"inside explicit loss", 5),
                1 => raw_at(&d, 5, b"at explicit loss frontier", 5),
                2 => heartbeat(&d, 3),
                3 => heartbeat(&d, 5),
                _ => end(&d, 6, 1, unievent_contract::Tail::Complete),
            };
            Sink::packet(&mut rec, if scenario == 0 || scenario == 2 { 3 } else if scenario == 6 { 6 } else { 5 }, &wire, Instant::now()).expect("regression fixture packet after gap");
            if scenario == 3 { Sink::packet(&mut rec, 6, &raw_at(&d, 6, b"after gap", 5), Instant::now()).expect("regression fixture valid next packet"); }
        }
        4 => {
            Sink::packet(&mut rec, 2, &end(&d, 2, 1, unievent_contract::Tail::Complete), Instant::now()).expect("regression fixture End");
            rec.lost(3, 4, LostBy::Lane).expect("regression fixture terminal gap");
        }
        _ => unreachable!("fixture scenario"),
    }
    rec.close(&Reason::Stopped).expect("regression fixture close");
    std::fs::read(temp.path()).expect("regression fixture archive")
}

#[test]
fn today_session_gap_frontier_constrains_packets() {
    let _adapter = ADAPTER_TESTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    use unievent_backend_replay::{RecordedReplay, ReplayLimits};
    use unievent_record::{recover, Mode};
    for scenario in [0, 1, 2, 6] {
        let bytes = contradictory_gap_archive(scenario);
        let strict = recover(&bytes, Mode::Strict, &[], &[]);
        let stream = RecordedReplay::open(&bytes, ReplayLimits::default()).and_then(|r| r.collect::<std::io::Result<Vec<_>>>());
        assert!(strict.is_err() && stream.is_err(), "session gap allowed an overlapping packet or a Complete End below the accounted frontier: scenario={scenario}, strict_ok={}, stream_ok={}", strict.is_ok(), stream.is_ok());
    }
    let bytes = contradictory_gap_archive(3);
    let strict = recover(&bytes, Mode::Strict, &[], &[]);
    let stream = RecordedReplay::open(&bytes, ReplayLimits::default()).and_then(|r| r.collect::<std::io::Result<Vec<_>>>());
    assert!(strict.is_ok() && stream.is_ok(), "bare heartbeat at the loss frontier must remain valid: strict={strict:?}, stream={stream:?}");
}

#[test]
fn today_recorded_evidence_cannot_follow_end() {
    let _adapter = ADAPTER_TESTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    use unievent_backend_replay::{RecordedReplay, ReplayLimits};
    use unievent_record::{recover, Mode};
    for scenario in [4, 5] {
        let bytes = contradictory_gap_archive(scenario);
        if scenario == 5 {
            let evidence = recover(&bytes, Mode::PointInTime, &[], &[]).expect("unmarked observer fixture recovery");
            assert!(evidence.records.iter().any(|r| matches!(&r.body, unievent_record::Body::Json { t, value } if t == "termination" && value.get("between_boots").is_none())), "negative termination fixture must stay unmarked");
        }
        let strict = recover(&bytes, Mode::Strict, &[], &[]);
        let stream = RecordedReplay::open(&bytes, ReplayLimits::default()).and_then(|r| r.collect::<std::io::Result<Vec<_>>>());
        assert!(strict.is_err() && stream.is_err(), "streaming replay accepted session evidence after End: scenario={scenario}, strict_ok={}, stream_ok={}", strict.is_ok(), stream.is_ok());
    }
}

struct EventTicks(Vec<unievent_core::Timestamp>);
impl unievent_core::Sink for EventTicks {
    fn cd_vector(&mut self, _: u16, _: u16, _: u8, t: unievent_core::Timestamp, _: u32) { self.0.push(t); }
    fn trigger(&mut self, t: unievent_core::Timestamp, _: u8, _: bool) { self.0.push(t); }
    fn others(&mut self, t: unievent_core::Timestamp, _: u16, _: u32) { self.0.push(t); }
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}
#[test]
fn today_evt2_deferred_others_obeys_watermark() {
    use std::time::Instant;
    use unievent_backend::{Backend, Poll};
    use unievent_backend_replay::Replay;
    use unievent_contract::{Progress, Record};
    use unievent_evt::{AnyDecoder, Decoder, EvtFormat, TimeBase, WordOrder};
    use unievent_raw::FormatSpec;
    let bytes: Vec<_> = [0x8000_0064u32, (63 << 22) | 1, 0xe000_0001, 0x8000_00c8, 1].into_iter().flat_map(u32::to_le_bytes).collect();
    let spec = FormatSpec { format: EvtFormat::Evt2, geometry: None, word_order: WordOrder::Native };
    let result = (|| -> Result<_, String> {
        let mut options = replay_options(); options.max_packet = 112;
        let mut replay = Replay::open_format(&bytes, spec, options).map_err(|e| format!("{e:?}"))?;
        let declared = replay.contract().clock.lateness;
        let no_incomplete_origin = replay.origins_iter().next().is_none();
        let mut decoder = AnyDecoder::new(EvtFormat::Evt2, None, WordOrder::Native, TimeBase::Absolute);
        let (mut watermark, mut saw_carried, mut raw_packets, mut bad) = (0u64, false, 0, Vec::new());
        for _ in 0..32 {
            match replay.poll(Instant::now()).map_err(|e| e.to_string())? {
                Poll::Packet(p) => match p.record {
                    Record::RawPacket(raw) => {
                        raw_packets += 1;
                        let mut seen = EventTicks(Vec::new()); decoder.decode(raw, &mut seen);
                        for t in seen.0 {
                            saw_carried |= t == 6400 && raw_packets == 2;
                            if (t as u64) < watermark || !p.ticks.is_some_and(|(lo, hi)| lo <= t as u64 && t as u64 <= hi) { bad.push((p.seq, t, watermark, p.ticks)); }
                        }
                    }
                    Record::Progress(Progress::Watermark { tick, .. }) => watermark = tick,
                    _ => {}
                },
                Poll::Ended => return Ok((declared, no_incomplete_origin, saw_carried, raw_packets, bad)),
                Poll::Pending => return Err("freewheel replay pending".into()),
            }
        }
        Err("EVT2 replay did not end".into())
    })();
    assert!(matches!(&result, Ok((Some(63), true, true, 2, bad)) if bad.is_empty()), "deferred EVT2 OTHERS escaped its packet span or prior watermark: {result:?}");
}

fn deterministic_adapter<S: unievent_record::Storage + Send + 'static>(recorder: unievent_record::Recorder<S>) -> std::io::Result<unievent_record::SessionRecorder<S>> {
    let _runtime = unievent_record::seam::deterministic();
    unievent_record::SessionRecorder::new(recorder)
}
