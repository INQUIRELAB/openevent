//! I11, copies are visible. Every copy a run makes (instrumented) is a declared copy point, and every declared point
//! is exercised by some run of a designated coverage suite: a conditional copy (a GPU transfer, an export) need not
//! occur in every run. An export held past the release of the lease its packet came in (the backend's frame, which
//! the backend reuses at its next poll) never sees changed memory.
//!
//! The session (phase B4) declares its copy points in `unievent_session::COPY_POINTS` and counts each copy made there;
//! its exports share owned slots, which are never reused while referenced. A copy made anywhere else is caught by its
//! allocation: no payload-sized buffer is allocated on the capture thread or in a receive.

use std::collections::BTreeSet;

/// The model, over the copy points each run of the coverage suite observed.
fn copies_declared(runs: &[&[&str]], declared: &[&str]) -> bool {
    let seen: BTreeSet<&str> = runs.iter().flat_map(|r| r.iter().copied()).collect();
    seen.iter().all(|s| declared.contains(s)) && declared.iter().all(|d| seen.contains(d))
}

/// The model, export lease: the bytes an export shows when read equal those it showed when delivered.
fn export_kept(delivered: &[u8], read: &[u8]) -> bool {
    delivered == read
}

const ADMIT: &str = "admission: lease -> owned";
const EXPORT: &str = "export: owned -> arrow";
const INVENTORY: [&str; 2] = [ADMIT, EXPORT];

#[test]
fn plant_i11_undeclared_clone() {
    assert!(!copies_declared(&[&[ADMIT, EXPORT, "batch: to_vec"]], &INVENTORY));
}

#[test]
fn plant_i11_stale_declaration() {
    assert!(!copies_declared(&[&[ADMIT], &[ADMIT]], &INVENTORY));
    assert!(copies_declared(&[&[ADMIT], &[ADMIT, EXPORT]], &INVENTORY));
}

#[test]
fn plant_i11_export_sees_reused_memory() {
    assert!(!export_kept(b"abcd", b"abXd"));
    assert!(export_kept(b"abcd", b"abcd"));
}

// ---- today's code: the session (phase B4) ----

mod session_util;
use session_util::{drain, lane, Published, Tagged};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use unievent_backend_synthetic::{Options, Synthetic};
use unievent_session::{Batched, Batcher, Builder, Config, Item, Limits, Policy, COPY_POINTS};

const ALL: Policy = Policy::Required { fail: false };

#[test]
fn today_i11_copies_declared_and_exercised() {
    // The coverage suite: a run with a plain lane, and a run whose lane feeds a batcher.
    let o = Options::default();
    let truth = Published::synthetic(o);
    let mut runs: Vec<Vec<(&str, u64)>> = Vec::new();
    for batched in [false, true] {
        let mut b = Builder::new(Config::default()).unwrap();
        let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
        let sub = b.subscribe("lane", lane(400, 200, ALL)).unwrap();
        let s = b.start(Synthetic::new(o).unwrap());
        if batched {
            let mut batcher = Batcher::new(sub, unievent_core::Geometry::new(320, 320), Limits::default(), s.copies());
            while !matches!(batcher.next(Duration::from_secs(10)), Ok(Batched::Item(Item::Ended(_))) | Err(_)) {}
        } else {
            drain(&sub);
        }
        runs.push(s.copies().counts().into_iter().filter(|c| c.1 > 0).collect());
    }
    runs.push(archive_copy_run().0);
    let seen: Vec<Vec<&str>> = runs.iter().map(|r| r.iter().map(|c| c.0).collect()).collect();
    let views: Vec<&[&str]> = seen.iter().map(|r| &r[..]).collect();
    // Every admitted packet a lane can receive was copied once at admission.
    let admitted = runs.iter().all(|r| r.iter().any(|c| c.0 == COPY_POINTS[0] && c.1 == truth.delivered()));
    assert!(copies_declared(&views, &COPY_POINTS) && admitted, "declared {COPY_POINTS:?}, observed {runs:?}, {} packets", truth.delivered());
}

#[test]
fn today_i11_export_never_sees_changed_memory() {
    // Few slots, so every slot is reused many times while the export is held.
    let mut b = Builder::new(Config { slots: 8, reserve: 1, ..Config::default() }).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let sub = b.subscribe("exporter", lane(3, 4, Policy::DropNewest)).unwrap();
    let s = b.start(Synthetic::new(Options { windows: 60, ..Options::default() }).unwrap());
    let mut held = None;
    let mut after = 0;
    while let Ok(it) = sub.recv(Duration::from_secs(10)) {
        match it {
            Item::Packet(d) if held.is_none() && !d.control => {
                let e = d.export();
                let snapshot = e.bytes().to_vec();
                held = Some((e, snapshot));
            }
            Item::Packet(_) => after += 1,
            Item::Ended(_) => break,
            Item::Lost { .. } | Item::Skipped { .. } | Item::Uncertain { .. } => {}
        }
    }
    let copies = s.copies().counts()[0].1;
    let h = s.finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    let (read, delivered) = held.as_ref().map(|(e, s)| (e.bytes().to_vec(), s.clone())).unwrap_or_default();
    assert!(
        export_kept(&delivered, &read) && !delivered.is_empty() && copies > 8 * 8 && h.starved == 0,
        "export of {} B read back as {} B ({} bytes differ) after {copies} packets copied into 8 slots, {after} received",
        delivered.len(),
        read.len(),
        delivered.iter().zip(&read).filter(|(a, b)| a != b).count()
    );
}

/// Allocations of at least [`PAYLOAD`] bytes on threads that set `TAG`: the capture thread outside its backend, and
/// the consumer inside a receive.
static LARGE: AtomicU64 = AtomicU64::new(0);
const PAYLOAD: usize = 128;
thread_local!(static TAG: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
thread_local!(static BATCH_ALLOCS: std::cell::Cell<Option<(u64, u64)>> = const { std::cell::Cell::new(None) });

fn count_batch_alloc(size: usize) {
    let _ = BATCH_ALLOCS.try_with(|n| {
        if let Some((all, small)) = n.get() { n.set(Some((all + 1, small + (size < PAYLOAD) as u64))); }
    });
}

fn batch_allocations_fit(calls: &[(u64, u64, u64)], first_call_extras: bool) -> bool {
    calls.iter().enumerate().all(|(i, &(all, small, want))| all == want || (first_call_extras && i == 0 && all > want && all - want <= small))
}

fn tag(on: bool) {
    TAG.with(|t| t.set(on));
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        count_batch_alloc(l.size());
        if l.size() >= PAYLOAD && TAG.try_with(|t| t.get()).unwrap_or(false) {
            LARGE.fetch_add(1, Ordering::Relaxed);
        }
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        count_batch_alloc(n);
        if n >= PAYLOAD && TAG.try_with(|t| t.get()).unwrap_or(false) {
            LARGE.fetch_add(1, Ordering::Relaxed);
        }
        System.realloc(p, l, n)
    }
}

#[global_allocator]
static A: Counting = Counting;

#[test]
fn today_i11_no_uncounted_copy() {
    // A plain lane: admission copies into preallocated slots and the configuration copy is a few bytes, so no
    // payload-sized buffer is allocated by capture (outside the backend) or by a receive.
    let mut b = Builder::new(Config::default()).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let sub = b.subscribe("lane", lane(400, 200, ALL)).unwrap();
    let s = b.start(Tagged(Synthetic::new(Options::default()).unwrap(), tag));
    let (mut packets, mut biggest) = (0u64, 0usize);
    loop {
        tag(true);
        let it = sub.recv(Duration::from_secs(10));
        tag(false);
        match it {
            Ok(Item::Packet(d)) => (packets, biggest) = (packets + 1, biggest.max(d.bytes().len())),
            Ok(Item::Ended(_)) | Err(_) => break,
            Ok(Item::Lost { .. } | Item::Skipped { .. } | Item::Uncertain { .. }) => {}
        }
    }
    let _ = s.finish(Duration::from_secs(10));
    let large = LARGE.load(Ordering::Relaxed);
    assert!(large == 0 && packets > 0 && biggest >= 2 * PAYLOAD, "{large} allocations of {PAYLOAD} B or more outside the declared copy points over {packets} packets of up to {biggest} B");
}


#[test]
fn today_i11_batching_has_no_extra_copy_allocation() {
    let mut b = Builder::new(Config::default()).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let sub = b.subscribe("batch", lane(400, 200, ALL)).unwrap();
    let s = b.start(Synthetic::new(Options::default()).unwrap());
    // One packet per batch allocates four output columns and one parts vector.
    let limits = Limits { parts: 1, events: usize::MAX, age: Duration::from_secs(10) };
    let mut batcher = Batcher::new(sub, unievent_core::Geometry::new(320, 320), limits, s.copies());
    let (mut calls, mut batches, mut events) = (Vec::new(), 0, 0);
    loop {
        BATCH_ALLOCS.with(|n| n.set(Some((0, 0))));
        let item = batcher.next(Duration::from_secs(10));
        let (all, small) = BATCH_ALLOCS.with(|n| n.replace(None).unwrap());
        let item = item.unwrap();
        calls.push((all, small, if matches!(item, Batched::Events(_)) { 5 } else { 0 }));
        match item {
            Batched::Events(batch) => {
                assert_eq!(batch.parts.len(), 1);
                assert!(!batch.events.is_empty());
                batches += 1;
                events += batch.events.len();
            }
            Batched::Item(Item::Ended(_)) => break,
            Batched::Item(_) => {}
        }
    }
    s.finish(Duration::from_secs(10)).unwrap();
    assert!(batches > 10 && events > 500, "batch allocation path was not exercised");
    let first_call_extras = cfg!(target_vendor = "apple");
    assert!(batch_allocations_fit(&calls, first_call_extras), "batching allocated beyond its four columns and parts vector: (allocations, below {PAYLOAD} B, expected) per call {calls:?}");
}

#[test]
fn i11_batch_allocations_allow_small_extras_only_in_the_first_call_where_declared() {
    assert!(batch_allocations_fit(&[(5, 1, 5), (0, 0, 0), (5, 1, 5)], false));
    assert!(!batch_allocations_fit(&[(7, 3, 5), (5, 1, 5)], false));
    assert!(batch_allocations_fit(&[(7, 3, 5), (5, 1, 5)], true));
    assert!(!batch_allocations_fit(&[(7, 1, 5), (5, 1, 5)], true));
    assert!(!batch_allocations_fit(&[(5, 1, 5), (6, 2, 5)], true));
}

// The packet is lent once, and checksummed only where it crosses a link.

struct WireRecorder(std::sync::Arc<std::sync::Mutex<(u64, u64)>>);

impl unievent_session::Recorder for WireRecorder {
    fn packet(&mut self, _seq: u64, wire: &[u8], _arrived: std::time::Instant) -> std::io::Result<()> {
        let ok = unievent_contract::Packet::decode(wire).is_ok();
        let mut g = self.0.lock().unwrap();
        *g = (g.0 + 1, g.1 + ok as u64);
        Ok(())
    }
    fn lost(&mut self, _first: u64, _last: u64, _by: unievent_session::LostBy) -> std::io::Result<()> {
        Ok(())
    }
    fn uncertain(&mut self, _after: u64) -> std::io::Result<()> {
        Ok(())
    }
    fn close(&mut self, _reason: &unievent_session::Reason) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn today_i11_crc_only_where_a_link_is_crossed() {
    // A viewer that reads its packets in place makes the session compute no CRC. With two recorders and a viewer
    // reading wire bytes, each stored packet gets one CRC, whoever asks for its bytes, and every wire packet decodes.
    // Each lane's credits hold every packet the source publishes, and the watchdog never gives up on a capture thread
    // the scheduler holds back, so no lane can miss a packet however its consumer is scheduled (a recorder 200 credits
    // behind used to miss packets under load).
    use std::sync::{Arc, Mutex};
    let o = Options { windows: 40, ..Options::default() };
    let truth = Published::synthetic(o);
    let (n, c) = (truth.delivered() as usize, truth.control() as usize + 2);
    let cfg = Config { slots: 4 * (n + c) + 64, dead: Duration::from_secs(600), ..Config::default() };
    let all = Policy::Required { fail: false };
    let mut b = Builder::new(cfg).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let sub = b.subscribe("in place", lane(n, c, all)).unwrap();
    let s = b.start(Synthetic::new(o).unwrap());
    let mut read = 0u64;
    while let Ok(it) = sub.recv(Duration::from_secs(10)) {
        match it {
            Item::Packet(d) => read += d.packet().seq.min(1),
            Item::Ended(_) => break,
            _ => {}
        }
    }
    let in_place = s.crcs();
    let _ = s.finish(Duration::from_secs(10));

    let counts = [Arc::new(Mutex::new((0, 0))), Arc::new(Mutex::new((0, 0)))];
    let mut b = Builder::new(cfg).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let sub = b.subscribe("wire", lane(n, c, all)).unwrap();
    for (i, k) in counts.iter().enumerate() {
        b.record(&format!("recorder {i}"), lane(n, c, all), Box::new(WireRecorder(Arc::clone(k)))).unwrap();
    }
    let s = b.start(Synthetic::new(o).unwrap());
    let mut wired = 0u64;
    while let Ok(it) = sub.recv(Duration::from_secs(10)) {
        match it {
            Item::Packet(d) => wired += unievent_contract::Packet::decode(d.wire()).is_ok() as u64,
            Item::Ended(_) => break,
            _ => {}
        }
    }
    let h = s.finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    let crcs = h.crcs;
    let recorded: Vec<(u64, u64)> = counts.iter().map(|c| *c.lock().unwrap()).collect();
    assert!(
        read > 0 && in_place == 0 && wired == n as u64 && crcs == wired && recorded.iter().all(|&(k, ok)| k == wired && ok == k),
        "read in place: {read} packets, {in_place} CRCs; wire: {wired} packets read, {crcs} CRCs, recorders (packets, decoded) {recorded:?}"
    );
}

mod session_backend_util;

#[test]
fn today_i11_genx320_lends_device_bytes() {
    // The GenX320 backend encoded each packet into a frame of its own and decoded it back (two CRC
    // passes and a copy) before the session copied it again. It now lends the device's own buffer: every RawPacket's
    // payload lies inside the frame the device holds.
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults};
    use unievent_backend_genx320::{Genx320, Options};
    use unievent_conformance::words::{cd, th};
    let frames = session_backend_util::genx_frames(&(0..6u64).map(|i| vec![th(6400 + 64 * i), cd(0, 1, 1, 6401 + 64 * i, 0xFF)]).collect::<Vec<_>>());
    let inside = |(at, n): (usize, usize)| frames.iter().any(|f| f.0.as_ptr() as usize <= at && at + n <= f.0.as_ptr() as usize + f.0.len());
    let mut b = Genx320::new(FakeDevice::new(frames.clone(), FakeFaults::default()), Options::default()).unwrap();
    let (polled, _) = session_backend_util::poll_all(&mut b);
    let raw: Vec<(usize, usize)> = polled.iter().filter_map(|p| p.raw).collect();
    let lent = raw.iter().filter(|&&r| inside(r)).count();
    assert!(raw.len() == 6 && lent == raw.len(), "{lent} of {} raw packets lend the device's bytes", raw.len());
}

#[test]
fn today_i11_unchecked_entries_never_validate() {
    // Regression: `decode_unsealed` keeps a packet's entries as wire bytes, unchecked, and iteration skips an entry that
    // does not read; `validate` checked only the entries iteration gave, so a packet with an unreadable evidence entry
    // passed it. Every counted entry must read now.
    use unievent_contract::{Coverage, Evidence, Extensions, Packet, Progress, Record};
    use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, StreamId, Unit};
    let ev = [Evidence { counter: 1, cause: 1, unit: Unit::Bytes, value: Some(3), saturated: false, wrapped: false }];
    let p = Packet {
        stream: StreamId(1),
        boot: BootId(1),
        contract: 0,
        seq: 1,
        clock_epoch: ClockEpochId(1),
        tick_hz: 1_000_000,
        ticks: None,
        config: ConfigRef::Transition(ConfigEpochId(1)),
        coverage: Coverage::Packet,
        evidence: (&ev[..]).into(),
        extensions: Extensions::NONE,
        record: Record::Progress(Progress::Heartbeat),
    };
    let mut buf = vec![0u8; p.wire_len().unwrap()];
    p.encode_unsealed(&mut buf).unwrap();
    let good = Packet::decode_trusted(&buf).unwrap().validate();
    // the evidence entry starts right after the 80-byte fixed header; its bytes 14..16 are reserved, zero
    buf[80 + 14] = 1;
    let bad = Packet::decode_trusted(&buf).unwrap();
    let (len, read) = (bad.evidence.len(), bad.evidence.iter().count());
    assert!(good.is_ok() && len == 1 && read == 0 && bad.validate().is_err(), "valid packet: {good:?}; corrupt entry: {len} counted, {read} read, validate {:?}", bad.validate());

    // Regression: the same for extensions: a source-offset extension whose body length runs past its region
    // iterated as none, and the packet validated without it.
    let ext = Extensions::source_offset(64);
    let raw = [0u8; 16];
    let p = Packet { evidence: (&[][..]).into(), extensions: Extensions::wire(&ext).unwrap(), record: Record::RawPacket(&raw), ..p };
    let mut buf = vec![0u8; p.wire_len().unwrap()];
    p.encode_unsealed(&mut buf).unwrap();
    let good = Packet::decode_trusted(&buf).unwrap().validate();
    // the extension starts right after the fixed header; its body length is the u32 at its bytes 4..8
    buf[80 + 4] = 200;
    let bad = Packet::decode_trusted(&buf).unwrap();
    let seen = bad.extensions.iter().count();
    assert!(good.is_ok() && seen == 0 && bad.validate().is_err(), "valid packet: {good:?}; corrupt extension: {seen} read, validate {:?}", bad.validate());
}


struct ArchiveProbe;
impl unievent_record::Probe for ArchiveProbe {
    fn elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::from_nanos(1) }
    fn write_all(&mut self, _: &[u8]) -> std::io::Result<()> { Ok(()) }
    fn sync_data(&mut self) -> std::io::Result<()> { Ok(()) }
}
fn archive_copy_run() -> (Vec<(&'static str, u64)>, u64) {
    let _runtime = unievent_record::seam::deterministic();
    use unievent_backend::Backend;
    let options = Options::default();
    let truth = Published::synthetic(options).delivered();
    let backend = Synthetic::new(options).unwrap();
    // No rate requests or restarts; below the EVT21 timestamp wrap, each event needs at most two raw words
    // and one decoded packet. Each window also has a trigger, aux and at most three progress packets.
    assert!(options.windows * options.window < 1 << 34, "archive fixture must not cross an EVT21 timestamp wrap");
    let frames = 4 + u64::from(options.reset_at.is_some_and(|w| w < options.windows))
        + options.windows * (5 + 3 * u64::from(options.rate)); // boot clock/config, final counter/End, optional reset
    // Charge the entire finite run in one second, including bare heartbeats and full packet wire bytes.
    let rates = unievent_record::SourceRates { frame_ceiling: frames, byte_ceiling: frames * u64::from(options.max_packet) };
    let mut settings = unievent_record::Settings::for_source_rates(&backend.contract(), rates).unwrap();
    settings.storage.probe_bytes = 4096;
    let recorder = unievent_record::Recorder::open(Vec::new(), settings, &mut ArchiveProbe, [3; 16], 0, 0);
    assert!(recorder.is_ok(), "archive fixture must declare total source rates before open: {:?}", recorder.as_ref().err());
    let mut recorder = recorder.unwrap();
    recorder.source(&backend.contract(), 0).unwrap();
    let mut builder = Builder::new(Config::default()).unwrap();
    let now = std::time::Instant::now(); builder.clock(std::sync::Arc::new(move || now));
    builder.record("archive", lane(400, 200, ALL), Box::new(unievent_record::SessionRecorder::new(recorder).unwrap())).unwrap();
    let session = builder.start(backend);
    let copies = session.copies();
    session.finish(Duration::from_secs(10)).unwrap();
    (copies.counts().into_iter().filter(|c| c.1 > 0).collect(), truth)
}

#[test]
fn today_i11_session_recorder_packet_copy_is_counted() {
    let (counts, packets) = archive_copy_run();
    let copies = counts.iter().find(|c| c.0 == "recorder: wire -> archive worker").map_or(0, |c| c.1);
    assert_eq!(copies, packets, "SESSION_RECORDER_PACKET_COPY_MISSING: {counts:?}");
}


#[test]
fn plant_i11_archive_without_source_rates() {
    let (counts, packets) = archive_copy_run();
    assert!(packets > 0 && counts.iter().any(|c| c.0 == "recorder: wire -> archive worker" && c.1 == packets), "archive fixture did not record the finite source: {counts:?}");
}
