//! I6, isolation counts retention. A failing or stalled consumer costs only its own branch: capture loses nothing,
//! every other branch gets everything, and the responsible branch records exactly what it missed. Memory, the
//! bookkeeping included, stays bounded however long the run.
//!
//! Retention (phase B4): a lane's credit for a packet lasts until its last reference, queued, received or exported,
//! is dropped; the credits of every lane plus capture's protected reserve fit the session's slots; a lane that would
//! hold more control records than its bound is ended with that reason, and none is dropped from a lane that goes on.
//! The session tests run `unievent-session`, whose lanes and recorder branch run apart from capture.

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::{self, Write};
use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use unievent_capture::replay::ReplaySource;
use unievent_capture::Capture;
use unievent_conformance::words::{cd, le, sensor, th};
use unievent_core::CountSink;
use unievent_evidence::Cause;
use unievent_evt::Evt21Decoder;

/// One branch over a run, in its own unit: what capture acquired for it, what it got, what it recorded as missed.
struct Branch {
    acquired: u64,
    delivered: u64,
    gap: u64,
    responsible: bool,
}

/// The model, isolation: capture acquired everything the source had; a branch that did not fail got all of it; the
/// one that failed accounts for the rest.
fn isolated(branches: &[Branch]) -> bool {
    branches.iter().all(|b| if b.responsible { b.delivered + b.gap == b.acquired } else { b.delivered == b.acquired })
}

/// The model, bounded memory: live heap after warm-up does not grow with the length of the run.
fn bounded(live_after_warmup: isize, live_at_end: isize) -> bool {
    live_at_end <= live_after_warmup + SLACK
}
/// Allocator rounding of fixed-size buffers; a per-frame leak of 16 B passes it within 256 frames.
const SLACK: isize = 4096;

/// The model, retention: the credits a lane has in use equal the references to its packets still alive.
fn credit_held(refs_alive: usize, credits_in_use: usize) -> bool {
    credits_in_use == refs_alive
}

/// The model, retained configuration: the distinct configuration snapshots a consumer keeps, `(bytes, count)`, stay
/// within the control credits of its lane, each at most `each` bytes.
fn config_retained(kept: (usize, usize), control: usize, each: usize) -> bool {
    kept.1 <= control && kept.0 <= control * each
}

/// The model, protected reserve: the slots every lane may hold, plus capture's reserve, fit the slots.
fn reserve_kept(slots: usize, reserve: usize, lanes: &[usize]) -> bool {
    lanes.iter().sum::<usize>() + reserve <= slots
}

/// The model, control lane: a lane whose control backlog passed its bound is ended for that reason, never otherwise,
/// and a lane still open has missed no control record.
fn control_lane_ok(bound: usize, backlog: usize, ended_overflow: bool, control_missed_while_open: u64) -> bool {
    control_missed_while_open == 0 && ended_overflow == (backlog > bound)
}

// ---- planted defects ----

#[test]
fn plant_i6_failed_consumer_ends_capture() {
    // The recorder fails at frame 4 of 10 and capture stops: the viewer misses 6 frames.
    let viewer = Branch { acquired: 10, delivered: 4, gap: 0, responsible: false };
    let recorder = Branch { acquired: 10, delivered: 3, gap: 7, responsible: true };
    assert!(!isolated(&[viewer, recorder]));
}

#[test]
fn plant_i6_responsible_gap_unrecorded() {
    let viewer = || Branch { acquired: 10, delivered: 10, gap: 0, responsible: false };
    assert!(!isolated(&[viewer(), Branch { acquired: 10, delivered: 7, gap: 0, responsible: true }]));
    assert!(isolated(&[viewer(), Branch { acquired: 10, delivered: 7, gap: 3, responsible: true }]));
}

#[test]
fn plant_i6_per_frame_leak() {
    let warm = 1 << 20;
    assert!(!bounded(warm, warm + 16 * 60_000));
    assert!(bounded(warm, warm + 512));
}

#[test]
fn plant_i6_credit_released_before_last_export() {
    assert!(!credit_held(1, 0));
    assert!(credit_held(1, 1));
}

#[test]
fn plant_i6_reserve_taken() {
    assert!(!reserve_kept(8, 2, &[4, 3]));
    assert!(reserve_kept(8, 2, &[4, 2]));
}

#[test]
fn plant_i6_control_overflow_kept_open() {
    assert!(!control_lane_ok(4, 9, false, 0));
    assert!(control_lane_ok(4, 9, true, 0));
}

#[test]
fn plant_i6_control_record_dropped() {
    assert!(!control_lane_ok(4, 3, false, 1));
    assert!(control_lane_ok(4, 3, false, 0));
}

// ---- today's code ----

/// A writer that accepts `ok` bytes, then fails.
struct FailAfter {
    ok: usize,
    written: usize,
}

impl Write for FailAfter {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        if self.written + b.len() > self.ok {
            return Err(io::Error::other("disk full"));
        }
        self.written += b.len();
        Ok(b.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn today_i6_failed_recorder_isolated() {
    let _one = serial();
    let (words, evs) = sensor(0, 2000, 3);
    let payload = le(&words);
    let mut src = ReplaySource::new(&payload, 7, 256);
    src.min_words = 256;
    let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320));
    let mut viewer = CountSink::default();
    let mut disk = FailAfter { ok: 3 * 256 * 8 + 100, written: 0 };
    cap.run(&mut viewer, Some(&mut disk), |_| true);
    let (l, _) = cap.ledger();
    let gap: u64 = l.records().iter().filter(|r| r.cause == Cause::WriteError).map(|r| r.bytes).sum();
    let branches = [
        Branch { acquired: evs.iter().flatten().count() as u64, delivered: viewer.events, gap: 0, responsible: false },
        Branch { acquired: payload.len() as u64, delivered: disk.written as u64, gap, responsible: true },
    ];
    assert!(
        isolated(&branches),
        "viewer got {} of {} events, recorder wrote {} of {} B with {gap} B recorded missing; capture stopped after {} frames",
        branches[0].delivered,
        branches[0].acquired,
        branches[1].delivered,
        branches[1].acquired,
        cap.acct.frames
    );
}

/// A writer that takes at most `chunk` bytes a call and `ok` in all, then fails.
struct Partial {
    ok: usize,
    chunk: usize,
    written: usize,
}

impl Write for Partial {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        if self.written >= self.ok {
            return Err(io::Error::other("disk full"));
        }
        let n = b.len().min(self.chunk).min(self.ok - self.written);
        self.written += n;
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn today_i6_partial_write_counted() {
    let _one = serial();
    // The writer takes three frames and 100 bytes of the fourth, 64 bytes a call, then fails: only the rest is missing.
    let (words, _) = sensor(0, 2000, 3);
    let payload = le(&words);
    let mut src = ReplaySource::new(&payload, 7, 256);
    src.min_words = 256;
    let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320));
    let mut disk = Partial { ok: 3 * 256 * 8 + 100, chunk: 64, written: 0 };
    cap.run(&mut CountSink::default(), Some(&mut disk), |_| true);
    let (l, _) = cap.ledger();
    let gap: u64 = l.records().iter().filter(|r| r.cause == Cause::WriteError).map(|r| r.bytes).sum();
    let recorder = Branch { acquired: payload.len() as u64, delivered: disk.written as u64, gap, responsible: true };
    assert!(isolated(&[recorder]), "recorder wrote {} of {} B with {gap} B recorded missing", disk.written, payload.len());
}

// Live heap bytes over every thread, so retention a worker thread holds still counts. The tests that allocate hold
// `SERIAL`, so no other test allocates inside a measurement. `TAGGED` counts bytes allocated on threads that set
// `TAG` (a session's capture thread, outside its backend).
static LIVE: AtomicIsize = AtomicIsize::new(0);
static TAGGED: AtomicIsize = AtomicIsize::new(0);
/// The largest single allocation on a tagged thread.
static BIGGEST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static SERIAL: Mutex<()> = Mutex::new(());
thread_local!(static TAG: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
// Count allocations inside the registry critical section, independent of allocator or host speed.
thread_local!(static REGISTRY_LOCKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
static LOCKED_ALLOCATIONS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn stalled() {
    if REGISTRY_LOCKED.try_with(|s| s.get()).unwrap_or(false) {
        LOCKED_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    }
}

fn tag(on: bool) {
    TAG.with(|t| t.set(on));
}

fn tagged(n: usize) {
    if TAG.try_with(|t| t.get()).unwrap_or(false) {
        TAGGED.fetch_add(n as isize, Ordering::Relaxed);
        BIGGEST.fetch_max(n, Ordering::Relaxed);
    }
}

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

struct Counting;

fn track(d: isize) {
    LIVE.fetch_add(d, Ordering::Relaxed);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        stalled();
        track(l.size() as isize);
        tagged(l.size());
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        track(-(l.size() as isize));
        System.dealloc(p, l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        stalled();
        track(n as isize - l.size() as isize);
        tagged(n);
        System.realloc(p, l, n)
    }
}

#[global_allocator]
static A: Counting = Counting;

/// Live heap after `warm` frames and after `total` frames of 2 words each, every frame skipping 64 us of sensor time
/// (a hole the bookkeeping must classify), host frames `period_us` apart.
fn live_heap(period_us: i64, warm: usize, total: usize) -> (isize, isize) {
    live_heap_frozen(period_us, total, warm, total)
}

/// As [`live_heap`], with host timestamps that stop advancing after the first `advancing` frames.
fn live_heap_frozen(period_us: i64, advancing: usize, warm: usize, total: usize) -> (isize, isize) {
    let words: Vec<u64> = (0..total as u64).flat_map(|i| [th(128 * i), cd(0, 0, 1, 128 * i, 1)]).collect();
    let payload = le(&words);
    let mut src = ReplaySource::new(&payload, 7, 2);
    (src.min_words, src.period_us) = (2, period_us);
    let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320));
    let mut sink = CountSink::default();
    let mut at_warm = 0;
    for i in 0..total {
        if i == advancing {
            cap.source.period_us = 0;
        }
        cap.step(&mut sink, &mut |_: &[u8]| {}).unwrap().unwrap();
        if i + 1 == warm {
            at_warm = LIVE.load(Ordering::Relaxed);
        }
    }
    (at_warm, LIVE.load(Ordering::Relaxed))
}

#[test]
fn today_i6_bookkeeping_bounded() {
    let _one = serial();
    // Frame period learnable (host steps one period apart): past PERIOD_SAMPLES the books stop growing.
    let (warm, end) = live_heap(4000, 10_000, 60_000);
    assert!(bounded(warm, end), "period learned: live heap {warm} B after 10k frames, {end} B after 60k");
}

#[test]
fn today_i6_bookkeeping_bounded_without_period() {
    let _one = serial();
    // Host timestamps that never advance: no frame period is ever learned, and every frame has a sensor-time hole.
    let (warm, end) = live_heap(0, 10_000, 60_000);
    assert!(bounded(warm, end), "period unknown: live heap {warm} B after 10k frames, {end} B after 60k");
}

#[test]
fn today_i6_bookkeeping_bounded_after_timestamps_freeze() {
    let _one = serial();
    // Host timestamps that advance once and then freeze: one step waits for a period that never comes, while every
    // frame adds a sensor-time hole.
    let (warm, end) = live_heap_frozen(4000, 2, 10_000, 60_000);
    assert!(bounded(warm, end), "timestamps frozen after one step: live heap {warm} B after 10k frames, {end} B after 60k");
}

#[test]
fn today_i6_bookkeeping_bounded_with_error_frames() {
    let _one = serial();
    // Regression: every other frame flagged with an error by the driver, each one withheld and the next one
    // regaining the time reference past the hole it leaves. Past the warm-up the books stop growing: a flagged frame
    // leaves nothing behind to be searched at a later hole.
    let total = 60_000;
    let words: Vec<u64> = (0..total as u64).flat_map(|i| [th(128 * i), cd(0, 0, 1, 128 * i, 1)]).collect();
    let payload = le(&words);
    let mut src = ReplaySource::new(&payload, 7, 2);
    (src.min_words, src.period_us) = (2, 4000);
    let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320));
    let mut sink = CountSink::default();
    let mut warm = 0;
    for i in 0..total {
        cap.source.faults.error_at = (i % 2 == 0).then_some(i as u64);
        cap.step(&mut sink, &mut |_: &[u8]| {}).unwrap().unwrap();
        if i + 1 == 10_000 {
            warm = LIVE.load(Ordering::Relaxed);
        }
    }
    let end = LIVE.load(Ordering::Relaxed);
    // the hole each flagged frame leaves stays a witness of its own: no drop match takes it
    let l = cap.ledger().0;
    let holes = l.incidents().iter().flat_map(|i| &i.witnesses).filter(|w| w.record.cause == Cause::SensorTimeHole).count();
    assert!(bounded(warm, end) && cap.acct.error_frames == total as u64 / 2 && holes > 0, "every other frame flagged: live heap {warm} B after 10k frames, {end} B after 60k; {} flagged, {holes} hole witnesses", cap.acct.error_frames);
}

/// A fixed-size capture frame with no TIME_HIGH: withheld matches remain unresolved for the whole run.
struct DropMatchSource {
    next: u32,
    error: bool,
    data: [u8; 16],
}

impl unievent_capture::FrameSource for DropMatchSource {
    fn next_frame(&mut self) -> io::Result<Option<unievent_capture::Frame<'_>>> {
        let sequence = self.next;
        self.next += 1;
        let meta = unievent_capture::FrameMeta { sequence, timestamp_us: 0, error: self.error, bytesused: 16 };
        Ok(Some(unievent_capture::Frame { data: &self.data, meta }))
    }
}

fn drop_match_frame(a: &mut unievent_capture::CaptureAccounting, i: u32) {
    a.on_frame(&unievent_capture::FrameMeta { sequence: i, ..Default::default() }, 0);
}

fn drop_match_overflow(a: &unievent_capture::CaptureAccounting) -> u64 {
    let l = unievent_capture::build_ledger(&Evt21Decoder::new(), a).0;
    l.anomalies().iter().filter(|(stage, name, _)| *stage == unievent_evidence::Stage::Capture && *name == "drop_match_overflow").map(|a| a.2).sum()
}

#[test]
fn today_i6_capture_drop_matches_bounded() {
    let _one = serial();
    use unievent_capture::CaptureAccounting;
    use unievent_evidence::Stage;

    // Injected drops keep at most 4,096 matches, even without a time reference for 60,000 frames; error-flagged
    // frames keep none. Either way the books stay flat.
    for error in [false, true] {
        let data = le(&[cd(0, 0, 1, 0, 1), unievent_capture::replay::EOF_MARKER]).try_into().unwrap();
        let mut cap = Capture::with_decoder(DropMatchSource { next: 0, error, data }, Evt21Decoder::new());
        let mut sink = CountSink::default();
        let mut warm = 0;
        for i in 0..60_000 {
            cap.inject.drop_frame = (!error).then_some(i);
            cap.step(&mut sink, &mut |_: &[u8]| {}).unwrap().unwrap();
            if i == 9_999 {
                warm = LIVE.load(Ordering::Relaxed);
            }
        }
        let end = LIVE.load(Ordering::Relaxed);
        assert!(bounded(warm, end), "unresolved capture drops: error={error}, live heap {warm} B after 10k, {end} B after 60k");
        // An error-flagged frame is withheld whole and explains no hole, so it leaves no match behind.
        assert_eq!(drop_match_overflow(&cap.acct), if error { 0 } else { 55_904 }, "excess unresolved capture matches counted: error={error}");
        let l = cap.ledger().0;
        let cause = if error { Cause::BufferError } else { Cause::QueueOverflow };
        let stage = if error { Stage::Capture } else { Stage::Transport };
        let records: Vec<_> = l.records().into_iter().filter(|r| r.stage == stage && r.cause == cause).collect();
        assert_eq!(records.iter().map(|r| r.frames).sum::<u64>(), 60_000, "withheld loss counters survive match overflow");
        assert_eq!(records.iter().map(|r| r.bytes).sum::<u64>(), if error { 960_000 } else { 480_000 }, "withheld bytes survive match overflow");
    }

    // The earliest unresolved drop survives arbitrarily many frames without TIME_HIGH. Once recovery is
    // pending, its origin keeps the match alive even though the decoder has regained its time reference.
    let mut delayed = CaptureAccounting::default();
    for i in 0..60_001 {
        drop_match_frame(&mut delayed, i);
        if i <= 4096 { delayed.on_injected_drop(i as u64, if i == 0 { 128 } else { 0 }); }
        delayed.on_time_reference(i as u64, false);
    }
    delayed.on_hole(60_000, 128);
    delayed.on_time_reference(60_000, true);
    for i in 60_001..60_004 { drop_match_frame(&mut delayed, i); }
    assert_eq!(delayed.timing().sensor_holes, 0, "earliest delayed capture drop still explains recovery");

    // Consuming a match releases its slot even while the unresolved time-reference interval stays open.
    // Closing that interval without a recovery hole also releases obsolete matches.
    for consume in [true, false] {
        let mut a = CaptureAccounting::default();
        for i in 0..4096 {
            drop_match_frame(&mut a, i);
            a.on_injected_drop(i as u64, 64);
            a.on_time_reference(i as u64, false);
        }
        if consume {
            for _ in 0..4096 { a.on_hole(4096, 64); }
        } else {
            a.on_time_reference(4096, true);
        }
        drop_match_frame(&mut a, 4097);
        drop_match_frame(&mut a, 4098);
        for i in 4099..8195 {
            drop_match_frame(&mut a, i);
            a.on_injected_drop(i as u64, 64);
            a.on_time_reference(i as u64, false);
        }
        assert_eq!(drop_match_overflow(&a), 0, "consumed or obsolete capture match slots recycle: consume={consume}");
        assert_eq!(a.timing().sensor_holes, 0, "consumed capture matches reduce each hole once");
    }

    // An overflowed match cannot suppress a hole: the oldest retained match is used once, and excess holes remain.
    let mut overflowed = CaptureAccounting::default();
    for i in 0..4097 {
        drop_match_frame(&mut overflowed, i);
        overflowed.on_injected_drop(i as u64, 64);
        overflowed.on_time_reference(i as u64, false);
    }
    for _ in 0..4097 { overflowed.on_hole(4097, 64); }
    assert_eq!(overflowed.timing().sensor_holes, 1, "overflowed capture match leaves a conservative hole");
}

// ---- today's code: the session (phase B4) ----

mod session_util;
use session_util::{drain, lane, tally, Counted, DecodedOnly, Gate, Held, ManualClock, OnReceive, Paced, Point, Published, Tagged, LIMIT};
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::sync::Arc;
use std::time::{Duration, Instant};
use unievent_backend_synthetic::{Options, Synthetic};
use unievent_session::seam::{self, At};
use unievent_session::{Builder, Config, Item, Lane, LostBy, Policy, Reason, Recorder, RecvError, Refused};

/// An in-memory recorder that fails at its `fail_at`-th packet.
struct MemRecorder {
    fail_at: Option<u64>,
    packets: u64,
}

impl Recorder for MemRecorder {
    fn packet(&mut self, _seq: u64, wire: &[u8], _arrived: std::time::Instant) -> io::Result<()> {
        if self.fail_at == Some(self.packets + 1) {
            return Err(io::Error::other("disk full"));
        }
        self.packets += 1;
        std::hint::black_box(wire);
        Ok(())
    }
    fn lost(&mut self, _first: u64, _last: u64, _by: LostBy) -> io::Result<()> {
        Ok(())
    }
    fn uncertain(&mut self, _after: u64) -> io::Result<()> {
        Ok(())
    }
    fn close(&mut self, _reason: &Reason) -> io::Result<()> {
        Ok(())
    }
}

const ALL: Policy = Policy::Required { fail: false };
const ROOMY: Config = Config {
    slots: 2048,
    slot_bytes: 4096,
    max_bytes: 1 << 20,
    reserve: 8,
    poll: Duration::from_millis(5),
    stall: Duration::from_millis(500),
    dead: Duration::from_secs(2),
    drain: Duration::from_secs(1),
};

#[test]
fn today_i6_session_recorder_fails_alone() {
    let _one = serial();
    let o = Options::default();
    let truth = Published::synthetic(o);
    let mut b = Builder::new(ROOMY).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let viewer = b.subscribe("viewer", lane(400, 200, ALL)).unwrap();
    b.record("recorder", lane(64, 64, ALL), Box::new(MemRecorder { fail_at: Some(5), packets: 0 })).unwrap();
    let s = b.start(Paced(Synthetic::new(o).unwrap(), Duration::from_millis(1)));
    let items = drain(&viewer);
    let h = s.finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    let (delivered, _) = tally(&items);
    let (rl, rb) = (&h.lanes[1], &h.branches[0]);
    let branches = [
        Branch { acquired: truth.delivered(), delivered, gap: 0, responsible: false },
        Branch { acquired: truth.delivered(), delivered: rb.written, gap: rl.lost + rb.unwritten, responsible: true },
    ];
    assert!(
        isolated(&branches) && h.admitted == truth.delivered() && matches!(rl.ended, Some(Reason::BranchFailed(_))),
        "viewer got {delivered} of {} packets, recorder wrote {} with {} missed and {} unwritten, ended {:?}; admitted {} of {}",
        truth.delivered(),
        rb.written,
        rl.lost,
        rb.unwritten,
        rl.ended,
        h.admitted,
        truth.packets.len()
    );
}

#[test]
fn today_i6_stalled_consumer_costs_only_its_branch() {
    let _one = serial();
    let o = Options::default();
    let truth = Published::synthetic(o);
    let mut b = Builder::new(ROOMY).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let viewer = b.subscribe("stalled viewer", lane(4, 200, Policy::DropOldest)).unwrap();
    let lens = b.subscribe("lens", lane(400, 200, ALL)).unwrap();
    b.record("recorder", lane(400, 200, ALL), Box::new(MemRecorder { fail_at: None, packets: 0 })).unwrap();
    // The viewer reads nothing until capture has finished.
    let h = b.start(Synthetic::new(o).unwrap()).finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    let (v, l) = (tally(&drain(&viewer)), tally(&drain(&lens)));
    let n = truth.delivered();
    let branches = [
        Branch { acquired: n, delivered: v.0, gap: v.1, responsible: true },
        Branch { acquired: n, delivered: l.0, gap: 0, responsible: false },
        Branch { acquired: n, delivered: h.branches[0].written, gap: 0, responsible: false },
    ];
    assert!(
        isolated(&branches) && v.1 > 0 && h.admitted == truth.delivered(),
        "of {n} packets: viewer got {} and accounted {} lost, lens {}, recorder {}; admitted {} of {}",
        v.0,
        v.1,
        l.0,
        h.branches[0].written,
        h.admitted,
        truth.packets.len()
    );
}

#[test]
fn today_i6_retention_until_last_export() {
    let _one = serial();
    let mut b = Builder::new(ROOMY).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let sub = b.subscribe("exporter", lane(3, 200, Policy::DropNewest)).unwrap();
    let s = b.start(Synthetic::new(Options::default()).unwrap());
    let items = drain(&sub);
    let export = items.iter().find_map(|i| match i {
        Item::Packet(d) if !d.control => Some(d.export()),
        _ => None,
    });
    drop(items);
    let held = s.health().lanes[0].held;
    let alive = export.is_some() as usize;
    drop(export);
    let after = s.finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0).lanes[0].held;
    assert!(credit_held(alive, held) && credit_held(0, after) && alive == 1, "{alive} export alive with {held} credits in use, {after} after it was dropped");
}

#[test]
fn today_i6_protected_reserve() {
    let _one = serial();
    let o = Options::default();
    let truth = Published::synthetic(o);
    let mut b = Builder::new(Config { slots: 32, reserve: 2, ..ROOMY }).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let first = b.subscribe("a", lane(10, 10, Policy::DropNewest)).ok();
    let refused = b.subscribe("b", lane(3, 8, Policy::DropOldest)).is_err();
    let second = b.subscribe("c", lane(2, 8, Policy::DropNewest)).ok();
    // Every lane stalls holding all it may; capture still finds a slot for every packet.
    let h = b.start(Synthetic::new(o).unwrap()).finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    assert!(
        refused == !reserve_kept(32, 2, &[20, 11]) && reserve_kept(32, 2, &[20, 10]) && h.starved == 0 && h.admitted == truth.delivered(),
        "over-reserve lane refused: {refused}; starved {}, admitted {} of {}",
        h.starved,
        h.admitted,
        truth.packets.len()
    );
    drop((first, second));
}

#[test]
fn today_i6_control_overflow_ends_subscription() {
    let _one = serial();
    let o = Options::default();
    let truth = Published::synthetic(o);
    let mut b = Builder::new(ROOMY).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let stalled = b.subscribe("stalled", lane(400, 4, ALL)).unwrap();
    let other = b.subscribe("other", lane(400, 200, ALL)).unwrap();
    let h = b.start(Synthetic::new(o).unwrap()).finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    let items = drain(&stalled);
    // Control seqs this lane neither received nor accounted for before it ended.
    let (mut next, mut missed) = (1, 0u64);
    for it in &items {
        let (a, z) = match it {
            Item::Packet(d) => (d.seq, d.seq),
            Item::Lost { first, last, .. } | Item::Skipped { first, last, .. } => (*first, *last),
            Item::Uncertain { .. } | Item::Ended(_) => break,
        };
        missed += truth.packets.iter().filter(|p| !p.1 && p.2 && p.0 >= next && p.0 < a).count() as u64;
        next = z + 1;
    }
    let ended = h.lanes[0].ended == Some(Reason::ControlOverflow);
    let (o_got, _) = tally(&drain(&other));
    assert!(
        control_lane_ok(4, truth.control() as usize, ended, missed) && o_got == truth.delivered(),
        "bound 4, {} control records: ended {:?}, {missed} missed while open; other lane got {o_got} of {}",
        truth.control(),
        h.lanes[0].ended,
        truth.delivered()
    );
}

/// A source can make exactly the permitted number of polls before the next test action.
#[derive(Default)]
struct StepState { permits: u64, polled: u64, blocked: bool }
#[derive(Clone, Default)]
struct PollStepper(Arc<(Mutex<StepState>, std::sync::Condvar)>);
impl PollStepper {
    fn permit(&self, n: u64) -> u64 {
        let mut state = self.0.0.lock().unwrap();
        let from = state.polled;
        state.permits += n;
        self.0.1.notify_all();
        let state = self.0.1.wait_while(state, |state| state.polled < from + n && !state.blocked).unwrap();
        state.polled - from
    }
    fn poll(&self) {
        let state = self.0.0.lock().unwrap();
        let mut state = self.0.1.wait_while(state, |state| state.permits == 0).unwrap();
        state.permits -= 1;
        state.polled += 1;
        self.0.1.notify_all();
    }
    fn release(&self) { self.0.0.lock().unwrap().permits = u64::MAX / 2; self.0.1.notify_all(); }
    fn observe_capture(&self) {
        let step = self.clone();
        seam::set_lock_attempts(Some(Box::new(move || {
            step.0.0.lock().unwrap().blocked = true;
            step.0.1.notify_all();
        })));
    }
}
struct Stepped<B>(B, PollStepper, bool);
impl<B: unievent_backend::Backend<'static>> unievent_backend::Backend<'static> for Stepped<B> {
    fn contract(&self) -> unievent_contract::BackendContract<'static> { self.0.contract() }
    fn control(&self) -> Arc<dyn unievent_backend::Control> { self.0.control() }
    fn stop(&mut self) { self.0.stop(); }
    fn restart(&mut self) -> io::Result<()> { self.0.restart() }
    fn poll(&mut self, deadline: Instant) -> io::Result<unievent_backend::Poll<'_>> {
        if !std::mem::replace(&mut self.2, true) { self.1.observe_capture(); }
        self.1.poll(); self.0.poll(deadline)
    }
}
impl<B> Drop for Stepped<B> { fn drop(&mut self) { if self.2 { seam::set_lock_attempts(None); } } }

#[test]
fn today_i6_capture_never_waits() {
    let _one = serial();
    // The hook holds the consumer's queue (inside recv), then health's snapshot, while capture keeps polling.
    let polls = PollStepper::default();
    let clock = ManualClock::default();
    let mut b = Builder::new(ROOMY).unwrap();
    clock.install(&mut b);
    let sub = b.subscribe("holder", lane(400, 200, ALL)).unwrap();
    let s = b.start(Stepped(Synthetic::new(Options { windows: 5000, ..Options::default() }).unwrap(), polls.clone(), false));
    let held: Arc<Mutex<Vec<(At, u64)>>> = Arc::default();
    let (p, h) = (polls.clone(), Arc::clone(&held));
    seam::set(Some(Box::new(move |at| {
        let mut h = h.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(at, At::Recv | At::Health) && !h.iter().any(|x| x.0 == at) {
            h.push((at, p.permit(200)));
        }
    })));
    let _ = sub.recv(Duration::ZERO);
    let _ = s.health();
    seam::set(None);
    polls.release();
    s.stop();
    let _ = s.finish(Duration::from_secs(10));
    let got = held.lock().unwrap_or_else(|e| e.into_inner()).clone();
    assert!(got.len() == 2 && got.iter().all(|x| x.1 >= 200), "polls capture made while each state was held: {got:?}");
}

#[test]
fn today_i6_slot_released_before_credit() {
    let _one = serial();
    // Slots: one data credit, a control credit per leading control record, one reserve. The consumer keeps every
    // control record and one data packet, then drops the packet; the hook stops it inside that release while capture
    // admits more. Capture must still find a slot for each packet.
    let o = Options { windows: 100_000, progress_every: 1_000_000, reset_at: None, ..Options::default() };
    let small = Published::of(&mut DecodedOnly::new(Options { windows: 2, ..o }, u64::MAX, 40));
    let k = small.packets.iter().take_while(|p| p.2).count();
    let polls = PollStepper::default();
    let clock = ManualClock::default();
    let mut b = Builder::new(Config { slots: k + 2, reserve: 1, ..ROOMY }).unwrap();
    clock.install(&mut b);
    let sub = b.subscribe("one", lane(1, k.max(1), Policy::DropNewest)).unwrap();
    let s = b.start(Stepped(DecodedOnly::new(o, u64::MAX, 40), polls.clone(), false));
    assert_eq!(polls.permit(k as u64 + 2), k as u64 + 2);
    let (mut control, mut data) = (Vec::new(), None);
    while data.is_none() {
        match sub.recv(Duration::from_secs(10)) {
            Ok(Item::Packet(d)) if d.control => control.push(d),
            Ok(Item::Packet(d)) => data = Some(d),
            Ok(Item::Lost { .. } | Item::Skipped { .. }) => {}
            Ok(Item::Uncertain { .. } | Item::Ended(_)) | Err(_) => break,
        }
    }
    let waited = Arc::new(Mutex::new(None));
    let (p, w) = (polls.clone(), Arc::clone(&waited));
    seam::set(Some(Box::new(move |at| {
        let mut w = w.lock().unwrap_or_else(|e| e.into_inner());
        if at == At::CreditReturn && w.is_none() {
            *w = Some(p.permit(50));
        }
    })));
    drop(data);
    seam::set(None);
    let h = s.health();
    drop(control);
    polls.release();
    s.stop();
    let _ = s.finish(Duration::from_secs(10));
    let waited = *waited.lock().unwrap_or_else(|e| e.into_inner());
    assert!(
        h.starved == 0 && waited.is_some_and(|n| n >= 50) && k > 0,
        "{} packets starved while a release was paused ({waited:?} polls), {k} control records held",
        h.starved
    );
}

#[test]
fn today_i6_recv_bounded_past_stalled_eviction() {
    let _one = serial();
    let clock = ManualClock::default();
    let dropping = Gate::default();
    let mut b = Builder::new(ROOMY).unwrap();
    clock.install(&mut b);
    let sub = b.subscribe("drop oldest", lane(2, 200, Policy::DropOldest)).unwrap();
    let s = b.start(Held(Synthetic::new(Options::default()).unwrap(), vec![(Point::Seam(At::CreditReturn), dropping.clone())], 0));
    let in_drop = dropping.arrived();
    let r = sub.recv(Duration::ZERO);
    dropping.release();
    s.stop();
    let _ = s.finish(LIMIT);
    assert!(in_drop && r.is_ok(), "capture in an evicted packet's drop {in_drop}; immediate recv gave {:?}", r.map(|_| ()));
}

#[test]
fn today_i6_recv_bounded_while_queue_held() {
    let _one = serial();
    let clock = ManualClock::default();
    let (stuck, holder) = (Gate::default(), Gate::default());
    let mut b = Builder::new(Config { poll: Duration::from_secs(1), ..ROOMY }).unwrap();
    clock.install(&mut b);
    let sub = b.subscribe("held", lane(400, 200, ALL)).unwrap();
    let s = b.start(Held(Synthetic::new(Options::default()).unwrap(), vec![(Point::Poll(1), stuck.clone())], 0));
    let (held, bounded_before_release, r) = std::thread::scope(|scope| {
        let (sub, h) = (&sub, holder.clone());
        scope.spawn(move || {
            let mut once = true;
            seam::set(Some(Box::new(move |at| { if at == At::Recv && std::mem::take(&mut once) { h.hold(); } })));
            let _ = sub.recv(LIMIT);
            seam::set(None);
        });
        let held = holder.arrived();
        enum Boundary { Retry, LockAttempt }
        let (event, events) = std::sync::mpsc::channel();
        let (sub, expire, attempt) = (sub, clock.clone(), event.clone());
        let receiver = scope.spawn(move || {
            let _observer = seam::observe_lock_attempts(move || { let _ = attempt.send(Boundary::LockAttempt); });
            seam::set(Some(Box::new(move |at| {
                if at == At::LockRetry {
                    expire.advance(Duration::from_millis(301));
                    let _ = event.send(Boundary::Retry);
                }
            })));
            let r = sub.recv(Duration::from_millis(300)).map(|_| ());
            seam::set(None);
            r
        });
        let bounded_before_release = matches!(events.recv(), Ok(Boundary::Retry));
        clock.advance(Duration::from_millis(301));
        if !bounded_before_release { holder.release(); stuck.release(); }
        let r = receiver.join().unwrap();
        holder.release(); stuck.release();
        (held, bounded_before_release, r)
    });
    s.stop(); let _ = s.finish(LIMIT);
    assert!(held && bounded_before_release && r == Err(RecvError::Timeout), "queue held by another thread {held}; a receive of 300 ms gave {r:?}");
}

#[test]
fn today_i6_recv_bounded_while_bell_held() {
    let _one = serial();
    let clock = ManualClock::default();
    let (stuck, holder) = (Gate::default(), Gate::default());
    let mut b = Builder::new(Config { poll: Duration::from_secs(1), ..ROOMY }).unwrap();
    clock.install(&mut b);
    let sub = b.subscribe("held", lane(400, 200, ALL)).unwrap();
    let s = b.start(Held(Synthetic::new(Options::default()).unwrap(), vec![(Point::Poll(1), stuck.clone())], 0));
    let (held, bounded_before_release, r) = std::thread::scope(|scope| {
        let (sub, h) = (&sub, holder.clone());
        scope.spawn(move || {
            let mut once = true;
            seam::set(Some(Box::new(move |at| { if at == At::Bell && std::mem::take(&mut once) { h.hold(); } })));
            let _ = sub.recv(LIMIT);
            seam::set(None);
        });
        let held = holder.arrived();
        enum Boundary { Rejected, BellAttempt }
        let (event, events) = std::sync::mpsc::channel();
        let (sub, expire) = (sub, clock.clone());
        let receiver = scope.spawn(move || {
            seam::set(Some(Box::new(move |at| {
                if at == At::Rejected {
                    expire.advance(Duration::from_millis(301));
                    let _ = event.send(Boundary::Rejected);
                } else if at == At::BellAttempt {
                    let _ = event.send(Boundary::BellAttempt);
                }
            })));
            let r = sub.recv(Duration::from_millis(300)).map(|_| ());
            seam::set(None);
            r
        });
        let bounded_before_release = matches!(events.recv(), Ok(Boundary::Rejected));
        clock.advance(Duration::from_millis(301));
        if !bounded_before_release { holder.release(); stuck.release(); }
        let r = receiver.join().unwrap();
        holder.release(); stuck.release();
        (held, bounded_before_release, r)
    });
    s.stop(); let _ = s.finish(LIMIT);
    assert!(held && bounded_before_release && r == Err(RecvError::Timeout), "bell held by another thread {held}; a receive of 300 ms gave {r:?}");
}

#[test]
fn today_i6_recv_bounded_past_a_bell_taken_while_it_waits() {
    let _one = serial();
    let clock = ManualClock::default();
    let (stuck, at_bell, rejected) = (Gate::default(), Gate::default(), Gate::default());
    let mut b = Builder::new(Config { poll: Duration::from_secs(2), ..ROOMY }).unwrap();
    clock.install(&mut b);
    let sub = b.subscribe("bell taken", lane(400, 200, ALL)).unwrap();
    let s = b.start(Held(Synthetic::new(Options::default()).unwrap(), vec![(Point::Poll(1), stuck.clone())], 0));
    let (waiter, turned_away, got) = std::thread::scope(|scope| {
        let (answer, result) = std::sync::mpsc::channel();
        let (sub, held) = (&sub, at_bell.clone());
        scope.spawn(move || {
            let mut once = true;
            seam::set(Some(Box::new(move |at| { if at == At::Bell && std::mem::take(&mut once) { held.hold(); } })));
            let _ = answer.send(sub.recv(Duration::from_secs(1)).map(|_| ()));
            seam::set(None);
        });
        let waiter = at_bell.arrived();
        enum Boundary { Rejected, BellAttempt }
        let (event, events) = std::sync::mpsc::channel();
        let held = rejected.clone();
        scope.spawn(move || {
            let mut once = true;
            seam::set(Some(Box::new(move |at| {
                if at == At::Rejected && std::mem::take(&mut once) {
                    let _ = event.send(Boundary::Rejected);
                    held.hold();
                } else if at == At::BellAttempt && std::mem::take(&mut once) {
                    let _ = event.send(Boundary::BellAttempt);
                }
            })));
            let _ = sub.recv(LIMIT);
            seam::set(None);
        });
        let turned_away = matches!(events.recv(), Ok(Boundary::Rejected));
        clock.advance(Duration::from_secs(2));
        at_bell.release();
        let got = result.recv();
        rejected.release(); stuck.release();
        (waiter, turned_away, got)
    });
    s.stop(); let _ = s.finish(LIMIT);
    assert!(waiter && turned_away && matches!(got, Ok(Err(RecvError::Timeout))),
        "a receive of 1 s waiting for the bell while another receive went for it: waiter {waiter}, rejected before deadline {turned_away}, got {got:?}");
}

#[test]
fn today_i6_byte_ceiling() {
    let _one = serial();
    // Decoded packets growing to about 1 MiB under a 64 KiB ceiling: no slot grows past it, whatever arrives.
    let o = Options { windows: 200, max_packet: 1 << 26, progress_every: 1_000_000, reset_at: None, ..Options::default() };
    let cfg = Config { slots: 16, reserve: 1, max_bytes: 64 << 10, ..ROOMY };
    let mut b = Builder::new(cfg).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let sub = b.subscribe("late", lane(4, 8, Policy::DropNewest)).unwrap();
    let before = TAGGED.load(Ordering::Relaxed);
    let src = DecodedOnly::new(o, u64::MAX, 40).events(|seq| (seq as usize * 512).min(1 << 16));
    let h = b.start(Tagged(src, tag)).finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    let grown = (TAGGED.load(Ordering::Relaxed) - before) as usize;
    let biggest = drain(&sub).iter().filter_map(|i| if let Item::Packet(d) = i { Some(d.bytes().len()) } else { None }).max().unwrap_or(0);
    let bound = cfg.slots * cfg.max_bytes + h.admitted as usize * 256;
    assert!(
        grown <= bound && biggest <= cfg.max_bytes && h.oversize > 0,
        "capture allocated {grown} B (bound {bound} B); largest packet delivered {biggest} B; {} oversize of {} admitted",
        h.oversize,
        h.admitted
    );
}

#[test]
fn today_i6_unread_subscription_released() {
    let _one = serial();
    // Sessions torn down after their source finished, each subscription unread: the heap does not grow.
    let run = || {
        let mut b = Builder::new(Config { slots: 128, ..ROOMY }).unwrap();
        let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
        let sub = b.subscribe("unread", lane(64, 32, ALL)).unwrap();
        let h = b.start(Synthetic::new(Options::default()).unwrap()).finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
        drop(sub);
        h.admitted
    };
    for _ in 0..3 {
        run();
    }
    let warm = LIVE.load(Ordering::Relaxed);
    for _ in 0..20 {
        run();
    }
    let end = LIVE.load(Ordering::Relaxed);
    assert!(bounded(warm, end), "live heap {warm} B after 3 unread sessions, {end} B after 23");
    // Capture reaches two explicit poll boundaries around the subscription's drop.
    let (before_drop, after_drop) = (Gate::default(), Gate::default());
    let clock = ManualClock::default();
    let mut b = Builder::new(ROOMY).unwrap();
    clock.install(&mut b);
    let sub = b.subscribe("dropped", lane(64, 32, ALL)).unwrap();
    let s = b.start(Held(Synthetic::new(Options { windows: 400, ..Options::default() }).unwrap(), vec![(Point::Poll(200), before_drop.clone()), (Point::Poll(201), after_drop.clone())], 0));
    assert!(before_drop.arrived());
    drop(sub);
    before_drop.release();
    assert!(after_drop.arrived());
    let h = s.health();
    after_drop.release();
    s.stop();
    let _ = s.finish(Duration::from_secs(10));
    assert!(
        h.lanes[0].held + h.lanes[0].held_control == 0 && h.lanes[0].ended == Some(Reason::Dropped),
        "dropped subscription still holds {} data and {} control credits, ended {:?}",
        h.lanes[0].held,
        h.lanes[0].held_control,
        h.lanes[0].ended
    );
}

#[test]
fn today_i6_oversize_config_never_copied() {
    // A rate change whose Config record carries 256 KiB of effective values, under a 64 KiB ceiling: the record is
    // refused storage before anything copies it, and the values after it read unknown.
    let _one = serial();
    let o = Options { windows: 12, max_packet: 1 << 26, progress_every: 1_000_000, reset_at: None, ..Options::default() };
    let cfg = Config { slots: 64, reserve: 1, max_bytes: 64 << 10, ..ROOMY };
    let mut b = Builder::new(cfg).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let sub = b.subscribe("all", lane(16, 16, ALL)).unwrap();
    BIGGEST.store(0, Ordering::Relaxed);
    let h = b.start(Tagged(DecodedOnly::new(o, 3, 80).pad(256 << 10), tag)).finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    let biggest = BIGGEST.load(Ordering::Relaxed);
    let items = drain(&sub);
    let lost_at = items.iter().find_map(|i| if let Item::Lost { first, .. } = i { Some(*first) } else { None });
    let known_after = items.iter().filter(|i| matches!(i, Item::Packet(d) if lost_at.is_some_and(|a| d.seq > a) && d.values.is_some())).count();
    assert!(
        biggest <= cfg.max_bytes && h.oversize > 0 && lost_at.is_some() && known_after == 0,
        "largest capture allocation {biggest} B (ceiling {} B); {} oversize, first lost {lost_at:?}, {known_after} later packets with values",
        cfg.max_bytes,
        h.oversize
    );
}

#[test]
fn today_i6_config_retention_bounded() {
    // A change every window, each Config record carrying 8 KiB of values. The consumer keeps a clone of every
    // delivery's values and drops the delivery: what it keeps stays within its lane's control credits.
    let _one = serial();
    const EACH: usize = 8 << 10;
    let o = Options { windows: 60, max_packet: 1 << 20, progress_every: 1_000_000, reset_at: None, ..Options::default() };
    let configs = Published::of(&mut DecodedOnly::new(o, u64::MAX, 40).every()).packets.iter().filter(|p| p.2).count();
    let mut b = Builder::new(ROOMY).unwrap();
    let sub = b.subscribe("keeper", lane(64, 8, ALL)).unwrap();
    // A receive grants capture one further packet, so how fast the consumer runs cannot change what it keeps: a
    // consumer descheduled past a few windows would otherwise end its lane by queue backlog before the values it
    // keeps were ever counted, and a defect that stops the kept values holding credits would go unseen.
    let permit = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let grant = Arc::clone(&permit);
    seam::set(Some(Box::new(move |at| {
        if at == At::Recv {
            grant.store(true, SeqCst);
        }
    })));
    let s = b.start(OnReceive(DecodedOnly::new(o, u64::MAX, 40).every().pad(EACH), Arc::clone(&permit), false));
    let mut kept = Vec::new();
    while let Ok(it) = sub.recv(Duration::from_secs(10)) {
        match it {
            Item::Packet(d) => kept.extend(d.values.clone()),
            Item::Ended(_) => break,
            _ => {}
        }
    }
    seam::set(None);
    // The lane may have ended while capture waits for a grant: keep granting until the session finishes.
    let finished = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let feeder = {
        let (permit, finished) = (Arc::clone(&permit), Arc::clone(&finished));
        std::thread::spawn(move || {
            while !finished.load(SeqCst) {
                permit.store(true, SeqCst);
                std::thread::sleep(Duration::from_millis(1));
            }
        })
    };
    let h = s.finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    finished.store(true, SeqCst);
    feeder.join().unwrap();
    let mut distinct: Vec<(usize, usize)> = kept.iter().map(|v| (v.as_ptr() as usize, v.len())).collect();
    distinct.sort_unstable();
    distinct.dedup();
    let retained = (distinct.iter().map(|d| d.1).sum::<usize>(), distinct.len());
    assert!(
        config_retained(retained, 8, EACH) && configs > 8 && h.lanes[0].held_control <= 8,
        "kept {} distinct snapshots, {} B, of {configs} control records; {} control credits in use",
        retained.1,
        retained.0,
        h.lanes[0].held_control
    );
}

#[test]
fn today_i6_budget_overflow_refused() {
    // Budgets whose sums overflow are refused, never wrapped into a fit.
    let _one = serial();
    let one = |credits: usize, control: usize| Builder::new(ROOMY).unwrap().subscribe("one", Lane { credits, control, policy: ALL }).err();
    let r = [one(usize::MAX, 1), one(usize::MAX / 2 + 1, usize::MAX / 2 + 1), one(1, usize::MAX - 8)];
    let fits = one(4, 4).is_none();
    assert!(r.iter().all(|e| matches!(e, Some(Refused::Budget | Refused::Reserve))) && fits, "overflowing budgets: {r:?}; a lane that fits admitted: {fits}");
}

#[test]
fn today_i6_control_budget_holds_config() {
    // The Config record whose values are in effect keeps one control credit, so a control budget of 1 could hold no
    // other control record: it is refused, and 2 is the least admitted.
    let _one = serial();
    let one = |control: usize| Builder::new(ROOMY).unwrap().subscribe("one", Lane { credits: 4, control, policy: ALL }).err();
    let (small, least) = (one(1), one(2));
    assert!(small == Some(Refused::Budget) && least.is_none(), "control budget 1: {small:?}; 2: {least:?}");
}

// Session and backends: the lossy lane's progress records, the competing receive, the lost ring, the default
// ceiling, and deliveries that allocate nothing.

#[test]
fn today_i6_lossy_lane_keeps_only_newest_progress() {
    let _one = serial();
    // A lossy lane whose consumer reads nothing while the source sends a counter reading and a watermark
    // after every window. Each newer one says all an older one it has not taken said, so the lane keeps the newest of
    // each kind and accounts the others as covered skipped positions: it never ends with ControlOverflow, and gets the End.
    let o = Options { windows: 200, progress_every: 1, reset_at: None, ..Options::default() };
    // Derive the latest record of each cumulative kind from the source, independently of the session's queue.
    fn progress_kind(p: &unievent_contract::Packet<'_>) -> Option<usize> {
        use unievent_contract::{Progress, Record};
        match p.record {
            Record::Progress(Progress::Watermark { .. }) => Some(0),
            Record::Progress(Progress::Heartbeat) if !p.evidence.is_empty() => Some(1),
            _ => None,
        }
    }
    use unievent_backend::{Backend, Poll};
    let mut oracle = Synthetic::new(o).unwrap();
    let mut latest = [None; 2];
    loop {
        match oracle.poll(Instant::now()).unwrap() {
            Poll::Packet(p) => if let Some(kind) = progress_kind(&p) { latest[kind] = Some(p.seq); },
            Poll::Pending => {},
            Poll::Ended => break,
        }
    }
    let expected: Vec<_> = latest.into_iter().enumerate().filter_map(|(kind, seq)| seq.map(|seq| (kind, seq))).collect();
    let mut b = Builder::new(ROOMY).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let sub = b.subscribe("stalled", lane(4, 6, Policy::DropOldest)).unwrap();
    let h = b.start(Synthetic::new(o).unwrap()).finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    let items = drain(&sub);
    let progress = items.iter().filter(|i| matches!(i, Item::Packet(d) if d.with(|p| matches!(p.record, unievent_contract::Record::Progress(_))))).count();
    let ended = items.last().map(|i| format!("{i:?}"));
    let mut retained: Vec<_> = items.iter().filter_map(|i| match i {
        Item::Packet(d) => d.with(|p| progress_kind(&p).map(|kind| (kind, p.seq))),
        _ => None,
    }).collect();
    retained.sort_unstable();
    assert_eq!(retained, expected, "stalled lossy lane retained stale progress instead of newest cumulative records");
    assert!(
        matches!(items.last(), Some(Item::Ended(Reason::SourceEnded))) && h.lanes[0].cause.is_none() && h.lanes[0].lost > 0,
        "a stalled lossy lane over 200 windows of progress records ended {ended:?} (cause {:?}), keeping {progress} progress records, {} missed",
        h.lanes[0].cause,
        h.lanes[0].lost
    );
}

#[test]
fn today_i6_competing_receive_backs_off() {
    let _one = serial();
    // A second receive on a lane whose wait another receive holds looked again every 100 us. It now
    // backs off, doubling up to the lane's tick: each sleep it is about to take (the seam reports it) is twice the one
    // before until the tick, whatever the scheduler makes of them (a count of looks once depended on it). The
    // first receive is held inside its wait (at its park) until the second has backed off ten times, so the second is
    // turned away every time however the threads are scheduled (a first receive leaving its wait at a tick used to let
    // the second take it); capture is held until then, and the watchdog never gives up on it.
    let (stuck, parked) = (Gate::default(), Gate::default());
    let tick = Duration::from_millis(5);
    let mut b = Builder::new(Config { poll: tick, dead: Duration::from_secs(600), ..ROOMY }).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let sub = b.subscribe("two readers", lane(400, 200, ALL)).unwrap();
    let s = b.start(Held(Synthetic::new(Options::default()).unwrap(), vec![(Point::Poll(1), stuck.clone())], 0));
    // Capture held before its first poll: what it handed over before is all the queue holds, taken here.
    assert!(stuck.arrived(), "capture never reached its first poll");
    while sub.recv(Duration::ZERO).is_ok() {}
    const LOOKS: usize = 10;
    let (v, r) = std::thread::scope(|sc| {
        let sub = &sub;
        let held = parked.clone();
        let first = sc.spawn(move || {
            let mut once = true;
            seam::set(Some(Box::new(move |at| {
                if at == At::Park && std::mem::take(&mut once) {
                    held.hold();
                }
            })));
            let r = sub.recv(LIMIT);
            seam::set(None);
            r.is_ok()
        });
        assert!(parked.arrived(), "the first receive never parked");
        let sleeps = Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = Arc::clone(&sleeps);
        let (park, cap) = (parked.clone(), stuck.clone());
        seam::set(Some(Box::new(move |at| {
            if let At::Backoff(d) = at {
                let mut v = seen.lock().unwrap();
                v.push(d);
                if v.len() == LOOKS {
                    cap.release();
                    park.release();
                }
            }
        })));
        let r = sub.recv(LIMIT);
        seam::set(None);
        // Neither gate is left held if the second receive never backed off.
        stuck.release();
        parked.release();
        let first_got = first.join().unwrap();
        let v = sleeps.lock().unwrap().clone();
        (v, r.is_ok() && first_got)
    });
    s.stop();
    let _ = s.finish(LIMIT);
    let want: Vec<Duration> = (0..LOOKS as u32).map(|i| (Duration::from_micros(100) * 2u32.pow(i)).min(tick)).collect();
    assert!(v.len() >= LOOKS && v[..LOOKS] == want[..] && r, "a competing receive slept {v:?} (want {want:?} first) and both receives got a packet: {r}");
}

#[test]
fn today_i6_ring_reaches_waiting_receive() {
    let _one = serial();
    let clock = ManualClock::default();
    let (stuck, published) = (Gate::default(), Gate::open());
    let wakes = Arc::new(AtomicU64::new(0));
    let saw = wakes.clone();
    let receiver = std::thread::current().id();
    let mut b = Builder::new(Config { poll: Duration::from_millis(400), ..ROOMY }).unwrap();
    clock.install(&mut b);
    b.wake_probe(Arc::new(move |id| { if id == receiver { saw.fetch_add(1, SeqCst); } }));
    let sub = b.subscribe("viewer", lane(400, 200, ALL)).unwrap();
    let s = b.start(Held(Synthetic::new(Options::default()).unwrap(), vec![(Point::Poll(1), stuck.clone()), (Point::Seam(At::Publish), published.clone())], 0));
    let (gate, done, count, mut once) = (stuck.clone(), published.clone(), wakes.clone(), true);
    seam::set(Some(Box::new(move |at| {
        if at == At::Park && std::mem::take(&mut once) {
            gate.release();
            assert!(done.arrived(), "capture did not publish after release");
            assert!(count.load(SeqCst) > 0, "a receive rung just before it parked gave no actual wake to its named thread");
        }
    })));
    let got = sub.recv(Duration::from_secs(2));
    seam::set(None);
    stuck.release(); s.stop(); let _ = s.finish(LIMIT);
    assert!(matches!(got, Ok(Item::Packet(_))) && wakes.load(SeqCst) > 0, "a receive rung just before it parked gave {got:?}");
}

#[test]
fn today_i6_default_config_bounded() {
    // The default slots could pin 1 GiB (1024 slots of up to 1 MiB). They now hold at most 64 MiB.
    let c = Config::default();
    assert!(c.slots * c.max_bytes <= 64 << 20, "default slots pin up to {} MiB", c.slots * c.max_bytes >> 20);
}

#[test]
fn today_i6_delivery_allocates_nothing() {
    let _one = serial();
    // Capture allocated a reference for every lane and every packet. With four lanes reading, capture now
    // allocates (outside its backend) nothing per packet: a delivery is reference counts on a slot and a credit.
    let o = Options { windows: 300, reset_at: None, progress_every: 1_000_000, ..Options::default() };
    let mut b = Builder::new(ROOMY).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let subs: Vec<_> = (0..4).map(|i| b.subscribe(&format!("lane {i}"), lane(300, 100, ALL)).unwrap()).collect();
    let before = TAGGED.load(Ordering::Relaxed);
    let s = b.start(Tagged(Paced(Synthetic::new(o).unwrap(), Duration::from_micros(50)), tag));
    let delivered: u64 = std::thread::scope(|sc| {
        // each consumer drops what it receives, so its credits come back
        let hs: Vec<_> = subs
            .iter()
            .map(|sub| {
                sc.spawn(move || {
                    let mut n = 0u64;
                    while let Ok(it) = sub.recv(Duration::from_secs(10)) {
                        match it {
                            Item::Packet(_) => n += 1,
                            Item::Ended(_) => break,
                            _ => {}
                        }
                    }
                    n
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).sum()
    });
    let h = s.finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    let grown = TAGGED.load(Ordering::Relaxed) - before;
    // what capture may allocate besides: a Config copy per transaction, one terminal record per lane, its own reads
    let slack = 16 << 10;
    assert!(
        delivered > 3 * h.admitted && grown < slack + h.admitted as isize,
        "capture allocated {grown} B over {} packets admitted, {delivered} deliveries to 4 lanes",
        h.admitted
    );
}

#[cfg(target_os = "linux")]
#[test]
fn today_i6_spurious_ready_never_spins() {
    let _one = serial();
    use unievent_backend_genx320::v4l2::dequeue_with_clock;
    let clock = ManualClock::default();
    let mut tries = 0u32;
    let mut waits = Vec::new();
    let got = dequeue_with_clock(clock.now() + Duration::from_millis(40), |_| Ok(libc::POLLIN), || {
        tries += 1;
        // A missing retry sleep must return to the semantic assertion, even though its logical clock is frozen.
        if tries > 41 { return Err(std::io::Error::other("fixture stopped a spinning dequeue")); }
        Err(std::io::Error::from(std::io::ErrorKind::WouldBlock))
    }, || clock.now(), |d| { waits.push(d); clock.advance(d); });
    assert!(matches!(got, Ok(false)) && tries == 41 && waits == vec![Duration::from_millis(1); 40], "{tries} dequeues in injected waits {waits:?}: {got:?}");
    let mut hangup_waits = Vec::new();
    let hung = dequeue_with_clock(clock.now() + Duration::from_millis(40), |_| Ok(libc::POLLIN | libc::POLLHUP), || Err(std::io::Error::from(std::io::ErrorKind::WouldBlock)), || clock.now(), |d| { hangup_waits.push(d); clock.advance(d); });
    assert!(hung.is_err() && hangup_waits.is_empty(), "a hang-up read as {hung:?}; waits {hangup_waits:?}");
}

mod session_backend_util;

#[test]
fn today_i6_subscribe_while_running() {
    let _one = serial();
    use unievent_session::{Builder, Config, Item, Lane, Policy, Reason, Refused};
    let lane = Lane { credits: 300, control: 100, policy: Policy::DropOldest };
    let clock = ManualClock::default();
    let (join, adopted, cleaned) = (Gate::default(), Gate::default(), Gate::default());
    let mut b = Builder::new(Config::default()).unwrap();
    clock.install(&mut b);
    b.spare(400).unwrap();
    let o = Options { windows: 40, ..Options::default() };
    let completed = Gate::default();
    let s = b.start(session_util::ReleaseOnDrop(Held(Synthetic::new(o).unwrap(), vec![(Point::Poll(20), join.clone()), (Point::Poll(40), adopted.clone()), (Point::Poll(60), cleaned.clone())], 0), completed.clone()));
    assert!(join.arrived());
    let first = s.subscribe("viewer", lane).unwrap();
    let refused = s.subscribe("second", lane).err();
    join.release();
    assert!(adopted.arrived());
    drop(first);
    adopted.release();
    assert!(cleaned.arrived());
    let again = s.subscribe("viewer again", lane);
    let reclaimed = again.is_ok();
    cleaned.release();
    let (mut joined, mut later, mut ended) = (None, Vec::new(), None);
    if let Ok(again) = again { for it in session_util::drain_until(&again, &completed) {
        match it {
            Item::Lost { first: 1, last, .. } if joined.is_none() && later.is_empty() => joined = Some(last),
            Item::Packet(d) => later.push(d.seq),
            Item::Ended(r) => ended = Some(r),
            _ => {}
        }
    }
    }
    completed.arrived_or_released();
    let h = s.finish(Duration::ZERO).unwrap_or_else(|e| e.0);
    let late = h.lanes.iter().any(|l| l.name == "viewer again");
    assert!(reclaimed, "the spare never came back after the first added lane was dropped");
    assert!(refused == Some(Refused::Reserve) && joined.is_some_and(|j| later.first().is_some_and(|&f| f > j)), "second lane refused: {refused:?}; joined after seq {joined:?}, first packet {:?}", later.first());
    assert!(later.windows(2).all(|w| w[0] < w[1]) && ended == Some(Reason::SourceEnded) && late, "{} packets in order, ended {ended:?}, in health {late}", later.len());
}

#[test]
fn today_i6_registry_never_waits_on_an_allocation() {
    let _one = serial();
    let held = Gate::default();
    let clock = ManualClock::default();
    let mut b = Builder::new(Config::default()).unwrap();
    clock.install(&mut b);
    b.spare(400).unwrap();
    let s = b.start(Held(Synthetic::new(Options { windows: 4, ..Options::default() }).unwrap(), vec![(Point::Poll(1), held.clone())], 0));
    assert!(held.arrived());
    LOCKED_ALLOCATIONS.store(0, Ordering::Relaxed);
    seam::set(Some(Box::new(|at| { if let At::RegistryLocked(held) = at { REGISTRY_LOCKED.with(|cell| cell.set(held)); } })));
    let added = s.subscribe("viewer", Lane { credits: 300, control: 100, policy: Policy::DropOldest });
    seam::set(None);
    let allocations = LOCKED_ALLOCATIONS.load(Ordering::Relaxed);
    let _ = s.health();
    held.release(); s.stop(); let _ = s.finish(LIMIT);
    assert!(added.is_ok() && allocations == 0, "lane added {}; allocations while the registry entry was locked {allocations}", added.is_ok());
}

/// A supervised source for [`today_i6_source_loss_merges_under_queue_contention`]: boot 1 publishes two packets (two
/// control records) and fails; boot 2 holds until `start` is let go, then fails with nothing published; boot 3 answers Pending until
/// `drained` is let go (marking `reached` at its first poll), then runs on to its End, a packet a millisecond.
struct Contended {
    inner: Synthetic,
    boot: u32,
    polled: u64,
    start: Gate,
    drained: Gate,
    reached: Arc<std::sync::atomic::AtomicBool>,
    permit: Arc<std::sync::atomic::AtomicBool>,
    handed: Gate,
    queue_released: Arc<std::sync::atomic::AtomicBool>,
    released_seen: bool,
    drain_all: Arc<std::sync::atomic::AtomicBool>,
}

impl unievent_backend::Backend<'static> for Contended {
    fn contract(&self) -> unievent_contract::BackendContract<'static> {
        self.inner.contract()
    }
    fn poll(&mut self, deadline: Instant) -> io::Result<unievent_backend::Poll<'_>> {
        self.polled += 1;
        if self.boot == 1 && self.polled == 1 {
            let (reached, handed, mut once) = (self.reached.clone(), self.handed.clone(), true);
            seam::set(Some(Box::new(move |at| {
                if at == At::Handoff && reached.load(SeqCst) && std::mem::take(&mut once) { handed.hold(); }
            })));
        }
        match self.boot {
            1 if self.polled <= 2 => self.inner.poll(deadline),
            1 => Err(io::Error::other("planted: boot 1 fails")),
            2 => {
                self.start.hold();
                Err(io::Error::other("planted: boot 2 fails"))
            }
            _ => {
                self.reached.store(true, SeqCst);
                if self.queue_released.load(SeqCst) {
                    // A second poll follows a full flush opportunity after the consumer released its queue.
                    if self.released_seen { self.handed.release(); }
                    self.released_seen = true;
                }
                if !self.drained.released() || (!self.drain_all.load(SeqCst) && !self.permit.swap(false, SeqCst)) {
                    return Ok(unievent_backend::Poll::Pending);
                }
                self.inner.poll(deadline)
            }
        }
    }
    fn control(&self) -> Arc<dyn unievent_backend::Control> {
        self.inner.control()
    }
    fn stop(&mut self) {
        self.inner.stop()
    }
    fn restart(&mut self) -> io::Result<()> {
        (self.boot, self.polled) = (self.boot + 1, 0);
        self.inner.restart()
    }
}

#[test]
fn today_i6_source_loss_merges_under_queue_contention() {
    let _one = serial();
    // Regression: a source loss right after one still queued joins it at no charge, but when the consumer held its
    // queue capture could not look, charged the lane's control bound, and past it ended the lane ControlOverflow for
    // good. The loss now waits, deferred, and is judged once handed over: here two restarts in a row with nothing
    // published make two adjacent losses, the second arriving while the consumer holds its queue on a lane whose
    // control bound (3: two control records and the first loss) is full; the losses join once the consumer lets go,
    // and the lane runs on to the source's End.
    use unievent_session::Supervise;
    let clock = ManualClock::default();
    let permit = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut b = Builder::new(Config::default()).unwrap();
    clock.install(&mut b);
    b.supervise(Supervise { attempts: 5, backoff: Duration::ZERO, max_backoff: Duration::ZERO, silent: None });
    let sub = b.subscribe("viewer", lane(64, 3, ALL)).unwrap();
    let (start, drained, reached) = (Gate::default(), Gate::default(), Arc::new(std::sync::atomic::AtomicBool::new(false)));
    let handed = Gate::default();
    let queue_released = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let drain_all = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let src = Contended { inner: Synthetic::new(Options { windows: 3, progress_every: 1_000_000, ..Options::default() }).unwrap(), boot: 1, polled: 0, start: start.clone(), drained: drained.clone(), reached: reached.clone(), permit: permit.clone(), handed: handed.clone(), queue_released: queue_released.clone(), released_seen: false, drain_all: drain_all.clone() };
    let s = b.start(src);
    let first = start.arrived() && s.health().restarts >= 1 && s.health().lanes[0].held_control >= 2;
    // the consumer holds its queue from its next receive until boot 3 began (the second loss is in by then)
    let (st, r, mut once) = (start.clone(), reached.clone(), true);
    seam::set(Some(Box::new(move |at| {
        if at == At::Recv { permit.store(true, SeqCst); }
        if at == At::Recv && std::mem::take(&mut once) {
            st.release();
            assert!(session_util::until(|| r.load(SeqCst)), "third boot did not reach its poll");
        }
    })));
    let (mut losses, mut ended, mut first_recv, mut transferred) = (Vec::new(), None, true, false);
    while let Ok(it) = sub.recv(Duration::from_secs(5)) {
        if std::mem::take(&mut first_recv) {
            // Both losses must be joined by the real successful handover before another queue visit can pop one.
            queue_released.store(true, SeqCst);
            transferred = handed.arrived_or_released();
            handed.release();
        }
        match it {
            Item::Lost { first, last, by: LostBy::Source } => {
                losses.push((first, last));
                drained.release();
            }
            Item::Ended(r) => {
                ended = Some(r);
                break;
            }
            _ => {}
        }
    }
    seam::set(None);
    drained.release();
    // A lane ended by a plant has no consumer left to issue per-packet permits; finish the finite source itself.
    drain_all.store(true, SeqCst);
    let h = s.finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    assert!(
        first && transferred && h.restarts == 2 && losses.len() == 1 && losses[0].1 == losses[0].0 + 1 && ended == Some(Reason::SourceEnded),
        "restarts {}; source losses {losses:?}; ended {ended:?}",
        h.restarts
    );
}

#[cfg(target_os = "linux")]
#[test]
fn today_i6_interrupted_calls_keep_their_deadline() {
    use unievent_backend_genx320::v4l2::{is_past_deadline, retry_until_with_clock};
    let clock = ManualClock::default();
    let mut calls = 0u32;
    let r = retry_until_with_clock(Some(clock.now() + Duration::from_millis(20)), || {
        calls += 1;
        clock.advance(Duration::from_millis(2));
        if calls >= 50 { return 0; }
        // SAFETY: errno is this thread's own.
        unsafe { *libc::__errno_location() = libc::EINTR };
        -1
    }, || clock.now());
    assert!(r.as_ref().is_err_and(is_past_deadline) && calls == 10, "{calls} calls in injected 2 ms steps: {r:?}");
}

#[cfg(target_os = "linux")]
#[test]
fn real_v4l2_wait_smoke() {
    use unievent_backend_genx320::v4l2::{dequeue, retry_until};
    let mut polled = 0;
    let r = dequeue(Instant::now() + LIMIT, |_| { polled += 1; Ok(if polled == 1 { libc::POLLIN } else { libc::POLLHUP }) }, || Err(io::Error::from(io::ErrorKind::WouldBlock)));
    assert!(r.is_err() && polled == 2);
    let mut calls = 0;
    let r = retry_until(None, || {
        calls += 1;
        if calls == 1 { unsafe { *libc::__errno_location() = libc::EINTR }; -1 } else { 0 }
    });
    assert!(r.is_ok() && calls == 2);
}

/// A rendezvous or completion that never comes fails within LIMIT instead of hanging `cargo test`.
#[test]
fn today_waits_give_up_after_their_limit() {
    let (done, returned) = std::sync::mpsc::channel();
    let gate = Gate::default();
    std::thread::spawn(move || drop(done.send((gate.arrived(), gate.arrived_or_released(), session_util::until(|| false)))));
    let r = returned.recv_timeout(LIMIT * 3 + Duration::from_secs(10));
    assert_eq!(r, Ok((false, false, false)), "WAITS_MUST_FAIL_INSTEAD_OF_HANG");
}

/// A held thread, a drain and a held queue whose release never comes panic at their limit instead of hanging.
#[test]
fn today_held_waits_fail_loudly_after_their_limit() {
    let short = Duration::from_millis(50);
    let (done, returned) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let panics = |f: &dyn Fn()| std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err();
        let (held, never, arrival) = (Gate::default(), Gate::default(), Gate::default());
        drop(done.send((
            panics(&|| held.hold_for(short)),
            panics(&|| drop(session_util::drain_with(|| None, &never, short))),
            panics(&|| session_util::await_arrival_or_completion(&arrival, &never, short)),
        )));
    });
    assert_eq!(returned.recv_timeout(Duration::from_secs(20)), Ok((true, true, true)), "HELD_WAITS_MUST_FAIL_LOUDLY");
}
