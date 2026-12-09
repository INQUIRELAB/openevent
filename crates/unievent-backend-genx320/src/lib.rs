//! The GenX320 backend: the sensor behind a V4L2 receiver and its I2C registers, as a contract source. It owns the
//! capture path on Linux ([`v4l2`]): the DMA-BUF stream, the sensor's registers and their configuration
//! transactions ([`tx`]). Any [`Device`] serves it, so it runs offline over [`fake::FakeDevice`].
//!
//! - Packets: a Clock record, then each frame's words before its first word that passes the end-of-frame test (all its
//!   whole words without one) as `RawPacket`s of at most `max_packet` bytes, each with its source offset and the
//!   frame's tick span, then End. Nothing after that word is published, since no content proves which bytes after it
//!   are the frame's own: a reused buffer keeps the words of its earlier uses, and nothing bounds their age. Only the
//!   bytes the driver declared used (`bytesused`) are read for publication, and nothing is published of a frame
//!   dropped on the host ([`Options::inject`]) or flagged with an error by the driver: a reused buffer the driver could
//!   not write whole can hold an earlier use's words after a new prefix. What is published is the sensor's bytes at
//!   their offsets, unchanged (`SensorWords`, `ByteExact`; L3 below), and what a subscriber decodes is what the capture
//!   decoded. A frame's bytes past its published words are withheld, and those that may be the sensor's are
//!   announced: to the end of what its buffer may hold written, read in the whole buffer past a short `bytesused`
//!   (the device hands the buffer across beside the frame, [`unievent_backend::harness::Stimulus::allocation`]): the first zero word past the
//!   published words where the device declares never-written zeros, looked for in at most [`WITHHELD_SCAN_WORDS`]
//!   words (else the buffer's end), and the buffer's end without the declaration; for a frame flagged with an
//!   error, the whole buffer, since a frame the driver could not write whole proves nothing by a zero word.
//!   [`WITHHELD_BYTES`] counts them, cumulative over the boot, on the first RawPacket of their frame (a heartbeat
//!   carries it when the frame publishes none, the last frame's included), and End's tail is then uncertain, from 0 to
//!   the bytes counted, so the session reads neither the source, the storage nor a lane complete. The count may
//!   exceed what was lost (L1); where the device's declaration holds and the device hands its whole buffer across, it
//!   never falls short of the sensor bytes a frame held past its published words. The span runs from the last
//!   TIME_HIGH before the frame to its highest tick, so it holds every tick a decoder reading the bytes from byte 0
//!   finds there. No lateness bound is declared, so no watermark is sent.
//! - Known limitations. Host zeroing of each buffer before it is queued again (a DMA-BUF sync, proven on the Pi)
//!   would tighten L1 and L2.
//!   - L1. The count may exceed what was lost, and on real frames by far (about 28% of a stream's bytes on one dump of
//!     2,501 frames): a reused buffer keeps the non-zero words of its earlier uses up to the furthest any use wrote,
//!     and the count runs to the first zero word.
//!   - L2. A clean stream never ends Complete: every frame withholds at least its own end-of-frame marker, so End is
//!     uncertain from 0 to the bytes counted, and `event-vision-sdk bench` on a GenX320 exits 1.
//!   - L3. A frame cut before its own end-of-frame marker, with no error flag, publishes what its buffer holds up to
//!     the next word that passes the test (all of it without one), which can be an earlier use's words.
//!   - L4. The capture's archive of a frame (its own bytes by the decoder's judgement after a marker-like word, which
//!     [`unievent_capture::Capture::run`] writes to the file recorder) can keep a reused buffer's suffix from a wrap
//!     ago (2^34 us), labelled a cut mid-frame (`MarkerMidFrame`). On the live publication path, this backend's
//!     packets, those bytes are never published as events; the archive holds them, and a reader that decodes it as
//!     one word stream decodes them.
//! - Startup: hardware keeps `startup_continuous=false`. The first unproven boundary is explicitly declared
//!   `Capture / DeclaredStartupGap`, bounded to the observed increasing host interval between the first two frames.
//!   The boundary and unknown event loss remain in the ledger; this proves no finite upper bound on lost events.
//!   A non-increasing timestamp or sequence reset remains an unexplained CoverageGap.
//! - Capture gaps: the first RawPacket of a frame the capture decoded from a cleared or doubted time base (after a
//!   sequence gap or reset, a dropped, error-flagged or cut frame, an unproven host step) carries the [`COUNTERS`] as evidence,
//!   before any byte of that frame. [`Follow`] keeps a subscriber's decoder in step from them: it clears the time
//!   base where the capture cleared or doubted it, so no event after a gap is placed at a stale time.
//! - Decoding and accounting stay the capture's ([`unievent_capture::Capture`], absolute sensor time): every frame is
//!   decoded and accounted where it lies, and [`Genx320::accounts`] hands out the decoder and the accounting at each
//!   End, for the loss ledger.
//! - Requests: one is taken and marked under way under one lock, and stays so until its transaction concludes, so a
//!   concurrent request is refused `Busy` and never replaces a transaction under way.
//! - Restart configuration: every accepted request is retained in order (including failed or pending attempts).
//!   A new boot replays each target through the same transaction path, with a Config record for every conclusion;
//!   new requests receive Busy until replay concludes. At [`CONFIG_HISTORY`] requests, admission returns
//!   HistoryFull before acceptance. Start a new backend to reset this bound; accepted history is never evicted.
//! - Configuration (I5): the facilities of [`tx`]. A request is queued; the next poll between frames runs it as one
//!   transaction at once. Frames whose driver timestamp is not after the transaction's last register access were
//!   acquired during the attempt and carry `Transition(t)`; the Config record is published before the first frame
//!   stamped after it, or before End. Nothing is confirmed at the start of a boot (`Transition(0)`).
//! - Natural device exhaustion (`Delivered::Finished`) makes [`Backend::finished`] true after End, even with an
//!   uncertain tail. Device loss, silence and requested stop remain restartable; restart clears the terminal flag.
//!   Loss and silence say so ([`Backend::ended_early`]): the session ends that boot `SourceFailed`, never quietly.
//! - Device loss: an advance or a register read failing with `ENODEV`, `ENXIO`, `EIO` or `ESHUTDOWN`, or no frame
//!   for [`Options::silence`], ends the source: every frame acquired is published, any transaction under way concludes,
//!   and End carries an uncertain tail. Any other device error fails the boot: the poll returns it, every later poll
//!   fails and requests are refused until `restart`.
//! - A frame reaches the backend only through [`unievent_backend::harness::Stimulus`]. Where the harness stands its adapter
//!   ([`unievent_backend::harness::Counted`]) in front of the device layer, acquisition is counted there, and the
//!   backend reaches the layer's other operations only through [`device::Ops`], which cannot take a frame.
//! - Unattended: End's cutoff ([`device::Ops::cutoff`]) waits for a transaction still on the bus, across
//!   bounded polls, at most [`TX_TIMEOUT`]; a device it could not stop leaves End uncertain. The control thread is the
//!   backend's own: a dropped backend waits [`TX_TIMEOUT`] for it, then abandons it, at most [`ABANDONED_WORKERS`] in a
//!   process. Ledgers a held lock kept out are published by a keeper thread that outlives the backend, and boots past
//!   [`BOOT_ACCOUNTS`] are folded into totals ([`Folded`]).
//!
//! API notes:
//! - [`COUNTERS`] holds 4 entries (it held 3; `TIME_BASE_DOUBTS` is new) and [`COUNTERS_WITH_RECEIVER`] 5: an array
//!   of another length, a change of type for code that names `[Counter; 3]`. Index by id, not position.
//! - [`fake::FakeFaults`] gained `slow_bus`: a struct literal without `..FakeFaults::default()` must name it. Every
//!   later test knob is a [`fake::FakeDevice`] method instead (`bus_log`, `on_cutoff`, `failing_cutoff`,
//!   `failing_bus_clone`, `hanging_bus`).
//! - [`BootAccounts`] gained `folded`; [`device::Ops`] gained `cutoff` (with a default); [`Genx320::with_receiver`]
//!   now leaves its boot's End uncertain ([`Genx320::with_receiver_from`] does not).
//! - With host clearing, a clean stream ends uncertain: the stopping word and any following marker-like words
//!   are counted withheld. Their tight ceiling sums the measured rounded written extents past the published bytes.

pub mod device;
pub mod fake;
#[cfg(feature = "seam")]
pub mod seam;
#[cfg(not(feature = "seam"))]
mod seam;
pub mod tx;
#[cfg(target_os = "linux")]
pub mod v4l2;

pub use device::Device;

use device::Held;
use std::collections::VecDeque;
use std::io;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};
use unievent_backend::harness::Delivered;
use unievent_backend::{Backend, ConfigError, Control, Poll};
use unievent_capture::{Capture, CaptureAccounting, Injection, GENX320};
use unievent_contract::{
    cause, Acquisition, Apply, BackendContract, Boundary, ClockContract, Config, ConfigOutcome, Counter, Coverage, Evidence,
    Extensions, Facility, Identity, Integrity, Observation, Packet, Preservation, Record, Resources, StreamTail as Tail,
};
use unievent_core::count::Count;
use unievent_core::{BootId, Certainty, ClockEpochId, ConfigEpochId, ConfigRef, Sink, StreamId, Timestamp, Unit};
use unievent_evt::{Decoder, Evt21Decoder, TimeBase};

/// The ledger accessors use the standard mutex in production; conformance can observe an actual blocking call.
#[cfg(feature = "seam")]
pub use seam::ObservedMutex as LedgerMutex;
#[cfg(not(feature = "seam"))]
pub type LedgerMutex<T> = std::sync::Mutex<T>;

/// Ticks per second: EVT 2.1 counts microseconds.
pub const TICK_HZ: u32 = 1_000_000;
/// EVT 2.1 sensor time wraps at 2^34 us; ticks carry the wraps counted.
pub const WRAP_BITS: u8 = 34;
pub const FACILITIES: [Facility<'static>; 2] = [
    Facility { name: tx::STC, confirm: Certainty::Exact, apply: Apply::Interval },
    Facility { name: tx::STC_MS, confirm: Certainty::Exact, apply: Apply::Interval },
];

/// Counter ids of [`COUNTERS`].
pub const SEQUENCE_GAP: u16 = 1;
pub const TIME_BASE_BREAKS: u16 = 2;
pub const WITHHELD_BYTES: u16 = 3;
pub const TIME_BASE_DOUBTS: u16 = 4;
/// The capture's frame-boundary accounting, published cumulative over the boot. The time-base counters carry the
/// contract's discontinuity causes, so any consumer follows them ([`unievent_backend::Follow`]).
pub const COUNTERS: [Counter<'static>; 4] = [
    Counter { id: SEQUENCE_GAP, cause: cause::SEQUENCE_GAP, name: "frames missing from the receiver's sequence numbers", unit: Unit::Frames, bits: 64, saturates: false },
    Counter {
        id: TIME_BASE_BREAKS,
        cause: cause::DISCONTINUITY,
        name: "frames the capture decoded from a cleared time base (a sequence gap or reset, a dropped, error-flagged or cut frame before): a subscriber clears its decoder's time base before the bytes of the packet whose reading rises",
        unit: Unit::Frames,
        bits: 64,
        saturates: false,
    },
    Counter {
        id: WITHHELD_BYTES,
        cause: cause::WITHHELD,
        name: "bytes the capture received and did not publish that may be the sensor's (a frame's bytes past its published words, those before its first word that passes the end-of-frame test and none of a frame dropped on the host or flagged with an error, to the end of what its buffer may hold written, past a short bytesused too): possibly lost, withheld from the stream; the count may exceed what was lost",
        unit: Unit::Bytes,
        bits: 64,
        saturates: false,
    },
    Counter {
        id: TIME_BASE_DOUBTS,
        cause: cause::POSSIBLE_DISCONTINUITY,
        name: "frames the capture decoded from a doubted time base (an unproven host step, an undecided marker before): a subscriber doubts its decoder's time base before the bytes of the packet whose reading rises",
        unit: Unit::Frames,
        bits: 64,
        saturates: false,
    },
];

/// The counter id of the receiver's discards, declared when the receiver's counters are read
/// ([`Genx320::with_receiver`]).
pub const RECEIVER_DISCARDS: u16 = 5;

/// [`COUNTERS`] and the receiver's discards.
pub const COUNTERS_WITH_RECEIVER: [Counter<'static>; 5] = [
    COUNTERS[0],
    COUNTERS[1],
    COUNTERS[2],
    COUNTERS[3],
    Counter {
        id: RECEIVER_DISCARDS,
        cause: cause::RECEIVER_DISCARD,
        name: "CSI-2 packets the receiver discarded (rp1-cfe overflow, inactive, unmatched and length-limit counters, summed), read on the control thread about every 100 ms: each is counted at the reading after it, not located",
        unit: Unit::Packets,
        bits: 64,
        saturates: true,
    },
];

/// The most words read looking for a frame's first zero word past its published words (128 KiB): where none is
/// among them, every byte of the buffer past the published words is counted withheld, an over-count the rule permits.
pub const WITHHELD_SCAN_WORDS: usize = 16_384;

const BLIND_SPOTS: [&str; 4] = [
    "frames the receiver discards: its counters are read beside the stream (event-vision-sdk capture), not published",
    "a sensor clock reset after more than 2^33 us of sensor time reads as a wrap (the tolerant wrap rule); past 4 resets in one frame, the words after the 4th stay in its epoch",
    "a frame's bytes from its first word that passes the end-of-frame test on, past its bytesused, and all of a frame dropped on the host or flagged with an error: never published; those that may be the sensor's are counted (WITHHELD_BYTES), possibly lost, and the count may exceed what was lost",
    "a frame cut before its own end-of-frame marker publishes what its buffer holds up to the next word that passes the test (all of it without one), which can be an earlier use's",
];

/// The withheld-bytes blind spots with host clearing ([`device::Ops::cleared`]): no earlier fill's bytes remain.
const CLEARED_WITHHELD: &str = "with host clearing, a frame's bytes from the word that ends its publication on, that word included (it passes the end-of-frame test, as a sensor word of that pattern cut before the real marker would), and every byte of a frame without one, dropped on the host or flagged with an error: never published; counted (WITHHELD_BYTES), possibly lost, so End is uncertain; consecutive marker-like words have no fixed word-count limit; the tight bound sums each valid frame's measured stopping-rule extent, and only words proven event-free by the decoder are certifiable; a missing marker, drop, error, quarantine, reset overflow or invalid allocation leaves no such declared ceiling";
const CLEARED_CUT: &str = "with host clearing, a buffer holds no earlier fill's bytes, so nothing published is an earlier use's";

/// The blind spots for a boot: the receiver's counters read or not, the buffers cleared or not.
fn blind_spots(receiver: bool, cleared: bool) -> &'static [&'static str] {
    match (receiver, cleared) {
        (false, false) => &BLIND_SPOTS,
        (true, false) => &BLIND_SPOTS_WITH_RECEIVER,
        (false, true) => &[BLIND_SPOTS[0], BLIND_SPOTS[1], CLEARED_WITHHELD, CLEARED_CUT],
        (true, true) => &[BLIND_SPOTS_WITH_RECEIVER[0], BLIND_SPOTS[1], CLEARED_WITHHELD, CLEARED_CUT],
    }
}

const BLIND_SPOTS_WITH_RECEIVER: [&str; 4] = [
    "where in the stream the receiver discarded: its discards are counted (RECEIVER_DISCARDS) at the reading after them, not located; without a reading from before the device streamed, discards before the first reading after the counters were attached are not counted, and that boot's End is uncertain without a bound",
    BLIND_SPOTS[1],
    BLIND_SPOTS[2],
    BLIND_SPOTS[3],
];

/// How long a configuration transaction may take on the control thread before it concludes `EffectiveUnknown`.
pub const TX_TIMEOUT: Duration = Duration::from_secs(1);
/// How often the control thread reads the receiver's counters.
const RECEIVER_EVERY: Duration = Duration::from_millis(100);
/// How many jobs the control thread's queue holds: one transaction at a time, the receiver's reader, and a final
/// read per boot.
const JOBS: usize = 8;
/// How long End waits for the receiver's final reading.
const FINAL_READ: Duration = Duration::from_millis(250);

/// The receiver's discards as the control thread read them: the sum of new discards since its first read, and
/// whether a read saturated, failed, or happened at all.
#[derive(Default)]
struct Rx {
    total: std::sync::atomic::AtomicU64,
    flags: std::sync::atomic::AtomicU8,
    reads: std::sync::atomic::AtomicU64,
    /// The last ReadNow ticket a read begun after it answered.
    answered: std::sync::atomic::AtomicU64,
}

const RX_READ: u8 = 1;
const RX_SATURATED: u8 = 2;
const RX_FAILED: u8 = 4;

impl Rx {
    /// The reading since `base`: unknown before the first read and after a failed one.
    fn reading(&self, base: u64) -> (Option<u64>, bool) {
        let f = self.flags.load(std::sync::atomic::Ordering::SeqCst);
        let total = self.total.load(std::sync::atomic::Ordering::SeqCst);
        let v = (f & RX_READ != 0 && f & RX_FAILED == 0).then(|| total - base.min(total));
        (v, v.is_some() && f & RX_SATURATED != 0)
    }
}

enum Job {
    /// A transaction: its id, the state asked for, the value as requested.
    Tx(u64, tx::Stc, Vec<u8>),
    /// The receiver's counter reader, and its reading taken before the device streamed, when there is one.
    Receiver(unievent_capture::csi2::Reader, Option<unievent_capture::csi2::Snapshot>),
    /// Read the receiver's counters now (before End), a read begun after this job arrived; its ticket is then
    /// answered.
    ReadNow(u64),
    #[cfg(feature = "seam")]
    Barrier(std::sync::mpsc::Sender<()>),
    #[cfg(feature = "seam")]
    ReadProbe(Option<Arc<dyn Fn() + Send + Sync>>, std::sync::mpsc::Sender<()>),
}

/// Control threads whose backend was dropped while they were inside an operation that did not return within
/// [`TX_TIMEOUT`] (a blocked bus access or counter read), and that have not returned since.
static ABANDONED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(feature = "seam")]
static ABANDONED_CHANGED: (Mutex<Vec<Arc<std::sync::atomic::AtomicU8>>>, std::sync::Condvar) = (Mutex::new(Vec::new()), std::sync::Condvar::new());

/// Waits for workers actually marked abandoned to report their exit.
#[cfg(feature = "seam")]
pub fn synchronize_abandoned_workers() {
    let mut guard = ABANDONED_CHANGED.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    while guard.iter().any(|state| state.load(std::sync::atomic::Ordering::SeqCst) != EXITED) { guard = ABANDONED_CHANGED.1.wait(guard).unwrap_or_else(std::sync::PoisonError::into_inner); }
    guard.clear();
}

/// The most control threads left abandoned at once in a process ([`abandoned_workers`]): while this many remain
/// blocked, a new backend returns [`io::ErrorKind::WouldBlock`] before invoking any device hook. Spawning a control
/// worker checks the limit again if the count changes during construction. A blocked worker is never replaced without limit.
pub const ABANDONED_WORKERS: usize = 4;

/// Control threads abandoned and still blocked in this process ([`ABANDONED_WORKERS`] at most).
pub fn abandoned_workers() -> usize {
    ABANDONED.load(std::sync::atomic::Ordering::SeqCst)
}

fn abandoned_worker_limit() -> io::Error {
    io::Error::new(io::ErrorKind::WouldBlock, format!("abandoned control worker limit ({ABANDONED_WORKERS}) reached; wait for blocked workers to return"))
}

const RUNNING: u8 = 0;
const EXITED: u8 = 1;
const LEFT: u8 = 2;

/// The control thread: it owns the device's register handle and the receiver's counter reader, so
/// neither a slow bus nor a slow read is ever waited on by a poll. One transaction at a time; results come back by id.
/// The backend owns it: dropped, the backend closes its queue and waits up to [`TX_TIMEOUT`] for the
/// operation under way, then joins it, or leaves it counted in [`abandoned_workers`] until it returns.
struct Ctl {
    jobs: std::sync::mpsc::SyncSender<Job>,
    done: std::sync::mpsc::Receiver<(u64, tx::Outcome, i64)>,
    bus: bool,
    rx: Arc<Rx>,
    worker: std::thread::JoinHandle<()>,
    /// RUNNING, EXITED (the thread returned) or LEFT (abandoned by its backend).
    state: Arc<std::sync::atomic::AtomicU8>,
    #[cfg(feature = "seam")]
    clock: Option<Arc<dyn Fn() -> Instant + Send + Sync>>,
}

impl Ctl {
    fn spawn(mut bus: Option<Box<dyn device::Bus>>) -> Option<Ctl> {
        use std::sync::atomic::Ordering::SeqCst;
        if ABANDONED.load(SeqCst) >= ABANDONED_WORKERS {
            return None;
        }
        let (jobs, job_rx) = std::sync::mpsc::sync_channel::<Job>(JOBS);
        let (done_tx, done) = std::sync::mpsc::channel();
        let rx = Arc::new(Rx::default());
        let (has_bus, shared) = (bus.is_some(), Arc::clone(&rx));
        let state = Arc::new(std::sync::atomic::AtomicU8::new(RUNNING));
        let exit = Arc::clone(&state);
        let run = move || {
            /// Marks the thread returned, and an abandoned one no longer blocked.
            struct Exit(Arc<std::sync::atomic::AtomicU8>);
            impl Drop for Exit {
                fn drop(&mut self) {
                    #[cfg(feature = "seam")]
                    let _guard = ABANDONED_CHANGED.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    if self.0.swap(EXITED, std::sync::atomic::Ordering::SeqCst) == LEFT {
                        ABANDONED.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                    }
                    #[cfg(feature = "seam")]
                    ABANDONED_CHANGED.1.notify_all();
                }
            }
            let _exit = Exit(exit);
            let mut reader: Option<unievent_capture::csi2::Reader> = None;
            let mut last: Option<unievent_capture::csi2::Snapshot> = None;
            let mut next = Instant::now();
            let mut ticket = None;
            #[cfg(feature = "seam")]
            let mut read_probe: Option<Arc<dyn Fn() + Send + Sync>> = None;
            loop {
                let wait = if reader.is_some() { next.saturating_duration_since(Instant::now()) } else { Duration::from_secs(3600) };
                match job_rx.recv_timeout(wait) {
                    Ok(Job::Tx(id, to, requested)) => {
                        let Some(b) = bus.as_mut() else { continue };
                        let out = tx::apply_on(&mut **b, to, &requested);
                        if done_tx.send((id, out, b.now_us())).is_err() {
                            return;
                        }
                    }
                    Ok(Job::Receiver(r, base)) => (reader, last, next) = (Some(r), base, Instant::now()),
                    Ok(Job::ReadNow(t)) => (ticket, next) = (Some(t), Instant::now()),
                    #[cfg(feature = "seam")]
                    Ok(Job::Barrier(done)) => { let _ = done.send(()); },
                    #[cfg(feature = "seam")]
                    Ok(Job::ReadProbe(probe, installed)) => { read_probe = probe; let _ = installed.send(()); },
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
                }
                if let Some(r) = reader.as_mut().filter(|_| Instant::now() >= next) {
                    next = Instant::now() + RECEIVER_EVERY;
                    use std::sync::atomic::Ordering::SeqCst;
                    #[cfg(feature = "seam")]
                    if let Some(probe) = &read_probe { probe(); }
                    match r.read() {
                        Ok(snap) => {
                            if let Some(l) = last {
                                for i in 0..unievent_capture::csi2::NAMES.len() {
                                    let d = l.delta(&snap, i);
                                    shared.total.fetch_add(d.new, SeqCst);
                                    if d.saturated {
                                        shared.flags.fetch_or(RX_SATURATED, SeqCst);
                                    }
                                }
                            }
                            last = Some(snap);
                            shared.flags.fetch_and(!RX_FAILED, SeqCst);
                            shared.flags.fetch_or(RX_READ, SeqCst);
                        }
                        Err(_) => _ = shared.flags.fetch_or(RX_FAILED, SeqCst),
                    }
                    shared.reads.fetch_add(1, SeqCst);
                    if let Some(t) = ticket.take() {
                        shared.answered.store(t, SeqCst);
                    }
                }
            }
        };
        let worker = std::thread::Builder::new().name("genx320-control".into()).spawn(run).ok()?;
        Some(Ctl { jobs, done, bus: has_bus, rx, worker, state, #[cfg(feature = "seam")] clock: None })
    }

    /// Closes the queue and waits up to `wait` for the operation under way; then joins the thread, or abandons it,
    /// counted until it returns.
    fn release(self, wait: Duration) {
        use std::sync::atomic::Ordering::SeqCst;
        #[cfg(feature = "seam")]
        let clock = self.clock.clone();
        let now = || {
            #[cfg(feature = "seam")]
            if let Some(f) = &clock { return f(); }
            Instant::now()
        };
        let Ctl { jobs, worker, state, .. } = self;
        drop(jobs);
        let until = now() + wait;
        while !worker.is_finished() && now() < until {
            seam::at(seam::At::WorkerReleaseWait);
            std::thread::sleep(Duration::from_millis(1));
        }
        if worker.is_finished() {
            let _ = worker.join();
            return;
        }
        #[cfg(feature = "seam")]
        let mut acknowledgments = ABANDONED_CHANGED.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        #[cfg(feature = "seam")]
        acknowledgments.push(state.clone());
        ABANDONED.fetch_add(1, SeqCst);
        if state.compare_exchange(RUNNING, LEFT, SeqCst, SeqCst).is_err() {
            // it returned meanwhile
            ABANDONED.fetch_sub(1, SeqCst);
        }
    }
}

/// Where End's final receiver reading stands.
enum Final {
    Changed,
    Wait,
    Done,
}

/// Where End's cutoff stands: waiting since then for a transaction still on the bus, or done, and whether
/// the device stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cut {
    Not,
    Waiting(Instant),
    Done(bool),
}

/// A transaction under way on the control thread: its id, number, the state asked for, the value as requested, and
/// when it was sent.
struct Flight {
    id: u64,
    t: u64,
    to: tx::Stc,
    requested: Vec<u8>,
    sent: Instant,
}

const HEADER: usize = 80;
const OFFSET_EXT: usize = 16;
const CRC: usize = 4;
/// One evidence entry on the wire.
const ENTRY: usize = 16;

/// The fewest payload bytes a `RawPacket` of at most `max_packet` bytes carries: a frame of `n` bytes is published
/// in at most `n.div_ceil(packet_room(max_packet))` packets.
pub fn packet_room(max_packet: u32) -> usize {
    (max_packet as usize).saturating_sub(HEADER + ENTRY * COUNTERS_WITH_RECEIVER.len() + OFFSET_EXT + CRC) & !7
}

/// A subscriber's decoder kept in step with the capture's at frame boundaries ([`COUNTERS`]): call
/// [`Follow::before`] with each packet before decoding its bytes. A lost packet is the subscriber's own gap.
///
/// New code should use [`unievent_backend::Follow`], which follows any source by the contract's causes, and decode with
/// `decode_frame` so a doubted boundary is doubted, not cleared (the session's Batcher does both). This type is to be
/// deprecated once the CLI and the Python binding have moved.
#[derive(Clone, Copy, Debug, Default)]
pub struct Follow(unievent_backend::Follow);

impl Follow {
    /// Clears `decoder`'s time base when `p` announces a boundary the capture cleared or doubted (a doubt cleared
    /// too: `decode` cannot doubt); a new boot starts the counts.
    pub fn before(&mut self, p: &Packet, decoder: &mut Evt21Decoder) {
        if self.0.before(p) != unievent_backend::Discontinuity::None {
            decoder.gap();
        }
    }
}

/// The DMA-BUF heap device for the profile's `transport.v4l2_heap`: under `/dev/dma_heap/` unless it is a path.
pub fn heap_path(h: &str) -> String {
    if h.starts_with('/') {
        h.into()
    } else {
        format!("/dev/dma_heap/{h}")
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub stream: StreamId,
    pub boot: BootId,
    /// The declared largest packet, CRC included.
    pub max_packet: u32,
    /// No frame for this long while streaming means the device is gone.
    pub silence: Duration,
    /// The same before a boot's first frame, while the sensor starts.
    pub startup: Duration,
    /// Faults injected into the capture, to prove losses reach the ledger.
    pub inject: Injection,
    pub geometry: unievent_core::Geometry,
}

impl Default for Options {
    fn default() -> Self {
        Options { stream: StreamId(1), boot: BootId(1), max_packet: 1 << 16, silence: Duration::from_millis(500), startup: Duration::from_secs(5), inject: Injection::default(), geometry: GENX320 }
    }
}

/// The decoder and the accounting of a boot, for [`unievent_capture::build_ledger`].
#[derive(Clone)]
pub struct Accounts {
    pub decoder: Evt21Decoder,
    pub acct: CaptureAccounting,
}

/// How many boots' ledgers [`Genx320::boot_accounts`] keeps whole.
pub const BOOT_ACCOUNTS: usize = 64;

/// The latest boots' ledgers, oldest first, each with its boot; how many older ones were folded, and their totals
/// ([`Folded`]): a boot past [`BOOT_ACCOUNTS`] leaves its detail, never its counts.
#[derive(Default)]
pub struct BootAccounts {
    pub boots: VecDeque<(BootId, Accounts)>,
    /// Ledgers folded into `folded`: `folded.boots`.
    pub dropped: u64,
    pub folded: Folded,
}

impl BootAccounts {
    /// Keeps `acc`, the latest ledger of boot `id`: a later ledger of the same boot replaces its earlier one; past
    /// [`BOOT_ACCOUNTS`] the oldest is folded.
    fn keep(&mut self, id: BootId, acc: Accounts) {
        if self.boots.back().is_some_and(|(last, _)| *last == id) {
            self.boots.pop_back();
        } else if self.boots.len() == BOOT_ACCOUNTS {
            if let Some((old, a)) = self.boots.pop_front() {
                self.folded.fold(old, &a);
                self.dropped += 1;
            }
        }
        self.boots.push_back((id, acc));
    }

    /// Takes in what was kept for this history while its lock was held, in order: ledgers the keeper already folded
    /// are newer than every one here, which are folded first.
    fn absorb(&mut self, folded: &mut Folded, kept: &mut VecDeque<(BootId, Accounts)>) {
        if folded.boots > 0 {
            while let Some((old, a)) = self.boots.pop_front() {
                self.folded.fold(old, &a);
                self.dropped += 1;
            }
            self.dropped += folded.boots;
            self.folded.merge(std::mem::take(folded));
        }
        for (id, acc) in kept.drain(..) {
            self.keep(id, acc);
        }
    }
}

/// A ledger on its way to an accessor whose lock a consumer held.
enum Hand {
    Latest(Accounts),
    Boot(BootId, Accounts),
    #[cfg(feature = "seam")]
    Barrier(std::sync::mpsc::Sender<()>),
}

fn try_take<T>(m: &LedgerMutex<T>) -> Option<std::sync::MutexGuard<'_, T>> {
    match m.try_lock() {
        Ok(g) => Some(g),
        Err(std::sync::TryLockError::Poisoned(p)) => Some(p.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// The ledgers a backend hands out: the latest one ([`Genx320::accounts`]) and the history
/// ([`Genx320::boot_accounts`]), each with its own publication state. Capture takes an accessor's lock only when it is
/// free and nothing for it waits with the keeper; otherwise the ledger goes to the keeper, a thread of its own that
/// publishes it once the consumer lets go, outliving the backend until it has. So capture never waits, a held lock
/// never loses a ledger (the final one included), and each accessor gets its ledgers in order.
struct Ledgers {
    accounts: Arc<LedgerMutex<Option<Accounts>>>,
    boots: Arc<LedgerMutex<BootAccounts>>,
    /// Ledgers sent to the keeper and not yet published, per accessor.
    latest_queued: Arc<std::sync::atomic::AtomicUsize>,
    boots_queued: Arc<std::sync::atomic::AtomicUsize>,
    keeper: std::sync::mpsc::Sender<Hand>,
}

impl Ledgers {
    fn new() -> io::Result<Self> {
        let (accounts, boots): (Arc<LedgerMutex<Option<Accounts>>>, Arc<LedgerMutex<BootAccounts>>) = (Arc::default(), Arc::default());
        let (latest_queued, boots_queued): (Arc<std::sync::atomic::AtomicUsize>, Arc<std::sync::atomic::AtomicUsize>) = (Arc::default(), Arc::default());
        let (keeper, rx) = std::sync::mpsc::channel();
        let (a, b, lq, bq) = (Arc::clone(&accounts), Arc::clone(&boots), Arc::clone(&latest_queued), Arc::clone(&boots_queued));
        std::thread::Builder::new().name("genx320-ledgers".into()).spawn(move || keep_ledgers(rx, a, b, lq, bq))?;
        Ok(Ledgers { accounts, boots, latest_queued, boots_queued, keeper })
    }

    /// Publishes boot `id`'s ledger to both accessors, never waiting.
    fn hand(&self, id: BootId, acc: Accounts) {
        use std::sync::atomic::Ordering::SeqCst;
        let latest = Accounts { decoder: acc.decoder.clone(), acct: acc.acct.clone() };
        match (self.latest_queued.load(SeqCst), try_take(&self.accounts)) {
            (0, Some(mut g)) => *g = Some(latest),
            _ => {
                self.latest_queued.fetch_add(1, SeqCst);
                let _ = self.keeper.send(Hand::Latest(latest));
            }
        }
        match (self.boots_queued.load(SeqCst), try_take(&self.boots)) {
            (0, Some(mut g)) => g.keep(id, acc),
            _ => {
                self.boots_queued.fetch_add(1, SeqCst);
                let _ = self.keeper.send(Hand::Boot(id, acc));
            }
        }
    }
}

/// The keeper: holds what it is sent (the latest ledger; the history, folded past [`BOOT_ACCOUNTS`]) and publishes it
/// as soon as each lock is free, looking again after a sleep that doubles to 10 ms; once its backend is gone and
/// everything is published, it returns.
fn keep_ledgers(
    rx: std::sync::mpsc::Receiver<Hand>,
    accounts: Arc<LedgerMutex<Option<Accounts>>>,
    boots: Arc<LedgerMutex<BootAccounts>>,
    latest_queued: Arc<std::sync::atomic::AtomicUsize>,
    boots_queued: Arc<std::sync::atomic::AtomicUsize>,
) {
    use std::sync::atomic::Ordering::SeqCst;
    let mut latest: Option<(Accounts, usize)> = None;
    let (mut kept, mut folded, mut kept_n) = (VecDeque::new(), Folded::default(), 0usize);
    let mut nap = Duration::from_millis(1);
    let mut barriers: Vec<std::sync::mpsc::Sender<()>> = Vec::new();
    let take = |h: Hand, latest: &mut Option<(Accounts, usize)>, kept: &mut VecDeque<(BootId, Accounts)>, folded: &mut Folded, kept_n: &mut usize, _barriers: &mut Vec<std::sync::mpsc::Sender<()>>| match h {
        #[cfg(feature = "seam")]
        Hand::Barrier(done) => _barriers.push(done),
        Hand::Latest(a) => {
            let n = latest.take().map_or(0, |l| l.1);
            *latest = Some((a, n + 1));
        }
        Hand::Boot(id, a) => {
            *kept_n += 1;
            if kept.back().is_some_and(|(last, _)| *last == id) {
                kept.pop_back();
            } else if kept.len() == BOOT_ACCOUNTS {
                if let Some((old, o)) = kept.pop_front() {
                    folded.fold(old, &o);
                }
            }
            kept.push_back((id, a));
        }
    };
    loop {
        if latest.is_none() && kept_n == 0 {
            match rx.recv() {
                Ok(h) => take(h, &mut latest, &mut kept, &mut folded, &mut kept_n, &mut barriers),
                Err(_) => return,
            }
        }
        while let Ok(h) = rx.try_recv() {
            take(h, &mut latest, &mut kept, &mut folded, &mut kept_n, &mut barriers);
        }
        if let Some((a, n)) = latest.take() {
            match try_take(&accounts) {
                Some(mut g) => {
                    *g = Some(a);
                    drop(g);
                    latest_queued.fetch_sub(n, SeqCst);
                }
                None => latest = Some((a, n)),
            }
        }
        if kept_n > 0 {
            if let Some(mut b) = try_take(&boots) {
                b.absorb(&mut folded, &mut kept);
                drop(b);
                boots_queued.fetch_sub(std::mem::take(&mut kept_n), SeqCst);
            }
        }
        if latest.is_some() || kept_n > 0 {
            std::thread::sleep(nap);
            nap = (nap * 2).min(Duration::from_millis(10));
        } else {
            for done in barriers.drain(..) { let _ = done.send(()); }
            nap = Duration::from_millis(1);
        }
    }
}

/// The most anomaly names [`Folded`] keeps apart; the rest are summed under "other".
const FOLDED_NAMES: usize = 64;
/// The longest first source error [`Folded`] keeps.
const FOLDED_ERROR: usize = 256;

/// The accounting of boots no longer kept whole, folded (the accounting merge): every loss by stage and
/// cause, summed, the events lost with their uncertainty, the anomalies by name, the frames and bytes counted, and how
/// many of the boots were not clean or failed, with the first failure. Bounded: one record per stage and cause, at most
/// the backend's registered anomaly names.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Folded {
    pub boots: u64,
    /// The first and the last boot folded.
    pub first: Option<BootId>,
    pub last: Option<BootId>,
    pub frames: u64,
    pub bytes_used: u64,
    pub losses: Vec<unievent_evidence::LossRecord>,
    /// Events lost over the folded boots: the sum of each boot's [`unievent_evidence::LossLedger::events_lost`],
    /// unknown when none was folded.
    pub events_lost: Option<Count>,
    pub anomalies: Vec<(unievent_evidence::Stage, String, u64)>,
    /// Boots whose ledger was not clean, boots that failed, and the first failure.
    pub unclean: u64,
    pub failed: u64,
    pub first_error: Option<String>,
}

fn add_counts(a: Count, b: Count) -> Count {
    let lo = a.lo().saturating_add(b.lo());
    match (a.hi(), b.hi()) {
        (Some(x), Some(y)) => Count::between(a.unit(), lo, x.saturating_add(y)).unwrap_or(Count::at_least(a.unit(), lo)),
        _ => Count::at_least(a.unit(), lo),
    }
}

impl Folded {
    /// Folds one boot's ledger in.
    pub fn fold(&mut self, id: BootId, a: &Accounts) {
        let (ledger, _) = unievent_capture::build_ledger(&a.decoder, &a.acct);
        let one = Folded {
            boots: 1,
            first: Some(id),
            last: Some(id),
            frames: a.acct.frames,
            bytes_used: a.acct.bytes_used,
            losses: ledger.records(),
            events_lost: Some(ledger.events_lost()),
            anomalies: ledger.anomalies().into_iter().map(|(s, n, v)| (s, n.to_string(), v)).collect(),
            unclean: u64::from(!ledger.is_clean()),
            failed: u64::from(a.acct.source_error.is_some()),
            first_error: a.acct.source_error.as_ref().map(|e| e.chars().take(FOLDED_ERROR).collect()),
        };
        self.merge(one);
    }

    /// Adds `o`'s totals, `o` being of later boots.
    pub fn merge(&mut self, o: Folded) {
        if o.boots == 0 {
            return;
        }
        self.boots += o.boots;
        self.first = self.first.or(o.first);
        self.last = o.last.or(self.last);
        self.frames = self.frames.saturating_add(o.frames);
        self.bytes_used = self.bytes_used.saturating_add(o.bytes_used);
        for r in o.losses {
            match self.losses.iter_mut().find(|k| k.stage == r.stage && k.cause == r.cause) {
                Some(k) => {
                    k.frames = k.frames.saturating_add(r.frames);
                    k.packets = k.packets.saturating_add(r.packets);
                    k.words = k.words.saturating_add(r.words);
                    k.bytes = k.bytes.saturating_add(r.bytes);
                    k.events = add_counts(k.events, r.events);
                    k.first_offset = k.first_offset.or(r.first_offset);
                }
                None => self.losses.push(r),
            }
        }
        self.events_lost = match (self.events_lost, o.events_lost) {
            (Some(a), Some(b)) => Some(add_counts(a, b)),
            (a, b) => a.or(b),
        };
        for (s, n, v) in o.anomalies {
            // past the bound, a new name is summed under "other" (one per stage)
            let n = if self.anomalies.len() >= FOLDED_NAMES && !self.anomalies.iter().any(|k| k.0 == s && k.1 == n) { "other".to_string() } else { n };
            match self.anomalies.iter_mut().find(|k| k.0 == s && k.1 == n) {
                Some(k) => k.2 = k.2.saturating_add(v),
                None => self.anomalies.push((s, n, v)),
            }
        }
        self.unclean += o.unclean;
        self.failed += o.failed;
        self.first_error = self.first_error.take().or(o.first_error);
    }
}

/// Maximum accepted configuration requests retained for restart replay. Admission returns
/// [`ConfigError::HistoryFull`] at this bound; construct a new backend to begin a new history.
/// Accepted requests are never evicted, including requests whose attempts failed or have not started.
pub const CONFIG_HISTORY: usize = 1024;

#[derive(Debug, Default)]
struct Requests {
    /// A transaction timed out on the control thread and has not returned: the bus takes no other.
    stuck: bool,
    /// Accepted, not yet started: the state asked for and the value as requested.
    pending: Option<(tx::Stc, Vec<u8>)>,
    /// Every accepted target and its original value, in acceptance order; bounded before admission.
    history: Vec<(tx::Stc, Vec<u8>)>,
    /// Prior accepted requests to transact again before admitting any new request.
    replay: VecDeque<(tx::Stc, Vec<u8>)>,
    /// A transaction is under way.
    busy: bool,
    /// The source runs and will conclude a request before End.
    open: bool,
    /// The state the next request changes.
    now: tx::Stc,
}

struct Knob(Mutex<Requests>);

impl Knob {
    fn lock(&self) -> std::sync::MutexGuard<'_, Requests> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Control for Knob {
    fn configure(&self, facility: &str, value: &[u8]) -> Result<(), ConfigError> {
        if !FACILITIES.iter().any(|f| f.name == facility) {
            return Err(ConfigError::Absent);
        }
        let mut r = self.lock();
        let to = tx::decode(facility, value, r.now).ok_or(ConfigError::Invalid)?;
        if !r.open {
            return Err(ConfigError::Ended);
        }
        if r.pending.is_some() || r.busy || r.stuck || !r.replay.is_empty() {
            return Err(ConfigError::Busy);
        }
        if r.history.len() >= CONFIG_HISTORY {
            return Err(ConfigError::HistoryFull);
        }
        r.history.push((to, value.to_vec()));
        r.pending = Some((to, value.to_vec()));
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Clock,
    Run,
    /// End is next, with this tail.
    End(Option<Count>),
    Done,
    Failed,
}

/// A transaction written to the device and not yet published: its number, the host time of its last register
/// access, and its record.
struct Attempt {
    t: u64,
    done_us: i64,
    out: tx::Outcome,
    /// Whether it leaves the configuration confirmed: set when it concludes.
    leaves: bool,
}

/// Sensor clock resets inside one frame that open a clock epoch each; a frame with more publishes the words after the
/// last of them in that one's epoch (the ticks stay inside each packet's span).
const RESETS: usize = 4;

/// The lowest and highest tick a frame's decode reached, per part of the frame between sensor clock resets.
#[derive(Default)]
struct Span {
    parts: [Option<(u64, u64)>; RESETS + 1],
    at: usize,
}

impl Span {
    fn see(&mut self, t: Timestamp) {
        let t = t.max(0) as u64;
        let p = &mut self.parts[self.at];
        *p = Some(p.map_or((t, t), |(lo, hi)| (lo.min(t), hi.max(t))));
    }
}

impl Sink for Span {
    fn cd_vector(&mut self, _x0: u16, _y: u16, _p: u8, t: Timestamp, _mask: u32) {
        self.see(t);
    }
    fn trigger(&mut self, t: Timestamp, _id: u8, _value: bool) {
        self.see(t);
    }
    fn others(&mut self, t: Timestamp, _subtype: u16, _payload: u32) {
        self.see(t);
    }
    fn clock_epoch(&mut self, e: unievent_core::ClockEpoch, _: i64) {
        if e.opening == unievent_core::Opening::Reset {
            self.at = (self.at + 1).min(RESETS);
        }
    }
    fn flush(&mut self) {}
}

/// The offsets of the words of `words` that fall back as the decoder's tolerant rule reads a sensor clock reset (a
/// TIME_HIGH below the one before by less than half the range, counted from `last`, the TIME_HIGH before them), at
/// most [`RESETS`] of them, and the offset of the first one past those.
fn resets(words: &[u8], mut last: Option<u64>) -> (([usize; RESETS], usize), Option<usize>) {
    let (mut at, mut n) = ([0; RESETS], 0);
    for (i, c) in words.chunks_exact(8).enumerate() {
        let w = u64::from_le_bytes(c.try_into().expect("8 bytes"));
        if w >> 60 != 0x8 {
            continue;
        }
        let t = ((w >> 32) & 0x0FFF_FFFF) << 6;
        if last.is_some_and(|l| t < l && l - t < 1 << 33) {
            if n == RESETS {
                return ((at, n), Some(8 * i));
            }
            at[n] = 8 * i;
            n += 1;
        }
        last = Some(t);
    }
    ((at, n), None)
}

pub struct Genx320<D: Device> {
    o: Options,
    #[cfg(feature = "seam")]
    clock: Option<Arc<dyn Fn() -> Instant + Send + Sync>>,
    decl: BackendContract<'static>,
    digest: u64,
    cap: Capture<Held<D>>,
    phase: Phase,
    opening: unievent_contract::ClockReason,
    /// The device exhausted naturally, independently of End tail confidence.
    natural_end: bool,
    /// Why the source ended before the device ran out: lost, or silent past its limit.
    early: Option<String>,
    seq: u64,
    /// The current frame: the words decoded (published), how many are published, its tick span.
    own: usize,
    sent: usize,
    span: Option<(u64, u64)>,
    /// Source offset of the current frame's first byte.
    offset: u64,
    /// The last TIME_HIGH the decoder saw, kept across the gaps that clear its time base.
    last_th: Option<u64>,
    heard: Instant,
    /// A stop asked for, the device time it was asked at, by when the frames filled before it must be taken, and
    /// whether a frame stamped after it was taken (so every frame filled before it was too).
    stopping: bool,
    stop_us: i64,
    stop_by: Instant,
    drained: bool,
    /// The device's buffers are cleared before each fill ([`device::Ops::cleared`]), read at each boot's start, and
    /// whether a frame this boot was withheld whole (no marker), dropped on the host, flagged with an error, or cut
    /// at a clock reset past [`RESETS`]: End is then uncertain, whatever bytes the frame held.
    cleared: bool,
    markerless: bool,
    /// A sensor clock reset the decode saw in bytes not published: before this frame's first published word
    /// (`reset_pending`), or after this frame's (`reset_after`), an epoch opens.
    reset_pending: bool,
    reset_after: bool,
    /// Whether the device offered its bus for the control thread: then a transaction never runs on the capture
    /// thread, even when the control thread is gone.
    offered: bool,
    /// The receiver reading last published this boot.
    rx_sent: Option<u64>,
    /// The final receiver reading before End: taken (a value), asked for (its ticket, when), and settled.
    rx_final: Option<u64>,
    rx_asked: Option<(u64, Instant)>,
    rx_done: bool,
    /// The receiver's counters were attached after the device started streaming, with no reading from before: the
    /// discards before their first reading are not known, so this boot's End is uncertain.
    rx_startup: bool,
    /// End's cutoff: the device stops streaming before the final reading, never under a transaction.
    cut: Cut,
    /// Each boot's accounting at its End or failure, for both accessors ([`Ledgers`]).
    ledgers: Ledgers,
    /// [`COUNTERS`]' readings, whether they changed since last published, whether the last frame withheld bytes and
    /// published none (a heartbeat announces them), and the decoder state the capture left at the end of the last
    /// frame (its time base cleared or doubted).
    marks: [u64; COUNTERS.len()],
    /// The control thread, a transaction under way on it, the last id sent, and the receiver's reading at this
    /// boot's start and as last published.
    ctl: Option<Ctl>,
    flight: Option<Flight>,
    jobs: u64,
    rx_base: u64,
    rx_mark: (Option<u64>, bool),
    announce: bool,
    announce_now: bool,
    cleared_after: bool,
    doubted_after: bool,
    /// The clock epoch of the current part; the current frame's sensor clock resets (offsets), the part being
    /// published, and each part's tick span after the first.
    epoch: u64,
    resets: ([usize; RESETS], usize),
    part: usize,
    part_spans: [Option<(u64, u64)>; RESETS + 1],
    /// The evidence and the source-offset extension of the packet lent, kept here so the packet borrows them.
    evid: [Evidence; COUNTERS_WITH_RECEIVER.len()],
    ext: [u8; 16],
    /// The last concluded transaction, and whether it confirmed the configuration.
    t: u64,
    confirmed: bool,
    attempt: Option<Attempt>,
    /// A concluded transaction waiting to be published, ahead of the frame that follows it.
    record: VecDeque<Attempt>,
    current: Option<Attempt>,
    requests: Arc<Knob>,
}

/// The live decoder: absolute sensor time, and a wrap counted when TIME_HIGH falls back by more than half its range,
/// so data lost across the 2^34 us wrap does not shift every later tick by a wrap.
fn fresh_decoder(g: unievent_core::Geometry) -> Evt21Decoder {
    Evt21Decoder::new().with_geometry(g.width, g.height).with_time_base(TimeBase::Absolute).with_tolerant_wrap(true)
}

/// The bytes of a frame's buffer `all` (the whole allocation, past a short `bytesused` too) after its first `published`
/// bytes that may be the sensor's: to the end of what the buffer may hold written, which is its first zero word from
/// `published` on where `unwritten_zero` declares that never-written bytes read zero and the sensor never sends that
/// word (the frame's words run from the buffer's start, none of them zero), else the buffer's end. The search reads at
/// most [`WITHHELD_SCAN_WORDS`] words: without a zero word among them, the whole rest is counted.
fn withheld(all: &[u8], published: usize, unwritten_zero: bool) -> usize {
    let rest = &all[published.min(all.len())..];
    if !unwritten_zero {
        return rest.len();
    }
    rest.chunks_exact(8).take(WITHHELD_SCAN_WORDS).position(|w| w.iter().all(|&b| b == 0)).map_or(rest.len(), |k| 8 * k)
}

/// With host clearing, count bytes from the actual published prefix to the rounded last nonzero byte.
/// This count includes the stopping word and all subsequent written words, regardless of their content.
fn withheld_cleared(all: &[u8], published: usize, marker: bool) -> usize {
    let written = device::written_end(all).div_ceil(8).saturating_mul(8).min(all.len());
    if !marker {
        return written;
    }
    written.saturating_sub(published)
}

/// Classify every measured suffix byte. A zero word inside the written extent is unproven, since a later
/// nonzero word rules out treating it as trailing fill. Inspect the stopping word and the entire trailing fill.
fn verified_empty_tail(all: &[u8], published: usize, measured: usize) -> Option<u64> {
    let end = published.checked_add(measured)?;
    if published % 8 != 0 || end > all.len() || !all[end..].iter().all(|&b| b == 0) {
        return None;
    }
    let mut verified = 0u64;
    for word in all[published..end].chunks_exact(8) {
        if unievent_evt::evt21::framed_native_word_is_event_free(word.try_into().unwrap()) {
            verified = verified.checked_add(8)?;
        }
    }
    Some(verified)
}

/// The declaration names what `d` says it is at this boot's start: its serial and component versions,
/// kept for the process's life by [`unievent_backend::intern`].
fn identify(decl: &mut BackendContract<'static>, d: &mut impl device::Ops) {
    let id = d.identity();
    decl.identity.serial = id.serial.as_deref().and_then(unievent_backend::intern);
    decl.identity.versions = unievent_backend::intern_versions(&id.versions).unwrap_or(&[]);
}

fn capture<D: Device>(mut d: D, g: unievent_core::Geometry) -> Capture<Held<D>> {
    let declared = d.guarantees();
    let mut cap = Capture::with_decoder(Held(d, declared), fresh_decoder(g));
    cap.acct.declare_startup_gap = true;
    cap
}

impl<D: Device> Genx320<D> {
    /// The backend over `device`, which streams already (a V4L2 device opens streaming).
    /// Returns [`io::ErrorKind::WouldBlock`] before any device hook when [`ABANDONED_WORKERS`] remain blocked.
    /// If a device supplies a bus, failure to start its control worker also refuses construction.
    pub fn new(device: D, o: Options) -> io::Result<Self> {
        if abandoned_workers() >= ABANDONED_WORKERS {
            return Err(abandoned_worker_limit());
        }
        if (o.max_packet as usize) < HEADER + ENTRY * COUNTERS_WITH_RECEIVER.len() + OFFSET_EXT + CRC + 8 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "max_packet cannot hold one word"));
        }
        let mut device = device;
        let mut decl = BackendContract {
            identity: Identity { stream: o.stream, boot: o.boot, sensor: "GenX320", serial: None, versions: &[] },
            acquisition: Acquisition { boundary: Boundary::SensorWords, format: "EVT21", preservation: Preservation::ByteExact, aux: &[] },
            observation: Observation {
                counters: &COUNTERS,
                blind_spots: blind_spots(false, false),
            },
            clock: ClockContract { tick_hz: TICK_HZ, epochs: &["boot", "sensor clock reset: a TIME_HIGH below the one before by less than 2^33 us"], lateness: None, host_stamps: None },
            configuration: &FACILITIES,
            resources: Resources {
                max_rate: None,
                scratch: &[],
                bus: "V4L2 DMA-BUF, I2C",
                memory: "frames are decoded in the receiver's buffer, lent until the next frame; each packet lends that buffer's bytes, uncopied and unchecksummed, until the next poll",
                max_packet: o.max_packet,
            },
            integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
        };
        identify(&mut decl, &mut device);
        let cleared = device.cleared();
        decl.observation.blind_spots = blind_spots(false, cleared);
        let bus = device.bus();
        let offered = bus.is_some() || device.has_bus();
        let ctl = match bus {
            None => None,
            Some(bus) => Some(Ctl::spawn(Some(bus)).ok_or_else(|| {
                if abandoned_workers() >= ABANDONED_WORKERS {
                    abandoned_worker_limit()
                } else {
                    io::Error::other("failed to spawn GenX320 control worker")
                }
            })?),
        };
        let requests = Arc::new(Knob(Mutex::new(Requests { open: true, ..Requests::default() })));
        let mut cap = capture(device, o.geometry);
        cap.inject = o.inject;
        cap.acct.host_cleared = cleared;
        Ok(Genx320 {
            o,
            #[cfg(feature = "seam")]
            clock: None,
            decl,
            digest: decl.digest(),
            cap,
            phase: Phase::Clock,
            opening: unievent_contract::ClockReason::Declared,
            natural_end: false,
            early: None,
            seq: 0,
            own: 0,
            sent: 0,
            span: None,
            offset: 0,
            last_th: None,
            heard: Instant::now(),
            stopping: false,
            stop_us: 0,
            stop_by: Instant::now(),
            drained: false,
            cleared,
            markerless: false,
            reset_pending: false,
            reset_after: false,
            offered,
            rx_sent: None,
            rx_final: None,
            rx_asked: None,
            rx_done: false,
            rx_startup: false,
            cut: Cut::Not,
            ledgers: Ledgers::new()?,
            marks: [0; COUNTERS.len()],
            ctl,
            flight: None,
            jobs: 0,
            rx_base: 0,
            rx_mark: (None, false),
            announce: false,
            announce_now: false,
            cleared_after: false,
            doubted_after: false,
            epoch: 1,
            resets: ([0; RESETS], 0),
            part: 0,
            part_spans: [None; RESETS + 1],
            evid: COUNTERS_WITH_RECEIVER.map(|c| Evidence { counter: c.id, cause: c.cause, unit: c.unit, value: Some(0), saturated: false, wrapped: false }),
            ext: [0; 16],
            t: 0,
            confirmed: false,
            attempt: None,
            record: VecDeque::new(),
            current: None,
            requests,
        })
    }

    fn now(&self) -> Instant {
        #[cfg(feature = "seam")]
        if let Some(f) = &self.clock { return f(); }
        Instant::now()
    }

    /// Injects monotonic observations of backend timeouts. Device I/O and control jobs remain real.
    #[cfg(feature = "seam")]
    pub fn with_clock(mut self, clock: Arc<dyn Fn() -> Instant + Send + Sync>) -> Self {
        let now = clock();
        if let Some(c) = &mut self.ctl { c.clock = Some(clock.clone()); }
        self.clock = Some(clock);
        self.heard = now;
        self.stop_by = now;
        self
    }

    /// Waits for a fresh real receiver read, used instead of guessing when its periodic worker ran.
    #[cfg(feature = "seam")]
    pub fn synchronize_receiver(&mut self) {
        use std::sync::atomic::Ordering::SeqCst;
        let c = self.ctl.as_ref().expect("receiver control worker");
        self.jobs += 1;
        c.jobs.send(Job::ReadNow(self.jobs)).expect("receiver worker is alive");
        while c.rx.answered.load(SeqCst) < self.jobs { std::thread::yield_now(); }
    }

    /// Installs an observer on the real receiver worker after its prior reads have finished. The callback runs
    /// before every subsequent actual read and may hold it until the fixture releases it.
    #[cfg(feature = "seam")]
    pub fn observe_receiver_reads(&self, observer: Option<Arc<dyn Fn() + Send + Sync>>) {
        let c = self.ctl.as_ref().expect("receiver control worker");
        let (done, ready) = std::sync::mpsc::channel();
        c.jobs.send(Job::ReadProbe(observer, done)).expect("receiver worker alive");
        ready.recv().expect("receiver observer installed");
    }

    /// Waits for the real control worker to finish all previously queued jobs.
    #[cfg(feature = "seam")]
    pub fn synchronize_control(&self) {
        let c = self.ctl.as_ref().expect("control worker" );
        let (done, ready) = std::sync::mpsc::channel();
        c.jobs.send(Job::Barrier(done)).expect("control worker alive" );
        ready.recv().expect("control barrier reply" );
    }

    /// A test barrier that waits until all ledgers already handed to the keeper are published.
    #[cfg(feature = "seam")]
    pub fn ledger_barrier(&self) -> impl FnOnce() + Send + 'static {
        let keeper = self.ledgers.keeper.clone();
        move || {
            let (done, ready) = std::sync::mpsc::channel();
            keeper.send(Hand::Barrier(done)).expect("ledger keeper alive");
            ready.recv().expect("ledger keeper barrier reply");
        }
    }

    /// An owned snapshot of this boot's real decoder and capture accounting, including a failed boot.
    /// Build its SDK loss ledger with `unievent_capture::build_ledger`; this does not assert completion.
    pub fn snapshot_accounts(&self) -> Accounts {
        Accounts { decoder: self.cap.decoder().clone(), acct: self.cap.acct.clone() }
    }

    /// The decoder and the accounting as they stood at the last End of any boot.
    pub fn accounts(&self) -> Arc<LedgerMutex<Option<Accounts>>> {
        self.ledgers.accounts.clone()
    }

    /// Every boot's decoder and accounting at its End or failure, the latest [`BOOT_ACCOUNTS`] of them: a supervised
    /// session's restart never overwrites an earlier boot's ledger.
    pub fn boot_accounts(&self) -> Arc<LedgerMutex<BootAccounts>> {
        self.ledgers.boots.clone()
    }

    fn reference(&self) -> ConfigRef {
        if let Some(f) = &self.flight {
            return ConfigRef::Transition(ConfigEpochId(f.t));
        }
        match &self.attempt {
            Some(a) => ConfigRef::Transition(ConfigEpochId(a.t)),
            None if self.confirmed => ConfigRef::Confirmed(ConfigEpochId(self.t)),
            None => ConfigRef::Transition(ConfigEpochId(self.t)),
        }
    }

    fn packet<'p>(&self, record: Record<'p>, ticks: Option<(u64, u64)>, config: ConfigRef) -> Packet<'p> {
        Packet {
            stream: self.o.stream,
            boot: self.o.boot,
            contract: self.digest,
            seq: self.seq,
            clock_epoch: ClockEpochId(self.epoch),
            tick_hz: TICK_HZ,
            ticks,
            config,
            coverage: Coverage::Packet,
            evidence: (&[][..]).into(),
            extensions: Extensions::NONE,
            record,
        }
    }

    /// Concludes the attempt: its record goes out next, and the state it leaves is the reference from then on.
    fn conclude(&mut self) {
        if let Some(a) = self.attempt.take() {
            let confirmed = match a.out.outcome {
                ConfigOutcome::Committed => true,
                ConfigOutcome::Failed if a.out.confidence == Certainty::Exact => true,
                ConfigOutcome::Failed => a.out.attempted.is_empty() && self.confirmed,
                _ => false,
            };
            (self.t, self.confirmed) = (a.t, confirmed);
            self.requests.lock().busy = false;
            self.record.push_back(Attempt { leaves: confirmed, ..a });
        }
    }

    /// Ends the source: any accepted request still waiting concludes unwritten, the attempt under way concludes, and
    /// End with `tail` follows.
    /// How long the device may send nothing: [`Options::startup`] before the first frame, [`Options::silence`] after.
    fn limit(&self) -> Duration {
        if self.cap.acct.frames == 0 { self.o.startup } else { self.o.silence }
    }

    /// Ends the source with an uncertain tail before the device ran out; `why` says so to the session.
    fn end_early(&mut self, why: Option<String>) {
        self.early = why;
        self.finish(Some(Count::at_least(Unit::Bytes, 0)));
    }

    fn finish(&mut self, tail: Option<Count>) {
        let waiting = {
            let mut r = self.requests.lock();
            r.open = false;
            let mut waiting: Vec<_> = r.pending.take().into_iter().collect();
            waiting.extend(r.replay.drain(..));
            waiting
        };
        if let Some(f) = self.flight.take() {
            // The source ends with a transaction under way: what it did is not known, and it may still be on the bus,
            // which a restart waits for (`stuck`).
            self.requests.lock().stuck = true;
            let error = Some(io::Error::other("the source ended during the transaction"));
            let out = tx::Outcome { requested: f.requested, attempted: Vec::new(), effective: Vec::new(), outcome: ConfigOutcome::EffectiveUnknown, confidence: Certainty::Unknown, error };
            self.attempt = Some(Attempt { t: f.t, done_us: 0, out, leaves: false });
        }
        self.conclude();
        for (_, requested) in waiting {
            let out = tx::Outcome { requested, attempted: Vec::new(), effective: Vec::new(), outcome: ConfigOutcome::Failed, confidence: Certainty::Bounded, error: None };
            self.attempt = Some(Attempt { t: self.t + 1, done_us: 0, out, leaves: false });
            self.conclude();
        }
        self.keep_accounts();
        self.phase = Phase::End(tail);
    }

    /// The counters' readings into the packet's evidence; how many entries.
    fn read_marks(&mut self) -> usize {
        for (e, &m) in self.evid.iter_mut().zip(&self.marks) {
            e.value = Some(m);
        }
        if self.decl.observation.counters.len() > COUNTERS.len() {
            let e = &mut self.evid[COUNTERS.len()];
            (e.value, e.saturated) = self.rx_mark;
            self.rx_sent = self.rx_mark.0.or(self.rx_sent);
            return COUNTERS_WITH_RECEIVER.len();
        }
        COUNTERS.len()
    }

    /// Reads the receiver's counters on the control thread from now on: the declaration gains
    /// [`RECEIVER_DISCARDS`], and the reading rides with the other counters. A reader that cannot read reports the
    /// count unknown, never 0. The device streams already, so the discards before the reader's first reading are not
    /// known: this boot's End is uncertain, whatever the readings after. [`Genx320::with_receiver_from`]
    /// takes a reading from before the device streamed instead.
    pub fn with_receiver(self, reader: unievent_capture::csi2::Reader) -> Self {
        self.attach(reader, None)
    }

    /// [`Genx320::with_receiver`], counting from `before`, the receiver's reading taken before the device started
    /// streaming: every discard since is counted, and the boot's start is covered.
    pub fn with_receiver_from(self, reader: unievent_capture::csi2::Reader, before: unievent_capture::csi2::Snapshot) -> Self {
        self.attach(reader, Some(before))
    }

    fn attach(mut self, reader: unievent_capture::csi2::Reader, before: Option<unievent_capture::csi2::Snapshot>) -> Self {
        if self.ctl.is_none() {
            self.ctl = Ctl::spawn(None);
        }
        if let Some(c) = &self.ctl {
            if c.jobs.try_send(Job::Receiver(reader, before)).is_ok() {
                self.decl.observation.counters = &COUNTERS_WITH_RECEIVER;
                self.decl.observation.blind_spots = blind_spots(true, self.cleared);
                self.digest = self.decl.digest();
                self.announce = true;
                self.rx_startup = before.is_none();
            }
        }
        self
    }

    /// End's cutoff: the device stops streaming, so nothing is acquired after it. Never under a transaction
    /// still on the control thread (one under way at End, or one that timed out, is `stuck`): that is waited for
    /// across polls, never past `deadline`, at most [`TX_TIMEOUT`] in all; past it the device is left streaming,
    /// unavailable (a restart refuses it until the bus returns), and the cutoff fails. The device's own cutoff is
    /// fallible and bounded by `deadline` where it can be ([`device::Ops::cutoff`]). `None`: not settled yet; else
    /// whether the device stopped.
    fn cutoff(&mut self, deadline: Instant) -> Option<bool> {
        let since = match self.cut {
            Cut::Done(ok) => return Some(ok),
            Cut::Waiting(t) => t,
            Cut::Not => self.now(),
        };
        loop {
            self.bus_returned();
            if !self.requests.lock().stuck {
                break;
            }
            seam::at(seam::At::CutoffWait);
            if self.now().saturating_duration_since(since) >= TX_TIMEOUT {
                self.cut = Cut::Done(false);
                return Some(false);
            }
            let now = self.now();
            if now >= deadline {
                self.cut = Cut::Waiting(since);
                return None;
            }
            std::thread::sleep((deadline - now).min(Duration::from_millis(1)));
        }
        let ok = self.cap.source.0.cutoff(deadline).is_ok();
        self.cut = Cut::Done(ok);
        Some(ok)
    }

    /// Takes what the control thread sent back for transactions no longer under way (one that timed out, one under
    /// way at End): once each returned, the bus is free again.
    fn bus_returned(&mut self) {
        let Some(c) = &self.ctl else { return };
        if self.flight.is_some() {
            return;
        }
        while c.done.try_recv().is_ok() {
            self.requests.lock().stuck = false;
        }
    }

    /// The receiver's reading at End, once per boot, after the cutoff (nothing streams after it): a read is asked
    /// of the control thread, one begun after the ask, which answers its ticket; it is waited for across polls, never
    /// past `deadline`, at most [`FINAL_READ`] in all. `Changed` when it differs from the one last published (a
    /// heartbeat carries it); `Done` when not, or when it did not come or failed (then `rx_final` stays unset and End
    /// is uncertain).
    fn final_reading(&mut self, deadline: Instant) -> Final {
        use std::sync::atomic::Ordering::SeqCst;
        if self.rx_done {
            return Final::Done;
        }
        let Some(c) = self.ctl.as_ref() else {
            self.rx_done = true;
            return Final::Done;
        };
        let (ticket, asked) = match self.rx_asked {
            Some(a) => a,
            None => {
                self.jobs += 1;
                if c.jobs.try_send(Job::ReadNow(self.jobs)).is_err() {
                    self.rx_done = true;
                    return Final::Done;
                }
                self.rx_asked = Some((self.jobs, self.now()));
                (self.jobs, self.now())
            }
        };
        while c.rx.answered.load(SeqCst) < ticket {
            seam::at(seam::At::FinalReadWait);
            if self.now().saturating_duration_since(asked) >= FINAL_READ {
                self.rx_done = true;
                return Final::Done;
            }
            let now = self.now();
            if now >= deadline {
                return Final::Wait;
            }
            std::thread::sleep((deadline - now).min(Duration::from_millis(1)));
        }
        self.rx_done = true;
        let rx = c.rx.reading(self.rx_base);
        if rx.0.is_none() {
            return Final::Done;
        }
        self.rx_final = rx.0;
        let changed = rx != self.rx_mark || self.rx_sent != rx.0;
        self.rx_mark = rx;
        if changed { Final::Changed } else { Final::Done }
    }

    /// Takes the result of the transaction under way when the control thread has it (or concludes it unknown past
    /// [`TX_TIMEOUT`]); true if it says the device left. Results of earlier ones (a boot restarted, a timeout) are
    /// dropped, and only once the stuck one returns are requests taken again.
    fn collect(&mut self) -> bool {
        let Some(c) = &self.ctl else { return false };
        let mut got = None;
        while let Ok((id, out, at)) = c.done.try_recv() {
            match &self.flight {
                Some(f) if f.id == id => got = Some((out, at)),
                _ => self.requests.lock().stuck = false,
            }
        }
        let Some(f) = self.flight.take() else { return false };
        let (out, done_us) = match got {
            Some(r) => r,
            None if self.now().saturating_duration_since(f.sent) >= TX_TIMEOUT => {
                self.requests.lock().stuck = true;
                let error = Some(io::Error::new(io::ErrorKind::TimedOut, format!("the transaction took over {TX_TIMEOUT:?} on the bus")));
                let out = tx::Outcome { requested: f.requested.clone(), attempted: Vec::new(), effective: Vec::new(), outcome: ConfigOutcome::EffectiveUnknown, confidence: Certainty::Unknown, error };
                (out, self.cap.source.0.now_us())
            }
            None => {
                self.flight = Some(f);
                return false;
            }
        };
        let gone = out.error.as_ref().is_some_and(device::lost);
        if out.outcome != ConfigOutcome::Failed || !out.attempted.is_empty() {
            self.requests.lock().now = f.to;
        }
        self.attempt = Some(Attempt { t: f.t, done_us, out, leaves: false });
        gone
    }

    /// Hands out the decoder and the accounting as they stand, for the loss ledger, to both accessors: capture never
    /// waits for them, and a ledger a held lock keeps out goes to the keeper ([`Ledgers`]).
    fn keep_accounts(&mut self) {
        let (decoder, acct) = (self.cap.decoder().clone(), self.cap.acct.clone());
        self.ledgers.hand(self.o.boot, Accounts { decoder, acct });
    }

    /// Fails the boot. The ledger is kept, with the failure as its source error: a DQBUF error after
    /// hours leaves the accounting of every frame before it.
    fn fail(&mut self, e: io::Error) -> io::Result<Poll<'_>> {
        self.phase = Phase::Failed;
        self.attempt = None;
        self.record.clear();
        {
            let mut r = self.requests.lock();
            r.open = false;
            r.busy = false;
            r.pending = None;
            r.replay.clear();
        }
        self.cap.acct.source_error.get_or_insert_with(|| e.to_string());
        self.keep_accounts();
        Err(e)
    }

    /// A transaction that cannot reach the control thread concludes Failed, nothing written; `None` (nothing for the
    /// capture thread to apply).
    fn refuse(&mut self, requested: Vec<u8>) -> Option<(tx::Stc, Vec<u8>)> {
        let error = Some(io::Error::other("the control thread is gone: the transaction was not written"));
        let out = tx::Outcome { requested, attempted: Vec::new(), effective: Vec::new(), outcome: ConfigOutcome::Failed, confidence: Certainty::Bounded, error };
        self.attempt = Some(Attempt { t: self.t + 1, done_us: self.cap.source.0.now_us(), out, leaves: false });
        None
    }

    /// Takes the next frame, or ends or fails the source; `Ok(false)` when none came by the deadline.
    fn next_frame(&mut self, deadline: Instant) -> io::Result<bool> {
        if self.collect() {
            self.end_early(Some("the device was lost during a configuration transaction".into()));
            return Ok(true);
        }
        let pending = if self.flight.is_some() {
            None
        } else {
            let mut r = self.requests.lock();
            let p = if r.busy { None } else { r.pending.take().or_else(|| r.replay.pop_front()) };
            r.busy |= p.is_some();
            p
        };
        seam::at(seam::At::Taken);
        let pending = match (pending, &self.ctl) {
            (Some((to, requested)), Some(c)) if c.bus => {
                // On the control thread: the frames go on meanwhile, in transition.
                self.jobs += 1;
                match c.jobs.try_send(Job::Tx(self.jobs, to, requested.clone())) {
                    Ok(()) => {
                        self.flight = Some(Flight { id: self.jobs, t: self.t + 1, to, requested, sent: self.now() });
                        None
                    }
                    Err(_) => self.refuse(requested),
                }
            }
            // The device's bus is the control thread's: without one, the transaction fails unwritten, never blocking
            // the capture thread on the bus.
            (Some((_, requested)), _) if self.offered => self.refuse(requested),
            (p, _) => p,
        };
        if let Some((to, requested)) = pending {
            let out = tx::apply(&mut self.cap.source.0, to, &requested);
            let done_us = self.cap.source.0.now_us();
            let gone = out.error.as_ref().is_some_and(device::lost);
            if out.outcome != ConfigOutcome::Failed || !out.attempted.is_empty() {
                self.requests.lock().now = to;
            }
            self.attempt = Some(Attempt { t: self.t + 1, done_us, out, leaves: false });
            if gone {
                self.end_early(Some("the device was lost during a configuration transaction".into()));
                return Ok(true);
            }
        }
        match self.cap.source.0.advance(deadline) {
            Err(e) if device::lost(&e) => self.end_early(Some(format!("the device was lost: {e}"))),
            Err(e) => return Err(e),
            Ok(Delivered::Finished) => {
                self.natural_end = !self.stopping;
                self.finish(None);
            }
            Ok(Delivered::Pending) if self.now().saturating_duration_since(self.heard) > self.limit() => {
                // A stop that waits out the device's silence is the stop's own end, not a device gone.
                let first = if self.cap.acct.frames == 0 { "first" } else { "next" };
                let why = (!self.stopping).then(|| format!("the device went silent: no {first} frame within {:?}", self.limit()));
                self.end_early(why)
            }
            Ok(Delivered::Pending) => return Ok(false),
            Ok(Delivered::Unit) => {
                self.heard = self.now();
                let stamp = self.cap.source.0.held().map_or(i64::MAX, |(_, m)| m.timestamp_us);
                self.drained |= self.stopping && stamp > self.stop_us;
                if self.attempt.as_ref().is_some_and(|a| stamp > a.done_us) {
                    self.conclude();
                }
                let before = self.last_th;
                let mut span = Span::default();
                let a = &self.cap.acct;
                let (seq0, drop0, err0) = (a.sequence_gap_frames + a.sequence_resets, a.injected_frames, a.error_frames);
                let (cut0, und0) = (self.cap.decoder().counters().marker_mid_frame, self.cap.decoder().counters().marker_unresolved);
                // The words decoded, not the capture's archive share: bytes from the first marker-like word on stay out
                // of the stream, and every one of them that may be the sensor's is announced. A frame dropped on the
                // host or flagged with an error by the driver publishes nothing: all its bytes that may be the
                // sensor's are announced, and a flagged frame's to its buffer's end, since a frame the driver could not
                // write whole proves nothing by a zero word.
                let stepped = self.cap.step(&mut span, &mut |_: &[u8]| {})?;
                // With host clearing, a frame without its marker is withheld whole: it is a cut, and its last word may
                // be partial, its missing bytes read as the clear's zeros.
                let quarantined = self.cleared && stepped.is_some_and(|s| !s.end.marker && !s.dropped && !s.meta.error);
                let decoded = stepped.filter(|s| !s.dropped && !s.meta.error).map_or(0, |s| s.end.valid_len);
                let decoded = if quarantined { 0 } else { decoded };
                // Sensor clock resets the decode saw split the frame: each later part opens an epoch. Past RESETS of
                // them, the frame is published up to the first it cannot represent; the rest is withheld.
                let (resets, over) = match (span.at, self.cap.source.0.held()) {
                    (0, _) | (_, None) => (([0; RESETS], 0), None),
                    (_, Some((data, _))) => resets(&data[..decoded], before.map(|t| t & ((1 << WRAP_BITS) - 1))),
                };
                let decoded = over.unwrap_or(decoded);
                // A reset the decode saw in bytes not published: the next frame's first published word is in a new
                // epoch (this frame's prefix, if any, is not); one from an earlier frame applies to this one.
                self.reset_pending |= std::mem::replace(&mut self.reset_after, span.at > resets.1 || over.is_some());
                let (withheld, stopping_capacity, verified) = match (stepped, self.cap.source.0.held()) {
                    (Some(s), Some((view, _))) => {
                        // Stimulus::allocation(None) declares that the held view is the whole allocation. An
                        // explicitly supplied allocation shorter than that view cannot certify a ceiling.
                        let allocation = self.cap.source.0.allocation();
                        let all = allocation.filter(|a| a.len() >= view.len()).unwrap_or(view);
                        let withheld = if self.cleared {
                            withheld_cleared(all, decoded, s.end.marker && !s.dropped && !s.meta.error) as u64
                        } else {
                            withheld(all, decoded, self.cap.source.1.unwritten_zero && !s.meta.error) as u64
                        };
                        let capacity = if self.cleared && s.end.marker && !s.dropped && !s.meta.error
                            && !quarantined && over.is_none() && decoded <= view.len()
                            && allocation.is_none_or(|a| a.len() >= view.len()) {
                            Some(withheld)
                        } else {
                            None
                        };
                        let verified = capacity.and_then(|_| verified_empty_tail(all, decoded, withheld as usize)).unwrap_or(0);
                        (withheld, capacity, verified)
                    }
                    _ => (0, None, 0),
                };
                self.cap.acct.record_stopping_word_capacity(stopping_capacity);
                self.cap.acct.record_withheld_population(verified, withheld - verified);
                let unsure = stepped.is_some_and(|s| s.dropped || s.meta.error);
                self.markerless |= quarantined || over.is_some() || (self.cleared && unsure);
                // The capture's decoder state at this frame's start, as `Capture::step` sets it: cleared at a
                // sequence gap or after a dropped, error-flagged or cut frame, doubted (unless cleared) at an unproven step or after
                // an undecided marker. A subscriber clears or doubts at the same boundary, so it decodes what the
                // capture decoded.
                let (a, c) = (&self.cap.acct, self.cap.decoder().counters());
                let cleared = self.cleared_after || a.sequence_gap_frames + a.sequence_resets != seq0;
                let doubted = !cleared && (self.doubted_after || a.doubts_last_step());
                self.cleared_after = a.injected_frames != drop0 || a.error_frames != err0 || c.marker_mid_frame != cut0;
                // The capture decoded words a subscriber is never given (a withheld cut frame, a suffix past RESETS
                // resets): its time base after them is not the subscriber's. Both clear it, so the next
                // frame's words before a TIME_HIGH are set aside on both sides, counted in the capture's ledger.
                self.cleared_after |= quarantined || over.is_some();
                self.doubted_after = c.marker_unresolved != und0;
                let marks = [a.sequence_gap_frames, self.marks[1] + cleared as u64, self.marks[2] + withheld, self.marks[3] + doubted as u64];
                if let Some(c) = &self.ctl {
                    let rx = c.rx.reading(self.rx_base);
                    self.announce |= rx != self.rx_mark && self.decl.observation.counters.len() > COUNTERS.len();
                    self.rx_mark = rx;
                }
                self.announce |= marks != self.marks;
                self.announce_now = withheld > 0 && decoded == 0;
                self.marks = marks;
                if quarantined || over.is_some() {
                    self.cap.gap();
                }
                self.last_th = self.cap.decoder().last_time_high_us().or(self.last_th);
                self.offset += self.own as u64;
                (self.own, self.sent) = (decoded, 0);
                self.resets = resets;
                (self.part, self.part_spans) = (0, span.parts);
                self.span = match (span.parts[0], before) {
                    (Some((lo, hi)), Some(th)) => Some((lo.min(th), hi.max(th + 63))),
                    (Some(s), None) => Some(s),
                    (None, Some(th)) => Some((th, th + 63)),
                    (None, None) => None,
                };
            }
        }
        Ok(true)
    }
}

impl<D: Device> Drop for Genx320<D> {
    /// The control thread is released before the device is torn down: its queue closes, and the device
    /// goes only once the operation under way returned, or [`TX_TIMEOUT`] passed and the thread was abandoned
    /// ([`abandoned_workers`]).
    fn drop(&mut self) {
        if let Some(c) = self.ctl.take() {
            c.release(TX_TIMEOUT);
        }
    }
}

impl<D: Device> Backend<'static> for Genx320<D> {
    fn contract(&self) -> BackendContract<'static> {
        self.decl
    }

    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
        let mut empty = 0;
        loop {
            match self.phase {
                Phase::Done => return Ok(Poll::Ended),
                Phase::Failed => return Err(io::Error::new(io::ErrorKind::BrokenPipe, "the source failed; restart it")),
                Phase::Clock => {
                    self.phase = Phase::Run;
                    self.heard = self.now();
                    self.seq += 1;
                    return Ok(Poll::Packet(self.packet(Record::Clock { wrap_bits: WRAP_BITS, reason: self.opening }, None, ConfigRef::Transition(ConfigEpochId(0)))));
                }
                _ => {}
            }
            if let Some(a) = self.record.pop_front() {
                self.seq += 1;
                let t = ConfigEpochId(a.t);
                let config = if a.leaves { ConfigRef::Confirmed(t) } else { ConfigRef::Transition(t) };
                let head = self.packet(Record::Progress(unievent_contract::Progress::Heartbeat), None, config);
                let o = &self.current.insert(a).out;
                let c = Config { requested: &o.requested, validated: &o.requested, attempted: &o.attempted, effective: &o.effective, outcome: o.outcome, confidence: o.confidence };
                return Ok(Poll::Packet(Packet { record: Record::Config(c), ..head }));
            }
            if self.sent < self.own && self.sent == 0 && self.part == 0 && std::mem::take(&mut self.reset_pending) {
                (self.epoch, self.seq) = (self.epoch + 1, self.seq + 1);
                return Ok(Poll::Packet(self.packet(Record::Clock { wrap_bits: WRAP_BITS, reason: unievent_contract::ClockReason::Reset }, None, self.reference())));
            }
            if self.sent < self.own {
                let (resets, n_resets) = self.resets;
                if self.part < n_resets && self.sent == resets[self.part] {
                    // a sensor clock reset: the words from its TIME_HIGH on are in a new epoch, which a Clock opens
                    (self.part, self.epoch, self.seq) = (self.part + 1, self.epoch + 1, self.seq + 1);
                    return Ok(Poll::Packet(self.packet(Record::Clock { wrap_bits: WRAP_BITS, reason: unievent_contract::ClockReason::Reset }, None, self.reference())));
                }
                let end = if self.part < n_resets { resets[self.part] } else { self.own };
                let span = if self.part == 0 { self.span } else { self.part_spans[self.part] };
                let n_ev = if std::mem::take(&mut self.announce) { self.read_marks() } else { 0 };
                let room = (self.o.max_packet as usize - HEADER - ENTRY * n_ev - OFFSET_EXT - CRC) & !7;
                let (at, n) = (self.sent, room.min(end - self.sent));
                self.sent += n;
                self.seq += 1;
                self.ext = Extensions::source_offset(self.offset + at as u64);
                // Lent, never copied: the payload is the receiver's buffer, the header facts this backend's own.
                if self.cap.source.0.held().is_none() {
                    return self.fail(io::Error::other("the frame was released before it was published"));
                }
                let (data, _) = self.cap.source.0.held().expect("held, checked above");
                let extensions = Extensions::wire(&self.ext).expect("one source-offset extension");
                let p = Packet { evidence: (&self.evid[..n_ev]).into(), extensions, ..self.packet(Record::RawPacket(&data[at..at + n]), span, self.reference()) };
                return Ok(Poll::Packet(p));
            }
            if std::mem::take(&mut self.announce_now) {
                // a frame that withheld bytes and published none: the counters ride on a heartbeat of their own
                let n_ev = self.read_marks();
                self.announce = false;
                self.seq += 1;
                let p = Packet { evidence: (&self.evid[..n_ev]).into(), ..self.packet(Record::Progress(unievent_contract::Progress::Heartbeat), None, self.reference()) };
                return Ok(Poll::Packet(p));
            }
            if let Phase::End(_) = self.phase {
                match self.cutoff(deadline) {
                    None => return Ok(Poll::Pending),
                    // no final reading is certified without the cutoff
                    Some(false) => self.rx_done = true,
                    Some(true) => {}
                }
            }
            if let (Phase::End(_), true) = (self.phase, self.decl.observation.counters.len() > COUNTERS.len()) {
                match self.final_reading(deadline) {
                    Final::Changed => {
                        self.announce_now = true;
                        continue;
                    }
                    Final::Wait => return Ok(Poll::Pending),
                    Final::Done => {}
                }
            }
            if let Phase::End(tail) = self.phase {
                self.phase = Phase::Done;
                self.seq += 1;
                // Withheld bytes are possibly lost: an End after any is never complete.
                let withheld = self.marks[WITHHELD_BYTES as usize - 1];
                let unread = self.decl.observation.counters.len() > COUNTERS.len() && (self.rx_final.is_none() || self.rx_startup);
                let tail = match tail {
                    // a device not stopped (a transaction stuck on the bus, a cutoff that failed) is in no known state
                    None if self.markerless || unread || self.cut == Cut::Done(false) => Tail::Uncertain(Count::at_least(Unit::Bytes, 0)),
                    None if withheld > 0 => Tail::Uncertain(Count::between(Unit::Bytes, 0, withheld).unwrap_or(Count::at_least(Unit::Bytes, 0))),
                    t => t.map_or(Tail::Complete, Tail::Uncertain),
                };
                return Ok(Poll::Packet(self.packet(Record::End { last_committed_seq: self.seq - 1, tail }, None, self.reference())));
            }
            // A stop takes the frames the receiver filled before it: until one stamped after the stop is taken, then
            // End. A device that sends none by `silence` after the stop may hold more: End is then uncertain.
            if self.stopping && (self.drained || self.now() >= self.stop_by) {
                self.finish((!self.drained).then_some(Count::at_least(Unit::Bytes, 0)));
                continue;
            }
            let deadline = if self.stopping { deadline.min(self.stop_by) } else { deadline };
            // Past its deadline, poll takes no further frame (the first is taken, so `poll(self.now())` progresses).
            if empty >= 1 && self.now() >= deadline {
                return Ok(Poll::Pending);
            }
            empty += 1;
            match self.next_frame(deadline) {
                Ok(true) => {}
                Ok(false) => return Ok(Poll::Pending),
                Err(e) => return self.fail(e),
            }
        }
    }

    fn finished(&self) -> bool {
        self.natural_end && self.phase == Phase::Done
    }

    fn ended_early(&self) -> Option<String> {
        self.early.clone()
    }

    fn control(&self) -> Arc<dyn Control> {
        self.requests.clone()
    }

    fn stop(&mut self) {
        if !self.stopping {
            (self.stop_us, self.stop_by) = (self.cap.source.0.now_us(), self.now() + self.o.silence);
        }
        self.stopping = true;
        self.requests.lock().open = false;
    }

    /// A new boot: the device restarts, the capture starts a new acquisition with a fresh decoder, and the
    /// configuration is unconfirmed again (the sensor forgets its registers between streams).
    fn restart(&mut self) -> io::Result<()> {
        // A transaction still on the control thread (under way, or one that timed out) may still touch the sensor:
        // the device restarts only once it returned or TX_TIMEOUT passed, and then requests stay refused until it
        // returns (`stuck`).
        let mut waiting = self.flight.take().map(|f| f.id);
        let mut stuck = self.requests.lock().stuck;
        if let Some(c) = &self.ctl {
            let until = self.now() + TX_TIMEOUT;
            while waiting.is_some() || stuck {
                seam::at(seam::At::RestartWait);
                match c.done.recv_timeout(until.saturating_duration_since(self.now())) {
                    Ok((id, _, _)) if Some(id) == waiting => waiting = None,
                    Ok(_) => stuck = false,
                    Err(_) => break,
                }
            }
        }
        self.requests.lock().stuck = stuck || waiting.is_some();
        if stuck || waiting.is_some() {
            return Err(io::Error::new(io::ErrorKind::TimedOut, format!("a transaction is still on the bus after {TX_TIMEOUT:?}: the device is not restarted under it")));
        }
        self.cap.source.0.restart()?;
        self.opening = unievent_contract::ClockReason::Restart;
        (self.natural_end, self.early) = (false, None);
        self.cap.source.1 = self.cap.source.0.guarantees();
        identify(&mut self.decl, &mut self.cap.source.0);
        self.cleared = self.cap.source.0.cleared();
        self.decl.observation.blind_spots = blind_spots(self.decl.observation.counters.len() > COUNTERS.len(), self.cleared);
        self.digest = self.decl.digest();
        (self.markerless, self.reset_pending, self.reset_after) = (false, false, false);
        // The receiver's reading runs on across the restart, so the new boot's start is covered once it read once.
        let read = self.ctl.as_ref().is_some_and(|c| c.rx.flags.load(std::sync::atomic::Ordering::SeqCst) & RX_READ != 0);
        (self.rx_final, self.rx_asked, self.rx_done, self.rx_startup, self.cut) = (None, None, false, self.rx_startup && !read, Cut::Not);
        let _ = self.cap.replace_decoder(fresh_decoder(self.o.geometry));
        self.cap.acct = CaptureAccounting::default();
        self.cap.acct.declare_startup_gap = true;
        self.cap.acct.host_cleared = self.cleared;
        self.heard = self.now();
        self.o.boot = BootId(self.o.boot.0.wrapping_add(1));
        self.decl.identity.boot = self.o.boot;
        (self.phase, self.seq, self.own, self.sent, self.span, self.offset, self.last_th) = (Phase::Clock, 0, 0, 0, None, 0, None);
        (self.stopping, self.drained, self.t, self.confirmed, self.attempt, self.current) = (false, false, 0, false, None, None);
        (self.marks, self.announce, self.announce_now, self.cleared_after, self.doubted_after) = ([0; COUNTERS.len()], false, false, false, false);
        // The new boot's reading starts after the discards last published: those the boot before never published
        // are the new boot's first reading's, counted once.
        if self.ctl.is_some() {
            self.rx_base += self.rx_sent.take().unwrap_or(0);
            self.rx_mark = (None, false);
            self.announce = self.decl.observation.counters.len() > COUNTERS.len();
        }
        (self.epoch, self.resets, self.part) = (1, ([0; RESETS], 0), 0);
        self.record.clear();
        let mut r = self.requests.lock();
        let history = std::mem::take(&mut r.history);
        let replay = history.iter().cloned().collect();
        *r = Requests { open: true, stuck: r.stuck, history, replay, ..Requests::default() };
        Ok(())
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests;
