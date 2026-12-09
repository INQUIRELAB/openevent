//! The session runtime: one capture thread polls a [`Backend`], validates and admits every
//! owned record (bare heartbeats update liveness only), copies each admitted packet once into budgeted owned storage ([`ADMIT_COPY`]), and hands it to every lane
//! in sequence order.
//!
//! While acquiring, capture takes a lane's queue only with `try_lock`; what it cannot hand over stays in that lane's
//! pending queue, in order, and each refused attempt is counted ([`LaneHealth::handoff_misses`]). Closing a lane, it
//! retries a busy queue, sleeping between tries, for at most [`Config::drain`], then puts the omitted seqs in the lane's
//! terminal record. While acquiring, capture never waits on a consumer or on health, which reads atomics only; it does
//! allocate (a reference per lane for each packet, a copy of each stored Config record's values, a terminal record per
//! lane), so its latency includes the allocator's. It drops a packet it evicts from a consumer's queue, or misses past
//! the consumer's cutoff, only after releasing that queue, and a consumer takes its queue, and the lane's bell, only until its deadline (waiting on the bell takes back no lock another receive can hold). A watchdog publishes an uncertain suffix as the terminal
//! record of every lane still without one when capture stops beating for [`Config::dead`] (a supervised session: past
//! [`Builder::give_up_after`], a shorter stall only counted); the first record published is the lane's, and neither
//! publisher waits on the other. The lanes added while running sit in a table fixed at start, each entry under its own
//! lock, held only to move a reference, so neither health, the watchdog nor a timed finish waits on an allocation.
//!
//! API notes: [`Delivery::bytes`] and [`Export::bytes`] return
//! `&[u8]` (a lock guard before); [`Health`] gained `restarts`, `bytes_missing`, `overlaps` and `stalls`
//! (a struct literal or an exhaustive pattern must name them); `seam::At` gained variants. `Item::Skipped`
//! distinguishes positions covered by cumulative progress from actual lost records; exhaustive matches must handle it.
//!
//! Memory (I6). Owned storage is a fixed set of slots, none larger than [`Config::max_bytes`]. A lane holds one
//! retention credit per slot it references, queued, exported or as the source of the configuration values in effect,
//! until its last reference is dropped; all credits plus the protected capture reserve fit the slots
//! ([`Builder::subscribe`] refuses more), so capture always finds a free slot. Outside the slots, each Config record
//! referenced this way also keeps its copied values, at most [`Config::max_bytes`]: at most the lanes' control credits
//! plus one (capture's own) such copies at once. Required and recorder lanes end with [`Reason::ControlOverflow`]
//! when they cannot retain a control record or source-loss declaration. A lossy viewer instead omits it with a
//! counted lane range and keeps running. Missing a configuration barrier clears its cached values. A viewer that
//! omits a source-loss declaration includes those positions in its lane omissions; [`Health::source_lost`] retains
//! the independent source total, so the two counts can overlap and must not be added.
//!
//! There is no consumer backpressure: capture never waits for a viewer to catch up. [`Policy::DropOldest`] and
//! [`Policy::DropNewest`] keep viewers open with counted omissions; [`Policy::Required`] makes data exhaustion an
//! explicit fail-or-miss choice. A lossless recorder uses `Required { fail: true }` with a sufficient budget. A source
//! that may wait (a recording) can read [`Subscription::room`] and hold its next unit while the lane is short of room.
//!
//! Order (I5). A lane's consumer accounts for every owned seq in order up to the source's last: delivered, lost,
//! covered by later cumulative progress ([`Item::Skipped`]), or inside a terminal uncertain suffix, also when the lane
//! ended on its own. End normally concludes it; a subsequent source failure explicitly supplies uncertainty. A
//! dropped subscription receives nothing. [`Batcher`] cuts batches at every transition. Liveness (I2): beats prove
//! liveness only; completion comes from the source's End record, and health keeps source, stored and per-lane delivered
//! completion apart.
//!
//! A lane has one subscription for its life. A viewer that reconnects subscribes again on the running session
//! ([`Session::subscribe`]), out of slots set aside for it ([`Builder::spare`]); the seqs before it joined are its
//! own loss, delivered first as one `Lost { first: 1, last: N, by: LostBy::Lane }` range, where N is the last
//! admitted seq when capture adopts the new lane. This explicitly describes the viewer's incomplete history.
//! A supervised session ([`Builder::supervise`]) restarts a source that failed, went silent or ended
//! uncertain, with bounded backoff, except a naturally exhausted finite source ([`Backend::finished`]) is terminal
//! even when its End is uncertain: each boot is admitted on its own, the lanes stay open, and the gap between two
//! boots is one source loss. Configuration comes from the caller, never from the environment.

mod batch;
mod record;
#[cfg(feature = "seam")]
pub mod seam;
#[cfg(not(feature = "seam"))]
mod seam;

pub use batch::{Batch, Batched, Batcher, Limits, PacketEvidence};
pub use record::PacketRecorder;
/// Compatibility name for the session's packet recording interface.
#[deprecated(since = "1.0.0", note = "use PacketRecorder; the archive writer is unievent_record::ArchiveRecorder")]
pub use record::PacketRecorder as Recorder;

use std::collections::VecDeque;
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicU8, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex, MutexGuard, Once, OnceLock, PoisonError, TryLockError};
use std::thread;
#[cfg(feature = "seam")]
use crate::seam::{ObservedJoin as JoinHandle, ObservedFailure as FailureRecord};
#[cfg(not(feature = "seam"))]
use std::thread::JoinHandle;
#[cfg(not(feature = "seam"))]
type FailureRecord = std::sync::OnceLock<String>;
use std::time::{Duration, Instant};
#[cfg(feature = "seam")]
use crate::seam::ObservedMutex as QueueMutex;
#[cfg(not(feature = "seam"))]
use std::sync::Mutex as QueueMutex;
use unievent_backend::{Backend, Poll};
use unievent_contract::{Admission, BackendContract, ByteWitness, ConfigOutcome, Packet, Progress, Record, Verdict, WireError};
use unievent_core::{BootId, Certainty, ClockEpochId, ConfigRef};

/// The copy of an admitted packet out of the backend's lease into a slot of owned storage.
pub const ADMIT_COPY: &str = "admission: lease -> owned slot";
/// The copy of decoded events and packet counter readings from owned slots into a [`Batch`]'s owned output.
pub const BATCH_COPY: &str = "batch: owned slot -> EventBatch columns";
/// The copy of a Config record's effective values into the values shared by the deliveries after it.
pub const CONFIG_COPY: &str = "configuration: effective values -> shared";
/// The bounded packet copy made by `unievent_record::SessionRecorder` before handing bytes to its archive worker.
pub const RECORDER_COPY: &str = "recorder: wire -> archive worker";
/// Every copy point of the session and its archive adapter (I11). Exports share the slot and copy nothing.
pub const COPY_POINTS: [&str; 4] = [ADMIT_COPY, BATCH_COPY, CONFIG_COPY, RECORDER_COPY];

/// Budgets and timeouts of one session.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Slots of owned storage.
    pub slots: usize,
    /// Bytes reserved in each slot up front.
    pub slot_bytes: usize,
    /// Largest packet stored, in wire bytes; a slot never grows past it. A larger packet (or one past the source's
    /// declared `max_packet`) is counted in [`Health::oversize`] and lost to every lane.
    pub max_bytes: usize,
    /// Slots no lane can take: the capture thread's protected reserve (at least 1, the packet it is admitting).
    pub reserve: usize,
    /// Longest wait of one poll.
    pub poll: Duration,
    /// A capture beat older than this reads not live.
    pub stall: Duration,
    /// A capture silent this long is given up: the watchdog ends the session as uncertain. In a supervised session
    /// it is only counted ([`Health::stalls`]), and the session given up past [`Builder::give_up_after`].
    pub dead: Duration,
    /// How long a stopping source may take to publish its End record.
    pub drain: Duration,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            slots: 1024,
            slot_bytes: 4096,
            // 64 KiB, the GenX320 backend's packet: at most 64 MiB of slots, against 1 GiB at 1 MiB a slot
            max_bytes: 1 << 16,
            reserve: 8,
            poll: Duration::from_millis(5),
            stall: Duration::from_millis(500),
            dead: Duration::from_secs(2),
            drain: Duration::from_secs(1),
        }
    }
}

/// How a supervised session restarts its source ([`Builder::supervise`]): after the source failed, sent
/// nothing for `silent`, or ended uncertain (not after a complete End, natural finite exhaustion, or a stop). Each restart waits
/// first, `backoff` at the start and twice as long after each restart that brought no packet, up to `max_backoff`;
/// `attempts` restarts in a row with no packet admitted give up, and the session ends with the last reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Supervise {
    pub attempts: u32,
    pub backoff: Duration,
    pub max_backoff: Duration,
    /// A source that sends nothing for this long is restarted.
    pub silent: Option<Duration>,
}

impl Default for Supervise {
    /// Unattended: never gives up, waits 100 ms to 5 s between restarts, and restarts a source silent for 10 s.
    fn default() -> Self {
        Supervise { attempts: u32::MAX, backoff: Duration::from_millis(100), max_backoff: Duration::from_secs(5), silent: Some(Duration::from_secs(10)) }
    }
}

/// What a lane does with a data packet when its credits are spent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// Evict the oldest queued data packet it can reach (not one exported), else miss the new one.
    DropOldest,
    /// Miss the new packet.
    DropNewest,
    /// Require control history: both settings end if required controls exceed the bound. `fail` governs data only:
    /// true ends the lane on data exhaustion; false misses new data with declared gaps, as DropNewest does for data.
    /// This does not guarantee lossless data delivery. Use DropNewest for a viewer that may also miss controls.
    Required { fail: bool },
}

/// One lane's budget.
#[derive(Clone, Copy, Debug)]
pub struct Lane {
    /// Data packets it may reference at once, queued or exported.
    pub credits: usize,
    /// Control records it may reference at once, plus source losses queued; at least 2. The Config record whose values
    /// are in effect keeps one credit, so `control - 1` remain for control records and source losses on their way to
    /// the consumer or kept by it. Its slots count against the reserve.
    pub control: usize,
    pub policy: Policy,
}

/// Why a lane received no more.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reason {
    /// The source published End.
    SourceEnded,
    /// The source failed or stopped answering; the tail is uncertain.
    SourceFailed(String),
    /// The session was stopped and the source did not end within the drain time.
    Stopped,
    ControlOverflow,
    /// A `Required { fail: true }` lane ran out of credit.
    Full,
    /// The branch consuming the lane failed (a recorder's write error).
    BranchFailed(String),
    /// The capture thread panicked; the tail is uncertain.
    CapturePanicked(String),
    /// The capture thread stopped beating for [`Config::dead`]; the tail is uncertain.
    CaptureSilent,
    /// The subscription was dropped; what it still queued was released.
    Dropped,
}

/// Who missed a packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LostBy {
    /// Admission saw the seqs missing: lost before the session, the same for every lane.
    Source,
    /// This lane missed them (its policy, or its end).
    Lane,
}

/// What a lane receives, in sequence order.
#[derive(Debug)]
pub enum Item {
    Packet(Delivery),
    Lost { first: u64, last: u64, by: LostBy },
    /// Positions omitted by a viewer, including progress covered by a later cumulative record. `lost` counts only
    /// records whose information was missed; the remaining positions were superseded progress, not losses.
    Skipped { first: u64, last: u64, lost: u64 },
    /// The seqs after `after`, the last seq received, are not accounted: capture stopped answering before handing
    /// them over, or the lane ended. Nothing past `after` is delivered; `Ended` follows.
    Uncertain { after: u64 },
    /// Nothing follows.
    Ended(Reason),
}

/// The terminal verdict on the stream (I2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tail {
    Running,
    /// The End record said complete, and nothing before it was lost. `last` is its `last_committed_seq`
    /// in session numbering, excluding End itself and bare liveness heartbeats.
    Complete { last: u64 },
    /// Anything after `last_committed` may be lost.
    Uncertain { last_committed: u64 },
}

/// One slot of owned storage: an admitted packet's wire bytes. Capture writes a slot only through the one reference
/// that exists then (its own, [`Arc::get_mut`]); every other holder only reads, and the CRC trailer, which no reader
/// sees before it is written, is written once, when a holder first asks for the wire bytes ([`Slot::wire`]). So a
/// packet that never crosses a link is never checksummed, and one that does is checksummed once.
struct Slot {
    at: *mut u8,
    cap: usize,
    mapped: bool,
    len: usize,
    held: usize,
    largest: usize,
    sealed: Once,
    crcs: Arc<AtomicU64>,
    memory: Arc<SlotMemory>,
}

// SAFETY: the bytes behind `at` are written only through `&mut Slot` (capture, holding the one reference) or, for
// the 4 trailer bytes, once inside `sealed`, and no reference to those 4 bytes exists before `sealed` completed; every
// other access reads.
unsafe impl Send for Slot {}
unsafe impl Sync for Slot {}

#[derive(Debug, Default)]
pub struct SlotMemory {
    written_high_water: AtomicU64,
    resident_estimate: AtomicU64,
    returns: AtomicU64,
    return_failures: AtomicU64,
    map_failures: AtomicU64,
    largest_packet: AtomicU64,
    recent_largest_packet: AtomicU64,
}

impl SlotMemory {
    pub fn written_high_water_bytes(&self) -> u64 {
        self.written_high_water.load(SeqCst)
    }

    pub fn resident_estimate_bytes(&self) -> u64 {
        self.resident_estimate.load(SeqCst)
    }

    pub fn returns(&self) -> u64 {
        self.returns.load(SeqCst)
    }

    pub fn return_failures(&self) -> u64 {
        self.return_failures.load(SeqCst)
    }

    pub fn map_failures(&self) -> u64 {
        self.map_failures.load(SeqCst)
    }

    pub fn largest_packet_bytes(&self) -> u64 {
        self.largest_packet.load(SeqCst)
    }

    pub fn take_recent_largest_packet_bytes(&self) -> u64 {
        self.recent_largest_packet.swap(0, SeqCst)
    }
}

#[cfg(all(target_os = "linux", not(miri)))]
mod pages {
    use std::sync::OnceLock;

    const NAME: &std::ffi::CStr = c"event-vision-sdk-session-slots";
    const PR_SET_VMA: libc::c_int = 0x5356_4d41;
    const PR_SET_VMA_ANON_NAME: libc::c_ulong = 0;

    pub fn size() -> usize {
        static PAGE: OnceLock<usize> = OnceLock::new();
        *PAGE.get_or_init(|| match unsafe { libc::sysconf(libc::_SC_PAGESIZE) } {
            n if n > 0 => n as usize,
            _ => 4096,
        })
    }

    fn mapping(at: *mut u8, len: usize, fixed: bool) -> Option<*mut u8> {
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | if fixed { libc::MAP_FIXED } else { 0 };
        let got = unsafe { libc::mmap(at.cast(), len, libc::PROT_READ | libc::PROT_WRITE, flags, -1, 0) };
        if got == libc::MAP_FAILED || (fixed && got.cast() != at) {
            return None;
        }
        unsafe {
            libc::madvise(got, len, libc::MADV_NOHUGEPAGE);
            libc::prctl(PR_SET_VMA, PR_SET_VMA_ANON_NAME, got as libc::c_ulong, len as libc::c_ulong, NAME.as_ptr() as libc::c_ulong);
        }
        Some(got.cast())
    }

    #[cfg(test)]
    thread_local! { pub static FAIL_MAP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

    pub fn map(len: usize) -> Option<*mut u8> {
        #[cfg(test)]
        if FAIL_MAP.with(|f| f.get()) {
            return None;
        }
        mapping(std::ptr::null_mut(), len, false)
    }

    pub fn renew(at: *mut u8, len: usize) -> bool {
        mapping(at, len, true).is_some()
    }

    pub fn unmap(at: *mut u8, len: usize) {
        unsafe { libc::munmap(at.cast(), len) };
    }
}

#[cfg(not(all(target_os = "linux", not(miri))))]
mod pages {
    pub fn size() -> usize {
        4096
    }

    pub fn map(_: usize) -> Option<*mut u8> {
        None
    }

    pub fn renew(_: *mut u8, _: usize) -> bool {
        false
    }

    pub fn unmap(_: *mut u8, _: usize) {}
}

impl Slot {
    fn new(max: usize, crcs: Arc<AtomicU64>, memory: Arc<SlotMemory>) -> Self {
        let cap = max.max(1).div_ceil(pages::size()) * pages::size();
        let (at, mapped) = match pages::map(cap) {
            Some(at) => (at, true),
            None => {
                if cfg!(all(target_os = "linux", not(miri))) {
                    memory.map_failures.fetch_add(1, SeqCst);
                }
                let layout = std::alloc::Layout::from_size_align(cap, 64).expect("slot layout");
                let at = unsafe { std::alloc::alloc_zeroed(layout) };
                if at.is_null() {
                    std::alloc::handle_alloc_error(layout);
                }
                memory.resident_estimate.fetch_add(cap as u64, SeqCst);
                (at, false)
            }
        };
        let held = if mapped { 0 } else { cap };
        Slot { at, cap, mapped, len: 0, held, largest: 0, sealed: Once::new(), crcs, memory }
    }

    fn write(&mut self, n: usize, fill: impl FnOnce(&mut [u8]) -> bool) -> bool {
        if n > self.cap {
            return false;
        }
        let page = pages::size();
        let need = n.div_ceil(page).max(1) * page;
        if self.mapped && self.held > 2 * need {
            if pages::renew(unsafe { self.at.add(need) }, self.held - need) {
                self.memory.resident_estimate.fetch_sub((self.held - need) as u64, SeqCst);
                self.memory.returns.fetch_add(1, SeqCst);
                self.held = need;
            } else {
                self.memory.return_failures.fetch_add(1, SeqCst);
            }
        }
        if need > self.held {
            self.memory.resident_estimate.fetch_add((need - self.held) as u64, SeqCst);
            self.held = need;
        }
        if n > self.largest {
            self.memory.written_high_water.fetch_add((n - self.largest) as u64, SeqCst);
            self.largest = n;
        }
        self.memory.largest_packet.fetch_max(n as u64, SeqCst);
        self.memory.recent_largest_packet.fetch_max(n as u64, SeqCst);
        (self.len, self.sealed) = (0, Once::new());
        let ok = fill(unsafe { std::slice::from_raw_parts_mut(self.at, n) });
        self.len = if ok { n } else { 0 };
        ok
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.memory.resident_estimate.fetch_sub(self.held as u64, SeqCst);
        if self.mapped {
            pages::unmap(self.at, self.cap);
        } else {
            unsafe { std::alloc::dealloc(self.at, std::alloc::Layout::from_size_align(self.cap, 64).expect("slot layout")) };
        }
    }
}

impl Slot {

    /// The packet without its CRC trailer.
    fn unsealed(&self) -> &[u8] {
        // SAFETY: `len` bytes from `at` are initialized and stay unchanged while `&self` lives (see the type); the
        // trailer is left out, so this never overlaps the one write `sealed` makes.
        unsafe { std::slice::from_raw_parts(self.at, self.len.saturating_sub(4)) }
    }

    /// The packet as decoded from its own bytes: no CRC, no rule checked again (capture admitted it).
    fn packet(&self) -> Packet<'_> {
        Packet::decode_unsealed(self.unsealed()).expect("the session encoded this packet")
    }

    /// The wire bytes, CRC trailer included: the trailer is computed and written the first time they are asked for.
    fn wire(&self) -> &[u8] {
        let n = self.len;
        self.sealed.call_once(|| {
            if let Ok(crc) = Packet::sealing_crc(self.unsealed()) {
                self.crcs.fetch_add(1, SeqCst);
                // SAFETY: inside `sealed`, the only writer of these 4 bytes; no reference to them exists yet (every
                // reader reads `unsealed`, or waits for `sealed` first), and `n >= 4` since the CRC was computed.
                unsafe { std::ptr::copy_nonoverlapping(crc.to_le_bytes().as_ptr(), self.at.add(n - 4), 4) };
            }
        });
        // SAFETY: `sealed` completed, so the trailer is written and nothing writes these bytes again while `&self`
        // lives.
        unsafe { std::slice::from_raw_parts(self.at, n) }
    }
}

/// Longest sleep before a receive looks again, at a lock another thread holds or when another receive is the one
/// waiting for the bell, and before closing looks again at a queue its consumer holds; never past the deadline.
const LOOK_AGAIN: Duration = Duration::from_micros(100);

/// `m`, waiting for it at most until `deadline`: a holder stalled past it costs a timeout, not a hang.
fn lock_until<'a, T>(m: &'a Mutex<T>, deadline: Instant, clock: &seam::Clock) -> Option<MutexGuard<'a, T>> {
    for tries in 0u32.. {
        match m.try_lock() {
            Ok(g) => return Some(g),
            Err(TryLockError::Poisoned(e)) => return Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => {}
        }
        seam::at(seam::At::LockRetry);
        let now = clock.now();
        if now >= deadline {
            break;
        }
        if tries < 64 {
            thread::yield_now();
        } else {
            thread::sleep((deadline - now).min(LOOK_AGAIN));
        }
    }
    None
}

/// A lane's credits in use. Held apart from its queue, so a queued reference never keeps the queue alive.
#[derive(Default)]
struct Credits {
    data: AtomicUsize,
    control: AtomicUsize,
    /// A lane added while running: the spare slots it took, given back once nothing references its credits.
    refund: Option<(Arc<AtomicUsize>, usize)>,
}

/// A lane's data credits, readable from any thread ([`Subscription::room`]). It keeps no credit alive.
#[derive(Clone)]
pub struct Room(std::sync::Weak<Credits>, usize);

impl Room {
    /// Data credits in use: data packets the lane references, queued or exported (0 once the lane is gone).
    pub fn held(&self) -> usize {
        self.0.upgrade().map_or(0, |c| c.data.load(SeqCst))
    }

    /// The lane's data budget.
    pub fn credits(&self) -> usize {
        self.1
    }
}

impl Drop for Credits {
    fn drop(&mut self) {
        if let Some((used, n)) = &self.refund {
            used.fetch_sub(*n, SeqCst);
        }
    }
}

/// One lane's reference to a slot; it holds one credit, of data or of control, until dropped.
struct Held {
    slot: Option<Arc<Slot>>,
    credits: Arc<Credits>,
    control: bool,
}

impl Held {
    fn slot(&self) -> &Slot {
        self.slot.as_deref().expect("a slot is held until drop")
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        // The slot goes first: capture reuses a slot no lane references, and counts on the credit for it.
        drop(self.slot.take());
        seam::at(seam::At::CreditReturn);
        if self.control { &self.credits.control } else { &self.credits.data }.fetch_sub(1, SeqCst);
    }
}

/// The configuration values in effect (I5), shared by a lane's deliveries. Each clone keeps the lane's reference to
/// the Config record the values came from, and with it that record's control credit and slot, so values a consumer
/// keeps stay within the lane's bound.
#[derive(Clone)]
pub struct Values(Arc<Snap>);

struct Snap {
    bytes: Arc<[u8]>,
    _charge: Arc<Held>,
}

impl Deref for Values {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0.bytes
    }
}

impl fmt::Debug for Values {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Values").field(&self.0.bytes.len()).finish()
    }
}

/// A packet delivered to a lane: its header facts, the effective configuration it was acquired under (I5), and its
/// owned bytes in wire form, lent without a copy, a lock or a check: capture admitted it, and nothing writes them
/// while any reference lives.
pub struct Delivery {
    /// Position in the session's stream: the packet's own seq in the session's first boot; after a restart of the
    /// source ([`Builder::supervise`]) the boots follow on, one seq apart (that seq is the restart's source loss),
    /// and [`Delivery::packet`] still carries the packet's own.
    pub seq: u64,
    /// The source boot the packet came from.
    pub boot: BootId,
    /// This boot's declaration, shared by its owned deliveries.
    source: Arc<BackendContract<'static>>,
    /// A control record (Config, Clock, Progress, End): a barrier.
    pub control: bool,
    pub config: ConfigRef,
    pub clock_epoch: ClockEpochId,
    /// The canonical values in effect, `None` when unconfirmed, not known, or not available (their Config record was
    /// not stored, or the lane holds no reference to it). On a Config record: those it leaves.
    pub values: Option<Values>,
    /// Host arrival at the capture thread.
    pub arrived: Instant,
    end: bool,
    /// A progress record a later one of its kind supersedes (a lossy lane keeps only the newest it has not taken).
    progress: Pk,
    /// What admission saw missing just before this packet: source bytes, and seqs.
    before: Before,
    /// The slot, held with one credit of the lane's; on [`Delivery::export`], or as the source of configuration
    /// values, the reference and its credit move to `shared`, so a delivery never exported allocates nothing.
    slot: Option<Arc<Slot>>,
    credits: Arc<Credits>,
    shared: OnceLock<Arc<Held>>,
}

impl fmt::Debug for Delivery {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Delivery").field("seq", &self.seq).field("control", &self.control).field("config", &self.config).finish()
    }
}

impl Delivery {
    fn slot_ref(&self) -> &Slot {
        self.slot.as_deref().expect("a slot is held until drop")
    }

    /// The packet, read from its owned bytes in place: no copy, no CRC, no rule checked again.
    pub fn packet(&self) -> Packet<'_> {
        self.slot_ref().packet()
    }

    /// Runs `f` on the packet ([`Delivery::packet`]).
    pub fn with<R>(&self, f: impl FnOnce(Packet<'_>) -> R) -> R {
        f(self.packet())
    }

    /// The packet's wire bytes (CONTRACT.md), CRC trailer included: the CRC is computed once, by the first holder of
    /// any lane that asks.
    pub fn wire(&self) -> &[u8] {
        self.slot_ref().wire()
    }

    /// The packet's wire bytes ([`Delivery::wire`]).
    pub fn bytes(&self) -> &[u8] {
        self.wire()
    }

    /// Source bytes admission found between the extents admitted before this packet and its own: missing
    /// from every admitted packet, or counted twice. A decoder of the raw bytes reads a discontinuity before this
    /// packet's ([`Batcher`] does).
    pub fn bytes_witness(&self) -> Option<ByteWitness> {
        self.before.bytes
    }

    /// The seqs admission saw missing just before this packet (session seqs), the same loss the byte witness may
    /// count in bytes; the lane received them as a source loss before this delivery.
    pub fn lost_before(&self) -> Option<(u64, u64)> {
        self.before.seqs
    }

    /// The reference and its credit, shared from now on (an export or the configuration values).
    fn share(&self) -> Arc<Held> {
        let held = self.shared.get_or_init(|| Arc::new(Held { slot: self.slot.clone(), credits: Arc::clone(&self.credits), control: self.control }));
        Arc::clone(held)
    }

    /// A reference that outlives the delivery; the lane's credit lasts until the last one is dropped.
    pub fn export(&self) -> Export {
        Export(self.share())
    }

    /// Exported or holding configuration values: a reference besides this one keeps the slot.
    fn shared_out(&self) -> bool {
        self.shared.get().is_some_and(|h| Arc::strong_count(h) > 1)
    }
}

impl Drop for Delivery {
    fn drop(&mut self) {
        // The slot goes before the credit, as `Held` drops it: shared, the last reference returns both.
        match self.shared.take() {
            Some(held) => {
                drop(self.slot.take());
                drop(held);
            }
            None => drop(Held { slot: self.slot.take(), credits: Arc::clone(&self.credits), control: self.control }),
        }
    }
}

/// An exported reference to a packet's owned bytes (for Arrow, DLPack, a plug-in view). Its slot is never reused
/// while it lives, whatever the backend or the session do with their own buffers.
pub struct Export(Arc<Held>);

impl Export {
    /// The packet's wire bytes ([`Delivery::wire`]).
    pub fn bytes(&self) -> &[u8] {
        self.0.slot().wire()
    }

    /// The packet ([`Delivery::packet`]).
    pub fn packet(&self) -> Packet<'_> {
        self.0.slot().packet()
    }
}

/// How the session ended: capture's own verdict, or the watchdog's when capture fell silent. Each is set by its one
/// writer only, so setting never waits.
#[derive(Default)]
struct Ends {
    capture: OnceLock<Reason>,
    watchdog: OnceLock<Reason>,
}

impl Ends {
    fn get(&self) -> Option<&Reason> {
        self.capture.get().or(self.watchdog.get())
    }
}

#[derive(Default)]
struct Queue {
    items: VecDeque<Item>,
    /// The consumer received `Ended`.
    done: bool,
    /// The consumer started on the terminal record: nothing more is handed to the queue.
    ending: bool,
    /// The last seq the consumer received, the cutoff of an uncertain suffix.
    last: u64,
    /// Marks of the terminal record the consumer received.
    next: usize,
}

/// A seq range a terminal record accounts for: lost by the lane or the source, or every seq after the last one the
/// consumer received, uncertain.
#[derive(Clone, Copy, Debug)]
enum Mark {
    Lost(u64, u64, LostBy),
    Skipped(u64, u64, u64),
    Suffix,
}

/// A lane's terminal record, published once outside its queue's lock, by capture or (capture silent) the watchdog:
/// what capture did not hand over, then the end. The consumer reads it after its queue, before `Ended`, and from then
/// on takes nothing more into the queue. It holds at most one mark per pending item, and a suffix.
struct Terminal {
    marks: Vec<Mark>,
    reason: Reason,
}

/// What capture holds for one lane: the items not yet handed over, and the lane's reference to the configuration
/// values in effect.
#[derive(Default)]
struct Pend {
    items: VecDeque<Item>,
    pin: Option<Values>,
    /// A source loss past the control bound waits here because the consumer held its queue when it came, so capture
    /// could not see whether it joins the queue's last loss: it is judged once handed over. One at most.
    deferred: bool,
}

impl Deref for Pend {
    type Target = VecDeque<Item>;
    fn deref(&self) -> &VecDeque<Item> {
        &self.items
    }
}

impl DerefMut for Pend {
    fn deref_mut(&mut self) -> &mut VecDeque<Item> {
        &mut self.items
    }
}

struct LaneState {
    clock: seam::Clock,
    name: String,
    cfg: Lane,
    credits: Arc<Credits>,
    q: QueueMutex<Queue>,
    /// Rung at every hand-over and state change. One receive at a time waits for it (`waiting`): it names its thread
    /// in `bell`, looks at `rung`, then parks, and a ring after the name is written unparks it, so no ring between
    /// the look and the park is lost. `bell` is taken by that receive and, without waiting, by a ring; any other
    /// receive looks again after a sleep that doubles, up to `tick`. Parking takes no lock back, so a stalled
    /// receive can hold up no other.
    bell: Mutex<Option<thread::Thread>>,
    waiting: AtomicBool,
    rung: AtomicU64,
    /// Longest consumer wait before it looks again (a ring it missed costs it at most this).
    tick: Duration,
    /// The lane's own end (overflow, full, branch failed, dropped); set by capture only.
    end: OnceLock<Reason>,
    /// The consumer's branch failed; set by the consumer only.
    failed: OnceLock<String>,
    /// The subscription was dropped.
    abandoned: AtomicBool,
    /// Capture handed over all it ever will.
    closed: AtomicBool,
    /// Source losses queued, counted against the control bound.
    source_queued: AtomicUsize,
    delivered: AtomicU64,
    lost: AtomicU64,
    misses: AtomicU64,
    /// The consumer received the End record, and the last committed seq it received.
    got_end: AtomicBool,
    got_committed: AtomicU64,
    /// The terminal record once published, owned by the lane from then on (see [`LaneState::publish`]).
    term: AtomicPtr<Terminal>,
    /// The source's raw format (`Acquisition::format`), once the session started: a [`Batcher`] decodes it.
    format: OnceLock<&'static str>,
    /// A recorder's lane, and whether its recorder wrote the End record and closed without an error.
    recorder: bool,
    recorded: AtomicBool,
}

/// Items one lane may hold queued and pending at once: each delivery and source loss holds a credit, and loss runs
/// alternate with them. An admitted lane's credits fit the slots.
fn queue_bound(l: &Lane, slots: usize) -> usize {
    2 * l.credits.saturating_add(l.control).min(slots) + 4
}

fn packets(items: &VecDeque<Item>) -> u64 {
    items.iter().filter(|i| matches!(i, Item::Packet(_))).count() as u64
}

/// A lane's omitted positions: actual losses, or losses mixed with covered cumulative progress.
fn lane_run(it: &Item) -> Option<(u64, u64, u64)> {
    match it {
        Item::Lost { first, last, by: LostBy::Lane } => Some((*first, *last, last - first + 1)),
        Item::Skipped { first, last, lost } => Some((*first, *last, *lost)),
        _ => None,
    }
}

fn omitted(first: u64, last: u64, lost: u64) -> Item {
    if lost == last - first + 1 { Item::Lost { first, last, by: LostBy::Lane } }
    else { Item::Skipped { first, last, lost } }
}

/// Accounts `seq` as missed, joining omitted positions immediately before it.
fn miss(items: &mut VecDeque<Item>, seq: u64) {
    match items.back().and_then(lane_run) {
        Some((first, last, lost)) if last + 1 == seq => *items.back_mut().unwrap() = omitted(first, seq, lost + 1),
        _ => items.push_back(Item::Lost { first: seq, last: seq, by: LostBy::Lane }),
    }
}

/// Replaces the oldest data packet not exported by its loss, joined to the runs beside it, without allocating, and
/// returns the packet: whoever holds the queue drops it only after releasing it.
fn evict(items: &mut VecDeque<Item>) -> Option<Item> {
    let i = items.iter().position(|i| matches!(i, Item::Packet(d) if !d.control && !d.shared_out()))?;
    lose_at(items, i, true)
}

/// What kind of progress record a packet is, for [`superseded`]: a later record of the same kind says all an earlier
/// one says (a watermark only rises; counter readings are cumulative).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pk {
    Not,
    Watermark,
    /// A heartbeat with counter readings: the ids read, as bits (ids 1 to 64; a record with any other is `Not`).
    Readings(u64),
}

impl Pk {
    fn of(p: &Packet) -> Self {
        match p.record {
            Record::Progress(Progress::Watermark { .. }) => Pk::Watermark,
            Record::Progress(Progress::Heartbeat) if !p.evidence.is_empty() && p.extensions.is_empty() => {
                let ids = p.evidence.iter().try_fold(0u64, |m, e| (1..=64).contains(&e.counter).then(|| m | 1 << (e.counter - 1)));
                ids.map_or(Pk::Not, Pk::Readings)
            }
            _ => Pk::Not,
        }
    }

    /// Whether a record of this kind says everything `older` said.
    fn covers(self, older: Pk) -> bool {
        match (self, older) {
            (Pk::Watermark, Pk::Watermark) => true,
            (Pk::Readings(new), Pk::Readings(old)) => new & old == old,
            _ => false,
        }
    }
}

/// The newest progress record a lossy lane holds and has not taken that `new` supersedes, with no barrier after it
/// (data packets, omissions and other progress records only): replaced by skipped positions ([`lose_at`]) and returned, to be
/// dropped after the queue is released. A newer watermark promises more than the older one about everything before
/// it, and newer readings are cumulative, so the older record says nothing the consumer will not be told.
fn superseded(items: &mut VecDeque<Item>, new: Pk) -> Option<Item> {
    for i in (0..items.len()).rev() {
        match &items[i] {
            Item::Lost { .. } | Item::Skipped { .. } => {}
            Item::Packet(d) if !d.control => {}
            Item::Packet(d) if d.progress != Pk::Not => {
                if new.covers(d.progress) && !d.shared_out() {
                    return lose_at(items, i, false);
                }
            }
            _ => return None,
        }
    }
    None
}

/// Replaces a queued delivery by omitted positions, retaining actual loss separately from covered progress.
/// Adjacent omission runs merge, so a stalled viewer's metadata stays bounded even when progress alternates with data.
fn lose_at(items: &mut VecDeque<Item>, mut i: usize, lost: bool) -> Option<Item> {
    let Item::Packet(d) = &items[i] else { return None };
    let seq = d.seq;
    let out = std::mem::replace(&mut items[i], omitted(seq, seq, u64::from(lost)));
    if let Some((_, z, n)) = items.get(i + 1).and_then(lane_run).filter(|&(f, _, _)| f == seq + 1) {
        items.remove(i + 1);
        items[i] = omitted(seq, z, u64::from(lost) + n);
    }
    if let Some((a, _, n)) = i.checked_sub(1).and_then(|j| items.get(j)).and_then(lane_run).filter(|&(_, l, _)| l + 1 == seq) {
        let (_, z, here) = lane_run(&items[i]).unwrap();
        items.remove(i);
        i -= 1;
        items[i] = omitted(a, z, n + here);
    }
    Some(out)
}

impl LaneState {
    /// The lane's delivery of `d`: reference counts only, no allocation, unless `d` is the Config record the values
    /// in effect come from.
    fn delivery(&self, pend: &mut Pend, d: &Arrived, slot: &Arc<Slot>) -> Item {
        if d.control { &self.credits.control } else { &self.credits.data }.fetch_add(1, SeqCst);
        let mut it = Delivery {
            seq: d.seq,
            boot: d.boot,
            source: Arc::clone(&d.source),
            control: d.control,
            config: d.config,
            clock_epoch: d.clock_epoch,
            values: None,
            arrived: d.arrived,
            end: d.end,
            progress: d.progress,
            before: d.before,
            slot: Some(Arc::clone(slot)),
            credits: Arc::clone(&self.credits),
            shared: OnceLock::new(),
        };
        let same = |v: &Values, b: &Arc<[u8]>| Arc::ptr_eq(&v.0.bytes, b);
        if d.fresh {
            // This Config record is the values' source: its reference (credit and slot) is what they cost the lane.
            pend.pin = d.kept.clone().map(|bytes| Values(Arc::new(Snap { bytes, _charge: it.share() })));
        } else if !pend.pin.as_ref().is_some_and(|v| d.kept.as_ref().is_some_and(|k| same(v, k))) {
            pend.pin = None;
        }
        it.values = d.values.as_ref().and_then(|b| pend.pin.as_ref().filter(|v| same(v, b))).cloned();
        Item::Packet(it)
    }

    /// The consumer's queue if it is free now; never waits.
    fn try_q(&self) -> Option<MutexGuard<'_, Queue>> {
        match self.q.try_lock() {
            Ok(q) => Some(q),
            Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// The consumer's queue, waiting at most until `deadline`: a holder stalled past it costs a timeout, not a hang.
    fn lock_by(&self, deadline: Instant) -> Option<MutexGuard<'_, Queue>> {
        lock_until(&self.q, deadline, &self.clock)
    }

    /// Wakes the consumer: never waits (a `bell` held is a receive about to look at `rung`, which then sees this).
    fn ring(&self) {
        self.rung.fetch_add(1, SeqCst);
        let named = match self.bell.try_lock() {
            Ok(b) => b.clone(),
            Err(TryLockError::Poisoned(e)) => e.into_inner().clone(),
            Err(TryLockError::WouldBlock) => None,
        };
        if let Some(t) = named {
            self.clock.waking(t.id());
            t.unpark();
        }
    }

    /// Waits for the bell to ring past `rung`: at most `tick` and until `deadline`, which it never passes. One receive
    /// at a time waits: it names its thread in `bell`, looks at `rung`, and parks, so a ring after the name is never
    /// lost; a receive that finds the wait taken looks again after `backoff`, which doubles up to `tick`.
    fn wait(&self, rung: u64, deadline: Instant, backoff: &mut Duration) -> Result<(), RecvError> {
        let left = deadline.saturating_duration_since(self.clock.now());
        if left.is_zero() {
            return Err(RecvError::Timeout);
        }
        if self.waiting.compare_exchange(false, true, SeqCst, SeqCst).is_err() {
            seam::at(seam::At::Rejected);
            seam::at(seam::At::Backoff(*backoff));
            thread::sleep(left.min(self.tick).min(*backoff));
            *backoff = (*backoff * 2).min(self.tick);
            return Ok(());
        }
        /// Gives the wait up when the receive leaves it, after the bell is released (declared first, dropped last).
        struct Waiter<'a>(&'a AtomicBool);
        impl Drop for Waiter<'_> {
            fn drop(&mut self) {
                self.0.store(false, SeqCst);
            }
        }
        let _waiter = Waiter(&self.waiting);
        {
            // Taken by no other receive (`waiting`), and by a ring only for an instant, without waiting.
            seam::at(seam::At::BellAttempt);
            let mut bell = self.bell.lock().unwrap_or_else(PoisonError::into_inner);
            *bell = Some(thread::current());
            seam::at(seam::At::Bell);
        }
        if self.rung.load(SeqCst) == rung {
            let left = deadline.saturating_duration_since(self.clock.now());
            if left.is_zero() {
                return Err(RecvError::Timeout);
            }
            seam::at(seam::At::Park);
            thread::park_timeout(left.min(self.tick));
        }
        // A ring that finds the name gone wakes nobody; one that finds it held, or finds it set, costs a spurious wake.
        if let Ok(mut bell) = self.bell.try_lock() {
            *bell = None;
        }
        Ok(())
    }

    /// Moves what `pend` holds to the queue, joining a loss run across the two; true if handed. Once the consumer
    /// started on the terminal record, nothing is handed past the cutoff it drew: false, and the caller misses what
    /// `pend` holds after releasing the queue.
    fn hand(&self, q: &mut Queue, pend: &mut Pend) -> bool {
        if q.ending {
            return false;
        }
        for it in pend.drain(..) {
            if let (Some((first, last, n)), Some((a, z, m))) = (q.items.back().and_then(lane_run), lane_run(&it)) {
                if last + 1 == a {
                    *q.items.back_mut().unwrap() = omitted(first, z, n + m);
                    continue;
                }
            }
            match (q.items.back_mut(), it) {
                (Some(Item::Lost { last, by: LostBy::Lane, .. }), Item::Lost { first, last: l, by: LostBy::Lane }) if *last + 1 == first => *last = l,
                (Some(Item::Lost { last, by: LostBy::Source, .. }), Item::Lost { first, last: l, by: LostBy::Source }) if *last + 1 == first => {
                    *last = l;
                    self.source_queued.fetch_sub(1, SeqCst);
                }
                (_, it) => q.items.push_back(it),
            }
        }
        true
    }

    /// Hands what `pend` holds to the consumer if its queue is free now.
    fn flush(&self, pend: &mut Pend) {
        if pend.is_empty() {
            return;
        }
        let Some(mut q) = self.try_q() else {
            self.misses.fetch_add(1, SeqCst);
            return;
        };
        let handed = self.hand(&mut q, pend);
        drop(q);
        if !handed {
            self.lost.fetch_add(packets(pend), SeqCst);
            pend.clear();
        }
        self.reconcile(pend);
        self.ring();
        if handed { seam::at(seam::At::Handoff); }
    }

    /// Judges a deferred source loss once it reached the queue: joined to the queue's last loss, it cost nothing;
    /// otherwise, past the control bound, the lane ends [`Reason::ControlOverflow`].
    fn reconcile(&self, pend: &mut Pend) {
        if pend.deferred && pend.is_empty() {
            pend.deferred = false;
            if self.credits.control.load(SeqCst) + self.source_queued.load(SeqCst) > self.cfg.control {
                self.end_lane(pend, Reason::ControlOverflow);
            }
        }
    }

    /// Ends the lane on capture's side. Its consumer still receives what it queued; the terminal record accounts for
    /// what capture holds as missed, then for everything after as an uncertain suffix.
    fn end_lane(&self, pend: &mut Pend, reason: Reason) {
        let _ = self.end.set(reason.clone());
        pend.pin = None;
        self.mail(pend, reason, true);
    }

    /// Whether the lane takes no more: ended by capture, failed by its branch, or dropped. A dropped lane's queue is
    /// released here, since its consumer is gone.
    fn gone(&self, pend: &mut Pend) -> bool {
        if self.end.get().is_some() {
            return true;
        }
        if let Some(why) = self.failed.get() {
            self.end_lane(pend, Reason::BranchFailed(why.clone()));
            return true;
        }
        if self.abandoned.load(SeqCst) {
            self.end_lane(pend, Reason::Dropped);
            if let Some(mut q) = self.try_q() {
                self.lost.fetch_add(packets(&q.items), SeqCst);
                q.items.clear();
            }
            return true;
        }
        false
    }

    fn dispatch(&self, pend: &mut Pend, d: &Arrived, slot: &Arc<Slot>) {
        if self.gone(pend) {
            self.lost.fetch_add(1, SeqCst);
            return;
        }
        if d.control {
            if d.progress != Pk::Not && self.lossy() {
                self.supersede(pend, d.progress);
            }
            // a deferred source loss may join the queue's last one: it is judged when handed over
            if self.credits.control.load(SeqCst) + self.source_queued.load(SeqCst) - usize::from(pend.deferred) >= self.cfg.control {
                self.lost.fetch_add(1, SeqCst);
                miss(pend, d.seq);
                // Viewers keep capturing with counted omissions; missing a barrier invalidates cached values.
                pend.pin = None;
                if self.lossy() { self.flush(pend); }
                else { self.end_lane(pend, Reason::ControlOverflow); }
                return;
            }
            let it = self.delivery(pend, d, slot);
            pend.push_back(it);
            self.flush(pend);
            return;
        }
        while self.credits.data.load(SeqCst) >= self.cfg.credits {
            if self.cfg.policy == Policy::DropOldest && self.evict_oldest(pend) {
                continue;
            }
            if self.cfg.policy == (Policy::Required { fail: true }) {
                self.lost.fetch_add(1, SeqCst);
                miss(pend, d.seq);
                self.end_lane(pend, Reason::Full);
            } else {
                self.lost.fetch_add(1, SeqCst);
                miss(pend, d.seq);
                self.flush(pend);
            }
            return;
        }
        let it = self.delivery(pend, d, slot);
        pend.push_back(it);
        self.flush(pend);
    }

    /// A lane that may miss data packets by its policy (and so their watermarks' history).
    fn lossy(&self) -> bool {
        !self.recorder && matches!(self.cfg.policy, Policy::DropOldest | Policy::DropNewest)
    }

    /// Replaces the newest progress record of `new`'s kind the lane holds and has not taken, if nothing but losses
    /// and progress records follows it, by a skip: from what is pending, else from the consumer's queue when it is
    /// free now. Dropped after the queue is released.
    fn supersede(&self, pend: &mut Pend, new: Pk) {
        let mine = pend.iter().any(|i| matches!(i, Item::Packet(d) if new.covers(d.progress) || (d.control && d.progress == Pk::Not)));
        let out = if mine { superseded(pend, new) } else { self.try_q().and_then(|mut q| if q.ending { None } else { superseded(&mut q.items, new) }) };
        // A later cumulative record contains this information: its old wire position is skipped, not lost.
        drop(out);
    }

    /// Evicts from the consumer's queue when it is free now, else from what is pending. The packet is dropped after
    /// the queue is released: its drop returns a credit, and may stall.
    fn evict_oldest(&self, pend: &mut Pend) -> bool {
        let out = self.try_q().and_then(|mut q| evict(&mut q.items)).or_else(|| evict(pend));
        let evicted = out.is_some();
        drop(out);
        if evicted {
            self.lost.fetch_add(1, SeqCst);
        }
        evicted
    }

    /// Every lane misses a packet that could not be stored.
    fn unstored(&self, pend: &mut Pend, seq: u64) {
        self.lost.fetch_add(1, SeqCst);
        if !self.gone(pend) {
            miss(pend, seq);
            self.flush(pend);
        }
    }

    /// Source losses are barriers like control records, and count against the same bound.
    fn source_lost(&self, pend: &mut Pend, first: u64, last: u64) {
        if self.gone(pend) {
            return;
        }
        // A source loss right after one it continues joins it, at no further charge.
        let joins = |items: &mut VecDeque<Item>| match items.back_mut() {
            Some(Item::Lost { last: l, by: LostBy::Source, .. }) if *l + 1 == first => {
                *l = last;
                true
            }
            _ => false,
        };
        if joins(&mut pend.items) {
            self.ring();
            return;
        }
        // Whether capture saw where the loss lands: pending items before it, or the queue's last item. A queue its
        // consumer holds hides whether the loss joins it: the loss waits deferred, judged once handed over.
        let seen = match pend.is_empty() {
            false => true,
            true => match self.try_q() {
                Some(mut q) => {
                    let joined = !q.ending && joins(&mut q.items);
                    drop(q);
                    if joined {
                        self.ring();
                        return;
                    }
                    true
                }
                None => false,
            },
        };
        let over = self.credits.control.load(SeqCst) + self.source_queued.load(SeqCst) >= self.cfg.control;
        if over && self.lossy() {
            // A viewer can omit the loss declaration too. Its aggregate range remains counted; source totals stay
            // in Health::source_lost, independently of what this lane retained. Never allocate one mark per source gap.
            self.lost.fetch_add(last - first + 1, SeqCst);
            match pend.back().and_then(lane_run) {
                Some((a, z, n)) if z + 1 == first => *pend.back_mut().unwrap() = omitted(a, last, n + last - first + 1),
                _ => pend.push_back(Item::Lost { first, last, by: LostBy::Lane }),
            }
            pend.pin = None;
            self.flush(pend);
            return;
        }
        self.source_queued.fetch_add(1, SeqCst);
        pend.push_back(Item::Lost { first, last, by: LostBy::Source });
        if over && (seen || pend.deferred) {
            self.end_lane(pend, Reason::ControlOverflow);
        } else {
            pend.deferred |= over;
            self.flush(pend);
        }
    }

    /// Capture's last hand-over: what is pending, then the terminal record. A busy queue is retried until `until`;
    /// what is then still pending goes to the terminal record as the seqs it omits.
    fn close(&self, s: &Shared, pend: &mut Pend, reason: &Reason, until: Instant) {
        pend.pin = None;
        let suffix = !matches!(reason, Reason::SourceEnded);
        while !self.gone(pend) {
            seam::at(seam::At::Close);
            beat(s);
            if let Some(mut q) = self.try_q() {
                if self.hand(&mut q, pend) {
                    drop(q);
                    self.mail(pend, reason.clone(), suffix);
                }
                break;
            }
            let now = s.clock.now();
            if now >= until {
                self.mail(pend, reason.clone(), suffix);
                break;
            }
            thread::sleep((until - now).min(LOOK_AGAIN));
        }
        self.lost.fetch_add(packets(pend), SeqCst);
        pend.clear();
        self.closed.store(true, SeqCst);
        self.ring();
    }

    /// Publishes the terminal record, unless one is already set (the watchdog's): the seqs `pend` holds, each packet
    /// as a loss of the lane, then (`suffix`) every seq after them as uncertain. `pend` is missed either way.
    fn mail(&self, pend: &mut Pend, reason: Reason, suffix: bool) {
        self.lost.fetch_add(packets(pend), SeqCst);
        if self.term().is_none() {
            let mut marks: Vec<Mark> = Vec::with_capacity(pend.len() + 1);
            for it in pend.drain(..) {
                let (first, last, by) = match it {
                    Item::Packet(d) => (d.seq, d.seq, LostBy::Lane),
                    Item::Lost { first, last, by } => (first, last, by),
                    Item::Skipped { first, last, lost } => {
                        marks.push(Mark::Skipped(first, last, lost));
                        continue;
                    }
                    Item::Uncertain { .. } | Item::Ended(_) => continue,
                };
                match marks.last_mut() {
                    Some(Mark::Lost(_, l, LostBy::Lane)) if by == LostBy::Lane && *l + 1 == first => *l = last,
                    _ => marks.push(Mark::Lost(first, last, by)),
                }
            }
            if suffix {
                marks.push(Mark::Suffix);
            }
            let _ = self.publish(Terminal { marks, reason });
        }
        pend.clear();
        self.ring();
    }

    /// The terminal record, once published.
    fn term(&self) -> Option<&Terminal> {
        // SAFETY: a published record is never changed, and freed only with the lane (`Drop`).
        unsafe { self.term.load(SeqCst).as_ref() }
    }

    /// Publishes a fully prepared terminal record in one atomic exchange, so neither publisher ever waits on the other:
    /// the first wins, and a loser frees its own record. True if this one was published.
    fn publish(&self, t: Terminal) -> bool {
        #[cfg(feature = "seam")]
        #[allow(unused_imports)]
        use crate::seam::ObservedMutex as Mutex;
        let p = Box::into_raw(Box::new(t));
        seam::at(seam::At::Publish);
        if self.term.compare_exchange(ptr::null_mut(), p, SeqCst, SeqCst).is_ok() {
            return true;
        }
        // SAFETY: `p` lost the exchange, so it was never shared.
        drop(unsafe { Box::from_raw(p) });
        false
    }

    /// The watchdog's terminal record for a lane capture left without one: everything after the last seq the consumer
    /// receives is uncertain.
    fn give_up(&self) {
        if self.publish(Terminal { marks: vec![Mark::Suffix], reason: Reason::CaptureSilent }) {
            self.ring();
        }
    }

    /// The lane's own end, from capture's side or its consumer's.
    fn own_end(&self) -> Option<Reason> {
        self.failed.get().map(|w| Reason::BranchFailed(w.clone())).or_else(|| self.end.get().cloned())
    }
}

impl Drop for LaneState {
    fn drop(&mut self) {
        let p = *self.term.get_mut();
        if !p.is_null() {
            // SAFETY: the published record, owned by the lane since its exchange; nothing else frees it.
            drop(unsafe { Box::from_raw(p) });
        }
    }
}

/// Why [`Subscription::recv`] returned no item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RecvError {
    Timeout,
    /// The lane's `Ended` item was already received.
    Closed,
}

/// The consumer end of a lane. Dropping it releases what it still queued.
pub struct Subscription(Arc<LaneState>);

impl Subscription {
    /// The next item, waiting at most `timeout`, also for the queue itself.
    pub fn recv(&self, timeout: Duration) -> Result<Item, RecvError> {
        let l = &self.0;
        let deadline = l.clock.now() + timeout;
        let mut backoff = LOOK_AGAIN;
        loop {
            let Some(mut q) = l.lock_by(deadline) else {
                return Err(RecvError::Timeout);
            };
            seam::at(seam::At::Recv);
            if q.done {
                return Err(RecvError::Closed);
            }
            if let Some(it) = q.items.pop_front() {
                match &it {
                    Item::Packet(d) => {
                        if !d.control { l.delivered.fetch_add(1, SeqCst); }
                        // A supervised source's next boot may follow an uncertain End: only the last End concludes.
                        l.got_end.store(d.end, SeqCst);
                        if !d.end {
                            l.got_committed.store(d.seq, SeqCst);
                        }
                        q.last = d.seq;
                    }
                    Item::Skipped { last, .. } => q.last = *last,
                    Item::Lost { last, by, .. } => {
                        if *by == LostBy::Source {
                            l.source_queued.fetch_sub(1, SeqCst);
                        }
                        q.last = *last;
                    }
                    Item::Uncertain { .. } | Item::Ended(_) => {}
                }
                return Ok(it);
            }
            if let Some(t) = l.term() {
                q.ending = true;
                while let Some(&m) = t.marks.get(q.next) {
                    q.next += 1;
                    match m {
                        Mark::Lost(first, last, by) => {
                            if by == LostBy::Source {
                                l.source_queued.fetch_sub(1, SeqCst);
                            }
                            q.last = last;
                            return Ok(Item::Lost { first, last, by });
                        }
                        Mark::Skipped(first, last, lost) => {
                            q.last = last;
                            return Ok(Item::Skipped { first, last, lost });
                        }
                        // A received End suppresses a watchdog suffix; a later source failure is explicit uncertainty.
                        Mark::Suffix if !l.got_end.load(SeqCst) || matches!(t.reason, Reason::SourceFailed(_)) => return Ok(Item::Uncertain { after: q.last }),
                        Mark::Suffix => {}
                    }
                }
                q.done = true;
                return Ok(Item::Ended(t.reason.clone()));
            }
            let rung = l.rung.load(SeqCst);
            drop(q);
            if l.clock.now() >= deadline {
                return Err(RecvError::Timeout);
            }
            l.wait(rung, deadline, &mut backoff)?;
        }
    }

    pub fn name(&self) -> &str {
        &self.0.name
    }

    /// The source's raw format (`Acquisition::format`, `EVT21` for the GenX320), once the session started.
    pub fn format(&self) -> Option<&'static str> {
        self.0.format.get().copied()
    }

    /// The lane's own end (overflow, full, branch failed, dropped), as health's [`LaneHealth::cause`]. `Ended`
    /// carries the terminal record's reason, the watchdog's when it published first.
    pub fn cause(&self) -> Option<Reason> {
        self.0.own_end()
    }

    /// The lane's data credits, for a source that may wait (a recording): it can hold its next unit while the lane
    /// is short of room, so a slow consumer slows the source instead of losing data. Capture never waits on it.
    pub fn room(&self) -> Room {
        Room(Arc::downgrade(&self.0.credits), self.0.cfg.credits)
    }

    /// The consuming branch failed: capture ends the lane, and the branch writes nothing it still receives.
    pub(crate) fn fail(&self, why: String) {
        let _ = self.0.failed.set(why);
        self.0.ring();
    }
}

impl Drop for Subscription {
    fn drop(&mut self) {
        self.0.abandoned.store(true, SeqCst);
    }
}

/// One lane in health.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct LaneHealth {
    pub name: String,
    /// Data credits in use: data packets it references, queued or exported.
    pub held: usize,
    /// Control credits in use, the Config record whose values are in effect included.
    pub held_control: usize,
    /// Data records received; Config, Clock, Progress and End do not contribute.
    pub delivered: u64,
    /// Records whose information it missed. Superseded cumulative progress does not contribute.
    pub lost: u64,
    /// Its terminal reason, with a branch failure taking precedence even when close failed after Ended was published.
    pub ended: Option<Reason>,
    /// The lane's own end (overflow, full, branch failed, dropped), also when the watchdog's record was published first.
    pub cause: Option<Reason>,
    /// Hand-overs capture found the queue busy for; the items waited in order.
    pub handoff_misses: u64,
    /// Delivered completion: `Complete` only when the consumer received the End record of a stored, complete stream
    /// and the lane missed nothing; for a recorder's lane, only once the recorder wrote every packet and closed.
    pub tail: Tail,
}

/// A recorder branch's counters; its thread is their only writer, and health reads them without a lock.
pub(crate) struct Branch {
    name: String,
    pub(crate) written: AtomicU64,
    pub(crate) unwritten: AtomicU64,
    pub(crate) failed: FailureRecord,
}

impl Branch {
    fn health(&self) -> BranchHealth {
        BranchHealth { name: self.name.clone(), written: self.written.load(SeqCst), unwritten: self.unwritten.load(SeqCst), failed: self.failed.get().cloned() }
    }
}

/// One recorder branch in health.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct BranchHealth {
    pub name: String,
    /// Packets the recorder accepted.
    pub written: u64,
    /// Packets delivered to the branch that the recorder did not accept (the one that failed, and any after).
    pub unwritten: u64,
    pub failed: Option<String>,
}

/// A snapshot of the session (I2: liveness only from beats, completion only from End).
///
/// The struct is `#[non_exhaustive]`: build a value for a test double from [`Health::default`], an empty snapshot of
/// a session that has not started, and assign the fields that matter.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Health {
    /// The capture thread beat within [`Config::stall`].
    pub live: bool,
    pub beats: u64,
    /// Owned records admitted; bare heartbeats prove liveness and are not admitted.
    pub admitted: u64,
    pub refused: u64,
    /// Seqs admission saw missing.
    pub source_lost: u64,
    /// Admitted packets with no free slot (the reserve holds: never) or not encodable. Every lane loses each.
    pub starved: u64,
    /// Admitted packets larger than [`Config::max_bytes`] or the declared `max_packet`. Every lane loses each.
    pub oversize: u64,
    /// Last admitted owned sequence position.
    pub last_seq: u64,
    /// Source completion: the End record as admitted.
    pub tail: Tail,
    /// Stored completion: `Complete` only when End was stored and every packet before it was admitted and stored.
    pub stored: Tail,
    pub lanes: Vec<LaneHealth>,
    pub branches: Vec<BranchHealth>,
    /// CRC trailers computed ([`Session::crcs`]).
    pub crcs: u64,
    /// Restarts of the source ([`Builder::supervise`]).
    pub restarts: u64,
    /// Source bytes admission found in no admitted packet (consecutive extents apart; also where a seq gap
    /// witnesses the same loss in packets, never added to it), and extents that overlapped an earlier one. Either
    /// keeps completion uncertain. Lanes are not told of a byte gap that no seq gap shows.
    pub bytes_missing: u64,
    pub overlaps: u64,
    /// Times capture stayed silent past [`Config::dead`] and came back, in a supervised session.
    pub stalls: u64,
}

impl Default for Health {
    fn default() -> Self {
        Health {
            live: false,
            beats: 0,
            admitted: 0,
            refused: 0,
            source_lost: 0,
            starved: 0,
            oversize: 0,
            last_seq: 0,
            tail: Tail::Running,
            stored: Tail::Running,
            lanes: Vec::new(),
            branches: Vec::new(),
            crcs: 0,
            restarts: 0,
            bytes_missing: 0,
            overlaps: 0,
            stalls: 0,
        }
    }
}

/// Counts per copy point of [`COPY_POINTS`].
#[derive(Debug, Default)]
pub struct Copies([AtomicU64; 4]);

impl Copies {
    pub(crate) fn add(&self, point: &str) {
        if let Some(i) = COPY_POINTS.iter().position(|p| *p == point) {
            self.0[i].fetch_add(1, SeqCst);
        }
    }

    /// Records one actual packet buffer copy by the archive adapter, including a copy followed by a write failure.
    pub fn recorder_packet_copy(&self) { self.add(RECORDER_COPY); }

    /// Each point with the copies made there.
    pub fn counts(&self) -> [(&'static str, u64); 4] {
        std::array::from_fn(|i| (COPY_POINTS[i], self.0[i].load(SeqCst)))
    }
}

const END_SET: u8 = 1;
const END_COMPLETE: u8 = 2;
const END_AFTER_LOSS: u8 = 4;
const END_STORED: u8 = 8;

/// Capture's counters; it is their only writer.
#[derive(Default)]
struct Stats {
    admitted: AtomicU64,
    refused: AtomicU64,
    source_lost: AtomicU64,
    starved: AtomicU64,
    oversize: AtomicU64,
    last_seq: AtomicU64,
    /// Last seq of a packet that is not a bare heartbeat or End (I2), as admitted and as stored.
    committed: AtomicU64,
    stored_committed: AtomicU64,
    /// The End record's committed seq and its `END_*` flags (cleared at a restart).
    end_seq: AtomicU64,
    end: AtomicU8,
    restarts: AtomicU64,
    bytes_missing: AtomicU64,
    overlaps: AtomicU64,
}

/// One lane added while running, and whether capture took it.
struct Entry {
    lane: Arc<LaneState>,
    adopted: bool,
}

/// The lanes added while running ([`Session::subscribe`]): a table fixed when the session starts, one entry
/// per lane the spare slots can hold (each takes at least 3), each entry under its own lock, held only to move or copy
/// a reference: nothing allocates, frees or calls out while one is held. So health, the watchdog and capture never
/// wait on an allocation, or on each other beyond that.
struct Extra {
    table: Box<[Mutex<Option<Entry>>]>,
    /// Capture closed its lanes, or the watchdog gave up: a lane added from then on ends at once, for `reason` (set
    /// before `sealed`).
    sealed: AtomicBool,
    reason: OnceLock<Reason>,
}

impl Extra {
    fn new(spare: usize) -> Self {
        Extra { table: (0..spare / 3).map(|_| Mutex::new(None)).collect(), sealed: AtomicBool::new(false), reason: OnceLock::new() }
    }

    fn entry(m: &Mutex<Option<Entry>>, deadline: Option<Instant>) -> Option<MutexGuard<'_, Option<Entry>>> {
        match deadline {
            Some(d) => lock_until(m, d, &seam::Clock::default()),
            None => Some(m.lock().unwrap_or_else(PoisonError::into_inner)),
        }
    }

    /// The entry's lock, now or never when `wait` is false.
    fn entry_now(m: &Mutex<Option<Entry>>, wait: bool) -> Option<MutexGuard<'_, Option<Entry>>> {
        if wait {
            return Self::entry(m, None);
        }
        match m.try_lock() {
            Ok(g) => Some(g),
            Err(TryLockError::Poisoned(p)) => Some(p.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// Puts `l` in a free entry; false if none (the spare slots it took prove one is free).
    fn insert(&self, l: &Arc<LaneState>) -> bool {
        for m in self.table.iter() {
            let mut e = Self::entry(m, None).expect("no deadline");
            if e.is_none() {
                seam::at(seam::At::RegistryLocked(true));
                *e = Some(Entry { lane: Arc::clone(l), adopted: false });
                seam::at(seam::At::RegistryLocked(false));
                return true;
            }
        }
        false
    }

    /// Every lane in the table, `f` called outside every entry's lock; an entry not free by `deadline` is skipped.
    fn each(&self, deadline: Option<Instant>, mut f: impl FnMut(&Arc<LaneState>)) {
        for m in self.table.iter() {
            let l = Self::entry(m, deadline).and_then(|e| e.as_ref().map(|e| Arc::clone(&e.lane)));
            if let Some(l) = l {
                f(&l);
            }
        }
    }

    /// Takes the lanes capture has not taken yet, `f` called on each outside the lock. Without `wait`, an entry
    /// another thread holds is left for the next call.
    fn adopt(&self, wait: bool, mut f: impl FnMut(Arc<LaneState>)) {
        for m in self.table.iter() {
            let l = Self::entry_now(m, wait).and_then(|mut e| e.as_mut().filter(|e| !e.adopted).map(|e| {
                e.adopted = true;
                Arc::clone(&e.lane)
            }));
            if let Some(l) = l {
                f(l);
            }
        }
    }

    /// Frees `l`'s entry; the reference goes after the lock is released. Without `wait`, false when an entry another
    /// thread holds may be `l`'s: the caller keeps `l` and tries again.
    fn remove(&self, l: &Arc<LaneState>, wait: bool) -> bool {
        let mut busy = false;
        for m in self.table.iter() {
            let Some(mut e) = Self::entry_now(m, wait) else {
                busy = true;
                continue;
            };
            let out = if e.as_ref().is_some_and(|e| Arc::ptr_eq(&e.lane, l)) { e.take() } else { None };
            drop(e);
            if out.is_some() {
                return true;
            }
        }
        !busy
    }

    /// Seals the table for `reason` (the first reason set stands).
    fn seal(&self, reason: Reason) {
        let _ = self.reason.set(reason);
        self.sealed.store(true, SeqCst);
        std::sync::atomic::fence(SeqCst);
    }

    fn sealed_for(&self) -> Option<Reason> {
        self.sealed.load(SeqCst).then(|| self.reason.get().cloned()).flatten()
    }
}

struct Shared {
    clock: seam::Clock,
    cfg: Config,
    stop: AtomicBool,
    beats: AtomicU64,
    born: Instant,
    /// Nanoseconds from `born` to the last beat.
    beat: AtomicU64,
    stats: Stats,
    ends: Arc<Ends>,
    copies: Arc<Copies>,
    crcs: Arc<AtomicU64>,
    slot_memory: Arc<SlotMemory>,
    lanes: Vec<Arc<LaneState>>,
    branches: Vec<Arc<Branch>>,
    watchdog: OnceLock<thread::Thread>,
    supervise: Option<Supervise>,
    /// How long capture may stay silent before the watchdog gives the session up: [`Config::dead`] for an
    /// unsupervised session; for a supervised one, a stall past `dead` is counted and waited out until this.
    give_up: Duration,
    stalled: AtomicBool,
    stalls: AtomicU64,
    /// Lanes added while running, how many were ever added, the slots set aside for them and those they hold.
    extra: Extra,
    added: AtomicUsize,
    spare: usize,
    spare_used: Arc<AtomicUsize>,
    format: &'static str,
}

fn tail(end_seq: u64, flags: u8, committed: u64, finished: bool) -> Tail {
    match flags & (END_SET | END_COMPLETE | END_AFTER_LOSS) {
        f if f == END_SET | END_COMPLETE && end_seq == committed => Tail::Complete { last: end_seq },
        0 if !finished => Tail::Running,
        _ => Tail::Uncertain { last_committed: committed },
    }
}

impl Shared {
    fn since_beat(&self) -> Duration {
        self.clock.now().saturating_duration_since(self.born).saturating_sub(Duration::from_nanos(self.beat.load(SeqCst)))
    }

    /// Stops the whole session (an orderly stop; never a branch's way to fail).
    fn halt(&self) {
        self.stop.store(true, SeqCst);
    }

    fn health(&self) -> Health {
        self.health_by(None)
    }

    /// Health, the lanes added while running read by `deadline` at most (an entry not free by then is left out).
    fn health_by(&self, deadline: Option<Instant>) -> Health {
        let st = &self.stats;
        let finished = self.ends.get().is_some();
        // End before the committed seq: End is admitted last, so the committed seq read after it is final.
        let (end_seq, flags) = (st.end_seq.load(SeqCst), st.end.load(SeqCst));
        let flags = if matches!(self.ends.get(), Some(Reason::SourceFailed(_))) { flags & !END_COMPLETE } else { flags };
        let mut source = tail(end_seq, flags, st.committed.load(SeqCst), finished);
        let (bytes_missing, overlaps) = (st.bytes_missing.load(SeqCst), st.overlaps.load(SeqCst));
        if let (Tail::Complete { .. }, true) = (source, st.source_lost.load(SeqCst) > 0 || bytes_missing > 0 || overlaps > 0) {
            source = Tail::Uncertain { last_committed: st.committed.load(SeqCst) };
        }
        seam::at(seam::At::Health);
        let stored_flags = if flags & END_STORED != 0 { flags } else { 0 };
        let mut stored = tail(end_seq, stored_flags, st.stored_committed.load(SeqCst), finished);
        let unstored = st.starved.load(SeqCst) + st.oversize.load(SeqCst);
        let source_lost = st.source_lost.load(SeqCst);
        if let (Tail::Complete { .. }, true) = (stored, unstored > 0 || source_lost > 0) {
            stored = Tail::Uncertain { last_committed: st.stored_committed.load(SeqCst) };
        }
        if let (Tail::Complete { .. }, true) = (stored, bytes_missing > 0 || overlaps > 0) {
            stored = Tail::Uncertain { last_committed: st.stored_committed.load(SeqCst) };
        }
        let mut extra = Vec::with_capacity(self.extra.table.len());
        self.extra.each(deadline, |l| extra.push(Arc::clone(l)));
        let lanes = self
            .lanes
            .iter()
            .chain(extra.iter())
            .map(|l| {
                let ended = l.failed.get().map(|why| Reason::BranchFailed(why.clone())).or_else(|| l.term().map(|t| t.reason.clone())).or_else(|| l.closed.load(SeqCst).then(|| self.ends.get().cloned()).flatten());
                let lost = l.lost.load(SeqCst);
                let recorded = !l.recorder || l.recorded.load(SeqCst);
                let tail = match stored {
                    Tail::Complete { .. } if l.got_end.load(SeqCst) && lost == 0 && source_lost == 0 && recorded => stored,
                    _ if ended.is_none() => Tail::Running,
                    _ => Tail::Uncertain { last_committed: l.got_committed.load(SeqCst) },
                };
                LaneHealth {
                    name: l.name.clone(),
                    held: l.credits.data.load(SeqCst),
                    held_control: l.credits.control.load(SeqCst),
                    delivered: l.delivered.load(SeqCst),
                    lost,
                    ended,
                    cause: l.own_end(),
                    handoff_misses: l.misses.load(SeqCst),
                    tail,
                }
            })
            .collect();
        Health {
            live: !finished && self.since_beat() <= self.cfg.stall,
            beats: self.beats.load(SeqCst),
            admitted: st.admitted.load(SeqCst),
            refused: st.refused.load(SeqCst),
            source_lost,
            starved: st.starved.load(SeqCst),
            oversize: st.oversize.load(SeqCst),
            last_seq: st.last_seq.load(SeqCst),
            tail: source,
            stored,
            lanes,
            branches: self.branches.iter().map(|b| b.health()).collect(),
            crcs: self.crcs.load(SeqCst),
            restarts: st.restarts.load(SeqCst),
            bytes_missing,
            overlaps,
            stalls: self.stalls.load(SeqCst),
        }
    }
}

/// What admission saw missing just before a packet: source bytes, and seqs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Before {
    bytes: Option<ByteWitness>,
    seqs: Option<(u64, u64)>,
}

/// A packet's facts as admitted, for every lane.
struct Arrived {
    seq: u64,
    boot: BootId,
    source: Arc<BackendContract<'static>>,
    control: bool,
    end: bool,
    progress: Pk,
    before: Before,
    config: ConfigRef,
    clock_epoch: ClockEpochId,
    /// The values the packet reports, those the state keeps (also while a transaction is under way), and whether this
    /// packet is their Config record.
    values: Option<Arc<[u8]>>,
    kept: Option<Arc<[u8]>>,
    fresh: bool,
    arrived: Instant,
}

/// The configuration state the capture thread follows in admitted order (I5): the latest transaction `t`, whether
/// it is under way, and the values in effect (once concluded) or before it (while under way).
#[derive(Default)]
struct ConfigState {
    t: u64,
    open: bool,
    values: Option<Arc<[u8]>>,
}

impl ConfigState {
    /// The values `p` reports, and whether its record is their source. An unstored conclusion leaves the values
    /// unknown and is never copied.
    fn attribute(&mut self, p: &Packet, lost: bool, stored: bool, copies: &Copies) -> (Option<Arc<[u8]>>, bool) {
        let (x, conf) = match p.config {
            ConfigRef::Confirmed(e) => (e.0, true),
            ConfigRef::Transition(e) => (e.0, false),
        };
        if x > self.t {
            // A gap may hold a conclusion after the last one seen, so the state before `x` is then not known.
            if lost || self.open || x > self.t + 1 {
                self.values = None;
            }
            (self.t, self.open) = (x, true);
        } else if lost && self.open {
            self.values = None;
        }
        match p.record {
            Record::Config(c) => {
                let mut fresh = false;
                self.values = if !conf || !stored {
                    None
                } else if c.outcome == ConfigOutcome::Failed && c.confidence != Certainty::Exact {
                    self.values.take()
                } else {
                    copies.add(CONFIG_COPY);
                    fresh = true;
                    Some(c.effective.into())
                };
                self.open = false;
                (self.values.clone(), fresh)
            }
            _ if conf && !self.open => (self.values.clone(), false),
            _ => (None, false),
        }
    }
}

fn lane_state(clock: seam::Clock, cfg: &Config, name: &str, lane: Lane, recorder: bool, credits: Credits) -> Arc<LaneState> {
    Arc::new(LaneState {
        clock,
        name: name.into(),
        cfg: lane,
        credits: Arc::new(credits),
        q: QueueMutex::new(Queue { items: VecDeque::with_capacity(queue_bound(&lane, cfg.slots)), ..Queue::default() }),
        bell: Mutex::new(None),
        waiting: AtomicBool::new(false),
        rung: AtomicU64::new(0),
        tick: cfg.poll.max(Duration::from_millis(1)),
        end: OnceLock::new(),
        failed: OnceLock::new(),
        abandoned: AtomicBool::new(false),
        closed: AtomicBool::new(false),
        source_queued: AtomicUsize::new(0),
        delivered: AtomicU64::new(0),
        lost: AtomicU64::new(0),
        misses: AtomicU64::new(0),
        got_end: AtomicBool::new(false),
        got_committed: AtomicU64::new(0),
        term: AtomicPtr::new(ptr::null_mut()),
        format: OnceLock::new(),
        recorder,
        recorded: AtomicBool::new(false),
    })
}

/// Lanes and recorder branches, set before the session starts.
pub struct Builder {
    clock: seam::Clock,
    cfg: Config,
    ends: Arc<Ends>,
    lanes: Vec<Arc<LaneState>>,
    recorders: Vec<(Arc<LaneState>, Box<dyn PacketRecorder>)>,
    spare: usize,
    supervise: Option<Supervise>,
    give_up: Option<Duration>,
}

/// Why a lane or a configuration was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Refused {
    /// The credits of every lane, data and control, plus the reserve would exceed the slots.
    Reserve,
    /// No data credit, a control budget below 2 (see [`Lane::control`]), a budget whose sums overflow, a reserve
    /// below 1, more than `usize::MAX / 4` slots, or slots reserved larger than the largest packet stored.
    Budget,
}

impl Builder {
    pub fn new(cfg: Config) -> Result<Self, Refused> {
        if cfg.reserve == 0 || cfg.slots <= cfg.reserve || cfg.slots > usize::MAX / 4 || cfg.max_bytes == 0 || cfg.slot_bytes > cfg.max_bytes {
            return Err(Refused::Budget);
        }
        Ok(Builder { clock: seam::Clock::default(), cfg, ends: Arc::default(), lanes: Vec::new(), recorders: Vec::new(), spare: 0, supervise: None, give_up: None })
    }

    /// Injects the monotonic clock for conformance tests; set it before subscribing.
    #[cfg(feature = "seam")]
    pub fn clock(&mut self, now: Arc<dyn Fn() -> Instant + Send + Sync>) {
        assert!(self.lanes.is_empty(), "set the session clock before subscribing");
        self.clock = seam::Clock::injected(now);
    }

    /// Observes the actual recipient of each wake, inside the real unpark path.
    #[cfg(feature = "seam")]
    pub fn wake_probe(&mut self, wake: Arc<dyn Fn(thread::ThreadId) + Send + Sync>) {
        assert!(self.lanes.is_empty(), "set the wake probe before subscribing");
        self.clock.set_wake(wake);
    }

    fn lane(&mut self, name: &str, lane: Lane, recorder: bool) -> Result<Arc<LaneState>, Refused> {
        if lane.credits == 0 || lane.control < 2 {
            return Err(Refused::Budget);
        }
        // Every lane admitted fits the slots, so the sums of those before cannot overflow.
        let taken: usize = self.lanes.iter().map(|l| l.cfg.credits + l.cfg.control).sum::<usize>() + self.spare;
        let need = lane.credits.checked_add(lane.control).and_then(|n| n.checked_add(taken)).and_then(|n| n.checked_add(self.cfg.reserve));
        let Some(need) = need else {
            return Err(Refused::Budget);
        };
        if need > self.cfg.slots {
            return Err(Refused::Reserve);
        }
        let l = lane_state(self.clock.clone(), &self.cfg, name, lane, recorder, Credits::default());
        self.lanes.push(Arc::clone(&l));
        Ok(l)
    }

    /// Sets aside `slots` for lanes added while the session runs ([`Session::subscribe`]): their credits, data and
    /// control, come out of these, and like every lane's they fit the slots with the reserve.
    pub fn spare(&mut self, slots: usize) -> Result<(), Refused> {
        let taken: usize = self.lanes.iter().map(|l| l.cfg.credits + l.cfg.control).sum();
        let need = slots.checked_add(taken).and_then(|n| n.checked_add(self.cfg.reserve)).ok_or(Refused::Budget)?;
        if need > self.cfg.slots {
            return Err(Refused::Reserve);
        }
        self.spare = slots;
        Ok(())
    }

    /// Restarts the source as `policy` says when it fails, goes silent or ends uncertain; without it, the first such
    /// end ends the session. Natural finite exhaustion is terminal even with an uncertain End.
    pub fn supervise(&mut self, policy: Supervise) {
        self.supervise = Some(policy);
    }

    /// How long capture may stay silent before the watchdog gives the session up and ends every lane uncertain
    /// ([`Reason::CaptureSilent`]). Unsupervised, [`Config::dead`] (the default). Supervised, a stall past `dead` is
    /// counted ([`Health::stalls`]) and the lanes stay open, so a backend call that returns late (a slow poll, a
    /// restart) does not end supervision; only past this is the session given up. Default `10 x dead`.
    pub fn give_up_after(&mut self, d: Duration) {
        self.give_up = Some(d);
    }

    pub fn subscribe(&mut self, name: &str, lane: Lane) -> Result<Subscription, Refused> {
        self.lane(name, lane, false).map(Subscription)
    }

    /// A recorder branch on its own thread, fed by its own lane: its failure ends that lane only.
    pub fn record(&mut self, name: &str, lane: Lane, recorder: Box<dyn PacketRecorder>) -> Result<(), Refused> {
        let l = self.lane(name, lane, true)?;
        self.recorders.push((l, recorder));
        Ok(())
    }

    /// Starts the capture thread, its watchdog, and the recorder branches. Owned storage is allocated here.
    pub fn start<B: Backend<'static> + Send + 'static>(self, backend: B) -> Session {
        let format = backend.contract().acquisition.format;
        self.lanes.iter().for_each(|l| _ = l.format.set(format));
        let branches: Vec<_> = self.recorders.iter().map(|(l, _)| Arc::new(Branch { name: l.name.clone(), written: AtomicU64::new(0), unwritten: AtomicU64::new(0), failed: FailureRecord::new() })).collect();
        let pend: Vec<Pend> = self.lanes.iter().map(|l| Pend { items: VecDeque::with_capacity(queue_bound(&l.cfg, self.cfg.slots)), pin: None, deferred: false }).collect();
        let shared = Arc::new(Shared {
            born: self.clock.now(),
            clock: self.clock,
            cfg: self.cfg,
            stop: AtomicBool::new(false),
            beats: AtomicU64::new(0),
            beat: AtomicU64::new(0),
            stats: Stats::default(),
            ends: self.ends,
            copies: Arc::default(),
            crcs: Arc::default(),
            slot_memory: Arc::default(),
            lanes: self.lanes,
            branches: branches.clone(),
            watchdog: OnceLock::new(),
            supervise: self.supervise,
            give_up: match (self.give_up, self.supervise) {
                (Some(d), _) => d,
                (None, Some(_)) => self.cfg.dead.saturating_mul(10),
                (None, None) => self.cfg.dead,
            },
            stalled: AtomicBool::new(false),
            stalls: AtomicU64::new(0),
            extra: Extra::new(self.spare),
            added: AtomicUsize::new(0),
            spare: self.spare,
            spare_used: Arc::default(),
            format,
        });
        let mut threads = Vec::new();
        for ((lane, mut rec), health) in self.recorders.into_iter().zip(branches) {
            rec.set_copies(Arc::clone(&shared.copies));
            let s = Arc::clone(&shared);
            threads.push(seam::worker(thread::spawn(move || record::branch(&s, Subscription(lane), rec, &health))));
        }
        let s = Arc::clone(&shared);
        let watchdog = seam::worker(thread::spawn(move || watchdog(&s)));
        let _ = shared.watchdog.set(watchdog.thread().clone());
        let s = Arc::clone(&shared);
        // Owned storage, the capture thread's alone: it writes a slot only through the one reference left to it.
        let arena: Vec<Arc<Slot>> = (0..self.cfg.slots).map(|_| Arc::new(Slot::new(self.cfg.max_bytes, Arc::clone(&shared.crcs), Arc::clone(&shared.slot_memory)))).collect();
        let capture = seam::worker(thread::spawn(move || capture(&s, backend, pend, arena)));
        Session { shared, capture: Some(capture), watchdog: Some(watchdog), branches: threads }
    }
}

/// A running session.
pub struct Session {
    shared: Arc<Shared>,
    capture: Option<JoinHandle<()>>,
    watchdog: Option<JoinHandle<()>>,
    branches: Vec<JoinHandle<()>>,
}

/// The session did not finish within the time given; its threads run on detached.
#[derive(Debug)]
pub struct StillRunning(pub Health);

impl fmt::Display for StillRunning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "session did not finish before deadline; worker threads remain detached (last admitted sequence {})", self.0.last_seq)
    }
}
impl std::error::Error for StillRunning {}

/// Waits until `h` finished or `deadline` passed; true if it finished.
fn joined(h: JoinHandle<()>, deadline: Instant, clock: &seam::Clock) -> bool {
    while !h.is_finished() {
        seam::at(seam::At::FinishWait);
        if clock.now() >= deadline {
            return false;
        }
        thread::sleep(Duration::from_millis(1));
    }
    let _ = h.join();
    true
}

impl Session {
    /// Runs the real watchdog decision immediately against the injected clock.
    #[cfg(feature = "seam")]
    pub fn watchdog_tick(&self) {
        watchdog_step(&self.shared);
        if let Some(w) = self.shared.watchdog.get() { w.unpark(); }
    }

    pub fn health(&self) -> Health {
        self.shared.health()
    }

    pub fn copies(&self) -> Arc<Copies> {
        Arc::clone(&self.shared.copies)
    }

    /// CRC trailers the session computed: one per packet whose wire bytes a holder asked for (a recorder, an export
    /// read as wire bytes), whatever the number of holders, and none for a packet only read in place.
    pub fn crcs(&self) -> u64 {
        self.shared.crcs.load(SeqCst)
    }

    pub fn slot_memory(&self) -> Arc<SlotMemory> {
        Arc::clone(&self.shared.slot_memory)
    }

    pub fn slot_ceiling(&self) -> u64 {
        (self.shared.cfg.slots * self.shared.cfg.max_bytes.div_ceil(pages::size()) * pages::size()) as u64
    }

    /// A lane added to the running session, out of the slots [`Builder::spare`] set aside: refused
    /// [`Refused::Reserve`] while the lanes added before hold them. It receives every seq after the last one
    /// admitted before capture took it; those before are its own loss, received first as one [`Item::Lost`]. On a
    /// session that ended it receives `Ended` at once. Its slots come back once its subscription is dropped and
    /// nothing it was given is still referenced.
    pub fn subscribe(&self, name: &str, lane: Lane) -> Result<Subscription, Refused> {
        let s = &self.shared;
        if lane.credits == 0 || lane.control < 2 {
            return Err(Refused::Budget);
        }
        let need = lane.credits.checked_add(lane.control).ok_or(Refused::Budget)?;
        // The reserve is taken without the registry's lock; the lane's slots come back when its credits drop.
        let taken = s.spare_used.fetch_update(SeqCst, SeqCst, |used| used.checked_add(need).filter(|&n| n <= s.spare));
        if taken.is_err() {
            return Err(Refused::Reserve);
        }
        let l = lane_state(s.clock.clone(), &s.cfg, name, lane, false, Credits { data: AtomicUsize::new(0), control: AtomicUsize::new(0), refund: Some((Arc::clone(&s.spare_used), need)) });
        let _ = l.format.set(s.format);
        let end = |reason: Reason| {
            l.publish(Terminal { marks: Vec::new(), reason });
            l.closed.store(true, SeqCst);
            l.ring();
        };
        if let Some(reason) = s.extra.sealed_for() {
            end(reason);
            return Ok(Subscription(l));
        }
        if !s.extra.insert(&l) {
            return Err(Refused::Reserve);
        }
        s.added.fetch_add(1, SeqCst);
        std::sync::atomic::fence(SeqCst);
        // Sealed meanwhile: capture's last look may have missed it, so it ends here (the first terminal record
        // published stands, capture's included).
        if let Some(reason) = s.extra.sealed_for() {
            end(reason);
        }
        Ok(Subscription(l))
    }

    /// Asks the source to stop in order; it has [`Config::drain`] to publish End.
    pub fn stop(&self) {
        self.shared.halt();
        seam::at(seam::At::Stop);
    }

    /// Waits up to `timeout` for capture to end (its backend dropped), every recorder branch to close and the
    /// watchdog to stop.
    pub fn finish(mut self, timeout: Duration) -> Result<Health, StillRunning> {
        let deadline = self.shared.clock.now() + timeout;
        // past the deadline, health reads the lanes added while running by a short grace at most
        let late = || self.shared.health_by(Some(Instant::now() + LOOK_AGAIN * 10));
        while self.shared.ends.get().is_none() {
            seam::at(seam::At::FinishWait);
            if self.shared.clock.now() >= deadline {
                return Err(StillRunning(late()));
            }
            thread::sleep(Duration::from_millis(1));
        }
        let handles = self.capture.take().into_iter().chain(std::mem::take(&mut self.branches)).chain(self.watchdog.take());
        for h in handles {
            if !joined(h, deadline, &self.shared.clock) {
                return Err(StillRunning(late()));
            }
        }
        Ok(self.health())
    }
}

impl Drop for Session {
    /// A dropped session stops its source, so nothing runs on unattended.
    fn drop(&mut self) {
        self.shared.halt();
    }
}

fn bare_heartbeat(p: &Packet) -> bool {
    matches!(p.record, Record::Progress(Progress::Heartbeat)) && p.evidence.is_empty() && p.extensions.is_empty()
}

/// Watches capture until it set its verdict and published every lane's terminal record. When capture stops beating
/// for [`Config::dead`] first, it ends the session as uncertain and publishes an uncertain suffix for each lane still
/// without its terminal record, a publication capture began included.
fn watchdog_step(s: &Shared) -> bool {
    if s.ends.capture.get().is_some() {
        let mut open = s.lanes.iter().any(|l| l.term().is_none());
        s.extra.each(None, |l| open |= l.term().is_none());
        if !open { return true; }
    }
    let silent = s.since_beat();
    if silent > s.give_up {
        let _ = s.ends.watchdog.set(Reason::CaptureSilent);
        s.extra.seal(Reason::CaptureSilent);
        s.lanes.iter().for_each(|l| l.give_up());
        s.extra.each(None, |l| l.give_up());
        return true;
    }
    // A supervised session waits a stall out: counted once, with lanes open.
    if silent > s.cfg.dead && !s.stalled.swap(true, SeqCst) {
        s.stalls.fetch_add(1, SeqCst);
    }
    false
}

fn watchdog(s: &Shared) {
    let nap = (s.cfg.dead / 4).clamp(Duration::from_millis(1), Duration::from_millis(50));
    while !watchdog_step(s) { thread::park_timeout(nap); }
}

fn panic_text(e: &(dyn std::any::Any + Send)) -> String {
    e.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| e.downcast_ref::<String>().cloned()).unwrap_or_else(|| "panic".into())
}

/// The capture thread: acquire until the source ends, reporting a panic as the reason; then publish the end, close
/// every lane, and only then drop the backend, whose destructor [`Session::finish`] waits for within its deadline.
fn capture<B: Backend<'static>>(s: &Shared, mut backend: B, pend: Vec<Pend>, mut arena: Vec<Arc<Slot>>) {
    let mut lanes = Lanes { all: s.lanes.clone(), pend, adopted: 0 };
    let reason = match catch_unwind(AssertUnwindSafe(|| acquire(s, &mut backend, &mut lanes, &mut arena))) {
        Ok(r) => r,
        Err(e) => Reason::CapturePanicked(panic_text(&*e)),
    };
    let _ = s.ends.capture.set(reason.clone());
    adopt(s, &mut lanes, Some(&reason));
    let until = s.clock.now() + s.cfg.drain;
    for (l, p) in lanes.each() {
        l.close(s, p, &reason, until);
    }
    if let Some(w) = s.watchdog.get() {
        w.unpark();
    }
    let _ = catch_unwind(AssertUnwindSafe(move || drop(backend)));
}

fn beat(s: &Shared) {
    s.beats.fetch_add(1, SeqCst);
    s.beat.store(s.clock.now().saturating_duration_since(s.born).as_nanos() as u64, SeqCst);
    if s.stalled.load(SeqCst) {
        s.stalled.store(false, SeqCst);
    }
}

/// Every lane capture hands over to, each with what it holds pending: the builder's, then those added while running
/// that it took (`adopted` of them, ever).
struct Lanes {
    all: Vec<Arc<LaneState>>,
    pend: Vec<Pend>,
    adopted: usize,
}

impl Lanes {
    fn each(&mut self) -> impl Iterator<Item = (&Arc<LaneState>, &mut Pend)> {
        self.all.iter().zip(self.pend.iter_mut())
    }
}

/// Takes the lanes added while running, and lets go of those added that are dropped and ended. While acquiring, it
/// takes only the entries free now (never waits) and retries the rest at its next call; with `seal`, capture's last
/// call, it waits for every entry, and every lane added from then on ends at once.
fn adopt(s: &Shared, lanes: &mut Lanes, seal: Option<&Reason>) {
    let first = s.lanes.len();
    let dead = |l: &LaneState| l.abandoned.load(SeqCst) && l.term().is_some();
    if seal.is_none() && s.added.load(SeqCst) == lanes.adopted && !lanes.all[first..].iter().any(|l| dead(l)) {
        return;
    }
    let wait = seal.is_some();
    let mut i = first;
    while i < lanes.all.len() {
        if dead(&lanes.all[i]) && s.extra.remove(&lanes.all[i], wait) {
            lanes.all.remove(i);
            lanes.pend.remove(i);
        } else {
            i += 1;
        }
    }
    // Sealed before the last look, so a lane added after it ends on its own (`Session::subscribe`).
    if let Some(r) = seal {
        s.extra.seal(r.clone());
    }
    let last = s.stats.last_seq.load(SeqCst);
    s.extra.adopt(wait, |l| {
        let mut p = Pend { items: VecDeque::with_capacity(queue_bound(&l.cfg, s.cfg.slots)), pin: None, deferred: false };
        if last > 0 {
            l.lost.fetch_add(last, SeqCst);
            p.push_back(Item::Lost { first: 1, last, by: LostBy::Lane });
        }
        lanes.adopted += 1;
        lanes.all.push(l);
        lanes.pend.push(p);
    });
}

/// How a boot ended: for good (a complete End, a stop, capture given up), or lost (failed, silent, ended uncertain),
/// and whether it admitted a packet.
enum Boot {
    Over(Reason),
    Lost(Reason, bool),
}

/// Runs the source boot after boot. A supervised session restarts a lost boot after its backoff; the new boot
/// follows on in the session's seqs, one seq after the last admitted, which is a source loss for every lane: what
/// the lost boot published after its last packet admitted is not known.
fn acquire<B: Backend<'static>>(s: &Shared, backend: &mut B, lanes: &mut Lanes, arena: &mut [Arc<Slot>]) -> Reason {
    let (mut base, mut tries) = (0u64, 0u32);
    let mut wait = s.supervise.map_or(Duration::ZERO, |p| p.backoff);
    loop {
        let (mut reason, admitted) = match boot(s, backend, lanes, arena, base) {
            Boot::Over(r) => return r,
            Boot::Lost(r, admitted) => (r, admitted),
        };
        let Some(sup) = s.supervise else { return reason };
        if admitted {
            (tries, wait) = (0, sup.backoff);
        }
        loop {
            if tries >= sup.attempts || !rest(s, lanes, wait) {
                return reason;
            }
            tries += 1;
            wait = wait.saturating_mul(2).min(sup.max_backoff);
            beat(s);
            match backend.restart() {
                Ok(()) => break,
                Err(e) => reason = Reason::SourceFailed(e.to_string()),
            }
        }
        let st = &s.stats;
        let gap = st.last_seq.load(SeqCst) + 1;
        st.restarts.fetch_add(1, SeqCst);
        st.source_lost.fetch_add(1, SeqCst);
        st.last_seq.store(gap, SeqCst);
        st.end.store(0, SeqCst);
        lanes.each().for_each(|(l, p)| {
            p.pin = None;
            l.source_lost(p, gap, gap);
        });
        base = gap;
    }
}

/// Waits `d` before a restart, beating and handing over what is pending; false once the session is stopped or
/// given up.
fn rest(s: &Shared, lanes: &mut Lanes, d: Duration) -> bool {
    let until = s.clock.now() + d;
    loop {
        beat(s);
        if s.stop.load(SeqCst) || s.ends.watchdog.get().is_some() {
            return false;
        }
        adopt(s, lanes, None);
        lanes.each().for_each(|(l, p)| {
            if !l.gone(p) {
                l.flush(p);
            }
        });
        let left = until.saturating_duration_since(s.clock.now());
        if left.is_zero() {
            return true;
        }
        thread::sleep(left.min(s.cfg.poll));
    }
}

/// A boot that ends while stopping ends for good.
fn lost(drain: Option<Instant>, r: Reason, admitted: bool) -> Boot {
    if drain.is_some() {
        Boot::Over(r)
    } else {
        Boot::Lost(r, admitted)
    }
}

/// One boot: poll, validate, admit, copy once, hand over; never waits on a consumer or on health. Its seqs are the
/// session's from `base` on.
fn boot<B: Backend<'static>>(s: &Shared, backend: &mut B, lanes: &mut Lanes, arena: &mut [Arc<Slot>], base: u64) -> Boot {
    let decl = Arc::new(backend.contract());
    let mut adm = Admission::new(&decl);
    let limit = s.cfg.max_bytes.min(decl.resources.max_packet as usize);
    let st = &s.stats;
    let mut cursor = 0;
    let mut config = ConfigState::default();
    let mut drain: Option<Instant> = None;
    let silent = s.supervise.and_then(|p| p.silent);
    let (mut admitted, mut heard, mut complete) = (false, s.clock.now(), false);
    loop {
        beat(s);
        if s.ends.watchdog.get().is_some() {
            return Boot::Over(Reason::CaptureSilent);
        }
        adopt(s, lanes, None);
        for (l, p) in lanes.each() {
            if !l.gone(p) {
                l.flush(p);
            }
        }
        if s.stop.load(SeqCst) && drain.is_none() {
            backend.stop();
            drain = Some(s.clock.now() + s.cfg.drain);
        }
        if drain.is_some_and(|d| s.clock.now() >= d) {
            return Boot::Over(Reason::Stopped);
        }
        let p = match backend.poll(s.clock.now() + s.cfg.poll) {
            Err(e) => return lost(drain, Reason::SourceFailed(e.to_string()), admitted),
            Ok(Poll::Ended) => {
                if complete || backend.finished() { return Boot::Over(Reason::SourceEnded); }
                return lost(drain, backend.ended_early().map_or(Reason::SourceEnded, Reason::SourceFailed), admitted);
            }
            Ok(Poll::Pending) => match silent {
                Some(d) if drain.is_none() && s.clock.now().saturating_duration_since(heard) > d => return Boot::Lost(Reason::SourceFailed(format!("no packet for {d:?}")), admitted),
                _ => continue,
            },
            Ok(Poll::Packet(p)) => p,
        };
        let arrived = s.clock.now();
        heard = arrived;
        // A bare heartbeat repeats a published seq and proves liveness only; it owns no record position.
        if bare_heartbeat(&p) { continue; }
        // Admission checks the single-packet rules first: the only time they are checked in the session.
        let verdict = adm.admit(&p);
        let Verdict::Admitted { lost, bytes } = verdict else {
            st.refused.fetch_add(1, SeqCst);
            continue;
        };
        // Bytes missing are counted in bytes, beside any seq gap that witnesses the same loss in packets.
        match bytes {
            Some(ByteWitness::Missing { start, end }) => _ = st.bytes_missing.fetch_add(end - start, SeqCst),
            Some(ByteWitness::Overlap { .. }) => _ = st.overlaps.fetch_add(1, SeqCst),
            _ => {}
        }
        admitted = true;
        let seq = base + p.seq;
        let lost = lost.map(|(a, b)| (base + a, base + b));
        st.admitted.fetch_add(1, SeqCst);
        st.last_seq.store(seq, SeqCst);
        if let Some((a, b)) = lost {
            st.source_lost.fetch_add(b - a + 1, SeqCst);
        }
        if !matches!(p.record, Record::End { .. }) {
            st.committed.store(seq, SeqCst);
        }
        let end = match p.record {
            Record::End { last_committed_seq, tail } => {
                st.end_seq.store(base + last_committed_seq, SeqCst);
                complete = tail == unievent_contract::StreamTail::Complete;
                let complete = if complete { END_COMPLETE } else { 0 };
                let loss = if lost.is_some() { END_AFTER_LOSS } else { 0 };
                st.end.store(END_SET | complete | loss, SeqCst);
                true
            }
            _ => false,
        };
        if let Some((a, b)) = lost {
            lanes.each().for_each(|(l, q)| l.source_lost(q, a, b));
        }
        let control = matches!(p.record, Record::Config(_) | Record::Clock { .. } | Record::Progress(_) | Record::End { .. });
        let stored = match encoded_len(&p) {
            Some(n) if n > limit => {
                st.oversize.fetch_add(1, SeqCst);
                None
            }
            Some(n) => {
                let len = arena.len();
                let free = (0..len).map(|i| (cursor + i) % len).find(|&i| Arc::strong_count(&arena[i]) == 1);
                let ok = free.filter(|&i| encode(&mut arena[i], &p, n));
                if ok.is_none() {
                    st.starved.fetch_add(1, SeqCst);
                }
                ok
            }
            None => {
                st.starved.fetch_add(1, SeqCst);
                None
            }
        };
        let (values, fresh) = config.attribute(&p, lost.is_some(), stored.is_some(), &s.copies);
        let Some(i) = stored else {
            lanes.each().for_each(|(l, q)| l.unstored(q, seq));
            continue;
        };
        let kept = config.values.clone();
        let before = Before { bytes, seqs: lost };
        let d = Arrived { seq, boot: p.boot, source: Arc::clone(&decl), control, end, progress: Pk::of(&p), before, config: p.config, clock_epoch: p.clock_epoch, values, kept, fresh, arrived };
        cursor = (i + 1) % arena.len();
        s.copies.add(ADMIT_COPY);
        if end {
            st.end.fetch_or(END_STORED, SeqCst);
        } else {
            st.stored_committed.store(seq, SeqCst);
        }
        let slot = &arena[i];
        lanes.each().for_each(|(l, q)| l.dispatch(q, &d, slot));
    }
}

/// The wire length of an admitted packet (its rules checked by admission), or `None` if it cannot be encoded.
fn encoded_len(p: &Packet) -> Option<usize> {
    match p.encode_unsealed(&mut []) {
        Err(WireError::TooShort { needed }) => Some(needed),
        _ => None,
    }
}

/// Copies `p` (`n` wire bytes, checked against the ceiling) into the slot: the one copy at admission, written in
/// place over the slot's earlier bytes, with no CRC (the slot computes it when the bytes cross a link) and no rule
/// checked again. A slot some lane still references is never written.
fn encode(slot: &mut Arc<Slot>, p: &Packet, n: usize) -> bool {
    let Some(slot) = Arc::get_mut(slot) else { return false };
    slot.write(n, |b| p.encode_unsealed(b).is_ok())
}


impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Reserve => "lane credits and reserve exceed the session slots",
            Self::Budget => "invalid session or lane resource budget",
        })
    }
}
impl std::error::Error for Refused {}
impl fmt::Display for RecvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self { Self::Timeout => "subscription receive timed out", Self::Closed => "subscription is closed" })
    }
}
impl std::error::Error for RecvError {}

#[cfg(test)]
mod slot_miri;

#[cfg(test)]
mod term_miri;

#[cfg(test)]
mod adopt_tests;

#[cfg(all(test, target_os = "linux", not(miri)))]
mod slot_memory_tests {
    use super::*;

    fn resident(slot: &Slot) -> usize {
        let page = pages::size();
        let mut v = vec![0u8; slot.cap / page];
        assert_eq!(unsafe { libc::mincore(slot.at.cast(), slot.cap, v.as_mut_ptr()) }, 0, "mincore");
        v.iter().filter(|b| *b & 1 == 1).count() * page
    }

    fn locked_flags(slot: &Slot) -> Vec<bool> {
        let (lo, hi) = (slot.at as usize, slot.at as usize + slot.cap);
        let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap();
        let mut flags = Vec::new();
        let mut inside = false;
        for line in smaps.lines() {
            if let Some((range, _)) = line.split_once(' ').filter(|(r, _)| r.contains('-') && !r.ends_with(':')) {
                let (a, b) = range.split_once('-').unwrap();
                let (a, b) = (usize::from_str_radix(a, 16).unwrap(), usize::from_str_radix(b, 16).unwrap());
                inside = a < hi && b > lo;
            } else if inside && line.starts_with("VmFlags:") {
                flags.push(line.split_whitespace().any(|f| f == "lo"));
            }
        }
        flags
    }

    fn rate_step() -> Arc<SlotMemory> {
        let page = pages::size();
        let memory = Arc::new(SlotMemory::default());
        let mut slot = Slot::new(1 << 16, Arc::default(), Arc::clone(&memory));
        let mut written = Vec::new();
        for n in [4_000, 1_000, 24_000, 8_000, 24_000, 60_000, 2_000] {
            assert!(slot.write(n, |b| { b.fill(7); true }));
            written.push(memory.written_high_water_bytes());
            assert_eq!(memory.resident_estimate_bytes() as usize, resident(&slot), "SLOT_RESIDENT_ESTIMATE_IS_MEASURED after {n}");
        }
        assert_eq!(written, [4_000, 4_000, 24_000, 24_000, 24_000, 60_000, 60_000], "SLOT_HIGH_WATER_TRACKS_LARGEST_PACKET");
        assert_eq!((memory.largest_packet_bytes(), memory.take_recent_largest_packet_bytes(), memory.take_recent_largest_packet_bytes()), (60_000, 60_000, 0));
        assert_eq!(resident(&slot), 2_000usize.div_ceil(page) * page, "SLOT_RETURNS_PAGES_AFTER_A_LARGE_PACKET");
        assert_eq!(memory.return_failures(), 0);
        assert!(slot.write(60_000, |b| b.iter().all(|&x| x == 7 || x == 0)), "SLOT_BYTES_READ_BACK");
        drop(slot);
        assert_eq!(memory.resident_estimate_bytes(), 0);
        memory
    }

    #[test]
    fn a_failed_mapping_is_counted_and_its_zeroed_storage_estimated() {
        pages::FAIL_MAP.with(|f| f.set(true));
        let memory = Arc::new(SlotMemory::default());
        let mut slot = Slot::new(1 << 16, Arc::default(), Arc::clone(&memory));
        pages::FAIL_MAP.with(|f| f.set(false));
        assert_eq!(memory.map_failures(), 1, "SLOT_MAP_FAILURE_COUNTED");
        assert_eq!(memory.resident_estimate_bytes() as usize, slot.cap, "SLOT_ZEROED_FALLBACK_ESTIMATED");
        assert!(slot.write(60_000, |b| { b.fill(7); true }));
        assert!(slot.write(2_000, |b| { b.fill(7); true }));
        assert_eq!((memory.resident_estimate_bytes() as usize, memory.returns()), (slot.cap, 0), "SLOT_FALLBACK_KEEPS_ITS_STORAGE");
        drop(slot);
        assert_eq!(memory.resident_estimate_bytes(), 0);
    }

    #[test]
    fn slot_returns_the_pages_past_a_smaller_packet() {
        let memory = rate_step();
        if pages::size() * 2 < 60_000 {
            assert!(memory.returns() >= 1, "SLOT_RETURNED_PAGES");
        }
    }

    #[test]
    fn slot_returns_pages_under_mlockall() {
        if std::env::var_os("EVENT_VISION_SDK_SLOT_LOCKED_CHILD").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "slot_memory_tests::slot_returns_pages_under_mlockall", "--nocapture", "--test-threads=1"])
                .env("EVENT_VISION_SDK_SLOT_LOCKED_CHILD", "1")
                .output()
                .unwrap();
            assert!(out.status.success(), "locked child failed: {}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            return;
        }
        assert_eq!(unsafe { libc::mlockall(libc::MCL_CURRENT | libc::MCL_FUTURE | libc::MCL_ONFAULT) }, 0, "mlockall: {}", std::io::Error::last_os_error());
        let memory = Arc::new(SlotMemory::default());
        let mut slot = Slot::new(1 << 16, Arc::default(), Arc::clone(&memory));
        assert!(slot.write(60_000, |b| { b.fill(7); true }));
        assert!(slot.write(2_000, |b| { b.fill(7); true }));
        assert_eq!(memory.return_failures(), 0, "SLOT_RETURN_WORKS_UNDER_MLOCKALL");
        assert_eq!(resident(&slot), 2_000usize.div_ceil(pages::size()) * pages::size(), "SLOT_RETURNS_PAGES_UNDER_MLOCKALL");
        assert!(slot.write(60_000, |b| { b.fill(7); true }));
        let flags = locked_flags(&slot);
        assert!(!flags.is_empty() && flags.iter().all(|&lo| lo), "SLOT_PAGES_STAY_LOCKED {flags:?}");
        drop(slot);
        rate_step();
    }
}
