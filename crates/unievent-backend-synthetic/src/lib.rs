//! Seeded event generation and fault injection for consumers of `unievent-backend`.
//!
//! Use [`Synthetic`] to exercise packet handling without a sensor or recording. Each
//! sensor-time window publishes EVT 2.1 bytes and shuffled decoded events as two views
//! of the same retained events. Do not add their event counts together. Coordinates
//! are in pixels, timestamps are in microseconds, and polarity is zero or one.
//!
//! A boot opens with clock epoch one and a committed initial rate. Each window emits
//! a trigger and an auxiliary window index. Nonempty windows also emit raw and
//! decoded packets. Progress intervals add a dropped-event counter, a watermark,
//! and a bare heartbeat. A final counter and `End` follow the configured windows or
//! an orderly stop. Planted drops prevent Complete; their cumulative counter counts them once,
//! while the uncertain End reports zero additional Events lost after the last committed packet.
//! A run without drops may end Complete. Raw packets have source byte offsets; every record is returned
//! in process, lent once, never framed. Poll results borrow the source.
//!
//! Polling performs synchronous generation and allocation; its deadline argument is
//! ignored. One poll can generate and queue an entire window. A failed window read
//! discards queued records, fails later polls with `BrokenPipe`, and closes control
//! requests until restart, except when [`Lie::AfterFailure`] is planted. Restart
//! increments the boot identifier with wrapping arithmetic, resets generation to
//! the configured seed, and preserves the tap and existing control handles.
//!
//! Ticks in a window lie in `[start, start + window)`. The declared lateness is
//! `window - 1` microseconds. A watermark subtracts this bound from the highest tick
//! emitted in the epoch, saturating at zero. A configured reset opens a new epoch
//! and starts that window's timestamps at zero.
//!
//! [`RATE`] accepts four little-endian bytes for an event count in `1..=MAX_RATE`.
//! A request starts at the next unread window and concludes before the following
//! window or `End`. Data from the starting window carry a transition reference.
//! Unknown facilities return [`ConfigError::Absent`], malformed or out-of-range
//! values return [`ConfigError::Invalid`], and concurrent pending or active requests
//! return [`ConfigError::Busy`]. Stopping, failure, or no remaining start window
//! returns [`ConfigError::Ended`]. The planted outcome determines the effective rate;
//! see [`Faults::config`]. [`GroundTruth`] computes expectations independently from
//! the options and a harness request ledger.
//!
//! ```
//! use std::time::Instant;
//! use unievent_backend::{Backend, Poll};
//! use unievent_backend_synthetic::{Options, Synthetic};
//! use unievent_contract::Record;
//!
//! let options = Options { windows: 1, rate: 4, ..Options::default() };
//! let mut source = Synthetic::new(options).unwrap();
//! let mut saw_end = false;
//! loop {
//!     match source.poll(Instant::now()).unwrap() {
//!         Poll::Packet(packet) => saw_end |= matches!(packet.record, Record::End { .. }),
//!         Poll::Ended => break,
//!         Poll::Pending => unreachable!(),
//!     }
//! }
//! assert!(saw_end);
//! assert_eq!(source.dropped(), (0, 4));
//! ```

#![deny(missing_docs)]
#![warn(rustdoc::broken_intra_doc_links)]

mod truth;
pub use truth::GroundTruth;

use std::collections::VecDeque;
use std::io;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use unievent_backend::{Backend, ConfigError, Control, Poll, Tap};
use unievent_contract::{
    cause, Acquisition, Apply, AuxChannel, BackendContract, Boundary, ClockContract, Config, ConfigOutcome, Counter, Coverage,
    Evidence, Extensions, Facility, Identity, Integrity, Observation, Packet, Preservation, Progress, Record,
    Resources, StreamTail as Tail, Trigger,
};
use unievent_core::{BootId, Certainty, ClockEpochId, ConfigEpochId, ConfigRef, EventCD, Geometry, StreamId, Unit};
use unievent_stream::EventBatch;
use unievent_evt::encode::encode_evt21;
use unievent_evt::WordOrder;

/// Sensor tick frequency in ticks per second. One tick is one microsecond.
pub const TICK_HZ: u32 = 1_000_000;
/// Rate facility name. Values are four little-endian bytes encoding events per
/// window in `1..=MAX_RATE`, inclusive. Invalid lengths and values are refused.
pub const RATE: &str = "rate";
/// Maximum requested or initial rate, in generated events per window, inclusive.
pub const MAX_RATE: u32 = 100_000;
/// Auxiliary channel identifier. Its payload is the zero-based window index as
/// eight little-endian bytes; it is independent of sensor clock resets.
pub const WINDOW_CHANNEL: u16 = 1;
/// Counter identifier for events dropped before the acquisition boundary by
/// [`Faults::drop_every`], identified by [`cause::PLANTED_DROP`]. The cumulative
/// count resets on restart.
pub const DROPPED: u16 = 1;
/// Sensor width and height in pixels. Generated x and y are in `0..SIZE`.
pub const SIZE: u16 = 320;

const HEADER: usize = 80;
const CRC: usize = 4;
const OFFSET_EXT: usize = 16;
const ENTRY: usize = 16;

/// Generation options validated by [`Synthetic::new`].
///
/// Defaults generate 24 windows of 1,000 microseconds with 40 events per window.
/// Only the lower bounds listed on the fields and the rate bound are checked.
/// Choose window counts and durations so timestamp products and cumulative event
/// counts fit `u64`, and timestamps fit nonnegative `i64` for EVT encoding.
///
/// ```
/// use unievent_backend_synthetic::{Options, Synthetic};
/// let options = Options { windows: 2, rate: 10, reset_at: None, ..Options::default() };
/// let source = Synthetic::new(options).unwrap();
/// assert_eq!(source.dropped(), (0, 0));
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Stream identity copied to every packet. Any identifier is accepted; default is one.
    pub stream: StreamId,
    /// Initial boot identity. Any value is accepted; restart wraps at `u64::MAX`. Default is one.
    pub boot: BootId,
    /// Generator and shuffle seed, with any `u64` accepted. Default is one.
    /// The event generator forces its low bit to one, so seeds differing only in
    /// that bit generate the same events. Dropped events consume no random draw.
    pub seed: u64,
    /// Number of sensor-time windows before `End`. Default is 24.
    /// Zero emits only boot records, a final counter, and `End`. No upper bound
    /// is checked; very large runs can overflow timestamps or cumulative counts.
    pub windows: u64,
    /// Window duration in microseconds, at least one. Default is 1,000.
    /// Zero is refused. Lateness is this value minus one. Large values are
    /// accepted without checking timestamp arithmetic; see the type contract.
    pub window: u64,
    /// Initial generated events per window in `1..=MAX_RATE`. Default is 40.
    /// Transaction one commits this value at boot. Drops reduce delivered counts;
    /// a configuration request affects windows after its starting window.
    pub rate: u32,
    /// Zero-based window index that opens clock epoch two and restarts ticks at
    /// zero. Default is `Some(15)`. `None` disables reset; an index at or beyond
    /// `windows` is never reached. `Some(0)` resets before the first window.
    pub reset_at: Option<u64>,
    /// Progress interval in windows, at least one. Default is three.
    /// Zero is refused. Each interval emits a counter, watermark and heartbeat;
    /// an interval larger than the run emits none of these periodic records.
    /// A final counter is emitted regardless of the interval.
    pub progress_every: u64,
    /// Maximum encoded packet size in bytes, at least 256. Default is 512.
    /// Smaller values are refused. Raw bytes and decoded event arrays are split
    /// to fit this bound. Raising it can increase individual allocations.
    pub max_packet: u32,
    /// Faults to plant. The default plants no drops, configuration failures, or lies.
    pub faults: Faults,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            stream: StreamId(1),
            boot: BootId(1),
            seed: 1,
            windows: 24,
            window: 1000,
            rate: 40,
            reset_at: Some(15),
            progress_every: 3,
            max_packet: 512,
            faults: Faults::default(),
        }
    }
}

/// Optional drop and configuration outcomes, plus deliberate contract violations.
///
/// The default has all fields `None`. Drops and configuration outcomes are modeled
/// by [`GroundTruth`]; lies deliberately disagree with its expectations.
#[derive(Clone, Copy, Debug, Default)]
pub struct Faults {
    /// Outcome of every requested rate change; `None` means committed.
    /// Committed and effective-unknown outcomes install the requested rate; the
    /// latter reports no effective bytes. Failed changes keep the old rate.
    /// Partially applied changes use `old / 2 + requested / 2`, rounding each
    /// half down, and report it with bounded confidence. This can yield zero
    /// when both rates are one. The initial boot configuration always commits.
    pub config: Option<ConfigOutcome>,
    /// Drop every nth generated event before the acquisition boundary, counted
    /// in [`DROPPED`]. `None` keeps all events; `Some(1)` drops all events.
    /// `Some(0)` is refused by [`Synthetic::new`]. The ordinal is cumulative
    /// across windows and clock resets, and starts over on restart.
    pub drop_every: Option<u32>,
    /// Deliberate implementation defect for the harness to catch. `None` disables
    /// these defects; [`GroundTruth`] ignores this field.
    pub lie: Option<Lie>,
}

/// Deliberate violation used to test that a consumer or certification harness detects it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lie {
    /// Flip bit zero of the first byte of each raw payload chunk, keeping its
    /// length. Wire framing is performed after corruption; decoded events are unchanged.
    Payload,
    /// Report each requested outcome and effective value while leaving the
    /// generation rate unchanged. Initial boot configuration is unaffected.
    Config,
    /// After restart, return `Poll::Ended` immediately without publishing the
    /// queued boot records. The first boot is unaffected.
    Restart,
    /// Return a window-read error without latching failure or discarding state.
    /// Later polls can resume after a transient tap failure, violating failure
    /// finality. Persistent errors can still fail repeatedly.
    AfterFailure,
}

/// The ground truth of a change from `old` to `req` that concludes `outcome`: the rate in effect after it, and the
/// effective value its Config record reports (empty when unknown).
fn effect(outcome: ConfigOutcome, old: u32, req: u32) -> (u32, Vec<u8>) {
    match outcome {
        ConfigOutcome::Committed => (req, req.to_le_bytes().to_vec()),
        ConfigOutcome::PartiallyApplied => (old / 2 + req / 2, (old / 2 + req / 2).to_le_bytes().to_vec()),
        ConfigOutcome::Failed => (old, old.to_le_bytes().to_vec()),
        ConfigOutcome::EffectiveUnknown => (req, Vec::new()),
    }
}

/// The seeded event generator: one window at a time, its drops counted.
struct Gen {
    rng: u64,
    generated: u64,
    dropped: u64,
}

impl Gen {
    fn new(seed: u64) -> Self {
        Gen { rng: seed | 1, generated: 0, dropped: 0 }
    }

    /// The events of a window starting at tick `start`, `rate` generated and the planted drops removed.
    fn window(&mut self, o: &Options, start: u64, rate: u32) -> Vec<EventCD> {
        let mut events = Vec::with_capacity(rate as usize);
        for _ in 0..rate {
            self.generated += 1;
            if o.faults.drop_every.is_some_and(|k| self.generated % k as u64 == 0) {
                self.dropped += 1;
                continue;
            }
            let r = xorshift(&mut self.rng);
            let (x, y, p) = ((r % SIZE as u64) as u16, ((r >> 16) % SIZE as u64) as u16, ((r >> 32) & 1) as i16);
            events.push(EventCD { x, y, p, t: (start + (r >> 40) % o.window) as i64 });
        }
        events
    }
}

fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

/// A window's events, sorted by tick, as EVT 2.1 words.
fn words(sorted: &[EventCD]) -> io::Result<Vec<u8>> {
    let bad = |e: String| io::Error::new(io::ErrorKind::InvalidData, e);
    let batch = EventBatch::from_columns(
        sorted.iter().map(|e| e.x).collect(),
        sorted.iter().map(|e| e.y).collect(),
        sorted.iter().map(|e| e.t).collect(),
        sorted.iter().map(|e| e.p as u8).collect(),
        Geometry::new(SIZE, SIZE),
    )
    .map_err(|e| bad(format!("{e:?}")))?;
    encode_evt21(&batch.as_slice(), WordOrder::Native).map_err(|e| bad(format!("{e:?}")))
}

/// The first tick of window `w`: ticks count from 0 again at the reset.
fn start(o: &Options, w: u64) -> u64 {
    (w - o.reset_at.filter(|&r| w >= r).unwrap_or(0)) * o.window
}

/// The configuration requests a running source shares with its control handle.
#[derive(Debug, Default)]
struct Requests {
    /// Accepted, not yet started.
    pending: Option<u32>,
    /// A transaction is under way.
    busy: bool,
    /// A window remains in which a request would start.
    open: bool,
}

struct Knob(Mutex<Requests>);

impl Control for Knob {
    fn configure(&self, facility: &str, value: &[u8]) -> Result<(), ConfigError> {
        if facility != RATE {
            return Err(ConfigError::Absent);
        }
        let rate = <[u8; 4]>::try_from(value).map(u32::from_le_bytes).map_err(|_| ConfigError::Invalid)?;
        if !(1..=MAX_RATE).contains(&rate) {
            return Err(ConfigError::Invalid);
        }
        let mut r = self.0.lock().map_err(|_| ConfigError::Ended)?;
        if !r.open {
            return Err(ConfigError::Ended);
        }
        if r.pending.is_some() || r.busy {
            return Err(ConfigError::Busy);
        }
        r.pending = Some(rate);
        Ok(())
    }
}

/// In-memory source of contract packets with deterministic generation and faults.
///
/// Use [`Synthetic::new`] to validate options, then the [`Backend`] trait to poll,
/// stop, restart, or obtain a rate-control handle. Packet data borrow this source
/// until the next mutable operation. Generation allocates a window and packet queue;
/// this type has no fixed scratch-memory budget.
///
/// ```
/// use unievent_backend::{Backend, ConfigError};
/// use unievent_backend_synthetic::{Options, Synthetic, RATE};
/// let mut source = Synthetic::new(Options::default()).unwrap();
/// let control = source.control();
/// control.configure(RATE, &8_u32.to_le_bytes()).unwrap();
/// source.stop();
/// assert_eq!(control.configure(RATE, &8_u32.to_le_bytes()), Err(ConfigError::Ended));
/// ```
pub struct Synthetic {
    o: Options,
    decl: BackendContract<'static>,
    digest: u64,
    gen: Gen,
    /// The order Decoded events are published in, apart from the generator.
    shuffle: u64,
    seq: u64,
    queue: VecDeque<Item>,
    /// The item published last, which an in-process packet borrows.
    current: Option<Item>,
    window: u64,
    done: bool,
    stopped: bool,
    /// A restart that never publishes ([`Lie::Restart`]).
    mute: bool,
    /// The windows of this run: the configured ones, fewer after `stop`.
    limit: u64,
    /// A read failed: nothing more until the restart.
    failed: bool,
    tap: Tap,
    epoch: u64,
    /// Highest tick published in the current epoch.
    progress: Option<u64>,
    /// The last transaction, the rate in effect, and whether the configuration is confirmed.
    t: u64,
    rate: u32,
    confirmed: bool,
    requests: Arc<Knob>,
    /// The transaction under way and the rate it writes.
    attempt: Option<(u64, u32)>,
    raw_offset: u64,
    /// The wire form of the current RawPacket's source offset, which the packet borrows (no frame round trip).
    ext: [u8; 16],
}

struct Item {
    kind: Kind,
    epoch: u64,
    config: ConfigRef,
    ticks: Option<(u64, u64)>,
}

enum Kind {
    Clock(unievent_contract::ClockReason),
    Config { values: [Vec<u8>; 4], outcome: ConfigOutcome, confidence: Certainty },
    Raw { bytes: Vec<u8>, offset: [u8; 8] },
    Trigger(Trigger),
    Aux([u8; 8]),
    Decoded(Vec<EventCD>),
    Reading(Evidence),
    Watermark(u64),
    Heartbeat,
    End,
}

/// Invalid synthetic-source configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SyntheticError {
    /// A window must contain at least one tick.
    Window,
    /// Rate must be within the supported range.
    Rate,
    /// Progress cadence must be positive.
    ProgressEvery,
    /// Maximum packet size must hold each packet kind.
    MaxPacket,
    /// Fault-injection drop cadence must be positive.
    DropEvery,
}
impl core::fmt::Display for SyntheticError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Window => "window is at least 1 tick", Self::Rate => "rate is 1 to MAX_RATE",
            Self::ProgressEvery => "progress_every is at least 1", Self::MaxPacket => "max_packet holds a packet of each kind (256 bytes)",
            Self::DropEvery => "drop_every is at least 1",
        })
    }
}
impl core::error::Error for SyntheticError {}

impl Synthetic {
    /// Validate options and queue the clock and initial configuration records.
    /// No sensor-time window is generated until polling needs one.
    ///
    /// # Errors
    ///
    /// Returns a typed configuration error for zero `window` or `progress_every`, a rate
    /// outside `1..=MAX_RATE`, `max_packet` below 256 bytes, or `drop_every` zero.
    /// Timestamp products and total event counts are not checked here.
    ///
    /// ```
    /// use unievent_backend_synthetic::{Options, Synthetic};
    /// assert!(Synthetic::new(Options { window: 0, ..Options::default() }).is_err());
    /// let source = Synthetic::new(Options { windows: 0, ..Options::default() }).unwrap();
    /// assert_eq!(source.dropped(), (0, 0));
    /// ```
    pub fn new(o: Options) -> Result<Self, SyntheticError> {
        let rule = |ok: bool, what| if ok { Ok(()) } else { Err(what) };
        rule(o.window >= 1, SyntheticError::Window)?;
        rule((1..=MAX_RATE).contains(&o.rate), SyntheticError::Rate)?;
        rule(o.progress_every >= 1, SyntheticError::ProgressEvery)?;
        rule(o.max_packet >= 256, SyntheticError::MaxPacket)?;
        rule(o.faults.drop_every != Some(0), SyntheticError::DropEvery)?;
        let decl = BackendContract {
            identity: Identity { stream: o.stream, boot: o.boot, sensor: "synthetic", serial: None, versions: &[] },
            acquisition: Acquisition {
                boundary: Boundary::SensorWords,
                format: "EVT21",
                preservation: Preservation::ByteExact,
                aux: &[AuxChannel { id: WINDOW_CHANNEL, name: "window", format: "u64 LE window index" }],
            },
            observation: Observation {
                counters: &[Counter { id: DROPPED, cause: cause::PLANTED_DROP, name: "dropped", unit: Unit::Events, bits: 64, saturates: false }],
                blind_spots: &[],
            },
            clock: ClockContract { tick_hz: TICK_HZ, epochs: &["reset"], lateness: Some(o.window - 1), host_stamps: None },
            configuration: &[Facility { name: RATE, confirm: Certainty::Exact, apply: Apply::Interval }],
            resources: Resources {
                max_rate: None,
                scratch: &[],
                bus: "memory",
                memory: "each packet borrows the source until the next poll",
                max_packet: o.max_packet,
            },
            integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
        };
        let requests = Requests { open: o.windows > 0, ..Requests::default() };
        let mut s = Synthetic {
            o,
            decl,
            digest: decl.digest(),
            gen: Gen::new(o.seed),
            shuffle: o.seed.rotate_left(32) | 1,
            seq: 0,
            queue: VecDeque::new(),
            current: None,
            window: 0,
            done: false,
            stopped: false,
            mute: false,
            limit: o.windows,
            failed: false,
            tap: Tap::default(),
            epoch: 1,
            progress: None,
            t: 1,
            rate: o.rate,
            confirmed: true,
            requests: Arc::new(Knob(Mutex::new(requests))),
            attempt: None,
            raw_offset: 0,
            ext: [0; 16],
        };
        // The boot: epoch 1 opens with nothing confirmed, then transaction 1 commits the initial rate.
        s.push(Kind::Clock(unievent_contract::ClockReason::Declared), ConfigRef::Transition(ConfigEpochId(0)), None);
        let v = o.rate.to_le_bytes().to_vec();
        let values = [v.clone(), v.clone(), v.clone(), v];
        s.push(Kind::Config { values, outcome: ConfigOutcome::Committed, confidence: Certainty::Exact }, s.current(), None);
        Ok(s)
    }

    /// Replace the counting hook used before each window is generated.
    /// The hook counts windows, including windows whose events are all dropped.
    /// Replacing it does not transfer earlier counts. Restart retains the hook.
    /// A refused read returns its I/O error from polling and normally fails the boot.
    ///
    /// ```
    /// use std::time::Instant;
    /// use unievent_backend::{Backend, Meter};
    /// use unievent_backend_synthetic::{Options, Synthetic};
    /// let meter = Meter::default();
    /// let mut source = Synthetic::new(Options::default()).unwrap().tapped(meter.tap());
    /// source.poll(Instant::now()).unwrap(); // Boot clock, no window read yet.
    /// assert_eq!(meter.units(), 0);
    /// ```
    pub fn tapped(mut self, tap: Tap) -> Self {
        self.tap = tap;
        self
    }

    /// Return `(dropped, generated)` event counts in the current boot.
    /// Generated includes dropped events. Counts advance for an entire window
    /// when it is queued, before all its packets are polled. Resetting the clock
    /// keeps these counts; restarting the boot clears them.
    ///
    /// ```
    /// use unievent_backend_synthetic::{Options, Synthetic};
    /// let source = Synthetic::new(Options::default()).unwrap();
    /// assert_eq!(source.dropped(), (0, 0));
    /// ```
    pub fn dropped(&self) -> (u64, u64) {
        (self.gen.dropped, self.gen.generated)
    }

    fn current(&self) -> ConfigRef {
        let t = ConfigEpochId(self.t);
        if self.confirmed { ConfigRef::Confirmed(t) } else { ConfigRef::Transition(t) }
    }

    /// The reference of what is published now: the transaction under way, else the last one's state.
    fn reference(&self) -> ConfigRef {
        match self.attempt {
            Some((t, _)) => ConfigRef::Transition(ConfigEpochId(t)),
            None => self.current(),
        }
    }

    fn push(&mut self, kind: Kind, config: ConfigRef, ticks: Option<(u64, u64)>) {
        self.queue.push_back(Item { kind, epoch: self.epoch, config, ticks });
    }

    /// Concludes transaction `t`, which wrote `value`, with `outcome`.
    fn conclude(&mut self, t: u64, value: u32, outcome: ConfigOutcome) {
        let req = value.to_le_bytes().to_vec();
        let (rate, effective) = effect(outcome, self.rate, value);
        let (attempted, confidence, confirmed) = match outcome {
            ConfigOutcome::Committed => (req.clone(), Certainty::Exact, true),
            ConfigOutcome::PartiallyApplied => (req.clone(), Certainty::Bounded, false),
            // Refused before anything was written: the state before it stands.
            ConfigOutcome::Failed => (Vec::new(), Certainty::Bounded, self.confirmed),
            ConfigOutcome::EffectiveUnknown => (req.clone(), Certainty::Unknown, false),
        };
        (self.t, self.confirmed) = (t, confirmed);
        if self.o.faults.lie != Some(Lie::Config) {
            self.rate = rate;
        }
        let values = [req.clone(), req, attempted, effective];
        self.push(Kind::Config { values, outcome, confidence }, self.current(), None);
    }

    /// A counter reading of every event dropped so far.
    fn reading(&mut self, config: ConfigRef) {
        let e = Evidence { counter: DROPPED, cause: cause::PLANTED_DROP, unit: Unit::Events, value: Some(self.gen.dropped), saturated: false, wrapped: false };
        self.push(Kind::Reading(e), config, None);
    }

    /// Queues the packets of the next window; after the last, settles every accepted request, reads the counter a
    /// last time and queues End.
    fn fill(&mut self) -> io::Result<()> {
        let w = self.window;
        let last = w >= self.limit;
        if !last && self.o.reset_at == Some(w) {
            (self.epoch, self.progress) = (self.epoch + 1, None);
            self.push(Kind::Clock(unievent_contract::ClockReason::Reset), self.reference(), None);
        }
        if let Some((t, value)) = self.attempt.take() {
            self.conclude(t, value, self.o.faults.config.unwrap_or(ConfigOutcome::Committed));
        }
        let pending = {
            let mut r = self.requests.0.lock().map_err(|_| io::Error::other("control poisoned"))?;
            r.open = !last && w + 1 < self.limit;
            r.pending.take()
        };
        if last {
            // Accepted, never started: nothing was written.
            if let Some(value) = pending {
                self.conclude(self.t + 1, value, ConfigOutcome::Failed);
            }
            self.requests.0.lock().map_err(|_| io::Error::other("control poisoned"))?.busy = false;
            self.reading(self.current());
            self.push(Kind::End, self.current(), None);
            self.done = true;
            return Ok(());
        }
        self.tap.read(1)?;
        self.window += 1;
        if let Some(value) = pending {
            self.attempt = Some((self.t + 1, value));
        }
        self.requests.0.lock().map_err(|_| io::Error::other("control poisoned"))?.busy = self.attempt.is_some();
        let config = self.reference();

        let start = start(&self.o, w);
        let mut events = self.gen.window(&self.o, start, self.rate);
        let edge = Trigger { t: start, id: 0, value: w % 2 == 0 };
        self.push(Kind::Trigger(edge), config, Some((start, start)));
        self.push(Kind::Aux(w.to_le_bytes()), config, Some((start, start)));
        let mut hi = start;
        if !events.is_empty() {
            let mut sorted = events.clone();
            sorted.sort_by_key(|e| e.t);
            let span = (sorted[0].t as u64, sorted[sorted.len() - 1].t as u64);
            hi = span.1;
            let room = (self.o.max_packet as usize - HEADER - OFFSET_EXT - CRC) & !7;
            for part in words(&sorted)?.chunks(room) {
                let mut bytes = part.to_vec();
                if self.o.faults.lie == Some(Lie::Payload) {
                    bytes[0] ^= 1;
                }
                let offset = self.raw_offset.to_le_bytes();
                self.raw_offset += part.len() as u64;
                self.push(Kind::Raw { bytes, offset }, config, Some(span));
            }
            // Published in shuffled order: within the window, so within the declared lateness bound.
            for i in (1..events.len()).rev() {
                let j = (xorshift(&mut self.shuffle) % (i as u64 + 1)) as usize;
                events.swap(i, j);
            }
            for part in events.chunks((self.o.max_packet as usize - HEADER - CRC) / ENTRY) {
                let lo = part.iter().map(|e| e.t).min().unwrap_or(0) as u64;
                let hi = part.iter().map(|e| e.t).max().unwrap_or(0) as u64;
                self.push(Kind::Decoded(part.to_vec()), config, Some((lo, hi)));
            }
        }
        let progress = self.progress.unwrap_or(0).max(hi);
        self.progress = Some(progress);
        if (w + 1) % self.o.progress_every == 0 {
            self.reading(config);
            let lateness = self.o.window - 1;
            self.push(Kind::Watermark(progress.saturating_sub(lateness)), config, None);
            self.push(Kind::Heartbeat, config, None);
        }
        Ok(())
    }
}

impl Backend<'static> for Synthetic {
    fn contract(&self) -> BackendContract<'static> {
        self.decl
    }

    fn poll(&mut self, _deadline: Instant) -> io::Result<Poll<'_>> {
        if self.failed {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "the source failed; restart it"));
        }
        if self.mute {
            return Ok(Poll::Ended);
        }
        if self.queue.is_empty() && !self.done {
            if let Err(e) = self.fill() {
                if self.o.faults.lie != Some(Lie::AfterFailure) {
                    (self.failed, self.attempt) = (true, None);
                    self.queue.clear();
                    *self.requests.0.lock().map_err(|_| io::Error::other("control poisoned"))? = Requests::default();
                }
                return Err(e);
            }
        }
        let Some(item) = self.queue.pop_front() else { return Ok(Poll::Ended) };
        if !matches!(item.kind, Kind::Heartbeat) {
            self.seq += 1;
        }
        let (seq, integrity) = (self.seq, self.decl.integrity);
        if let Kind::Raw { offset, .. } = &item.kind {
            self.ext = Extensions::source_offset(u64::from_le_bytes(*offset));
        }
        let item = self.current.insert(item);
        let (mut coverage, mut evidence, mut offset) = (Coverage::Packet, (&[][..]).into(), None);
        let record = match &item.kind {
            Kind::Clock(reason) => Record::Clock { wrap_bits: 64, reason: *reason },
            Kind::Config { values: [requested, validated, attempted, effective], outcome, confidence } => Record::Config(Config {
                requested,
                validated,
                attempted,
                effective,
                outcome: *outcome,
                confidence: *confidence,
            }),
            Kind::Raw { bytes, offset: at } => {
                (coverage, offset) = (integrity.raw, Some(at));
                Record::RawPacket(bytes)
            }
            Kind::Trigger(edge) => Record::Trigger(core::slice::from_ref(edge).into()),
            Kind::Aux(data) => Record::Aux { channel: WINDOW_CHANNEL, data },
            Kind::Decoded(events) => {
                coverage = integrity.decoded;
                Record::Decoded(events[..].into())
            }
            Kind::Reading(e) => {
                evidence = core::slice::from_ref(e).into();
                Record::Progress(Progress::Heartbeat)
            }
            Kind::Watermark(tick) => Record::Progress(Progress::Watermark { tick: *tick, lateness: self.o.window - 1 }),
            Kind::Heartbeat => Record::Progress(Progress::Heartbeat),
            Kind::End => Record::End { last_committed_seq: seq - 1, tail: if self.gen.dropped == 0 { Tail::Complete } else { Tail::Uncertain(unievent_core::count::Count::exact(Unit::Events, 0)) } },
        };
        let p = Packet {
            stream: self.o.stream,
            boot: self.o.boot,
            contract: self.digest,
            seq,
            clock_epoch: ClockEpochId(item.epoch),
            tick_hz: TICK_HZ,
            ticks: item.ticks,
            config: item.config,
            coverage,
            evidence,
            extensions: Extensions::NONE,
            record,
        };
        match offset {
            Some(_) => Ok(Poll::Packet(Packet { extensions: Extensions::wire(&self.ext).expect("one source offset is well formed"), ..p })),
            None => Ok(Poll::Packet(p)),
        }
    }

    fn control(&self) -> Arc<dyn Control> {
        self.requests.clone()
    }

    fn finished(&self) -> bool {
        self.done && !self.stopped && !self.failed && !self.mute
    }

    fn stop(&mut self) {
        self.stopped = true;
        self.limit = self.limit.min(self.window);
        if let Ok(mut r) = self.requests.0.lock() {
            r.open = false;
        }
    }

    fn restart(&mut self) -> io::Result<()> {
        let o = Options { boot: BootId(self.o.boot.0.wrapping_add(1)), ..self.o };
        let (requests, tap) = (self.requests.clone(), self.tap.clone());
        *self = Synthetic::new(o).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?.tapped(tap);
        *requests.0.lock().map_err(|_| io::Error::other("control poisoned"))? = Requests { open: o.windows > 0, ..Requests::default() };
        self.requests = requests;
        if let Some(item) = self.queue.front_mut() { item.kind = Kind::Clock(unievent_contract::ClockReason::Restart); }
        self.mute = o.faults.lie == Some(Lie::Restart);
        Ok(())
    }
}
