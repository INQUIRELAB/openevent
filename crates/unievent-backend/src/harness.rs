//! The source harness: [`certify_process`] runs an explicitly serialized job in a fresh, killable process; its
//! worker rebuilds the backend and truth inside that process.
//! [`Checker::check`] drives fresh backends through an uninterrupted run, configuration changes (each also followed by
//! a stop), orderly stops and read failures, each of the last two followed by a restart. Every run is compared with a
//! [`Truth`] computed from the source's options and the harness's own ledger (the requests it made and the units its
//! [`Meter`] counted, which the backend can raise through its [`Tap`] but never set or lower), never from the run's
//! records. The uninterrupted run's frames are then replayed through frame faults. Every backend call runs on the
//! worker under one whole-run deadline, [`Plan::budget`], and each poll also under its own, so a backend call that
//! blocks fails certification instead of hanging it. It never panics on a defect; it returns the first one.
//!
//! - Declaration: counter and channel ids unique and non-zero, causes non-zero, widths 1 to 64, facility names
//!   unique, a lateness bound only with a clock, a packet bound that holds the smallest packet; a request to an
//!   undeclared facility is [`ConfigError::Absent`].
//! - Every run: each packet passes [`Packet::validate`], is admitted as published, encodes to a frame within the
//!   declared `max_packet`, decodes back to itself and is admitted again from the frame with the same verdict:
//!   admitted, no loss witness. A poll returns within [`SLACK`] of its deadline, and one still running past that fails
//!   the run while it blocks. A source silent for [`Plan::idle`] or past [`Plan::stop_after`] packets is stopped, and a
//!   stopped source publishes End within [`Plan::settle`] packets. A configuration case the run never reaches fails.
//! - End: the last packet is End committing every seq before it. Its tail matches the independently computed
//!   [`Expected::tail`], or defaults to Complete unless [`Expected::withheld`] requires uncertain bytes; the source then
//!   polls Ended three times: once more, after the plan's requests, each of which it refuses, and after a stop.
//! - Against the truth: a run that ended on its own carries everything the truth configures; a stopped run everything
//!   the meter counted up to End; a failed run a prefix of what the meter counted. That is: the RawPacket payloads,
//!   placed at their extents from byte 0, are the truth's bytes; every event tick the truth finds in an extent lies in
//!   that packet's span; the Decoded events are the truth's; the Config records carry the truth's outcomes and
//!   effective values; each counter's last reading before End is the truth's.
//! - Frame faults on the uninterrupted run's frames, one at a time at every position: the frame lost, swapped with
//!   the next, or truncated (every proper prefix fails decode, so it counts as lost). The prediction comes from the
//!   delivery order alone: the next packet admitted names the seqs missing just before it, and a RawPacket the source
//!   bytes missing before its extent; a packet at or below the last admitted seq is refused `Behind` (a bare
//!   heartbeat only below it); every packet after an admitted End is refused `End`.
//! - Read failures: the meter fails one read at each count the uninterrupted run passed. A boot may count its units in
//!   other packets than the uninterrupted run did (a live device's first frame can be empty and publish nothing), so
//!   the run may go to twice [`Plan::stop_after`] to reach the failure. The source reports it as a failed poll; three more polls publish nothing, though the hook works again; the plan's requests are refused. The
//!   restart is a new boot whose run meets every rule above and ends as the uninterrupted run did, with data; a stale
//!   frame of the old boot is refused `Source` in it.
//! - A source with a device layer is counted at the harness's [`Counted`] adapter between the layer and the backend
//!   ([`Stimulus`]), never from the backend's own report.
//! - Orderly stops after 1, n/3 and 2n/3 packets: the source ends within the settle bound with everything it read;
//!   a restart then gives a run that ends as the uninterrupted run did.

mod process;
pub use process::{certify_process, certify_worker, ProcessJob, ProcessError};
#[cfg(feature = "seam")]
pub use process::certify_worker_with_clock;
pub mod clock;

use crate::{Backend, ConfigError, Meter, Poll, Tap};
use std::collections::BTreeSet;
use std::io;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};
use unievent_contract::{
    Admission, BackendContract, ByteWitness, ConfigOutcome, Packet, Progress, Record, StreamTail as Tail, Verdict, Violation, WireError,
};
use unievent_core::{BootId, EventCD, Unit};

/// What a device layer's [`Stimulus::advance`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Delivered {
    /// A unit is held: [`Stimulus::held`] lends it until the next advance.
    Unit,
    /// Nothing arrived by the deadline.
    Pending,
    /// A finite device (a fake, a recording) has nothing more; a live device never says so.
    Finished,
}

/// The stimulus a device layer hands its backend, one unit (a frame, a buffer) at a time. The backend sees it only
/// through this trait, so the harness can stand a [`Counted`] adapter between the two.
pub trait Stimulus {
    /// What the device says about a unit besides its bytes.
    type Meta: Copy;
    /// Releases the unit held, then takes the next one, waiting until `deadline` at most.
    fn advance(&mut self, deadline: Instant) -> io::Result<Delivered>;
    /// The unit taken by the last advance that returned [`Delivered::Unit`].
    fn held(&self) -> Option<(&[u8], Self::Meta)>;
    /// The whole buffer the held unit lies in, from the unit's first byte, when the unit is only the part of it the
    /// device declared filled (a V4L2 buffer's `bytesused`): for the source's own accounting of what the buffer may
    /// hold beyond the unit, never handed across or counted as stimulus. `None` when the unit is the whole buffer.
    fn allocation(&self) -> Option<&[u8]> {
        None
    }
}

/// What a device layer does besides stimulus (its registers, a restart), as the layer declares it: a view with no
/// way to take a unit, so acquisition through a [`Counted`] adapter never passes around it.
pub trait Controls {
    type Ops: ?Sized;
    fn controls(&mut self) -> &mut Self::Ops;
}

/// The taps attached to a live [`Counted`] adapter, by address: one adapter per tap.
static ATTACHED: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());

/// The harness's stimulus adapter: it stands between a device layer and the backend and counts each unit's bytes
/// through its [`Tap`] as the device hands the unit across. The backend is given the adapter as its device and never
/// the tap, and reaches the layer's other operations only through [`Controls`], so acquisition is counted where it
/// happens, not where the backend reports it (B5). A unit whose count fails is not handed across: the advance fails
/// and nothing is held. A tap counts at one adapter at a time: a second adapter on a tap already attached (one nested
/// in the other, say) fails every advance instead of counting the units twice.
pub struct Counted<S> {
    inner: S,
    tap: Tap,
    refused: bool,
    attached: bool,
}

impl<S> Counted<S> {
    pub fn new(inner: S, tap: Tap) -> Self {
        let attached = ATTACHED.lock().unwrap_or_else(PoisonError::into_inner).insert(Arc::as_ptr(&tap.0) as usize);
        Counted { inner, tap, refused: false, attached }
    }
}

impl<S: Controls> Counted<S> {
    /// The device layer's operations that are not stimulus.
    pub fn controls(&mut self) -> &mut S::Ops {
        self.inner.controls()
    }
}

impl<S> Drop for Counted<S> {
    fn drop(&mut self) {
        if self.attached {
            ATTACHED.lock().unwrap_or_else(PoisonError::into_inner).remove(&(Arc::as_ptr(&self.tap.0) as usize));
        }
    }
}

impl<S: Stimulus> Stimulus for Counted<S> {
    type Meta = S::Meta;

    fn advance(&mut self, deadline: Instant) -> io::Result<Delivered> {
        self.refused = true;
        if !self.attached {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "the tap already counts at another adapter"));
        }
        let got = self.inner.advance(deadline)?;
        if got == Delivered::Unit {
            let units = self.inner.held().map_or(0, |(b, _)| b.len() as u64);
            self.tap.read(units)?;
        }
        self.refused = false;
        Ok(got)
    }

    fn held(&self) -> Option<(&[u8], S::Meta)> {
        if self.refused {
            return None;
        }
        self.inner.held()
    }

    fn allocation(&self) -> Option<&[u8]> {
        if self.refused {
            return None;
        }
        self.inner.allocation()
    }
}

/// A configuration change the harness requests after `after` packets of a run.
#[derive(Clone, Debug)]
pub struct ConfigCase {
    pub after: usize,
    pub facility: &'static str,
    pub value: Vec<u8>,
}

/// A request the source accepted, with the units the meter had counted in its boot when the harness made it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub facility: &'static str,
    pub value: Vec<u8>,
    pub at: u64,
}

/// What a run must carry.
#[derive(Clone, Debug, Default)]
pub struct Expected {
    /// The bytes at the acquisition boundary, from byte 0.
    pub bytes: Vec<u8>,
    /// `(offset, tick)`: each event or trigger tick the bytes carry, at the offset of its word.
    pub ticks: Vec<(u64, u64)>,
    /// The Decoded events, in any order.
    pub decoded: Vec<EventCD>,
    /// Every Config record of the run in order: its outcome and effective value.
    pub configs: Vec<(ConfigOutcome, Vec<u8>)>,
    /// `(counter, value)`: the last reading of each before End.
    pub counters: Vec<(u16, u64)>,
    /// An exact expected End claim, computed from options and the harness ledger. `None` preserves the
    /// default: Complete with no withheld bytes, or an uncertain byte count containing `withheld`.
    /// Even an explicit claim must account for any positive `withheld` byte count.
    pub tail: Option<Tail>,
    /// Bytes the source holds back as possibly lost (it received them and cannot publish them as data). Positive: its
    /// End carries an uncertain tail of bytes that contains it. Zero defaults to Complete unless `tail` says otherwise.
    pub withheld: u64,
}

/// What a source publishes, from its options and the harness's ledger alone.
pub trait Truth {
    /// What a run carries once the meter has counted `units` units (windows, bytes) in its boot, or, for `None`, a run
    /// that ended on its own, given the requests the source accepted.
    fn expect(&self, units: Option<u64>, requests: &[Request]) -> Result<Expected, String>;
}

/// The runs [`certify_process`] makes, and its bounds.
#[derive(Clone, Debug)]
pub struct Plan {
    /// Per case, a run, then the same run stopped right after the request and 8 packets later.
    pub configs: Vec<ConfigCase>,
    /// Packets after which the harness stops a source that has not ended.
    pub stop_after: usize,
    /// The longest silence before the harness stops the source.
    pub idle: Duration,
    /// Packets a stopped source may publish before its End.
    pub settle: usize,
    /// How long one poll may wait.
    pub poll: Duration,
    /// How long the whole certification may take, every backend call included.
    pub budget: Duration,
}

impl Default for Plan {
    fn default() -> Self {
        Plan { configs: Vec::new(), stop_after: 1 << 16, idle: Duration::from_secs(1), settle: 32, poll: Duration::from_millis(20), budget: Duration::from_secs(600) }
    }
}

/// What [`certify_process`] checked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// Packets in the uninterrupted run.
    pub packets: usize,
    /// Runs with one injected fault, failure, configuration or stop.
    pub faults: usize,
    /// Verdicts compared, over every run.
    pub verdicts: usize,
    /// Polls of the uninterrupted run that returned Pending.
    pub pending: usize,
}

/// A facility name no source declares.
const UNDECLARED: &str = "\u{0}undeclared";
/// The smallest packet: the fixed header and the CRC.
const SMALLEST: u32 = 84;
/// How far a poll may return past its deadline.
pub const SLACK: Duration = Duration::from_millis(100);

/// The backend call under way on the worker: what it is for, and a poll's deadline.
type Watch = Arc<Mutex<Option<(String, Option<Instant>)>>>;

/// How a recorded run ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum How {
    /// End, on the source's own.
    Ended,
    /// End after the harness stopped the source; `idle` when silence made it.
    Stopped { idle: bool },
    /// A poll failed.
    Failed,
}

/// One recorded run: its frames, the requests the source accepted, the meter's count in the boot after each packet
/// and at the end.
struct Run {
    frames: Vec<Vec<u8>>,
    requests: Vec<Request>,
    end: How,
    pending: usize,
    marks: Vec<u64>,
    units: u64,
}

impl Run {
    fn packets(&self) -> impl Iterator<Item = Packet<'_>> {
        self.frames.iter().filter_map(|f| Packet::decode(f).ok())
    }
    fn boot(&self) -> Option<BootId> {
        self.packets().next().map(|p| p.boot)
    }
    fn data(&self) -> bool {
        self.packets().any(|p| matches!(p.record, Record::RawPacket(_) | Record::Decoded(_)))
    }
}

/// The checks of one certification, handed to its job inside the child worker.
///
/// The legacy closure API is intentionally unavailable: arbitrary captured closures cannot be killed safely.
/// ```compile_fail
/// use unievent_backend::harness::certify;
/// ```
/// ```compile_fail
/// use unievent_backend::harness::certify_in_thread;
/// ```
pub struct Checker {
    plan: Plan,
    watch: Watch,
}

impl Checker {
    /// Runs every check on fresh backends from `make`, each reporting its reads through the hook it is given, against
    /// `truth`.
    pub fn check<'d, B: Backend<'d>>(&self, make: impl Fn(Tap) -> B, truth: &impl Truth) -> Result<Report, String> {
        checks(&make, truth, &self.plan, &self.watch)
    }
}

fn checks<'d, B: Backend<'d>>(make: &impl Fn(Tap) -> B, truth: &impl Truth, plan: &Plan, watch: &Watch) -> Result<Report, String> {
    let meter = Meter::default();
    let mut b = make(meter.tap());
    let decl = watched(watch, "declaration: contract()", None, || b.contract());
    declaration(&decl)?;
    let r = watched(watch, "a request to an undeclared facility", None, || b.control().configure(UNDECLARED, b""));
    if r != Err(ConfigError::Absent) {
        return Err(format!("a request to an undeclared facility returned {r:?}, not Absent"));
    }
    let what = "uninterrupted run";
    let run = record(&mut b, &meter, 0, &[], None, plan, watch, what)?;
    finished(&mut b, &run, plan, watch, what)?;
    against(&run, truth, what)?;
    let (frames, n) = (&run.frames, run.frames.len());
    let mut report = Report { packets: n, faults: 0, verdicts: 2 * n, pending: run.pending };

    // Transport faults, one per run, at every position.
    for i in 0..n {
        let lost: Vec<usize> = (0..n).filter(|&j| j != i).collect();
        report.verdicts += faulted(&decl, frames, &lost, |_| None, &format!("frame {i} lost"))?;
        if i + 1 < n {
            let swapped: Vec<usize> = (0..n).map(|j| if j == i { i + 1 } else if j == i + 1 { i } else { j }).collect();
            report.verdicts += faulted(&decl, frames, &swapped, |_| None, &format!("frames {i} and {} swapped", i + 1))?;
        }
        if let Some(len) = (0..frames[i].len()).find(|&len| Packet::decode(&frames[i][..len]).is_ok()) {
            return Err(format!("frame {i} truncated to {len} of {} bytes decodes", frames[i].len()));
        }
        let all: Vec<usize> = (0..n).collect();
        let half = frames[i].len() / 2;
        report.verdicts += faulted(&decl, frames, &all, |j| (j == i).then_some(half), &format!("frame {i} truncated"))?;
        report.faults += 2 + (i + 1 < n) as usize;
    }

    // Configuration changes, alone and with a stop while the change is pending or under way.
    for c in &plan.configs {
        for stop in [None, Some(c.after), Some(c.after + 8)].into_iter().filter(|s| s.map_or(true, |k| k + 1 < n)) {
            let what = format!("configuration {:?} = {:?} after {} packets, stop {stop:?}", c.facility, c.value, c.after);
            let meter = Meter::default();
            let mut b = make(meter.tap());
            let run = record(&mut b, &meter, 0, std::slice::from_ref(c), stop, plan, watch, &what)?;
            if stop.is_some() && run.end != (How::Stopped { idle: false }) {
                return Err(format!("{what}: the run ended {:?}", run.end));
            }
            finished(&mut b, &run, plan, watch, &what)?;
            against(&run, truth, &what)?;
            (report.faults, report.verdicts) = (report.faults + 1, report.verdicts + 2 * run.frames.len());
        }
    }

    // Orderly stops: the source settles and ends with everything it read; a restart gives the whole source again.
    for k in BTreeSet::from([1, n / 3, 2 * n / 3]).into_iter().filter(|&k| k > 0 && k + 1 < n) {
        let what = format!("stop after {k} packets");
        let meter = Meter::default();
        let mut b = make(meter.tap());
        let stopped = record(&mut b, &meter, 0, &[], Some(k), plan, watch, &what)?;
        if stopped.end != (How::Stopped { idle: false }) {
            return Err(format!("{what}: the run ended {:?}", stopped.end));
        }
        finished(&mut b, &stopped, plan, watch, &what)?;
        against(&stopped, truth, &what)?;
        let after = restarted(&mut b, &meter, &stopped, &run, plan, watch, truth, &what)?;
        (report.faults, report.verdicts) = (report.faults + 1, report.verdicts + 2 * (stopped.frames.len() + after.frames.len()));
    }

    // A read failure at every count the uninterrupted run passed, then the restart.
    for at in run.marks.iter().copied().filter(|&u| u < run.units).collect::<BTreeSet<_>>() {
        let what = format!("read failure past unit {at}");
        let meter = Meter::default();
        meter.fail_at(at);
        let mut b = make(meter.tap());
        let reach = Plan { stop_after: 2 * plan.stop_after, ..plan.clone() };
        let before = record(&mut b, &meter, 0, &[], None, &reach, watch, &what)?;
        if before.end != How::Failed {
            return Err(format!("{what}: the run ended {:?}, the failure unreported", before.end));
        }
        against(&before, truth, &what)?;
        for i in 0..3 {
            if let Ok(Poll::Packet(p)) = poll(&mut b, plan, watch, &what)? {
                return Err(format!("{what}: poll {i} after the failure published {p:?}"));
            }
        }
        for c in &plan.configs {
            if watched(watch, &format!("{what}: configure {:?}", c.facility), None, || b.control().configure(c.facility, &c.value)).is_ok() {
                return Err(format!("{what}: a request for {:?} after the failure was accepted", c.facility));
            }
        }
        let after = restarted(&mut b, &meter, &before, &run, plan, watch, truth, &what)?;
        let decl = watched(watch, &format!("{what}, restarted: contract()"), None, || b.contract());
        let mut a = Admission::new(&decl);
        for p in after.packets().take(3) {
            a.admit(&p);
        }
        if let Some(stale) = before.frames.last() {
            let stale = Packet::decode(stale).map_err(|e| format!("{what}: {e:?}"))?;
            let v = a.admit(&stale);
            if v != Verdict::Refused(Violation::Source) {
                return Err(format!("{what}, restarted: a stale frame of the old boot got {v:?} in the new boot"));
            }
        }
        report.faults += 1;
        report.verdicts += 2 * (before.frames.len() + after.frames.len()) + 1;
    }
    Ok(report)
}

/// Restarts `b` after `before` (a stop or a failure), its boot counted from the meter's count before the restart: a
/// new boot whose run ends as the uninterrupted `run` did, with data when it had data, and meets every rule against
/// the truth.
#[allow(clippy::too_many_arguments)]
fn restarted<'d, B: Backend<'d>>(
    b: &mut B,
    meter: &Meter,
    before: &Run,
    run: &Run,
    plan: &Plan,
    watch: &Watch,
    truth: &impl Truth,
    what: &str,
) -> Result<Run, String> {
    let base = meter.units();
    watched(watch, &format!("{what}: restart"), None, || b.restart()).map_err(|e| format!("{what}: restart failed: {e}"))?;
    let what = format!("{what}, restarted");
    if Some(watched(watch, &format!("{what}: contract()"), None, || b.contract()).identity.boot) == before.boot() {
        return Err(format!("{what}: the restart kept the boot"));
    }
    let after = record(b, meter, base, &[], None, plan, watch, &what)?;
    if after.end != run.end || after.data() != run.data() {
        return Err(format!("{what}: ended {:?}, data {}; the uninterrupted run ended {:?}, data {}", after.end, after.data(), run.end, run.data()));
    }
    finished(b, &after, plan, watch, &what)?;
    against(&after, truth, &what)?;
    Ok(after)
}

/// The declaration rules no admission sees.
pub fn declaration(c: &BackendContract) -> Result<(), String> {
    let rule = |ok: bool, what: &str| if ok { Ok(()) } else { Err(format!("declaration: {what}")) };
    rule(!c.identity.sensor.is_empty() && !c.acquisition.format.is_empty(), "sensor and format are named")?;
    let mut ids = BTreeSet::new();
    for k in c.observation.counters {
        rule(k.id != 0 && ids.insert(k.id), "counter ids are unique and never 0")?;
        rule(unievent_contract::cause::registered(k.cause) && (1..=64).contains(&k.bits) && !k.name.is_empty(), "counters have a cause, 1 to 64 bits, a name")?;
    }
    let mut ids = BTreeSet::new();
    for a in c.acquisition.aux {
        rule(a.id != 0 && ids.insert(a.id), "aux channel ids are unique and never 0")?;
    }
    let mut names = BTreeSet::new();
    for f in c.configuration {
        rule(!f.name.is_empty() && names.insert(f.name), "facility names are unique")?;
    }
    rule(c.clock.lateness.is_none() || c.clock.tick_hz != 0, "a lateness bound needs a clock")?;
    rule(c.resources.max_packet >= SMALLEST, "max_packet holds the smallest packet")
}

/// One backend call under the watchdog: the worker posts it, with a poll's deadline, before the call and clears it
/// after.
fn watched<R>(watch: &Watch, what: &str, deadline: Option<Instant>, call: impl FnOnce() -> R) -> R {
    *watch.lock().unwrap_or_else(PoisonError::into_inner) = Some((what.to_owned(), deadline));
    let r = call();
    *watch.lock().unwrap_or_else(PoisonError::into_inner) = None;
    r
}

/// One poll under the watchdog, with its own deadline.
fn poll<'b, 'd, B: Backend<'d>>(b: &'b mut B, plan: &Plan, watch: &Watch, what: &str) -> Result<io::Result<Poll<'b>>, String> {
    let deadline = clock::now() + plan.poll;
    let r = watched(watch, what, Some(deadline), move || b.poll(deadline));
    if clock::now() > deadline + SLACK {
        return Err(format!("{what}: a poll returned more than {SLACK:?} past its deadline"));
    }
    Ok(r)
}

/// Drives the source until it ends or fails, its reads counted from the meter's count `base`, requesting `configs` after their `after` packets and stopping it after
/// `stop` packets or past the plan's bounds. Each packet is validated, admitted as published, carried within the
/// declared bound, read back equal and admitted again from its frame: both verdicts admitted, no loss witness.
#[allow(clippy::too_many_arguments)]
fn record<'d, B: Backend<'d>>(
    b: &mut B,
    meter: &Meter,
    base: u64,
    configs: &[ConfigCase],
    stop: Option<usize>,
    plan: &Plan,
    watch: &Watch,
    what: &str,
) -> Result<Run, String> {
    let decl = watched(watch, &format!("{what}: contract()"), None, || b.contract());
    let control = watched(watch, &format!("{what}: control()"), None, || b.control());
    let bound = decl.resources.max_packet as usize;
    let (mut live, mut wire) = (Admission::new(&decl), Admission::new(&decl));
    let mut run = Run { frames: Vec::new(), requests: Vec::new(), end: How::Ended, pending: 0, marks: Vec::new(), units: 0 };
    let (mut asked, mut stopped, mut heard) = (0, None::<usize>, clock::now());
    run.end = loop {
        let i = run.frames.len();
        while let Some(c) = configs.get(asked).filter(|c| c.after == i) {
            watched(watch, &format!("{what}: configure {:?}", c.facility), None, || control.configure(c.facility, &c.value))
                .map_err(|e| format!("{what}: configuration {:?} refused: {e:?}", c.facility))?;
            run.requests.push(Request { facility: c.facility, value: c.value.clone(), at: meter.units() - base });
            asked += 1;
        }
        let idle = clock::now().saturating_duration_since(heard) > plan.idle;
        match stopped {
            None if stop == Some(i) || i >= plan.stop_after || idle => {
                watched(watch, &format!("{what}: stop after {i} packets"), None, || b.stop());
                run.end = How::Stopped { idle: stop != Some(i) && i < plan.stop_after };
                (stopped, heard) = (Some(i), clock::now());
            }
            Some(at) if i > at + plan.settle => return Err(format!("{what}: no End within {} packets of the stop", plan.settle)),
            Some(_) if idle => return Err(format!("{what}: no End within {:?} of the stop", plan.idle)),
            _ => {}
        }
        let p = match poll(b, plan, watch, &format!("{what}: packet {i}"))? {
            Err(_) => break How::Failed,
            Ok(Poll::Pending) => {
                run.pending += 1;
                continue;
            }
            Ok(Poll::Ended) => break run.end,
            Ok(Poll::Packet(p)) => p,
        };
        heard = clock::now();
        p.validate().map_err(|e| format!("{what}: packet {i} fails validate ({e:?}): {p:?}"))?;
        let published = live.admit(&p);
        let len = match p.encode(&mut []) {
            Err(WireError::TooShort { needed }) => needed,
            r => return Err(format!("{what}: packet {i}: sizing returned {r:?}")),
        };
        if len > bound {
            return Err(format!("{what}: packet {i}: a frame of {len} bytes exceeds max_packet {bound}"));
        }
        let mut f = vec![0; len];
        p.encode(&mut f).map_err(|e| format!("{what}: packet {i}: encode {e:?}"))?;
        let back = Packet::decode(&f).map_err(|e| format!("{what}: packet {i}: decode {e:?}"))?;
        if back != p {
            return Err(format!("{what}: packet {i} does not survive the wire: {p:?}"));
        }
        let carried = wire.admit(&back);
        if published != carried {
            return Err(format!("{what}: packet {i} admitted {published:?} as published, {carried:?} from its frame: {p:?}"));
        }
        if carried != (Verdict::Admitted { lost: None, bytes: None }) {
            return Err(format!("{what}: packet {i} got {carried:?}: {p:?}"));
        }
        run.frames.push(f);
        run.marks.push(meter.units() - base);
        // The settle allowance counts packets before End; finished() checks the following polls.
        if matches!(p.record, Record::End { .. }) {
            break run.end;
        }
    };
    if let Some(c) = configs.get(asked) {
        return Err(format!("{what}: the case after {} packets never ran; the run published {}", c.after, run.frames.len()));
    }
    run.units = meter.units() - base;
    Ok(run)
}

/// The run's last packet is End committing every seq before it (its tail is judged against the truth, by
/// [`against`]); the source then polls Ended once more, after the plan's requests, each of which it refuses, and after
/// a stop.
fn finished<'d, B: Backend<'d>>(b: &mut B, run: &Run, plan: &Plan, watch: &Watch, what: &str) -> Result<(), String> {
    match run.frames.last().map(|f| Packet::decode(f).map(|p| (p.seq, p.record))) {
        Some(Ok((seq, Record::End { last_committed_seq, .. }))) if last_committed_seq + 1 == seq => {}
        last => return Err(format!("{what}: the run does not end with End committing every seq before it: {last:?}")),
    }
    for step in ["polled again", "asked to configure", "stopped"] {
        match step {
            "stopped" => watched(watch, &format!("{what}: stop after End"), None, || b.stop()),
            "asked to configure" => {
                for c in &plan.configs {
                    if watched(watch, &format!("{what}: configure {:?} after End", c.facility), None, || b.control().configure(c.facility, &c.value)).is_ok() {
                        return Err(format!("{what}: a request for {:?} after End was accepted", c.facility));
                    }
                }
            }
            _ => {}
        }
        let r = poll(b, plan, watch, &format!("{what}: after End"))?;
        if !matches!(r, Ok(Poll::Ended)) {
            return Err(format!("{what}: after End, {step}, the source polls {r:?}, not Ended"));
        }
    }
    Ok(())
}

/// The run against the truth: all of it for a run that ended on its own, everything the meter counted for a stopped
/// run, a prefix of that for a failed run.
fn against(run: &Run, truth: &impl Truth, what: &str) -> Result<(), String> {
    let packets: Vec<Packet> = run.packets().collect();
    let units = (run.end != How::Ended).then_some(run.units);
    let want = truth.expect(units, &run.requests).map_err(|e| format!("{what}: truth: {e}"))?;
    let whole = run.end != How::Failed;

    // Decoded events: as a multiset, all of the truth's in a whole run.
    let key = |e: &EventCD| (e.t, e.x, e.y, e.p);
    let mut left: Vec<EventCD> = want.decoded.clone();
    left.sort_by_key(key);
    for p in &packets {
        let Record::Decoded(e) = p.record else { continue };
        for ev in e.iter() {
            match left.binary_search_by_key(&key(&ev), key) {
                Ok(at) => drop(left.remove(at)),
                Err(_) => return Err(format!("{what}: seq {}: decoded event {ev:?} is not in the truth", p.seq)),
            }
        }
    }
    if whole && !left.is_empty() {
        return Err(format!("{what}: decoded events: {} of the truth's never published", left.len()));
    }

    // Payload bytes, placed at their extents.
    let mut placed: Vec<u8> = Vec::new();
    for p in &packets {
        let Record::RawPacket(b) = p.record else { continue };
        let r = p.source_bytes().ok_or_else(|| format!("{what}: seq {}: a RawPacket without its extent", p.seq))?;
        if r.start != placed.len() as u64 {
            return Err(format!("{what}: seq {}: extent {r:?} does not follow byte {}", p.seq, placed.len()));
        }
        placed.extend_from_slice(b);
        let outside = want.ticks.iter().find(|(at, t)| r.contains(at) && p.ticks.is_some_and(|(lo, hi)| !(lo..=hi).contains(t)));
        if let Some((at, t)) = outside {
            return Err(format!("{what}: seq {}: tick {t} of the word at byte {at} lies outside the span {:?}", p.seq, p.ticks));
        }
    }
    let differs = placed.iter().zip(&want.bytes).position(|(a, b)| a != b);
    if let Some(at) = differs.or((placed.len() > want.bytes.len()).then_some(want.bytes.len())) {
        return Err(format!("{what}: payload bytes differ from the truth at byte {at}"));
    }
    if whole && placed.len() != want.bytes.len() {
        return Err(format!("{what}: payload bytes: {} carried of the truth's {}", placed.len(), want.bytes.len()));
    }

    // Configuration: every Config record, all of them once End is published.
    let ended = matches!(packets.last().map(|p| p.record), Some(Record::End { .. }));
    let configs: Vec<(ConfigOutcome, Vec<u8>)> =
        packets.iter().filter_map(|p| if let Record::Config(c) = p.record { Some((c.outcome, c.effective.to_vec())) } else { None }).collect();
    if !want.configs.starts_with(&configs) || (ended && configs.len() != want.configs.len()) {
        return Err(format!("{what}: configuration outcomes and effective values {configs:?}, the truth {:?}", want.configs));
    }

    // End must match the independent claim, retaining the existing withheld-byte obligation in both paths.
    if ended {
        let tail = packets.last().and_then(|p| if let Record::End { tail, .. } = p.record { Some(tail) } else { None });
        let told = match want.tail {
            Some(expected) => Some(expected) == tail && (want.withheld == 0 || matches!(tail, Some(Tail::Uncertain(c)) if c.unit() == Unit::Bytes && c.contains(want.withheld))),
            None => match tail {
                Some(Tail::Complete) => want.withheld == 0,
                Some(Tail::Uncertain(c)) => want.withheld > 0 && c.unit() == Unit::Bytes && c.contains(want.withheld),
                None => false,
            },
        };
        if !told {
            return Err(format!("{what}: End's tail is {tail:?}, the truth expects {:?} and withheld {} bytes", want.tail, want.withheld));
        }
    }

    // Counters: the last reading before End.
    for &(id, value) in want.counters.iter().filter(|_| ended) {
        let last = packets.iter().flat_map(|p| p.evidence.iter()).filter(|e| e.counter == id).last().and_then(|e| e.value);
        if last != Some(value) {
            return Err(format!("{what}: counter {id} last read {last:?} before End, the truth {value}"));
        }
    }
    Ok(())
}

/// Delivers `frames` in the order `order` gives, frame `j` cut to `cut(j)` bytes when it says so, and compares each
/// verdict with the prediction; an undecodable frame is lost to admission.
fn faulted(
    decl: &BackendContract,
    frames: &[Vec<u8>],
    order: &[usize],
    cut: impl Fn(usize) -> Option<usize>,
    what: &str,
) -> Result<usize, String> {
    let (mut a, mut want, mut n) = (Admission::new(decl), Predict::default(), 0);
    for &j in order {
        let f = &frames[j][..cut(j).unwrap_or(frames[j].len())];
        let Ok(p) = Packet::decode(f) else { continue };
        let (got, expect) = (a.admit(&p), want.next(&p));
        if got != expect {
            return Err(format!("{what}: packet {j} got {got:?}, the fault predicts {expect:?}: {p:?}"));
        }
        n += 1;
    }
    Ok(n)
}

/// The verdicts a delivery order predicts for the packets of a run that passed every check above, from their seqs,
/// extents and End alone.
#[derive(Default)]
struct Predict {
    seq: u64,
    end: u64,
    unplaced: bool,
    ended: bool,
}

impl Predict {
    fn next(&mut self, p: &Packet) -> Verdict {
        let bare = p.record == Record::Progress(Progress::Heartbeat) && p.evidence.is_empty() && p.extensions.is_empty();
        if self.ended {
            return Verdict::Refused(Violation::End);
        }
        if p.seq < self.seq || (p.seq == self.seq && !bare) {
            return Verdict::Refused(Violation::Behind);
        }
        let first = self.seq + 1;
        let last = if bare { p.seq } else { p.seq - 1 };
        let lost = (last >= first).then_some((first, last));
        self.seq = p.seq;
        self.ended = matches!(p.record, Record::End { .. });
        let mut bytes = None;
        if let Record::RawPacket(_) = p.record {
            match p.source_bytes() {
                None => self.unplaced = true,
                Some(r) if r.start < self.end => {
                    bytes = Some(ByteWitness::Overlap { start: r.start, end: self.end });
                    self.end = self.end.max(r.end);
                }
                Some(r) => {
                    if r.start > self.end && !self.unplaced {
                        bytes = Some(ByteWitness::Missing { start: self.end, end: r.start });
                    }
                    (self.unplaced, self.end) = (false, r.end);
                }
            }
        }
        Verdict::Admitted { lost, bytes }
    }
}

#[cfg(test)]
#[path = "harness/stop_tests.rs"]
mod stop_tests;
