//! A device layer for tests: recorded frames served in order over an emulated register file, with planted faults (a
//! write ignored or refused, a register unreadable, the filter's init never done, a frame lost, the device gone or
//! silent). [`FrameTruth`] is what a run over it must carry, from the frames alone, read by [`judge`] from the rule
//! genx320 publishes by, never by calling the SDK.

use crate::device::{Device, Ops, ENODEV};
use crate::tx::INIT;
use std::collections::BTreeMap;
use std::io;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;
use unievent_backend::harness::{Controls, Delivered, Expected, Request, Stimulus, Truth};
use unievent_capture::replay::ReplaySource;
use unievent_capture::{FrameMeta, FrameSource, SourceGuarantees};
use unievent_core::{Sink, Timestamp};
use unievent_evt::{Decoder, Evt21Decoder, TimeBase};

/// One recorded frame: the buffer's bytes and what the driver said about it.
pub type Recorded = (Vec<u8>, FrameMeta);

/// Planted faults.
#[derive(Clone, Copy, Debug, Default)]
pub struct FakeFaults {
    /// Writes to this register succeed and change nothing: the change is applied in part, silently.
    pub ignore_writes: Option<u16>,
    /// Writes to this register fail: the sequence stops there.
    pub refuse_writes: Option<u16>,
    /// Reads of this register fail.
    pub unreadable: Option<u16>,
    /// Reads of this register fail once anything has been written.
    pub goes_unreadable: Option<u16>,
    /// Reads of this register fail `ENODEV`: the device left.
    pub lost_reads: Option<u16>,
    /// The register faults above act only once this many writes have succeeded (0: from the start).
    pub after_writes: usize,
    /// The filter's init-done flag is never set.
    pub stuck_init: bool,
    /// This frame (index into the frames) is never delivered and its sequence number is skipped.
    pub lose: Option<usize>,
    /// After this many frames in a boot, every advance fails `ENODEV`.
    pub vanish_after: Option<usize>,
    /// After this many frames in a boot, nothing arrives: each advance waits for its deadline.
    pub stall_after: Option<usize>,
    /// Every register access takes this long (a slow or stuck I2C bus).
    pub slow_bus: Option<std::time::Duration>,
}

pub struct FakeDevice {
    frames: Arc<[Recorded]>,
    faults: FakeFaults,
    /// The frame a restart serves from.
    restart_from: usize,
    next: usize,
    held: Option<usize>,
    boot_frames: usize,
    now: i64,
    regs: Arc<Mutex<BTreeMap<u16, u32>>>,
    /// The register file's state and faults, shared with the bus handle ([`FakeDevice::on_control_thread`]).
    bus: Arc<Mutex<FakeRegs>>,
    clock: Arc<std::sync::atomic::AtomicI64>,
    split: bool,
    cleared: bool,
    declared: SourceGuarantees,
    identity: crate::device::DeviceIdentity,
    log: Arc<Mutex<BusLog>>,
    on_cutoff: Option<Arc<dyn Fn() + Send + Sync>>,
    cutoff_fails: bool,
    #[cfg(feature = "seam")]
    before_exclusive: Option<Arc<dyn Fn() + Send + Sync>>,
    clone_fails: bool,
}

/// What the fake's registers saw: register accesses completed, and how many had completed when each
/// cutoff ran ([`Ops::cutoff`]), so a test sees an access after a cutoff.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BusLog {
    pub accesses: u64,
    pub cutoffs: Vec<u64>,
}

fn regs(m: &Mutex<BTreeMap<u16, u32>>) -> std::sync::MutexGuard<'_, BTreeMap<u16, u32>> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The emulated register file with its planted faults.
struct FakeRegs {
    regs: Arc<Mutex<BTreeMap<u16, u32>>>,
    faults: FakeFaults,
    wrote: bool,
    writes: usize,
    log: Arc<Mutex<BusLog>>,
    /// Every access waits until this is set ([`FakeDevice::hanging_bus`]).
    hang: Option<Arc<std::sync::atomic::AtomicBool>>,
    access_hook: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl FakeRegs {
    fn done(&self) {
        if let Some(h) = &self.hang {
            while !h.load(std::sync::atomic::Ordering::SeqCst) {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        self.log.lock().unwrap_or_else(PoisonError::into_inner).accesses += 1;
    }

    /// The fault planted on `reg`, once armed.
    fn armed(&self, fault: Option<u16>, reg: u16) -> bool {
        fault == Some(reg) && self.writes >= self.faults.after_writes
    }

    fn read(&mut self, reg: u16) -> io::Result<u32> {
        if let Some(f) = &self.access_hook { f(); }
        if let Some(d) = self.faults.slow_bus {
            std::thread::sleep(d);
        }
        self.done();
        if self.armed(self.faults.lost_reads, reg) {
            return Err(io::Error::from_raw_os_error(ENODEV));
        }
        if self.armed(self.faults.unreadable, reg) || (self.armed(self.faults.goes_unreadable, reg) && self.wrote) {
            return Err(io::Error::other(format!("planted: register 0x{reg:04X} unreadable")));
        }
        Ok(regs(&self.regs).get(&reg).copied().unwrap_or(0))
    }

    fn write(&mut self, reg: u16, value: u32) -> io::Result<()> {
        if let Some(f) = &self.access_hook { f(); }
        if let Some(d) = self.faults.slow_bus {
            std::thread::sleep(d);
        }
        self.done();
        self.wrote = true;
        if self.armed(self.faults.refuse_writes, reg) {
            return Err(io::Error::other(format!("planted: write to 0x{reg:04X} refused")));
        }
        self.writes += 1;
        if self.armed(self.faults.ignore_writes, reg) {
            return Ok(());
        }
        let mut r = regs(&self.regs);
        let v = if reg == INIT {
            // The init-done flag (bit 2) clears when 1 is written to it and is set by a request (bit 0).
            let done = value & 1 != 0 && !self.faults.stuck_init;
            (value & !(1 << 2)) | (done as u32) << 2
        } else {
            value
        };
        r.insert(reg, v);
        Ok(())
    }
}

/// The fake's registers as a control thread's handle.
struct FakeBus {
    bus: Arc<Mutex<FakeRegs>>,
    clock: Arc<std::sync::atomic::AtomicI64>,
}

impl crate::device::Bus for FakeBus {
    fn read(&mut self, reg: u16) -> io::Result<u32> {
        self.bus.lock().unwrap_or_else(PoisonError::into_inner).read(reg)
    }
    fn write(&mut self, reg: u16, value: u32) -> io::Result<()> {
        self.bus.lock().unwrap_or_else(PoisonError::into_inner).write(reg, value)
    }
    fn now_us(&mut self) -> i64 {
        self.clock.load(std::sync::atomic::Ordering::SeqCst)
    }
}

impl FakeDevice {
    pub fn new(frames: Arc<[Recorded]>, faults: FakeFaults) -> Self {
        let regs: Arc<Mutex<BTreeMap<u16, u32>>> = Arc::default();
        let log: Arc<Mutex<BusLog>> = Arc::default();
        let bus = Arc::new(Mutex::new(FakeRegs { regs: Arc::clone(&regs), faults, wrote: false, writes: 0, log: Arc::clone(&log), hang: None, access_hook: None }));
        FakeDevice {
            frames,
            faults,
            restart_from: 0,
            next: 0,
            held: None,
            boot_frames: 0,
            now: 0,
            regs,
            bus,
            clock: Arc::default(),
            split: false,
            cleared: false,
            declared: SourceGuarantees::default(),
            identity: Default::default(),
            log,
            on_cutoff: None,
            cutoff_fails: false,
            #[cfg(feature = "seam")]
            before_exclusive: None,
            clone_fails: false,
        }
    }

    /// What its registers saw ([`BusLog`]), shared.
    pub fn bus_log(&self) -> Arc<Mutex<BusLog>> {
        self.log.clone()
    }

    /// `f` runs at each cutoff, after the device stopped (a test's receiver counters move there, say).
    pub fn on_cutoff(mut self, f: impl Fn() + Send + Sync + 'static) -> Self {
        self.on_cutoff = Some(Arc::new(f));
        self
    }

    /// Runs at the actual entry to restart/cutoff, before either takes the device's shared register state.
    #[cfg(feature = "seam")]
    pub fn before_exclusive(mut self, f: impl Fn() + Send + Sync + 'static) -> Self {
        self.before_exclusive = Some(Arc::new(f)); self
    }

    /// Every register access hangs until `release` is set: a bus that does not return.
    pub fn hanging_bus(self, release: Arc<std::sync::atomic::AtomicBool>) -> Self {
        self.bus_state().hang = Some(release);
        self
    }

    /// Runs before every emulated register access, on the thread actually making that access.
    /// Tests can gate the bus or inspect its caller without relying on a sleep.
    pub fn bus_access_hook(self, f: impl Fn() + Send + Sync + 'static) -> Self {
        self.bus_state().access_hook = Some(Arc::new(f));
        self
    }

    /// Its cutoff fails: the device may not have stopped.
    pub fn failing_cutoff(mut self) -> Self {
        self.cutoff_fails = true;
        self
    }

    /// Its registers are the control thread's ([`FakeDevice::on_control_thread`]), but the handle cannot be handed
    /// over ([`Ops::bus`] gives none, as a failed descriptor clone does).
    pub fn failing_bus_clone(mut self) -> Self {
        (self.split, self.clone_fails) = (true, true);
        self
    }

    /// A restart serves the frames from `index` on.
    pub fn restart_from(mut self, index: usize) -> Self {
        self.restart_from = index;
        self
    }

    /// Its registers are handed to the backend's control thread ([`Ops::bus`]), as the V4L2 device's are: a
    /// transaction then runs beside the frames.
    pub fn on_control_thread(mut self) -> Self {
        self.split = true;
        self
    }

    /// The device declares its buffers cleared before each fill ([`Ops::cleared`]): the recorded frames then stand
    /// for buffers that hold nothing but the frame's own bytes.
    pub fn clearing(mut self) -> Self {
        self.cleared = true;
        self
    }

    /// The device says it is `identity` ([`Ops::identity`]).
    pub fn identifying(mut self, identity: crate::device::DeviceIdentity) -> Self {
        self.identity = identity;
        self
    }

    /// The device declares `declared` about its frames ([`Ops::guarantees`]), as the V4L2 GenX320 declares its own.
    pub fn declaring(mut self, declared: SourceGuarantees) -> Self {
        self.declared = declared;
        self
    }

    /// The register file, shared: it stays readable after the device moves into a backend.
    pub fn registers(&self) -> Arc<Mutex<BTreeMap<u16, u32>>> {
        self.regs.clone()
    }

    fn bus_state(&self) -> std::sync::MutexGuard<'_, FakeRegs> {
        self.bus.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Stimulus for FakeDevice {
    type Meta = FrameMeta;

    fn advance(&mut self, deadline: Instant) -> io::Result<Delivered> {
        self.held = None;
        if self.faults.vanish_after.is_some_and(|n| self.boot_frames >= n) {
            return Err(io::Error::from_raw_os_error(ENODEV));
        }
        if self.faults.stall_after.is_some_and(|n| self.boot_frames >= n) {
            std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
            return Ok(Delivered::Pending);
        }
        if self.faults.lose == Some(self.next) {
            self.next += 1;
        }
        let Some((_, meta)) = self.frames.get(self.next) else { return Ok(Delivered::Finished) };
        (self.held, self.now, self.next, self.boot_frames) = (Some(self.next), meta.timestamp_us, self.next + 1, self.boot_frames + 1);
        self.clock.store(self.now, std::sync::atomic::Ordering::SeqCst);
        Ok(Delivered::Unit)
    }

    fn held(&self) -> Option<(&[u8], FrameMeta)> {
        self.held.map(|i| (&self.frames[i].0[..], self.frames[i].1))
    }
}

impl Controls for FakeDevice {
    type Ops = dyn Ops;
    fn controls(&mut self) -> &mut Self::Ops {
        self
    }
}

impl Ops for FakeDevice {
    fn restart(&mut self) -> io::Result<()> {
        #[cfg(feature = "seam")]
        if let Some(probe) = &self.before_exclusive { probe(); }
        (self.next, self.held, self.boot_frames) = (self.restart_from, None, 0);
        regs(&self.regs).clear();
        let mut b = self.bus_state();
        (b.wrote, b.writes) = (false, 0);
        drop(b);
        // A restart brings a vanished or silent device back, as a re-plug does.
        (self.faults.vanish_after, self.faults.stall_after) = (None, None);
        Ok(())
    }

    fn halt(&mut self) {
        self.held = None;
    }

    /// Waits for a register access under way (the bus is one), notes how many completed, and stops.
    fn cutoff(&mut self, _deadline: Instant) -> io::Result<()> {
        #[cfg(feature = "seam")]
        if let Some(probe) = &self.before_exclusive { probe(); }
        let b = self.bus_state();
        let done = self.log.lock().unwrap_or_else(PoisonError::into_inner).accesses;
        self.log.lock().unwrap_or_else(PoisonError::into_inner).cutoffs.push(done);
        drop(b);
        self.held = None;
        if let Some(f) = &self.on_cutoff {
            f();
        }
        if self.cutoff_fails {
            return Err(io::Error::other("planted: the cutoff failed"));
        }
        Ok(())
    }

    fn now_us(&mut self) -> i64 {
        self.now
    }

    fn read(&mut self, reg: u16) -> io::Result<u32> {
        self.bus_state().read(reg)
    }

    fn write(&mut self, reg: u16, value: u32) -> io::Result<()> {
        self.bus_state().write(reg, value)
    }

    fn bus(&mut self) -> Option<Box<dyn crate::device::Bus>> {
        (self.split && !self.clone_fails).then(|| Box::new(FakeBus { bus: Arc::clone(&self.bus), clock: Arc::clone(&self.clock) }) as Box<dyn crate::device::Bus>)
    }

    fn has_bus(&mut self) -> bool {
        self.split
    }

    fn guarantees(&mut self) -> SourceGuarantees {
        self.declared
    }

    fn cleared(&mut self) -> bool {
        self.cleared
    }

    fn identity(&mut self) -> crate::device::DeviceIdentity {
        self.identity.clone()
    }
}

/// `payload` (EVT 2.1 words) cut into frames as the receiver delivers them: seeded lengths of at most `max_words`
/// words, each closed by the end-of-frame marker, frame `i` stamped `period(i)` after the one before.
pub fn cut(payload: &[u8], seed: u64, max_words: usize, period: impl Fn(usize) -> i64) -> Vec<Recorded> {
    let mut src = ReplaySource::new(payload, seed, max_words);
    let mut out = Vec::new();
    loop {
        src.period_us = period(out.len());
        match src.next_frame() {
            Ok(Some(f)) => out.push((f.data.to_vec(), f.meta)),
            _ => return out,
        }
    }
}

/// The end-of-frame marker as the format defines it (OpenEB's test, `(w & 0xE00000FF00000000) == 0xE000001900000000`):
/// the sensor sets its timestamp bits, so a real marker reads `0xE7C0_0019_0000_0000` and the like, never only the
/// bare pattern [`unievent_capture::replay::EOF_MARKER`] the replay writes.
pub fn is_marker(word: &[u8]) -> bool {
    word.len() == 8 && marker_like(u64::from_le_bytes(word.try_into().unwrap()))
}

fn marker_like(w: u64) -> bool {
    w & 0xE000_00FF_0000_0000 == 0xE000_0019_0000_0000
}

/// The bytes of `data` before its first word-aligned word that passes the end-of-frame test: all of them without one.
pub fn own_bytes(data: &[u8]) -> &[u8] {
    let own = data.chunks_exact(8).position(is_marker).map_or(data.len(), |k| 8 * k);
    &data[..own]
}

/// What a frame buffer holds, read by the rule genx320 publishes by.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Judged {
    /// The bytes the stream carries: the frame's whole words before its first word-aligned word that passes the
    /// end-of-frame test, all of them without one.
    pub own: usize,
    /// The bytes after `own` that may be the sensor's, withheld and announced: with such a word, from it to the end of
    /// what the buffer may hold written; without one, the partial last word.
    pub withheld: u64,
}

/// Reads one frame buffer by the rule genx320 publishes by (its module notes), from the buffer alone: nothing after a
/// frame's first word-aligned word that passes the end-of-frame test is published, since no content shows which of
/// those bytes are the frame's. Every byte from that word to the end of what the buffer may hold written is withheld
/// and announced. That end is the buffer's first all-zero word after the word where `zero_unwritten` declares that
/// never-written bytes read zero and the sensor never sends that word (the frame's words run from the buffer's start,
/// so none of them lies past it), else the buffer's end. A frame without such a word is published whole but for its
/// partial last word, which is withheld.
pub fn judge(data: &[u8], zero_unwritten: bool) -> Judged {
    judge_view(data, data, false, zero_unwritten)
}

/// [`judge`] for a frame handed across as a view of its buffer: `view` the bytes the driver declared used, `all` the
/// whole buffer from the same first byte, `error` the driver's error flag. The words published are the view's, by the
/// same rule; what may be the sensor's runs on in the whole buffer, from the published words to its first all-zero
/// word where `zero_unwritten` declares never-written zeros, else to its end. The rule looks for that word in at most
/// [`crate::WITHHELD_SCAN_WORDS`] words and counts to the end without one there: the over-count it permits is counted
/// here too. A frame flagged with an error publishes
/// nothing and withholds its whole buffer: a frame the driver could not write whole proves nothing by a zero word.
pub fn judge_view(view: &[u8], all: &[u8], error: bool, zero_unwritten: bool) -> Judged {
    if error {
        return Judged { own: 0, withheld: all.len() as u64 };
    }
    let own = view.chunks_exact(8).position(is_marker).map_or(view.len() - view.len() % 8, |k| 8 * k);
    let from = &all[own..];
    let written = match zero_unwritten {
        true => from.chunks_exact(8).take(crate::WITHHELD_SCAN_WORDS).position(|w| w == [0; 8]).map_or(from.len(), |k| 8 * k),
        false => from.len(),
    };
    Judged { own, withheld: written as u64 }
}

/// [`judge_view`] for a device whose buffers are cleared before each fill ([`Ops::cleared`]): every non-zero byte is
/// the fill's own. A frame with its marker publishes its words before it and withholds every byte from the marker on,
/// the marker included (a sensor word of its pattern may stand there), up to the last non-zero byte (rounded up to a
/// whole word, within the allocation); a frame without one, or flagged with an error, publishes nothing and withholds
/// every byte written. Read byte by byte, apart from the backend's scan.
pub fn judge_cleared(view: &[u8], all: &[u8], error: bool) -> Judged {
    let written = all.iter().rposition(|&b| b != 0).map_or(0, |i| (i + 8) / 8 * 8).min(all.len());
    match view.chunks_exact(8).position(is_marker) {
        Some(k) if !error => Judged { own: 8 * k, withheld: written.saturating_sub(8 * k) as u64 },
        _ => Judged { own: 0, withheld: written as u64 },
    }
}

/// The bytes and ticks of `frames` (each its own bytes, the bytes it was counted at and the bytes it withheld) until
/// `units` were counted.
fn expected<'f>(frames: impl Iterator<Item = (&'f [u8], u64, u64)>, units: Option<u64>) -> Result<Expected, String> {
    let (mut counted, mut bytes, mut withheld) = (0u64, Vec::new(), 0u64);
    for (own, handed, held_back) in frames {
        if units.is_some_and(|u| counted >= u) {
            break;
        }
        counted += handed;
        bytes.extend_from_slice(own);
        withheld += held_back;
    }
    if units.is_some_and(|u| u != counted) {
        return Err(format!("{units:?} bytes counted, not a whole number of frames ({counted} at the next boundary)"));
    }
    let counters = if withheld > 0 { vec![(crate::WITHHELD_BYTES, withheld)] } else { Vec::new() };
    Ok(Expected { ticks: word_ticks(&bytes), bytes, withheld, counters, ..Expected::default() })
}

/// What a run over the frames must carry: their bytes at the sensor-word boundary in delivery order, each frame's
/// words as [`judge`] reads them (up to the first word that passes the end-of-frame test), the bytes withheld after
/// them (announced by the byte counter, and by an uncertain End), and the ticks a decoder reading the published bytes
/// from byte 0 finds. A request is not this truth's to judge. The frames are those of one boot, none lost; the
/// buffers' zero tails are not declared unwritten ([`FrameTruth::declaring`] does that).
pub struct FrameTruth(pub Arc<[Recorded]>);

impl FrameTruth {
    /// The same frames from a device that declares `declared` about them.
    pub fn declaring(&self, declared: SourceGuarantees) -> DeclaredFrames {
        DeclaredFrames(self.0.clone(), declared)
    }

    /// The bytes and ticks of the frames delivered until `units` bytes were counted (all of them for `None`).
    pub fn frames(&self, units: Option<u64>) -> Result<Expected, String> {
        self.declaring(SourceGuarantees::default()).frames(units)
    }
}

/// Frames and what their device declares about them ([`FrameTruth::declaring`]).
pub struct DeclaredFrames(pub Arc<[Recorded]>, pub SourceGuarantees);

impl DeclaredFrames {
    pub fn frames(&self, units: Option<u64>) -> Result<Expected, String> {
        let judged: Vec<(&[u8], u64, u64)> = self
            .0
            .iter()
            .map(|(data, meta)| {
                let j = judge_view(data, data, meta.error, self.1.unwritten_zero);
                (&data[..j.own], data.len() as u64, j.withheld)
            })
            .collect();
        expected(judged.into_iter(), units)
    }
}

/// One frame a [`Recording`] kept: its own bytes ([`judge`]), the bytes it was handed across in, its meta, and the
/// bytes it withheld.
pub type Kept = (Vec<u8>, u64, FrameMeta, u64);

/// A device layer that keeps what [`FrameTruth`] reads of each frame it hands across in the current boot: the truth
/// of a live run. It keeps a frame's own bytes, never the whole buffer (a GenX320 buffer is 1.6 MB and the sensor
/// fills a few kB of it), and a new device or a restart is a new boot whose frames replace the last boot's.
pub struct Recording<D> {
    inner: D,
    kept: Arc<Mutex<Vec<Kept>>>,
    /// Whether its device declares never-written zeros, and clears its buffers before each fill.
    zero: bool,
    cleared: bool,
}

fn kept(m: &Mutex<Vec<Kept>>) -> std::sync::MutexGuard<'_, Vec<Kept>> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<D: Device> Recording<D> {
    /// Records `inner`'s frames into `kept`, which holds this boot's from now on.
    pub fn new(mut inner: D, kept_frames: Arc<Mutex<Vec<Kept>>>) -> Self {
        kept(&kept_frames).clear();
        let (zero, cleared) = (inner.guarantees().unwritten_zero, inner.cleared());
        Recording { inner, kept: kept_frames, zero, cleared }
    }
}

impl<D: Device> Stimulus for Recording<D> {
    type Meta = FrameMeta;
    fn advance(&mut self, deadline: Instant) -> io::Result<Delivered> {
        let got = self.inner.advance(deadline)?;
        if let (Delivered::Unit, Some((view, meta))) = (got, self.inner.held()) {
            let all = self.inner.allocation().filter(|a| a.len() >= view.len()).unwrap_or(view);
            let j = if self.cleared { judge_cleared(view, all, meta.error) } else { judge_view(view, all, meta.error, self.zero) };
            kept(&self.kept).push((view[..j.own].to_vec(), view.len() as u64, meta, j.withheld));
        }
        Ok(got)
    }
    fn held(&self) -> Option<(&[u8], FrameMeta)> {
        self.inner.held()
    }
    fn allocation(&self) -> Option<&[u8]> {
        self.inner.allocation()
    }
}

impl<D: Device + 'static> Controls for Recording<D> {
    type Ops = dyn Ops;
    fn controls(&mut self) -> &mut Self::Ops {
        self
    }
}

impl<D: Device> Ops for Recording<D> {
    fn restart(&mut self) -> io::Result<()> {
        kept(&self.kept).clear();
        self.inner.restart()?;
        (self.zero, self.cleared) = (self.inner.guarantees().unwritten_zero, self.inner.cleared());
        Ok(())
    }
    fn halt(&mut self) {
        self.inner.halt()
    }
    fn cutoff(&mut self, deadline: Instant) -> io::Result<()> {
        self.inner.cutoff(deadline)
    }
    fn now_us(&mut self) -> i64 {
        self.inner.now_us()
    }
    fn read(&mut self, reg: u16) -> io::Result<u32> {
        self.inner.read(reg)
    }
    fn write(&mut self, reg: u16, value: u32) -> io::Result<()> {
        self.inner.write(reg, value)
    }
    fn guarantees(&mut self) -> unievent_capture::SourceGuarantees {
        self.inner.guarantees()
    }
    fn identity(&mut self) -> crate::device::DeviceIdentity {
        self.inner.identity()
    }
    fn cleared(&mut self) -> bool {
        self.inner.cleared()
    }
    fn bus(&mut self) -> Option<Box<dyn crate::device::Bus>> {
        self.inner.bus()
    }
    fn has_bus(&mut self) -> bool {
        self.inner.has_bus()
    }
}

/// The frames a [`Recording`] kept in its boot, judged as [`FrameTruth`] judges whole frames.
pub struct KeptTruth(pub Arc<Mutex<Vec<Kept>>>);

impl KeptTruth {
    /// The bytes and ticks of the kept frames until `units` bytes were counted (all of them for `None`), and the bytes
    /// handed across in all of them.
    pub fn frames(&self, units: Option<u64>) -> Result<(Expected, u64), String> {
        let k = kept(&self.0);
        Ok((expected(k.iter().map(|(own, handed, _, held_back)| (&own[..], *handed, *held_back)), units)?, k.iter().map(|f| f.1).sum()))
    }
}

impl Truth for KeptTruth {
    fn expect(&self, units: Option<u64>, requests: &[Request]) -> Result<Expected, String> {
        match requests.first() {
            Some(r) => Err(format!("a recording does not predict the request {:?}", r.facility)),
            None => self.frames(units).map(|e| e.0),
        }
    }
}

impl Truth for FrameTruth {
    fn expect(&self, units: Option<u64>, requests: &[Request]) -> Result<Expected, String> {
        match requests.first() {
            Some(r) => Err(format!("FrameTruth does not predict the request {:?}", r.facility)),
            None => self.frames(units),
        }
    }
}

impl Truth for DeclaredFrames {
    fn expect(&self, units: Option<u64>, requests: &[Request]) -> Result<Expected, String> {
        match requests.first() {
            Some(r) => Err(format!("DeclaredFrames does not predict the request {:?}", r.facility)),
            None => self.frames(units),
        }
    }
}

/// `(offset, tick)` of every event, trigger and other word with a time in EVT 2.1 `bytes`, decoded from byte 0.
pub fn word_ticks(bytes: &[u8]) -> Vec<(u64, u64)> {
    struct Ticks(Vec<u64>);
    impl Sink for Ticks {
        fn cd_vector(&mut self, _x0: u16, _y: u16, _p: u8, t: Timestamp, _mask: u32) {
            self.0.push(t as u64);
        }
        fn trigger(&mut self, t: Timestamp, _id: u8, _value: bool) {
            self.0.push(t as u64);
        }
        fn others(&mut self, t: Timestamp, _: u16, _: u32) {
            self.0.push(t as u64);
        }
        fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
        fn flush(&mut self) {}
    }
    let mut d = Evt21Decoder::new().with_time_base(TimeBase::Absolute);
    let mut out = Vec::new();
    for (i, word) in bytes.chunks(8).enumerate() {
        let mut s = Ticks(Vec::new());
        d.decode(word, &mut s);
        out.extend(s.0.into_iter().map(|t| (8 * i as u64, t)));
    }
    out
}
