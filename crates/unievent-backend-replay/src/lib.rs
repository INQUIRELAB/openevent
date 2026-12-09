//! Replay of EVT2, EVT21 and EVT3 sensor words as a contract source: a Clock record, then the recording's bytes in order as
//! `RawPacket`s (ByteExact at the recorded sensor words, partial tail included), each with its source offset and its
//! tick span, each followed by a watermark, then `End`.
//!
//! - Packets: a packet starts at a TIME_HIGH word and holds the 64 us units that begin within `window` ticks of its
//!   first, as many as `max_packet` holds; a unit larger than a packet is split at words. Spans come from decoding
//!   (absolute sensor time, wraps counted): from the lowest TIME_HIGH in the packet to its last tick.
//! - Lateness: measured over the whole recording when it opens, so the declared bound holds by construction: the
//!   largest step back from the highest tick published to a later packet's first tick (0 on a recording whose time
//!   never steps back). Each watermark is the highest tick published less that bound (I5).
//! - Modes: [`Mode::Freewheel`] publishes as fast as it is polled; [`Mode::SensorTime`] releases each packet once its
//!   first tick, counted from the first packet's since the run (or restart, or resume) began, has elapsed on the
//!   [`Pacer`]; a poll whose deadline comes first returns `Pending` at the deadline. The packets are the same in both.
//! - Origins (I7): an EVT21 packet that starts at a TIME_HIGH word is a declared [`Origin`]. That word's tick, with the wraps
//!   counted before it, is the whole decoder state there (a later TIME_HIGH in the packet may step back below it), so
//!   a decoder started at the origin with that tick, fed the packets from it on, reproduces the uninterrupted decode;
//!   [`Replay::resume`] publishes those packets exactly as the uninterrupted run does, seqs included.
//! - Completion: `open_raw` cannot detect a file cut on a word boundary, so its End carries unknown
//!   Events loss, matching `RawReader` Io/Unknown EOF. Explicit stop also ends unknown. `open` and
//!   `open_format` treat the caller-supplied payload as the complete stimulus and may end Complete.
//! - Each packet's bytes are reported through the counting hook ([`Tap`]) as it is released; a failed read fails the
//!   boot: the poll returns the error, every later poll fails and [`Replay::resume`] is refused until `restart`.
//! - Session use requires a Send pacer and the Session thread's existing `'static` bound on the borrowed
//!   payload and sensor references. Replay keeps its borrowed-data API.
//! - [`FileTruth`] provides legacy EVT21 harness truth. [`RecordedReplay`] separately streams the archive
//!   deliveries unchanged, including gaps and refused frames, with explicit memory ceilings.

use std::io;
use std::sync::Arc;
use std::time::{Duration, Instant};
use unievent_backend::harness::{Expected, Request, Truth};
use unievent_backend::{framed, Backend, Control, NoControl, Poll, Tap};
use unievent_contract::{
    cause, Acquisition, BackendContract, Boundary, ClockContract, Counter, Coverage, Evidence, Extension, Extensions, Identity, Integrity,
    Observation, Packet, Preservation, Progress, Record, Resources, StreamTail as Tail,
};
use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, Sink, StreamId, Timestamp};
use unievent_evt::{AnyDecoder, Decoder, Evt21Decoder, EvtFormat, TimeBase, WordOrder};
use unievent_raw::{Break, FormatSpec, BREAKS_KEY};

/// The loss boundaries of a recording opened with [`Replay::open_raw_with_breaks`]: the packet that starts at a break
/// carries a rising reading, so a consumer restarts its decoder there ([`unievent_backend::Follow`]).
pub const BREAKS: u16 = 1;
const BREAK_COUNTERS: [Counter<'static>; 1] = [Counter {
    id: BREAKS,
    cause: cause::DISCONTINUITY,
    name: "loss boundaries of the recording (its breaks sidecar) passed before the packet: decode afresh from the packet whose reading rises",
    unit: unievent_core::Unit::Frames,
    bits: 64,
    saturates: false,
}];
mod recorded;
pub use recorded::{RecordedReplay, ReplayLimits};
use unievent_raw::RawHeader;

/// Ticks per second: EVT 2.1 counts microseconds.
pub const TICK_HZ: u32 = 1_000_000;
/// EVT 2.1 sensor time wraps at 2^34 us; ticks carry the wraps counted.
pub const WRAP_BITS: u8 = 34;

const HEADER: usize = 80;
const OFFSET_EXT: usize = 16;
const CRC: usize = 4;

#[derive(Clone, Copy, Debug)]
pub struct Options<'a> {
    pub stream: StreamId,
    pub boot: BootId,
    /// The sensor that recorded it, as the declaration names it.
    pub sensor: &'a str,
    /// Ticks of sensor time per packet, at most.
    pub window: u64,
    /// The declared largest packet, CRC included.
    pub max_packet: u32,
    pub mode: Mode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Each packet as soon as it is polled.
    Freewheel,
    /// Each packet when its sensor time has elapsed since the first packet's.
    SensorTime,
}

/// The clock sensor-time replay waits on. It is Send so Replay can run on a Session capture thread.
pub trait Pacer: Send {
    fn now(&self) -> Instant;
    /// Returns at `t`, or at once when `t` has passed.
    fn sleep_until(&mut self, t: Instant);
}

/// Wall time.
pub struct RealTime;

impl Pacer for RealTime {
    fn now(&self) -> Instant {
        Instant::now()
    }
    fn sleep_until(&mut self, t: Instant) {
        std::thread::sleep(t.saturating_duration_since(Instant::now()));
    }
}

/// A declared replay origin: where a packet starts at a TIME_HIGH word, and the state that resumes the run there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Origin {
    /// The seq of the origin's packet in the uninterrupted run.
    pub seq: u64,
    /// The source offset of its first byte, a TIME_HIGH word.
    pub offset: u64,
    /// The tick of that TIME_HIGH, wraps counted: the decoder's state at the origin.
    pub tick: u64,
    /// The highest tick published before it, which the next watermark builds on.
    pub progress: Option<u64>,
}

#[derive(Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum OpenError {
    /// `max_packet` cannot hold a header, an offset extension and one word.
    MaxPacket,
    /// `window` is 0.
    Window,
    /// The RAW header is unreadable or its word order is unsupported.
    Format(String),
    /// [`Replay::resume`] was given an origin this recording does not declare.
    NotAnOrigin,
    /// [`Replay::resume`] after a failure: the boot has failed and only a restart starts publishing again.
    Failed,
}

struct Chunk {
    start: usize,
    end: usize,
    ticks: Option<(u64, u64)>,
    /// The tick of the TIME_HIGH word the chunk starts with, when it is an origin.
    origin: Option<u64>,
    /// Loss boundaries passed, this chunk's start included.
    breaks: u64,
}

enum Phase {
    Clock,
    Raw,
    Mark(u64),
    End,
    Done,
    Failed,
}

pub struct Replay<'a> {
    payload: &'a [u8],
    o: Options<'a>,
    decl: BackendContract<'a>,
    digest: u64,
    scan: Scan<'a>,
    pending: Option<Chunk>,
    seq: u64,
    cursor: usize,
    format: EvtFormat,
    first_tick: Option<u64>,
    phase: Phase,
    opening: unievent_contract::ClockReason,
    progress: Option<u64>,
    stopping: bool,
    raw_file: bool,
    /// When the pacer released the first packet of this run, and that packet's first tick.
    anchor: Option<(Instant, u64)>,
    pacer: Box<dyn Pacer>,
    tap: Tap,
    frame: Vec<u8>,
    has_breaks: bool,
    total_breaks: u64,
    epoch: u64,
    epoch_breaks: u64,
}

/// The native-order EVT payload of a RAW file, after its header.
/// Use `Replay::open_raw` to retain the declared format and geometry.
pub fn raw_payload(file: &[u8]) -> Result<&[u8], OpenError> {
    let bad = |e: String| OpenError::Format(e);
    let mut r: &[u8] = file;
    let header = RawHeader::read(&mut r).map_err(|e| bad(e.to_string()))?;
    let spec = header.format_spec().map_err(|e| bad(format!("{e:?}")))?;
    if spec.word_order != WordOrder::Native {
        return Err(bad(format!("{:?} in {:?} word order", spec.format, spec.word_order)));
    }
    file.get(header.header_bytes as usize..).ok_or_else(|| bad("header past the end".into()))
}

impl<'a> Replay<'a> {
    /// Opens a caller-declared complete stimulus of native EVT21 words, including a partial tail. Computes lateness in one scan,
    /// retaining only decoder state and one pending packet.
    pub fn open(payload: &'a [u8], o: Options<'a>) -> Result<Self, OpenError> {
        if payload.starts_with(&unievent_record::mcap::MAGIC) {
            return Err(OpenError::Format("use RecordedReplay for MCAP recorded deliveries".into()));
        }
        Self::open_format(payload, FormatSpec { format: EvtFormat::Evt21, geometry: None, word_order: WordOrder::Native }, o)
    }

    /// Opens a RAW file using its declared EVT2, EVT21 or EVT3 format and geometry.
    pub fn open_raw(file: &'a [u8], o: Options<'a>) -> Result<Self, OpenError> {
        let mut reader = file;
        let header = RawHeader::read(&mut reader).map_err(|e| OpenError::Format(e.to_string()))?;
        if header.get(BREAKS_KEY).is_some() {
            return Err(OpenError::Format("the header declares a breaks sidecar: read it (unievent_raw::breaks_for) and use open_raw_with_breaks".into()));
        }
        Self::open_raw_with_breaks(file, &[], o)
    }

    /// Opens a RAW file with the loss boundaries of its sidecar: the bytes on either side of a break are never decoded
    /// as one stream.
    pub fn open_raw_with_breaks(file: &'a [u8], breaks: &[Break], o: Options<'a>) -> Result<Self, OpenError> {
        let mut reader = file;
        let header = RawHeader::read(&mut reader).map_err(|e| OpenError::Format(e.to_string()))?;
        let spec = header.format_spec().map_err(|e| OpenError::Format(e.to_string()))?;
        let payload = file.get(header.header_bytes as usize..).ok_or_else(|| OpenError::Format("header past end".into()))?;
        let cuts: Vec<usize> = breaks.iter().filter_map(|b| usize::try_from(b.offset).ok()).filter(|&c| c > 0 && c < payload.len()).collect();
        let mut replay = Self::open_cut(payload, spec, o, cuts)?;
        replay.raw_file = true;
        replay.total_breaks = breaks.iter().filter(|b| b.offset > 0).count() as u64;
        if replay.total_breaks > 0 && !replay.has_breaks {
            replay.has_breaks = true;
            replay.decl.observation.counters = &BREAK_COUNTERS;
            replay.digest = replay.decl.digest();
        }
        Ok(replay)
    }

    /// Opens sensor words in an explicitly declared format. Source offsets are relative to the payload.
    pub fn open_format(payload: &'a [u8], spec: FormatSpec, o: Options<'a>) -> Result<Self, OpenError> {
        Self::open_cut(payload, spec, o, Vec::new())
    }

    fn open_cut(payload: &'a [u8], spec: FormatSpec, o: Options<'a>, cuts: Vec<usize>) -> Result<Self, OpenError> {
        if spec.word_order != WordOrder::Native {
            return Err(OpenError::Format("legacy word order is not supported by replay".into()));
        }
        if o.window == 0 {
            return Err(OpenError::Window);
        }
        let word = spec.format.word_bytes();
        let room = (o.max_packet as usize).checked_sub(HEADER + OFFSET_EXT + CRC).ok_or(OpenError::MaxPacket)? / word * word;
        if room == 0 {
            return Err(OpenError::MaxPacket);
        }
        let format = spec.format;
        let has_breaks = !cuts.is_empty();
        let scan = Scan { cuts, ..Scan::new(payload, spec, o.window, room) };
        let mut lateness = None;
        let mut first_tick = None;
        let mut top: Option<u64> = None;
        let mut measure = scan.clone();
        while let Some(c) = measure.next() {
            let Some((lo, hi)) = c.ticks else { continue };
            first_tick = first_tick.or(Some(lo));
            let late = top.map_or(0, |t| t.saturating_sub(lo));
            lateness = Some(lateness.unwrap_or(0).max(late));
            top = Some(top.map_or(hi, |t| t.max(hi)));
        }
        let decl = BackendContract {
            identity: Identity { stream: o.stream, boot: o.boot, sensor: o.sensor, serial: None, versions: &[] },
            acquisition: Acquisition { boundary: Boundary::SensorWords, format: format.header_name(), preservation: Preservation::ByteExact, aux: &[] },
            observation: Observation { counters: if has_breaks { &BREAK_COUNTERS } else { &[] }, blind_spots: &["losses before the recording was written"] },
            clock: ClockContract { tick_hz: TICK_HZ, epochs: &["recording start"], lateness, host_stamps: None },
            configuration: &[],
            resources: Resources {
                max_rate: None,
                scratch: &[],
                bus: "file",
                memory: "each packet is encoded into one frame buffer and lent until the next poll",
                max_packet: o.max_packet,
            },
            integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
        };
        Ok(Replay {
            payload,
            o,
            decl,
            digest: decl.digest(),
            scan,
            pending: None,
            seq: 0,
            cursor: 0,
            format,
            first_tick,
            phase: Phase::Clock,
            opening: unievent_contract::ClockReason::Declared,
            progress: None,
            stopping: false,
            raw_file: false,
            anchor: None,
            pacer: Box::new(RealTime),
            tap: Tap::default(),
            frame: Vec::new(),
            has_breaks,
            total_breaks: 0,
            epoch: 1,
            epoch_breaks: 0,
        })
    }

    /// Sensor-time mode waits on `pacer` instead of wall time.
    pub fn with_pacer(mut self, pacer: Box<dyn Pacer>) -> Self {
        self.pacer = pacer;
        self
    }

    /// Reports its reads of the recording through `tap`.
    pub fn tapped(mut self, tap: Tap) -> Self {
        self.tap = tap;
        self
    }

    /// Every declared origin. This compatibility helper allocates the returned list.
    /// Use `origins_iter` to enumerate large recordings with constant memory.
    pub fn origins(&self) -> Vec<Origin> { self.origins_iter().collect() }

    /// Streams origins without retaining an index. EVT2/EVT3 expose no TIME_HIGH-only origins:
    /// delayed groups and EVT3 row/vector state must also be restored.
    pub fn origins_iter(&self) -> impl Iterator<Item = Origin> + '_ {
        let mut scan = self.scan.fresh();
        let (mut progress, mut seq) = (None::<u64>, 2);
        std::iter::from_fn(move || loop {
            let c = scan.next()?;
            let origin = c.origin.map(|tick| Origin { seq, offset: c.start as u64, tick, progress });
            if let Some((_, hi)) = c.ticks.or(self.first_tick.map(|t| (t, t))) { progress = Some(progress.map_or(hi, |p| p.max(hi))); }
            seq += 1 + u64::from(self.decl.clock.lateness.is_some() && progress.is_some());
            if origin.is_some() { return origin; }
        })
    }

    /// Resumes a declared origin, validating and restoring state with constant memory.
    pub fn resume(&mut self, origin: &Origin) -> Result<(), OpenError> {
        if matches!(self.phase, Phase::Failed) {
            return Err(OpenError::Failed);
        }
        if !self.origins_iter().any(|o| o == *origin) { return Err(OpenError::NotAnOrigin); }
        self.scan = self.scan.fresh();
        self.pending = None;
        self.cursor = 0;
        while self.scan.at < origin.offset as usize {
            self.scan.next().ok_or(OpenError::NotAnOrigin)?;
            self.cursor += 1;
        }
        (self.seq, self.phase, self.progress) = (origin.seq - 1, Phase::Raw, origin.progress);
        (self.stopping, self.anchor) = (false, None);
        (self.epoch, self.epoch_breaks) = (1 + self.scan.crossed, self.scan.crossed);
        Ok(())
    }

    fn packet<'p>(&self, record: Record<'p>, ticks: Option<(u64, u64)>, evidence: &'p [Evidence], extensions: Extensions<'p>) -> Packet<'p> {
        Packet {
            stream: self.o.stream,
            boot: self.o.boot,
            contract: self.digest,
            seq: self.seq,
            clock_epoch: ClockEpochId(self.epoch),
            tick_hz: TICK_HZ,
            ticks,
            config: ConfigRef::Transition(ConfigEpochId(0)),
            coverage: Coverage::Packet,
            evidence: evidence.into(),
            extensions,
            record,
        }
    }
}

/// A bounded cursor: one packet's decoder state, no TIME_HIGH or chunk index.
#[derive(Clone)]
struct Scan<'a> {
    payload: &'a [u8], spec: FormatSpec, decoder: AnyDecoder,
    window: u64, room: usize, at: usize, high: Option<u64>,
    cuts: Vec<usize>, crossed: u64,
}
impl<'a> Scan<'a> {
    fn new(payload: &'a [u8], spec: FormatSpec, window: u64, room: usize) -> Self {
        let decoder = AnyDecoder::new(spec.format, spec.geometry, spec.word_order, TimeBase::Absolute);
        Self { payload, spec, decoder, window, room, at: 0, high: None, cuts: Vec::new(), crossed: 0 }
    }
    fn fresh(&self) -> Self { Self { cuts: self.cuts.clone(), ..Self::new(self.payload, self.spec.clone(), self.window, self.room) } }
    fn high_at(&self, at: usize) -> Option<u64> {
        let b = self.payload.get(at..at.checked_add(self.spec.format.word_bytes())?)?;
        let (raw, bits) = match self.spec.format {
            EvtFormat::Evt21 => {
                let w = u64::from_le_bytes(b.try_into().ok()?);
                if w >> 60 != 8 { return None; }
                (((w >> 32) & 0x0fff_ffff) << 6, 34)
            }
            EvtFormat::Evt2 => {
                let w = u32::from_le_bytes(b.try_into().ok()?);
                if w >> 28 != 8 { return None; }
                (((w & 0x0fff_ffff) as u64) << 6, 34)
            }
            EvtFormat::Evt3 => {
                let w = u16::from_le_bytes(b.try_into().ok()?);
                if w >> 12 != 8 { return None; }
                (((w & 0x0fff) as u64) << 12, 24)
            }
        };
        let wrap = 1u64 << bits;
        let previous = self.high.unwrap_or(raw);
        let mut tick = (previous & !(wrap - 1)) | raw;
        let threshold = match self.spec.format { EvtFormat::Evt21 => wrap - 64, EvtFormat::Evt2 => wrap - 64 - 10000, EvtFormat::Evt3 => wrap / 2 };
        if tick < previous && previous - tick >= threshold { tick += wrap; }
        Some(tick)
    }
    fn next(&mut self) -> Option<Chunk> {
        if self.at == self.payload.len() { return None; }
        let start = self.at;
        while self.cuts.get(self.crossed as usize).is_some_and(|&c| c <= start) {
            self.decoder = AnyDecoder::new(self.spec.format, self.spec.geometry, self.spec.word_order, TimeBase::Absolute);
            self.high = None;
            self.crossed += 1;
        }
        let lim = self.cuts.get(self.crossed as usize).copied().unwrap_or(self.payload.len());
        let word = self.spec.format.word_bytes();
        let origin = self.high_at(start).filter(|_| self.spec.format == EvtFormat::Evt21);
        let mut lo = None::<u64>;
        let mut first = None::<u64>;
        while self.at < lim {
            let unit_start = self.at;
            // Only look ahead by one packet. Oversized units are split at words.
            let look_end = unit_start.saturating_add(self.room).min(lim);
            let mut unit_end = unit_start;
            let mut seen_high = self.high.is_some();
            let mut unit_tick = self.high_at(unit_start).or(self.high);
            while unit_end + word <= look_end {
                if let Some(tick) = self.high_at(unit_end) {
                    if unit_end > unit_start && seen_high { break; }
                    seen_high = true;
                    unit_tick = Some(tick);
                }
                unit_end += word;
            }
            if unit_end == unit_start { unit_end = look_end; }
            let size = unit_end - unit_start;
            if unit_start > start && (unit_end - start > self.room || unit_tick.zip(first).is_some_and(|(t, f)| t.saturating_sub(f) >= self.window)) { break; }
            first = first.or(unit_tick);
            let end = (start + self.room).min(unit_end);
            while self.at + word <= end {
                if let Some(tick) = self.high_at(self.at) {
                    lo = Some(lo.map_or(tick, |x| x.min(tick)));
                    self.high = Some(tick);
                }
                self.at += word;
            }
            if self.at < end { self.at = end; }
            lo = lo.or(unit_tick);
            if size == 0 || self.at - start == self.room { break; }
            if self.at == lim / word * word && lim - start <= self.room { self.at = lim; break; }
        }
        let mut top = Top(None, None);
        self.decoder.decode(&self.payload[start..self.at], &mut top);
        let high = match &self.decoder { AnyDecoder::Evt21(d) => d.last_time_high_us(), _ => self.high };
        let lo = match (lo.or(high), top.1.map(|t| t as u64)) { (Some(a), Some(b)) => Some(a.min(b)), (a, b) => a.or(b) };
        let ticks = lo.or(high).map(|lo| (lo, top.0.map_or(high.unwrap_or(lo).max(lo), |t| (t as u64).max(high.unwrap_or(lo)).max(lo))));
        Some(Chunk { start, end: self.at, ticks, origin, breaks: self.crossed })
    }
}

/// The highest and lowest ticks emitted, including delayed groups from the previous chunk.
struct Top(Option<Timestamp>, Option<Timestamp>);

impl Top {
    fn see(&mut self, t: Timestamp) {
        self.0 = Some(self.0.map_or(t, |m| m.max(t)));
        self.1 = Some(self.1.map_or(t, |m| m.min(t)));
    }
}

impl Sink for Top {
    fn cd_vector(&mut self, _x0: u16, _y: u16, _p: u8, t: Timestamp, _mask: u32) {
        self.see(t);
    }
    fn trigger(&mut self, t: Timestamp, _id: u8, _value: bool) {
        self.see(t);
    }
    fn others(&mut self, t: Timestamp, _subtype: u16, _payload: u32) {
        self.see(t);
    }
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

impl<'a> Backend<'a> for Replay<'a> {
    fn contract(&self) -> BackendContract<'a> {
        self.decl
    }

    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
        let lateness = self.decl.clock.lateness;
        if self.stopping && matches!(self.phase, Phase::Raw | Phase::Mark(_)) {
            self.phase = Phase::End;
        }
        let mut broken = None;
        let (record, ticks, offset) = match self.phase {
            Phase::Done => return Ok(Poll::Ended),
            Phase::Failed => return Err(io::Error::new(io::ErrorKind::BrokenPipe, "the source failed; restart it")),
            Phase::Clock => {
                self.phase = if self.payload.is_empty() { Phase::End } else { Phase::Raw };
                (Record::Clock { wrap_bits: if self.format == EvtFormat::Evt3 { 24 } else { WRAP_BITS }, reason: self.opening }, None, None)
            }
            Phase::Raw => {
                if self.pending.is_none() { self.pending = self.scan.next(); }
                let crossed = self.pending.as_ref().map_or(0, |c| c.breaks);
                if self.has_breaks && crossed > self.epoch_breaks {
                    (self.epoch, self.epoch_breaks, self.seq) = (self.epoch + 1, crossed, self.seq + 1);
                    let wrap_bits = if self.format == EvtFormat::Evt3 { 24 } else { WRAP_BITS };
                    return Ok(Poll::Packet(self.packet(Record::Clock { wrap_bits, reason: unievent_contract::ClockReason::Unknown }, None, &[], Extensions::NONE)));
                }
                let c = self.pending.as_ref().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing replay packet"))?;
                let ticks = c.ticks.or(self.first_tick.map(|t| (t, t)));
                if let (Mode::SensorTime, Some((lo, _))) = (self.o.mode, ticks) {
                    let (at, first) = *self.anchor.get_or_insert_with(|| (self.pacer.now(), lo));
                    let due = at + Duration::from_micros(lo.saturating_sub(first));
                    if due > deadline {
                        self.pacer.sleep_until(deadline);
                        return Ok(Poll::Pending);
                    }
                    self.pacer.sleep_until(due);
                }
                if let Err(e) = self.tap.read((c.end - c.start) as u64) {
                    self.phase = Phase::Failed;
                    return Err(e);
                }
                self.progress = ticks.map(|(_, hi)| self.progress.map_or(hi, |p| p.max(hi))).or(self.progress);
                self.cursor += 1;
                let more = if self.scan.at < self.payload.len() { Phase::Raw } else { Phase::End };
                self.phase = match (lateness, self.progress) {
                    (Some(l), Some(p)) => Phase::Mark(p.saturating_sub(l)),
                    _ => more,
                };
                let (start, end) = (c.start, c.end);
                broken = self.has_breaks.then_some(c.breaks);
                self.pending = None;
                (Record::RawPacket(&self.payload[start..end]), ticks, Some(start as u64))
            }
            Phase::Mark(tick) => {
                self.phase = if self.scan.at < self.payload.len() { Phase::Raw } else { Phase::End };
                (Record::Progress(Progress::Watermark { tick, lateness: lateness.unwrap_or(0) }), None, None)
            }
            Phase::End => {
                self.phase = Phase::Done;
                broken = self.has_breaks.then_some(self.total_breaks.max(self.scan.crossed));
                (Record::End { last_committed_seq: self.seq, tail: if self.stopping || self.raw_file { Tail::Uncertain(unievent_core::count::Count::at_least(unievent_core::Unit::Events, 0)) } else { Tail::Complete } }, None, None)
            }
        };
        self.seq += 1;
        let Some(at) = offset else {
            if let (Some(n), Record::End { .. }) = (broken, &record) {
                let ev = [Evidence { counter: BREAKS, cause: cause::DISCONTINUITY, unit: unievent_core::Unit::Frames, value: Some(n), saturated: false, wrapped: false }];
                let p = self.packet(record, ticks, &ev, Extensions::NONE);
                return framed(&mut self.frame, &p).map(Poll::Packet);
            }
            return Ok(Poll::Packet(self.packet(record, ticks, &[], Extensions::NONE)));
        };
        let body = at.to_le_bytes();
        let ext = [Extension { kind: Extension::SOURCE_OFFSET, critical: false, body: &body }];
        let ev = broken.map(|n| [Evidence { counter: BREAKS, cause: cause::DISCONTINUITY, unit: unievent_core::Unit::Frames, value: Some(n), saturated: false, wrapped: false }]);
        let p = self.packet(record, ticks, ev.as_ref().map_or(&[][..], |e| &e[..]), ext[..].into());
        framed(&mut self.frame, &p).map(Poll::Packet)
    }

    fn control(&self) -> Arc<dyn Control> {
        Arc::new(NoControl)
    }

    fn finished(&self) -> bool {
        matches!(self.phase, Phase::Done) && !self.stopping
    }

    fn stop(&mut self) {
        self.stopping = true;
    }

    fn restart(&mut self) -> io::Result<()> {
        self.o.boot = BootId(self.o.boot.0.wrapping_add(1));
        self.decl.identity.boot = self.o.boot;
        (self.seq, self.cursor, self.phase, self.progress) = (0, 0, Phase::Clock, None);
        (self.epoch, self.epoch_breaks) = (1, 0);
        self.opening = unievent_contract::ClockReason::Restart;
        self.scan = self.scan.fresh();
        self.pending = None;
        (self.stopping, self.anchor) = (false, None);
        Ok(())
    }
}

/// What a replay run must carry: the recording's bytes, and the ticks a decoder reading them from byte 0 finds.
/// Replay has no configuration facility, Decoded records or counters. A whole caller-supplied
/// payload completes; a run stopped after an explicit unit count has an unknown Events suffix.
pub struct FileTruth<'a>(pub &'a [u8]);

impl Truth for FileTruth<'_> {
    fn expect(&self, units: Option<u64>, requests: &[Request]) -> Result<Expected, String> {
        if let Some(r) = requests.first() {
            return Err(format!("replay declares no facility {:?}", r.facility));
        }
        let read = units.map_or(Some(self.0.len()), |n| usize::try_from(n).ok().filter(|&n| n <= self.0.len()));
        let bytes = &self.0[..read.ok_or_else(|| format!("{units:?} bytes read of {}", self.0.len()))?];
        Ok(Expected { bytes: bytes.to_vec(), ticks: word_ticks(bytes), tail: units.map(|_| Tail::Uncertain(unievent_core::count::Count::at_least(unievent_core::Unit::Events, 0))), ..Expected::default() })
    }
}

/// `(offset, tick)` of every event and trigger in EVT 2.1 `bytes`, decoded from byte 0.
pub fn word_ticks(bytes: &[u8]) -> Vec<(u64, u64)> {
    struct Ticks(Vec<u64>);
    impl Sink for Ticks {
        fn cd_vector(&mut self, _x0: u16, _y: u16, _p: u8, t: Timestamp, _mask: u32) {
            self.0.push(t as u64);
        }
        fn trigger(&mut self, t: Timestamp, _id: u8, _value: bool) {
            self.0.push(t as u64);
        }
        fn others(&mut self, _: i64, _: u16, _: u32) {}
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

impl std::fmt::Display for OpenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "replay open: {self:?}") }
}
impl std::error::Error for OpenError {}
