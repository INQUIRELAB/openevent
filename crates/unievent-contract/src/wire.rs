//! Wire format v1.1 (alpha), with v1.0 read compatibility: little-endian; an 80-byte fixed header, 16-byte counter entries and 8-byte-aligned
//! extensions (together `header_len`), the payload, and a CRC-32C trailer. The byte table in `CONTRACT.md` is the
//! authority; this file implements it.

use crate::crc::crc32c;
use crate::record::{
    ClockReason, Config, ConfigOutcome, Coverage, Entries, Evidence, Extension, Extensions, Packet, Progress, Record, Repr, StreamTail as Tail,
    Trigger,
};
use unievent_core::count::Count;
use unievent_core::{BootId, Certainty, ClockEpochId, ConfigEpochId, ConfigRef, EventCD, StreamId, Unit};

pub(crate) const ENTRY: usize = 16;
const MAGIC: [u8; 4] = [0x89, b'U', b'E', b'P'];
const VERSION: u8 = 1;
const MINOR: u8 = 1;
const FIXED: usize = 80;
const CRC: usize = 4;
const EXT_HEAD: usize = 8;

const TICKS: u16 = 1;
const CONFIRMED: u16 = 2;
const CRC_PAYLOAD: u16 = 4;

const ABSENT: u8 = 1;
const SATURATED: u8 = 2;
const WRAPPED: u8 = 4;

const CRITICAL: u8 = 1;

// Wire code = index + 1, so a zeroed byte is never a valid code.
const UNITS: [Unit; 5] = [Unit::Events, Unit::Words, Unit::Bytes, Unit::Frames, Unit::Packets];
const OUTCOMES: [ConfigOutcome; 4] =
    [ConfigOutcome::Committed, ConfigOutcome::PartiallyApplied, ConfigOutcome::Failed, ConfigOutcome::EffectiveUnknown];
const CERTAINTIES: [Certainty; 3] = [Certainty::Exact, Certainty::Bounded, Certainty::Unknown];

// Data kinds, then control kinds (CONFIG on).
const RAW: u8 = 1;
const DECODED: u8 = 2;
const TRIGGER: u8 = 3;
const AUX: u8 = 4;
const CONFIG: u8 = 5;
const CLOCK: u8 = 6;
const PROGRESS: u8 = 7;
const END: u8 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireError {
    /// The buffer is shorter than `needed` bytes.
    TooShort { needed: usize },
    BadMagic,
    UnknownVersion(u8),
    /// `header_len` is not a multiple of 8, runs past the buffer, or disagrees with the counters and extensions.
    HeaderLen,
    /// `payload_len` disagrees with the buffer or with the layout of the payload kind.
    PayloadLen,
    /// The counter entries run past the buffer.
    CounterCount,
    Crc { stored: u32, computed: u32 },
    /// A critical extension this reader does not know.
    UnknownCritical(u16),
    /// A field holds a value v1 does not define, a reserved byte is not zero, or two fields contradict each other.
    BadField(&'static str),
}

/// A wire entry of `ENTRY` bytes. Public in a private module, so no other crate can implement it.
pub trait Entry: Copy {
    /// `None` when the bytes are not a valid entry.
    fn read(b: &[u8]) -> Option<Self>;
    fn write(&self, b: &mut [u8]);
}

impl Entry for Evidence {
    fn read(b: &[u8]) -> Option<Self> {
        let flags = byte(b, 13);
        if flags & !(ABSENT | SATURATED | WRAPPED) != 0 || u16_at(b, 14) != 0 {
            return None;
        }
        let value = match (flags & ABSENT != 0, u64_at(b, 0)) {
            (false, v) => Some(v),
            (true, 0) if flags == ABSENT => None,
            _ => return None,
        };
        Some(Evidence {
            counter: u16_at(b, 8),
            cause: u16_at(b, 10),
            unit: from_code(&UNITS, byte(b, 12))?,
            value,
            saturated: flags & SATURATED != 0,
            wrapped: flags & WRAPPED != 0,
        })
    }
    fn write(&self, b: &mut [u8]) {
        let flags = bit(self.value.is_none(), ABSENT) | bit(self.saturated, SATURATED) | bit(self.wrapped, WRAPPED);
        put(b, 0, &self.value.unwrap_or(0).to_le_bytes());
        put(b, 8, &self.counter.to_le_bytes());
        put(b, 10, &self.cause.to_le_bytes());
        put(b, 12, &[code(&UNITS, self.unit), flags, 0, 0]);
    }
}

impl Entry for EventCD {
    fn read(b: &[u8]) -> Option<Self> {
        // A tick above i64::MAX reads negative here, and `check` refuses it.
        (u16_at(b, 6) == 0).then(|| EventCD { x: u16_at(b, 0), y: u16_at(b, 2), p: u16_at(b, 4) as i16, t: u64_at(b, 8) as i64 })
    }
    fn write(&self, b: &mut [u8]) {
        put(b, 0, &self.to_le_bytes());
    }
}

impl Entry for Trigger {
    fn read(b: &[u8]) -> Option<Self> {
        let value = match byte(b, 1) {
            0 => false,
            1 => true,
            _ => return None,
        };
        (take::<6>(b, 2) == [0; 6]).then(|| Trigger { t: u64_at(b, 8), id: byte(b, 0), value })
    }
    fn write(&self, b: &mut [u8]) {
        put(b, 0, &[self.id, self.value as u8, 0, 0, 0, 0, 0, 0]);
        put(b, 8, &self.t.to_le_bytes());
    }
}

/// One `SOURCE_OFFSET` extension (`offset`) in its 16 wire bytes, for [`Extensions::wire`].
pub(crate) fn source_offset_wire(offset: u64) -> [u8; 16] {
    let mut b = [0u8; 16];
    put(&mut b, 0, &Extension::SOURCE_OFFSET.to_le_bytes());
    put(&mut b, 4, &8u32.to_le_bytes());
    put(&mut b, EXT_HEAD, &offset.to_le_bytes());
    b
}

/// Whether `w` is a run of well-formed extensions as a decoder accepts them (layout, flags, zero padding).
pub(crate) fn extensions_ok(mut w: &[u8]) -> bool {
    while !w.is_empty() {
        let Some((e, rest)) = next_extension(w) else { return false };
        let padding = &w[EXT_HEAD + e.body.len()..w.len() - rest.len()];
        if byte(w, 2) & !CRITICAL != 0 || byte(w, 3) != 0 || padding.iter().any(|&b| b != 0) {
            return false;
        }
        w = rest;
    }
    true
}

/// The extension at the front of `w` and the bytes after its padding, or `None` when it does not fit.
pub(crate) fn next_extension(w: &[u8]) -> Option<(Extension<'_>, &[u8])> {
    let len = u32_at(w, 4) as usize;
    let size = len.checked_add(EXT_HEAD + 7)? & !7;
    let body = w.get(EXT_HEAD..EXT_HEAD + len)?;
    let rest = w.get(size..)?;
    Some((Extension { kind: u16_at(w, 0), critical: byte(w, 2) & CRITICAL != 0, body }, rest))
}

impl<'a> Packet<'a> {
    /// Writes the packet to the front of `out` and returns its length. `TooShort` states the length needed, so a
    /// call with an empty buffer sizes one.
    pub fn encode(&self, out: &mut [u8]) -> Result<usize, WireError> {
        let layout = self.layout()?;
        let total = self.write_unsealed(out, layout)?;
        let body = total - CRC;
        let covered = if self.coverage == Coverage::Packet { body } else { layout.0 };
        let crc = crc32c(&out[..covered]);
        put(out, body, &crc.to_le_bytes());
        Ok(total)
    }

    /// The wire length, CRC included, of a packet that meets the single-packet rules, which it checks once.
    pub fn wire_len(&self) -> Result<usize, WireError> {
        self.layout().map(|l| l.2)
    }

    /// Writes a packet already checked ([`Packet::validate`], [`Admission`](crate::Admission) or
    /// [`Packet::wire_len`]) to the front of `out` without checking the rules again and without its CRC: the
    /// trailer's 4 bytes are left as they are, for [`Packet::sealing_crc`] to fill when the bytes cross a link. For
    /// a holder that keeps a packet in its own memory (a session's slot); `TooShort` states the length needed. A
    /// packet that breaks the rules is written as it is, and every decoder that checks refuses it.
    pub fn encode_unsealed(&self, out: &mut [u8]) -> Result<usize, WireError> {
        if self.coverage != Coverage::Packet { return Err(WireError::BadField("coverage")); }
        let layout = self.raw_layout()?;
        self.write_unsealed(out, layout)
    }

    /// The header, evidence, extensions and payload, without the CRC.
    fn write_unsealed(&self, out: &mut [u8], (header_len, payload_len, total): (usize, usize, usize)) -> Result<usize, WireError> {
        let n = self.evidence.len() as u8;
        let Some(out) = out.get_mut(..total) else {
            return Err(WireError::TooShort { needed: total });
        };

        let (lo, hi) = self.ticks.unwrap_or((0, 0));
        let (confirmed, config) = match self.config {
            ConfigRef::Confirmed(t) => (true, t),
            ConfigRef::Transition(t) => (false, t),
        };
        let flags =
            bit(self.ticks.is_some(), TICKS) | bit(confirmed, CONFIRMED) | bit(self.coverage == Coverage::Packet, CRC_PAYLOAD);
        let (head, rest) = out.split_at_mut(header_len);
        head.fill(0);
        put(head, 0, &MAGIC);
        put(head, 4, &[VERSION, kind(&self.record)]);
        put(head, 6, &(header_len as u16).to_le_bytes());
        put(head, 8, &(payload_len as u32).to_le_bytes());
        put(head, 12, &flags.to_le_bytes());
        put(head, 14, &[n, MINOR]);
        put(head, 16, &self.stream.0.to_le_bytes());
        put(head, 20, &self.tick_hz.to_le_bytes());
        put(head, 24, &self.boot.0.to_le_bytes());
        put(head, 32, &self.seq.to_le_bytes());
        put(head, 40, &self.clock_epoch.0.to_le_bytes());
        put(head, 48, &config.0.to_le_bytes());
        put(head, 56, &lo.to_le_bytes());
        put(head, 64, &hi.to_le_bytes());
        put(head, 72, &self.contract.to_le_bytes());
        for (e, b) in self.evidence.iter().zip(head[FIXED..].chunks_exact_mut(ENTRY)) {
            e.write(b);
        }
        let mut at = FIXED + ENTRY * n as usize;
        for e in self.extensions.iter() {
            put(head, at, &e.kind.to_le_bytes());
            put(head, at + 2, &[e.critical as u8]);
            put(head, at + 4, &(e.body.len() as u32).to_le_bytes());
            put(head, at + EXT_HEAD, e.body);
            at += (EXT_HEAD + e.body.len() + 7) & !7;
        }

        let (pay, _) = rest.split_at_mut(payload_len);
        write_payload(&self.record, pay);
        Ok(total)
    }

    /// The CRC-32C a wire packet's trailer holds, from `body`, its bytes before the trailer: the seal of
    /// [`Packet::encode_unsealed`].
    pub fn sealing_crc(body: &[u8]) -> Result<u32, WireError> {
        if body.len() < FIXED {
            return Err(WireError::TooShort { needed: FIXED + CRC });
        }
        let header_len = u16_at(body, 6) as usize;
        if header_len > body.len() {
            return Err(WireError::HeaderLen);
        }
        let covered = if u16_at(body, 12) & CRC_PAYLOAD != 0 { body.len() } else { header_len };
        Ok(crc32c(&body[..covered]))
    }

    /// Reads a packet that this process wrote with [`Packet::encode_unsealed`] (or [`Packet::encode`]) into memory
    /// only it writes: the layout is parsed, but neither the CRC nor the single-packet rules nor each entry are
    /// checked again. Any input yields a packet or a typed error, never a panic; for bytes from a link, use
    /// [`Packet::decode`].
    pub fn decode_trusted(buf: &'a [u8]) -> Result<Packet<'a>, WireError> {
        match buf.len().checked_sub(CRC) {
            Some(n) => Self::decode_unsealed(&buf[..n]),
            None => Err(WireError::TooShort { needed: FIXED + CRC }),
        }
    }

    /// As [`Packet::decode_trusted`], from `body`, the packet's bytes before its CRC trailer, which need not be
    /// written yet.
    pub fn decode_unsealed(body: &'a [u8]) -> Result<Packet<'a>, WireError> {
        if body.len() < FIXED {
            return Err(WireError::TooShort { needed: FIXED + CRC });
        }
        let header_len = u16_at(body, 6) as usize;
        let flags = u16_at(body, 12);
        let counted = FIXED + ENTRY * byte(body, 14) as usize;
        if header_len < counted || header_len > body.len() {
            return Err(WireError::HeaderLen);
        }
        if header_len.checked_add(u32_at(body, 8) as usize) != Some(body.len()) {
            return Err(WireError::PayloadLen);
        }
        let t = ConfigEpochId(u64_at(body, 48));
        Ok(Packet {
            stream: StreamId(u32_at(body, 16)),
            boot: BootId(u64_at(body, 24)),
            contract: u64_at(body, 72),
            seq: u64_at(body, 32),
            clock_epoch: ClockEpochId(u64_at(body, 40)),
            tick_hz: u32_at(body, 20),
            ticks: (flags & TICKS != 0).then(|| (u64_at(body, 56), u64_at(body, 64))),
            config: if flags & CONFIRMED != 0 { ConfigRef::Confirmed(t) } else { ConfigRef::Transition(t) },
            coverage: if flags & CRC_PAYLOAD != 0 { Coverage::Packet } else { Coverage::Header },
            evidence: Entries(Repr::Wire(&body[FIXED..counted])),
            extensions: Extensions(Repr::Wire(&body[counted..header_len])),
            record: read_payload_trusted(byte(body, 5), &body[header_len..], byte(body, 15))?,
        })
    }
}

impl<'a> Packet<'a> {
    /// Reads the one packet `buf` holds, borrowing its bytes. Transports frame packets (a DMA buffer, an MCAP
    /// message, a file record), so trailing bytes are an error. Every input yields a packet or a typed error.
    pub fn decode(buf: &'a [u8]) -> Result<Packet<'a>, WireError> {
        if buf.len() < FIXED + CRC {
            return Err(WireError::TooShort { needed: FIXED + CRC });
        }
        if take::<4>(buf, 0) != MAGIC {
            return Err(WireError::BadMagic);
        }
        if byte(buf, 4) != VERSION {
            return Err(WireError::UnknownVersion(byte(buf, 4)));
        }
        let header_len = u16_at(buf, 6) as usize;
        let flags = u16_at(buf, 12);
        let counted = FIXED + ENTRY * byte(buf, 14) as usize;
        if counted + CRC > buf.len() {
            return Err(WireError::CounterCount);
        }
        // Counters end on an 8-byte boundary and every extension fills a multiple of 8, so the extension walk
        // refuses any header_len that is not a multiple of 8.
        if header_len < counted || header_len + CRC > buf.len() {
            return Err(WireError::HeaderLen);
        }
        if header_len.checked_add(u32_at(buf, 8) as usize).and_then(|b| b.checked_add(CRC)) != Some(buf.len()) {
            return Err(WireError::PayloadLen);
        }
        let body = buf.len() - CRC;
        let covered = if flags & CRC_PAYLOAD != 0 { body } else { header_len };
        let (stored, computed) = (u32_at(buf, body), crc32c(&buf[..covered]));
        if stored != computed {
            return Err(WireError::Crc { stored, computed });
        }

        let mut ext = &buf[counted..header_len];
        while !ext.is_empty() {
            let Some((e, rest)) = next_extension(ext) else {
                return Err(WireError::HeaderLen);
            };
            let padding = &ext[EXT_HEAD + e.body.len()..ext.len() - rest.len()];
            if byte(ext, 2) & !CRITICAL != 0 || byte(ext, 3) != 0 || padding.iter().any(|&b| b != 0) {
                return Err(WireError::BadField("extension"));
            }
            ext = rest;
        }
        if flags & !(TICKS | CONFIRMED | CRC_PAYLOAD) != 0 {
            return Err(WireError::BadField("flags"));
        }
        let minor = byte(buf, 15);
        if minor > MINOR {
            return Err(WireError::BadField("minor_version"));
        }
        if minor >= 1 && flags & CRC_PAYLOAD == 0 {
            return Err(WireError::BadField("coverage"));
        }
        let (lo, hi) = (u64_at(buf, 56), u64_at(buf, 64));
        let ticks = match (flags & TICKS != 0, lo | hi) {
            (true, _) => Some((lo, hi)),
            (false, 0) => None,
            (false, _) => return Err(WireError::BadField("ticks")),
        };
        let evidence = &buf[FIXED..counted];
        if evidence.chunks_exact(ENTRY).any(|c| Evidence::read(c).is_none()) {
            return Err(WireError::BadField("evidence"));
        }
        let t = ConfigEpochId(u64_at(buf, 48));
        let packet = Packet {
            stream: StreamId(u32_at(buf, 16)),
            boot: BootId(u64_at(buf, 24)),
            contract: u64_at(buf, 72),
            seq: u64_at(buf, 32),
            clock_epoch: ClockEpochId(u64_at(buf, 40)),
            tick_hz: u32_at(buf, 20),
            ticks,
            config: if flags & CONFIRMED != 0 { ConfigRef::Confirmed(t) } else { ConfigRef::Transition(t) },
            coverage: if flags & CRC_PAYLOAD != 0 { Coverage::Packet } else { Coverage::Header },
            evidence: Entries(Repr::Wire(evidence)),
            extensions: Extensions(Repr::Wire(&buf[counted..header_len])),
            record: read_payload(byte(buf, 5), &buf[header_len..body], minor)?,
        };
        check(&packet)?;
        Ok(packet)
    }
}

impl Packet<'_> {
    /// The single-packet rules (`CONTRACT.md`, "A decoder refuses"): `Ok` exactly when [`Packet::encode`] writes the
    /// packet into a buffer of the size it states, except legacy Header coverage remains valid for admission. A decoded packet has met them; [`Admission`](crate::Admission)
    /// checks them again, since a packet built in memory reaches it without a wire round trip.
    pub fn validate(&self) -> Result<(), WireError> {
        check(self)?;
        self.raw_layout().map(|_| ())
    }

    /// `header_len`, `payload_len` and the total length, CRC included, of a packet that meets the rules.
    fn layout(&self) -> Result<(usize, usize, usize), WireError> {
        check(self)?;
        if self.coverage != Coverage::Packet { return Err(WireError::BadField("coverage")); }
        self.raw_layout()
    }

    /// The lengths, without the single-packet rules.
    fn raw_layout(&self) -> Result<(usize, usize, usize), WireError> {
        let n = u8::try_from(self.evidence.len()).map_err(|_| WireError::BadField("evidence"))?;
        let ext_len = self
            .extensions
            .iter()
            .try_fold(0usize, |sum, e| e.body.len().checked_add(EXT_HEAD + 7).and_then(|s| sum.checked_add(s & !7)));
        let header_len = ext_len
            .and_then(|x| x.checked_add(FIXED + ENTRY * n as usize))
            .and_then(|h| u16::try_from(h).ok())
            .ok_or(WireError::BadField("extensions"))? as usize;
        let payload_len = u32::try_from(payload_len(&self.record)).map_err(|_| WireError::BadField("payload_len"))? as usize;
        let total = header_len.checked_add(payload_len).and_then(|b| b.checked_add(CRC)).ok_or(WireError::BadField("payload_len"))?;
        Ok((header_len, payload_len, total))
    }
}

/// The rules shared by encode, decode and [`Packet::validate`], so none writes or accepts a packet another refuses.
fn check(p: &Packet) -> Result<(), WireError> {
    let rule = |ok: bool, field| if ok { Ok(()) } else { Err(WireError::BadField(field)) };
    let kind = kind(&p.record);
    rule(p.seq != 0 || p.is_bare_heartbeat(), "seq")?;
    rule((p.clock_epoch.0 == 0) == (p.tick_hz == 0), "clock_epoch")?;
    if let Some((lo, hi)) = p.ticks {
        rule(lo <= hi && p.tick_hz != 0, "ticks")?;
    }
    rule(kind <= DECODED || p.coverage == Coverage::Packet, "coverage")?;
    rule(p.config != ConfigRef::Confirmed(ConfigEpochId(0)), "config")?;
    // Every entry the packet counts must read: one that iteration would skip is never let through unchecked.
    rule(p.evidence.iter().count() == p.evidence.len(), "evidence")?;
    let mut last = 0;
    for e in p.evidence.iter() {
        rule(e.counter > last && crate::cause::registered(e.cause) && (e.value.is_some() || !(e.saturated || e.wrapped)), "evidence")?;
        last = e.counter;
    }
    // A wire region whose extensions do not all parse would iterate short: never let through unchecked.
    if let crate::record::Repr::Wire(w) = p.extensions.0 {
        rule(extensions_ok(w), "extension")?;
    }
    let mut offsets = 0;
    for e in p.extensions.iter() {
        match e.kind {
            0 => return Err(WireError::BadField("extension")),
            Extension::SOURCE_OFFSET => {
                offsets += 1;
                // source_bytes: a RawPacket, an 8-byte body, and an end that fits in u64.
                rule(!e.critical && offsets == 1 && p.source_bytes().is_some(), "extension")?;
            }
            k if e.critical => return Err(WireError::UnknownCritical(k)),
            _ => {}
        }
    }
    let in_span = |t: u64| p.ticks.map_or(true, |(lo, hi)| lo <= t && t <= hi);
    match p.record {
        Record::Decoded(e) => {
            rule(e.is_empty() || p.tick_hz != 0, "clock")?;
            rule(e.iter().count() == e.len(), "event")?;
            e.iter().try_for_each(|ev| rule(ev.t >= 0, "event").and(rule(in_span(ev.t as u64), "span")))
        }
        Record::Trigger(e) => {
            rule(e.is_empty() || p.tick_hz != 0, "clock")?;
            rule(e.iter().count() == e.len(), "trigger")?;
            e.iter().try_for_each(|tr| rule(in_span(tr.t), "span"))
        }
        Record::Progress(Progress::Watermark { .. }) => rule(p.tick_hz != 0, "clock"),
        Record::Aux { channel, .. } => rule(channel != 0, "channel"),
        Record::Config(c) => {
            let unknown = c.outcome == ConfigOutcome::EffectiveUnknown;
            rule(unknown == (c.confidence == Certainty::Unknown), "confidence")?;
            rule(!unknown || c.effective.is_empty(), "effective")?;
            let (confirmed, t) = match p.config {
                ConfigRef::Confirmed(t) => (true, t.0),
                ConfigRef::Transition(t) => (false, t.0),
            };
            let ok = match c.outcome {
                ConfigOutcome::Committed => confirmed,
                ConfigOutcome::Failed if c.confidence == Certainty::Exact => confirmed,
                // Nothing written: confirmed exactly when the state before was, which admission checks.
                ConfigOutcome::Failed => !confirmed || c.attempted.is_empty(),
                _ => !confirmed,
            };
            rule(ok && t != 0, "config")
        }
        Record::Clock { wrap_bits, .. } => {
            rule((1..=64).contains(&wrap_bits), "wrap_bits")?;
            rule(p.clock_epoch.0 != 0, "clock_epoch")
        }
        Record::End { last_committed_seq, .. } => rule(last_committed_seq < p.seq, "last_committed_seq"),
        _ => Ok(()),
    }
}

fn kind(r: &Record) -> u8 {
    match r {
        Record::RawPacket(_) => RAW,
        Record::Decoded(_) => DECODED,
        Record::Trigger(_) => TRIGGER,
        Record::Aux { .. } => AUX,
        Record::Config(_) => CONFIG,
        Record::Clock { .. } => CLOCK,
        Record::Progress(_) => PROGRESS,
        Record::End { .. } => END,
    }
}

fn payload_len(r: &Record) -> u64 {
    match r {
        Record::RawPacket(b) => b.len() as u64,
        Record::Decoded(e) => (e.len() * ENTRY) as u64,
        Record::Trigger(e) => (e.len() * ENTRY) as u64,
        Record::Aux { data, .. } => data.len() as u64 + 8,
        Record::Config(c) => [c.requested, c.validated, c.attempted, c.effective].iter().map(|v| v.len() as u64).sum::<u64>() + 20,
        Record::Clock { .. } => 8,
        Record::Progress(_) => 24,
        Record::End { .. } => 32,
    }
}

fn write_payload(r: &Record, pay: &mut [u8]) {
    match *r {
        Record::RawPacket(b) => put(pay, 0, b),
        Record::Decoded(e) => e.iter().zip(pay.chunks_exact_mut(ENTRY)).for_each(|(ev, b)| ev.write(b)),
        Record::Trigger(e) => e.iter().zip(pay.chunks_exact_mut(ENTRY)).for_each(|(tr, b)| tr.write(b)),
        Record::Aux { channel, data } => {
            let [c0, c1] = channel.to_le_bytes();
            put(pay, 0, &[c0, c1, 0, 0, 0, 0, 0, 0]);
            put(pay, 8, data);
        }
        Record::Config(c) => {
            put(pay, 0, &[code(&OUTCOMES, c.outcome), code(&CERTAINTIES, c.confidence), 0, 0]);
            let mut at = 20;
            for (i, v) in [c.requested, c.validated, c.attempted, c.effective].into_iter().enumerate() {
                put(pay, 4 + 4 * i, &(v.len() as u32).to_le_bytes());
                put(pay, at, v);
                at += v.len();
            }
        }
        Record::Clock { wrap_bits, reason } => put(pay, 0, &[wrap_bits, reason as u8, 0, 0, 0, 0, 0, 0]),
        Record::Progress(p) => {
            let (variant, tick, lateness) = match p {
                Progress::Heartbeat => (1, 0, 0),
                Progress::Watermark { tick, lateness } => (2, tick, lateness),
            };
            put(pay, 0, &[variant, 0, 0, 0, 0, 0, 0, 0]);
            put(pay, 8, &tick.to_le_bytes());
            put(pay, 16, &lateness.to_le_bytes());
        }
        Record::End { last_committed_seq, tail } => {
            let (variant, unit, has_hi, lo, hi) = match tail {
                Tail::Complete => (1, 0, 0, 0, 0),
                Tail::Uncertain(c) => (2, code(&UNITS, c.unit()), c.hi().is_some() as u8, c.lo(), c.hi().unwrap_or(0)),
            };
            put(pay, 0, &last_committed_seq.to_le_bytes());
            put(pay, 8, &[variant, unit, has_hi, 0, 0, 0, 0, 0]);
            put(pay, 16, &lo.to_le_bytes());
            put(pay, 24, &hi.to_le_bytes());
        }
    }
}

/// Validated fixed-size entries, or the error naming the entry kind.
fn entries<'a, T: Entry>(p: &'a [u8], name: &'static str, strict: bool) -> Result<Entries<'a, T>, WireError> {
    if p.len() % ENTRY != 0 {
        return Err(WireError::PayloadLen);
    }
    if strict && p.chunks_exact(ENTRY).any(|c| T::read(c).is_none()) {
        return Err(WireError::BadField(name));
    }
    Ok(Entries(Repr::Wire(p)))
}

fn read_payload(kind: u8, p: &[u8], minor: u8) -> Result<Record<'_>, WireError> {
    read_payload_as(kind, p, true, minor)
}

/// As [`read_payload`], without checking each entry: for [`Packet::decode_trusted`].
fn read_payload_trusted(kind: u8, p: &[u8], minor: u8) -> Result<Record<'_>, WireError> {
    read_payload_as(kind, p, false, minor)
}

fn read_payload_as(kind: u8, p: &[u8], strict: bool, minor: u8) -> Result<Record<'_>, WireError> {
    let fixed = |n: usize, reserved: core::ops::Range<usize>| {
        if p.len() != n {
            Err(WireError::PayloadLen)
        } else if p[reserved].iter().any(|&b| b != 0) {
            Err(WireError::BadField("reserved"))
        } else {
            Ok(())
        }
    };
    let bad = WireError::BadField;
    Ok(match kind {
        RAW => Record::RawPacket(p),
        DECODED => Record::Decoded(entries(p, "event", strict)?),
        TRIGGER => Record::Trigger(entries(p, "trigger", strict)?),
        AUX => {
            if p.len() < 8 {
                return Err(WireError::PayloadLen);
            }
            if take::<6>(p, 2) != [0; 6] {
                return Err(bad("reserved"));
            }
            Record::Aux { channel: u16_at(p, 0), data: &p[8..] }
        }
        CONFIG => {
            if p.len() < 20 {
                return Err(WireError::PayloadLen);
            }
            if u16_at(p, 2) != 0 {
                return Err(bad("reserved"));
            }
            let lens = [0, 1, 2, 3].map(|i| u32_at(p, 4 + 4 * i) as u64);
            if lens.iter().sum::<u64>() + 20 != p.len() as u64 {
                return Err(WireError::PayloadLen);
            }
            let mut at = 20;
            let mut next = |len: u64| {
                let v = &p[at..at + len as usize];
                at += len as usize;
                v
            };
            Record::Config(Config {
                requested: next(lens[0]),
                validated: next(lens[1]),
                attempted: next(lens[2]),
                effective: next(lens[3]),
                outcome: from_code(&OUTCOMES, byte(p, 0)).ok_or(bad("outcome"))?,
                confidence: from_code(&CERTAINTIES, byte(p, 1)).ok_or(bad("confidence"))?,
            })
        }
        CLOCK => {
            fixed(8, if minor == 0 { 1..8 } else { 2..8 })?;
            let reason = match byte(p, 1) {
                0 => ClockReason::Unknown,
                1 => ClockReason::Declared,
                2 => ClockReason::Reset,
                3 => ClockReason::Restart,
                _ => return Err(bad("clock_reason")),
            };
            Record::Clock { wrap_bits: byte(p, 0), reason }
        }
        PROGRESS => {
            fixed(24, 1..8)?;
            let (tick, lateness) = (u64_at(p, 8), u64_at(p, 16));
            Record::Progress(match (byte(p, 0), tick | lateness) {
                (1, 0) => Progress::Heartbeat,
                (2, _) => Progress::Watermark { tick, lateness },
                _ => return Err(bad("progress")),
            })
        }
        END => {
            fixed(32, 11..16)?;
            let (lo, hi) = (u64_at(p, 16), u64_at(p, 24));
            let tail = match (byte(p, 8), byte(p, 10)) {
                (1, 0) if byte(p, 9) == 0 && lo | hi == 0 => Tail::Complete,
                (2, has_hi @ (0 | 1)) => {
                    let unit = from_code(&UNITS, byte(p, 9)).ok_or(bad("tail"))?;
                    Tail::Uncertain(match has_hi {
                        1 => Count::between(unit, lo, hi).ok_or(bad("tail"))?,
                        _ if hi == 0 => Count::at_least(unit, lo),
                        _ => return Err(bad("tail")),
                    })
                }
                _ => return Err(bad("tail")),
            };
            Record::End { last_committed_seq: u64_at(p, 0), tail }
        }
        _ => return Err(bad("kind")),
    })
}

fn bit<T: Default>(on: bool, b: T) -> T {
    if on {
        b
    } else {
        T::default()
    }
}

fn code<T: PartialEq>(table: &[T], v: T) -> u8 {
    table.iter().position(|x| *x == v).map_or(0, |i| i as u8 + 1)
}

fn from_code<T: Copy>(table: &[T], c: u8) -> Option<T> {
    table.get((c as usize).wrapping_sub(1)).copied()
}

// Readers and writers that cannot panic: callers check lengths first, and an out-of-range read yields zeros.
fn take<const N: usize>(b: &[u8], at: usize) -> [u8; N] {
    let mut a = [0; N];
    if let Some(s) = b.get(at..at.saturating_add(N)) {
        a.copy_from_slice(s);
    }
    a
}

fn byte(b: &[u8], at: usize) -> u8 {
    b.get(at).copied().unwrap_or(0)
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(take(b, at))
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(take(b, at))
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(take(b, at))
}

fn put(b: &mut [u8], at: usize, v: &[u8]) {
    if let Some(d) = b.get_mut(at..at.saturating_add(v.len())) {
        d.copy_from_slice(v);
    }
}


impl core::fmt::Display for WireError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::TooShort { needed } => write!(f, "packet buffer needs {needed} bytes"),
            Self::BadMagic => f.write_str("invalid packet magic"),
            Self::UnknownVersion(v) => write!(f, "unsupported wire version {v}"),
            Self::HeaderLen => f.write_str("invalid packet header length"),
            Self::PayloadLen => f.write_str("invalid packet payload length"),
            Self::CounterCount => f.write_str("packet counter entries exceed the buffer"),
            Self::Crc { stored, computed } => write!(f, "packet CRC mismatch: stored {stored:08x}, computed {computed:08x}"),
            Self::UnknownCritical(kind) => write!(f, "unknown critical packet extension {kind}"),
            Self::BadField(field) => write!(f, "invalid packet field: {field}"),
        }
    }
}
impl core::error::Error for WireError {}
