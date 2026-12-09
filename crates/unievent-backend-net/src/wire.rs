//! The two wire formats a network source reads, and the cutting of sensor words into self-contained packets.
//!
//! Ours: a 40-byte little-endian header, then EVT words. `magic "UEVN" | version u8 | format u8 | flags u16 | epoch u64 |
//! seq u64 | first_event u64 | events u32 | len u32`. `epoch` names one run of the sender; `seq` counts its packets from
//! 0, `first_event` counts the events of every earlier packet, so a missing packet is a [`Gap`] of exact packets and events. One packet per UDP datagram; on TCP the
//! headers delimit the stream. Each packet opens with the sender's time (and EVT3 row) state, so it decodes alone.
//!
//! AEStream (`aestream` v0.6.4, `src/cpp/output/dvs_to_udp.cpp`): UDP datagrams of host-order u32 words, one event
//! per word `x << 16 | p << 15 | y` (15-bit coordinates); bit 31 set means no timestamp follows, clear means the next
//! u32 is the event's timestamp. No sequence number: loss on this wire cannot be seen.

use std::collections::BTreeMap;
use unievent_core::{ClockEpoch, Geometry, Sink, Timestamp};
use unievent_evt::{AnyDecoder, Decoder, EvtFormat, TimeBase, WordOrder};

pub const MAGIC: [u8; 4] = *b"UEVN";
pub const VERSION: u8 = 2;
pub const HEADER: usize = 40;
/// The last packet of a stream: no payload and no events, `first_event` is the stream's total.
pub const FLAG_END: u16 = 1;
/// The largest payload a sender puts in one packet: a UDP datagram holds it with the header, every word size divides it.
pub const MAX_PAYLOAD: usize = 61_440;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub format: EvtFormat,
    pub end: bool,
    pub epoch: u64,
    pub seq: u64,
    pub first_event: u64,
    pub events: u32,
    pub len: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameError {
    BadMagic,
    Version(u8),
    Format(u8),
    /// Fewer bytes than the header or its declared payload.
    Truncated { needed: usize, got: usize },
    /// Bytes past the declared payload in one datagram.
    Trailing { extra: usize },
    /// A payload larger than [`MAX_PAYLOAD`] or not whole words.
    Length(u32),
    /// An end packet that carries a payload or events.
    EndPayload { len: u32, events: u32 },
}

pub fn format_code(f: EvtFormat) -> u8 {
    match f {
        EvtFormat::Evt2 => 2,
        EvtFormat::Evt21 => 21,
        EvtFormat::Evt3 => 3,
    }
}

pub fn format_of(code: u8) -> Option<EvtFormat> {
    match code {
        2 => Some(EvtFormat::Evt2),
        21 => Some(EvtFormat::Evt21),
        3 => Some(EvtFormat::Evt3),
        _ => None,
    }
}

impl Header {
    pub fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&MAGIC);
        out.push(VERSION);
        out.push(format_code(self.format));
        out.extend_from_slice(&(if self.end { FLAG_END } else { 0 }).to_le_bytes());
        out.extend_from_slice(&self.epoch.to_le_bytes());
        out.extend_from_slice(&self.seq.to_le_bytes());
        out.extend_from_slice(&self.first_event.to_le_bytes());
        out.extend_from_slice(&self.events.to_le_bytes());
        out.extend_from_slice(&self.len.to_le_bytes());
    }

    /// The header at the start of `b`; its payload is checked for length, not presence.
    pub fn parse(b: &[u8]) -> Result<Header, FrameError> {
        if b.len() < HEADER {
            return Err(FrameError::Truncated { needed: HEADER, got: b.len() });
        }
        if b[..4] != MAGIC {
            return Err(FrameError::BadMagic);
        }
        if b[4] != VERSION {
            return Err(FrameError::Version(b[4]));
        }
        let format = format_of(b[5]).ok_or(FrameError::Format(b[5]))?;
        let u32_at = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let u64_at = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        let (events, len) = (u32_at(32), u32_at(36));
        if len as usize > MAX_PAYLOAD || len as usize % format.word_bytes() != 0 {
            return Err(FrameError::Length(len));
        }
        let end = u16::from_le_bytes([b[6], b[7]]) & FLAG_END != 0;
        if end && (len != 0 || events != 0) {
            return Err(FrameError::EndPayload { len, events });
        }
        Ok(Header { format, end, epoch: u64_at(8), seq: u64_at(16), first_event: u64_at(24), events, len })
    }

    /// One datagram: its header and exactly its payload.
    pub fn datagram(b: &[u8]) -> Result<(Header, &[u8]), FrameError> {
        let h = Header::parse(b)?;
        let want = HEADER + h.len as usize;
        if b.len() < want {
            return Err(FrameError::Truncated { needed: want, got: b.len() });
        }
        if b.len() > want {
            return Err(FrameError::Trailing { extra: b.len() - want });
        }
        Ok((h, &b[HEADER..]))
    }
}

/// Missing packets, counted exactly from the sequence numbers and event offsets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Gap {
    pub packets: u64,
    pub events: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OrderStats {
    pub delivered: u64,
    pub delivered_events: u64,
    pub gaps: u64,
    pub gap_packets: u64,
    pub gap_events: u64,
    /// Packets that arrived after their seq was delivered or declared lost: not delivered.
    pub stale: u64,
    /// Packets delivered from the reorder hold.
    pub reordered: u64,
    /// Packets whose header offsets contradict the packets before them: the gap before one, and every later gap, is not exact.
    pub inconsistent: u64,
    /// A packet's seq or event offset left no successor below 2^64: the stream cannot continue exactly.
    pub exhausted: bool,
}

/// Puts packets back in seq order within `window` held packets, and counts what never came as a [`Gap`].
#[derive(Debug)]
pub struct Order {
    next_seq: u64,
    next_event: u64,
    window: usize,
    held: BTreeMap<u64, (Header, Vec<u8>)>,
    pub stats: OrderStats,
}

impl Order {
    pub fn new(window: usize) -> Self {
        Order { next_seq: 0, next_event: 0, window, held: BTreeMap::new(), stats: OrderStats::default() }
    }

    /// Takes one received packet; `out` gets every packet now deliverable, in seq order, each with the gap before it.
    pub fn push(&mut self, h: Header, payload: Vec<u8>, out: &mut Vec<(Header, Vec<u8>, Option<Gap>)>) {
        if h.seq < self.next_seq || self.held.contains_key(&h.seq) {
            self.stats.stale += 1;
            return;
        }
        if h.seq == self.next_seq {
            self.deliver(h, payload, out);
            self.drain(out);
            return;
        }
        self.held.insert(h.seq, (h, payload));
        while self.held.len() > self.window {
            let (_, (h, p)) = self.held.pop_first().unwrap();
            self.deliver(h, p, out);
            self.drain(out);
        }
    }

    /// Releases everything held, gaps declared: the stream ended.
    pub fn flush(&mut self, out: &mut Vec<(Header, Vec<u8>, Option<Gap>)>) {
        while let Some((_, (h, p))) = self.held.pop_first() {
            self.deliver(h, p, out);
        }
    }

    pub fn held(&self) -> usize {
        self.held.len()
    }

    fn drain(&mut self, out: &mut Vec<(Header, Vec<u8>, Option<Gap>)>) {
        while let Some((h, p)) = self.held.remove(&self.next_seq) {
            self.stats.reordered += 1;
            self.deliver(h, p, out);
        }
    }

    fn deliver(&mut self, h: Header, payload: Vec<u8>, out: &mut Vec<(Header, Vec<u8>, Option<Gap>)>) {
        let consistent = if h.seq > self.next_seq { h.first_event >= self.next_event } else { h.first_event == self.next_event };
        let next = h.seq.checked_add(1).zip(h.first_event.checked_add(u64::from(h.events)));
        if !consistent {
            self.stats.inconsistent += 1;
        }
        self.stats.exhausted |= next.is_none();
        let gap = (h.seq > self.next_seq).then(|| Gap { packets: h.seq - self.next_seq, events: if consistent { h.first_event - self.next_event } else { 0 } });
        if let Some(g) = gap {
            self.stats.gaps += 1;
            self.stats.gap_packets += g.packets;
            self.stats.gap_events += g.events;
        }
        (self.next_seq, self.next_event) = next.unwrap_or((u64::MAX, u64::MAX));
        if !h.end {
            self.stats.delivered += 1;
            self.stats.delivered_events += u64::from(h.events);
        }
        out.push((h, payload, gap));
    }
}

/// Counts decoded CD events.
#[derive(Default)]
pub struct CountSink(pub u64);

impl Sink for CountSink {
    fn cd_vector(&mut self, _x0: u16, _y: u16, _p: u8, _t: Timestamp, mask: u32) {
        self.0 += u64::from(mask.count_ones());
    }
    fn trigger(&mut self, _t: Timestamp, _id: u8, _value: bool) {}
    fn others(&mut self, _t: Timestamp, _subtype: u16, _payload: u32) {}
    fn clock_epoch(&mut self, _: ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

/// The events `bytes` decode to from a fresh decoder.
pub fn count_events(format: EvtFormat, geometry: Option<Geometry>, bytes: &[u8]) -> u64 {
    let mut d = AnyDecoder::new(format, geometry, WordOrder::Native, TimeBase::Absolute);
    let mut n = CountSink::default();
    d.decode(bytes, &mut n);
    n.0
}

fn word(format: EvtFormat, b: &[u8]) -> u64 {
    match format {
        EvtFormat::Evt21 => u64::from_le_bytes(b.try_into().unwrap()),
        EvtFormat::Evt2 => u64::from(u32::from_le_bytes(b.try_into().unwrap())),
        EvtFormat::Evt3 => u64::from(u16::from_le_bytes(b.try_into().unwrap())),
    }
}

fn kind(format: EvtFormat, w: u64) -> u8 {
    match format {
        EvtFormat::Evt21 => (w >> 60) as u8,
        EvtFormat::Evt2 => (w >> 28) as u8,
        EvtFormat::Evt3 => (w >> 12) as u8,
    }
}

/// Cuts native-order sensor words into payloads of at most `cap` bytes, each opening with the time state (TIME_HIGH;
/// for EVT3 also TIME_LOW, the row and the vector base) in effect where it starts, so each decodes alone to the events it carries.
/// Cuts fall only where a word starts an event or time group. A partial word at the end is dropped and returned.
pub fn split(format: EvtFormat, bytes: &[u8], cap: usize) -> (Vec<Vec<u8>>, usize) {
    let wb = format.word_bytes();
    let whole = bytes.len() / wb * wb;
    let mut out = Vec::new();
    let mut state: [Option<&[u8]>; 3] = [None; 3];
    let mut vbase: Option<(u16, u16)> = None;
    let mut cur: Vec<u8> = Vec::with_capacity(cap);
    let mut i = 0;
    while i < whole {
        let w = &bytes[i..i + wb];
        let k = kind(format, word(format, w));
        let cut_ok = match format {
            EvtFormat::Evt3 => matches!(k, 0x0 | 0x2 | 0x3 | 0x6 | 0x8 | 0xA | 0xE),
            _ => k != 0xF,
        };
        if cut_ok && cur.len() + wb > cap {
            out.push(std::mem::replace(&mut cur, Vec::with_capacity(cap)));
        }
        if cur.is_empty() {
            for s in state.iter().flatten() {
                cur.extend_from_slice(s);
            }
            if let Some((base, pol)) = vbase {
                cur.extend_from_slice(&(0x3000 | pol << 11 | base).to_le_bytes());
            }
        }
        match (format, k) {
            (EvtFormat::Evt3, 0x8) => state[0] = Some(w),
            (EvtFormat::Evt3, 0x6) => state[1] = Some(w),
            (EvtFormat::Evt3, 0x0) => state[2] = Some(w),
            (EvtFormat::Evt3, 0x3) => {
                let v = word(format, w) as u16;
                vbase = Some((v & 0x7ff, (v >> 11) & 1));
            }
            (EvtFormat::Evt3, 0x4) => vbase = vbase.map(|(b, p)| ((b + 12) & 0x7ff, p)),
            (EvtFormat::Evt3, 0x5) => vbase = vbase.map(|(b, p)| ((b + 8) & 0x7ff, p)),
            (EvtFormat::Evt21 | EvtFormat::Evt2, 0x8) => state[0] = Some(w),
            _ => {}
        }
        cur.extend_from_slice(w);
        i += wb;
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    (out, bytes.len() - whole)
}

/// Adds `delta_us` of sensor time to every TIME_HIGH word, in place: a recording looped. `delta_us` must be a whole
/// number of TIME_HIGH units (64 us for EVT2/EVT2.1, 4096 us for EVT3); the field wraps as the sensor's does.
pub fn shift_time(format: EvtFormat, bytes: &mut [u8], delta_us: u64) {
    let wb = format.word_bytes();
    for w in bytes.chunks_exact_mut(wb) {
        match format {
            EvtFormat::Evt21 => {
                let v = u64::from_le_bytes((&*w).try_into().unwrap());
                if v >> 60 == 8 {
                    let f = ((v >> 32) & 0x0fff_ffff).wrapping_add(delta_us >> 6) & 0x0fff_ffff;
                    w.copy_from_slice(&((v & !(0x0fff_ffffu64 << 32)) | (f << 32)).to_le_bytes());
                }
            }
            EvtFormat::Evt2 => {
                let v = u32::from_le_bytes((&*w).try_into().unwrap());
                if v >> 28 == 8 {
                    let f = (v & 0x0fff_ffff).wrapping_add((delta_us >> 6) as u32) & 0x0fff_ffff;
                    w.copy_from_slice(&((v & 0xf000_0000) | f).to_le_bytes());
                }
            }
            EvtFormat::Evt3 => {
                let v = u16::from_le_bytes((&*w).try_into().unwrap());
                if v >> 12 == 8 {
                    let f = (v & 0x0fff).wrapping_add((delta_us >> 12) as u16) & 0x0fff;
                    w.copy_from_slice(&((v & 0xf000) | f).to_le_bytes());
                }
            }
        }
    }
}

/// One AEStream event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AeEvent {
    pub x: u16,
    pub y: u16,
    pub p: u8,
    pub t: Option<u32>,
}

/// The events of one AEStream datagram. A timestamped event cut off before its timestamp word, or a partial word,
/// is returned as the count of trailing bytes not decoded.
pub fn aestream_events(b: &[u8], out: &mut Vec<AeEvent>) -> usize {
    let words = b.len() / 4;
    let w = |i: usize| u32::from_ne_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
    let mut i = 0;
    while i < words {
        let v = w(i);
        let (x, y, p) = (((v >> 16) & 0x7fff) as u16, (v & 0x7fff) as u16, ((v >> 15) & 1) as u8);
        if v >> 31 == 1 {
            out.push(AeEvent { x, y, p, t: None });
            i += 1;
        } else if i + 1 < words {
            out.push(AeEvent { x, y, p, t: Some(w(i + 1)) });
            i += 2;
        } else {
            return b.len() - 4 * i;
        }
    }
    b.len() - 4 * words
}

/// Encodes AEStream events as one AEStream datagram body.
pub fn aestream_datagram(events: &[AeEvent]) -> Vec<u8> {
    let mut b = Vec::with_capacity(events.len() * 8);
    for e in events {
        let mut v = (u32::from(e.x & 0x7fff) << 16) | u32::from(e.y & 0x7fff) | (u32::from(e.p & 1) << 15);
        if e.t.is_none() {
            v |= 1 << 31;
        }
        b.extend_from_slice(&v.to_ne_bytes());
        if let Some(t) = e.t {
            b.extend_from_slice(&t.to_ne_bytes());
        }
    }
    b
}
