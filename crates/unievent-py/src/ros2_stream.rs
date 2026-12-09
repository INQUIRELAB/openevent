use crate::serve_engine::{built_to_py, events_to_u64, u64_as_events, Assembler};
use numpy::{PyArray1, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use unievent_core::{EventCD, Geometry, Sink};
use unievent_evt::{Decoder, Evt3Decoder, TimeBase};

pub const EVENT_PACKET: &str = "event_camera_msgs/msg/EventPacket";
pub const DVS_ARRAY: &str = "dvs_msgs/msg/EventArray";
pub const PROPHESEE_ARRAY: &str = "prophesee_event_msgs/msg/EventArray";
pub const BYTE_WRAP: &str = "std_msgs/msg/UInt8MultiArray";

pub struct Cdr<'a> {
    b: &'a [u8],
    pos: usize,
    be: bool,
}

impl<'a> Cdr<'a> {
    pub fn new(b: &'a [u8]) -> Result<Self, String> {
        if b.len() < 4 {
            return Err("CDR payload shorter than its 4-byte encapsulation header".into());
        }
        let be = match (b[0], b[1]) {
            (0, 1) | (0, 3) => false,
            (0, 0) | (0, 2) => true,
            (a, c) => return Err(format!("unknown CDR encapsulation 0x{a:02x}{c:02x}")),
        };
        Ok(Cdr { b, pos: 4, be })
    }
    fn align(&mut self, n: usize) {
        let rel = self.pos - 4;
        self.pos += (n - rel % n) % n;
    }
    fn take(&mut self, n: usize, al: usize) -> Result<&'a [u8], String> {
        self.align(al);
        let s = self.b.get(self.pos..self.pos + n).ok_or_else(|| format!("CDR payload ends at byte {} while reading {n} bytes at {}", self.b.len(), self.pos))?;
        self.pos += n;
        Ok(s)
    }
    pub fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1, 1)?[0])
    }
    pub fn u16(&mut self) -> Result<u16, String> {
        let a: [u8; 2] = self.take(2, 2)?.try_into().unwrap();
        Ok(if self.be { u16::from_be_bytes(a) } else { u16::from_le_bytes(a) })
    }
    pub fn u32(&mut self) -> Result<u32, String> {
        let a: [u8; 4] = self.take(4, 4)?.try_into().unwrap();
        Ok(if self.be { u32::from_be_bytes(a) } else { u32::from_le_bytes(a) })
    }
    pub fn u64(&mut self) -> Result<u64, String> {
        let a: [u8; 8] = self.take(8, 8)?.try_into().unwrap();
        Ok(if self.be { u64::from_be_bytes(a) } else { u64::from_le_bytes(a) })
    }
    pub fn string(&mut self) -> Result<String, String> {
        let n = self.u32()? as usize;
        let s = self.take(n, 1)?;
        let s = s.strip_suffix(&[0]).unwrap_or(s);
        Ok(String::from_utf8_lossy(s).into_owned())
    }
    pub fn bytes(&mut self) -> Result<&'a [u8], String> {
        let n = self.u32()? as usize;
        self.take(n, 1)
    }
    pub fn header(&mut self) -> Result<(i64, String), String> {
        let sec = self.u32()? as i32 as i64;
        let ns = self.u32()? as i64;
        Ok((sec * 1_000_000_000 + ns, self.string()?))
    }
}

pub struct CdrW {
    pub b: Vec<u8>,
    be: bool,
}

impl CdrW {
    pub fn new(be: bool) -> Self {
        CdrW { b: vec![0, if be { 0 } else { 1 }, 0, 0], be }
    }
    fn align(&mut self, n: usize) {
        while (self.b.len() - 4) % n != 0 {
            self.b.push(0);
        }
    }
    pub fn u8(&mut self, v: u8) {
        self.b.push(v);
    }
    pub fn u16(&mut self, v: u16) {
        self.align(2);
        self.b.extend_from_slice(&if self.be { v.to_be_bytes() } else { v.to_le_bytes() });
    }
    pub fn u32(&mut self, v: u32) {
        self.align(4);
        self.b.extend_from_slice(&if self.be { v.to_be_bytes() } else { v.to_le_bytes() });
    }
    pub fn u64(&mut self, v: u64) {
        self.align(8);
        self.b.extend_from_slice(&if self.be { v.to_be_bytes() } else { v.to_le_bytes() });
    }
    pub fn string(&mut self, s: &str) {
        self.u32(s.len() as u32 + 1);
        self.b.extend_from_slice(s.as_bytes());
        self.b.push(0);
    }
    pub fn bytes(&mut self, s: &[u8]) {
        self.u32(s.len() as u32);
        self.b.extend_from_slice(s);
    }
    pub fn header(&mut self, stamp_ns: i64, frame: &str) {
        self.u32(stamp_ns.div_euclid(1_000_000_000) as i32 as u32);
        self.u32(stamp_ns.rem_euclid(1_000_000_000) as u32);
        self.string(frame);
    }
}

pub struct Packet<'a> {
    pub stamp_ns: i64,
    pub frame_id: String,
    pub height: u32,
    pub width: u32,
    pub seq: u64,
    pub time_base: u64,
    pub encoding: String,
    pub is_bigendian: bool,
    pub events: &'a [u8],
}

pub fn decode_packet(b: &[u8]) -> Result<Packet<'_>, String> {
    let mut c = Cdr::new(b)?;
    let (stamp_ns, frame_id) = c.header()?;
    let height = c.u32()?;
    let width = c.u32()?;
    let seq = c.u64()?;
    let time_base = c.u64()?;
    let encoding = c.string()?;
    let is_bigendian = c.u8()? != 0;
    let events = c.bytes()?;
    Ok(Packet { stamp_ns, frame_id, height, width, seq, time_base, encoding, is_bigendian, events })
}

#[allow(clippy::too_many_arguments)]
pub fn encode_packet(events: &[u8], encoding: &str, width: u32, height: u32, seq: u64, time_base: u64, stamp_ns: i64, frame: &str, be: bool) -> Vec<u8> {
    let mut w = CdrW::new(be);
    w.header(stamp_ns, frame);
    w.u32(height);
    w.u32(width);
    w.u64(seq);
    w.u64(time_base);
    w.string(encoding);
    w.u8(0);
    w.bytes(events);
    w.b
}

pub fn decode_array(b: &[u8], out: &mut Vec<EventCD>) -> Result<(u32, u32, i64), String> {
    let mut c = Cdr::new(b)?;
    let (stamp, _) = c.header()?;
    let height = c.u32()?;
    let width = c.u32()?;
    let n = c.u32()? as usize;
    if n > b.len() {
        return Err(format!("event array claims {n} events in {} bytes", b.len()));
    }
    out.reserve(n);
    for _ in 0..n {
        let x = c.u16()?;
        let y = c.u16()?;
        let sec = c.u32()? as i32 as i64;
        let ns = c.u32()? as i64;
        let p = c.u8()?;
        out.push(EventCD { x, y, p: (p != 0) as i16, t: (sec * 1_000_000_000 + ns).div_euclid(1000) });
    }
    Ok((width, height, stamp))
}

pub fn encode_array(ev: &[EventCD], width: u32, height: u32, stamp_ns: i64, frame: &str, be: bool) -> Vec<u8> {
    let mut w = CdrW::new(be);
    w.header(stamp_ns, frame);
    w.u32(height);
    w.u32(width);
    w.u32(ev.len() as u32);
    for e in ev {
        w.u16(e.x);
        w.u16(e.y);
        let ns = e.t * 1000;
        w.u32(ns.div_euclid(1_000_000_000) as i32 as u32);
        w.u32(ns.rem_euclid(1_000_000_000) as u32);
        w.u8((e.p > 0) as u8);
    }
    w.b
}

pub fn unwrap_bytes(b: &[u8]) -> Result<&[u8], String> {
    let mut c = Cdr::new(b)?;
    let dims = c.u32()?;
    for _ in 0..dims {
        c.string()?;
        c.u32()?;
        c.u32()?;
    }
    c.u32()?;
    c.bytes()
}

struct VecSink<'a>(&'a mut Vec<EventCD>);

impl Sink for VecSink<'_> {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: i64, mut mask: u32) {
        while mask != 0 {
            let i = mask.trailing_zeros();
            self.0.push(EventCD { x: x0 + i as u16, y, p: p as i16, t });
            mask &= mask - 1;
        }
    }
    fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) {
        self.0.push(EventCD { x, y, p: p as i16, t });
    }
    fn trigger(&mut self, _: i64, _: u8, _: bool) {}
    fn others(&mut self, _: i64, _: u16, _: u32) {}
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Packet,
    Array,
    Wrapped,
}

pub fn kind_of(ty: &str) -> Option<Kind> {
    let t = ty.trim();
    if t == EVENT_PACKET || t == "event_camera_msgs/EventPacket" {
        Some(Kind::Packet)
    } else if t == DVS_ARRAY || t == PROPHESEE_ARRAY || t == "dvs_msgs/EventArray" || t == "prophesee_event_msgs/EventArray" {
        Some(Kind::Array)
    } else if t == BYTE_WRAP || t == "std_msgs/msg/ByteMultiArray" {
        Some(Kind::Wrapped)
    } else {
        None
    }
}

pub struct PacketDecoder {
    pub kind: Kind,
    pub encoding: Option<String>,
    evt3: Option<Evt3Decoder>,
    pub width: u32,
    pub height: u32,
    pub packets: u64,
    pub events: u64,
    pub seq_gaps: u64,
    last_seq: Option<u64>,
    pub time_base: Option<u64>,
    pub first_stamp_ns: Option<i64>,
    pub encodings: BTreeMap<String, u64>,
    pub tb: TimeBase,
    pub t0_us: Option<i64>,
}

pub fn parse_tb(s: &str) -> Result<TimeBase, String> {
    match s {
        "relative" | "first" => Ok(TimeBase::FirstTimeHigh),
        "absolute" | "sensor" => Ok(TimeBase::Absolute),
        o => Err(format!("time_base must be 'relative' or 'absolute', not {o:?}")),
    }
}

impl PacketDecoder {
    pub fn new(kind: Kind, encoding: Option<String>, width: u32, height: u32, tb: TimeBase) -> Self {
        PacketDecoder { kind, encoding, evt3: None, width, height, packets: 0, events: 0, seq_gaps: 0, last_seq: None, time_base: None, first_stamp_ns: None, encodings: BTreeMap::new(), tb, t0_us: None }
    }

    fn rebase(&mut self, ev: &mut [EventCD]) {
        if !matches!(self.tb, TimeBase::FirstTimeHigh) || ev.is_empty() {
            return;
        }
        let t0 = *self.t0_us.get_or_insert(ev[0].t);
        for e in ev {
            e.t -= t0;
        }
    }

    pub fn push(&mut self, payload: &[u8], out: &mut Vec<EventCD>) -> Result<usize, String> {
        let n0 = out.len();
        match self.kind {
            Kind::Wrapped => {
                let inner = unwrap_bytes(payload)?;
                self.push_packet(inner, out)?;
            }
            Kind::Packet => self.push_packet(payload, out)?,
            Kind::Array => {
                let (w, h, stamp) = decode_array(payload, out)?;
                self.rebase(&mut out[n0..]);
                self.first_stamp_ns.get_or_insert(stamp);
                if self.width == 0 {
                    self.width = w;
                    self.height = h;
                }
            }
        }
        self.packets += 1;
        let n = out.len() - n0;
        self.events += n as u64;
        Ok(n)
    }

    fn push_packet(&mut self, payload: &[u8], out: &mut Vec<EventCD>) -> Result<(), String> {
        let p = decode_packet(payload)?;
        if let Some(s) = self.last_seq {
            if p.seq > s + 1 {
                self.seq_gaps += p.seq - s - 1;
            }
        }
        self.last_seq = Some(p.seq);
        self.time_base.get_or_insert(p.time_base);
        self.first_stamp_ns.get_or_insert(p.stamp_ns);
        if self.width == 0 {
            self.width = p.width;
            self.height = p.height;
        }
        let enc = self.encoding.clone().unwrap_or_else(|| p.encoding.clone());
        *self.encodings.entry(enc.clone()).or_insert(0) += 1;
        match enc.as_str() {
            "evt3" => {
                let (w, h) = (self.width.max(1).min(65535) as u16, self.height.max(1).min(65535) as u16);
                let tb = self.tb;
                let d = self.evt3.get_or_insert_with(|| Evt3Decoder::new(Geometry::new(w, h)).with_time_base(tb));
                d.decode(p.events, &mut VecSink(out));
            }
            "mono" => {
                if p.events.len() % 8 != 0 {
                    return Err(format!("mono packet holds {} bytes, not a multiple of 8", p.events.len()));
                }
                let n0 = out.len();
                for c in p.events.chunks_exact(8) {
                    let v = if p.is_bigendian { u64::from_be_bytes(c.try_into().unwrap()) } else { u64::from_le_bytes(c.try_into().unwrap()) };
                    let dt = v & 0xFFFF_FFFF;
                    let x = ((v >> 32) & 0xFFFF) as u16;
                    let y = ((v >> 48) & 0x7FFF) as u16;
                    let pol = (v >> 63) as i16;
                    out.push(EventCD { x, y, p: pol, t: ((p.time_base + dt) / 1000) as i64 });
                }
                self.rebase(&mut out[n0..]);
            }
            e => return Err(format!("event packet encoding {e:?} is not decoded here; evt3 and mono are")),
        }
        Ok(())
    }
}

pub struct Msg {
    pub channel: u16,
    pub log_time: u64,
    pub data: Vec<u8>,
}

pub struct McapStream {
    r: BufReader<File>,
    pub schemas: BTreeMap<u16, (String, String)>,
    pub channels: BTreeMap<u16, (String, u16, String)>,
    chunk: Vec<u8>,
    at: usize,
    done: bool,
    pub chunks: u64,
    pub messages: u64,
}

fn le16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}
fn le32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn le64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn mstr(b: &[u8], o: &mut usize) -> Result<String, String> {
    if *o + 4 > b.len() {
        return Err("MCAP string length past record end".into());
    }
    let n = le32(b, *o) as usize;
    let s = b.get(*o + 4..*o + 4 + n).ok_or("MCAP string past record end")?;
    *o += 4 + n;
    Ok(String::from_utf8_lossy(s).into_owned())
}

const MCAP_MAGIC: &[u8; 8] = b"\x89MCAP0\r\n";

impl McapStream {
    pub fn open(path: &str) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let mut r = BufReader::with_capacity(1 << 20, f);
        let mut m = [0u8; 8];
        r.read_exact(&mut m).map_err(|e| format!("{path}: {e}"))?;
        if &m != MCAP_MAGIC {
            return Err(format!("{path}: not an MCAP file"));
        }
        Ok(McapStream { r, schemas: BTreeMap::new(), channels: BTreeMap::new(), chunk: Vec::new(), at: 0, done: false, chunks: 0, messages: 0 })
    }

    fn record(&mut self, op: u8, b: &[u8], nested: bool) -> Result<Option<Msg>, String> {
        match op {
            0x03 if b.len() >= 2 => {
                let mut o = 2;
                let name = mstr(b, &mut o)?;
                let enc = mstr(b, &mut o)?;
                self.schemas.insert(le16(b, 0), (name, enc));
            }
            0x04 if b.len() >= 4 => {
                let mut o = 4;
                let topic = mstr(b, &mut o)?;
                let enc = mstr(b, &mut o)?;
                self.channels.insert(le16(b, 0), (topic, le16(b, 2), enc));
            }
            0x05 if b.len() >= 22 => {
                self.messages += 1;
                return Ok(Some(Msg { channel: le16(b, 0), log_time: le64(b, 6), data: b[22..].to_vec() }));
            }
            0x06 if !nested && b.len() >= 28 => {
                let usize_ = le64(b, 16) as usize;
                let mut o = 28;
                let comp = mstr(b, &mut o)?;
                let n = le64(b, o) as usize;
                let data = b.get(o + 8..o + 8 + n).ok_or("MCAP chunk records past record end")?;
                self.chunk = match comp.as_str() {
                    "" => data.to_vec(),
                    "zstd" => zstd::stream::decode_all(data).map_err(|e| format!("MCAP zstd chunk: {e}"))?,
                    "lz4" => {
                        let mut out = Vec::with_capacity(usize_);
                        lz4_flex::frame::FrameDecoder::new(data).read_to_end(&mut out).map_err(|e| format!("MCAP lz4 chunk: {e}"))?;
                        out
                    }
                    c => return Err(format!("MCAP chunk compression {c:?} is not supported (none, zstd, lz4 are)")),
                };
                self.at = 0;
                self.chunks += 1;
            }
            0x0F | 0x02 if !nested => self.done = true,
            _ => {}
        }
        Ok(None)
    }

    pub fn next(&mut self) -> Result<Option<Msg>, String> {
        loop {
            while self.at + 9 <= self.chunk.len() {
                let op = self.chunk[self.at];
                let n = le64(&self.chunk, self.at + 1) as usize;
                let s = self.at + 9;
                let e = s.checked_add(n).filter(|&e| e <= self.chunk.len()).ok_or("MCAP chunk record past chunk end")?;
                self.at = e;
                let body = std::mem::take(&mut self.chunk);
                let r = self.record(op, &body[s..e], true);
                self.chunk = body;
                if let Some(m) = r? {
                    return Ok(Some(m));
                }
            }
            if self.done {
                return Ok(None);
            }
            let mut h = [0u8; 9];
            match self.r.read_exact(&mut h) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                    self.done = true;
                    return Ok(None);
                }
                Err(e) => return Err(e.to_string()),
            }
            let n = le64(&h, 1) as usize;
            let mut body = vec![0u8; n];
            self.r.read_exact(&mut body).map_err(|e| format!("MCAP record: {e}"))?;
            if let Some(m) = self.record(h[0], &body, false)? {
                return Ok(Some(m));
            }
        }
    }

    pub fn event_channel(&self, topic: Option<&str>) -> Option<(u16, Kind, String)> {
        self.channels.iter().find_map(|(&id, (t, sid, _))| {
            let ty = self.schemas.get(sid).map(|s| s.0.as_str()).unwrap_or("");
            let k = kind_of(ty)?;
            (topic.is_none_or(|want| want == t)).then(|| (id, k, t.clone()))
        })
    }
}

fn rec(w: &mut Vec<u8>, op: u8, body: &[u8]) {
    w.push(op);
    w.extend_from_slice(&(body.len() as u64).to_le_bytes());
    w.extend_from_slice(body);
}

fn pstr(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u32).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

pub fn write_mcap(path: &str, topic: &str, schema: &str, definition: &str, msgs: &[(u64, Vec<u8>)], compression: &str, chunk_bytes: usize) -> Result<(u64, u64), String> {
    let f = File::create(path).map_err(|e| format!("{path}: {e}"))?;
    let mut out = BufWriter::new(f);
    let mut top = Vec::new();
    top.extend_from_slice(MCAP_MAGIC);
    let mut b = Vec::new();
    pstr(&mut b, "ros2");
    pstr(&mut b, "openevent");
    rec(&mut top, 0x01, &b);
    let mut meta = Vec::new();
    b.clear();
    b.extend_from_slice(&1u16.to_le_bytes());
    pstr(&mut b, schema);
    pstr(&mut b, "ros2msg");
    b.extend_from_slice(&(definition.len() as u32).to_le_bytes());
    b.extend_from_slice(definition.as_bytes());
    rec(&mut meta, 0x03, &b);
    b.clear();
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    pstr(&mut b, topic);
    pstr(&mut b, "cdr");
    b.extend_from_slice(&0u32.to_le_bytes());
    rec(&mut meta, 0x04, &b);
    let mut chunks = 0u64;
    let mut flush = |records: &mut Vec<u8>, t0: u64, t1: u64, top: &mut Vec<u8>| -> Result<(), String> {
        if records.is_empty() {
            return Ok(());
        }
        let data = match compression {
            "" | "none" => records.clone(),
            "zstd" => zstd::stream::encode_all(&records[..], 3).map_err(|e| e.to_string())?,
            "lz4" => {
                let mut e = lz4_flex::frame::FrameEncoder::new(Vec::new());
                e.write_all(records).map_err(|e| e.to_string())?;
                e.finish().map_err(|e| e.to_string())?
            }
            c => return Err(format!("compression {c:?}: use none, zstd or lz4")),
        };
        let mut c = Vec::with_capacity(data.len() + 64);
        c.extend_from_slice(&t0.to_le_bytes());
        c.extend_from_slice(&t1.to_le_bytes());
        c.extend_from_slice(&(records.len() as u64).to_le_bytes());
        c.extend_from_slice(&crc32fast::hash(records).to_le_bytes());
        pstr(&mut c, if compression == "none" { "" } else { compression });
        c.extend_from_slice(&(data.len() as u64).to_le_bytes());
        c.extend_from_slice(&data);
        rec(top, 0x06, &c);
        records.clear();
        chunks += 1;
        Ok(())
    };
    let mut records = meta.clone();
    let (mut t0, mut t1) = (u64::MAX, 0u64);
    for (i, (t, d)) in msgs.iter().enumerate() {
        b.clear();
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&(i as u32).to_le_bytes());
        b.extend_from_slice(&t.to_le_bytes());
        b.extend_from_slice(&t.to_le_bytes());
        b.extend_from_slice(d);
        rec(&mut records, 0x05, &b);
        t0 = t0.min(*t);
        t1 = t1.max(*t);
        if records.len() >= chunk_bytes {
            flush(&mut records, t0, t1, &mut top)?;
            (t0, t1) = (u64::MAX, 0);
            out.write_all(&top).map_err(|e| e.to_string())?;
            top.clear();
        }
    }
    flush(&mut records, if t0 == u64::MAX { 0 } else { t0 }, t1, &mut top)?;
    rec(&mut top, 0x0F, &0u32.to_le_bytes());
    rec(&mut top, 0x02, &[0u8; 20]);
    top.extend_from_slice(MCAP_MAGIC);
    out.write_all(&top).map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())?;
    Ok((msgs.len() as u64, chunks))
}

fn payload_of<'py>(b: &Bound<'py, PyAny>) -> PyResult<Vec<u8>> {
    if let Ok(x) = b.cast::<PyBytes>() {
        return Ok(x.as_bytes().to_vec());
    }
    let a: PyReadonlyArray1<'py, u8> = b.extract().map_err(|_| PyValueError::new_err("payload must be bytes or a 1-D uint8 numpy array"))?;
    Ok(a.as_slice()?.to_vec())
}

#[pyclass(module = "event_vision_sdk._native")]
pub struct Ros2EventDecoder {
    dec: PacketDecoder,
    asm: Option<Assembler>,
    window_us: i64,
    grid: usize,
    rvt: bool,
    keep: bool,
    scratch: Vec<EventCD>,
}

impl Ros2EventDecoder {
    fn feed(&mut self, data: &[u8]) -> Result<usize, String> {
        self.scratch.clear();
        let n = self.dec.push(data, &mut self.scratch)?;
        if self.asm.is_none() && self.window_us > 0 {
            let (w, h) = (if self.dec.width == 0 { 1280 } else { self.dec.width }, if self.dec.height == 0 { 720 } else { self.dec.height });
            self.asm = Some(Assembler::new(self.window_us, w, h, self.grid, self.rvt)?.with_keep(self.keep));
        }
        if let Some(a) = self.asm.as_mut() {
            for &e in &self.scratch {
                a.push(e);
            }
        }
        Ok(n)
    }
}

#[pymethods]
impl Ros2EventDecoder {
    #[new]
    #[pyo3(signature = (msg_type=EVENT_PACKET, *, window_us=50_000, grid=8, rvt=false, encoding=None, width=0, height=0, keep_events=true, time_base="absolute"))]
    #[allow(clippy::too_many_arguments)]
    fn new(msg_type: &str, window_us: i64, grid: usize, rvt: bool, encoding: Option<String>, width: u32, height: u32, keep_events: bool, time_base: &str) -> PyResult<Self> {
        let kind = kind_of(msg_type).ok_or_else(|| PyValueError::new_err(format!("message type {msg_type:?}: use {EVENT_PACKET}, {DVS_ARRAY}, {PROPHESEE_ARRAY} or {BYTE_WRAP} carrying an EventPacket")))?;
        let tb = parse_tb(time_base).map_err(PyValueError::new_err)?;
        Ok(Ros2EventDecoder { dec: PacketDecoder::new(kind, encoding, width, height, tb), asm: None, window_us, grid, rvt, keep: keep_events, scratch: Vec::new() })
    }

    fn push<'py>(&mut self, py: Python<'py>, payload: &Bound<'py, PyAny>) -> PyResult<usize> {
        let data = payload_of(payload)?;
        py.detach(|| self.feed(&data)).map_err(PyValueError::new_err)
    }

    fn decode<'py>(&mut self, py: Python<'py>, payload: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<u64>>> {
        let data = payload_of(payload)?;
        let mut out = Vec::new();
        py.detach(|| self.dec.push(&data, &mut out)).map_err(PyValueError::new_err)?;
        Ok(PyArray1::from_vec(py, events_to_u64(out)))
    }

    fn pop_window<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        let grid = self.grid;
        match self.asm.as_mut().and_then(|a| a.ready.pop_front()) {
            Some(b) => Ok(Some(built_to_py(py, b, grid)?)),
            None => Ok(None),
        }
    }

    fn flush_timeout<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        if self.asm.is_none() {
            self.asm = Some(Assembler::new(self.window_us.max(1), 1280, 720, self.grid, self.rvt).map_err(PyValueError::new_err)?.with_keep(self.keep));
        }
        let b = self.asm.as_mut().unwrap().flush_timeout();
        built_to_py(py, b, self.grid)
    }

    fn finish(&mut self) {
        if let Some(a) = self.asm.as_mut() {
            a.finish_all(true);
        }
    }

    #[getter]
    fn geometry(&self) -> (u32, u32) {
        (self.dec.width, self.dec.height)
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("packets", self.dec.packets)?;
        d.set_item("events_total", self.dec.events)?;
        d.set_item("seq_gaps", self.dec.seq_gaps)?;
        d.set_item("time_base", self.dec.time_base)?;
        d.set_item("first_stamp_ns", self.dec.first_stamp_ns)?;
        d.set_item("encodings", self.dec.encodings.clone())?;
        d.set_item("width", self.dec.width)?;
        d.set_item("height", self.dec.height)?;
        d.set_item("clock_resets", self.asm.as_ref().map_or(0, |a| a.resets))?;
        d.set_item("late_events", self.asm.as_ref().map_or(0, |a| a.late))?;
        Ok(d)
    }
}

struct BagFile {
    mc: McapStream,
    channel: u16,
    kind: Kind,
    topic: String,
    msg_type: String,
    pending: VecDeque<Msg>,
}

fn open_bag_file(path: &str, topic: Option<&str>) -> Result<BagFile, String> {
    let mut mc = McapStream::open(path)?;
    let mut pending = VecDeque::new();
    let (channel, kind, tname) = loop {
        if let Some(f) = mc.event_channel(topic) {
            break f;
        }
        match mc.next()? {
            Some(m) => {
                if pending.len() > 100_000 {
                    return Err(format!("{path}: no event topic among the first 100000 messages"));
                }
                pending.push_back(m);
            }
            None => return Err(format!("{path}: no {EVENT_PACKET}, {DVS_ARRAY} or {PROPHESEE_ARRAY} topic{}", topic.map(|t| format!(" named {t}")).unwrap_or_default())),
        }
    };
    let msg_type = mc.channels.get(&channel).and_then(|c| mc.schemas.get(&c.1)).map(|s| s.0.clone()).unwrap_or_default();
    pending.retain(|m| m.channel == channel);
    Ok(BagFile { mc, channel, kind, topic: tname, msg_type, pending })
}

#[pyclass(module = "event_vision_sdk._native")]
pub struct Ros2BagWindows {
    file: BagFile,
    rest: VecDeque<String>,
    files_opened: u64,
    topic: String,
    msg_type: String,
    inner: Ros2EventDecoder,
    ended: bool,
    last_log_ns: u64,
}

impl Ros2BagWindows {
    fn advance(&mut self) -> Result<Option<crate::serve_engine::Built>, String> {
        loop {
            if let Some(b) = self.inner.asm.as_mut().and_then(|a| a.ready.pop_front()) {
                return Ok(Some(b));
            }
            if self.ended {
                return Ok(None);
            }
            if let Some(m) = self.file.pending.pop_front() {
                self.last_log_ns = m.log_time;
                self.inner.feed(&m.data)?;
                continue;
            }
            let ch = self.file.channel;
            match self.file.mc.next()? {
                Some(m) if m.channel == ch => {
                    self.last_log_ns = m.log_time;
                    self.inner.feed(&m.data)?;
                }
                Some(_) => {}
                None => match self.rest.pop_front() {
                    Some(p) => {
                        let f = open_bag_file(&p, Some(&self.topic))?;
                        if f.kind != self.file.kind {
                            return Err(format!("{p}: topic {} carries {}, not {} like the bag's first file", f.topic, f.msg_type, self.msg_type));
                        }
                        self.file = f;
                        self.files_opened += 1;
                    }
                    None => {
                        self.ended = true;
                        if let Some(a) = self.inner.asm.as_mut() {
                            a.finish_all(true);
                        }
                    }
                },
            }
        }
    }
}

#[pymethods]
impl Ros2BagWindows {
    #[new]
    #[pyo3(signature = (path, *, topic=None, window_us=50_000, grid=8, rvt=false, encoding=None, keep_events=true, time_base="absolute"))]
    #[allow(clippy::too_many_arguments)]
    fn new(path: &Bound<'_, PyAny>, topic: Option<&str>, window_us: i64, grid: usize, rvt: bool, encoding: Option<String>, keep_events: bool, time_base: &str) -> PyResult<Self> {
        let tb = parse_tb(time_base).map_err(PyValueError::new_err)?;
        let mut rest: VecDeque<String> = match path.extract::<String>() {
            Ok(p) => VecDeque::from([p]),
            Err(_) => path.extract::<Vec<String>>().map_err(|_| PyValueError::new_err("path must be an MCAP file or a list of the bag's MCAP files in order"))?.into(),
        };
        let first = rest.pop_front().ok_or_else(|| PyValueError::new_err("the bag holds no MCAP file"))?;
        let file = open_bag_file(&first, topic).map_err(PyIOError::new_err)?;
        let inner = Ros2EventDecoder { dec: PacketDecoder::new(file.kind, encoding, 0, 0, tb), asm: None, window_us, grid, rvt, keep: keep_events, scratch: Vec::new() };
        let (topic, msg_type) = (file.topic.clone(), file.msg_type.clone());
        Ok(Ros2BagWindows { file, rest, files_opened: 1, topic, msg_type, inner, ended: false, last_log_ns: 0 })
    }

    fn next_window<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        let r = py.detach(|| self.advance());
        match r.map_err(PyValueError::new_err)? {
            Some(b) => Ok(Some(built_to_py(py, b, self.inner.grid)?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn topic(&self) -> &str {
        &self.topic
    }

    #[getter]
    fn msg_type(&self) -> &str {
        &self.msg_type
    }

    #[getter]
    fn geometry(&self) -> (u32, u32) {
        (self.inner.dec.width, self.inner.dec.height)
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = self.inner.stats(py)?;
        d.set_item("mcap_chunks", self.file.mc.chunks)?;
        d.set_item("mcap_messages", self.file.mc.messages)?;
        d.set_item("files_opened", self.files_opened)?;
        d.set_item("last_log_time_ns", self.last_log_ns)?;
        d.set_item("topic", &self.topic)?;
        d.set_item("msg_type", &self.msg_type)?;
        Ok(d)
    }
}

#[pyclass(module = "event_vision_sdk._native")]
pub struct RawEvt3Windows {
    f: BufReader<File>,
    dec: Evt3Decoder,
    asm: Assembler,
    grid: usize,
    buf: Vec<u8>,
    scratch: Vec<EventCD>,
    ended: bool,
    width: u32,
    height: u32,
    events: u64,
    bytes: u64,
}

pub fn raw_body_offset(r: &mut impl std::io::BufRead) -> Result<u64, String> {
    let mut pos = 0u64;
    let mut line = Vec::new();
    loop {
        if r.fill_buf().map_err(|e| e.to_string())?.first() != Some(&b'%') {
            return Ok(pos);
        }
        line.clear();
        let n = r.read_until(b'\n', &mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            return Ok(pos);
        }
        pos += n as u64;
        if line.starts_with(b"% end") {
            return Ok(pos);
        }
    }
}

impl RawEvt3Windows {
    fn fill(&mut self) -> Result<(), String> {
        let n = self.f.read(&mut self.buf).map_err(|e| e.to_string())?;
        self.scratch.clear();
        if n == 0 {
            self.dec.finish(&mut VecSink(&mut self.scratch));
            self.ended = true;
        } else {
            self.bytes += n as u64;
            self.dec.decode(&self.buf[..n], &mut VecSink(&mut self.scratch));
        }
        self.events += self.scratch.len() as u64;
        for &e in &self.scratch {
            self.asm.push(e);
        }
        if self.ended {
            self.asm.finish_all(false);
        }
        Ok(())
    }
}

#[pymethods]
impl RawEvt3Windows {
    #[new]
    #[pyo3(signature = (path, width, height, *, window_us=50_000, grid=8, rvt=false, keep_events=false, time_base="relative", chunk_bytes=1 << 20))]
    #[allow(clippy::too_many_arguments)]
    fn new(path: &str, width: u32, height: u32, window_us: i64, grid: usize, rvt: bool, keep_events: bool, time_base: &str, chunk_bytes: usize) -> PyResult<Self> {
        let tb = parse_tb(time_base).map_err(PyValueError::new_err)?;
        if width == 0 || height == 0 || width > 65535 || height > 65535 {
            return Err(PyValueError::new_err(format!("{path}: geometry {width}x{height} is not a sensor size")));
        }
        let mut f = BufReader::with_capacity(1 << 16, File::open(path).map_err(|e| PyIOError::new_err(format!("{path}: {e}")))?);
        raw_body_offset(&mut f).map_err(|e| PyIOError::new_err(format!("{path}: {e}")))?;
        let asm = Assembler::new(window_us, width, height, grid, rvt).map_err(PyValueError::new_err)?.with_keep(keep_events);
        Ok(RawEvt3Windows {
            f,
            dec: Evt3Decoder::new(Geometry::new(width as u16, height as u16)).with_time_base(tb),
            asm,
            grid,
            buf: vec![0u8; chunk_bytes.clamp(4096, 64 << 20)],
            scratch: Vec::new(),
            ended: false,
            width,
            height,
            events: 0,
            bytes: 0,
        })
    }

    fn next_window<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        let r: Result<Option<crate::serve_engine::Built>, String> = py.detach(|| loop {
            if let Some(b) = self.asm.ready.pop_front() {
                return Ok(Some(b));
            }
            if self.ended {
                return Ok(None);
            }
            self.fill()?;
        });
        match r.map_err(PyIOError::new_err)? {
            Some(b) => Ok(Some(built_to_py(py, b, self.grid)?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn geometry(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("events_total", self.events)?;
        d.set_item("bytes", self.bytes)?;
        d.set_item("late_events", self.asm.late)?;
        d.set_item("clock_resets", self.asm.resets)?;
        d.set_item("time_shift_us", self.dec.time_shift())?;
        Ok(d)
    }
}

#[pyfunction]
pub fn mcap_channels(path: &str, max_messages: usize) -> PyResult<Vec<(u16, String, String, String)>> {
    let mut mc = McapStream::open(path).map_err(PyIOError::new_err)?;
    let mut seen = 0;
    while seen < max_messages {
        if mc.next().map_err(PyIOError::new_err)?.is_none() {
            break;
        }
        seen += 1;
    }
    Ok(mc.channels.iter().map(|(&id, (t, sid, enc))| (id, t.clone(), mc.schemas.get(sid).map(|s| s.0.clone()).unwrap_or_default(), enc.clone())).collect())
}

#[pyfunction]
#[pyo3(signature = (path, topic, msg_type, messages, *, compression="zstd", chunk_bytes=1 << 20, definition=""))]
pub fn mcap_write_ros2(py: Python<'_>, path: &str, topic: &str, msg_type: &str, messages: Vec<(u64, Vec<u8>)>, compression: &str, chunk_bytes: usize, definition: &str) -> PyResult<(u64, u64)> {
    py.detach(|| write_mcap(path, topic, msg_type, definition, &messages, compression, chunk_bytes.max(1024))).map_err(PyIOError::new_err)
}

#[pyfunction]
#[pyo3(signature = (events, encoding="evt3", width=1280, height=720, seq=0, time_base=0, stamp_ns=0, frame_id="", big_endian=false))]
#[allow(clippy::too_many_arguments)]
pub fn encode_event_packet_cdr<'py>(py: Python<'py>, events: &Bound<'py, PyAny>, encoding: &str, width: u32, height: u32, seq: u64, time_base: u64, stamp_ns: i64, frame_id: &str, big_endian: bool) -> PyResult<Bound<'py, PyBytes>> {
    let data = payload_of(events)?;
    Ok(PyBytes::new(py, &encode_packet(&data, encoding, width, height, seq, time_base, stamp_ns, frame_id, big_endian)))
}

#[pyfunction]
pub fn decode_event_packet_cdr<'py>(py: Python<'py>, payload: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let data = payload_of(payload)?;
    let p = decode_packet(&data).map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("stamp_ns", p.stamp_ns)?;
    d.set_item("frame_id", p.frame_id)?;
    d.set_item("height", p.height)?;
    d.set_item("width", p.width)?;
    d.set_item("seq", p.seq)?;
    d.set_item("time_base", p.time_base)?;
    d.set_item("encoding", p.encoding)?;
    d.set_item("is_bigendian", p.is_bigendian)?;
    d.set_item("events", PyBytes::new(py, p.events))?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (events, width=1280, height=720, stamp_ns=0, frame_id="", big_endian=false))]
pub fn encode_event_array_cdr<'py>(py: Python<'py>, events: PyReadonlyArray1<'py, u64>, width: u32, height: u32, stamp_ns: i64, frame_id: &str, big_endian: bool) -> PyResult<Bound<'py, PyBytes>> {
    if !events.is_c_contiguous() {
        return Err(PyValueError::new_err("events must be contiguous"));
    }
    let ev = u64_as_events(events.as_slice()?);
    Ok(PyBytes::new(py, &encode_array(ev, width, height, stamp_ns, frame_id, big_endian)))
}

#[pyfunction]
pub fn wrap_event_packet_bytes<'py>(py: Python<'py>, payload: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
    let data = payload_of(payload)?;
    let mut w = CdrW::new(false);
    w.u32(0);
    w.u32(0);
    w.bytes(&data);
    Ok(PyBytes::new(py, &w.b))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Ros2EventDecoder>()?;
    m.add_class::<Ros2BagWindows>()?;
    m.add_class::<RawEvt3Windows>()?;
    m.add_function(wrap_pyfunction!(mcap_channels, m)?)?;
    m.add_function(wrap_pyfunction!(mcap_write_ros2, m)?)?;
    m.add_function(wrap_pyfunction!(encode_event_packet_cdr, m)?)?;
    m.add_function(wrap_pyfunction!(decode_event_packet_cdr, m)?)?;
    m.add_function(wrap_pyfunction!(encode_event_array_cdr, m)?)?;
    m.add_function(wrap_pyfunction!(wrap_event_packet_bytes, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packet_roundtrip_le_be() {
        for be in [false, true] {
            let b = encode_packet(&[1, 2, 3, 4, 5], "evt3", 1280, 720, 7, 99, 1_500_000_000, "cam", be);
            let p = decode_packet(&b).unwrap();
            assert_eq!((p.width, p.height, p.seq, p.time_base, p.encoding.as_str(), p.events, p.stamp_ns, p.frame_id.as_str()), (1280, 720, 7, 99, "evt3", &[1u8, 2, 3, 4, 5][..], 1_500_000_000, "cam"));
        }
    }

    #[test]
    fn packet_alignment_matches_cdr_rules() {
        let b = encode_packet(&[], "evt3", 1, 2, 3, 4, 0, "ab", false);
        assert_eq!(&b[..4], &[0, 1, 0, 0]);
        assert_eq!(le32(&b, 4 + 8), 3);
        assert_eq!(le32(&b, 4 + 16), 2);
        assert_eq!(le32(&b, 4 + 20), 1);
        assert_eq!(le64(&b, 4 + 24), 3);
        assert_eq!(le64(&b, 4 + 32), 4);
    }

    #[test]
    fn array_roundtrip() {
        let ev = vec![EventCD { x: 1, y: 2, p: 1, t: 1_000_001 }, EventCD { x: 640, y: 359, p: 0, t: 2_000_000_123 }];
        for be in [false, true] {
            let b = encode_array(&ev, 1280, 720, 5, "", be);
            let mut out = Vec::new();
            let (w, h, _) = decode_array(&b, &mut out).unwrap();
            assert_eq!((w, h), (1280, 720));
            assert_eq!(out, ev);
        }
    }

    #[test]
    fn mcap_roundtrip_all_compressions() {
        for comp in ["none", "zstd", "lz4"] {
            let p = std::env::temp_dir().join(format!("oe_mcap_{}_{comp}.mcap", std::process::id()));
            let ps = p.to_str().unwrap();
            let msgs: Vec<(u64, Vec<u8>)> = (0..50).map(|i| (i as u64 * 1000, encode_packet(&vec![i as u8; 100], "evt3", 1280, 720, i, 0, 0, "", false))).collect();
            write_mcap(ps, "/ev", EVENT_PACKET, "", &msgs, comp, 2048).unwrap();
            let mut m = McapStream::open(ps).unwrap();
            let mut n = 0;
            while let Some(x) = m.next().unwrap() {
                assert_eq!(x.data, msgs[n].1);
                n += 1;
            }
            assert_eq!(n, 50);
            assert_eq!(m.event_channel(Some("/ev")).map(|c| c.1), Some(Kind::Packet));
            std::fs::remove_file(ps).unwrap();
        }
    }
}
