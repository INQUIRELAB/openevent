//! iniVation AEDAT 4 files (DV software, dv-processing): event streams only.
//!
//! Layout (dv-processing `io/reader.hpp`, `io/data/IOHeader.fbs`, `io/data/FileDataTable.fbs`, `data/event.fbs`,
//! Apache-2.0, commit bf8c0ee, read for the format and behaviour only):
//!   - 14 bytes `#!AER-DAT4.0\r\n`, then `u32` LE size and an `IOHeader` flatbuffer (identifier `IOHE`):
//!     `compression` (0 none, 1 LZ4, 2 LZ4_HIGH, 3 ZSTD, 4 ZSTD_HIGH), `dataTablePosition` (-1 when the
//!     recording was not closed cleanly), `infoNode` (XML; one `<node name="ID">` per stream with
//!     `originalOutputName`, `typeIdentifier` and an `info` child with `sizeX`, `sizeY`, `source`).
//!   - packets: `i32` stream id, `i32` size, then `size` bytes: one LZ4-frame / Zstd-frame compressed (or raw)
//!     size-prefixed flatbuffer whose identifier is the stream's type (`EVTS` = events).
//!   - at `dataTablePosition` to the end of the file: the same compression around a size-prefixed `FileDataTable`
//!     (identifier `FTAB`) listing every packet (body offset, stream, size, element count, first/last timestamp).
//!   - an `EVTS` packet is a vector of 16-byte structs: `t: i64` (µs), `x: i16`, `y: i16`, `polarity: u8`, 3 pad.
//!
//! Semantics kept from dv-processing: packets are read in table order (or, without a table, in file order, as
//! `buildFileDataTable` does, stopping at a packet that does not fit in the file); timestamps are the stored
//! absolute microseconds (`tsOffset` is not added); events are not re-sorted; the compression named in the file
//! header applies to every packet and to the table. Differences: a packet that fails to decompress or verify is
//! skipped and recorded in the loss ledger (dv-processing throws); events with a negative coordinate cannot be
//! represented (u16) and are dropped and counted; events outside `sizeX` x `sizeY` and non-binary polarity are
//! delivered and counted as anomalies. IMU, frame, trigger and other streams are not decoded; the trigger streams'
//! events are counted as `Decode / UnsupportedEventClass`, and table entries without timestamps, which dv-processing
//! skips, are skipped and counted as `Decode / CorruptPacket` when they belong to the event stream read. A file without
//! a data table (not closed cleanly) may be cut anywhere, a packet boundary included, so its end stands as an
//! `Io / Unknown` loss of unknown events. Clock: one epoch (microsecond ticks, `Opening::Start`) announced before the
//! first event delivered.
#![forbid(unsafe_code)]

pub mod codec;
pub mod lz4block;
mod lz4frame;
mod parallel;
mod whole;
mod input;
#[cfg(test)]
mod reopen_tests;
use input::Input;

use std::borrow::Cow;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use unievent_core::count::{Count, Unit};
use unievent_core::{put_cd, CdSpare, ClockEpoch, ClockEpochId, EventCD, Filled, Geometry, Opening, RowRange, Sink};
use unievent_stream::{EventBatch, SoaSink};
use unievent_evidence::{AcquisitionId, Cause, LossLedger, LossRecord, ReservedAcquisition, Spans, Stage};

/// The first line of every AEDAT 4.0 file.
pub const AEDAT4_MAGIC: &[u8; 14] = b"#!AER-DAT4.0\r\n";
/// The former name of [`AEDAT4_MAGIC`], which collides with `unievent_record::MAGIC`.
#[deprecated(note = "use AEDAT4_MAGIC")]
pub const MAGIC: &[u8; 14] = AEDAT4_MAGIC;
/// The one clock epoch of a file whose events carry their own microsecond times.
const FILE_EPOCH: ClockEpoch = ClockEpoch { id: ClockEpochId(1), tick_hz: 1_000_000, opening: Opening::Start };
/// Largest packet (compressed or decompressed) accepted; dv-processing's own packets are far smaller.
const MAX_PACKET: u64 = 1 << 30;

#[cfg(feature = "native-lz4")]
use unievent_lz4::{dv_scan, dv_scan_write, dv_write, DV_FLAGGED, DV_NEGATIVE, DV_UNORDERED};
#[cfg(not(feature = "native-lz4"))]
const DV_NEGATIVE: u32 = 1;
#[cfg(not(feature = "native-lz4"))]
const DV_FLAGGED: u32 = 2;
#[cfg(not(feature = "native-lz4"))]
const DV_UNORDERED: u32 = 4;

#[cfg(not(feature = "native-lz4"))]
fn dv_scan(recs: &[u8], kk: u32) -> u32 {
    let (mut signs, mut flags, mut pols, mut bad, mut prev) = (0u32, 0u32, 0u64, false, i64::MIN);
    for r in recs.chunks_exact(16) {
        let t = i64::from_le_bytes(r[0..8].try_into().unwrap());
        let v = u64::from_le_bytes(r[8..16].try_into().unwrap());
        signs |= v as u32;
        flags |= (v as u32).wrapping_add(kk);
        pols |= v;
        bad |= t < prev;
        prev = t;
    }
    (signs & 0x8000_8000 != 0) as u32 * DV_NEGATIVE | (flags & 0x8000_8000 != 0 || pols & 0xFE_0000_0000 != 0) as u32 * DV_FLAGGED | bad as u32 * DV_UNORDERED
}

#[cfg(not(feature = "native-lz4"))]
fn dv_write(recs: &[u8], out: &mut [EventCD]) {
    for (s, r) in out.iter_mut().zip(recs.chunks_exact(16)) {
        let t = i64::from_le_bytes(r[0..8].try_into().unwrap());
        let v = u64::from_le_bytes(r[8..16].try_into().unwrap());
        put_cd(s, v as u16, (v >> 16) as u16, ((v >> 32) as u8 != 0) as u8, t);
    }
}

#[cfg(not(feature = "native-lz4"))]
fn dv_scan_write(recs: &[u8], kk: u32, out: &mut [EventCD]) -> u32 {
    let bits = dv_scan(recs, kk);
    dv_write(recs, out);
    bits
}

fn first_last(recs: &[u8]) -> (i64, i64) {
    let n = recs.len() / 16;
    (i64::from_le_bytes(recs[0..8].try_into().unwrap()), i64::from_le_bytes(recs[16 * n - 16..16 * n - 8].try_into().unwrap()))
}
/// Largest file data table (compressed or decompressed) accepted: about 2.5 M packets at dv-processing's
/// ~100 bytes per entry. A table position that leaves more than this to the end of the file is refused before
/// anything is allocated.
const MAX_TABLE: u64 = 1 << 28;
/// Bytes one read takes at most beyond the packet it fetches (the packets the traversal reads next), and the first read
/// of a file.
const WINDOW: u64 = 1 << 16;
/// Largest gap one read spans: it is read through, not sought past.
const READ_GAP: u64 = 8 << 10;
/// Table entries a read looks ahead over for the packets it takes along.
const LOOKAHEAD: usize = 256;

#[derive(Debug)]
#[non_exhaustive]
pub enum AedatError {
    Io(io::Error),
    NotAedat4,
    Corrupt(String),
    Unsupported(String),
    /// No `EVTS` stream (or none named as asked).
    NoEventStream,
    /// More than one `EVTS` stream and no name given; the names found.
    AmbiguousEventStream(Vec<String>),
}

impl std::fmt::Display for AedatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AedatError::Io(e) => write!(f, "i/o: {e}"),
            AedatError::NotAedat4 => write!(f, "not an AEDAT 4.0 file (no '#!AER-DAT4.0' line)"),
            AedatError::Corrupt(s) => write!(f, "corrupt AEDAT4: {s}"),
            AedatError::Unsupported(s) => write!(f, "unsupported AEDAT4: {s}"),
            AedatError::NoEventStream => write!(f, "no matching event stream"),
            AedatError::AmbiguousEventStream(n) => write!(f, "several event streams {n:?}: pick one by name"),
        }
    }
}
impl std::error::Error for AedatError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            AedatError::Io(e) => Some(e),
            _ => None,
        }
    }
}
impl From<io::Error> for AedatError {
    fn from(e: io::Error) -> Self {
        AedatError::Io(e)
    }
}

fn corrupt<T>(s: impl Into<String>) -> Result<T, AedatError> {
    Err(AedatError::Corrupt(s.into()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compression {
    None,
    Lz4,
    Lz4High,
    Zstd,
    ZstdHigh,
}

impl Compression {
    fn from_i32(v: i32) -> Result<Self, AedatError> {
        Ok(match v {
            0 => Compression::None,
            1 => Compression::Lz4,
            2 => Compression::Lz4High,
            3 => Compression::Zstd,
            4 => Compression::ZstdHigh,
            _ => return Err(AedatError::Unsupported(format!("compression type {v}"))),
        })
    }

    /// The bytes of one packet body (at most `limit`). LZ4 packets are LZ4 frames; ZSTD packets are Zstd frames.
    /// Output past `limit` is an error, never a silent truncation: one byte beyond the limit is read to detect it.
    #[cfg(test)]
    fn expand(self, raw: &[u8], scratch: &mut Vec<u8>, limit: u64) -> Result<(), String> {
        codec::Codecs::default().expand(self, raw, scratch, limit)
    }
}

// ---- bounds-checked flatbuffer access (no panics on hostile input) ----

fn rd<const N: usize>(b: &[u8], p: usize) -> Result<[u8; N], String> {
    p.checked_add(N).and_then(|e| b.get(p..e)).map(|s| s.try_into().unwrap()).ok_or_else(|| format!("read of {N} bytes at {p} outside {}-byte buffer", b.len()))
}
fn u16_at(b: &[u8], p: usize) -> Result<u16, String> {
    rd(b, p).map(u16::from_le_bytes)
}
fn u32_at(b: &[u8], p: usize) -> Result<u32, String> {
    rd(b, p).map(u32::from_le_bytes)
}
fn i32_at(b: &[u8], p: usize) -> Result<i32, String> {
    rd(b, p).map(i32::from_le_bytes)
}
fn i64_at(b: &[u8], p: usize) -> Result<i64, String> {
    rd(b, p).map(i64::from_le_bytes)
}

/// A flatbuffer table: position plus its vtable.
struct Table<'a> {
    b: &'a [u8],
    pos: usize,
    vt: usize,
    vt_len: usize,
}

impl<'a> Table<'a> {
    fn at(b: &'a [u8], pos: usize) -> Result<Self, String> {
        let so = i32_at(b, pos)? as i64;
        let vt = pos as i64 - so;
        if vt < 0 {
            return Err("vtable before buffer start".into());
        }
        let vt = vt as usize;
        let vt_len = u16_at(b, vt)? as usize;
        if vt_len < 4 || vt.checked_add(vt_len).map_or(true, |e| e > b.len()) {
            return Err("bad vtable length".into());
        }
        Ok(Self { b, pos, vt, vt_len })
    }
    fn root(b: &'a [u8]) -> Result<Self, String> {
        Self::at(b, u32_at(b, 0)? as usize)
    }
    /// Absolute position of field `id`, or None when it holds its default.
    fn field(&self, id: usize) -> Result<Option<usize>, String> {
        let o = 4 + 2 * id;
        if o + 2 > self.vt_len {
            return Ok(None);
        }
        let off = u16_at(self.b, self.vt + o)? as usize;
        Ok((off != 0).then_some(self.pos + off))
    }
    /// Strict object bounds for reset witnesses: a field outside its declared table cannot authorize a reset.
    fn checked_field(&self, id: usize, width: usize) -> Result<Option<usize>, String> {
        let size = u16_at(self.b, self.vt + 2)? as usize;
        let end = self.pos.checked_add(size).filter(|&end| size >= 4 && end <= self.b.len())
            .ok_or("trigger table outside packet")?;
        if self.vt_len % 2 != 0 { return Err("odd trigger vtable length".into()) }
        let field = self.field(id)?;
        if let Some(at) = field {
            if at < self.pos + 4 || at.checked_add(width).is_none_or(|after| after > end) {
                return Err("trigger field outside table".into());
            }
        }
        Ok(field)
    }

    fn i32(&self, id: usize, default: i32) -> Result<i32, String> {
        self.field(id)?.map_or(Ok(default), |p| i32_at(self.b, p))
    }
    fn i64(&self, id: usize, default: i64) -> Result<i64, String> {
        self.field(id)?.map_or(Ok(default), |p| i64_at(self.b, p))
    }
    fn string(&self, id: usize) -> Result<Option<&'a [u8]>, String> {
        let Some(p) = self.field(id)? else { return Ok(None) };
        let s = forward(p, u32_at(self.b, p)?)?;
        let n = u32_at(self.b, s)? as usize;
        s.checked_add(4).and_then(|a| a.checked_add(n)).and_then(|e| self.b.get(s + 4..e)).map(Some).ok_or_else(|| "string outside buffer".into())
    }
    /// A vector field: (position of element 0, length).
    fn vector(&self, id: usize) -> Result<Option<(usize, usize)>, String> {
        let Some(p) = self.field(id)? else { return Ok(None) };
        let v = forward(p, u32_at(self.b, p)?)?;
        Ok(Some((v.checked_add(4).ok_or("vector past the address space")?, u32_at(self.b, v)? as usize)))
    }
}

/// The position `off` bytes after `p` (a flatbuffer uoffset), refused past the address space (32-bit targets).
fn forward(p: usize, off: u32) -> Result<usize, String> {
    usize::try_from(off).ok().and_then(|o| p.checked_add(o)).ok_or_else(|| format!("offset {off} at {p} past the address space"))
}

/// Strips the size prefix of a size-prefixed flatbuffer and checks its 4-character identifier.
fn sized_root<'a>(buf: &'a [u8], ident: &[u8; 4]) -> Result<&'a [u8], String> {
    let n = u32_at(buf, 0)? as usize;
    let fb = buf.get(4..).filter(|f| f.len() >= n).map(|f| &f[..n]).ok_or("size prefix larger than buffer")?;
    if fb.get(4..8) != Some(&ident[..]) {
        return Err(format!("identifier {:?}, expected {:?}", fb.get(4..8).map(String::from_utf8_lossy), String::from_utf8_lossy(ident)));
    }
    Ok(fb)
}

// ---- the info XML ----

/// One stream of the file.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct StreamInfo {
    pub id: i32,
    /// `originalOutputName`, e.g. "events", "frames", "imu", "triggers".
    pub name: String,
    /// `typeIdentifier`: "EVTS", "FRME", "IMUS", "TRIG", ...
    pub type_id: String,
    /// `sizeX` x `sizeY` of the `info` node, when present.
    pub size: Option<Geometry>,
    pub source: String,
}

/// `s` with the five XML entities replaced; borrowed when it holds none.
fn unescape(s: &str) -> Cow<'_, str> {
    if !s.contains('&') {
        return Cow::Borrowed(s);
    }
    Cow::Owned(s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'").replace("&amp;", "&"))
}

/// The value of the first attribute `needle` (its name, `=` and the opening quote) in `tag`.
fn attr_of<'t>(tag: &'t str, needle: &str) -> Option<Cow<'t, str>> {
    let i = tag.find(needle)? + needle.len();
    let j = tag[i..].find('"')?;
    Some(unescape(&tag[i..i + j]))
}

/// A small scanner for dv's `<node>` / `<attr>` XML. Streams are the numbered children of `outInfo`.
fn parse_streams(xml: &str) -> Vec<StreamInfo> {
    let mut streams: Vec<StreamInfo> = Vec::new();
    let mut path: Vec<Cow<str>> = Vec::new();
    let (mut sx, mut sy): (Vec<Option<u16>>, Vec<Option<u16>>) = (Vec::new(), Vec::new());
    let mut rest = xml;
    while let Some(i) = rest.find('<') {
        rest = &rest[i + 1..];
        let Some(j) = rest.find('>') else { break };
        let tag = &rest[..j];
        rest = &rest[j + 1..];
        if tag.starts_with('?') || tag.starts_with('!') || tag.starts_with("dv") || tag.starts_with("/dv") {
            continue;
        }
        if tag.starts_with("/node") {
            path.pop();
        } else if tag.starts_with("node") {
            let name = attr_of(tag, "name=\"").unwrap_or_default();
            if !tag.ends_with('/') {
                path.push(name.clone());
            }
            if path.len() == 2 && path[0] == "outInfo" {
                if let Ok(id) = name.parse::<i32>() {
                    streams.push(StreamInfo { id, name: String::new(), type_id: String::new(), size: None, source: String::new() });
                    sx.push(None);
                    sy.push(None);
                }
            }
        } else if tag.starts_with("attr") {
            let key = attr_of(tag, "key=\"").unwrap_or_default();
            let end = rest.find("</attr>").unwrap_or(rest.len());
            let val = unescape(rest[..end].trim());
            rest = &rest[(end + 7).min(rest.len())..];
            if streams.is_empty() {
                continue;
            }
            let k = streams.len() - 1;
            let s = &mut streams[k];
            match (path.len(), &*key) {
                (2, "originalOutputName") if path[0] == "outInfo" => s.name = val.into_owned(),
                (2, "typeIdentifier") if path[0] == "outInfo" => s.type_id = val.into_owned(),
                (3, "sizeX") if path[0] == "outInfo" && path[2] == "info" => sx[k] = val.parse().ok(),
                (3, "sizeY") if path[0] == "outInfo" && path[2] == "info" => sy[k] = val.parse().ok(),
                (3, "source") if path[0] == "outInfo" && path[2] == "info" => s.source = val.into_owned(),
                _ => {}
            }
        }
    }
    for (k, s) in streams.iter_mut().enumerate() {
        s.size = sx[k].zip(sy[k]).map(|(w, h)| Geometry::new(w, h));
    }
    streams.retain(|s| !s.type_id.is_empty());
    streams.sort_by_key(|s| s.id);
    streams
}

// ---- reader ----

/// One packet: where its body is, and what the table (when present) says about it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PacketRef {
    /// Offset of the (compressed) body, after the 8-byte packet header.
    pub offset: u64,
    pub stream: i32,
    pub size: u32,
    /// Element count from the data table; None when the table is absent.
    pub elements: Option<i64>,
}

/// What the reader saw. None of the anomalies removes an event; the `lost_*` and `dropped_*` fields do.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct AedatCounters {
    pub packets: u64,
    pub events: u64,
    /// Packets that failed to read, decompress or verify.
    pub bad_packets: u64,
    /// Events in bad packets, per the data table, and how many bad packets had no known count.
    pub lost_events: u64,
    pub bad_packets_unknown_count: u64,
    /// Negative x or y: dropped.
    pub dropped_negative_coord: u64,
    pub out_of_geometry: u64,
    pub polarity_not_binary: u64,
    /// Bytes after the last whole packet in a file without a data table.
    pub truncated_bytes: u64,
    /// Where those bytes start.
    pub truncated_at: Option<u64>,
    /// The position of a data table the header declares at or past the end of the file (a cut file); its packets
    /// were then found by scanning, as in a file without a table.
    pub missing_table_at: Option<u64>,
    /// Table entries of the event stream read without timestamps (`timestampStart` -1, skipped as dv-processing
    /// does), the elements the table gives them, and how many gave no count.
    pub untimed_packets: u64,
    pub untimed_elements: u64,
    pub untimed_unknown_count: u64,
    /// Trigger (`TRIG`) stream packets and their trigger events, not delivered, and packets whose count is unknown.
    pub trigger_packets: u64,
    pub trigger_events: u64,
    pub trigger_unknown_count: u64,
    /// Table said N elements, the packet held another number.
    pub element_count_mismatch: u64,
    /// Table entries with a negative element count (treated as unknown).
    pub negative_element_count: u64,
    /// LZ4 matches with offset 0 (which the LZ4 format forbids) in the packets and table decompressed, decoded as the
    /// LZ4 C library decodes them, as zero bytes.
    pub lz4_zero_offsets: u64,
    /// Event timestamp descents in the selected stream, within and across its packets. Equal timestamps
    /// are valid. An explicit source-matched TIMESTAMP_RESET starts a new comparison interval.
    pub time_regressions: u64,
    pub first: [Option<(u64, u64, u64)>; 7],
}

pub const FIRST_NAMES: [&str; 7] = ["corrupt_packets", "dropped_negative_coord", "trigger_packets", "time_regressions", "out_of_geometry_delivered", "polarity_not_binary", "element_count_mismatch"];

pub(crate) fn mark(c: &mut AedatCounters, b: &AedatCounters, p: &PacketRef) {
    let k = |c: &AedatCounters| [c.bad_packets + c.untimed_packets, c.dropped_negative_coord, c.trigger_packets, c.time_regressions, c.out_of_geometry, c.polarity_not_binary, c.element_count_mismatch];
    let (now, was) = (k(c), k(b));
    for i in 0..7 {
        if c.first[i].is_none() && now[i] > was[i] {
            c.first[i] = Some((p.offset, p.offset + p.size as u64, if i == 2 { 0 } else { b.events }));
        }
    }
}

pub struct Aedat4Reader<R: Read + Seek = File> {
    r: R,
    /// Shared opened file for positioned packet reads; generic readers retain caller I/O.
    packet_file: Option<std::sync::Arc<File>>,
    pub compression: Compression,
    /// -1: no data table (recording not closed); packets were found by scanning.
    pub data_table_position: i64,
    pub info_xml: String,
    pub streams: Vec<StreamInfo>,
    pub file_size: u64,
    pub packets: Vec<PacketRef>,
    pub counters: AedatCounters,
    /// Table entries without timestamps (skipped), as their packets (a negative offset or size cannot be read).
    untimed: Vec<PacketRef>,
    /// The bytes of the last read: the file from `raw_at`.
    raw: Input,
    raw_at: u64,
    /// Where in `raw` the stored bytes of the last packet read lie.
    stored: (usize, usize),
    scratch: Vec<u8>,
    codecs: codec::Codecs,
    /// Where the next byte `r` reads lies in the file, when known.
    io_position: Option<u64>,
    acq: AcquisitionId,
    /// The current traversal announced its clock epoch.
    announced: bool,
    /// The trigger streams were counted (once per reader: every traversal passes them).
    triggers_counted: bool,
    /// The traversal [`Aedat4Reader::decode_packet`] runs: the trigger streams and whether it counts their packets.
    traversal: (Vec<i32>, bool),
    /// [`Aedat4Reader::begin_traversal`] started the traversal that the next `decode_packet(0, ..)` continues.
    begun: bool,
    /// Threads a whole-stream decode may start ([`Aedat4Reader::with_workers`]); 0: automatic work policy.
    workers: usize,
    /// Temporal history belongs to one forward traversal of one event stream.
    last_time: Option<i64>,
    time_stream: Option<i32>,
    time_packet: Option<usize>,
    check_time: bool,
    /// Verified reset witnesses: table position and trigger stream, cached on the first traversal.
    time_resets: Vec<(usize, i32)>,
    time_triggers: Vec<usize>,
    stamp: Option<FileStamp>,
    fingerprint: Option<Print>,
    reused: bool,
    opened: AedatCounters,
    cut_events_max: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FileStamp {
    len: u64,
    modified: Option<std::time::SystemTime>,
    node: (u64, u64),
}

impl FileStamp {
    fn of(metadata: &std::fs::Metadata) -> Option<Self> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Some(Self { len: metadata.len(), modified: metadata.modified().ok(), node: (metadata.dev(), metadata.ino()) })
        }
        #[cfg(not(unix))]
        {
            let _ = metadata;
            None
        }
    }
}

const FINGERPRINT_BODY: usize = 56;

#[derive(Clone, Copy)]
struct Print {
    len: usize,
    bytes: [u8; 2 * (8 + FINGERPRINT_BODY)],
    table: u64,
}

impl Print {
    fn to_vec(self) -> Vec<u8> {
        let mut v = self.bytes[..self.len].to_vec();
        v.extend_from_slice(&self.table.to_le_bytes());
        v
    }
}

fn fingerprint(file: &File, packets: &[PacketRef], table: (i64, u64)) -> Option<Vec<u8>> {
    print(file, packets, table).map(Print::to_vec)
}

fn print(file: &File, packets: &[PacketRef], (at, end): (i64, u64)) -> Option<Print> {
    #[cfg(unix)]
    {
        use std::hash::Hasher;
        use std::os::unix::fs::FileExt;
        let mut out = Print { len: 0, bytes: [0; 2 * (8 + FINGERPRINT_BODY)], table: 0 };
        for p in [packets.first()?, packets.last()?] {
            let n = 8 + (p.size as usize).min(FINGERPRINT_BODY);
            file.read_exact_at(&mut out.bytes[out.len..out.len + n], p.offset.checked_sub(8)?).ok()?;
            out.len += n;
        }
        if let Ok(mut pos) = u64::try_from(at) {
            let mut h = std::hash::DefaultHasher::new();
            let mut buf = vec![0u8; (end.saturating_sub(pos)).min(1 << 16) as usize];
            while pos < end {
                let n = buf.len().min((end - pos) as usize);
                file.read_exact_at(&mut buf[..n], pos).ok()?;
                h.write(&buf[..n]);
                pos += n as u64;
            }
            out.table = h.finish();
        }
        Some(out)
    }
    #[cfg(not(unix))]
    {
        let _ = (file, packets, at, end);
        None
    }
}

#[derive(Clone, Debug)]
pub struct Aedat4Index {
    stamp: FileStamp,
    fingerprint: Vec<u8>,
    compression: Compression,
    data_table_position: i64,
    info_xml: String,
    streams: Vec<StreamInfo>,
    packets: Vec<PacketRef>,
    untimed: Vec<PacketRef>,
    counters: AedatCounters,
}

/// Adds `n` events (`None`: unknown) to `total`; past u64, or unknown, `unknown` counts it, so the sum stands as a
/// lower bound with no upper end.
fn tally(total: &mut u64, unknown: &mut u64, n: Option<u64>) {
    match n.and_then(|n| total.checked_add(n)) {
        Some(s) => *total = s,
        None => *unknown += 1,
    }
}

/// Hands each 16-byte event record (`t` i64, `x` and `y` i16, polarity u8) with coordinates that fit u16 to `put`, in
/// order; returns the records dropped for a negative coordinate, and the delivered ones outside `(w, h)` and with a
/// polarity other than 0 or 1.
#[inline(always)]
fn records(recs: &[u8], (w, h): (u32, u32), mut put: impl FnMut(u16, u16, u8, i64)) -> (u64, u64, u64) {
    let (mut negative, mut geometry, mut polarity) = (0u64, 0u64, 0u64);
    for r in recs.chunks_exact(16) {
        let (t, x, y, pol) = event(r);
        if x < 0 || y < 0 {
            negative += 1;
            continue;
        }
        geometry += (x as u32 >= w || y as u32 >= h) as u64;
        polarity += (pol > 1) as u64;
        put(x as u16, y as u16, (pol != 0) as u8, t);
    }
    (negative, geometry, polarity)
}

/// True when a record among `recs` has a negative x or y: [`records_into`] then writes slots it does not commit.
fn negative_in(recs: &[u8]) -> bool {
    recs.chunks_exact(16).any(|r| (r[9] | r[11]) & 0x80 != 0)
}

/// [`records`] into record slots until they are full: returns the records read, the slots written and the counts. A
/// block of records with coordinates inside the geometry and binary polarity, the common case, is copied in one pass
/// that only gathers two flag words; a block with any other record is converted record by record.
#[inline(always)]
fn records_into(recs: &[u8], (w, h): (u32, u32), slots: &mut [EventCD]) -> (usize, usize, (u64, u64, u64)) {
    let k = slots.len().min(recs.len() / 16);
    let kk = flag_bias((w, h));
    let (mut flags, mut pols) = (0u32, 0u64);
    for (s, r) in slots[..k].iter_mut().zip(recs[..16 * k].chunks_exact(16)) {
        let t = i64::from_le_bytes(r[0..8].try_into().unwrap());
        let v = u64::from_le_bytes(r[8..16].try_into().unwrap());
        let xy = v as u32;
        flags |= xy | xy.wrapping_add(kk);
        pols |= v;
        put_cd(s, v as u16, (v >> 16) as u16, (v >> 32) as u8, t);
    }
    if flags & 0x8000_8000 == 0 && pols & 0xFE_0000_0000 == 0 {
        return (k, k, (0, 0, 0));
    }
    records_into_exact(recs, (w, h), slots)
}

/// [`records`] into a spare's rows: every record is written in one fill that also gathers the sign bits and the flags
/// [`records_into`] gathers, as a provisional range of rows ([`CdSpare::ranges`]) that counts only once the packet
/// shows no negative coordinate (the common case), its anomalies counted again only when flagged. A packet with one
/// never counts those rows: they stay unwritten as far as the sink knows, and the packet is written record by record
/// over them.
#[inline(always)]
fn records_fill(recs: &[u8], (w, h): (u32, u32), sp: &mut CdSpare<'_>) -> (u64, u64, u64) {
    let kk = flag_bias((w, h));
    let (mut signs, mut flags, mut pols) = (0u32, 0u32, 0u64);
    let mut ranges = sp.ranges();
    let Some(rows) = ranges.take(recs.len() / 16) else { return records(recs, (w, h), |x, y, p, t| sp.push(x, y, p, t)) };
    let filled = rows.fill(|i| clean_row(&recs[16 * i..16 * i + 16], kk, &mut signs, &mut flags, &mut pols));
    if signs & 0x8000_8000 != 0 {
        return records(recs, (w, h), |x, y, p, t| sp.push(x, y, p, t));
    }
    sp.commit([filled]);
    if flags & 0x8000_8000 == 0 && pols & 0xFE_0000_0000 == 0 {
        return (0, 0, 0);
    }
    records(recs, (w, h), |_, _, _, _| {})
}

/// [`records`] into a range of rows lent whole, on any thread, as [`records_fill`] fills a spare: `None` for a packet
/// with a negative coordinate, whose kept events do not fill the range (its rows, written, never count: the proof is
/// dropped). Returns the proof and the out-of-geometry and non-binary-polarity counts.
#[inline(always)]
fn records_rows(recs: &[u8], (w, h): (u32, u32), rows: RowRange<'_>, check_time: bool, times: &mut TimeSummary) -> Option<(Filled, (u64, u64))> {
    if rows.len() != recs.len() / 16 {
        return None;
    }
    let kk = flag_bias((w, h));
    let (mut signs, mut flags, mut pols) = (0u32, 0u32, 0u64);
    let filled = rows.fill(|i| {
        let row = clean_row(&recs[16 * i..16 * i + 16], kk, &mut signs, &mut flags, &mut pols);
        if check_time { times.observe(row.3); }
        row
    });
    if signs & 0x8000_8000 != 0 {
        return None;
    }
    if flags & 0x8000_8000 == 0 && pols & 0xFE_0000_0000 == 0 {
        return Some((filled, (0, 0)));
    }
    let (_, geometry, polarity) = records(recs, (w, h), |_, _, _, _| {});
    Some((filled, (geometry, polarity)))
}

/// One record as a row, its sign bits (x and y as stored: bits 15 and 31) and flag words gathered ([`flag_bias`]).
#[inline(always)]
fn clean_row(r: &[u8], kk: u32, signs: &mut u32, flags: &mut u32, pols: &mut u64) -> (u16, u16, u8, i64) {
    let t = i64::from_le_bytes(r[0..8].try_into().unwrap());
    let v = u64::from_le_bytes(r[8..16].try_into().unwrap());
    *signs |= v as u32;
    *flags |= (v as u32).wrapping_add(kk);
    *pols |= v;
    (v as u16, (v >> 16) as u16, ((v >> 32) as u8 != 0) as u8, t)
}

/// x + 0x8000 - w reaches bit 15 exactly when x >= w (a geometry wider than 0x8000 holds every u16 below it), y
/// likewise bit 31, in `(x | y << 16).wrapping_add(bias)`; a negative coordinate has its sign bit set already.
#[inline(always)]
fn flag_bias((w, h): (u32, u32)) -> u32 {
    let bias = |n: u32| if n <= 0x8000 { 0x8000 - n } else { 0 };
    bias(w) | bias(h) << 16
}

/// [`records_into`] record by record: a record with a negative coordinate takes no slot.
#[inline(never)]
fn records_into_exact(recs: &[u8], (w, h): (u32, u32), slots: &mut [EventCD]) -> (usize, usize, (u64, u64, u64)) {
    let (mut negative, mut geometry, mut polarity) = (0u64, 0u64, 0u64);
    let (mut used, mut j) = (0, 0);
    for r in recs.chunks_exact(16) {
        if j == slots.len() {
            break;
        }
        used += 1;
        let (t, x, y, pol) = event(r);
        if x < 0 || y < 0 {
            negative += 1;
            continue;
        }
        geometry += (x as u32 >= w || y as u32 >= h) as u64;
        polarity += (pol > 1) as u64;
        put_cd(&mut slots[j], x as u16, y as u16, (pol != 0) as u8, t);
        j += 1;
    }
    (used, j, (negative, geometry, polarity))
}

/// One 16-byte event record: time, x and y (i16), polarity.
#[inline(always)]
fn event(r: &[u8]) -> (i64, i16, i16, u8) {
    (i64::from_le_bytes(r[0..8].try_into().unwrap()), i16::from_le_bytes([r[8], r[9]]), i16::from_le_bytes([r[10], r[11]]), r[12])
}

/// Temporal observation of one provisional packet, committed only with its rows. A held packet is observed
/// again by `deliver`; its provisional summary never changes the traversal's accounting.
#[derive(Default)]
struct TimeSummary {
    first: Option<i64>,
    last: Option<i64>,
    regressions: u64,
    #[cfg(test)] trace: Option<std::sync::Arc<temporal_tests::Trace>>,
}
impl TimeSummary {
    #[inline(always)]
    fn observe(&mut self, timestamp: i64) {
        self.regressions += self.last.is_some_and(|last| timestamp < last) as u64;
        self.first.get_or_insert(timestamp);
        self.last = Some(timestamp);
        #[cfg(test)] if let Some(trace) = &self.trace { temporal_tests::record(trace, 1); }
    }

    fn apply(&self, counters: &mut AedatCounters, previous: &mut Option<i64>) {
        if let Some(first) = self.first {
            counters.time_regressions += self.regressions + previous.is_some_and(|last| first < last) as u64;
            *previous = self.last;
        }
    }
}

/// AEDAT timestamps are signed Unix microseconds, with no counter wrap. The producer
/// EventStore contract requires monotonic time; a strict decrease is an observed ordering
/// anomaly, not proof of duplicated content or an exact number of lost events.
fn observe_times(counters: &mut AedatCounters, previous: &mut Option<i64>, records: &[u8]) {
    #[cfg(test)] temporal_tests::caller_scan(records.len() / 16);
    for record in records.chunks_exact(16) {
        let timestamp = i64::from_le_bytes(record[..8].try_into().unwrap());
        if previous.is_some_and(|last| timestamp < last) {
            counters.time_regressions += 1;
        }
        *previous = Some(timestamp);
    }
}

#[derive(Default)]
struct Converted {
    written: usize,
    counts: (u64, u64, u64),
    times: TimeSummary,
}

#[inline(always)]
fn convert(recs: &[u8], wh: (u32, u32), check_time: bool, out: &mut Vec<EventCD>, mut times: TimeSummary) -> Converted {
    let n = recs.len() / 16;
    if out.len() < n {
        out.resize(n, EventCD::default());
    }
    let (_, written, counts) = records_into(recs, wh, &mut out[..n]);
    if check_time {
        for r in recs.chunks_exact(16) {
            times.observe(i64::from_le_bytes(r[..8].try_into().unwrap()));
        }
    }
    Converted { written, counts, times }
}

fn announce<S: Sink>(announced: &mut bool, n: usize, body: &[u8], start: usize, sink: &mut S) {
    if n > 0 && !*announced {
        *announced = true;
        sink.clock_epoch(FILE_EPOCH, i64::from_le_bytes(body[start..start + 8].try_into().unwrap()));
    }
}

#[allow(clippy::too_many_arguments)]
fn deliver_converted<S: Sink>(c: &mut AedatCounters, last_time: &mut Option<i64>, check_time: bool, announced: &mut bool, p: &PacketRef, result: Result<(usize, usize), String>, body: &[u8], conv: Converted, recs: &[EventCD], sink: &mut S) {
    let Ok((start, n)) = result else {
        return deliver(c, last_time, check_time, announced, p, result, body, (u32::MAX, u32::MAX), sink);
    };
    c.packets += 1;
    if let Some(e) = p.elements {
        c.element_count_mismatch += (e != n as i64) as u64;
    }
    announce(announced, n, body, start, sink);
    if check_time {
        conv.times.apply(c, last_time);
    }
    let recs = &recs[..conv.written];
    let mut done = 0;
    while done < recs.len() {
        let Some(mut sp) = sink.cd_spare(recs.len() - done) else { break };
        let k = sp.room().min(recs.len() - done);
        if k == 0 {
            break;
        }
        let mut ranges = sp.ranges();
        match ranges.take(k) {
            Some(rows) => {
                let filled = rows.fill(|i| {
                    let e = &recs[done + i];
                    (e.x, e.y, e.p as u8, e.t)
                });
                sp.commit([filled]);
            }
            None => {
                for e in &recs[done..done + k] {
                    sp.push(e.x, e.y, e.p as u8, e.t);
                }
            }
        }
        done += k;
    }
    while done < recs.len() {
        let Some(slots) = sink.cd_slots(recs.len() - done) else { break };
        if slots.is_empty() {
            break;
        }
        let k = slots.len();
        slots.copy_from_slice(&recs[done..done + k]);
        sink.cd_commit(k);
        done += k;
    }
    for e in &recs[done..] {
        sink.cd(e.x, e.y, e.p as u8, e.t);
    }
    let (negative, geometry, polarity) = conv.counts;
    c.dropped_negative_coord += negative;
    c.out_of_geometry += geometry;
    c.polarity_not_binary += polarity;
    c.events += n as u64 - negative;
    sink.flush();
}

/// Delivers one event packet's decode result (`body`: the packet's decompressed bytes) with the accounting both decode
/// paths share: its events into `sink`, the clock epoch first once per traversal, then a flush; or its loss.
fn deliver<S: Sink>(c: &mut AedatCounters, last_time: &mut Option<i64>, check_time: bool, announced: &mut bool, p: &PacketRef, result: Result<(usize, usize), String>, body: &[u8], (w, h): (u32, u32), sink: &mut S) {
    c.packets += 1;
    match result {
        Ok((start, n)) => {
            if let Some(e) = p.elements {
                c.element_count_mismatch += (e != n as i64) as u64;
            }
            announce(announced, n, body, start, sink);
            if n > 0 && sink.slots_first() {
                let recs = &body[start..start + 16 * n];
                let bits = dv_scan(recs, flag_bias((w, h)));
                let wrote = bits & DV_NEGATIVE == 0 && match sink.cd_slots(n) {
                    Some(s) if s.len() == n => {
                        dv_write(recs, s);
                        true
                    }
                    _ => false,
                };
                if wrote {
                    sink.cd_commit(n);
                    if check_time {
                        if bits & DV_UNORDERED == 0 {
                            let (first, last) = first_last(recs);
                            c.time_regressions += last_time.is_some_and(|l| first < l) as u64;
                            *last_time = Some(last);
                        } else {
                            observe_times(c, last_time, recs);
                        }
                    }
                    if bits & DV_FLAGGED != 0 {
                        let (_, geometry, polarity) = records(recs, (w, h), |_, _, _, _| {});
                        c.out_of_geometry += geometry;
                        c.polarity_not_binary += polarity;
                    }
                    c.events += n as u64;
                    sink.flush();
                    return;
                }
            }
            // The records go straight into rows the sink lends while it lends them (a loan may hold fewer rows than
            // asked, and an empty one ends the loans), then into its record slots, then one `cd` each; the packet's
            // counts are summed in locals and added once.
            let recs = &body[start..start + 16 * n];
            if check_time { observe_times(c, last_time, recs); }
            let (mut negative, mut geometry, mut polarity) = (0, 0, 0);
            let mut done = 0;
            while done < n {
                let Some(mut sp) = sink.cd_spare(n - done) else { break };
                let k = sp.room().min(n - done);
                if k == 0 {
                    break;
                }
                let c = records_fill(&recs[16 * done..16 * (done + k)], (w, h), &mut sp);
                (negative, geometry, polarity) = (negative + c.0, geometry + c.1, polarity + c.2);
                done += k;
            }
            let keep_tail = sink.cd_slots_keep_tail();
            while done < n {
                let Some(slots) = sink.cd_slots(n - done) else { break };
                if slots.is_empty() {
                    break;
                }
                let rest = &recs[16 * done..];
                let (used, written, c) = if keep_tail && negative_in(&rest[..16 * slots.len().min(rest.len() / 16)]) {
                    records_into_exact(rest, (w, h), slots)
                } else {
                    records_into(rest, (w, h), slots)
                };
                (negative, geometry, polarity) = (negative + c.0, geometry + c.1, polarity + c.2);
                sink.cd_commit(written);
                done += used;
            }
            let r = records(&recs[16 * done..], (w, h), |x, y, p, t| sink.cd(x, y, p, t));
            (negative, geometry, polarity) = (negative + r.0, geometry + r.1, polarity + r.2);
            c.dropped_negative_coord += negative;
            c.out_of_geometry += geometry;
            c.polarity_not_binary += polarity;
            c.events += n as u64 - negative;
            sink.flush();
        }
        Err(_) => {
            c.bad_packets += 1;
            tally(&mut c.lost_events, &mut c.bad_packets_unknown_count, p.elements.filter(|&e| e >= 0).map(|e| e as u64));
        }
    }
}

impl Aedat4Reader<File> {
    /// Opens a file with a stable source-generation identity ([`AcquisitionId::for_file`]).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, AedatError> {
        Self::open_with(path.as_ref(), None)
    }

    pub fn reopen(path: impl AsRef<Path>, index: &Aedat4Index) -> Result<Self, AedatError> {
        Self::open_with(path.as_ref(), Some(index))
    }

    fn open_with(path: &Path, index: Option<&Aedat4Index>) -> Result<Self, AedatError> {
        let file = File::open(path)?;
        let metadata = file.metadata()?;
        let acquisition = AcquisitionId::for_file(path, &metadata);
        let stamp = FileStamp::of(&metadata);
        let probe = file.try_clone().ok();
        // A failed duplicate retains the original path and its opening/error behavior.
        #[cfg(any(unix, windows))]
        let packet_file = file.try_clone().ok().map(std::sync::Arc::new);
        let unchanged = |ix: &&Aedat4Index| stamp == Some(ix.stamp) && probe.as_ref().and_then(|f| fingerprint(f, &ix.packets, (ix.data_table_position, ix.stamp.len))).as_ref() == Some(&ix.fingerprint);
        let hit = index.filter(unchanged);
        let mut reader = match hit {
            Some(ix) => Self::indexed(file, ix),
            None => Self::new(file)?,
        };
        reader.reused = hit.is_some();
        reader.fingerprint = probe.as_ref().and_then(|f| print(f, &reader.packets, (reader.data_table_position, reader.file_size)));
        #[cfg(any(unix, windows))]
        { reader.packet_file = packet_file; }
        reader.acq = acquisition;
        reader.stamp = stamp;
        Ok(reader)
    }

    fn indexed(file: File, ix: &Aedat4Index) -> Self {
        let mut me = Self::blank(file, ix.compression, ix.data_table_position, ix.info_xml.clone(), ix.streams.clone(), ix.stamp.len, Vec::new(), Some(0));
        me.packets = ix.packets.clone();
        me.untimed = ix.untimed.clone();
        me.counters = ix.counters;
        me.opened = ix.counters;
        me
    }

    pub fn reused_index(&self) -> bool {
        self.reused
    }

    pub fn index(&self) -> Option<Aedat4Index> {
        Some(Aedat4Index {
            stamp: self.stamp?,
            fingerprint: self.fingerprint.map(Print::to_vec)?,
            compression: self.compression,
            data_table_position: self.data_table_position,
            info_xml: self.info_xml.clone(),
            streams: self.streams.clone(),
            packets: self.packets.clone(),
            untimed: self.untimed.clone(),
            counters: self.opened,
        })
    }
}

impl<R: Read + Seek> Aedat4Reader<R> {
    /// The reader over `r`, which it reads in windows of its own (the file's first 64 KiB; then each packet with the
    /// packets the traversal reads next), so an unbuffered `r` such as a [`File`] is the right one.
    pub fn new(mut r: R) -> Result<Self, AedatError> {
        let file_size = r.seek(SeekFrom::End(0))?;
        r.seek(SeekFrom::Start(0))?;
        // the magic, the header size and, in one read, the header with the packets after it
        let mut raw = vec![0u8; file_size.min(WINDOW) as usize];
        r.read_exact(&mut raw)?;
        if raw.get(..14) != Some(AEDAT4_MAGIC) {
            return Err(AedatError::NotAedat4);
        }
        let Some(sz) = raw.get(14..18) else { return corrupt("file ends inside the header size") };
        let hsize = u32::from_le_bytes(sz.try_into().unwrap()) as u64;
        if hsize > MAX_PACKET || 18 + hsize > file_size {
            return corrupt(format!("header size {hsize} does not fit the {file_size}-byte file"));
        }
        if raw.len() < 18 + hsize as usize {
            let have = raw.len();
            raw.resize(18 + hsize as usize, 0);
            r.read_exact(&mut raw[have..])?;
        }
        let hb = &raw[18..18 + hsize as usize];
        let (compression, dtp, xml) = (|| -> Result<_, String> {
            if hb.get(4..8) != Some(b"IOHE") {
                return Err("IOHeader identifier is not IOHE".into());
            }
            let t = Table::root(hb)?;
            let c = t.i32(0, 0)?;
            let dtp = t.i64(1, -1)?;
            let xml = String::from_utf8_lossy(t.string(2)?.unwrap_or(b"")).into_owned();
            Ok((c, dtp, xml))
        })()
        .map_err(AedatError::Corrupt)?;
        let compression = Compression::from_i32(compression)?;
        let streams = parse_streams(&xml);
        let first_packet = 18 + hsize;
        let io_position = Some(raw.len() as u64);
        let mut me = Self::blank(r, compression, dtp, xml, streams, file_size, raw, io_position);
        if dtp >= 0 && (dtp as u64) < file_size {
            if let Err(e) = me.load_table(dtp as u64) {
                if file_size - dtp as u64 > MAX_TABLE || me.scan(first_packet, dtp as u64)? != dtp as u64 {
                    return Err(e);
                }
                me.counters.missing_table_at = Some(dtp as u64);
                me.cut_events_max = Some(0);
            }
        } else {
            if dtp >= 0 {
                me.counters.missing_table_at = Some(dtp as u64);
            }
            me.scan(first_packet, file_size)?;
        }
        me.opened = me.counters;
        Ok(me)
    }

    #[allow(clippy::too_many_arguments)]
    fn blank(r: R, compression: Compression, dtp: i64, xml: String, streams: Vec<StreamInfo>, file_size: u64, raw: Vec<u8>, io_position: Option<u64>) -> Self {
        Self {
            r,
            check_time: true,
            packet_file: None,
            compression,
            data_table_position: dtp,
            info_xml: xml,
            streams,
            file_size,
            packets: Vec::new(),
            counters: AedatCounters::default(),
            untimed: Vec::new(),
            raw: raw.into(),
            raw_at: 0,
            stored: (0, 0),
            scratch: Vec::new(),
            codecs: codec::Codecs::default(),
            io_position,
            acq: AcquisitionId::mint(),
            announced: false,
            triggers_counted: false,
            traversal: (Vec::new(), false),
            begun: false,
            workers: 0,
            last_time: None,
            time_stream: None,
            time_packet: None,
            time_resets: Vec::new(),
            time_triggers: Vec::new(),
            stamp: None,
            fingerprint: None,
            reused: false,
            opened: AedatCounters::default(),
            cut_events_max: None,
        }
    }

    fn load_table(&mut self, pos: u64) -> Result<(), AedatError> {
        if pos >= self.file_size {
            return corrupt("FileDataTable set but not present, truncated file");
        }
        if self.file_size - pos > MAX_TABLE {
            return corrupt(format!("FileDataTable at {pos} would span {} bytes to the end of the file (limit {MAX_TABLE})", self.file_size - pos));
        }
        let mut buf = vec![0u8; (self.file_size - pos) as usize];
        read_at(&mut self.r, &mut self.io_position, pos, &mut buf)?;
        let mut expanded = Vec::new();
        let table = if self.compression == Compression::None {
            &buf
        } else {
            self.codecs.expand(self.compression, &buf, &mut expanded, MAX_TABLE).map_err(AedatError::Corrupt)?;
            self.counters.lz4_zero_offsets += self.codecs.zero_offsets();
            &expanded
        };
        let mut negative = 0u64;
        let mut untimed = Vec::new();
        let packets = (|| -> Result<Vec<PacketRef>, String> {
            let fb = sized_root(table, b"FTAB")?;
            let t = Table::root(fb)?;
            let Some((v, n)) = t.vector(0)? else { return Ok(Vec::new()) };
            let mut out = Vec::with_capacity(n.min(1 << 20));
            for i in 0..n {
                let ep = v + 4 * i;
                let e = Table::at(fb, forward(ep, u32_at(fb, ep)?)?)?;
                // field 1: PacketInfo struct { StreamID: i32, Size: i32 } stored inline
                let Some(pi) = e.field(1)? else { return Err("FileDataDefinition without PacketInfo".into()) };
                let (stream, size) = (i32_at(fb, pi)?, i32_at(fb, pi + 4)?);
                let ts_start = e.i64(3, 0)?;
                if ts_start == -1 {
                    // dv-processing ignores entries without timestamps: skipped, and counted when they hold events
                    let (n, off) = (e.i64(2, 0)?, e.i64(0, 0)?);
                    let offset = u64::try_from(off).unwrap_or(u64::MAX);
                    untimed.push(PacketRef { offset, stream, size: u32::try_from(size).unwrap_or(u32::MAX), elements: (n >= 0).then_some(n) });
                    continue;
                }
                let off = e.i64(0, 0)?;
                if off < 0 || size < 0 {
                    return Err("negative offset or size in FileDataTable".into());
                }
                // A negative element count is invalid metadata: the count is unknown, never zero.
                let n = e.i64(2, 0)?;
                negative += (n < 0) as u64;
                out.push(PacketRef { offset: off as u64, stream, size: size as u32, elements: (n >= 0).then_some(n) });
            }
            Ok(out)
        })()
        .map_err(AedatError::Corrupt)?;
        self.packets = packets;
        self.untimed = untimed;
        self.counters.negative_element_count = negative;
        Ok(())
    }

    /// Without a table: packets in file order, as dv-processing's `buildFileDataTable`.
    fn scan(&mut self, first: u64, end: u64) -> Result<u64, AedatError> {
        let mut pos = first;
        self.cut_events_max = None;
        while pos + 8 < end {
            let i = self.fetch(pos, pos + 8, u64::MAX)?;
            let h = &self.raw[i..i + 8];
            let (stream, size) = (i32::from_le_bytes(h[0..4].try_into().unwrap()), i32::from_le_bytes(h[4..8].try_into().unwrap()));
            if size < 0 || pos + 8 + size as u64 > end {
                if size >= 0 {
                    let to = (pos + 8 + 18).min(end);
                    let i = self.fetch(pos + 8, to, u64::MAX)?;
                    self.cut_events_max = packet_events_max(self.compression, size as u64, &self.raw[i..i + (to - pos - 8) as usize]);
                }
                break;
            }
            self.packets.push(PacketRef { offset: pos + 8, stream, size: size as u32, elements: None });
            pos += 8 + size as u64;
        }
        self.counters.truncated_bytes = self.file_size - pos;
        self.counters.truncated_at = (self.file_size > pos).then_some(pos);
        Ok(pos)
    }

    /// Chooses the event stream: the one named `name`, or without a name the only `EVTS` stream.
    pub fn event_stream(&self, name: Option<&str>) -> Result<&StreamInfo, AedatError> {
        let ev: Vec<&StreamInfo> = self.streams.iter().filter(|s| s.type_id == "EVTS").collect();
        match name {
            Some(n) => ev.into_iter().find(|s| s.name == n).ok_or(AedatError::NoEventStream),
            None => match ev.len() {
                0 => Err(AedatError::NoEventStream),
                1 => Ok(ev[0]),
                _ => Err(AedatError::AmbiguousEventStream(ev.iter().map(|s| s.name.clone()).collect())),
            },
        }
    }

    /// The recording's durable identity ([`AcquisitionId`] below 2^63), overriding the file fingerprint from
    /// [`Self::open`] or the process-local id from [`Self::new`]. A minted id is refused
    /// ([`ReservedAcquisition`] names the range). The id names one event stream's history: two
    /// readers of one file that decode different event streams need two ids, or a union of their ledgers takes their
    /// incidents for one.
    pub fn with_acquisition(mut self, acq: AcquisitionId) -> Result<Self, ReservedAcquisition> {
        self.acq = acq.checked_durable()?;
        Ok(self)
    }

    /// Threads a whole-stream decode ([`Self::decode_stream`], [`Self::decode_all`], [`Self::read_all`]) may start:
    /// 0, the default, uses at most one worker per stored MiB and available core. With usable table work estimates,
    /// NONE uses the caller for at most 524,288 possible events; ZSTD uses at least up to four available workers
    /// from 131,072 estimated events. These estimates do not validate payloads; unusable metadata retains the byte
    /// policy. Fewer than 16 packets uses the caller. Positive counts retain the 1-MiB gate; 1 always uses the caller
    /// alone ([`Self::workers_for`]).
    pub fn with_workers(mut self, n: usize) -> Self {
        self.workers = n;
        self
    }

    /// Decodes every packet of `stream` into `sink` (flushed after each packet), and counts what is not delivered:
    /// the stream's table entries without timestamps and every trigger stream's events. A large stream is decoded on
    /// several threads ([`Self::with_workers`], [`Self::decode_stream_parallel`]) with the same events, order and
    /// accounting.
    pub fn decode_stream<S: Sink>(&mut self, stream: &StreamInfo, sink: &mut S) -> Result<(), AedatError> {
        match self.workers_for(stream) {
            1 => self.decode_stream_parallel(stream, sink, 1),
            n => self.decode_stream_parallel(stream, sink, n),
        }
    }

    /// [`Self::decode_stream`] on the calling thread.
    fn decode_stream_serial<S: Sink>(&mut self, stream: &StreamInfo, sink: &mut S) -> Result<(), AedatError> {
        let traversal = self.begin_stream(stream);
        sink.reserve_events(self.event_bound(stream));
        for k in 0..self.packets.len() {
            self.packet(k, stream, &traversal, sink);
        }
        Ok(())
    }

    /// Decodes table packet `index` into `sink` when it belongs to `stream`, reusing decompression storage, with
    /// [`Self::decode_stream`]'s accounting: packet 0 starts a traversal (the stream's untimed table entries counted,
    /// the clock epoch announced again before its first event), and the trigger packets it passes are counted on the
    /// reader's first traversal. Other streams are skipped. A traversal runs the packets in table order from 0.
    pub fn decode_packet<S: Sink>(&mut self, index: usize, stream: &StreamInfo, sink: &mut S) -> Result<(), AedatError> {
        if index >= self.packets.len() {
            return Err(AedatError::Corrupt("packet index out of range".into()));
        }
        let begun = std::mem::take(&mut self.begun);
        if index == 0 {
            if !begun {
                self.traversal = self.begin_stream(stream);
            }
        } else if self.time_stream != Some(stream.id) || self.time_packet.is_none_or(|previous| index <= previous) {
            // Seeking or switching streams is caller order, not evidence of file corruption.
            self.last_time = None;
        }
        self.time_stream = Some(stream.id);
        self.time_packet = Some(index);
        let traversal = std::mem::take(&mut self.traversal);
        self.packet(index, stream, &traversal, sink);
        self.traversal = traversal;
        Ok(())
    }

    /// Starts a traversal of `stream` for [`Self::decode_packet`] with the accounting packet 0 would start it with (the
    /// stream's untimed table entries, and on the first traversal the trigger entries among them), so a table that lists
    /// no timed packet still counts them. A `decode_packet(0, ..)` right after it continues this traversal.
    pub fn begin_traversal(&mut self, stream: &StreamInfo) {
        self.traversal = self.begin_stream(stream);
        self.begun = true;
    }

    /// One table packet of a traversal of `stream`: a trigger packet is counted (when the traversal counts them), an
    /// event packet of `stream` delivered, any other skipped.
    fn packet<S: Sink>(&mut self, k: usize, stream: &StreamInfo, (triggers, count_triggers): &(Vec<i32>, bool), sink: &mut S) {
        let p = self.packets[k];
        let trigger = triggers.contains(&p.stream);
        if !trigger && p.stream != stream.id { return; }
        let read = |q: &PacketRef| q.stream == stream.id || *count_triggers && triggers.contains(&q.stream);
        let reach = if self.held(&p).is_some() { 0 } else { reach(&p, &self.packets[k + 1..], read) };
        if trigger {
            self.observe_trigger(k, reach, *count_triggers);
            if self.reset_at(k, stream) { self.last_time = None; }
            return;
        }
        let (w, h) = stream.size.map_or((u32::MAX, u32::MAX), |g| (g.width as u32, g.height as u32));
        let result = self.read_packet(&p, reach);
        let body = if self.compression == Compression::None { &self.raw[self.stored.0..self.stored.1] } else { &self.scratch };
        let b = self.counters;
        deliver(&mut self.counters, &mut self.last_time, self.check_time, &mut self.announced, &p, result, body, (w, h), sink);
        mark(&mut self.counters, &b, &p);
    }

    /// Starts a traversal of `stream`: counts the stream's table entries without timestamps and, on the reader's first
    /// traversal, the trigger packets among them. Returns the trigger streams and whether this traversal counts their
    /// packets.
    /// The sink's one capacity hint for a traversal of `stream`: the table's counts of its packets, each at most what
    /// the packet's stored bytes hold (one event per 16 bytes uncompressed, one per byte compressed); a packet without a
    /// count adds its bound when uncompressed, nothing when compressed. A table entry states its own size and offset, so
    /// the sum is cut to what the whole file holds; a table whose entries overlap or run past the end cannot ask for more.
    fn event_bound(&self, stream: &StreamInfo) -> usize {
        let none = self.compression == Compression::None;
        let per_byte = |bytes: u64| if none { bytes / 16 } else { bytes };
        let bound = |p: &PacketRef| {
            let held = per_byte(p.size as u64);
            match p.elements {
                Some(e) => u64::try_from(e).unwrap_or(0).min(held),
                None if none => held,
                None => 0,
            }
        };
        let n: u64 = self.packets.iter().filter(|p| p.stream == stream.id).map(bound).sum();
        usize::try_from(n.min(per_byte(self.file_size))).unwrap_or(usize::MAX)
    }

    /// The most events one packet of `stream` holds by the table: its count, cut to what its stored bytes can hold (one
    /// event per 16 bytes uncompressed, one per byte compressed); a packet without a count stands at its byte bound
    /// when uncompressed, and makes the bound unknown (None) when compressed. A packet that holds more than its count
    /// (an `element_count_mismatch`) still decodes in full.
    pub fn packet_bound(&self, stream: &StreamInfo) -> Option<usize> {
        let none = self.compression == Compression::None;
        let mut most = 0u64;
        for p in self.packets.iter().filter(|p| p.stream == stream.id) {
            let held = if none { p.size as u64 / 16 } else { p.size as u64 };
            most = most.max(match p.elements {
                Some(e) => u64::try_from(e).unwrap_or(0).min(held),
                None if none => held,
                None => return None,
            });
        }
        usize::try_from(most).ok()
    }

    fn begin_stream(&mut self, stream: &StreamInfo) -> (Vec<i32>, bool) {
        let triggers: Vec<i32> = self.streams.iter().filter(|s| s.type_id == "TRIG").map(|s| s.id).collect();
        let count_triggers = !self.triggers_counted;
        self.triggers_counted = true;
        self.announced = false;
        self.last_time = None;
        self.time_stream = Some(stream.id);
        self.time_packet = None;
        for k in 0..self.untimed.len() {
            let p = self.untimed[k];
            if p.stream == stream.id {
                let b = self.counters;
                let c = &mut self.counters;
                c.untimed_packets += 1;
                tally(&mut c.untimed_elements, &mut c.untimed_unknown_count, p.elements.map(|n| n as u64));
                mark(&mut self.counters, &b, &p);
            } else if count_triggers && triggers.contains(&p.stream) {
                self.count_triggers(&p, 0);
            }
        }
        (triggers, count_triggers)
    }

    /// Cache reset witnesses as trigger packets are encountered. Accounting stays once on the first traversal;
    /// a later traversal that reaches a previously unvisited packet still learns its reset without recounting it.
    fn observe_trigger(&mut self, k: usize, reach: u64, count: bool) {
        let p = self.packets[k];
        let reset = if count {
            self.count_triggers(&p, reach)
        } else if !self.time_triggers.contains(&k) {
            let zeros = self.counters.lz4_zero_offsets;
            let reset = self.read_body(&p, reach).is_ok() && timestamp_reset(self.body()).unwrap_or(false);
            self.counters.lz4_zero_offsets = zeros;
            reset
        } else { return };
        self.time_triggers.push(k);
        if reset { self.time_resets.push((k, p.stream)); }
    }

    /// A reset applies only to an explicitly identified common camera. Unknown or different sources cannot
    /// excuse a descent. A witness is a boundary here, never a credit for an arbitrary later descent.
    fn reset_at(&self, k: usize, stream: &StreamInfo) -> bool {
        !stream.source.is_empty() && self.time_resets.iter().any(|&(index, id)| index == k
            && self.streams.iter().any(|s| s.id == id && s.source == stream.source))
    }

    fn has_time_resets(&self, stream: &StreamInfo) -> bool {
        self.time_resets.iter().any(|&(k, _)| self.reset_at(k, stream))
    }

    /// Counts the events of a trigger packet: its element vector's length, checked to fit the packet (a table count that
    /// differs is an `element_count_mismatch`); for a packet that cannot be read, the table's count, as for an event
    /// packet, else unknown.
    fn count_triggers(&mut self, p: &PacketRef, reach: u64) -> bool {
        let read = self.read_body(p, reach).is_ok();
        let held = read.then(|| elements(self.body(), b"TRIG", TRIGGER_SIZE).ok()).flatten();
        let reset = read && timestamp_reset(self.body()).unwrap_or(false);
        let b = self.counters;
        let c = &mut self.counters;
        if let (Some(n), Some(e)) = (held, p.elements) {
            c.element_count_mismatch += (e != n as i64) as u64;
        }
        c.trigger_packets += 1;
        tally(&mut c.trigger_events, &mut c.trigger_unknown_count, held.map(|n| n as u64).or(p.elements.map(|e| e as u64)));
        mark(&mut self.counters, &b, p);
        reset
    }

    /// Reads one packet body ([`Self::read_raw`]) and, in a compressed file, decompresses it into `self.scratch` with
    /// the reader's retained codecs; [`Self::body`] is the result.
    fn read_body(&mut self, p: &PacketRef, reach: u64) -> Result<(), String> {
        self.read_raw(p, reach)?;
        if self.compression == Compression::None {
            return Ok(());
        }
        self.codecs.expand(self.compression, &self.raw[self.stored.0..self.stored.1], &mut self.scratch, MAX_PACKET)?;
        self.counters.lz4_zero_offsets += self.codecs.zero_offsets();
        Ok(())
    }

    /// The packet body `read_body` read last: the stored bytes of an uncompressed file, else the decompressed ones.
    fn body(&self) -> &[u8] {
        if self.compression == Compression::None { &self.raw[self.stored.0..self.stored.1] } else { &self.scratch }
    }

    /// Reads one packet body and verifies it; returns where its events start in [`Self::body`] and how many there are.
    fn read_packet(&mut self, p: &PacketRef, reach: u64) -> Result<(usize, usize), String> {
        self.read_body(p, reach)?;
        events_vector(self.body())
    }

    /// Where `p`'s stored bytes start in `raw` when the last read holds them.
    fn held(&self, p: &PacketRef) -> Option<usize> {
        let end = p.offset.checked_add(p.size as u64)?;
        (p.offset >= self.raw_at && end <= self.raw_at + self.raw.len() as u64).then(|| (p.offset - self.raw_at) as usize)
    }

    /// Reads one packet's stored bytes into `raw`, at `stored`: from the last read when it holds them, else in one read
    /// to `reach` ([`Self::fetch`]). After a failure `stored` is empty.
    fn read_raw(&mut self, p: &PacketRef, reach: u64) -> Result<(), String> {
        self.read_raw_using(p, reach, &mut None)
    }

    fn read_raw_using(&mut self, p: &PacketRef, reach: u64, spare: &mut Option<Vec<u8>>) -> Result<(), String> {
        self.stored = (0, 0);
        if p.size as u64 > MAX_PACKET || p.offset.checked_add(p.size as u64).map_or(true, |e| e > self.file_size) { return Err("packet outside file".into()); }
        let i = self.fetch_using(p.offset, p.offset + p.size as u64, reach, spare).map_err(|e| e.to_string())?;
        self.stored = (i, i + p.size as usize);
        Ok(())
    }

    /// Makes the file's bytes `start..end` (inside the file) part of `raw` and returns where they begin there: from
    /// the last read when it holds them, else by one read to `to` (at most [`WINDOW`] bytes, never short of `end`,
    /// never past the file's end) from `start` or, when `start` lies at most [`READ_GAP`] bytes past the reader's
    /// position, from there. A read that fails is tried again for `start..end` alone, so a packet readable by itself is
    /// read.
    fn fetch(&mut self, start: u64, end: u64, to: u64) -> io::Result<usize> {
        self.fetch_using(start, end, to, &mut None)
    }

    fn fetch_using(&mut self, start: u64, end: u64, to: u64, spare: &mut Option<Vec<u8>>) -> io::Result<usize> {
        if start >= self.raw_at && end <= self.raw_at + self.raw.len() as u64 {
            return Ok((start - self.raw_at) as usize);
        }
        let from = match self.io_position { Some(q) if q <= start && start - q <= READ_GAP => q, _ => start };
        let to = to.min(from + WINDOW).max(end).min(self.file_size);
        let mut raw = self.raw.take_buffer(spare);
        raw.resize((to - from) as usize, 0);
        let mut read = read_at(&mut self.r, &mut self.io_position, from, &mut raw).map(|()| from);
        if read.is_err() && (from, to) != (start, end) {
            raw.resize((end - start) as usize, 0);
            read = read_at(&mut self.r, &mut self.io_position, start, &mut raw).map(|()| start);
        }
        if read.is_err() {
            raw.clear();
        }
        self.raw = raw.into();
        self.raw_at = *read.as_ref().unwrap_or(&0);
        read.map(|from| (start - from) as usize)
    }

    /// The selected event stream into `sink`.
    pub fn decode_all<S: Sink>(&mut self, name: Option<&str>, sink: &mut S) -> Result<(), AedatError> {
        let s = self.event_stream(name)?.clone();
        self.decode_stream(&s, sink)
    }

    /// The selected event stream into an [`EventBatch`], with the ledger.
    pub fn read_all(&mut self, name: Option<&str>) -> Result<(EventBatch, LossLedger), AedatError> {
        let s = self.event_stream(name)?.clone();
        let mut batch = EventBatch::new(s.size.unwrap_or(Geometry::new(1 << 15, 1 << 15)));
        self.decode_stream(&s, &mut SoaSink::new(&mut batch))?;
        Ok((batch, self.ledger()))
    }

    /// What the file tells of its losses, in this reader's acquisition. Packets that failed or that the table marks
    /// without timestamps (`Decode / CorruptPacket`), events with a negative coordinate (`Decode / OutOfGeometry`) and
    /// trigger events (`Decode / UnsupportedEventClass`) are disjoint records: each event stands under one cause at most.
    /// Same-stream timestamp descents are `Decode / TimestampRegression`, with events unknown and still
    /// delivered. An explicit source-matched TIMESTAMP_RESET starts a new comparison interval.
    /// Without a data table, the file's end is an `Io / Unknown` loss of unknown events: such a file may be cut on a
    /// packet boundary, which leaves no trace. A table the header declares past the end of the file (a cut file) is
    /// the anomaly `file_data_table_missing`, with the same end; the bytes after the last whole packet are an
    /// `Io / TruncatedStream` loss whose first offset is where they start.
    pub fn ledger(&self) -> LossLedger {
        let c = &self.counters;
        let mut l = LossLedger::for_acquisition(self.acq);
        let count = |n: u64, unknown: u64| if unknown > 0 { Count::at_least(Unit::Events, n) } else { Count::exact(Unit::Events, n) };
        if c.bad_packets + c.untimed_packets > 0 {
            let (mut lost, mut unknown) = (c.lost_events, c.bad_packets_unknown_count + c.untimed_unknown_count);
            tally(&mut lost, &mut unknown, Some(c.untimed_elements));
            let ev = count(lost, unknown);
            l.record_disjoint(Stage::Decode, Cause::CorruptPacket, c.bad_packets + c.untimed_packets, 0, ev, None);
        }
        if c.dropped_negative_coord > 0 {
            l.record_disjoint(Stage::Decode, Cause::OutOfGeometry, 0, 0, Count::exact(Unit::Events, c.dropped_negative_coord), None);
        }
        if c.trigger_packets > 0 {
            l.record_disjoint(Stage::Decode, Cause::UnsupportedEventClass, c.trigger_packets, 0, count(c.trigger_events, c.trigger_unknown_count), None);
        }
        if c.truncated_bytes > 0 {
            let events = self.cut_events_max.and_then(|hi| Count::between(Unit::Events, 0, hi)).unwrap_or(Count::at_least(Unit::Events, 0));
            l.record(Stage::Io, Cause::TruncatedStream, 0, c.truncated_bytes, events, c.truncated_at);
        }
        if self.data_table_position < 0 || c.missing_table_at.is_some() {
            let end = LossRecord { stage: Stage::Io, cause: Cause::Unknown, frames: 0, packets: 0, words: 0, bytes: 0, events: Count::at_least(Unit::Events, 0), first_offset: None };
            l.witness(end, Spans::default());
        }
        if c.time_regressions > 0 {
            l.record(Stage::Decode, Cause::TimestampRegression, 0, 0, Count::at_least(Unit::Events, 0), None);
        }
        l.anomaly(Stage::Decode, "out_of_geometry_delivered", c.out_of_geometry);
        l.anomaly(Stage::Decode, "polarity_not_binary", c.polarity_not_binary);
        l.anomaly(Stage::Decode, "element_count_mismatch", c.element_count_mismatch);
        l.anomaly(Stage::Decode, "negative_element_count", c.negative_element_count);
        l.anomaly(Stage::Decode, "lz4_zero_offset_matches", c.lz4_zero_offsets);
        l.anomaly(Stage::Io, "file_data_table_missing", c.missing_table_at.is_some() as u64);
        if let Some(at) = c.truncated_at {
            l.site(Stage::Io, "truncated_bytes", (at, at + c.truncated_bytes), None);
        }
        let causes = [Some((Stage::Decode, Cause::CorruptPacket)), Some((Stage::Decode, Cause::OutOfGeometry)), Some((Stage::Decode, Cause::UnsupportedEventClass)), Some((Stage::Decode, Cause::TimestampRegression)), None, None, None];
        for (i, f) in c.first.iter().enumerate() {
            if let Some((lo, hi, ev)) = *f {
                l.site(Stage::Decode, FIRST_NAMES[i], (lo, hi), (i != 2).then_some((ev, ev)));
                if let Some((s, cause)) = causes[i] {
                    l.place(s, cause, lo);
                }
            }
        }
        l
    }
}

/// The end of the read that fetches `p`: `p`'s end, taken on over the `later` packets (table order) that `read`
/// selects while each starts at most [`READ_GAP`] bytes past the one before it and all end within [`WINDOW`] bytes of
/// `p`'s start. Looks [`LOOKAHEAD`] entries ahead at most; an entry out of file order ends it.
fn reach<'a>(p: &PacketRef, later: impl IntoIterator<Item = &'a PacketRef>, read: impl Fn(&PacketRef) -> bool) -> u64 {
    let mut end = p.offset.saturating_add(p.size as u64);
    let last = p.offset.saturating_add(WINDOW);
    for q in later.into_iter().take(LOOKAHEAD) {
        let q_end = q.offset.saturating_add(q.size as u64);
        if q.offset < end || q_end > last {
            break;
        }
        if read(q) {
            if q.offset - end > READ_GAP {
                break;
            }
            end = q_end;
        }
    }
    end
}

/// Reads `buf.len()` bytes at `off` of `r`, whose position `pos` tracks (unknown after a failure), seeking only when
/// `r` is elsewhere.
fn read_at<R: Read + Seek>(r: &mut R, pos: &mut Option<u64>, off: u64, buf: &mut [u8]) -> io::Result<()> {
    if *pos != Some(off) {
        *pos = None;
        r.seek(SeekFrom::Start(off))?;
    }
    *pos = None;
    r.read_exact(buf)?;
    *pos = Some(off + buf.len() as u64);
    Ok(())
}

/// The events of one decompressed `EVTS` packet: (index of element 0 in `body`, element count), verified to fit.
/// Existing trigger-count extent check, retained for counter compatibility. Reset witnesses use the actual
/// vector-of-tables wire layout in `timestamp_reset`, independently of this count-only check.
const TRIGGER_SIZE: usize = 16;

fn packet_events_max(compression: Compression, size: u64, head: &[u8]) -> Option<u64> {
    let le = |b: &[u8]| b.iter().rev().fold(0u64, |v, &x| v << 8 | x as u64);
    let bytes = match compression {
        Compression::None => size,
        Compression::Lz4 | Compression::Lz4High => {
            if head.get(..4)? != [0x04, 0x22, 0x4D, 0x18] || head.get(4)? & 0x08 == 0 {
                return None;
            }
            le(head.get(6..14)?)
        }
        Compression::Zstd | Compression::ZstdHigh => {
            if head.get(..4)? != [0x28, 0xB5, 0x2F, 0xFD] {
                return None;
            }
            let d = *head.get(4)?;
            let single = (d >> 5 & 1) as usize;
            let at = 5 + (1 - single) + [0, 1, 2, 4][(d & 3) as usize];
            let n = [single, 2, 4, 8][(d >> 6) as usize];
            if n == 0 {
                return None;
            }
            le(head.get(at..at + n)?) + if n == 2 { 256 } else { 0 }
        }
    };
    Some(bytes / 16)
}

/// The element count of one decompressed packet of type `ident` (its root table's vector of `size`-byte structs,
/// field 0), verified to fit the packet.
fn elements(body: &[u8], ident: &[u8; 4], size: usize) -> Result<usize, String> {
    let fb = sized_root(body, ident)?;
    let Some((v, n)) = Table::root(fb)?.vector(0)? else { return Ok(0) };
    n.checked_mul(size).and_then(|b| v.checked_add(b)).filter(|&e| e <= fb.len()).ok_or("element vector outside packet")?;
    Ok(n)
}

/// dv-processing trigger.fbs: TriggerPacket.elements is a vector of Trigger tables; field 0 is timestamp,
/// field 1 is TriggerType (byte), whose TIMESTAMP_RESET value and default are 0.
fn timestamp_reset(body: &[u8]) -> Result<bool, String> {
    let fb = sized_root(body, b"TRIG")?;
    let packet = Table::root(fb)?;
    packet.checked_field(0, 4)?;
    let Some((v, n)) = packet.vector(0)? else { return Ok(false) };
    n.checked_mul(4).and_then(|b| v.checked_add(b)).filter(|&e| e <= fb.len()).ok_or("trigger vector outside packet")?;
    let mut reset = false;
    for i in 0..n {
        let at = v + 4 * i;
        let trigger = Table::at(fb, forward(at, u32_at(fb, at)?)?)?;
        trigger.checked_field(0, 8)?;
        let _timestamp = trigger.i64(0, 0)?;
        let kind = trigger.checked_field(1, 1)?.map_or(Ok(0), |at| rd::<1>(fb, at).map(|b| b[0]))?;
        reset |= kind == 0;
    }
    Ok(reset)
}

fn events_vector(body: &[u8]) -> Result<(usize, usize), String> {
    let fb = sized_root(body, b"EVTS")?;
    let t = Table::root(fb)?;
    let Some((v, n)) = t.vector(0)? else { return Ok((4, 0)) };
    n.checked_mul(16).and_then(|b| v.checked_add(b)).filter(|&e| e <= fb.len()).ok_or("event vector outside packet")?;
    Ok((4 + v, n))
}

#[cfg(test)]
mod tests {
    use super::Compression;
    use std::io::Write;

    /// Regression: a packet that decompresses past the limit is an error, not a truncated success.
    #[test]
    fn decompression_past_the_limit_is_an_error() {
        let data = vec![7u8; 100_000];
        let mut enc = lz4_flex::frame::FrameEncoder::new(Vec::new());
        enc.write_all(&data).unwrap();
        let lz4 = enc.finish().unwrap();
        let zst = zstd::stream::encode_all(&data[..], 3).unwrap();
        let mut out = Vec::new();
        for (c, raw) in [(Compression::Lz4, &lz4), (Compression::Zstd, &zst)] {
            assert!(c.expand(raw, &mut out, 1000).is_err(), "{c:?}: oversize accepted");
            assert!(c.expand(raw, &mut out, 100_000).is_ok(), "{c:?}: exact size refused");
            assert_eq!(out.len(), 100_000);
        }
    }

    /// The parallel pipeline's results, put in any order, come out in source order, each once and
    /// only once it is the next. Falsifies: "the parallel decode emits packets in source order".
    #[test]
    fn today_s1_reorder_releases_in_source_order() {
        let mut r = crate::parallel::Reorder::new();
        let mut out = Vec::new();
        for seq in [3usize, 1, 0, 2, 6, 4, 5, 9, 8, 7, 10] {
            r.put(seq, seq);
            while let Some(x) = r.pop() {
                out.push(x);
            }
        }
        assert_eq!((out, r.released()), ((0..11).collect::<Vec<_>>(), 11), "reorder released out of source order");
    }
}

#[cfg(test)]
mod persistent_tests;

#[cfg(test)]
mod temporal_tests;

#[cfg(test)]
mod worker_io_tests;
