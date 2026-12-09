//! Prophesee RAW files: a text header of `% key value` lines ending with `% end`, then the EVT payload.
//!
//! Header keys follow OpenEB (`hal_psee_plugins/src/boards/rawfile/psee_raw_file_header.cpp`, commit 9003b54):
//! `format` (e.g. `EVT3;height=720;width=1280`, `EVT21;height=320;width=320;endianness=legacy`) is the source of
//! truth; files from older software carry only `evt` (`2.0`, `2.1`, `3.0`) and `geometry` (`1280x720`), which the
//! reader also accepts. A format this crate cannot decode is refused with an error, never guessed.
//!
//! What a file can tell of its own losses ([`RawReader::ledger`]): the decoder's counts, each EVT 2.1 hole in sensor
//! time (a TIME_HIGH step past its 64 us unit) as a `Capture / SensorTimeHole` of unknown events placed in the sensor
//! time it skipped, in the ticks of its clock epoch, and its end. A file cut on a word boundary leaves no trace in its bytes, so the end of every file
//! read stands as an `Io / Unknown` loss of unknown events after its last TIME_HIGH: the reader never reports a file
//! complete, only sensor time before its last TIME_HIGH and away from every hole. The declared physical EOF is
//! accepted by [`LossLedger::is_clean_except_declared`], which does not assert acquisition completion.

pub mod dat;
#[cfg(unix)]
mod par;
mod locate;
pub mod index;
#[cfg(unix)]
pub mod ueidx4;
#[cfg(all(test, unix))]
mod worker_identity_tests;
#[cfg(test)]
mod arm_bench_tests;

use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use unievent_core::{Geometry, Sink};
use unievent_stream::{EventBatch, EventSlice, SoaSink};
use unievent_core::count::{Count, Unit};
use unievent_core::ids::ClockEpochId;
use unievent_evidence::{AcquisitionId, Cause, Declaration, DecodeCounters, LossLedger, LossRecord, Note, ReservedAcquisition, Scoped, Spans, Stage};
use unievent_evt::encode::{encode_evt21_into, encode_evt2_into, time_origin, EncodeError, Evt3Encoder};
use unievent_evt::{AnyDecoder, Decoder, EvtFormat, TimeBase, WordOrder};

#[derive(Debug)]
#[non_exhaustive]
pub enum RawError {
    Io(io::Error),
    NoFormat,
    UnsupportedFormat(String),
    BadHeader(String),
    Encode(EncodeError),
    Breaks(String),
}

impl std::fmt::Display for RawError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RawError::Io(e) => write!(f, "i/o: {e}"),
            RawError::NoFormat => write!(f, "header has neither a 'format' nor an 'evt' line, so the encoding is not in the file; name it: ue.open(path, format=\"evt21\", geometry=(width, height)) with format one of evt2, evt21, evt3 (geometry optional)"),
            RawError::UnsupportedFormat(s) => write!(f, "unsupported format '{s}'"),
            RawError::BadHeader(s) => write!(f, "bad header: {s}"),
            RawError::Encode(e) => write!(f, "encode: {e}"),
            RawError::Breaks(s) => write!(f, "loss boundaries unknown, decoding refused: {s}"),
        }
    }
}
impl std::error::Error for RawError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RawError::Io(e) => Some(e),
            RawError::Encode(e) => Some(e),
            _ => None,
        }
    }
}
impl From<io::Error> for RawError {
    fn from(e: io::Error) -> Self {
        RawError::Io(e)
    }
}

/// A parsed `format` value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FormatSpec {
    pub format: EvtFormat,
    pub geometry: Option<Geometry>,
    pub word_order: WordOrder,
}

impl FormatSpec {
    /// Parses `NAME;key=value;...`. Unknown names and unknown EVT 2.1 endianness values are errors.
    pub fn parse(s: &str) -> Result<Self, RawError> {
        let mut it = s.split(';');
        let name = it.next().unwrap_or("").trim();
        let format = match name {
            "EVT2" => EvtFormat::Evt2,
            "EVT21" => EvtFormat::Evt21,
            "EVT3" => EvtFormat::Evt3,
            _ => return Err(RawError::UnsupportedFormat(s.to_string())),
        };
        let (mut w, mut h, mut order) = (None, None, WordOrder::Native);
        for kv in it {
            match kv.trim().split_once('=') {
                Some(("width", v)) => w = Some(v.trim().parse::<u16>().map_err(|_| RawError::BadHeader(format!("width '{v}'")))?),
                Some(("height", v)) => h = Some(v.trim().parse::<u16>().map_err(|_| RawError::BadHeader(format!("height '{v}'")))?),
                Some(("endianness", "legacy")) if format == EvtFormat::Evt21 => order = WordOrder::Legacy,
                Some(("endianness", "little")) => order = WordOrder::Native,
                Some(("endianness", e)) => return Err(RawError::UnsupportedFormat(format!("{name} endianness '{e}'"))),
                _ => {}
            }
        }
        Ok(Self { format, geometry: w.zip(h).map(|(w, h)| Geometry::new(w, h)), word_order: order })
    }

    pub fn to_header_value(&self) -> String {
        let mut s = self.format.header_name().to_string();
        if let Some(g) = self.geometry {
            s += &format!(";height={};width={}", g.height, g.width);
        }
        if self.format == EvtFormat::Evt21 && self.word_order == WordOrder::Legacy {
            s += ";endianness=legacy";
        }
        s
    }
}

/// What a caller states about a RAW file whose header may not say it ([`RawHeader::format_spec_with`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Assume {
    pub format: Option<EvtFormat>,
    pub geometry: Option<Geometry>,
}

impl Assume {
    /// `evt2`, `evt21` or `evt3` name an encoding; `raw`, `evt` or nothing name none.
    pub fn named(format: Option<&str>, geometry: Option<(u16, u16)>) -> Self {
        let format = match format.map(str::to_ascii_lowercase).as_deref() {
            Some("evt2") => Some(EvtFormat::Evt2),
            Some("evt21") => Some(EvtFormat::Evt21),
            Some("evt3") => Some(EvtFormat::Evt3),
            _ => None,
        };
        Self { format, geometry: geometry.map(|(w, h)| Geometry::new(w, h)) }
    }

    pub fn is_empty(&self) -> bool {
        self.format.is_none() && self.geometry.is_none()
    }
}

/// Largest RAW header accepted (all `%` lines together; OpenEB's own headers are a few hundred bytes).
pub const MAX_HEADER_BYTES: u64 = 1 << 20;

/// The header lines in file order, without the `% ` prefix, split at the first space.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RawHeader {
    pub fields: Vec<(String, String)>,
    /// Bytes from the file start to the first payload byte.
    pub header_bytes: u64,
}

impl RawHeader {
    pub fn get(&self, key: &str) -> Option<&str> {
        self.fields.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    pub fn read<R: BufRead>(r: &mut R) -> io::Result<Self> {
        let mut h = RawHeader::default();
        while let Some(line) = header_line(r, MAX_HEADER_BYTES - h.header_bytes)? {
            h.header_bytes += line.len() as u64;
            let s = String::from_utf8_lossy(&line);
            let s = s.trim_end_matches(['\n', '\r']);
            let body = s.strip_prefix('%').unwrap_or(s).trim_start();
            if body.split_whitespace().next() == Some("end") {
                break;
            }
            let (k, v) = body.split_once(' ').unwrap_or((body, ""));
            h.fields.push((k.to_string(), v.trim().to_string()));
        }
        Ok(h)
    }

    /// The stream format: the `format` line, or the legacy `evt` + `geometry` lines.
    pub fn format_spec(&self) -> Result<FormatSpec, RawError> {
        if let Some(f) = self.get("format") {
            let mut spec = FormatSpec::parse(f)?;
            if spec.geometry.is_none() {
                spec.geometry = self.geometry().or(self.system_id_spec().map(|s| s.1));
            }
            if let Some(e) = self.get("endianness") {
                if spec.format == EvtFormat::Evt21 && e == "legacy" {
                    spec.word_order = WordOrder::Legacy;
                }
            }
            return Ok(spec);
        }
        // Older software: no `format` line. OpenEB infers format and geometry from `system_ID` (Prophesee
        // integrator only), with the legacy `evt` line taking precedence for the format.
        let sys = self.system_id_spec();
        let format = match self.get("evt") {
            Some("2.0") => EvtFormat::Evt2,
            Some("2.1") => EvtFormat::Evt21,
            Some("3.0") => EvtFormat::Evt3,
            Some(v) => return Err(RawError::UnsupportedFormat(format!("evt {v}"))),
            None => sys.map(|s| s.0).ok_or(RawError::NoFormat)?,
        };
        let word_order = if self.get("endianness") == Some("legacy") { WordOrder::Legacy } else { WordOrder::Native };
        Ok(FormatSpec { format, geometry: self.geometry().or(sys.map(|s| s.1)), word_order })
    }

    /// [`Self::format_spec`] with what the caller states: a header without a format takes the caller's, a header
    /// without a geometry takes the caller's, and a statement that contradicts the header is refused.
    pub fn format_spec_with(&self, caller: &Assume) -> Result<FormatSpec, RawError> {
        let mut spec = match (self.format_spec(), caller.format) {
            (Err(RawError::NoFormat), Some(format)) => FormatSpec { format, geometry: None, word_order: WordOrder::Native },
            (Ok(spec), Some(f)) if spec.format != f => return Err(RawError::BadHeader(format!("format {} was named, but the header declares {}", f.header_name(), spec.format.header_name()))),
            (spec, _) => spec?,
        };
        match (spec.geometry, caller.geometry) {
            (Some(h), Some(g)) if h != g => return Err(RawError::BadHeader(format!("geometry {}x{} was named, but the header declares {}x{}", g.width, g.height, h.width, h.height))),
            (None, Some(g)) => spec.geometry = Some(g),
            _ => {}
        }
        Ok(spec)
    }

    /// The values a spec took from the caller and not from this header, as `event_vision_sdk.caller.*` fields, so a reader
    /// of the opened file can tell a stated value from a stored one.
    pub fn caller_fields(&self, caller: &Assume) -> Vec<(String, String)> {
        let stored = self.format_spec().ok();
        let mut out = Vec::new();
        if let (None, Some(f)) = (&stored, caller.format) {
            out.push(("event_vision_sdk.caller.format".into(), f.header_name().into()));
        }
        if let (None, Some(g)) = (stored.and_then(|s| s.geometry), caller.geometry) {
            out.push(("event_vision_sdk.caller.geometry".into(), format!("{}x{}", g.width, g.height)));
        }
        out
    }

    /// OpenEB's `system_ID` table (hal_psee_plugins `psee_raw_file_header.cpp` and `device_system_id.h`,
    /// commit 9003b54), used only for headers without a `format` line written by Prophesee software.
    fn system_id_spec(&self) -> Option<(EvtFormat, Geometry)> {
        let integrators = [self.get("integrator_name"), self.get("plugin_integrator_name"), self.get("camera_integrator_name")];
        if integrators.iter().any(|i| matches!(i, Some(n) if *n != "Prophesee")) {
            return None;
        }
        let id: u32 = self.get("system_ID")?.trim().parse().ok()?;
        let (vga, hd) = (Geometry::new(640, 480), Geometry::new(1280, 720));
        Some(match id {
            0x15 | 0x1C | 0x17 | 0x97 | 0x19 | 0x99 | 0x1D | 0x23 | 0x21 | 0xA1 | 0x22 | 0xA2 | 0x29 => (EvtFormat::Evt2, vga),
            0x1A | 0x1F | 0x27 => (EvtFormat::Evt2, hd),
            0x28 => (EvtFormat::Evt3, vga),
            0x1E | 0x2E | 0x30 | 0x31 | 0x32 => (EvtFormat::Evt3, hd),
            _ => return None,
        })
    }

    fn geometry(&self) -> Option<Geometry> {
        let g = self.get("geometry")?;
        let (w, h) = g.split_once('x')?;
        Some(Geometry::new(w.trim().parse().ok()?, h.trim().parse().ok()?))
    }

    pub fn write<W: Write>(&self, w: &mut W) -> io::Result<()> {
        for (k, v) in &self.fields {
            if format!("{k}{v}").chars().any(|c| c.is_control() && c != '\t') {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("RAW header field {k:?}: a control character would end the header")));
            }
            if v.is_empty() {
                writeln!(w, "% {k}")?;
            } else {
                writeln!(w, "% {k} {v}")?;
            }
        }
        writeln!(w, "% end")
    }
}

fn header_line<R: BufRead>(r: &mut R, left: u64) -> io::Result<Option<Vec<u8>>> {
    match r.fill_buf()? {
        [b'%', b' ', ..] => {}
        [b'%'] => {
            r.consume(1);
            match r.fill_buf()?.first() {
                None => return Ok(None),
                Some(&b) if b != b' ' => return Err(io::Error::new(io::ErrorKind::InvalidData, "RAW header: a '%' ends a read buffer and the byte after it is not a space; payload start unknown")),
                Some(_) => {}
            }
            let mut line = vec![b'%'];
            return rest_of_line(r, left, &mut line).map(|()| Some(line));
        }
        _ => return Ok(None),
    }
    let mut line = Vec::new();
    rest_of_line(r, left, &mut line).map(|()| Some(line))
}

fn rest_of_line<R: BufRead>(r: &mut R, left: u64, line: &mut Vec<u8>) -> io::Result<()> {
    let room = left.saturating_sub(line.len() as u64);
    let n = r.by_ref().take(room).read_until(b'\n', line)? as u64;
    if n == room && line.last() != Some(&b'\n') {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("RAW header longer than {MAX_HEADER_BYTES} bytes")));
    }
    Ok(())
}

/// Sensor time in a file's ledger is microseconds with counted wraps from the decoder's TIME_HIGH, without the time
/// shift, scoped by the decoder's clock epoch (its id, from 1), in the reader's acquisition: a clock reset starts a
/// new scope, so windows on either side of it never relate. This one scope for every epoch was the former rule.
#[deprecated(note = "a file's sensor time is scoped by the decoder's clock epoch, ClockEpochId(1) and on")]
pub const SENSOR: ClockEpochId = ClockEpochId(0);

/// Holes in sensor time a reader keeps with their own windows; each later one widens the last window to hold it.
pub const PLACED_HOLES: usize = 64;

/// Header key of a recording whose payload may hold loss boundaries: the boundaries are listed in the sidecar
/// [`breaks_path`] beside the file, which a reader must find ([`RawReader::open`] records a missing one as a loss).
pub const BREAKS_KEY: &str = "event_vision_sdk_breaks";

pub const INPUT_LOSS_KEY: &str = "input_loss_ledger";

/// A loss boundary in a RAW payload: the bytes before `offset` and from it on were not contiguous in the stream (a
/// capture dropped transfers or packets there), so a decoder restarts at `offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Break {
    pub offset: u64,
    pub bytes: Option<u64>,
    pub packets: Option<u64>,
    pub events: Option<u64>,
}

pub fn breaks_path(raw: &Path) -> PathBuf {
    let mut s = raw.as_os_str().to_owned();
    s.push(".breaks");
    s.into()
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sidecar {
    pub header_sha256: String,
    pub payload_bytes: u64,
    pub breaks: Vec<Break>,
    pub tail_uncertain: bool,
    pub stopping_tail: Vec<u8>,
}

pub fn stopping_tail_is_vendor_only(tail: &[u8]) -> bool {
    let mut words = tail.chunks_exact(2).map(|w| u16::from_le_bytes([w[0], w[1]]) >> 12);
    !tail.is_empty() && tail.len() % 2 == 0 && words.next() == Some(0xE) && words.all(|t| t == 0xF || t == 0x7)
}

pub const STOPPING_TAIL_MAX: u64 = 6;

pub fn header_sha256(header_bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(header_bytes).iter().map(|b| format!("{b:02x}")).collect()
}

pub fn write_breaks<W: Write>(w: &mut W, s: &Sidecar) -> io::Result<()> {
    let n = |v: Option<u64>| v.map_or("unknown".to_string(), |v| v.to_string());
    writeln!(w, "% event-vision-sdk breaks 2")?;
    writeln!(w, "% header_sha256 {}", s.header_sha256)?;
    writeln!(w, "% payload_bytes {}", s.payload_bytes)?;
    writeln!(w, "% tail {}", if s.tail_uncertain { "uncertain" } else { "complete" })?;
    if !s.stopping_tail.is_empty() {
        writeln!(w, "% stopping_tail {}", s.stopping_tail.iter().map(|b| format!("{b:02x}")).collect::<String>())?;
    }
    for b in &s.breaks {
        match b.events {
            Some(e) => writeln!(w, "offset={} bytes={} packets={} events={e}", b.offset, n(b.bytes), n(b.packets))?,
            None => writeln!(w, "offset={} bytes={} packets={}", b.offset, n(b.bytes), n(b.packets))?,
        }
    }
    writeln!(w, "% end")
}

pub fn read_breaks(text: &str) -> Result<Sidecar, RawError> {
    let bad = |what: &str| RawError::Breaks(format!("breaks sidecar: {what}"));
    let mut lines = text.lines();
    match lines.next() {
        Some("% event-vision-sdk breaks 2") => {}
        Some("% event-vision-sdk breaks 1") => return Err(bad("version 1 names no payload identity, so it cannot be bound to a recording")),
        _ => return Err(bad("no '% event-vision-sdk breaks 2' line")),
    }
    let mut field = |key: &str| lines.next().and_then(|l| l.strip_prefix("% ")).and_then(|l| l.strip_prefix(key)).and_then(|l| l.strip_prefix(' ')).map(str::to_string).ok_or_else(|| bad(&format!("no '% {key}' line")));
    let header_sha256 = field("header_sha256")?;
    let payload_bytes = field("payload_bytes")?.parse::<u64>().map_err(|_| bad("payload_bytes"))?;
    let tail_uncertain = match field("tail")?.as_str() {
        "complete" => false,
        "uncertain" => true,
        t => return Err(bad(&format!("tail {t:?}"))),
    };
    let mut out = Sidecar { header_sha256, payload_bytes, breaks: Vec::new(), tail_uncertain, stopping_tail: Vec::new() };
    for line in lines {
        if let Some(hex) = line.strip_prefix("% stopping_tail ") {
            let bytes: Option<Vec<u8>> = (0..hex.len()).step_by(2).map(|i| hex.get(i..i + 2).and_then(|h| u8::from_str_radix(h, 16).ok())).collect();
            out.stopping_tail = bytes.filter(|b| b.len() as u64 <= STOPPING_TAIL_MAX).ok_or_else(|| bad(&format!("stopping_tail {hex:?}")))?;
            continue;
        }
        if line == "% end" {
            return Ok(out);
        }
        let mut f = [None; 3];
        for (i, key) in ["offset", "bytes", "packets"].iter().enumerate() {
            let v = line.split(' ').find_map(|kv| kv.strip_prefix(key).and_then(|r| r.strip_prefix('='))).ok_or_else(|| bad(&format!("{key} missing in {line:?}")))?;
            f[i] = if v == "unknown" { None } else { Some(v.parse::<u64>().map_err(|_| bad(&format!("{key} in {line:?}")))?) };
        }
        let offset = f[0].ok_or_else(|| bad("unknown offset"))?;
        if out.breaks.last().is_some_and(|b| b.offset > offset) || offset > out.payload_bytes {
            return Err(bad("offsets out of order or past the payload"));
        }
        let events = match line.split(' ').find_map(|kv| kv.strip_prefix("events=")) {
            Some(v) => Some(v.parse::<u64>().map_err(|_| bad(&format!("events in {line:?}")))?),
            None => None,
        };
        out.breaks.push(Break { offset, bytes: f[1], packets: f[2], events });
    }
    Err(bad("no '% end' line: the sidecar was cut"))
}

pub fn sidecar_for(raw: &Path, header: &RawHeader) -> Result<Option<Sidecar>, RawError> {
    if header.get(BREAKS_KEY).is_none() {
        return Ok(None);
    }
    let mut f = File::open(raw)?;
    let mut head = vec![0u8; header.header_bytes as usize];
    f.read_exact(&mut head)?;
    let payload = f.metadata()?.len().saturating_sub(header.header_bytes);
    sidecar_bound(raw, &head, payload).map(Some)
}

pub fn sidecar_bound(raw: &Path, header_bytes: &[u8], payload_bytes: u64) -> Result<Sidecar, RawError> {
    let p = breaks_path(raw);
    let s = read_breaks(&std::fs::read_to_string(&p).map_err(|e| RawError::Breaks(format!("{}: {e}", p.display())))?)?;
    let want = header_sha256(header_bytes);
    if s.header_sha256 != want || s.payload_bytes != payload_bytes {
        return Err(RawError::Breaks(format!(
            "{} belongs to another recording: it names header sha256 {} and {} payload bytes, the file has {want} and {payload_bytes}",
            p.display(),
            s.header_sha256,
            s.payload_bytes
        )));
    }
    Ok(s)
}

/// The loss boundaries of the recording at `raw` whose header is `header`: none when the header declares no sidecar.
pub fn breaks_for(raw: &Path, header: &RawHeader) -> Result<Vec<Break>, RawError> {
    Ok(sidecar_for(raw, header)?.map(|s| s.breaks).unwrap_or_default())
}

/// Streaming reader. Decodes in fixed-size chunks (default 256 KiB) through any [`Sink`]. The EVT 2.1 holes in sensor
/// time are taken from the decoder after each chunk that found one ([`Evt21Decoder::take_holes`](unievent_evt::Evt21Decoder::take_holes));
/// a caller that takes them from `decoder` itself removes them from the ledger.
pub struct RawReader<R: Read = File> {
    pub header: RawHeader,
    pub spec: FormatSpec,
    pub decoder: AnyDecoder,
    reader: BufReader<R>,
    chunk: Vec<u8>,
    chunk_size: usize,
    payload_read: u64,
    /// Payload bytes of an opened file (its size less the header), for the sink's one capacity hint.
    payload_len: Option<u64>,
    done: bool,
    acq: AcquisitionId,
    /// Clock epoch and sensor time `[start, end)` of each hole placed, at most [`PLACED_HOLES`].
    holes: Vec<(ClockEpochId, u64, u64)>,
    /// A hole the decoder could not place (after a clock reset with its hole buffer full).
    unplaced_hole: bool,
    /// The decoder's `time_high_jumps` when its holes were last taken.
    jumps_taken: u64,
    /// A second handle of an opened file, for the positioned reads of a parallel decode.
    #[cfg_attr(not(unix), allow(dead_code))]
    file: Option<File>,
    /// Participants of a parallel decode as set ([`RawReader::with_workers`]; 0: by the machine).
    #[cfg_attr(not(unix), allow(dead_code))]
    workers: usize,
    /// Range size of a parallel decode as set (0: by the rule).
    #[cfg_attr(not(unix), allow(dead_code))]
    range_bytes: usize,
    /// Ranges the last `decode_all` decoded at once.
    parallel: usize,
    time_base: TimeBase,
    breaks: Vec<Break>,
    next_break: usize,
    breaks_unread: Option<String>,
    tail_uncertain: bool,
    stopping_tail: Vec<u8>,
    last_bytes: [u8; 8],
    final_pending: usize,
    /// The counters of the decoders that ended at a break.
    prior: DecodeCounters,
    first_prefix: Option<Option<(u64, u64)>>,
    first_orphan: Option<bool>,
    recorded_end: Option<u64>,
    located: std::sync::OnceLock<locate::Located>,
    grid: locate::Grid,
    fused: Option<locate::Evt3Fused>,
    pre: std::sync::Mutex<Option<(u64, std::thread::JoinHandle<(u64, u64, Vec<locate::Site>)>)>>,
}

impl RawReader<File> {
    /// Opens a file with a stable source-generation identity ([`AcquisitionId::for_file`]).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, RawError> {
        Self::open_with(path, TimeBase::FirstTimeHigh)
    }
    pub fn open_with(path: impl AsRef<Path>, time_base: TimeBase) -> Result<Self, RawError> {
        Self::open_assuming(path, time_base, &Assume::default())
    }

    /// [`Self::open_with`] where the caller states the encoding or geometry the header lacks
    /// ([`RawHeader::format_spec_with`]).
    pub fn open_assuming(path: impl AsRef<Path>, time_base: TimeBase, caller: &Assume) -> Result<Self, RawError> {
        let path = path.as_ref();
        let f = File::open(path)?;
        let metadata = f.metadata()?;
        let acquisition = AcquisitionId::for_file(path, &metadata);
        let dup = f.try_clone().ok();
        let mut r = Self::new_assuming(f, time_base, caller)?;
        if let Some(s) = sidecar_for(path, &r.header)? {
            r = r.with_sidecar(s);
        }
        r.acq = acquisition;
        r.payload_len = Some(metadata.len().saturating_sub(r.header.header_bytes));
        r.file = dup;
        Ok(r)
    }
}

impl<R: Read> RawReader<R> {
    pub fn new(inner: R, time_base: TimeBase) -> Result<Self, RawError> {
        Self::new_assuming(inner, time_base, &Assume::default())
    }

    pub fn new_assuming(inner: R, time_base: TimeBase, caller: &Assume) -> Result<Self, RawError> {
        let mut reader = BufReader::with_capacity(1 << 16, inner);
        let header = RawHeader::read(&mut reader)?;
        let spec = header.format_spec_with(caller)?;
        let decoder = AnyDecoder::new(spec.format, spec.geometry, spec.word_order, time_base);
        let breaks_unread = header.get(BREAKS_KEY).map(|_| "the header declares a breaks sidecar and this reader was given no path to it".to_string());
        let grid = locate::Grid::new(spec.format == EvtFormat::Evt3);
        Ok(Self { header, spec, decoder, reader, chunk: Vec::new(), chunk_size: 1 << 18, payload_read: 0, payload_len: None, done: false, acq: AcquisitionId::mint(), holes: Vec::new(), unplaced_hole: false, jumps_taken: 0, file: None, workers: 0, range_bytes: 0, parallel: 0, time_base, breaks: Vec::new(), next_break: 0, breaks_unread, tail_uncertain: false, stopping_tail: Vec::new(), last_bytes: [0; 8], final_pending: 0, prior: DecodeCounters::default(), first_prefix: None, first_orphan: None, recorded_end: None, located: std::sync::OnceLock::new(), grid, fused: None, pre: std::sync::Mutex::new(None) })
    }

    /// The loss boundaries this reader restarts its decoder at (from the sidecar of an opened file).
    pub fn breaks(&self) -> &[Break] {
        &self.breaks
    }

    /// Why the declared breaks sidecar could not be read, if it could not.
    pub fn breaks_unread(&self) -> Option<&str> {
        self.breaks_unread.as_deref()
    }

    pub fn with_breaks(mut self, breaks: Vec<Break>) -> Self {
        (self.breaks, self.next_break, self.breaks_unread) = (breaks, 0, None);
        self
    }

    pub fn with_sidecar(mut self, s: Sidecar) -> Self {
        self.tail_uncertain = s.tail_uncertain;
        self.stopping_tail = s.stopping_tail;
        self.recorded_end = Some(s.payload_bytes);
        self.with_breaks(s.breaks)
    }

    /// The counters of every decoder lifetime so far (one more after each break).
    pub fn counters(&self) -> DecodeCounters {
        let mut c = self.prior;
        c.add(self.decoder.counters());
        c
    }

    #[cold]
    fn locate(&self) -> locate::Located {
        let mut out = locate::Located::default();
        let Some(file) = self.file.as_ref() else { return out };
        let (header, len) = (self.header.header_bytes, self.payload_read);
        if self.spec.format == EvtFormat::Evt2 {
            out.skips = locate::forward_skips(file, header, len, &mut out.sites);
            if self.counters().cd_time_regressions > 0 {
                out.cd_backstep = Some(locate::cd_backstep_max(file, header, len));
            }
        }
        let pre = self.pre.lock().unwrap_or_else(|e| e.into_inner()).take().filter(|(l, _)| *l == len && self.breaks.is_empty()).and_then(|(_, h)| h.join().ok());
        if let (EvtFormat::Evt3, Some((r, g, sites))) = (self.spec.format, pre) {
            out.sites.extend(sites);
            (out.time_low_repeats, out.short_gap_losses) = (r, g);
        } else if self.spec.format == EvtFormat::Evt3 {
            let fused = self.fused.as_ref().filter(|_| self.breaks.is_empty()).and_then(|f| f.result(len, &mut out.sites));
            (out.time_low_repeats, out.short_gap_losses) = fused.unwrap_or_else(|| {
                let breaks: Vec<u64> = self.breaks.iter().map(|b| b.offset).collect();
                locate::evt3_scan(file, header, len, &breaks, &mut out.sites)
            });
        }
        let mut base = [0u64; locate::KEYS.len()];
        base[0] = self.first_prefix.unwrap_or_else(|| self.decoder.prefix()).map_or(0, |p| p.0);
        let (format, geometry, order, time_base) = (self.spec.format, self.spec.geometry, self.spec.word_order, self.time_base);
        let plan = locate::Plan {
            file,
            header,
            len,
            format,
            order,
            breaks: self.breaks.iter().map(|b| b.offset).collect(),
            total: self.counters(),
            base,
            fresh: move || AnyDecoder::new(format, geometry, order, time_base),
        };
        let mut sites = Vec::new();
        if locate::locate_grid(&plan, &self.grid, &mut sites) {
            out.sites.extend(sites);
        } else {
            locate::locate(&plan, &mut out.sites);
        }
        out
    }

    #[doc(hidden)]
    pub fn loss_sites(&self, from_grid: bool) -> Option<Vec<(&'static str, (u64, u64), (u64, u64))>> {
        let file = self.file.as_ref()?;
        let mut base = [0u64; locate::KEYS.len()];
        base[0] = self.first_prefix.unwrap_or_else(|| self.decoder.prefix()).map_or(0, |p| p.0);
        let (format, geometry, order, time_base) = (self.spec.format, self.spec.geometry, self.spec.word_order, self.time_base);
        let plan = locate::Plan {
            file,
            header: self.header.header_bytes,
            len: self.payload_read,
            format,
            order,
            breaks: self.breaks.iter().map(|b| b.offset).collect(),
            total: self.counters(),
            base,
            fresh: move || AnyDecoder::new(format, geometry, order, time_base),
        };
        let mut sites = Vec::new();
        if from_grid {
            locate::locate_grid(&plan, &self.grid, &mut sites).then_some(sites)
        } else {
            locate::locate(&plan, &mut sites);
            Some(sites)
        }
    }

    fn feed<S: Sink>(&mut self, bytes: &[u8], from: u64, sink: &mut S) {
        let mut a = 0;
        while a < bytes.len() {
            let b = self.grid.cut(from + a as u64).map_or(bytes.len(), |c| ((c - from) as usize).min(bytes.len()));
            self.decoder.decode(&bytes[a..b], sink);
            if let AnyDecoder::Evt3(d) = &self.decoder {
                self.grid.mark(d, from + b as u64);
            }
            a = b;
        }
    }

    fn finish_decoder<S: Sink>(&mut self, sink: &mut S) {
        let before = match &self.decoder {
            AnyDecoder::Evt3(d) => Some((*d.counters(), d.delivered(), d.pending_bytes())),
            _ => None,
        };
        self.decoder.finish(sink);
        match (&self.decoder, before) {
            (AnyDecoder::Evt3(d), Some((c, e, pend))) => self.grid.end(self.payload_read, (&c, e, pend), d),
            _ => self.grid.off(),
        }
    }

    #[cold]
    fn restart_at_break<S: Sink>(&mut self, sink: &mut S) {
        self.grid.off();
        self.decoder.finish(sink);
        self.take_holes();
        self.prior.add(self.decoder.counters());
        if self.first_prefix.is_none() {
            self.first_prefix = Some(self.decoder.prefix());
            self.first_orphan = Some(self.decoder.prefix_orphaned());
        }
        let epochs = self.decoder.epochs().clone();
        self.decoder = AnyDecoder::new(self.spec.format, self.spec.geometry, self.spec.word_order, self.time_base).with_epochs(epochs);
        self.jumps_taken = 0;
    }

    /// The recording's durable identity ([`AcquisitionId`] below 2^63), overriding the file source-generation
    /// fingerprint from [`Self::open`] or the process-local id from [`Self::new`]. A minted id is refused
    /// ([`ReservedAcquisition`] names the range).
    pub fn with_acquisition(mut self, acq: AcquisitionId) -> Result<Self, ReservedAcquisition> {
        self.acq = acq.checked_durable()?;
        Ok(self)
    }

    pub fn with_chunk_size(mut self, bytes: usize) -> Self {
        self.chunk_size = bytes.max(1);
        self.chunk.clear();
        self
    }

    /// Participants of a whole-file decode of an opened EVT 2.0 file ([`RawReader::decode_all`] into a sink that lends
    /// rows and coalesces flushes): with 0, the default, the CPUs this process may run on (at most 16), and a payload
    /// under 8 MiB stays on the calling thread; 1 keeps every payload there; n > 1 takes n threads, the calling one
    /// among them, at any size. The events, marks, counters and ledger are the same for every count.
    pub fn with_workers(mut self, n: usize) -> Self {
        self.workers = n;
        self
    }

    /// The size of the ranges a parallel decode cuts (0, the default: by its rule), for tests that put a seam on
    /// every word.
    #[doc(hidden)]
    pub fn with_range_bytes(mut self, bytes: usize) -> Self {
        self.range_bytes = bytes;
        self
    }

    /// Ranges the last [`RawReader::decode_all`] decoded on several threads at once (0: it decoded serially).
    pub fn parallel_ranges(&self) -> usize {
        self.parallel
    }

    pub fn geometry(&self) -> Geometry {
        self.spec.geometry.unwrap_or(Geometry::MAX_EVT)
    }

    /// Decodes the next chunk into `sink`. Returns false at end of file (after `finish`).
    pub fn next_chunk<S: Sink>(&mut self, sink: &mut S) -> Result<bool, RawError> {
        if self.done {
            return Ok(false);
        }
        if let Some(why) = &self.breaks_unread {
            return Err(RawError::Breaks(why.clone()));
        }
        if self.chunk.len() != self.chunk_size { self.chunk.resize(self.chunk_size, 0); }
        while self.breaks.get(self.next_break).is_some_and(|b| b.offset <= self.payload_read) {
            if self.breaks[self.next_break].offset == self.payload_read && self.payload_read > 0 {
                self.restart_at_break(sink);
            }
            self.next_break += 1;
        }
        let want = self.breaks.get(self.next_break).map_or(self.chunk_size, |b| (b.offset - self.payload_read).min(self.chunk_size as u64) as usize);
        let n = self.reader.read(&mut self.chunk[..want])?;
        if n == 0 {
            self.final_pending = self.decoder.pending_bytes();
            self.finish_decoder(sink);
            self.take_holes();
            self.done = true;
            return Ok(false);
        }
        self.payload_read += n as u64;
        let k = n.min(8);
        self.last_bytes.copy_within(k.., 0);
        self.last_bytes[8 - k..].copy_from_slice(&self.chunk[n - k..n]);
        let chunk = std::mem::take(&mut self.chunk);
        let from = self.payload_read - n as u64;
        self.feed(&chunk[..n], from, sink);
        if from == 0 && self.spec.format == EvtFormat::Evt3 && self.file.is_some() && self.breaks.is_empty() && self.pre.get_mut().unwrap_or_else(|e| e.into_inner()).is_none() {
            self.fused = Some(locate::Evt3Fused::new());
        }
        if let Some(f) = self.fused.as_mut() {
            f.feed(&chunk[..n], from);
        }
        self.chunk = chunk;
        if self.decoder.counters().time_high_jumps != self.jumps_taken {
            self.take_holes();
        }
        Ok(true)
    }

    #[cold]
    #[inline(never)]
    fn take_holes(&mut self) {
        self.jumps_taken = self.decoder.counters().time_high_jumps;
        let AnyDecoder::Evt21(d) = &mut self.decoder else { return };
        for (within, _) in d.take_holes().iter_epochs() {
            match within {
                Some((a, b, e)) if self.holes.len() < PLACED_HOLES => self.holes.push((e, a, b)),
                // widen the last window, within its own epoch only
                Some((a, b, e)) if self.holes.last().is_some_and(|l| l.0 == e) => {
                    let last = self.holes.last_mut().expect("checked above");
                    *last = (e, last.1.min(a), last.2.max(b));
                }
                _ => self.unplaced_hole = true,
            }
        }
    }

    /// Decodes the rest of the file into `sink`. An opened file read from its start gives the sink one capacity hint
    /// first ([`Sink::reserve_events`]): EVT 2.0 one event per word at most, EVT 2.1 and 3.0 one per word, about what
    /// camera recordings hold (a denser stream grows the sink as it goes). An opened EVT 2.0 file into a sink that
    /// lends rows and coalesces flushes decodes on several threads ([`RawReader::with_workers`]), with the same output.
    pub fn decode_all<S: Sink>(&mut self, sink: &mut S) -> Result<(), RawError> {
        if let Some(why) = &self.breaks_unread {
            return Err(RawError::Breaks(why.clone()));
        }
        if let (Some(n), 0) = (self.payload_len, self.payload_read) {
            let words = n / self.spec.format.word_bytes() as u64;
            let words = usize::try_from(words).unwrap_or(usize::MAX);
            if matches!(self.spec.format, EvtFormat::Evt2) {
                sink.reserve_bound(words);
            } else {
                sink.reserve_events(words);
            }
        }
        #[cfg(unix)]
        self.prescan();
        #[cfg(unix)]
        if self.breaks.is_empty() && self.stopping_tail.is_empty() {
            self.decode_parallel(sink)?;
            self.decode_records_parallel(sink)?;
            self.decode_evt3_parallel(sink)?;
            self.decode_evt3_records_parallel(sink)?;
        }
        while self.next_chunk(sink)? {}
        Ok(())
    }

    #[cfg(unix)]
    fn prescan(&mut self) {
        let Some(len) = self.payload_len else { return };
        if self.spec.format != EvtFormat::Evt3 || self.payload_read != 0 || !self.breaks.is_empty() || !self.stopping_tail.is_empty() || par::participants(self.workers) < 2 || len < par::SERIAL_BELOW {
            return;
        }
        let Some(f) = self.file.as_ref().and_then(|f| f.try_clone().ok()) else { return };
        let header = self.header.header_bytes;
        let h = std::thread::spawn(move || {
            let mut sites = Vec::new();
            let (r, g) = locate::evt3_scan(&f, header, len, &[], &mut sites);
            (r, g, sites)
        });
        *self.pre.get_mut().unwrap_or_else(|e| e.into_inner()) = Some((len, h));
    }

    /// Everything into an [`EventBatch`], with the ledger.
    pub fn read_all(&mut self) -> Result<(EventBatch, LossLedger), RawError> {
        let mut batch = EventBatch::new(self.geometry());
        self.decode_all(&mut SoaSink::new(&mut batch))?;
        Ok((batch, self.ledger()))
    }

    /// Everything into the caller's batch, with the ledger: the batch is reset ([`EventBatch::reset`]) and keeps its
    /// capacity, so a batch reused across files maps no fresh memory once it is large enough.
    pub fn read_into(&mut self, out: &mut EventBatch) -> Result<LossLedger, RawError> {
        out.reset(self.geometry());
        self.decode_all(&mut SoaSink::new(out))?;
        Ok(self.ledger())
    }

    pub fn payload_bytes_read(&self) -> u64 {
        self.payload_read
    }

    pub fn event_bound(&self) -> Option<usize> {
        match (self.spec.format, self.payload_len, self.payload_read) {
            (EvtFormat::Evt3, Some(n), 0) => usize::try_from(n / 2).ok()?.checked_mul(12),
            _ => None,
        }
    }

    /// What the file tells of its losses so far, in this reader's acquisition: the decoder's losses and anomalies
    /// (stage Decode, a partial last word included); each hole in sensor time as `Capture / SensorTimeHole`, events
    /// unknown, placed in the sensor time it skipped in the ticks of its clock epoch (unplaced when the decoder could not
    /// place it), with the anomalies
    /// `sensor_time_jumps` and `sensor_time_jump_us`; and, once the whole file is read, its end as `Io / Unknown`,
    /// events unknown, after the last TIME_HIGH in the last epoch (unplaced without one, or for EVT 2.0 and 3.0): a cut on a word
    /// boundary is not detectable from the bytes, so a file is complete only when its sidecar records its payload size (a note). A file need not repeat TIME_HIGH,
    /// so a hole may hold no event: its count is unknown, never 0.
    pub fn ledger(&self) -> LossLedger {
        let mut l = LossLedger::for_acquisition(self.acq);
        let mut counters = self.counters();
        let n = self.stopping_tail.len();
        let empty_tail = self.done && n > 0 && self.final_pending == n && self.last_bytes[8 - n..] == self.stopping_tail[..] && stopping_tail_is_vendor_only(&self.stopping_tail) && counters.truncated_bytes >= n as u64;
        if empty_tail {
            counters.truncated_bytes -= n as u64;
            let r = LossRecord { stage: Stage::Capture, cause: Cause::VerifiedEmptyTail, frames: 0, packets: 0, words: 0, bytes: n as u64, events: Count::exact(Unit::Events, 0), first_offset: None };
            let id = l.witness(r, Spans::default());
            l.declare(id, Declaration::StoppingBytes { max_bytes: STOPPING_TAIL_MAX });
        }
        if let Some((words, events)) = self.first_prefix.unwrap_or_else(|| self.decoder.prefix()).filter(|p| p.0 > 0) {
            counters.words_before_base = counters.words_before_base.saturating_sub(words);
            counters.events_before_base = counters.events_before_base.saturating_sub(events);
            let events = if self.spec.format == EvtFormat::Evt3 { Count::at_least(Unit::Events, events) } else { Count::exact(Unit::Events, events) };
            if self.first_orphan.unwrap_or_else(|| self.decoder.prefix_orphaned()) {
                l.record_disjoint(Stage::Decode, Cause::BeforeTimeBase, words, 0, events, Some(0));
            } else {
                l.note(Note::BeforeFirstTimeBase { words, events });
            }
        }
        let c = &counters;
        c.losses(self.spec.format == EvtFormat::Evt3, |cause, words, bytes, events| {
            let offset = match &self.decoder {
                AnyDecoder::Evt21(d) if cause == Cause::ReservedWord => d.first_reserved_offset(),
                _ => None,
            };
            l.record_disjoint(Stage::Decode, cause, words, bytes, events, offset);
        });
        let subunit = self.done && self.spec.format == EvtFormat::Evt2 && c.time_high_discrepancies == 0 && c.cd_time_regressions > 0
            && self.located.get_or_init(|| self.locate()).cd_backstep.is_some_and(|b| b < locate::SUBUNIT_US);
        if subunit {
            l.anomaly(Stage::Decode, "cd_subunit_regressions", c.cd_time_regressions);
        } else if c.cd_time_regressions > 0 || c.time_high_discrepancies > 0 {
            l.record(Stage::Decode, Cause::TimestampRegression, 0, 0, Count::at_least(Unit::Events, 0), None);
        }
        l.anomaly(Stage::Decode, "time_high_discrepancies", c.time_high_discrepancies);
        l.anomaly(Stage::Decode, "x_beyond_width_delivered", c.x_beyond_width_events);
        l.anomaly(Stage::Decode, "time_loops", c.time_loops);
        let unknown = |stage, cause| LossRecord { stage, cause, frames: 0, packets: 0, words: 0, bytes: 0, events: Count::at_least(Unit::Events, 0), first_offset: None };
        let ticks = |scope, start, end| Spans { ticks: Some(Scoped { scope, start, end }), ..Spans::default() };
        for &(e, a, b) in &self.holes {
            l.witness(unknown(Stage::Capture, Cause::SensorTimeHole), ticks(e, a, b));
        }
        if self.unplaced_hole {
            l.witness(unknown(Stage::Capture, Cause::SensorTimeHole), Spans::default());
        }
        for b in self.breaks.iter().filter(|b| b.offset > 0 && b.offset <= self.payload_read) {
            let events = match (b.events, b.bytes) {
                (Some(e), Some(_)) => Count::exact(Unit::Events, e),
                (_, bytes) => bytes.map_or(Count::at_least(Unit::Events, 0), |n| self.spec.format.events_in_bytes(n)),
            };
            let r = LossRecord { packets: b.packets.unwrap_or(0), bytes: b.bytes.unwrap_or(0), events, first_offset: Some(b.offset), ..unknown(Stage::Transport, Cause::QueueOverflow) };
            l.witness(r, Spans::default());
        }
        if self.tail_uncertain && self.done {
            l.witness(LossRecord { first_offset: Some(self.payload_read), ..unknown(Stage::Capture, Cause::SourceError) }, Spans::default());
        }
        if self.header.get(INPUT_LOSS_KEY).is_some() {
            l.witness(unknown(Stage::Capture, Cause::Unknown), Spans::default());
        }
        l.anomaly(Stage::Capture, "sensor_time_jumps", c.time_high_jumps);
        if self.done {
            let located = self.located.get_or_init(|| self.locate());
            l.anomaly(Stage::Decode, "time_high_forward_skips", located.skips);
            l.anomaly(Stage::Decode, locate::TIME_LOW_REPEAT, located.time_low_repeats);
            l.anomaly(Stage::Decode, locate::SHORT_GAP_LOSS, located.short_gap_losses);
            for &(name, bytes, events) in &located.sites {
                l.site(Stage::Decode, name, bytes, Some(events));
                if let Some(cause) = locate::cause_of(name) {
                    l.place(Stage::Decode, cause, bytes.0);
                }
            }
        }
        l.anomaly(Stage::Capture, "sensor_time_jump_us", c.time_high_jump_us);
        if self.done && self.recorded_end == Some(self.payload_read) {
            l.note(Note::EndRecorded { payload_bytes: self.payload_read });
        } else if self.done {
            let last = match &self.decoder {
                AnyDecoder::Evt21(d) => d.last_time_high_us(),
                _ => None,
            };
            let eof = LossRecord { first_offset: Some(self.payload_read), ..unknown(Stage::Io, Cause::Unknown) };
            let id = l.witness_disjoint(eof, last.map_or(Spans::default(), |t| ticks(self.decoder.epochs().last(), t, u64::MAX)));
            l.declare(id, Declaration::RawEof { payload_bytes: self.payload_read });
        }
        l
    }
}

/// What [`write_raw`] keeps of its input (I8): every CD event of the slice with its time, not the bytes it was decoded
/// from, read back through the format its header declares.
pub const WRITER_PRESERVATION: unievent_contract::Preservation = unievent_contract::Preservation::EventExact;

/// Writes a RAW file: header (format and geometry lines plus `extra` fields) and the encoded events.
/// Rejects reserved header keys. Writes and syncs an exclusively created sibling, then atomically replaces
/// the destination; failure before replacement preserves the previous file. On Unix the parent directory is
/// synced after replacement. An error in that final sync means replacement occurred but durability is uncertain.
pub fn write_raw(path: impl AsRef<Path>, spec: &FormatSpec, events: &EventSlice, extra: &[(&str, &str)]) -> Result<u64, RawError> {
    let mut buffer = WRITE_BUFFER.take();
    let written = write_raw_with(path, spec, events, extra, &mut buffer);
    if buffer.capacity() <= WRITE_BUFFER_KEPT {
        WRITE_BUFFER.set(buffer);
    }
    written
}

pub const WRITE_BUFFER_KEPT: usize = 64 << 20;

std::thread_local! {
    static WRITE_BUFFER: core::cell::Cell<Vec<u8>> = const { core::cell::Cell::new(Vec::new()) };
}

pub fn write_raw_with(path: impl AsRef<Path>, spec: &FormatSpec, events: &EventSlice, extra: &[(&str, &str)], payload: &mut Vec<u8>) -> Result<u64, RawError> {
    for &(key, value) in extra {
        if matches!(key, "evt" | "format" | "geometry" | "endianness" | "end")
            || key.is_empty() || key.chars().any(char::is_whitespace)
            || key.contains('%') || value.chars().any(|c| c.is_control() && c != '\t')
        {
            return Err(RawError::BadHeader(format!("reserved or invalid extra header key/value: {key:?}")));
        }
    }
    let mut evt3 = match spec.format {
        EvtFormat::Evt3 => Some(Evt3Encoder::new(events).map_err(RawError::Encode)?),
        _ => None,
    };
    match spec.format {
        EvtFormat::Evt2 => encode_evt2_into(events, payload),
        EvtFormat::Evt21 => encode_evt21_into(events, spec.word_order, payload),
        EvtFormat::Evt3 => {
            payload.clear();
            payload.reserve(WRITE_PIECE + 64);
            Ok(())
        }
    }
    .map_err(RawError::Encode)?;
    let g = spec.geometry.unwrap_or(events.geometry);
    let mut h = RawHeader::default();
    for (k, v) in extra {
        h.fields.push((k.to_string(), v.to_string()));
    }
    h.fields.push(("evt".into(), spec.format.legacy_evt().into()));
    h.fields.push(("format".into(), FormatSpec { geometry: Some(g), ..spec.clone() }.to_header_value()));
    h.fields.push(("geometry".into(), format!("{}x{}", g.width, g.height)));
    if spec.format == EvtFormat::Evt21 {
        h.fields.push(("endianness".into(), if spec.word_order == WordOrder::Legacy { "legacy" } else { "little" }.into()));
    }
    let path = path.as_ref();
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut temporary = tempfile::Builder::new().prefix(".event-vision-sdk-raw-").tempfile_in(parent)?;
    let mut f = io::BufWriter::new(temporary.as_file_mut());
    h.write(&mut f)?;
    let lead = time_origin(spec.format, spec.word_order, events);
    f.write_all(lead)?;
    let mut written = lead.len() as u64;
    loop {
        let more = match evt3.as_mut() {
            Some(encoder) => {
                payload.clear();
                encoder.encode_into(payload, WRITE_PIECE)
            }
            None => false,
        };
        f.write_all(&payload)?;
        written += payload.len() as u64;
        if !more {
            break;
        }
        f.flush()?;
        start_writeback(f.get_ref());
    }
    f.flush()?;
    drop(f);
    temporary.as_file().sync_all()?;
    temporary.persist(path).map_err(|e| RawError::Io(e.error))?;
    #[cfg(unix)]
    File::open(parent)?.sync_all()?;
    Ok(written)
}

const WRITE_PIECE: usize = 2 << 20;

#[cfg(target_os = "linux")]
fn start_writeback(file: &File) {
    use std::os::fd::AsRawFd;
    unsafe { libc::sync_file_range(file.as_raw_fd(), 0, 0, libc::SYNC_FILE_RANGE_WRITE) };
}

#[cfg(not(target_os = "linux"))]
fn start_writeback(_: &File) {}
