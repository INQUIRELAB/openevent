//! The recorder: one writer assigns `ord`, frames records into chunks of at most 4 MiB of charge, syncs by its
//! durability level and acknowledges each sync in the file (see the archive format reference). Syncs run inline in this
//! slice. The public durability states describe only records the writer has accepted. A failed write, whole or
//! partial, poisons the recorder: the records of the chunk it was writing are gone, so it refuses every later record
//! and every durability or close claim past what a sync already covered.

use crate::json::{self, n, Witness};
use crate::mcap::{self, Body};
use crate::probe::{need, probe_rate, Probe, SourceRates, StorageDecl};
use crate::{base64, hex, Crc, ENVELOPE, PROFILE, PROFILE_VERSION};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::time::{Duration, Instant};
use unievent_contract::{AdmissionState, BackendContract, Packet, Preservation, Progress, Record};

/// Where a record stands; "committed" alone names none of these (I2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Durability {
    /// In the open chunk, in process memory: lost on a process crash.
    Written,
    /// `write(2)` of its chunk returned (flushed to the OS): lost on power loss.
    ChunkClosed,
    /// A `sync_data` issued after that write returned success (synced).
    Durable,
}

/// When the recorder syncs; every level syncs at close.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Close,
    /// A sync at most this often while bytes were written since the last one.
    Interval(Duration),
    /// A sync after every chunk write.
    Chunk,
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub chunk_raw_bytes: u64,
    pub chunk_age: Duration,
    pub level: Level,
    pub sync_stall: Duration,
    pub zstd_level: i32,
    pub storage: StorageDecl,
    /// Multiplier of the complete archive requirement, including framing, evidence and chunk overhead.
    /// Explicit storage declarations retain 1; source-aware defaults reserve 2. Must be positive.
    pub rate_margin: u64,
    /// The profile's resolved configuration and its hash, opaque here.
    pub config: String,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            chunk_raw_bytes: 4 << 20,
            chunk_age: Duration::from_secs(1),
            level: Level::Interval(Duration::from_millis(1000)),
            sync_stall: Duration::from_millis(5000),
            zstd_level: 3,
            storage: StorageDecl { frame_ceiling: 0, byte_ceiling: 0, ..StorageDecl::default() },
            rate_margin: 1,
            config: String::new(),
        }
    }
}

impl Settings {
    /// Source-aware defaults from source-owner guarantees for every frame at the acquisition boundary.
    /// `rates` must include control and refused frames and full wire bytes, not a typical scene's payload rate.
    /// No rate is guessed from `source.identity.sensor` or `Resources::max_rate`: the latter bounds admitted work
    /// and cannot bound refused frames. This explicit total pair is required regardless of the admitted rate.
    /// The fixed evidence reserve is 1 MiB/s; the 2x margin covers it along with the complete archive framing.
    /// Publish the same source declaration with [`Recorder::source`] before attaching the session recorder.
    pub fn for_source_rates(source: &BackendContract<'_>, rates: SourceRates) -> io::Result<Self> {
        if source.resources.max_packet < 84 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "source max_packet must include at least the 80-byte wire header and 4-byte CRC"));
        }
        let storage = StorageDecl { frame_ceiling: rates.frame_ceiling, byte_ceiling: rates.byte_ceiling, ..StorageDecl::default() };
        storage.validate()?;
        need(&storage, 9).checked_mul(2)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "source archive requirement with 2x margin overflows; declare bounded frame_ceiling and byte_ceiling"))?;
        Ok(Self { storage, rate_margin: 2, ..Self::default() })
    }

    fn validate_margin(&self) -> io::Result<()> {
        if self.rate_margin == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "storage rate_margin must be positive"));
        }
        Ok(())
    }
}

fn charged_elapsed(start: Instant) -> Duration {
    #[cfg(feature = "seam")]
    { crate::seam::elapsed(start) }
    #[cfg(not(feature = "seam"))]
    { start.elapsed() }
}

/// The file the recorder writes: a real file, or a test's fault-injecting layer.
pub trait Storage {
    /// Duration charged to a completed sync. Real storage uses the monotonic clock;
    /// virtual storage can model a stall without sleeping.
    fn sync_elapsed(&self, start: Instant) -> Duration { charged_elapsed(start) }
    /// Duration charged to a completed write; virtual storage can model an immediate write.
    fn write_elapsed(&self, start: Instant) -> Duration { charged_elapsed(start) }
    fn write_all(&mut self, b: &[u8]) -> io::Result<()>;
    fn sync_data(&mut self) -> io::Result<()>;
    /// Creates an anonymous index spool on this storage's filesystem. Custom storage defaults to system temp.
    fn create_index_spool(&self) -> io::Result<File> { tempfile::tempfile() }
}

impl Storage for File {
    fn write_all(&mut self, b: &[u8]) -> io::Result<()> {
        Write::write_all(self, b)
    }
    fn sync_data(&mut self) -> io::Result<()> {
        File::sync_data(self)
    }
    fn create_index_spool(&self) -> io::Result<File> {
        let path = file_path(self)?;
        let parent = path.parent().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "archive has no parent directory"))?;
        tempfile::tempfile_in(parent)
    }
}

fn file_path(file: &File) -> io::Result<std::path::PathBuf> {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        std::fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd()))
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::{fd::AsRawFd, unix::ffi::OsStringExt};
        let mut buf = vec![0u8; libc::PATH_MAX as usize];
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETPATH, buf.as_mut_ptr()) } == -1 { return Err(io::Error::last_os_error()); }
        buf.truncate(buf.iter().position(|&b| b == 0).unwrap_or(buf.len()));
        Ok(std::ffi::OsString::from_vec(buf).into())
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Storage::FileSystem::GetFinalPathNameByHandleW;
        final_path(|flags, buf| match unsafe { GetFinalPathNameByHandleW(file.as_raw_handle(), buf.as_mut_ptr(), buf.len() as u32, flags) } {
            0 => Err(io::Error::last_os_error()),
            n => Ok(n as usize),
        })
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    { let _ = file; Err(io::Error::new(io::ErrorKind::Unsupported, "use Recorder::open_file to locate archive index spools")) }
}

#[cfg(windows)]
fn final_path(query: impl Fn(u32, &mut [u16]) -> io::Result<usize>) -> io::Result<std::path::PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::Storage::FileSystem::{FILE_NAME_NORMALIZED, FILE_NAME_OPENED};
    let lookup = |flags| {
        let mut buf = vec![0u16; 512];
        loop {
            let n = query(flags, &mut buf)?;
            if n < buf.len() { buf.truncate(n); return Ok(std::ffi::OsString::from_wide(&buf).into()); }
            buf.resize(n, 0);
        }
    };
    lookup(FILE_NAME_NORMALIZED).or_else(|e| lookup(FILE_NAME_OPENED).map_err(|_| e))
}

impl Storage for Vec<u8> {
    fn write_all(&mut self, b: &[u8]) -> io::Result<()> {
        self.extend_from_slice(b);
        Ok(())
    }
    fn sync_data(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[derive(Debug)]
#[non_exhaustive]
pub enum OpenError {
    /// The declared rates need more than 0.9 of the measured rate (bytes per second).
    Envelope { need: u64, rate: u64 },
    Io(io::Error),
}

impl From<io::Error> for OpenError {
    fn from(e: io::Error) -> Self {
        OpenError::Io(e)
    }
}

/// A failed [`Recorder::try_open`] returns the exact caller-supplied storage with its original open error.
/// Validation, probe and envelope failures leave it unwritten. Initialization errors may leave a partial archive;
/// the caller decides whether to inspect, truncate or remove it. The recorder never unlinks caller-owned storage.
pub struct OpenFailure<S> {
    pub error: OpenError,
    pub storage: S,
}

impl<S> OpenFailure<S> {
    pub fn into_parts(self) -> (S, OpenError) { (self.storage, self.error) }
}
impl<S> std::fmt::Debug for OpenFailure<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenFailure").field("error", &self.error).finish_non_exhaustive()
    }
}
impl<S> std::fmt::Display for OpenFailure<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { self.error.fmt(f) }
}
impl<S> std::error::Error for OpenFailure<S> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> { Some(&self.error) }
}

/// Why recording stopped, as `closed.reason` carries it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloseReason {
    /// A requested stop.
    Stop,
    /// A source, session or recorder lane failed; distinct from a requested stop.
    Failed,
    SourceEnd,
    EvidenceOverflow,
}

/// The terminal state of the close machine: the final sync's outcome, never a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloseState {
    Done,
    DoneUnsynced(i32),
}

#[derive(Debug)]
#[non_exhaustive]
pub enum RecordError {
    Io(io::Error),
    /// The packet's (stream, boot) has no `event_vision_sdk.source` yet, or a different declaration digest.
    Unbound,
    /// The bytes are not one wire v1 packet; such a frame belongs on the refused lane.
    NotAPacket,
}

/// The recorder lost bytes to a failed write and refuses further work.
fn poisoned() -> io::Error {
    io::Error::other("recorder poisoned by a failed write")
}

/// A shed episode of one (stream, boot), as its `recorder_gap` carries it (see the archive format reference): the records and
/// bytes shed, the loss witnesses admission gave the shed packets, and admission's state after the last of them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gap {
    pub stream: u32,
    pub boot: u64,
    pub records: u64,
    pub bytes: u64,
    pub witnesses: Vec<Witness>,
    pub admission: AdmissionState,
}

impl From<io::Error> for RecordError {
    fn from(e: io::Error) -> Self {
        RecordError::Io(e)
    }
}

/// Per-file source identities. Rotate after this many boots/streams; indexes spill to disk independently.
pub const MAX_SOURCES: usize = 1024;

/// Temporary index records live on disk from creation until summary emission. Each read is at most 8 KiB.
struct IndexSpool {
    file: File,
    count: u32,
    bytes: u64,
}
impl IndexSpool {
    fn new(file: File) -> Self { Self { file, count: 0, bytes: 0 } }
    fn push(&mut self, record: &[u8]) -> io::Result<()> {
        let count = self.count.checked_add(1).ok_or_else(|| io::Error::other("index count exhausted; rotate archive"))?;
        Write::write_all(&mut self.file, record)?;
        self.count = count;
        self.bytes += record.len() as u64;
        Ok(())
    }
    #[cfg(test)]
    fn resident_bytes(&self) -> usize { std::mem::size_of::<Self>() }
}

const LANES: [&str; 8] = ["raw", "decoded", "trigger", "aux", "control", "control", "control", "control"];

#[derive(Default)]
struct Chunk {
    records: Vec<u8>,
    charge: u64,
    times: Option<(u64, u64)>,
    opened: Option<Instant>,
    index: BTreeMap<u16, Vec<(u64, u64)>>,
    last_ord: u64,
    seqs: BTreeMap<(u32, u64), u64>,
}

pub struct Recorder<S: Storage> {
    time: crate::session::Time,
    out: S,
    len: u64,
    data_crc: Crc,
    rid: [u8; 16],
    s: Settings,
    ord: u64,
    chunk: Chunk,
    schemas: BTreeMap<&'static str, u16>,
    channels: BTreeMap<String, u16>,
    summary_schemas: Vec<Vec<u8>>,
    summary_channels: Vec<Vec<u8>>,
    chunk_indexes: IndexSpool,
    metadata_indexes: IndexSpool,
    packet_channels: BTreeMap<(u32, u8), u16>,
    pub(crate) max_packet: usize,
    pub(crate) clock: (Instant, u64),
    messages: u64,
    per_channel: BTreeMap<u16, u64>,
    times: Option<(u64, u64)>,
    pub(crate) sources: BTreeMap<(u32, u64), (u64, String)>,
    seqs_in_file: BTreeMap<(u32, u64), u64>,
    in_file: u64,
    durable: u64,
    sync_index: u64,
    failed: bool,
    last_sync: Instant,
    synced_len: u64,
    sync_due: bool,
    last_ack: Option<(u64, u64)>,
    rate: u64,
    poisoned: bool,
}

impl Recorder<File> {
    /// Validates and probes beside `path` before creating a new archive. An existing destination is never opened
    /// for writing. Admission or initialization failure leaves no new archive. Index spools share its directory.
    pub fn open_file(path: impl AsRef<std::path::Path>, s: Settings, rid: [u8; 16], realtime_ns: u64, monotonic_ns: u64) -> Result<Self, OpenError> {
        let clock = (Instant::now(), monotonic_ns);
        let path = path.as_ref();
        s.storage.validate()?;
        s.validate_margin()?;
        if path.exists() { return Err(io::Error::new(io::ErrorKind::AlreadyExists, "archive destination already exists").into()); }
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| std::path::Path::new("."));
        let mut probe = crate::FileProbe::beside(path)?;
        let rate = probe_rate(&mut probe, s.storage.probe_bytes)?;
        Self::admit_margin(&s, rate)?;
        Self::admit(&s.storage, rate)?;
        let out = std::fs::OpenOptions::new().write(true).create_new(true).open(path)?;
        let result = Self::open_probed(out, s, rate, rid, realtime_ns, monotonic_ns, clock, Some(parent));
        match result {
            Ok(recorder) => Ok(recorder),
            Err(OpenFailure { error, storage }) => {
                // Close our file before unlinking it, including on platforms that reject unlinking open handles.
                drop(storage);
                std::fs::remove_file(path)?;
                Err(error)
            }
        }
    }
}

impl<S: Storage> Recorder<S> {
    /// Consuming compatibility entry point with the original [`OpenError`] return type.
    ///
    /// Ownership of `out` transfers immediately and it is dropped on any failure, including admission. Any file
    /// creation/truncation the caller already performed is the caller's responsibility and cannot be undone here.
    /// Prefer [`Recorder::open_file`] for SDK-owned file creation, or [`Self::try_open`] to recover generic storage.
    /// `realtime_ns` and `monotonic_ns` are one pair the session took at open.
    pub fn open(out: S, s: Settings, probe: &mut dyn Probe, rid: [u8; 16], realtime_ns: u64, monotonic_ns: u64) -> Result<Self, OpenError> {
        Self::try_open(out, s, probe, rid, realtime_ns, monotonic_ns).map_err(|failure| failure.error)
    }

    /// Opens caller-owned storage, returning it in [`OpenFailure`] on every failure.
    ///
    /// Validation and storage admission happen before the first archive write; initialization may write a partial
    /// header. A failure never removes or rolls back caller-owned storage. The retained storage remains inspectable
    /// even if an index-spool creation or a header write failed. The probe is a separate borrowed object.
    pub fn try_open(out: S, s: Settings, probe: &mut dyn Probe, rid: [u8; 16], realtime_ns: u64, monotonic_ns: u64) -> Result<Self, OpenFailure<S>> {
        let clock = (Instant::now(), monotonic_ns);
        let prepared = (|| -> Result<u64, OpenError> {
            s.storage.validate()?;
            s.validate_margin()?;
            Ok(probe_rate(probe, s.storage.probe_bytes)?)
        })();
        let rate = match prepared {
            Ok(rate) => rate,
            Err(error) => return Err(OpenFailure { error, storage: out }),
        };
        Self::open_probed(out, s, rate, rid, realtime_ns, monotonic_ns, clock, None)
    }

    fn open_probed(out: S, s: Settings, rate: u64, rid: [u8; 16], realtime_ns: u64, monotonic_ns: u64,
        clock: (Instant, u64), index_directory: Option<&std::path::Path>) -> Result<Self, OpenFailure<S>> {
        let prepared = (|| -> Result<(IndexSpool, IndexSpool), OpenError> {
            Self::admit(&s.storage, rate)?;
            Self::admit_margin(&s, rate)?;
            let spool = || match index_directory {
                Some(directory) => tempfile::tempfile_in(directory),
                None => out.create_index_spool(),
            };
            Ok((IndexSpool::new(spool()?), IndexSpool::new(spool()?)))
        })();
        let (chunk_indexes, metadata_indexes) = match prepared {
            Ok(indexes) => indexes,
            Err(error) => return Err(OpenFailure { error, storage: out }),
        };
        let time = crate::session::Time::capture();
        let last_sync = time.now();
        let mut r = Recorder {
            time,
            out,
            len: 0,
            data_crc: Crc::z(),
            rid,
            s,
            ord: 0,
            chunk: Chunk::default(),
            schemas: BTreeMap::new(),
            channels: BTreeMap::new(),
            summary_schemas: Vec::new(),
            summary_channels: Vec::new(),
            chunk_indexes,
            metadata_indexes,
            packet_channels: BTreeMap::new(),
            max_packet: 0,
            clock,
            messages: 0,
            per_channel: BTreeMap::new(),
            times: None,
            sources: BTreeMap::new(),
            seqs_in_file: BTreeMap::new(),
            in_file: 0,
            durable: 0,
            sync_index: 0,
            failed: false,
            last_sync,
            synced_len: 0,
            sync_due: false,
            last_ack: None,
            rate,
            poisoned: false,
        };
        if let Err(error) = r.initialize(realtime_ns, monotonic_ns) {
            return Err(OpenFailure { error, storage: r.out });
        }
        Ok(r)
    }

    fn initialize(&mut self, realtime_ns: u64, monotonic_ns: u64) -> Result<(), OpenError> {
        let rate = self.rate;
        let need = need(&self.s.storage, 9).saturating_mul(self.s.rate_margin);
        self.emit(&mcap::MAGIC)?;
        self.emit(&Body::default().str(PROFILE).str(concat!("event-vision-sdk-record ", env!("CARGO_PKG_VERSION"))).record(mcap::HEADER))?;
        let st = &self.s;
        let (level, interval) = match st.level {
            Level::Close => ("close", 0),
            Level::Interval(i) => ("interval", i.as_millis() as u64),
            Level::Chunk => ("chunk", 0),
        };
        let settings = json!({
            "mode": "message", "chunk_raw_bytes": n(st.chunk_raw_bytes), "chunk_age_ms": n(st.chunk_age.as_millis() as u64),
            "durability": level, "interval_ms": n(interval), "sync_stall_ms": n(st.sync_stall.as_millis() as u64),
            "zstd_level": st.zstd_level.to_string(), "codecs": "xdc1,zstd,raw",
        })
        .to_string();
        let d = st.storage;
        let mut storage = json!({
            "probe_bytes": n(d.probe_bytes), "rate": n(rate), "frame_ceiling": n(d.frame_ceiling), "byte_ceiling": n(d.byte_ceiling),
            "evidence_ceiling": n(d.evidence_ceiling), "ratio": d.ratio.to_string(), "need": n(need),
        });
        if st.rate_margin != 1 { storage["rate_margin"] = n(st.rate_margin); }
        let storage = storage.to_string();
        let config = st.config.clone();
        self.metadata(
            "event_vision_sdk.session",
            vec![
                ("profile", PROFILE_VERSION.into()),
                ("recording_id", hex(&self.rid)),
                ("library", concat!("event-vision-sdk-record ", env!("CARGO_PKG_VERSION")).into()),
                ("clock", "monotonic".into()),
                ("realtime_ns", realtime_ns.to_string()),
                ("monotonic_ns", monotonic_ns.to_string()),
                ("settings", settings),
                ("storage", storage),
                ("preservation", "ByteExact".into()),
                ("config", config),
            ],
        )?;
        Ok(())
    }

    fn admit(storage: &StorageDecl, rate: u64) -> Result<(), OpenError> {
        storage.validate()?;
        let need = need(storage, 9);
        if need as f64 > 0.9 * rate as f64 { return Err(OpenError::Envelope { need, rate }); }
        Ok(())
    }

    fn admit_margin(settings: &Settings, rate: u64) -> Result<(), OpenError> {
        settings.validate_margin()?;
        // The unchanged explicit-declaration admission below owns the legacy onefold check.
        if settings.rate_margin == 1 { return Ok(()); }
        let need = need(&settings.storage, 9).saturating_mul(settings.rate_margin);
        if need as f64 > 0.9 * rate as f64 { return Err(OpenError::Envelope { need, rate }); }
        Ok(())
    }

    /// The synced write rate measured at open, bytes per second.
    pub fn rate(&self) -> u64 {
        self.rate
    }

    /// The file layer, as written so far.
    pub fn storage(&self) -> &S {
        &self.out
    }

    /// What the archive keeps (I8): ByteExact.
    pub fn preservation(&self) -> Preservation {
        crate::PRESERVATION
    }

    /// Declares a (stream, boot) before its first record: `event_vision_sdk.source` with the declaration's walk. `now_ns`
    /// stamps an acknowledgment the chunk it closes may owe.
    pub fn source(&mut self, c: &BackendContract, now_ns: u64) -> io::Result<u64> {
        self.alive()?;
        let key = (c.identity.stream.0, c.identity.boot.0);
        if !self.sources.contains_key(&key) && self.sources.len() >= MAX_SOURCES {
            return Err(io::Error::other("source identity limit reached; rotate archive"));
        }
        self.max_packet = self.max_packet.max(c.resources.max_packet as usize);
        let mut walk = Vec::new();
        c.walk(&mut |b| walk.extend_from_slice(b));
        let digest = c.digest();
        let (stream, boot) = (c.identity.stream.0, c.identity.boot.0);
        let a = &c.acquisition;
        let declaration = json!({
            "sensor": c.identity.sensor, "format": a.format, "boundary": format!("{:?}", a.boundary),
            "preservation": format!("{:?}", a.preservation),
        })
        .to_string();
        let ord = self.metadata(
            "event_vision_sdk.source",
            vec![
                ("stream", stream.to_string()),
                ("boot", boot.to_string()),
                ("contract", format!("{digest:016x}")),
                ("walk", base64(&walk)),
                ("serial", c.identity.serial.unwrap_or("").to_string()),
                ("declaration", declaration),
            ],
        )?;
        self.sources.insert((stream, boot), (digest, a.format.to_string()));
        self.settle(now_ns)?;
        Ok(ord)
    }

    pub fn contracts(&mut self, stream: u32, boot: u64, report: Value, now_ns: u64) -> io::Result<u64> {
        self.alive()?;
        self.json("/event_vision_sdk/contracts", "event_vision_sdk.contracts.v1", "contracts", json!({ "stream": stream, "boot": boot, "report": report }), now_ns)
    }

    /// Records one admitted packet (its wire bytes as decoded) with its arrival stamp; returns its `ord`.
    pub fn packet(&mut self, wire: &[u8], arrival_ns: u64) -> Result<u64, RecordError> {
        self.alive()?;
        let p = Packet::decode(wire).map_err(|_| RecordError::NotAPacket)?;
        let key = (p.stream.0, p.boot.0);
        let Some((digest, format)) = self.sources.get(&key) else { return Err(RecordError::Unbound) };
        if *digest != p.contract {
            return Err(RecordError::Unbound);
        }
        let kind = wire[5];
        let header_len = u16::from_le_bytes([wire[6], wire[7]]) as usize;
        let payload = &wire[header_len..wire.len() - 4];
        let lvl = self.s.zstd_level;
        let (codec, body) = match kind {
            1 if format == "EVT21" => {
                let lead = unievent_codec::lead(p.source_bytes().map(|r| r.start), payload.len());
                (1, unievent_codec::encode2(payload, lead, false, lvl))
            }
            1 | 2 | 4 => (2, zstd::bulk::compress(payload, lvl)?),
            _ => (0, Vec::new()),
        };
        let (codec, body) = if codec != 0 && body.len() < payload.len() { (codec, &body[..]) } else { (0, payload) };
        let ord = self.next_record(wire.len() as u64 + 71)?;
        let mut m = Vec::with_capacity(ENVELOPE + header_len + body.len() + 4);
        m.extend_from_slice(&[1, codec, 0, 0, 0, 0, 0, 0]);
        m.extend_from_slice(&ord.to_le_bytes());
        m.extend_from_slice(&arrival_ns.to_le_bytes());
        let crc = Crc::c().update(&self.rid).update(&m[0..4]).update(&m[8..24]).update(&wire[..wire.len() - 4]).value();
        m[4..8].copy_from_slice(&crc.to_le_bytes());
        m.extend_from_slice(&wire[..header_len]);
        m.extend_from_slice(body);
        m.extend_from_slice(&wire[wire.len() - 4..]);
        let owns = !matches!(p.record, Record::Progress(Progress::Heartbeat)) || !p.evidence.is_empty() || !p.extensions.is_empty();
        if owns {
            self.chunk.seqs.insert(key, p.seq);
        }
        let lane = LANES.get(kind as usize - 1).copied().unwrap_or("control");
        let ch = self.stream_channel(p.stream.0, kind, lane, "")?;
        self.message_channel(ch, ord, arrival_ns, &m)?;
        self.settle(arrival_ns)?;
        Ok(ord)
    }

    /// Records a refused frame, as the transport delivered it, on the lane of the stream the transport is bound to.
    pub fn refused(&mut self, stream: u32, code: u16, frame: &[u8], arrival_ns: u64) -> io::Result<u64> {
        self.alive()?;
        let ord = self.next_record(frame.len() as u64 + 79)?;
        let mut m = Vec::with_capacity(crate::REFUSED_ENVELOPE + frame.len());
        m.extend_from_slice(&[1, 0]);
        m.extend_from_slice(&code.to_le_bytes());
        m.extend_from_slice(&[0; 4]);
        m.extend_from_slice(&ord.to_le_bytes());
        m.extend_from_slice(&arrival_ns.to_le_bytes());
        m.extend_from_slice(&stream.to_le_bytes());
        m.extend_from_slice(&[0; 4]);
        m.extend_from_slice(frame);
        let crc = Crc::z().update(&self.rid).update(&m[0..4]).update(&m[8..]).value();
        m[4..8].copy_from_slice(&crc.to_le_bytes());
        let ch = self.stream_channel(stream, 0, "refused", "event_vision_sdk.refused.v1")?;
        self.message_channel(ch, ord, arrival_ns, &m)?;
        self.settle(arrival_ns)?;
        Ok(ord)
    }

    /// A supervisor's observation that the source of (stream, boot) died after `last_admitted_seq`.
    pub fn termination(&mut self, stream: u32, boot: u64, last_admitted_seq: u64, observer: &str, now_ns: u64) -> io::Result<u64> {
        self.termination_marked(stream, boot, last_admitted_seq, observer, false, now_ns)
    }

    pub(crate) fn termination_between_boots(&mut self, stream: u32, boot: u64, after: u64, now_ns: u64) -> io::Result<u64> {
        self.termination_marked(stream, boot, after, "session", true, now_ns)
    }

    fn termination_marked(&mut self, stream: u32, boot: u64, last_admitted_seq: u64, observer: &str, between_boots: bool, now_ns: u64) -> io::Result<u64> {
        self.alive()?;
        let mut members = json!({ "stream": n(stream as u64), "boot": n(boot), "last_admitted_seq": n(last_admitted_seq), "observer": observer });
        if between_boots { members["between_boots"] = json!(true); }
        let ord = self.json("/event_vision_sdk/evidence", "event_vision_sdk.evidence.v1", "termination", members, now_ns)?;
        self.settle(now_ns)?;
        Ok(ord)
    }

    /// The `recorder_gap` of a shed episode, written just before the next record of its (stream, boot).
    pub fn gap(&mut self, g: &Gap, now_ns: u64) -> io::Result<u64> {
        self.alive()?;
        let witnesses: Vec<Value> = g.witnesses.iter().map(json::witness_json).collect();
        let members = json!({
            "stream": n(g.stream as u64), "boot": n(g.boot), "records": n(g.records), "bytes": n(g.bytes),
            "witnesses": witnesses, "admission": json::admission_json(&g.admission), "cause": "overflow",
        });
        let ord = self.json("/event_vision_sdk/evidence", "event_vision_sdk.evidence.v1", "recorder_gap", members, now_ns)?;
        self.settle(now_ns)?;
        Ok(ord)
    }

    pub(crate) fn session_gap(&mut self, stream: u32, boot: u64, first: u64, last: u64, by: &str, between_boots: bool, now_ns: u64) -> io::Result<u64> {
        self.alive()?;
        let mut members = json!({ "stream": n(stream as u64), "boot": n(boot), "first": n(first), "last": n(last), "by": by });
        if between_boots { members["between_boots"] = Value::Bool(true); }
        let ord = self.json("/event_vision_sdk/evidence", "event_vision_sdk.evidence.v1", "session_gap", members, now_ns)?;
        self.settle(now_ns)?;
        Ok(ord)
    }

    /// Whether a failed write poisoned the recorder: its chunk's records are gone and nothing after them is claimed.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    fn alive(&self) -> io::Result<()> {
        if self.poisoned { Err(poisoned()) } else { Ok(()) }
    }

    /// The state of record `ord`, or `None` for an ord not yet assigned, or, once poisoned, any ord no successful
    /// sync covered: its bytes may be lost, so no state is claimed.
    pub fn durability(&self, ord: u64) -> Option<Durability> {
        match ord {
            0 => None,
            o if o > self.ord => None,
            o if o <= self.durable => Some(Durability::Durable),
            _ if self.poisoned => None,
            o if o <= self.in_file => Some(Durability::ChunkClosed),
            _ => Some(Durability::Written),
        }
    }

    /// The last acknowledged sync, as health carries it: `(sync_index, ord_through)`.
    pub fn acknowledged(&self) -> Option<(u64, u64)> {
        self.last_ack
    }

    /// Runs what the timers owe: the chunk age bound and the interval sync. The session calls it between records.
    pub fn tick(&mut self, now_ns: u64) -> io::Result<()> {
        self.alive()?;
        if self.chunk.opened.is_some_and(|t| self.time.now().saturating_duration_since(t) >= self.s.chunk_age) {
            self.close_chunk()?;
        }
        if let Level::Interval(i) = self.s.level {
            self.sync_due |= self.len > self.synced_len && self.time.now().saturating_duration_since(self.last_sync) >= i;
        }
        self.settle(now_ns)
    }

    /// Runs a sync that fell due while a record was being written, after that record.
    fn settle(&mut self, now_ns: u64) -> io::Result<()> {
        if std::mem::take(&mut self.sync_due) && !self.failed {
            self.sync(now_ns)?;
        }
        Ok(())
    }

    /// Writes the open chunk now and syncs: every record so far becomes `durable` unless the sync fails.
    pub fn sync_now(&mut self, now_ns: u64) -> io::Result<()> {
        self.alive()?;
        self.close_chunk()?;
        self.sync_due = true;
        self.settle(now_ns)
    }

    /// The close machine: `draining` (nothing is queued here), `final` (`closed`, the chunk, DataEnd, the summary,
    /// Footer, magic), then `syncing`: one `sync_data` whose outcome is the result, never a record.
    pub fn close(self, reason: CloseReason, now_ns: u64) -> io::Result<(S, CloseState)> {
        self.close_outcome(reason, now_ns).map(|(out, state, _)| (out, state))
    }

    /// Close with the original sync error, including its `io::ErrorKind`, instead of the legacy errno-only state.
    pub fn close_checked(self, reason: CloseReason, now_ns: u64) -> io::Result<S> {
        let (out, _, error) = self.close_outcome(reason, now_ns)?;
        match error { Some(e) => Err(e), None => Ok(out) }
    }

    fn close_outcome(mut self, reason: CloseReason, now_ns: u64) -> io::Result<(S, CloseState, Option<io::Error>)> {
        self.alive()?;
        self.settle(now_ns)?;
        // Persist all pre-close records, then place the real acknowledgement before the closed marker.
        // The final sync persists that acknowledgement; closed itself never proves a sync succeeded.
        let proof_error = self.sync_now(now_ns).err();
        if self.poisoned { return Err(proof_error.unwrap_or_else(poisoned)); }
        let counts: Map<String, Value> = self.channels.iter().filter_map(|(t, ch)| self.per_channel.get(ch).map(|c| (t.clone(), n(*c)))).collect();
        let reason = match reason {
            CloseReason::Stop => "stop",
            CloseReason::Failed => "failed",
            CloseReason::SourceEnd => "source_end",
            CloseReason::EvidenceOverflow => "evidence_overflow",
        };
        let members = json!({ "counts": counts, "last_sync_index": n(self.sync_index), "reason": reason });
        self.json("/event_vision_sdk/recorder", "event_vision_sdk.recorder.v1", "closed", members, now_ns)?;
        self.close_chunk()?;
        let data_end = Body::default().u32(self.data_crc.value()).record(mcap::DATA_END);
        self.emit(&data_end)?;
        let summary_start = self.len;
        let mut summary_crc = Crc::z();
        let mut offsets = Vec::with_capacity(5);
        let mut stats = Body::default();
        stats.u64(self.messages).u16(self.schemas.len() as u16).u32(self.channels.len() as u32)
            .u32(0).u32(self.metadata_indexes.count).u32(self.chunk_indexes.count)
            .u64(self.times.map_or(0, |t| t.0)).u64(self.times.map_or(0, |t| t.1));
        let mut m = Body::default();
        self.per_channel.iter().for_each(|(c, n)| { m.u16(*c).u64(*n); });
        stats.bytes(&m.0);
        for (op, group) in [
            (mcap::SCHEMA, std::mem::take(&mut self.summary_schemas)),
            (mcap::CHANNEL, std::mem::take(&mut self.summary_channels)),
            (mcap::STATISTICS, vec![stats.record(mcap::STATISTICS)]),
        ] {
            if !group.is_empty() {
                let start = self.len;
                for record in group { self.summary_emit(&record, &mut summary_crc)?; }
                offsets.push((op, start, self.len - start));
            }
        }
        let mut buf = [0u8; 8192];
        for op in [mcap::CHUNK_INDEX, mcap::METADATA_INDEX] {
            let start = self.len;
            {
                let spool = if op == mcap::CHUNK_INDEX { &mut self.chunk_indexes } else { &mut self.metadata_indexes };
                spool.file.seek(SeekFrom::Start(0))?;
            }
            loop {
                let n = {
                    let spool = if op == mcap::CHUNK_INDEX { &mut self.chunk_indexes } else { &mut self.metadata_indexes };
                    spool.file.read(&mut buf)?
                };
                if n == 0 { break; }
                self.summary_emit(&buf[..n], &mut summary_crc)?;
            }
            if self.len > start { offsets.push((op, start, self.len - start)); }
        }
        let offset_start = self.len;
        for (op, start, len) in offsets {
            self.summary_emit(&Body::default().u8(op).u64(start).u64(len).record(mcap::SUMMARY_OFFSET), &mut summary_crc)?;
        }
        let mut footer = Body::default().u64(summary_start).u64(offset_start).u32(0).record(mcap::FOOTER);
        summary_crc.update(&footer[..footer.len() - 4]);
        let n = footer.len();
        footer[n - 4..].copy_from_slice(&summary_crc.value().to_le_bytes());
        self.emit(&footer)?;
        self.emit(&mcap::MAGIC)?;
        self.alive()?;
        let final_error = match self.sync_storage() {
            Ok(()) => None,
            Err(e) if e.kind() == io::ErrorKind::TimedOut => return Err(e),
            Err(e) => Some(e),
        };
        let error = proof_error.or(final_error);
        let state = error.as_ref().map_or(CloseState::Done, |e| CloseState::DoneUnsynced(e.raw_os_error().unwrap_or(-1)));
        Ok((self.out, state, error))
    }

    fn summary_emit(&mut self, b: &[u8], crc: &mut Crc) -> io::Result<()> {
        self.emit(b)?;
        crc.update(b);
        Ok(())
    }

    /// Direct Storage calls detect completed overruns. SessionRecorder additionally bounds the caller's wait.
    fn sync_storage(&mut self) -> io::Result<()> {
        let _runtime = self.time.enter();
        let began = self.time.now();
        let result = self.out.sync_data();
        if self.out.sync_elapsed(began) >= self.s.sync_stall {
            self.poisoned = true;
            return Err(io::Error::new(io::ErrorKind::TimedOut, "recorder sync exceeded sync_stall"));
        }
        result
    }

    #[cfg(feature = "seam")]
    pub(crate) fn with_time(mut self, time: crate::session::Time) -> Self {
        if time.injected() {
            let now = time.now();
            self.time = time;
            self.last_sync = now;
            if self.chunk.opened.is_some() { self.chunk.opened = Some(now); }
        }
        self
    }

    pub(crate) fn stall(&self) -> Duration { self.s.sync_stall }

    fn emit(&mut self, b: &[u8]) -> io::Result<()> {
        self.alive()?;
        let _runtime = self.time.enter();
        let began = self.time.now();
        let result = self.out.write_all(b);
        if self.out.write_elapsed(began) >= self.s.sync_stall {
            self.poisoned = true;
            return Err(io::Error::new(io::ErrorKind::TimedOut, "recorder write exceeded sync_stall"));
        }
        if let Err(e) = result {
            self.poisoned = true;
            return Err(e);
        }
        self.data_crc.update(b);
        self.len += b.len() as u64;
        Ok(())
    }

    /// Assigns the next `ord`, closing the chunk first when this record's charge would take it past the budget.
    fn next_record(&mut self, charge: u64) -> io::Result<u64> {
        if self.chunk.charge > 0 && self.chunk.charge + charge > self.s.chunk_raw_bytes {
            self.close_chunk()?;
        }
        self.chunk.charge += charge;
        self.ord += 1;
        Ok(self.ord)
    }

    fn channel(&mut self, topic: &str, encoding: &str, schema: &'static str) -> io::Result<u16> {
        if let Some(&c) = self.channels.get(topic) {
            return Ok(c);
        }
        let schema_id = match (schema, self.schemas.get(schema)) {
            ("", _) => 0,
            (_, Some(&id)) => id,
            (name, None) => {
                let id = u16::try_from(self.schemas.len() + 1).map_err(|_| io::Error::other("schema limit reached; rotate archive"))?;
                let enc = if encoding == "json" { "jsonschema" } else { "" };
                let data: &[u8] = if encoding == "json" { br#"{"type":"object"}"# } else { b"" };
                let r = Body::default().u16(id).str(name).str(enc).bytes(data).record(mcap::SCHEMA);
                self.emit(&r)?;
                self.summary_schemas.push(r);
                self.schemas.insert(name, id);
                id
            }
        };
        let id = u16::try_from(self.channels.len() + 1).map_err(|_| io::Error::other("channel limit reached; rotate archive"))?;
        let mut meta = BTreeMap::new();
        if let Some(rest) = topic.strip_prefix("/event_vision_sdk/").filter(|_| encoding != "json") {
            let (stream, lane) = rest.split_once('/').unwrap_or((rest, ""));
            meta.insert("event_vision_sdk.envelope".to_string(), "1".to_string());
            meta.insert("event_vision_sdk.lane".to_string(), lane.to_string());
            meta.insert("event_vision_sdk.stream".to_string(), stream.to_string());
        }
        let r = Body::default().u16(id).u16(schema_id).str(topic).str(encoding).map(&meta).record(mcap::CHANNEL);
        self.emit(&r)?;
        self.summary_channels.push(r);
        self.channels.insert(topic.to_string(), id);
        Ok(id)
    }

    fn stream_channel(&mut self, stream: u32, kind: u8, lane: &str, schema: &'static str) -> io::Result<u16> {
        if let Some(&ch) = self.packet_channels.get(&(stream, kind)) { return Ok(ch); }
        // Refused frames need no source declaration; cap their distinct streams too.
        if self.packet_channels.len() >= MAX_SOURCES * 9 { return Err(io::Error::other("stream channel limit reached; rotate archive")); }
        let ch = self.channel(&format!("/event_vision_sdk/{stream}/{lane}"), "event_vision_sdk.v1", schema)?;
        self.packet_channels.insert((stream, kind), ch);
        Ok(ch)
    }

    fn message(&mut self, topic: &str, encoding: &str, schema: &'static str, ord: u64, t: u64, data: &[u8]) -> io::Result<()> {
        let ch = self.channel(topic, encoding, schema)?;
        self.message_channel(ch, ord, t, data)
    }

    fn message_channel(&mut self, ch: u16, ord: u64, t: u64, data: &[u8]) -> io::Result<()> {
        let c = &mut self.chunk;
        c.opened.get_or_insert_with(|| self.time.now());
        c.index.entry(ch).or_default().push((t, c.records.len() as u64));
        c.records.extend_from_slice(&Body::default().u16(ch).u32(ord as u32).u64(t).u64(t).raw(data).record(mcap::MESSAGE));
        c.times = Some(c.times.map_or((t, t), |(a, b)| (a.min(t), b.max(t))));
        c.last_ord = ord;
        self.messages += 1;
        *self.per_channel.entry(ch).or_default() += 1;
        self.times = Some(self.times.map_or((t, t), |(a, b)| (a.min(t), b.max(t))));
        if self.chunk.charge > self.s.chunk_raw_bytes {
            self.close_chunk()?;
        }
        Ok(())
    }

    fn json(&mut self, topic: &str, schema: &'static str, t: &str, members: Value, now_ns: u64) -> io::Result<u64> {
        let ord = self.ord + 1;
        let Value::Object(members) = members else { unreachable!("members are an object") };
        let text = json::text(&self.rid, t, ord, now_ns, members);
        let ord2 = self.next_record(text.len() as u64 + 47)?;
        debug_assert_eq!(ord, ord2);
        self.message(topic, "json", schema, ord, now_ns, text.as_bytes())?;
        Ok(ord)
    }

    /// A profile Metadata record, after the open chunk is closed, so no cut prefix holds data without its source.
    fn metadata(&mut self, name: &str, entries: Vec<(&str, String)>) -> io::Result<u64> {
        self.close_chunk()?;
        self.ord += 1;
        let mut m: BTreeMap<String, String> = entries.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        m.insert("ord".into(), self.ord.to_string());
        let mut crc = Crc::c();
        crc.update(&self.rid);
        for (k, v) in &m {
            crc.update(&(k.len() as u32).to_le_bytes()).update(k.as_bytes()).update(&(v.len() as u32).to_le_bytes()).update(v.as_bytes());
        }
        m.insert("crc32c".into(), format!("{:08x}", crc.value()));
        let r = Body::default().str(name).map(&m).record(mcap::METADATA);
        let offset = self.len;
        self.emit(&r)?;
        if let Err(e) = self.metadata_indexes.push(&Body::default().u64(offset).u64(r.len() as u64).str(name).record(mcap::METADATA_INDEX)) {
            self.poisoned = true;
            return Err(e);
        }
        self.in_file = self.ord;
        Ok(self.ord)
    }

    fn close_chunk(&mut self) -> io::Result<()> {
        if self.chunk.records.is_empty() {
            return Ok(());
        }
        let c = std::mem::take(&mut self.chunk);
        let (start, end) = c.times.unwrap_or((0, 0));
        let mut b = Body::default();
        b.u64(start).u64(end).u64(c.records.len() as u64).u32(crate::crc32(&c.records)).str("").u64(c.records.len() as u64).raw(&c.records);
        let chunk = b.record(mcap::CHUNK);
        let chunk_offset = self.len;
        self.emit(&chunk)?;
        let index_start = self.len;
        let mut offsets = Body::default();
        for (ch, entries) in &c.index {
            offsets.u16(*ch).u64(self.len);
            let mut e = Body::default();
            entries.iter().for_each(|(t, o)| {
                e.u64(*t).u64(*o);
            });
            let r = Body::default().u16(*ch).bytes(&e.0).record(mcap::MESSAGE_INDEX);
            self.emit(&r)?;
        }
        let mut ci = Body::default();
        ci.u64(start).u64(end).u64(chunk_offset).u64(chunk.len() as u64).bytes(&offsets.0).u64(self.len - index_start).str("");
        ci.u64(c.records.len() as u64).u64(c.records.len() as u64);
        if let Err(e) = self.chunk_indexes.push(&ci.record(mcap::CHUNK_INDEX)) {
            self.poisoned = true;
            return Err(e);
        }
        self.in_file = c.last_ord;
        self.seqs_in_file.extend(c.seqs);
        self.sync_due |= self.s.level == Level::Chunk;
        Ok(())
    }

    /// One sync of the file as written so far; on success its acknowledgment is the next record.
    fn sync(&mut self, now_ns: u64) -> io::Result<()> {
        let (f, through) = (self.len, self.in_file);
        self.sync_index += 1;
        self.last_sync = self.time.now();
        match self.sync_storage() {
            Ok(()) => {
                self.durable = through;
                self.synced_len = f;
                self.last_ack = Some((self.sync_index, through));
                let streams: Vec<Value> =
                    self.seqs_in_file.iter().map(|((s, b), q)| json!({ "stream": n(*s as u64), "boot": n(*b), "seq_through": n(*q) })).collect();
                let members = json!({ "sync_index": n(self.sync_index), "ord_through": n(through), "streams": streams });
                self.json("/event_vision_sdk/recorder", "event_vision_sdk.recorder.v1", "durable_up_to", members, now_ns)?;
            }
            Err(e) if e.kind() == io::ErrorKind::TimedOut => return Err(e),
            Err(e) => {
                self.failed = true;
                let members = json!({ "sync_index": n(self.sync_index), "errno": n(e.raw_os_error().unwrap_or(0).unsigned_abs() as u64) });
                // Failure evidence is best effort; the original storage error must reach the session.
                let _ = self.json("/event_vision_sdk/recorder", "event_vision_sdk.recorder.v1", "durability_failed", members, now_ns);
                return Err(e);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod p1_record_tests {
    use super::*;
    struct FastProbe;
    impl Probe for FastProbe {
        fn elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::from_nanos(1) }
        fn write_all(&mut self, _: &[u8]) -> io::Result<()> { Ok(()) }
        fn sync_data(&mut self) -> io::Result<()> { Ok(()) }
    }
    #[test]
    fn source_margin_covers_complete_need_at_fixed_measured_rate() {
        let storage = StorageDecl { frame_ceiling: 1000, byte_ceiling: 8 << 20, ..StorageDecl::default() };
        let once = need(&storage, 9);
        let measured = once * 3 / 2;
        let settings = Settings { storage, rate_margin: 2, ..Settings::default() };
        assert!(Recorder::<Vec<u8>>::admit(&storage, measured).is_ok(), "the explicit budget must fit the fixed disk rate");
        let result = Recorder::<Vec<u8>>::admit_margin(&settings, measured);
        assert!(matches!(result, Err(OpenError::Envelope { need, rate }) if need == 2 * once && rate == measured), "complete twofold source margin was not enforced: {result:?}");
    }
    #[test]
    fn chunk_index_residency_is_bounded() {
        #[cfg(feature = "seam")]
        let _runtime = crate::seam::deterministic();
        let mut s = Settings::default();
        s.storage.probe_bytes = 4096;
        s.storage.frame_ceiling = 1; s.storage.byte_ceiling = 1; s.storage.evidence_ceiling = 0;
        s.level = Level::Close;
        let mut r = Recorder::open(Vec::new(), s, &mut FastProbe, [9; 16], 0, 0).unwrap();
        for i in 0..2000 {
            r.refused(1, 1, b"test", i).unwrap();
            r.close_chunk().unwrap();
        }
        assert!(r.chunk_indexes.resident_bytes() <= 8192, "chunk indexes retain {} bytes", r.chunk_indexes.resident_bytes());
    }
    #[test]
    fn default_clock_anchor_precedes_the_storage_probe() {
        #[cfg(feature = "seam")]
        let _runtime = crate::seam::deterministic();
        struct SlowProbe(Option<Instant>);
        impl Probe for SlowProbe {
            fn elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::from_nanos(1) }
            fn write_all(&mut self, _: &[u8]) -> io::Result<()> {
                self.0 = Some(Instant::now());
                Ok(())
            }
            fn sync_data(&mut self) -> io::Result<()> { Ok(()) }
        }
        let mut s = Settings::default(); s.storage.probe_bytes = 4096;
        s.storage.frame_ceiling = 1; s.storage.byte_ceiling = 1; s.storage.evidence_ceiling = 0;
        let mut probe = SlowProbe(None);
        let r = Recorder::open(Vec::new(), s, &mut probe, [9; 16], 0, 17).unwrap();
        assert!(r.clock.0 <= probe.0.unwrap(), "arrival anchor was sampled after the storage probe");
        assert_eq!(r.clock.1, 17);
    }
    #[test]
    fn ord_survives_mcap_sequence_wrap() {
        #[cfg(feature = "seam")]
        let _runtime = crate::seam::deterministic();
        use unievent_contract::*;
        use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, StreamId};
        let d = BackendContract {
            identity: Identity { stream: StreamId(1), boot: BootId(1), sensor: "sensor", serial: None, versions: &[] },
            acquisition: Acquisition { boundary: Boundary::SensorWords, format: "bytes", preservation: Preservation::ByteExact, aux: &[] },
            observation: Observation { counters: &[], blind_spots: &[] },
            clock: ClockContract { tick_hz: 0, epochs: &[], lateness: None, host_stamps: None },
            configuration: &[], resources: Resources { max_rate: None, scratch: &[], bus: "test", memory: "owned", max_packet: 4096 },
            integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
        };
        let mut s = Settings::default(); s.storage.probe_bytes = 4096;
        s.storage.frame_ceiling = 1; s.storage.byte_ceiling = 1; s.storage.evidence_ceiling = 0;
        let mut r = Recorder::open(Vec::new(), s, &mut FastProbe, [9; 16], 0, 0).unwrap();
        r.source(&d, 0).unwrap();
        r.ord = u32::MAX as u64 - 1;
        for seq in 1..=3 {
            let p = Packet { stream: d.identity.stream, boot: d.identity.boot, contract: d.digest(), seq,
                clock_epoch: ClockEpochId(0), tick_hz: 0, ticks: None, config: ConfigRef::Transition(ConfigEpochId(0)),
                coverage: Coverage::Packet, evidence: Entries::from(&[][..]), extensions: Extensions::from(&[][..]), record: Record::RawPacket(b"packet") };
            let mut wire = vec![0; 4096]; let n = p.encode(&mut wire).unwrap(); wire.truncate(n);
            let ord = r.packet(&wire, seq).unwrap();
            assert_eq!(ord, u32::MAX as u64 - 1 + seq);
        }
        let mut at = 0;
        for expected in [u32::MAX as u64, u32::MAX as u64 + 1, u32::MAX as u64 + 2] {
            let (op, body, end) = mcap::record_at(&r.chunk.records, at).unwrap();
            assert_eq!(op, mcap::MESSAGE);
            assert_eq!(u32::from_le_bytes(body[2..6].try_into().unwrap()), expected as u32);
            let envelope = &body[22..];
            assert_eq!(u64::from_le_bytes(envelope[8..16].try_into().unwrap()), expected, "archive ordinal truncated at MCAP sequence wrap");
            at = end;
        }
        assert_eq!(at, r.chunk.records.len());
    }
    #[cfg(feature = "seam")]
    #[test]
    fn captured_clock_controls_chunk_age_and_interval() {
        use std::sync::{Arc, atomic::{AtomicU64, Ordering}};
        let base = Instant::now() + Duration::from_secs(3600);
        let elapsed = Arc::new(AtomicU64::new(0));
        let clock = elapsed.clone();
        let runtime = crate::seam::install(Arc::new(move || base + Duration::from_millis(clock.load(Ordering::SeqCst))),
            Arc::new(|_| crate::seam::Receive::Reply));
        let mut s = Settings::default(); s.storage.probe_bytes = 4096;
        s.storage.frame_ceiling = 1; s.storage.byte_ceiling = 1; s.storage.evidence_ceiling = 0;
        s.chunk_age = Duration::from_millis(10); s.level = Level::Interval(Duration::from_millis(20));
        s.sync_stall = Duration::from_nanos(1);
        let mut r = Recorder::open(Vec::new(), s, &mut FastProbe, [9; 16], 0, 0).unwrap();
        r.refused(1, 1, b"clock", 0).unwrap();
        drop(runtime);
        elapsed.store(9, Ordering::SeqCst); r.tick(9).unwrap();
        assert!(!r.chunk.records.is_empty() && r.sync_index == 0, "writer timers fired before their logical deadlines");
        elapsed.store(10, Ordering::SeqCst); r.tick(10).unwrap();
        assert!(r.chunk.records.is_empty() && r.sync_index == 0, "logical chunk age did not close the chunk");
        elapsed.store(19, Ordering::SeqCst); r.tick(19).unwrap();
        assert_eq!(r.sync_index, 0, "interval sync fired before its logical deadline");
        elapsed.store(20, Ordering::SeqCst); r.tick(20).unwrap();
        assert_eq!(r.sync_index, 1, "logical interval did not synchronize the archive");
    }
    #[cfg(feature = "seam")]
    #[test]
    fn default_storage_measurement_uses_logical_elapsed() {
        use std::sync::{Arc, atomic::{AtomicU64, Ordering}};
        let base = Instant::now() + Duration::from_secs(3600);
        let elapsed = Arc::new(AtomicU64::new(0));
        let clock = elapsed.clone();
        let _runtime = crate::seam::install(Arc::new(move || base + Duration::from_nanos(clock.load(Ordering::SeqCst))),
            Arc::new(|_| crate::seam::Receive::Reply));
        elapsed.store(11, Ordering::SeqCst);
        assert_eq!(Vec::<u8>::new().write_elapsed(base), Duration::from_nanos(11), "default storage lost its logical write charge");
        assert_eq!(Vec::<u8>::new().sync_elapsed(base), Duration::from_nanos(11), "default storage lost its logical sync charge");
        assert_eq!(SlowSync.sync_elapsed(base), Duration::from_millis(20), "explicit storage charge was replaced");
    }
    struct SlowSync;
    impl Storage for SlowSync {
        fn write_elapsed(&self, _: Instant) -> Duration { Duration::ZERO }
        fn sync_elapsed(&self, _: Instant) -> Duration { Duration::from_millis(20) }
        fn write_all(&mut self, _: &[u8]) -> io::Result<()> { Ok(()) }
        fn sync_data(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    #[test]
    fn sync_stall_rejects_an_over_budget_sync() {
        #[cfg(feature = "seam")]
        let _runtime = crate::seam::deterministic();
        let mut s = Settings::default();
        s.storage.probe_bytes = 4096;
        s.storage.frame_ceiling = 1; s.storage.byte_ceiling = 1; s.storage.evidence_ceiling = 0;
        s.sync_stall = Duration::from_millis(1);
        s.level = Level::Close;
        let mut r = Recorder::open(SlowSync, s, &mut FastProbe, [9; 16], 0, 0).unwrap();
        let result = r.sync_now(1);
        assert!(matches!(result, Err(ref e) if e.kind() == io::ErrorKind::TimedOut), "over-budget sync returned {result:?}");
    }
}

impl std::fmt::Display for OpenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self { Self::Envelope { need, rate } => write!(f, "archive needs {need} B/s; storage measured {rate} B/s"), Self::Io(e) => e.fmt(f) }
    }
}
impl std::error::Error for OpenError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> { match self { Self::Io(e) => Some(e), _ => None } }
}
impl std::fmt::Display for RecordError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self { Self::Io(e) => e.fmt(f), Self::Unbound => f.write_str("packet source is not declared"), Self::NotAPacket => f.write_str("invalid wire packet") }
    }
}
impl std::error::Error for RecordError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> { match self { Self::Io(e) => Some(e), _ => None } }
}
impl From<RecordError> for io::Error {
    fn from(e: RecordError) -> Self {
        match e { RecordError::Io(e) => e, other => Self::new(io::ErrorKind::InvalidData, other) }
    }
}


#[cfg(test)]
pub(super) fn index_spool_paths<S: Storage>(recorder: &Recorder<S>) -> io::Result<[std::path::PathBuf; 2]> {
    Ok([file_path(&recorder.chunk_indexes.file)?, file_path(&recorder.metadata_indexes.file)?])
}

#[cfg(all(test, windows))]
mod final_path_tests {
    use super::*;
    use windows_sys::Win32::Storage::FileSystem::{FILE_NAME_NORMALIZED, FILE_NAME_OPENED};
    const ACCESS_DENIED: i32 = 5;
    const NOT_SUPPORTED: i32 = 50;

    fn share_path() -> String {
        format!(r"\\?\UNC\server\share\{}\archive.uev", "recordings".repeat(60))
    }

    fn share(flags: u32, buf: &mut [u16], calls: &std::cell::RefCell<Vec<u32>>, opened_fails: bool) -> io::Result<usize> {
        calls.borrow_mut().push(flags);
        if flags == FILE_NAME_NORMALIZED { return Err(io::Error::from_raw_os_error(ACCESS_DENIED)); }
        if opened_fails { return Err(io::Error::from_raw_os_error(NOT_SUPPORTED)); }
        let name: Vec<u16> = share_path().encode_utf16().collect();
        if buf.len() <= name.len() { return Ok(name.len() + 1); }
        buf[..name.len()].copy_from_slice(&name);
        Ok(name.len())
    }

    #[test]
    fn opened_name_is_used_when_the_normalized_lookup_is_denied() {
        let calls = std::cell::RefCell::new(Vec::new());
        let path = final_path(|flags, buf| share(flags, buf, &calls, false)).unwrap();
        assert!(share_path().len() > 512);
        assert_eq!(path, std::path::PathBuf::from(share_path()));
        assert_eq!(*calls.borrow(), [FILE_NAME_NORMALIZED, FILE_NAME_OPENED, FILE_NAME_OPENED]);
    }

    #[test]
    fn the_normalized_error_is_returned_when_both_lookups_fail() {
        let calls = std::cell::RefCell::new(Vec::new());
        let err = final_path(|flags, buf| share(flags, buf, &calls, true)).unwrap_err();
        assert_eq!(err.raw_os_error(), Some(ACCESS_DENIED));
        assert_eq!(*calls.borrow(), [FILE_NAME_NORMALIZED, FILE_NAME_OPENED]);
    }
}

#[cfg(test)]
mod boundary_tests {
    use super::*;
    use unievent_contract::*;
    use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, StreamId};
    struct Fast;
    impl Probe for Fast {
        fn elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::from_nanos(1) }
        fn write_all(&mut self, _: &[u8]) -> io::Result<()> { Ok(()) }
        fn sync_data(&mut self) -> io::Result<()> { Ok(()) }
    }
    fn gap_archive(ended: bool, marked: bool, by: &str, first: u64, last: u64) -> Result<crate::Recovery, crate::ReadError> {
        boundary_archive(ended, marked, by, first, last, None)
    }
    fn boundary_archive(ended: bool, marked: bool, by: &str, first: u64, last: u64, termination: Option<(&str, u64, bool)>) -> Result<crate::Recovery, crate::ReadError> {
        let d = BackendContract {
            identity: Identity { stream: StreamId(1), boot: BootId(1), sensor: "sensor", serial: None, versions: &[] },
            acquisition: Acquisition { boundary: Boundary::SensorWords, format: "opaque", preservation: Preservation::ByteExact, aux: &[] },
            observation: Observation { counters: &[], blind_spots: &[] },
            clock: ClockContract { tick_hz: 0, epochs: &[], lateness: None, host_stamps: None }, configuration: &[],
            resources: Resources { max_rate: None, scratch: &[], bus: "test", memory: "owned", max_packet: 4096 },
            integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
        };
        let mut settings = Settings { level: Level::Close, ..Settings::default() }; settings.storage.probe_bytes = 4096;
        settings.storage.frame_ceiling = 1; settings.storage.byte_ceiling = 1; settings.storage.evidence_ceiling = 0;
        let mut r = Recorder::open(Vec::new(), settings, &mut Fast, [1; 16], 0, 0).unwrap();
        r.source(&d, 0).unwrap();
        for (seq, record) in [(1, Record::RawPacket(b"first".as_slice())),
            (2, Record::End { last_committed_seq: 1, tail: Tail::Uncertain(unievent_core::count::Count::at_least(unievent_core::count::Unit::Packets, 1)) })].into_iter().take(if ended { 2 } else { 1 }) {
            let packet = Packet { stream: d.identity.stream, boot: d.identity.boot, contract: d.digest(), seq,
                clock_epoch: ClockEpochId(0), tick_hz: 0, ticks: None, config: ConfigRef::Transition(ConfigEpochId(0)),
                coverage: Coverage::Packet, evidence: Entries::from(&[][..]), extensions: Extensions::from(&[][..]), record };
            let mut wire = [0; 4096]; let n = packet.encode(&mut wire).unwrap(); r.packet(&wire[..n], seq).unwrap();
        }
        r.session_gap(1, 1, first, last, by, marked, 3).unwrap();
        if let Some((observer, after, marked)) = termination { r.termination_marked(1, 1, after, observer, marked, 4).unwrap(); }
        let (archive, _) = r.close(CloseReason::Stop, 4).unwrap();
        crate::recover(&archive, crate::Mode::Strict, &[], &[])
    }
    #[test]
    fn between_boots_marker_requires_ended_source_and_adjacent_position() {
        #[cfg(feature = "seam")]
        let _runtime = crate::seam::deterministic();
        assert!(gap_archive(true, true, "source", 3, 7).is_ok());
        assert!(gap_archive(false, false, "source", 2, 3).is_ok());
        for (ended, marked, by, first) in [(true, false, "source", 3), (false, true, "source", 2),
            (true, true, "lane", 3), (true, true, "source", 4)] {
            let result = gap_archive(ended, marked, by, first, first);
            assert!(matches!(result, Err(crate::ReadError::Strict { what: "admission replay", .. })), "invalid boundary accepted: {result:?}");
        }
    }

    #[test]
    fn between_boots_termination_requires_session_and_boundary_frontier() {
        #[cfg(feature = "seam")]
        let _runtime = crate::seam::deterministic();
        assert!(boundary_archive(true, true, "source", 3, 7, Some(("session", 7, true))).is_ok());
        assert!(boundary_archive(false, false, "source", 2, 3, Some(("session", 3, false))).is_ok());
        for (observer, after, marked) in [("session", 7, false), ("watchdog", 7, true), ("session", 6, true), ("session", 8, true)] {
            let result = boundary_archive(true, true, "source", 3, 7, Some((observer, after, marked)));
            assert!(matches!(result, Err(crate::ReadError::Strict { what: "admission replay", .. })), "invalid terminal boundary accepted: {result:?}");
        }
        assert!(matches!(boundary_archive(false, false, "source", 2, 3, Some(("session", 3, true))), Err(crate::ReadError::Strict { what: "admission replay", .. })));
    }
}
