//! The clip store: manual recordings, Save last N s and motion clips written from the replay buffer
//! with the SDK's lossless archive writer (`unievent-record`) on a thread of their own, never the decode thread.
//! Each clip carries its ledger (packets, wire bytes, a hash over every packet, the events decoded) so a read-back
//! can prove the archive holds exactly what the live stream held.

use crate::engine::{lock, new_id, unix_ms, utc, valid_id, Fnv, RenderCfg, Renderer};
use crate::filecur::FileCursor;
use crate::player::{load_part, Cursor, PacketCursor, PartRef, BIN_US};
use crate::ring::{EndBoundary, Seg};
use crate::state::{LanePacket, Shared};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use unievent_backend_genx320::Follow;
use unievent_contract::{Packet, Record};
use unievent_core::Each;
use unievent_evt::{Decoder as _, Evt21Decoder, TimeBase};
use unievent_record::{CloseReason, Recorder, Settings, StorageDecl};

pub const DELETE_MISSING: &str = "That item no longer exists.";
pub const DELETE_WRITING: &str = "This clip is still being written.";
pub const DELETE_FILE: &str = "Files are not deleted from Studio; remove them on the disk.";
pub const VERIFY_UNSUPPORTED: &str = "RAW files cannot be verified: this file kind has no recorded clip ledger to compare.";

/// A recording part is cut at this many wire bytes.
pub const PART_WIRE: u64 = 64 << 20;
/// Writer backlog bound: segments that arrived after a recording started and wait past it are dropped and declared.
/// The history a recording starts with (Save last, motion pre-roll) is never counted, so it is always written in full.
/// Half the replay buffer at most, so the buffer never evicts a segment the writer has not taken.
const BACKLOG: u64 = 128 << 20;
/// Wire bytes one recording writes per writer pass (every 50 ms).
const WRITE_STEP: u64 = 16 << 20;
/// A manual recording rolls over into a new linked clip when it holds this many parts. Each part is one entry of the
/// clip's metadata, which the library and crash recovery refuse past `files::META_MAX` (256 KiB); 256 parts of
/// 64 MiB (16 GiB of wire data) keep the metadata near 85 KiB.
pub const MAX_PARTS: usize = 256;
/// Archive file names tried for one part before the recording stops with an error.
const PART_TRIES: u32 = 1000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Manual,
    Motion,
    Last,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Manual => "manual",
            Kind::Motion => "motion",
            Kind::Last => "last",
        }
    }
}

/// Measure the filesystem beside the new archive on the writer thread. A failed admission owns no published
/// part, so remove only the path the caller just created exclusively; preserve and name any cleanup failure.
fn open_archive(path: &Path, file: File, settings: Settings, rid: [u8; 16], real_ns: u64, now_ns: u64,
                contract: &unievent_contract::BackendContract<'_>) -> Result<Recorder<File>, String> {
    open_archive_with_probe(path, file, settings, rid, real_ns, now_ns, contract,
        || unievent_record::FileProbe::beside(path).map_err(|e| e.to_string()))
}

fn open_archive_with_probe<P: unievent_record::Probe>(path: &Path, file: File, settings: Settings, rid: [u8; 16], real_ns: u64, now_ns: u64,
                contract: &unievent_contract::BackendContract<'_>, make_probe: impl FnOnce() -> Result<P, String>) -> Result<Recorder<File>, String> {
    let opened = (|| {
        let mut probe = make_probe()?;
        let mut rec = Recorder::open(file, settings, &mut probe, rid, real_ns, now_ns).map_err(|e| e.to_string())?;
        rec.source(contract, now_ns).map_err(|e| e.to_string())?;
        Ok(rec)
    })();
    if let Err(error) = opened {
        if let Err(cleanup) = std::fs::remove_file(path) {
            if cleanup.kind() != std::io::ErrorKind::NotFound {
                return Err(format!("{error}; failed archive kept at {}: {cleanup}", path.display()));
            }
        }
        return Err(error);
    }
    opened
}

/// The ledger of a clip, computed from the packets as they leave memory for the archive, and again on read-back.
#[derive(Clone, Debug)]
pub struct Tally {
    pub packets: u64,
    pub wire_bytes: u64,
    pub hash: Fnv,
    pub events: u64,
    pub on: u64,
    pub lost_frames: u64,
    loss_base: Option<u64>,
    frame_loss_start_unknown: bool,
    /// The clip holds its camera start's End without a complete tail: the backend publishes no loss count after its
    /// last frame (a count it had not yet announced, or a device lost), so loss at the end is not known.
    pub frame_loss_end_unknown: bool,
    dec: Evt21Decoder,
    follow: Follow,
    pub t0: Option<i64>,
    pub t1: i64,
    pub bins: Vec<u32>,
}

impl Default for Tally {
    fn default() -> Self {
        Tally { packets: 0, wire_bytes: 0, hash: Fnv::default(), events: 0, on: 0, lost_frames: 0, loss_base: None, frame_loss_start_unknown: true, frame_loss_end_unknown: false, dec: Evt21Decoder::new().with_geometry(320, 320).with_time_base(TimeBase::Absolute), follow: Follow::default(), t0: None, t1: 0, bins: Vec::new() }
    }
}

impl Tally {
    pub fn add(&mut self, wire: &[u8]) {
        self.packets += 1;
        self.wire_bytes += wire.len() as u64;
        // every byte of every packet, then its length: two archives with the same ledger hold the same packets
        self.hash.add(wire);
        self.hash.add(&(wire.len() as u32).to_le_bytes());
        let Ok(p) = Packet::decode(wire) else { return };
        // the ring's own reading (ring.rs frame_loss), on every record type
        if let Some(value) = crate::ring::frame_loss(&p) {
            let baseline = *self.loss_base.get_or_insert(value);
            self.lost_frames = self.lost_frames.max(value.saturating_sub(baseline));
        }
        if let Record::End { tail: unievent_contract::Tail::Uncertain(_), .. } = p.record {
            self.frame_loss_end_unknown = true;
        }
        self.follow.before(&p, &mut self.dec);
        if let Record::RawPacket(b) = p.record {
            if self.t0.is_none() {
                self.t0 = p.ticks.map(|t| t.0 as i64);
            }
            let (ev, on, bins, t0, t1) = (&mut self.events, &mut self.on, &mut self.bins, self.t0.unwrap_or(0), &mut self.t1);
            self.dec.decode(b, &mut Each(|_x, _y, pol, t| {
                *ev += 1;
                *on += pol as u64;
                *t1 = (*t1).max(t);
                let k = ((t - t0).max(0) / BIN_US) as usize;
                if k < 1 << 20 {
                    if bins.len() <= k {
                        bins.resize(k + 1, 0);
                    }
                    bins[k] += 1;
                }
            }));
        }
    }

    pub fn json(&self) -> Value {
        json!({ "packets": self.packets, "wire_bytes": self.wire_bytes, "hash": self.hash.hex(), "events": self.events, "on_events": self.on, "lost_frames": self.lost_frames, "frame_loss_start_unknown": self.frame_loss_start_unknown, "frame_loss_end_unknown": self.frame_loss_end_unknown })
    }
}

struct Part {
    n: u32,
    file: String,
    rec: Option<Recorder<File>>,
    t0: i64,
    t1: i64,
    wire: u64,
    packets: u64,
    bytes: u64,
}

struct Job {
    id: String,
    name: String,
    kind: Kind,
    gen: u64,
    start_t: i64,
    stop_t: Option<i64>,
    stop_at: Option<Instant>,
    last_n: u64,
    parts: Vec<Part>,
    tally: Tally,
    ctrl_seqs: HashSet<u64>,
    created_utc: String,
    wall_ms: u64,
    clamped_us: i64,
    lost_seqs: u64,
    dropped_packets: u64,
    /// Replay-buffer segments evicted before the writer took them.
    evicted_segs: u64,
    uncertain: u64,
    /// Newest sensor tick seen in this recording's generation, to know the stream reached `stop_t`.
    seen_t1: i64,
    boundary_seen: bool,
    camera_lost: bool,
    tail_incomplete: bool,
    history: Vec<Arc<Seg>>,
    history_end_n: u64,
    gap_after: Option<u64>,
    trigger: Option<Value>,
    snap: Option<Arc<crate::engine::Frame>>,
    error: Option<String>,
    started: Instant,
    /// The sensor settings when the recording started: the hot-pixel mask on the sensor and anti-flicker.
    sensor: Value,
    manifest_created: bool,
    first_seq: Option<u64>,
    last_seq: Option<u64>,
    scanned_seq: u64,
    /// The clip this one continues, the clip that continues it, and its place in the chain (a manual recording that
    /// grew to `max_parts` parts goes on in a new clip).
    prev_clip: Option<String>,
    next_clip: Option<String>,
    chain_index: u32,
    chain_name: String,
    /// Set when the writer reached the part bound: the sensor time the next clip starts at.
    rolled_at: Option<i64>,
}

// This row stays in the shared list while the writer owns Job and all disk state.
struct Control {
    id: String,
    kind: Kind,
    stop_t: Option<i64>,
    stop_at: Option<Instant>,
    snap: Option<Arc<crate::engine::Frame>>,
    trigger: Option<Value>,
    started: Instant,
    pending: Option<Job>,
    status: Value,
    listing: Value,
}

const INDEX_WAITING: usize = 64;
const CACHE_ENTRIES: usize = 4096;

#[derive(Default)]
struct FileCache {
    entries: HashMap<PathBuf, (Value, u64)>,
    clock: u64,
}

impl FileCache {
    fn get(&mut self, path: &Path) -> Option<Value> {
        let entry = self.entries.get_mut(path)?;
        self.clock += 1;
        entry.1 = self.clock;
        Some(entry.0.clone())
    }

    fn insert(&mut self, path: PathBuf, value: Value) {
        if !self.entries.contains_key(&path) && self.entries.len() >= CACHE_ENTRIES {
            self.entries.retain(|p, _| p.try_exists().unwrap_or(true));
            if self.entries.len() >= CACHE_ENTRIES {
                let oldest = self.entries.iter().min_by_key(|(_, (_, used))| *used).map(|(p, _)| p.clone()).unwrap();
                self.entries.remove(&oldest);
            }
        }
        self.clock += 1;
        self.entries.insert(path, (value, self.clock));
    }

    #[cfg(test)]
    fn len(&self) -> usize { self.entries.len() }
}

/// Per-store test probe; recording behavior tests need no filesystem speed measurement.
#[cfg(test)]
#[derive(Clone, Copy)]
enum ArchiveTestProbe { Memory, Refuse(&'static str) }
#[cfg(test)]
impl unievent_record::Probe for ArchiveTestProbe {
    fn write_all(&mut self, _: &[u8]) -> std::io::Result<()> {
        match self { Self::Memory => Ok(()), Self::Refuse(message) => Err(std::io::Error::other(*message)) }
    }
    fn sync_data(&mut self) -> std::io::Result<()> { Ok(()) }
    fn elapsed(&self, _: Instant) -> Duration { Duration::from_secs(1) }
}

pub struct Clips {
    sh: Arc<Shared>,
    pub dir: PathBuf,
    jobs: Mutex<Vec<Control>>,
    /// Clips being finalized (thumbnail and metadata), shown as building.
    pub building: Mutex<Vec<String>>,
    files: Mutex<FileCache>,
    pub extra_files: Mutex<Vec<PathBuf>>,
    pub write_rate: Mutex<Option<Value>>,
    pub closing: AtomicBool,
    /// Parts at which a manual recording rolls over (tests lower it).
    pub max_parts: AtomicUsize,
    /// Wire bytes at which a part is cut (tests lower it).
    part_wire: AtomicU64,
    saved: AtomicU64,
    failed_ids: Mutex<Vec<String>>,
    reserved_ids: Mutex<HashSet<String>>,
    space: Mutex<Option<(u64, u64)>>,
    /// Recordings whose finalizer was cancelled (no events) or failed to write its metadata.
    unsaved: AtomicU64,
    index_tx: std::sync::mpsc::SyncSender<PathBuf>,
    index_pending: Mutex<HashSet<PathBuf>>,
    finalizers_waiting: Mutex<usize>,
    #[cfg(test)]
    index_count: AtomicU64,
    #[cfg(test)]
    index_queued: AtomicU64,
    #[cfg(test)]
    index_done: Mutex<Option<std::sync::mpsc::Sender<PathBuf>>>,
    #[cfg(test)]
    finalizer_hook: Mutex<Option<(std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>)>>,
    #[cfg(test)]
    pub(crate) test_space: Mutex<Option<(u64, u64)>>,
    #[cfg(test)]
    test_archive: Mutex<Option<(StorageDecl, ArchiveTestProbe)>>,
    #[cfg(test)]
    test_now: Mutex<Option<Instant>>,
    #[cfg(test)]
    shutdown_started: Mutex<Option<std::sync::mpsc::Sender<()>>>,
}

pub fn file_id(p: &Path) -> String {
    let mut h = Fnv::default();
    h.add(p.to_string_lossy().as_bytes());
    format!("f_{}", h.hex())
}

fn valid_file_id(id: &str) -> bool {
    id.len() == 18 && id.starts_with("f_") && id[2..].bytes().all(|c| c.is_ascii_hexdigit())
}

/// Free and total bytes of the volume holding `p` (Linux), else None.
#[cfg(target_os = "linux")]
pub fn disk(p: &Path) -> Option<(u64, u64)> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(p.as_os_str().as_bytes()).ok()?;
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    (unsafe { libc::statvfs(c.as_ptr(), &mut s) } == 0).then(|| (s.f_bavail as u64 * s.f_frsize as u64, s.f_blocks as u64 * s.f_frsize as u64))
}
#[cfg(not(target_os = "linux"))]
pub fn disk(_p: &Path) -> Option<(u64, u64)> {
    None
}

impl Clips {
    fn now(&self) -> Instant {
        #[cfg(test)]
        if let Some(now) = *lock(&self.test_now) { return now; }
        Instant::now()
    }

    pub fn new(sh: Arc<Shared>) -> Arc<Clips> {
        let dir = sh.data_dir.join("clips");
        let _ = std::fs::create_dir_all(&dir);
        for e in std::fs::read_dir(sh.data_dir.join("imports")).into_iter().flatten().flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') && name.ends_with(".part") && e.file_type().is_ok_and(|t| t.is_file()) { let _ = std::fs::remove_file(e.path()); }
        }
        let rate = lock(&sh.persist).disk.clone();
        let reserved_ids = HashSet::new();
        let space = disk(&dir);
        let (index_tx, index_rx) = std::sync::mpsc::sync_channel(INDEX_WAITING);
        let c = Arc::new(Clips { sh, dir, jobs: Mutex::new(Vec::new()), building: Mutex::new(Vec::new()), files: Mutex::new(FileCache::default()), extra_files: Mutex::new(Vec::new()), write_rate: Mutex::new(rate), closing: AtomicBool::new(false), max_parts: AtomicUsize::new(MAX_PARTS), part_wire: AtomicU64::new(PART_WIRE), saved: AtomicU64::new(0), failed_ids: Mutex::new(Vec::new()), reserved_ids: Mutex::new(reserved_ids), space: Mutex::new(space), unsaved: AtomicU64::new(0), index_tx, index_pending: Mutex::new(HashSet::new()), finalizers_waiting: Mutex::new(0), #[cfg(test)] index_count: AtomicU64::new(0), #[cfg(test)] index_queued: AtomicU64::new(0), #[cfg(test)] index_done: Mutex::new(None), #[cfg(test)] finalizer_hook: Mutex::new(None), #[cfg(test)] test_space: Mutex::new(None), #[cfg(test)] test_archive: Mutex::new(None), #[cfg(test)] test_now: Mutex::new(None), #[cfg(test)] shutdown_started: Mutex::new(None) });
        c.recover_open();
        let weak = Arc::downgrade(&c);
        std::thread::spawn(move || {
            while let Ok(path) = index_rx.recv() {
                let Some(c) = weak.upgrade() else { break };
                #[cfg(test)]
                c.index_queued.fetch_sub(1, Relaxed);
                let _permit = loop {
                    if let Some(p) = c.try_index_heavy() { break p; }
                    std::thread::sleep(Duration::from_millis(10));
                };
                #[cfg(test)]
                c.index_count.fetch_add(1, Relaxed);
                let result = c.index_file(&path);
                let value = result.unwrap_or_else(|e| {
                    let mut m = c.indexing_info(&path);
                    m["status"] = json!("unreadable");
                    m["message"] = json!(e);
                    m
                });
                {
                    let mut files = lock(&c.files);
                    files.insert(path.clone(), value);
                    lock(&c.index_pending).remove(&path);
                }
                #[cfg(test)]
                if let Some(tx) = &*lock(&c.index_done) { let _ = tx.send(path); }
                c.sh.lists_changed();
            }
        });
        c
    }

    /// Clips left `open` by a crash or power loss are rebuilt from what their parts hold (the SDK's recovery reader)
    /// and listed as recovered.
    fn recover_open(&self) {
        for (path, mut m) in self.scan() {
            if m["status"] != "open" {
                continue;
            }
            let mut t = Tally::default();
            let mut parts = Vec::new();
            let mut all_loaded = true;
            for mut p in m["parts"].as_array().cloned().unwrap_or_default() {
                if !p.is_object() { p = json!({ "original": p }); }
                let loaded = self.resolve_part(&m, &p).and_then(|path| load_part(&path));
                match loaded {
                    Ok(seg) => {
                        for k in 0..seg.pk.len() { t.add(seg.packet(k)); }
                        p["recovery_status"] = json!("loaded");
                        p["t0_us"] = json!(seg.t0);
                        p["t1_us"] = json!(seg.t1);
                        p["wire_bytes"] = json!(seg.bytes.len());
                        p["packets"] = json!(seg.pk.len());
                        p["bytes"] = json!(self.resolve_part(&m, &p).ok().and_then(|f| std::fs::metadata(f).ok()).map_or(0, |x| x.len()));
                    }
                    Err(_) => {
                        all_loaded = false;
                        p["recovery_status"] = json!("unreadable");
                        p["recovery_error"] = json!("This archive part could not be read.");
                    }
                }
                parts.push(p);
            }
            if all_loaded && t.events == 0 {
                for p in &parts {
                    if let Ok(f) = self.resolve_part(&m, p) { let _ = std::fs::remove_file(f); }
                }
                let _ = std::fs::remove_file(&path);
                continue;
            }
            let t0 = t.t0.unwrap_or(0);
            let bytes: u64 = parts.iter().map(|p| p["bytes"].as_u64().unwrap_or(0)).sum();
            let mut ledger = t.json();
            ledger["state"] = json!("lossy");
            ledger["summary"] = json!("Recovered: the recording was cut off (crash or power loss); its end may be missing.");
            m["status"] = json!(if all_loaded { "recovered" } else { "recovered-incomplete" });
            m["parts"] = json!(parts);
            m["t0_us"] = json!(t0);
            m["t1_us"] = json!(t.t1);
            m["dur_us"] = json!((t.t1 - t0).max(1));
            m["events"] = json!(t.events);
            m["on_events"] = json!(t.on);
            m["bytes"] = json!(bytes);
            m["bytes_per_event"] = json!(bytes as f64 / t.events.max(1) as f64);
            m["ledger"] = ledger;
            m["rate"] = json!({ "bin_us": BIN_US, "ev_s": t.bins.iter().map(|&n| n as u64 * 10).collect::<Vec<_>>() });
            if let Some(id) = m["id"].as_str().map(str::to_string) {
                let mut cur = PacketCursor::new(self.parts(&m));
                if render_thumb(&mut cur, t0 + (t.t1 - t0) / 2, &self.dir.join(format!("{id}.png"))).is_ok() {
                    m["thumb"] = json!(format!("{id}.png"));
                }
            }
            let _ = write_json(&path, &m);
        }
    }

    fn scan(&self) -> Vec<(PathBuf, Value)> {
        let mut v = Vec::new();
        for e in std::fs::read_dir(&self.dir).into_iter().flatten().flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let Some(id) = name.strip_suffix(".json") else { continue };
            if !valid_id('c', id) {
                continue;
            }
            if let Some(m) = crate::files::read(&self.dir, &e.path(), crate::files::META_MAX).ok().and_then(|s| serde_json::from_slice::<Value>(&s).ok()) {
                if m["id"] == id {
                    v.push((e.path(), m));
                }
            }
        }
        v
    }

    /// Every clip (newest first) and every file offered (the opened file, every file in `<data>/imports/`).
    pub fn list(&self) -> Vec<Value> {
        // a clip still recording or being finalized is listed once, from its job
        let busy: Vec<String> = lock(&self.jobs).iter().map(|j| j.id.clone()).chain(lock(&self.building).iter().cloned()).collect();
        let mut v: Vec<Value> = self.scan().into_iter().filter(|(_, m)| !(m["status"] == "open" && busy.iter().any(|b| m["id"] == b.as_str()))).map(|(_, mut m)| {
            thin_rate(&mut m, 240);
            m
        }).collect();
        v.sort_by(|a, b| b["id"].as_str().cmp(&a["id"].as_str()));
        for j in lock(&self.jobs).iter() {
            v.insert(0, j.listing.clone());
        }
        for f in self.files() {
            v.push(f);
        }
        v
    }

    fn files(&self) -> Vec<Value> {
        let mut paths: Vec<PathBuf> = lock(&self.extra_files).clone();
        for e in std::fs::read_dir(self.sh.data_dir.join("imports")).into_iter().flatten().flatten() {
            if e.file_name().to_str().is_some_and(|n| !n.starts_with('.')) && e.path().is_file() {
                paths.push(e.path());
            }
        }
        paths.sort();
        paths.dedup();
        paths.iter().filter_map(|p| self.file_info(p)).collect()
    }

    fn indexing_info(&self, p: &Path) -> Value {
        json!({ "id": file_id(p), "name": p.file_name().map(|n| n.to_string_lossy().into_owned()),
            "kind": "file", "status": "indexing", "format": "raw", "path": p.display().to_string(),
            "wall_ms": null, "t0_us": null, "t1_us": null, "dur_us": null, "events": null,
            "on_events": null, "peak_ev_s": null, "peak_at_us": null, "bytes": null,
            "geometry": null, "rate": null, "ledger": null, "thumb": null })
    }

    /// Cold reads insert one cached placeholder; only the single worker indexes and renders.
    fn file_info(&self, p: &Path) -> Option<Value> {
        self.open_import(p).ok()?;
        let mut files = lock(&self.files);
        let m = files.get(p).unwrap_or_else(|| self.indexing_info(p));
        files.insert(p.to_path_buf(), m.clone());
        if m["status"] == "indexing" {
            let mut pending = lock(&self.index_pending);
            if !pending.contains(p) {
                #[cfg(test)]
                self.index_queued.fetch_add(1, Relaxed);
                if self.index_tx.try_send(p.to_path_buf()).is_ok() {
                    pending.insert(p.to_path_buf());
                } else {
                    #[cfg(test)]
                    self.index_queued.fetch_sub(1, Relaxed);
                }
            }
        }
        Some(m)
    }

    fn try_index_heavy(&self) -> Option<tokio::sync::OwnedSemaphorePermit> {
        // Registration and the worker's check/acquire share this lock: there is no check/acquire race.
        let waiting = lock(&self.finalizers_waiting);
        if *waiting != 0 { return None; }
        self.sh.heavy.clone().try_acquire_owned().ok()
    }

    pub fn open_import(&self, path: &Path) -> std::io::Result<File> {
        let extra = lock(&self.extra_files).iter().any(|p| p == path);
        let root = if extra { path.parent().unwrap_or(Path::new("." )).to_path_buf() }
            else { self.sh.data_dir.join("imports") };
        crate::files::open_regular(&root, path)
    }

    fn index_file(&self, path: &Path) -> Result<Value, String> {
        let file = self.open_import(path).map_err(|e| e.to_string())?;
        let pinned = crate::files::pinned_path(&file, path);
        let cur = FileCursor::open(&pinned)?;
        Ok(self.indexed_info(path, cur))
    }

    /// Import validation and metadata generation share the caller's heavy permit.
    pub fn publish_import(&self, tmp: &Path, dest: &Path) -> Result<Value, String> {
        let file = crate::files::open_regular(&self.sh.data_dir.join("imports"), tmp).map_err(|e| e.to_string())?;
        let pinned = crate::files::pinned_path(&file, tmp);
        let cur = FileCursor::open(&pinned)?;
        std::fs::hard_link(tmp, dest).map_err(|e| e.to_string())?;
        let m = self.indexed_info(dest, cur);
        lock(&self.files).insert(dest.to_path_buf(), m.clone());
        Ok(m)
    }

    fn indexed_info(&self, p: &Path, c: FileCursor) -> Value {
        let (t0, t1) = c.span();
        let (peak_i, peak) = c.rate().iter().enumerate().max_by_key(|x| x.1).map_or((0, 0), |(i, &n)| (i, n));
        let id = file_id(p);
        let md = std::fs::metadata(p).ok();
        let wall = md.as_ref().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_millis() as u64);
        let mut m = json!({
            "id": id, "name": p.file_name().map(|n| n.to_string_lossy().into_owned()), "kind": "file", "status": "complete", "format": c.format(),
            "path": p.display().to_string(), "wall_ms": wall, "t0_us": t0, "t1_us": t1, "dur_us": t1 - t0, "events": c.events(),
            "on_events": c.on_rate().iter().map(|&x| x as u64).sum::<u64>(), "peak_ev_s": peak as u64 * 10, "peak_at_us": peak_i as i64 * BIN_US + BIN_US / 2,
            "bytes": md.map_or(0, |m| m.len()), "geometry": [c.geometry().0, c.geometry().1],
            "rate": { "bin_us": BIN_US, "ev_s": c.rate().iter().map(|&n| n as u64 * 10).collect::<Vec<_>>() },
            "ledger": { "state": if c.holes() > 0 { "lossy" } else { "clean" }, "summary": if c.holes() > 0 { format!("The file has {} holes in sensor time.", c.holes()) } else { "Nothing lost: the file marks no loss.".to_string() } },
            "thumb": format!("{id}.png"),
        });
        let thumb = self.dir.join(format!("{id}.png"));
        if !thumb.exists() {
            let mut cur: Box<dyn Cursor> = Box::new(c);
            let _ = render_thumb(cur.as_mut(), t0 + peak_i as i64 * BIN_US + BIN_US / 2, &thumb);
        }
        thin_rate(&mut m, 2000);
        m
    }

    pub fn file_path(&self, id: &str) -> Option<PathBuf> {
        if !valid_file_id(id) {
            return None;
        }
        let mut all: Vec<PathBuf> = lock(&self.extra_files).clone();
        all.extend(std::fs::read_dir(self.sh.data_dir.join("imports")).into_iter().flatten().flatten().map(|e| e.path()));
        all.into_iter().find(|p| file_id(p) == id && self.open_import(p).is_ok())
    }

    pub fn get(&self, id: &str) -> Option<Value> {
        if valid_file_id(id) {
            let p = self.file_path(id)?;
            return self.file_info(&p);
        }
        if !valid_id('c', id) {
            return None;
        }
        if self.busy(id) { return None; }
        let path = self.dir.join(format!("{id}.json"));
        let m: Value = serde_json::from_slice(&crate::files::read(&self.dir, &path, crate::files::META_MAX).ok()?).ok()?;
        (m["id"] == id && m["status"] != "open").then_some(m)
    }

    fn busy(&self, id: &str) -> bool {
        lock(&self.jobs).iter().any(|j| j.id == id) || lock(&self.building).iter().any(|b| b == id)
    }

    /// Every archive consumer uses this ownership and path check, including recovery.
    pub fn resolve_part(&self, m: &Value, p: &Value) -> Result<PathBuf, String> {
        let id = m["id"].as_str().filter(|id| valid_id('c', id)).ok_or("This clip has invalid metadata.")?;
        let f = p["file"].as_str().filter(|f| part_name_ok(f) && f.starts_with(&format!("{id}."))).ok_or("This clip has an invalid archive part name.")?;
        let path = self.dir.join(f);
        if std::fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_symlink() || !m.is_file()) {
            return Err("This clip has an invalid archive part path.".into());
        }
        Ok(path)
    }

    pub fn parts(&self, m: &Value) -> Vec<PartRef> {
        m["parts"].as_array().into_iter().flatten().map(|p| PartRef {
            path: self.resolve_part(m, p).ok(),
            t0: p["t0_us"].as_i64().unwrap_or(0),
            t1: p["t1_us"].as_i64().unwrap_or(0),
            seg: None,
        }).collect()
    }

    pub fn delete(&self, id: &str) -> Result<(), String> {
        if !valid_id('c', id) {
            return Err(if valid_file_id(id) && self.file_path(id).is_some() { DELETE_FILE } else { DELETE_MISSING }.into());
        }
        if self.busy(id) {
            return Err(DELETE_WRITING.into());
        }
        let m = self.get(id).ok_or(DELETE_MISSING)?;
        let paths = m["parts"].as_array().into_iter().flatten().map(|p| self.resolve_part(&m, p)).collect::<Result<Vec<_>, _>>()?;
        for path in paths { let _ = std::fs::remove_file(path); }
        let _ = std::fs::remove_file(self.dir.join(format!("{id}.png")));
        std::fs::remove_file(self.dir.join(format!("{id}.json"))).map_err(|e| if e.kind() == std::io::ErrorKind::NotFound { DELETE_MISSING.into() } else { e.to_string() })?;
        if m["kind"] == "motion" {
            if let Some(snap) = m["snap_id"].as_str() { crate::snap::delete(&self.sh, snap); }
        }
        self.sh.lists_changed();
        Ok(())
    }

    /// Bytes of every archive part and thumbnail.
    pub fn used_bytes(&self) -> u64 {
        std::fs::read_dir(&self.dir).into_iter().flatten().flatten().filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum()
    }

    pub fn active(&self) -> Vec<Value> {
        lock(&self.jobs).iter().map(|j| {
            let mut status = j.status.clone();
            status["state"] = json!(if j.stop_at.is_some() { "stopping" } else { "recording" });
            status["elapsed_ms"] = json!(j.started.elapsed().as_millis() as u64);
            status
        }).collect()
    }

    /// Free bytes of the volume holding `p`; the test-only capacity input replaces the reading in tests.
    pub fn free_bytes(&self, p: &Path) -> Option<u64> {
        let space = disk(p);
        #[cfg(test)]
        let space = (*lock(&self.test_space)).or(space);
        space.map(|d| d.0)
    }

    fn floor_ok(&self) -> Result<(), String> {
        let space = disk(&self.dir);
        #[cfg(test)]
        let space = (*lock(&self.test_space)).or(space);
        *lock(&self.space) = space;
        Self::check_floor(space)
    }

    fn cached_floor_ok(&self) -> Result<(), String> {
        let space = *lock(&self.space);
        #[cfg(test)]
        let space = (*lock(&self.test_space)).or(space);
        Self::check_floor(space)
    }

    pub(crate) fn check_floor(space: Option<(u64, u64)>) -> Result<(), String> {
        if let Some((free, total)) = space {
            let floor = (5u64 << 30).min(total / 10);
            if free < floor {
                return Err(format!("The disk is full: {:.1} GB free is below the {:.1} GB floor. Delete recordings first.", free as f64 / 1e9, floor as f64 / 1e9));
            }
        }
        Ok(())
    }

    /// Starts a recording at sensor time `start_t` (a motion clip from its pre-roll), or Save last when `stop_t`
    /// is given at once.
    pub fn start(&self, kind: Kind, start_t: i64, stop_t: Option<i64>, trigger: Option<Value>) -> Result<String, String> {
        if self.closing.load(Relaxed) { return Err("Studio is closing, so a recording cannot start.".into()); }
        if !self.sh.live {
            return Err("This needs the live camera.".into());
        }
        if lock(&self.sh.contract).is_none() {
            return Err("The camera has not started yet.".into());
        }
        self.cached_floor_ok()?;
        if self.closing.load(Relaxed) { return Err("Studio is closing, so a recording cannot start.".into()); }
        let (gen, history, last_n, loss_base) = {
            let mut r = lock(&self.sh.ring);
            r.close();
            let history: Vec<_> = r.since(0).into_iter().filter(|s| s.gen == r.gen && s.t1 >= start_t && stop_t.is_none_or(|t| s.t0 <= t)).collect();
            let bytes = history.iter().map(|s| s.bytes.len() as u64).sum::<u64>();
            if bytes > r.max_bytes { return Err("The requested history exceeds the replay buffer memory limit.".into()); }
            let first = history.first().map_or_else(|| r.since(0).last().map_or(0, |s| s.n), |s| s.n.saturating_sub(1));
            (r.gen, history, first, r.loss_at(r.gen, start_t))
        };
        let sensor = lock(&self.sh.noise).clip_meta();
        let mut jobs = lock(&self.jobs);
        let refused = if self.closing.load(Relaxed) { Some("Studio is closing, so a recording cannot start.") }
            else if kind == Kind::Manual && jobs.iter().any(|j| j.kind == Kind::Manual && j.stop_at.is_none()) { Some("A recording is already running.") }
            else if jobs.len() + lock(&self.building).len() >= 3 { Some("Studio is busy with other recordings.") }
            else { None };
        if let Some(e) = refused {
            return Err(e.into());
        }
        // The writer owns filesystem admission. Reservations cover running and finalizing jobs only; exclusive creation checks disk collisions.
        let id = loop {
            let n = self.sh.n.fetch_add(1, Relaxed).wrapping_add(1);
            let id = new_id('c', n);
            if lock(&self.reserved_ids).insert(id.clone()) { break id; }
        };
        let (_, stamp) = utc(std::time::SystemTime::now());
        let name = match kind {
            Kind::Manual => format!("rec_{stamp}"),
            Kind::Motion => format!("motion_{stamp}"),
            Kind::Last => format!("last{}_{stamp}", stop_t.map_or(0, |s| ((s - start_t) as f64 / 1e6).round() as i64)),
        };
        let job = Job {
            id: id.clone(),
            name: name.clone(),
            kind,
            gen,
            start_t,
            stop_t,
            stop_at: stop_t.map(|_| self.now()),
            last_n,
            parts: Vec::new(),
            tally: Tally { loss_base, frame_loss_start_unknown: loss_base.is_none(), ..Tally::default() },
            ctrl_seqs: HashSet::new(),
            created_utc: crate::engine::now_utc(),
            wall_ms: unix_ms(),
            clamped_us: 0,
            lost_seqs: 0,
            dropped_packets: 0,
            evicted_segs: 0,
            uncertain: 0,
            seen_t1: i64::MIN,
            boundary_seen: false,
            camera_lost: false,
            tail_incomplete: false,
            gap_after: Some(last_n),
            history_end_n: history.last().map_or(last_n, |s| s.n),
            history,
            trigger,
            snap: None,
            error: None,
            started: self.now(),
            sensor,
            manifest_created: false,
            first_seq: None,
            last_seq: None,
            scanned_seq: 0,
            prev_clip: None,
            next_clip: None,
            chain_index: 1,
            chain_name: name.clone(),
            rolled_at: None,
        };
        jobs.push(control_for(job));
        self.sh.lists_changed();
        Ok(id)
    }

    /// Ends a recording at sensor time `stop_t`; packets still in flight are taken for a short grace time.
    pub fn stop(&self, id: Option<&str>, stop_t: i64, snap: Option<Arc<crate::engine::Frame>>, trigger: Option<Value>) -> Option<String> {
        let mut jobs = lock(&self.jobs);
        let j = jobs.iter_mut().find(|j| j.stop_at.is_none() && id.map_or(j.kind == Kind::Manual, |i| j.id == i))?;
        j.stop_t = Some(stop_t);
        j.stop_at = Some(self.now());
        if snap.is_some() {
            j.snap = snap;
        }
        if trigger.is_some() {
            j.trigger = trigger;
        }
        Some(j.id.clone())
    }

    /// Ends every running recording at the newest data and waits (8 s at most) until all are saved. Reports how many
    /// were saved and how many were not (still running or finalizing at the deadline, cancelled, or failed).
    pub fn unfinished_ids(&self) -> Vec<String> {
        let jobs = lock(&self.jobs);
        let building = lock(&self.building);
        let mut ids: Vec<_> = jobs.iter().map(|j| j.id.clone()).chain(building.iter().cloned()).chain(lock(&self.failed_ids).iter().cloned()).collect();
        ids.sort();
        ids.dedup();
        ids
    }

    pub fn shutdown(&self) -> (u64, u64) {
        self.closing.store(true, Relaxed);
        let end = self.now() + Duration::from_secs(8);
        let saved_before = self.saved.load(Relaxed);
        #[cfg(test)]
        if let Some(started) = lock(&self.shutdown_started).take() { started.send(()).unwrap(); }
        loop {
            let (remaining, saved, unsaved) = {
                let mut jobs = lock(&self.jobs);
                for j in jobs.iter_mut() {
                    j.stop_at.get_or_insert_with(|| self.now());
                }
                // A finalizer counts its outcome while holding the building lock, so this read is consistent.
                let building = lock(&self.building);
                (jobs.len() + building.len(), self.saved.load(Relaxed) - saved_before, self.unsaved.load(Relaxed))
            };
            if remaining == 0 || self.now() >= end {
                let not_saved = remaining as u64 + unsaved;
                eprintln!("stopping: {saved} recordings saved, {not_saved} recordings not saved ({remaining} still running or finalizing, {unsaved} cancelled or failed)");
                if not_saved > 0 { eprintln!("unfinished recordings: {}", self.unfinished_ids().join(", ")); }
                return (saved, not_saved);
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// A finalizer's end: its outcome is counted before its building marker goes, under one lock hold.
    fn finish_building(&self, id: &str, saved: bool) {
        let mut building = lock(&self.building);
        (if saved { &self.saved } else { &self.unsaved }).fetch_add(1, Relaxed);
        if !saved {
            let mut failed = lock(&self.failed_ids);
            failed.push(id.to_string());
            let excess = failed.len().saturating_sub(256);
            failed.drain(..excess);
        }
        lock(&self.reserved_ids).remove(id);
        self.sh.sensor_release(id);
        building.retain(|b| b != id);
    }

    /// The writer owns all archive state. The control lock never covers disk I/O.
    pub fn run(self: Arc<Self>) {
        let mut checked = self.now();
        let mut owned: Vec<Job> = Vec::new();
        loop {
            std::thread::sleep(Duration::from_millis(50));
            if self.now().saturating_duration_since(checked) >= Duration::from_secs(2) {
                checked = self.now();
                self.rotate();
            }
            self.writer_step(&mut owned, |job| {
                let me = self.clone();
                std::thread::spawn(move || me.finalize(job));
            });
        }
    }

    fn writer_step(&self, owned: &mut Vec<Job>, mut finish: impl FnMut(Job)) {
        {
            let mut controls = lock(&self.jobs);
            for c in controls.iter_mut() {
                if let Some(j) = c.pending.take() { owned.push(j); }
                if let Some(j) = owned.iter_mut().find(|j| j.id == c.id) {
                    if c.stop_at.is_some() && j.stop_at.is_none() {
                        j.stop_t = c.stop_t;
                        j.stop_at = c.stop_at;
                    }
                    if c.snap.is_some() { j.snap = c.snap.take(); }
                    if c.trigger.is_some() { j.trigger = c.trigger.take(); }
                    if self.closing.load(Relaxed) { j.stop_at.get_or_insert_with(|| self.now()); }
                }
            }
        }
        let floor = self.floor_ok(); // refresh admission's cached reading even while no recording is active
        if owned.is_empty() { return; }
        let (segs, end, backlog_max, last_packet, gen, ctrl) = {
            let mut r = lock(&self.sh.ring);
            // Publish the open tail even without more traffic, including terminal evidence.
            r.close();
            let after = owned.iter().map(|j| j.last_n).min().unwrap_or(0);
            { let (segs, end) = r.offer(after); (segs, end, BACKLOG.min(r.max_bytes / 2), r.last_packet, r.gen, r.ctrl.clone()) }
        };
        let contract = *lock(&self.sh.contract);
        let mut k = 0;
        while k < owned.len() {
            let j = &mut owned[k];
            if self.advance(j, &segs, contract.as_ref(), &ctrl, backlog_max, last_packet, gen, floor.as_ref().err(), end) {
                let mut job = owned.remove(k);
                let next = job.rolled_at.map(|t| self.successor(&mut job, t));
                {
                    let mut controls = lock(&self.jobs);
                    lock(&self.building).push(job.id.clone());
                    controls.retain(|c| c.id != job.id);
                    controls.extend(next.map(control_for));
                }
                finish(job);
            } else {
                let (status, listing) = job_status(j);
                if let Some(c) = lock(&self.jobs).iter_mut().find(|c| c.id == j.id) {
                    c.status = status;
                    c.listing = listing;
                    if j.stop_at.is_some() { c.stop_at = j.stop_at; }
                }
                k += 1;
            }
        }
    }

    fn advance(&self, j: &mut Job, segs: &[Arc<Seg>], contract: Option<&unievent_contract::BackendContract<'static>>, ctrl: &[(u64, Vec<u8>)], backlog_max: u64, last_packet: Option<(u64, Instant)>, gen: u64, floor_error: Option<&String>, end: Option<EndBoundary>) -> bool {
        if gen > j.gen || last_packet.is_some_and(|(g, at)| g == j.gen && self.now().saturating_duration_since(at) >= Duration::from_secs(3)) || last_packet.is_none() && self.now().saturating_duration_since(j.started) >= Duration::from_secs(3) {
            j.camera_lost = true;
            j.stop_at.get_or_insert_with(|| self.now());
        }
        if self.closing.load(Relaxed) && j.stop_t.is_none() {
            j.stop_t = Some(lock(&self.sh.live_stats).t_newest_us);
        }
        if let Some(e) = floor_error {
            j.error.get_or_insert_with(|| e.clone());
            j.tail_incomplete = true;
            j.stop_at.get_or_insert_with(|| self.now());
        }
        let mut caught_up = true;
        if j.error.is_none() {
            let mut offered = std::mem::take(&mut j.history);
            offered.extend(segs.iter().filter(|s| s.n > j.last_n).cloned());
            offered.sort_by_key(|s| s.n);
            offered.dedup_by_key(|s| s.n);
            match self.write(j, &offered, contract, ctrl, backlog_max) {
                Ok(c) => caught_up = c,
                Err(e) => {
                    j.error = Some(e);
                    j.tail_incomplete = true;
                    j.stop_at.get_or_insert_with(|| self.now());
                }
            }
            j.history = offered.into_iter().filter(|s| s.n > j.last_n && s.n <= j.history_end_n).collect();
            if j.rolled_at.is_some() && j.error.is_none() {
                return true;
            }
        }
        let waited = j.stop_at.map_or(Duration::ZERO, |s| self.now().saturating_duration_since(s));
        let acknowledged = j.boundary_seen || end.is_some_and(|e| e.gen == j.gen && j.last_n >= e.segment && j.scanned_seq >= e.seq && j.error.is_none() && j.dropped_packets == 0);
        let timed_out = waited >= Duration::from_secs(3);
        let done = j.stop_at.is_some() && (j.error.is_some() || caught_up && (acknowledged && waited >= Duration::from_millis(400) || j.camera_lost || timed_out));
        if done {
            j.tail_incomplete |= !acknowledged;
            if !caught_up || j.error.is_some() {
                let mut remainder = j.history.clone();
                remainder.extend(segs.iter().filter(|s| s.n > j.last_n).cloned());
                remainder.sort_by_key(|s| s.n);
                remainder.dedup_by_key(|s| s.n);
                j.dropped_packets += remainder.iter().filter(|s| s.gen == j.gen && s.t1 >= j.start_t && j.stop_t.is_none_or(|t| s.t0 <= t)).map(|s| s.pk.len() as u64).sum::<u64>();
            }
        }
        done
    }

    fn write(&self, j: &mut Job, segs: &[Arc<Seg>], contract: Option<&unievent_contract::BackendContract<'static>>, ctrl: &[(u64, Vec<u8>)], backlog_max: u64) -> Result<bool, String> {
        let after = j.last_n;
        let backlog: u64 = segs.iter().filter(|s| s.n > after && s.n > j.history_end_n).map(|s| s.bytes.len() as u64).sum();
        // Bound work per pass while retained admission history survives ring eviction.
        let mut wrote = 0u64;
        for s in segs.iter().filter(|s| s.n > after) {
            self.floor_ok()?;
            if wrote >= WRITE_STEP {
                return Ok(false);
            }
            if s.gen < j.gen {
                j.last_n = s.n;
                continue;
            }
            if s.gen > j.gen {
                j.last_n = s.n;
                j.camera_lost = true;
                j.stop_at.get_or_insert_with(|| self.now());
                continue;
            }
            j.scanned_seq = j.scanned_seq.max(s.pk.last().map_or(0, |p| p.seq));
            j.seen_t1 = j.seen_t1.max(s.t1);
            if j.stop_t.is_some_and(|st| s.pk.iter().any(|p| p.kind == 1 && p.lo > st)) { j.boundary_seen = true; }
            if s.t1 < j.start_t || j.stop_t.is_some_and(|st| s.t0 > st) {
                j.gap_after = None;
                j.last_n = s.n;
                continue;
            }
            // a manual recording that holds its part limit and needs another part goes on in a new clip, from this segment
            if j.kind == Kind::Manual && j.stop_at.is_none() && !self.closing.load(Relaxed)
                && j.parts.len() >= self.max_parts.load(Relaxed) && j.parts.last().is_some_and(|pt| pt.wire >= self.part_wire.load(Relaxed)) {
                j.rolled_at = Some(s.pk.iter().filter(|p| p.kind == 1).map(|p| p.lo).min().unwrap_or(s.t0).max(j.start_t));
                return Ok(true);
            }
            if let Some(n) = j.gap_after {
                if s.n > n.saturating_add(1) { j.evicted_segs += s.n - n - 1; }
            }
            j.gap_after = Some(s.n);
            j.last_n = s.n;
            if j.tally.packets == 0 && s.t0 > j.start_t && j.clamped_us == 0  {
                j.clamped_us = s.t0 - j.start_t;
            }
            if backlog > backlog_max && j.tally.packets > 0 && s.n > j.history_end_n {
                j.dropped_packets += s.pk.len() as u64;
                continue;
            }
            j.lost_seqs += s.lost.iter().map(|(a, b)| b - a + 1).sum::<u64>();
            j.uncertain += s.uncertain as u64;
            for (k, p) in s.pk.iter().enumerate() {
                // control records (Clock, Config) go into every part; data and the records that carry loss evidence or
                // the End only inside the span, so evidence after the stop never counts against the clip
                if p.hi < j.start_t && p.kind == 1 || j.stop_t.is_some_and(|st| p.lo > st && (p.kind == 1 || p.kind == 4)) {
                    continue;
                }
                if j.ctrl_seqs.contains(&p.seq) {
                    continue;
                }
                if j.parts.last().is_none_or(|pt| pt.wire >= self.part_wire.load(Relaxed)) {
                    self.open_part(j, contract.ok_or("The camera contract is missing.")?, ctrl)?;
                }
                let wire = s.packet(k);
                let part = j.parts.last_mut().expect("open part");
                let rec = part.rec.as_mut().expect("open recorder");
                rec.packet(wire, p.arr_ns).map_err(|e| format!("{e:?}"))?;
                j.tally.add(wire);
                wrote += wire.len() as u64;
                part.wire += wire.len() as u64;
                part.packets += 1;
                if p.kind == 1 {
                    if j.first_seq.is_none() {
                        // the sensor history from this packet on stays until the clip ends (state.rs sensor_note)
                        self.sh.sensor_hold(&j.id, j.gen, p.seq);
                    }
                    j.first_seq.get_or_insert(p.seq);
                    j.last_seq = Some(p.seq);
                    if part.t0 == i64::MIN {
                        part.t0 = p.lo;
                    }
                    part.t1 = part.t1.max(p.hi);
                }
                part.bytes = rec.storage_len();
            }
        }
        Ok(true)
    }

    /// The recording that goes on where `j` stopped, at the part bound: a new clip, linked both ways, that takes the
    /// segments from `j.last_n` on, so no packet falls between the two. Its frame-loss count starts from the ring's.
    fn successor(&self, j: &mut Job, start_t: i64) -> Job {
        let id = loop {
            let n = self.sh.n.fetch_add(1, Relaxed).wrapping_add(1);
            let id = new_id('c', n);
            if lock(&self.reserved_ids).insert(id.clone()) { break id; }
        };
        let loss_base = lock(&self.sh.ring).loss_at(j.gen, start_t);
        let index = j.chain_index + 1;
        let name = format!("{}_{index}", j.chain_name);
        j.next_clip = Some(id.clone());
        // the sensor history from the old clip's last packet on stays until the new clip's first packet holds its own
        if let Some(seq) = j.last_seq { self.sh.sensor_hold(&id, j.gen, seq); }
        self.sh.event("info", "record_rollover", &format!("{} reached {} parts, so the recording goes on in {name}.", j.name, j.parts.len()), json!({ "ref": { "clip": id } }));
        Job {
            id: id.clone(), name, kind: j.kind, gen: j.gen, start_t, stop_t: None, stop_at: None, last_n: j.last_n,
            parts: Vec::new(), tally: Tally { loss_base, frame_loss_start_unknown: loss_base.is_none(), ..Tally::default() },
            ctrl_seqs: HashSet::new(), created_utc: crate::engine::now_utc(), wall_ms: unix_ms(), clamped_us: 0, lost_seqs: 0,
            dropped_packets: 0, evicted_segs: 0, uncertain: 0, seen_t1: i64::MIN, boundary_seen: false, camera_lost: false,
            tail_incomplete: false, history: Vec::new(), history_end_n: j.last_n, gap_after: Some(j.last_n), trigger: None, snap: None,
            error: None, started: self.now(), sensor: lock(&self.sh.noise).clip_meta(), manifest_created: false,
            first_seq: None, last_seq: None, scanned_seq: 0, prev_clip: Some(j.id.clone()), next_clip: None, chain_index: index,
            chain_name: j.chain_name.clone(), rolled_at: None,
        }
    }

    fn ensure_manifest(&self, j: &mut Job) -> Result<(), String> {
        if j.manifest_created { return Ok(()); }
        let path = self.dir.join(format!("{}.json", j.id));
        let mut f = OpenOptions::new().write(true).create_new(true).open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let m = json!({"schema":1,"id":j.id,"name":j.name,"kind":j.kind.name(),"status":"open","parts":[],"camera_gen":j.gen});
        f.write_all(m.to_string().as_bytes()).map_err(|e| e.to_string())?;
        j.manifest_created = true;
        Ok(())
    }

    fn open_part(&self, j: &mut Job, contract: &unievent_contract::BackendContract<'static>, ctrl: &[(u64, Vec<u8>)]) -> Result<(), String> {
        self.ensure_manifest(j)?;
        if let Some(p) = j.parts.last_mut() {
            close_part(p)?;
        }
        // Exclusive creation never replaces a file; a name collision moves on to the next free part counter.
        let first = j.parts.last().map_or(0, |p| p.n) + 1;
        let (n, file, f) = (first..first + PART_TRIES).find_map(|n| {
            let file = format!("{}.p{n:03}.mcap", j.id);
            match OpenOptions::new().write(true).create_new(true).open(self.dir.join(&file)) {
                Ok(f) => Some(Ok((n, file, f))),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => None,
                Err(e) => Some(Err(format!("{file}: {e}"))),
            }
        }).unwrap_or_else(|| Err(format!("{}: no free archive file name after {PART_TRIES} tries.", j.id)))?;
        let s = Settings { storage: StorageDecl::default(), config: format!("studio clip {}", j.id), ..Settings::default() };
        let mut rid = [0u8; 16];
        let mut h = Fnv::default();
        h.add(file.as_bytes());
        rid[..8].copy_from_slice(&h.0.to_le_bytes());
        rid[8..].copy_from_slice(&unix_ms().to_le_bytes());
        let now_ns = self.sh.t0.elapsed().as_nanos() as u64;
        let real_ns = unix_ms() * 1_000_000;
        let path = self.dir.join(&file);
        #[cfg(test)]
        let opened = if let Some((storage, probe)) = *lock(&self.test_archive) {
            open_archive_with_probe(&path, f, Settings { storage, ..s }, rid, real_ns, now_ns, contract, || Ok(probe))
        } else {
            open_archive(&path, f, s, rid, real_ns, now_ns, contract)
        };
        #[cfg(not(test))]
        let opened = open_archive(&path, f, s, rid, real_ns, now_ns, contract);
        let mut rec = opened.map_err(|e| format!("{file}: {e}"))?;
        // the boot's Clock and Config records, so every part decodes on its own
        for (g, w) in ctrl {
            if *g == j.gen {
                if let Ok(p) = Packet::decode(w) {
                    if rec.packet(w, now_ns).is_ok() {
                        j.ctrl_seqs.insert(p.seq);
                        j.tally.add(w);
                    }
                }
            }
        }
        j.parts.push(Part { n, file, rec: Some(rec), t0: i64::MIN, t1: i64::MIN, wire: 0, packets: 0, bytes: 0 });
        // an open manifest, so a recording cut by a crash or power loss is still found and recovered
        let parts: Vec<Value> = j.parts.iter().map(|p| json!({ "n": p.n, "file": p.file })).collect();
        let m = json!({ "schema": 1, "id": j.id, "name": j.name, "kind": j.kind.name(), "status": "open", "format": "archive", "created_utc": j.created_utc,
            "wall_ms": j.wall_ms, "camera_gen": j.gen, "first_seq": j.first_seq, "last_seq": j.last_seq, "parts": parts, "geometry": [320, 320], "source": { "kind": "live", "name": "GenX320" }, "trigger": j.trigger, "sensor": j.sensor,
            "chain": { "index": j.chain_index, "prev_clip": j.prev_clip } });
        write_json(&self.dir.join(format!("{}.json", j.id)), &m).map_err(|e| format!("{}.json: {e}", j.id))?;
        Ok(())
    }

    fn finalize(self: Arc<Self>, mut j: Job) {
        let mut err = j.error.clone();
        for p in j.parts.iter_mut() {
            if let Err(e) = close_part(p) {
                err.get_or_insert(e);
            }
        }
        let t = &j.tally;
        if j.parts.is_empty() || t.events == 0 {
            for p in &j.parts {
                let _ = std::fs::remove_file(self.dir.join(&p.file));
            }
            if j.manifest_created { let _ = std::fs::remove_file(self.dir.join(format!("{}.json", j.id))); }
            self.finish_building(&j.id, false);
            self.sh.event("warn", "record_cancelled", "The clip held no events, so nothing was saved.", json!({}));
            self.sh.lists_changed();
            return;
        }
        let t0 = t.t0.unwrap_or(0);
        let (peak_i, peak) = t.bins.iter().enumerate().max_by_key(|x| x.1).map_or((0, 0), |(i, &n)| (i, n));
        let bytes: u64 = j.parts.iter().map(|p| std::fs::metadata(self.dir.join(&p.file)).map_or(0, |m| m.len())).sum();
        let tail_short = if j.camera_lost { 0 } else { j.stop_t.map_or(0, |st| if j.seen_t1 == i64::MIN { 0 } else { (st - j.seen_t1).max(0) }) };
        let lossy = j.lost_seqs + j.dropped_packets + j.evicted_segs + j.uncertain > 0 || t.lost_frames > 0 || t.frame_loss_start_unknown || t.frame_loss_end_unknown || j.clamped_us > 0 || j.tail_incomplete || tail_short > 0 || err.is_some();
        let summary = if !lossy {
            "Clean: every packet of this span is in the archive.".to_string()
        } else {
            let mut s = Vec::new();
            if t.frame_loss_start_unknown { s.push("frame loss at the start is not confirmed (boundary evidence is unavailable)".into()); }
            if t.lost_frames > 0 { s.push(format!("{} sensor frames were missing at the receiver", t.lost_frames)); }
            if t.frame_loss_end_unknown { s.push("the camera stopped during the clip, so frame loss in its last frames is not confirmed".into()); }
            if j.clamped_us > 0 { s.push("the beginning of the requested span was missing".into()); }
            if j.tail_incomplete { s.push("the end may be missing (the end is not confirmed)".into()); }
            if j.lost_seqs > 0 {
                s.push(format!("{} packets were missing in the stream", j.lost_seqs));
            }
            if j.dropped_packets > 0 {
                s.push(format!("{} packets were dropped because the writer fell behind", j.dropped_packets));
            }
            if j.evicted_segs > 0 {
                s.push(format!("{} buffer segments left the replay buffer before they were written", j.evicted_segs));
            }
            if j.uncertain > 0 {
                s.push(format!("the stream ended {} times without proof that nothing was lost", j.uncertain));
            }
            if tail_short > 0 {
                s.push(format!("the stream stopped {:.2} s before the requested end", tail_short as f64 / 1e6));
            }
            if let Some(e) = &err {
                s.push(format!("the write failed: {e}"));
            }
            format!("Loss recorded: {}.", s.join(", "))
        };
        let mut ledger = t.json();
        ledger["state"] = json!(if lossy { "lossy" } else { "clean" });
        ledger["summary"] = json!(if j.camera_lost { format!("The recording ended because the camera was lost. {summary}") } else { summary });
        ledger["lost_seqs"] = json!(j.lost_seqs);
        ledger["dropped_packets"] = json!(j.dropped_packets);
        ledger["evicted_segments"] = json!(j.evicted_segs);
        ledger["uncertain"] = json!(j.uncertain);
        ledger["tail_short_us"] = json!(tail_short);
        ledger["tail_incomplete"] = json!(j.tail_incomplete);
        ledger["clamped_start_us"] = json!(j.clamped_us);
        let id = j.id.clone();
        // the sensor state the sensor confirmed in force at the clip's first packet, and each confirmed change up to
        // its last packet (never the state at finalization)
        let (sensor, sensor_changes) = match (j.first_seq, j.last_seq) {
            (Some(a), Some(b)) => self.sh.sensor_span(j.gen, a, b),
            _ => (Value::Null, Vec::new()),
        };
        let sensor = if sensor.is_null() { json!({ "mask_state": "unknown", "note": "The sensor state at the first packet is not known." }) } else { sensor };
        let thumb = self.dir.join(format!("{id}.png"));
        let parts: Vec<Value> = j.parts.iter().map(|p| part_entry(p, std::fs::metadata(self.dir.join(&p.file)).map_or(0, |m| m.len()))).collect();
        let mut m = json!({
            "schema": 1, "id": id, "name": j.name, "end": if j.camera_lost { "camera_lost" } else if j.rolled_at.is_some() { "rolled_over" } else { "stopped" }, "kind": j.kind.name(), "status": "complete", "format": "archive", "created_utc": j.created_utc, "wall_ms": j.wall_ms,
            "camera_gen": j.gen, "first_seq": j.first_seq, "last_seq": j.last_seq,
            "parts": parts, "t0_us": t0, "t1_us": t.t1, "dur_us": (t.t1 - t0).max(1), "events": t.events, "on_events": t.on,
            "peak_ev_s": peak as u64 * 10, "peak_at_us": peak_i as i64 * BIN_US + BIN_US / 2, "bytes": bytes, "geometry": [320, 320],
            "bytes_per_event": bytes as f64 / t.events.max(1) as f64,
            "source": { "kind": "live", "name": "GenX320" }, "ledger": ledger, "trigger": j.trigger, "thumb": format!("{id}.png"),
            "sensor": sensor, "sensor_changes": sensor_changes,
            "rate": { "bin_us": BIN_US, "ev_s": t.bins.iter().map(|&n| n as u64 * 10).collect::<Vec<_>>() },
            "record": { "zstd_level": 3, "part_wire_max_bytes": PART_WIRE, "seconds_to_write": j.started.elapsed().as_secs_f64() },
        });
        if j.prev_clip.is_some() || j.next_clip.is_some() {
            m["chain"] = json!({ "index": j.chain_index, "prev_clip": j.prev_clip, "next_clip": j.next_clip });
        }
        if self.floor_ok().is_ok() {
        let _permit = wait_heavy(&self);
        let mut cur = PacketCursor::new(self.parts(&m));
        let _ = render_thumb(&mut cur, t0 + peak_i as i64 * BIN_US + BIN_US / 2, &thumb);
        if let Some(f) = j.snap.take() {
            if let Ok(s) = crate::snap::save_frame(&self.sh, &f, &crate::snap::Theme::from_json(None), 3, "motion", Some(&id)) {
                m["snap_id"] = s["id"].clone();
            }
        }
        }
        let saved = write_json(&self.dir.join(format!("{id}.json")), &m);
        self.finish_building(&id, saved.is_ok() && err.is_none());
        if let Err(e) = saved {
            self.sh.event("error", "clip_meta", &format!("{}: the metadata could not be written ({e}). The archive parts are on the disk.", j.name), json!({ "ref": { "clip": id } }));
            self.sh.lists_changed();
            return;
        }
        let secs = (t.t1 - t0) as f64 / 1e6;
        let what = match j.kind {
            Kind::Motion => "Motion clip saved",
            Kind::Last => "Saved last part of the replay buffer",
            Kind::Manual => "Clip saved",
        };
        self.sh.event("info", "clip_saved", &format!("{what}: {}, {secs:.1} s, {} events{}.", j.name, t.events, if j.camera_lost { ", ended because the camera was lost" } else { "" }), json!({ "ref": { "clip": id } }));
        self.sh.lists_changed();
    }

    /// Motion clips go oldest first past the library cap (40 GB, or half the volume) or under the free floor.
    fn rotate(&self) {
        let Some((free, total)) = disk(&self.dir) else { return };
        let cap = (40u64 << 30).min(total / 2);
        let floor = (5u64 << 30).min(total / 10);
        let used = self.used_bytes();
        if used <= cap && free >= floor {
            return;
        }
        let mut motion: Vec<(String, u64)> = self.scan().into_iter().filter(|(_, m)| m["kind"] == "motion" && m["status"] != "open").filter_map(|(_, m)| Some((m["id"].as_str()?.to_string(), m["bytes"].as_u64().unwrap_or(0)))).collect();
        motion.sort();
        if let Some((id, _)) = motion.first() {
            if self.delete_rotated(id).is_ok() {
                self.sh.event("info", "rotation", "The oldest motion clip was deleted to keep the disk under its limits.", json!({}));
            }
        }
    }

    fn delete_rotated(&self, id: &str) -> Result<(), String> {
        self.delete(id)
    }

    /// Reads a clip back from its archive parts and compares its ledger with the one stored at record time.
    pub fn verify(&self, id: &str) -> Result<Value, String> {
        // RAW files have no clip ledger; refuse without scheduling an unnecessary file index.
        if valid_file_id(id) {
            return Err(if self.file_path(id).is_some() { VERIFY_UNSUPPORTED } else { DELETE_MISSING }.into());
        }
        let m = self.get(id).ok_or("That item no longer exists.")?;
        if m["kind"] == "file" { return Err(VERIFY_UNSUPPORTED.into()); }
        let t0 = Instant::now();
        let mut t = Tally::default();
        let mut parts = Vec::new();
        for p in self.parts(&m) {
            let path = p.path.ok_or("no part file")?;
            let s = load_part(&path)?;
            for k in 0..s.pk.len() {
                t.add(s.packet(k));
            }
            parts.push(json!({ "file": path.file_name().map(|n| n.to_string_lossy().into_owned()), "packets": s.pk.len() }));
        }
        let stored = &m["ledger"];
        let same = stored["packets"].as_u64() == Some(t.packets) && stored["events"].as_u64() == Some(t.events) && stored["hash"].as_str() == Some(&t.hash.hex()) && stored["wire_bytes"].as_u64() == Some(t.wire_bytes);
        Ok(json!({ "id": id, "match": same, "read_back": t.json(), "stored": { "packets": stored["packets"], "wire_bytes": stored["wire_bytes"], "hash": stored["hash"], "events": stored["events"] }, "parts": parts, "seconds": t0.elapsed().as_secs_f64() }))
    }

    pub fn verify_independent(&self, id: &str) -> Result<Value, String> {
        // RAW files have no clip ledger; refuse without scheduling an unnecessary file index.
        if valid_file_id(id) {
            return Err(if self.file_path(id).is_some() { VERIFY_UNSUPPORTED } else { DELETE_MISSING }.into());
        }
        let m = self.get(id).ok_or("That item no longer exists.")?;
        if m["kind"] == "file" { return Err(VERIFY_UNSUPPORTED.into()); }
        let gen = m["camera_gen"].as_u64().ok_or("This clip has no camera generation.")?;
        let first = m["first_seq"].as_u64().ok_or("This clip has no packet sequence interval.")?;
        let last = m["last_seq"].as_u64().filter(|&n| n >= first).ok_or("This clip has an invalid packet sequence interval.")?;
        let lane: Vec<_> = lock(&self.sh.lane).iter().filter(|p| p.gen == gen && (first..=last).contains(&p.seq)).copied().collect();
        let mut archive = BTreeMap::new();
        let mut duplicates = Vec::new();
        for part in m["parts"].as_array().ok_or("This clip has no archive parts.")? {
            let path = self.resolve_part(&m, part)?;
            let f = File::open(&path).map_err(|e| e.to_string())?;
            let max = 4 * PART_WIRE;
            if f.metadata().map_err(|e| e.to_string())?.len() > max { return Err("This clip part is too large to read.".into()); }
            let mut bytes = Vec::new();
            f.take(max + 1).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
            if bytes.len() as u64 > max { return Err("This clip part is too large to read.".into()); }
            let recovered = unievent_record::recover(&bytes, unievent_record::Mode::PointInTime, &[], &[]).map_err(|e| format!("{e:?}"))?;
            for record in recovered.records {
                if let unievent_record::Body::Packet { bytes, .. } = record.body {
                    let packet = Packet::decode(&bytes).map_err(|e| format!("{e:?}"))?;
                    if let Record::RawPacket(payload) = packet.record {
                        if archive.insert(packet.seq, LanePacket::digest(payload)).is_some() { duplicates.push(packet.seq); }
                    }
                }
            }
        }
        let mut independent = BTreeMap::new();
        for p in lane {
            if independent.insert(p.seq, (p.events, p.hash)).is_some() { duplicates.push(p.seq); }
        }
        let missing_on_archive: Vec<_> = independent.keys().filter(|seq| !archive.contains_key(seq)).copied().collect();
        let missing_on_lane: Vec<_> = archive.keys().filter(|seq| !independent.contains_key(seq)).copied().collect();
        let different: Vec<_> = archive.iter().filter(|(seq, digest)| independent.get(seq).is_some_and(|d| d != *digest)).map(|(&seq, _)| seq).collect();
        let same = !archive.is_empty() && archive == independent && duplicates.is_empty();
        Ok(json!({"id":id,"camera_gen":gen,"first_seq":first,"last_seq":last,"match":same,
            "archive": independent_totals(&archive), "lane": independent_totals(&independent),
            "missing_on_archive":missing_on_archive,"missing_on_lane":missing_on_lane,"different_sequences":different,"duplicate_sequences":duplicates}))
    }

    /// Measures the synced write rate of the data directory once (64 MiB, synced every 4 MiB, the SDK's probe).
    pub fn calibrate(&self) -> Result<Value, String> {
        let permit = self.sh.heavy.clone().try_acquire_owned().map_err(|_| crate::BUSY.to_string())?;
        self.calibrate_admitted(permit)
    }

    pub fn calibrate_admitted(&self, _permit: tokio::sync::OwnedSemaphorePermit) -> Result<Value, String> {
        let probe_path = self.dir.join(".write_probe");
        let mut p = unievent_record::FileProbe::beside(&probe_path).map_err(|e| e.to_string())?;
        let rate = unievent_record::probe_rate(&mut p, 64 << 20).map_err(|e| e.to_string())?;
        drop(p);
        let v = json!({ "write_bytes_s": rate, "probe_bytes": 64u64 << 20, "measured_utc": crate::engine::now_utc(), "dir": self.dir.display().to_string() });
        *lock(&self.write_rate) = Some(v.clone());
        self.sh.save(|ps| ps.disk = Some(v.clone()));
        Ok(v)
    }

    /// Bytes of archive per event over the clips on disk (the medium's event-rate limit divides by it).
    pub fn bytes_per_event(&self) -> Option<f64> {
        let (b, e) = self.scan().iter().fold((0u64, 0u64), |a, (_, m)| (a.0 + m["bytes"].as_u64().unwrap_or(0), a.1 + m["events"].as_u64().unwrap_or(0)));
        (e > 100_000).then(|| b as f64 / e as f64)
    }

    pub fn storage_json(&self) -> Value {
        let (free, total) = disk(&self.dir).unzip();
        let rate = lock(&self.write_rate).clone();
        let bpe = self.bytes_per_event();
        let wr = rate.as_ref().and_then(|r| r["write_bytes_s"].as_f64());
        json!({
            "free_bytes": free, "total_bytes": total, "clips_bytes": self.used_bytes(),
            "floor_bytes": total.map(|t| (5u64 << 30).min(t / 10)), "cap_bytes": total.map(|t| (40u64 << 30).min(t / 2)),
            "write": rate, "bytes_per_event": bpe,
            "lossless_ev_s": match (wr, bpe) { (Some(w), Some(b)) if b > 0.0 => Some(w / b), (Some(w), None) => Some(w / 4.18), _ => None },
            "building": *lock(&self.building),
        })
    }
}

fn independent_totals(packets: &BTreeMap<u64, (u32, u64)>) -> Value {
    let mut hash = Fnv::default();
    let mut events = 0u64;
    for (seq, (count, payload_hash)) in packets {
        hash.add(&seq.to_le_bytes());
        hash.add(&count.to_le_bytes());
        hash.add(&payload_hash.to_le_bytes());
        events += *count as u64;
    }
    json!({"packets":packets.len(),"events":events,"hash":hash.hex()})
}

/// Finalizers wait off the live thread; the bounded recording admission bounds these waiters.
fn wait_heavy(c: &Clips) -> tokio::sync::OwnedSemaphorePermit {
    struct Waiting<'a>(&'a Clips);
    impl Drop for Waiting<'_> {
        fn drop(&mut self) { *lock(&self.0.finalizers_waiting) -= 1; }
    }
    *lock(&c.finalizers_waiting) += 1;
    let _waiting = Waiting(c);
    loop {
        if let Ok(permit) = c.sh.heavy.clone().try_acquire_owned() { return permit; }
        #[cfg(test)]
        if let Some((started, resume)) = lock(&c.finalizer_hook).take() {
            started.send(()).unwrap();
            resume.recv().unwrap();
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The shared row of a recording the writer has not taken yet.
fn control_for(job: Job) -> Control {
    let (status, listing) = job_status(&job);
    Control { id: job.id.clone(), kind: job.kind, stop_t: job.stop_t, stop_at: job.stop_at, snap: None, trigger: None, started: job.started, pending: Some(job), status, listing }
}

/// One part as the clip metadata lists it.
fn part_entry(p: &Part, bytes: u64) -> Value {
    json!({ "n": p.n, "file": p.file, "t0_us": p.t0, "t1_us": p.t1, "wire_bytes": p.wire, "packets": p.packets, "bytes": bytes })
}

fn job_status(j: &Job) -> (Value, Value) {
    let bytes = j.parts.iter().map(|p| p.bytes).sum::<u64>();
    (json!({ "clip_id": j.id, "name": j.name, "kind": j.kind.name(), "state": "recording", "events": j.tally.events, "packets": j.tally.packets,
        "bytes": bytes, "wire_bytes": j.tally.wire_bytes, "parts": j.parts.len(), "error": j.error }),
     json!({ "id": j.id, "name": j.name, "kind": j.kind.name(), "status": "recording", "created_utc": j.created_utc, "wall_ms": j.wall_ms,
        "events": j.tally.events, "bytes": bytes, "dur_us": (j.tally.t1 - j.tally.t0.unwrap_or(j.tally.t1)).max(0) }))
}

fn close_part(p: &mut Part) -> Result<(), String> {
    if let Some(rec) = p.rec.take() {
        let now = 0;
        rec.close(CloseReason::Stop, now).map_err(|e| format!("{}: {e}", p.file))?;
    }
    Ok(())
}

trait StorageLen {
    fn storage_len(&self) -> u64;
}
impl StorageLen for Recorder<File> {
    fn storage_len(&self) -> u64 {
        self.storage().metadata().map_or(0, |m| m.len())
    }
}

fn thin_rate(m: &mut Value, max: usize) {
    let Some(r) = m.get_mut("rate") else { return };
    let Some(ev) = r["ev_s"].as_array().cloned() else { return };
    if ev.len() <= max {
        return;
    }
    let k = ev.len().div_ceil(max);
    let thin: Vec<u64> = ev.chunks(k).map(|c| c.iter().filter_map(Value::as_u64).max().unwrap_or(0)).collect();
    r["ev_s"] = json!(thin);
    r["bin_us"] = json!(r["bin_us"].as_i64().unwrap_or(BIN_US) * k as i64);
}

/// A part file named in a clip's metadata: a plain name inside the clips folder, never a path.
fn part_name_ok(f: &str) -> bool {
    !f.is_empty() && !f.starts_with('.') && f.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c))
}

fn write_json(p: &Path, v: &Value) -> std::io::Result<()> {
    use std::io::Write;
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let (tmp, mut f) = loop {
        let tmp = p.with_extension(format!("json.{}.{}.tmp", std::process::id(), NEXT.fetch_add(1, Relaxed)));
        match OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(f) => break (tmp, f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let written = f.write_all(serde_json::to_string_pretty(v).unwrap_or_default().as_bytes());
    drop(f);
    let result = written.and_then(|_| std::fs::rename(&tmp, p));
    if result.is_err() { let _ = std::fs::remove_file(tmp); }
    result
}

/// A 160 x 160 polarity thumbnail of `cur` at `t` (20 ms window), Okabe-Ito.
fn render_thumb(cur: &mut dyn Cursor, t: i64, out: &Path) -> Result<(), String> {
    let (w, h) = cur.geometry();
    let fit = crate::player::Fit::new(w, h);
    let mut r = Renderer::new(320, 320);
    cur.seek(t - 40_000);
    cur.feed(t, &mut |x, y, p, tt| {
        if tt > t - 40_000 {
            let (x, y) = fit.map(x, y);
            r.acc.push(x, y, p, tt);
        }
    });
    let cfg = RenderCfg { window_us: 20_000, afterglow: false, ..RenderCfg::default() };
    r.advance(t);
    let (plane, _) = r.main_plane(&cfg, t);
    let small = crate::views::pool(&plane, 2);
    crate::snap::write_plane_png(out, &small, &crate::snap::Theme::from_json(None), 1, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> (PathBuf, Arc<Clips>) {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = crate::test_root().join(format!("studio-clips-{}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        let c = Clips::new(Shared::new(dir.clone(), true));
        *lock(&c.test_space) = Some((100 << 30, 100 << 30));
        *lock(&c.test_now) = Some(Instant::now() - Duration::from_secs(60));
        *lock(&c.test_archive) = Some((StorageDecl { probe_bytes: 4096, frame_ceiling: 1, byte_ceiling: 1, evidence_ceiling: 0, ..StorageDecl::default() }, ArchiveTestProbe::Memory));
        (dir, c)
    }

    fn fake_contract() -> unievent_contract::BackendContract<'static> {
        use unievent_backend::Backend;
        use unievent_backend_genx320::{fake::{FakeDevice, FakeFaults}, Genx320, Options};
        Genx320::new(FakeDevice::new(Arc::from([]), FakeFaults::default()), Options::default()).unwrap().contract()
    }

    /// The digest the archive writer registers for the fake camera's contract; every test packet must carry it.
    fn contract_digest() -> u64 {
        static D: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        *D.get_or_init(|| fake_contract().digest())
    }

    fn ready_store() -> (PathBuf, Arc<Clips>) {
        let (dir, c) = store();
        *lock(&c.sh.contract) = Some(fake_contract());
        lock(&c.sh.ring).gen = 1;
        (dir, c)
    }

    fn job(c: &Clips) -> Job {
        let id = c.start(Kind::Motion, 0, None, None).unwrap();
        lock(&c.jobs).iter_mut().find(|j| j.id == id).unwrap().pending.take().unwrap()
    }

    fn packet(seq: u64, lo: i64, hi: i64, loss: u64) -> Vec<u8> {
        wire_packet(seq, lo, hi, Some(loss), false)
    }

    /// A RawPacket (or, with `heartbeat`, a heartbeat) carrying the frame-loss count `loss`, or no evidence at all.
    fn wire_packet(seq: u64, lo: i64, hi: i64, loss: Option<u64>, heartbeat: bool) -> Vec<u8> {
        use unievent_contract::{Coverage, Evidence, Extensions, Progress};
        use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, StreamId, Unit};
        let ev: Vec<Evidence> = loss.map(|v| Evidence { counter: unievent_backend_genx320::SEQUENCE_GAP, cause: unievent_contract::cause::SEQUENCE_GAP, unit: Unit::Frames, value: Some(v), saturated: false, wrapped: false }).into_iter().collect();
        let raw = [(0x8000_0000_0000_0000u64 | ((hi as u64 >> 6) << 32)).to_le_bytes(), (0x1000_0000_0000_0001u64 | ((hi as u64 & 63) << 54)).to_le_bytes()].concat();
        let record = if heartbeat { Record::Progress(Progress::Heartbeat) } else { Record::RawPacket(&raw) };
        let ticks = (!heartbeat).then_some((lo as u64, hi as u64));
        let p = Packet { stream: StreamId(1), boot: BootId(1), contract: contract_digest(), seq, clock_epoch: ClockEpochId(1), tick_hz: 1_000_000, ticks, config: ConfigRef::Confirmed(ConfigEpochId(1)), coverage: Coverage::Packet, evidence: ev[..].into(), extensions: Extensions::NONE, record };
        let mut wire = vec![0; 1024];
        let n = p.encode(&mut wire).unwrap();
        wire.truncate(n);
        wire
    }

    fn segment(n: u64, gen: u64, seq: u64, lo: i64, hi: i64) -> Arc<Seg> {
        let bytes = packet(seq, lo, hi, 0);
        Arc::new(Seg { n, gen, t0: lo, t1: hi, pk: vec![crate::ring::Pk { off: 0, len: bytes.len() as u32, seq, lo, hi, arr_ns: 0, kind: 1 }], bytes: bytes.into(), wall_ms: unix_ms(), ..Seg::default() })
    }

    fn finish(c: &Arc<Clips>, j: Job) -> Value {
        let id = j.id.clone();
        lock(&c.jobs).retain(|c| c.id != id);
        lock(&c.building).push(id.clone());
        c.clone().finalize(j);
        c.get(&id).unwrap()
    }


    #[test]
    fn archive_admission_uses_the_fixture_elapsed_time() {
        let (dir, c) = ready_store();
        let mut j = job(&c);
        c.open_part(&mut j, &fake_contract(), &[]).unwrap();
        assert_eq!(j.parts[0].rec.as_ref().unwrap().rate(), 4096,
            "CLIP_ADMISSION_MUST_USE_SYNTHETIC_ELAPSED");
        drop(j);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn today_clip_behavior_fixture_uses_its_own_probe_at_archive_open() {
        let (dir, c) = ready_store();
        lock(&c.test_archive).as_mut().unwrap().1 = ArchiveTestProbe::Refuse("CLIP_FIXTURE_PROBE_REACHED");
        let mut j = job(&c);
        let opened = c.open_part(&mut j, &fake_contract(), &[]);
        assert!(opened.as_ref().is_err_and(|error| error.contains("CLIP_FIXTURE_PROBE_REACHED")), "CLIP_FIXTURE_MUST_NOT_MEASURE_HOST_FILESYSTEM: {opened:?}");
        assert!(std::fs::read_dir(&c.dir).unwrap().all(|entry| entry.unwrap().path().extension().is_none_or(|extension| extension != "mcap")), "failed injected probe left a new archive");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn actual_file_probe_writes_syncs_and_cleans_up_without_a_speed_verdict() {
        use unievent_record::Probe;
        let (dir, c) = ready_store();
        let path = c.dir.join("probe.mcap");
        let unrelated = c.dir.join("existing.mcap");
        std::fs::write(&unrelated, b"keep this recording").unwrap();
        let before = std::fs::read_dir(&c.dir).unwrap().count();
        {
            let mut probe = unievent_record::FileProbe::beside(&path).unwrap();
            probe.write_all(&[23; 4096]).unwrap();
            probe.sync_data().unwrap();
        }
        assert_eq!(std::fs::read_dir(&c.dir).unwrap().count(), before);
        assert_eq!(std::fs::read(unrelated).unwrap(), b"keep this recording");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn injected_probe_admission_failure_removes_only_the_new_archive() {
        let (dir, c) = ready_store();
        let path = c.dir.join("admission.mcap");
        let unrelated = c.dir.join("existing.mcap");
        std::fs::write(&unrelated, b"keep this recording").unwrap();
        let file = OpenOptions::new().write(true).create_new(true).open(&path).unwrap();
        let error = open_archive_with_probe(&path, file, Settings { storage: StorageDecl::default(), ..Settings::default() }, [0; 16], 0, 0,
            &fake_contract(), || Ok(ArchiveTestProbe::Refuse("ADMISSION_PROBE_REFUSED"))).err().unwrap();
        assert!(error.contains("ADMISSION_PROBE_REFUSED"), "{error}");
        assert!(!path.exists(), "failed admission left an unowned archive");
        assert_eq!(std::fs::read(unrelated).unwrap(), b"keep this recording");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn motion_start_never_touches_the_filesystem() {
        let (dir, c) = ready_store();
        std::fs::remove_dir_all(&c.dir).unwrap();
        std::fs::write(&c.dir, "storage is unavailable").unwrap();
        let id = c.start(Kind::Motion, 0, None, None).expect("admission must only enqueue memory state");
        assert_eq!(c.active()[0]["clip_id"], id);
        assert_eq!(std::fs::read(&c.dir).unwrap(), b"storage is unavailable");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn admitted_history_drains_even_after_the_stop_deadline() {
        let (dir, c) = ready_store();
        let mut fat = Seg { n: 1, gen: 1, t0: 0, t1: 100, ..Seg::default() };
        let mut seq = 0;
        while fat.bytes.len() < WRITE_STEP as usize {
            seq += 1;
            let w = packet(seq, 0, 100, 0);
            fat.pk.push(crate::ring::Pk { off: fat.bytes.len() as u32, len: w.len() as u32, seq, lo: 0, hi: 100, arr_ns: 0, kind: 1 });
            fat.bytes.extend_from_slice(&w);
        }
        let history = vec![Arc::new(fat), segment(2, 1, seq + 1, 101, 200)];
        { let mut ring = lock(&c.sh.ring); ring.segs.extend(history); }
        let id = c.start(Kind::Last, 0, Some(200), None).unwrap();
        let mut j = lock(&c.jobs).iter_mut().find(|j| j.id == id).unwrap().pending.take().unwrap();
        j.stop_at = Some(c.now() - Duration::from_secs(4));
        lock(&c.sh.ring).segs.clear();
        let contract = *lock(&c.sh.contract);
        let fresh = Some((1, c.now()));
        assert!(!c.advance(&mut j, &[], contract.as_ref(), &[], 0, fresh, 1, None, None), "stop timeout discarded retained history");
        assert_eq!(j.history.len(), 1);
        assert!(c.advance(&mut j, &[], contract.as_ref(), &[], 0, fresh, 1, None, None));
        let m = finish(&c, j);
        assert_eq!(m["ledger"]["packets"], seq + 1);
        assert_eq!(m["ledger"]["dropped_packets"], 0);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// On the real GenX320 backend over its fake device: each camera start counts lost frames from 0;
    /// a lost frame whose next frame publishes nothing is announced on a heartbeat, and the ring and the clip tally
    /// both count it; an End that is not complete leaves the clip's last frames unconfirmed, a lost device too; a
    /// clean camera start's clip stays clean before its End.
    #[test]
    fn the_genx320_loss_announcements_reach_the_ring_and_the_clip_tally_alike() {
        use unievent_backend::{Backend, Poll};
        use unievent_backend_genx320::fake::{cut, FakeDevice, FakeFaults};
        use unievent_backend_genx320::{Genx320, Options};
        use unievent_session::Recorder as _;
        // EVT 2.1 words: a TIME_HIGH and one ON event every 100 us
        let payload: Vec<u8> = (0..4_000u64)
            .flat_map(|k| {
                let t = 1_000 + k * 100;
                [0x8u64 << 60 | (t >> 6) << 32, 0x1u64 << 60 | (t & 63) << 54 | (k % 300) << 43 | (k % 320) << 32 | 1]
            })
            .flat_map(u64::to_le_bytes)
            .collect();
        let run = |faults: FakeFaults, error_at: Option<usize>, keep: usize| -> Vec<Vec<u8>> {
            let mut frames = cut(&payload, 5, 128, |_| 4000);
            assert!(frames.len() > keep, "{} frames", frames.len());
            frames.truncate(keep);
            if let Some(i) = error_at {
                frames[i].1.error = true;
            }
            let mut b = Genx320::new(FakeDevice::new(frames.into(), faults), Options::default()).unwrap();
            let mut out = Vec::new();
            while let Ok(Poll::Packet(p)) = b.poll(Instant::now() + Duration::from_secs(1)) {
                let mut w = vec![0; 1 << 17];
                let n = p.encode(&mut w).unwrap();
                w.truncate(n);
                out.push(w);
            }
            out
        };
        let ring = Arc::new(Mutex::new(crate::ring::Ring::new(1 << 24, 60.0)));
        let feed = |gen: u64, wires: &[Vec<u8>]| {
            let mut rec = crate::ring::RingRecorder { ring: ring.clone(), gen, t0: Instant::now() };
            for w in wires {
                rec.packet(Packet::decode(w).unwrap().seq, w, Instant::now()).unwrap();
            }
        };
        let tally = |base: Option<u64>, wires: &[Vec<u8>]| {
            let mut t = Tally { loss_base: base, frame_loss_start_unknown: base.is_none(), ..Tally::default() };
            wires.iter().for_each(|w| t.add(w));
            t
        };
        let carries = |wires: &[Vec<u8>], v: u64| {
            wires.iter().map(|w| Packet::decode(w).unwrap()).filter(|p| crate::ring::frame_loss(p) == Some(v)).map(|p| matches!(p.record, Record::RawPacket(_))).collect::<Vec<_>>()
        };
        // camera start 1: frame 10 is lost and frame 11, flagged with an error, publishes nothing
        let one = run(FakeFaults { lose: Some(10), ..FakeFaults::default() }, Some(11), 12);
        assert_eq!(carries(&one, 1), [false], "the loss rides on a heartbeat alone");
        feed(1, &one);
        assert_eq!(lock(&ring).loss_at(1, i64::MAX), Some(1));
        let t = tally(lock(&ring).loss_at(1, 0), &one);
        assert_eq!(t.lost_frames, 1, "the clip tally counts the heartbeat's announcement as the ring does");
        assert!(t.frame_loss_end_unknown, "End's tail is uncertain: loss after the last frame is not known");
        // camera start 2: a new backend counts from 0 again, and a clean span is clean
        let two = run(FakeFaults::default(), None, 40);
        assert!(carries(&two, 1).is_empty() && !carries(&two, 0).is_empty(), "the count starts at 0");
        feed(2, &two);
        assert_eq!(lock(&ring).loss_at(2, i64::MAX), Some(0));
        let before_end: Vec<Vec<u8>> = two.iter().filter(|w| !matches!(Packet::decode(w).unwrap().record, Record::End { .. })).cloned().collect();
        let t = tally(lock(&ring).loss_at(2, 0), &before_end);
        assert!(t.lost_frames == 0 && !t.frame_loss_start_unknown && !t.frame_loss_end_unknown && t.events > 0);
        // camera start 3: the device leaves; End's tail is unbounded and the clip's end is not confirmed
        let three = run(FakeFaults { vanish_after: Some(5), ..FakeFaults::default() }, None, 40);
        let last = Packet::decode(three.last().unwrap()).unwrap();
        assert!(matches!(last.record, Record::End { tail: unievent_contract::Tail::Uncertain(c), .. } if c.hi().is_none()));
        assert!(tally(Some(0), &three).frame_loss_end_unknown);
    }

    /// Loss evidence or an End after the clip's stop belongs to what follows the clip: it never makes it lossy.
    #[test]
    fn evidence_after_the_clip_stop_never_counts_against_it() {
        let (dir, c) = ready_store();
        let mut j = job(&c);
        j.stop_t = Some(120);
        let contract = *lock(&c.sh.contract);
        let (a, b) = (wire_packet(1, 0, 100, None, false), wire_packet(2, 150, 150, Some(3), true));
        let pk = |seq, off: usize, len: usize, lo: i64, kind| crate::ring::Pk { off: off as u32, len: len as u32, seq, lo, hi: lo.max(100), arr_ns: 0, kind };
        let seg = Seg { n: 1, gen: 1, t0: 0, t1: 150, pk: vec![pk(1, 0, a.len(), 0, 1), pk(2, a.len(), b.len(), 150, 4)], bytes: [a, b].concat().into(), wall_ms: unix_ms(), ..Seg::default() };
        c.write(&mut j, &[Arc::new(seg)], contract.as_ref(), &[], u64::MAX).unwrap();
        assert_eq!(j.tally.lost_frames, 0);
        let m = finish(&c, j);
        assert_eq!(m["ledger"]["state"], "clean", "{}", m["ledger"]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn clip_frame_loss_starts_at_its_first_packet_baseline() {
        let mut t = Tally::default();
        t.add(&packet(10, 100, 200, 7));
        assert_eq!(t.lost_frames, 0, "earlier boot losses belong outside this clip");
        t.add(&packet(11, 201, 300, 10));
        assert_eq!(t.lost_frames, 3);
    }

    #[test]
    fn independent_verification_reads_archive_payloads_and_names_missing_sequences() {
        let (dir, c) = ready_store();
        let contract = *lock(&c.sh.contract);
        let mut j = job(&c);
        let id = j.id.clone();
        for seq in 1..=3 {
            let seg = segment(seq, 1, seq, (seq as i64 - 1) * 100, seq as i64 * 100);
            let packet = Packet::decode(seg.packet(0)).unwrap();
            let Record::RawPacket(payload) = packet.record else { panic!("expected raw packet") };
            let (events, hash) = LanePacket::digest(payload);
            lock(&c.sh.lane).push_back(LanePacket { gen: 1, seq, events, hash });
            c.write(&mut j, &[seg], contract.as_ref(), &[], u64::MAX).unwrap();
            j.parts.last_mut().unwrap().wire = PART_WIRE;
        }
        // Identical sequence numbers in another camera generation, and packets outside the clip, do not compare.
        lock(&c.sh.lane).extend([LanePacket { gen: 2, seq: 2, events: 99, hash: 0 }, LanePacket { gen: 1, seq: 4, events: 99, hash: 0 }]);
        let mut m = finish(&c, j);
        let same = c.verify_independent(&id).unwrap();
        assert_eq!(same["match"], true, "{same}");
        assert_eq!(same["archive"]["packets"], 3);
        assert_eq!(same["archive"]["events"], 3);
        assert_eq!(same["archive"], same["lane"]);
        let (sender, _receiver) = std::sync::mpsc::sync_channel(64);
        let app = crate::App { sh: c.sh.clone(), clips: c.clone(), trig: Arc::new(Mutex::new(crate::trigger::Trigger::new(crate::trigger::TrigCfg::default()))), player: Arc::new(Mutex::new(sender)), file: None, web: None };
        tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(async {
            let response = crate::clip_verify(crate::State(app.clone()), crate::Path(id.clone()), crate::Query(HashMap::from([("independent".into(),"1".into())]))).await;
            assert_eq!(response.status(), crate::StatusCode::OK);
            let bytes = axum::body::to_bytes(response.into_body(), 4096).await.unwrap();
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(value["match"], true);
            assert_eq!(value["archive"], same["archive"]);
            let response = crate::clip_verify(crate::State(app), crate::Path(id.clone()), crate::Query(HashMap::new())).await;
            let bytes = axum::body::to_bytes(response.into_body(), 4096).await.unwrap();
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(value["match"], true);
            assert!(value.get("read_back").is_some());
        });
        let original = lock(&c.sh.lane).clone();
        lock(&c.sh.lane).retain(|p| p.gen != 1 || p.seq != 2);
        let missing = c.verify_independent(&id).unwrap();
        assert_eq!(missing["match"], false);
        assert_eq!(missing["missing_on_lane"], json!([2]));
        *lock(&c.sh.lane) = original;
        m["parts"].as_array_mut().unwrap().remove(1);
        write_json(&c.dir.join(format!("{id}.json")), &m).unwrap();
        let missing = c.verify_independent(&id).unwrap();
        assert_eq!(missing["match"], false);
        assert_eq!(missing["missing_on_archive"], json!([2]));
        lock(&c.sh.lane).iter_mut().find(|p| p.gen == 1 && p.seq == 1).unwrap().hash ^= 1;
        let changed = c.verify_independent(&id).unwrap();
        assert_eq!(changed["different_sequences"], json!([1]));
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn manual_job(c: &Clips) -> Job {
        let id = c.start(Kind::Manual, 0, None, None).unwrap();
        lock(&c.jobs).iter_mut().find(|j| j.id == id).unwrap().pending.take().unwrap()
    }

    /// M4: a manual recording that reaches its part bound goes on in a new clip, linked both ways, from the next
    /// segment on, so the metadata of one clip never grows past what the library can read and no packet is lost
    /// between the two.
    #[test]
    fn a_manual_recording_at_its_part_bound_goes_on_in_a_linked_clip() {
        let (dir, c) = ready_store();
        c.max_parts.store(2, Relaxed);
        let contract = *lock(&c.sh.contract);
        let mut j = manual_job(&c);
        let first_id = j.id.clone();
        c.write(&mut j, &[segment(1, 1, 1, 0, 100)], contract.as_ref(), &[], u64::MAX).unwrap();
        j.parts.last_mut().unwrap().wire = PART_WIRE;
        c.write(&mut j, &[segment(2, 1, 2, 100, 200)], contract.as_ref(), &[], u64::MAX).unwrap();
        j.parts.last_mut().unwrap().wire = PART_WIRE;
        assert!(j.rolled_at.is_none() && j.parts.len() == 2);
        let third = segment(3, 1, 3, 200, 300);
        c.write(&mut j, &[third.clone()], contract.as_ref(), &[], u64::MAX).unwrap();
        assert_eq!(j.parts.len(), 2, "no third part: the recording stopped growing at the bound");
        let t = j.rolled_at.expect("the writer asked for a successor at the bound");
        assert_eq!(j.last_n, 2, "the segment that needs a new part is left for the next clip");
        let mut next = c.successor(&mut j, t);
        assert_eq!(next.last_n, 2, "the new clip takes the segments from where the old one stopped");
        c.write(&mut next, &[third], contract.as_ref(), &[], u64::MAX).unwrap();
        assert_eq!((next.parts.len(), next.tally.packets), (1, 1));
        let next_id = next.id.clone();
        let m1 = finish(&c, j);
        let m2 = finish(&c, next);
        assert_eq!(m1["end"], "rolled_over");
        assert_eq!(m1["chain"]["next_clip"], json!(next_id));
        assert_eq!(m2["chain"]["prev_clip"], json!(first_id));
        assert_eq!(m2["chain"]["index"], 2);
        assert_eq!(m2["name"].as_str().unwrap(), format!("{}_2", m1["name"].as_str().unwrap()));
        assert_eq!(m1["ledger"]["packets"].as_u64().unwrap() + m2["ledger"]["packets"].as_u64().unwrap(), 3, "every packet is in exactly one clip");
        assert_eq!((m1["ledger"]["state"].as_str(), m2["ledger"]["state"].as_str()), (Some("clean"), Some("clean")), "{} {}", m1["ledger"], m2["ledger"]);
        assert!(m1["ledger"]["frame_loss_start_unknown"] == false && m2["ledger"]["frame_loss_start_unknown"] == false);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The bound is what keeps the metadata readable: at the bound, with long file names, the list of parts is far
    /// under the size the library refuses.
    #[test]
    fn the_part_bound_keeps_the_clip_metadata_far_under_the_reader_limit() {
        let parts: Vec<Value> = (1..=MAX_PARTS as u32)
            .map(|n| part_entry(&Part { n, file: format!("c_20261022T164059Z_{:016x}.p{n:03}.mcap", u64::MAX), rec: None, t0: i64::MAX, t1: i64::MAX, wire: PART_WIRE + 99_999, packets: u64::MAX, bytes: 0 }, u64::MAX))
            .collect();
        let size = serde_json::to_string_pretty(&json!({ "parts": parts })).unwrap().len() as u64;
        assert!(size * 2 < crate::files::META_MAX, "{MAX_PARTS} parts take {size} bytes of the {} the library reads", crate::files::META_MAX);
    }

    /// M4 through the writer loop: a manual recording that keeps growing becomes a chain of linked clips; the stop
    /// button still finds the running one, and every packet is in exactly one clip.
    #[test]
    fn the_writer_loop_chains_a_long_manual_recording_into_linked_clips() {
        let (dir, c) = ready_store();
        c.max_parts.store(2, Relaxed);
        c.part_wire.store(400, Relaxed);
        let mut owned = Vec::new();
        let first = c.start(Kind::Manual, 0, None, None).unwrap();
        let total = 60u64;
        for seq in 1..=total {
            {
                let mut r = lock(&c.sh.ring);
                r.push(seq, &wire_packet(seq, seq as i64 * 100, seq as i64 * 100 + 99, Some(0), false), seq, 1);
                r.close();
                r.last_packet = Some((1, c.now()));
            }
            c.writer_step(&mut owned, |j| c.clone().finalize(j));
        }
        // A rollover creates a pending successor; the next pass takes its retained tail.
        c.writer_step(&mut owned, |j| c.clone().finalize(j));
        assert!(c.active().iter().any(|a| a["clip_id"] != json!(first)), "no successor clip is running");
        assert!(c.stop(None, i64::MAX / 2, None, None).is_some(), "the stop button finds the running clip of the chain");
        *lock(&c.test_now) = Some(c.now() + Duration::from_secs(4));
        c.writer_step(&mut owned, |j| c.clone().finalize(j));
        let (saved, not_saved) = c.shutdown();
        assert_eq!(not_saved, 0, "saved {saved}");
        let mut clips: Vec<Value> = c.scan().into_iter().map(|(_, m)| m).filter(|m| m["kind"] == "manual").collect();
        clips.sort_by_key(|m| m["chain"]["index"].as_u64().unwrap_or(0));
        assert!(clips.len() >= 3, "{} clips", clips.len());
        let packets: u64 = clips.iter().map(|m| m["ledger"]["packets"].as_u64().unwrap()).sum();
        assert_eq!(packets, total, "every packet belongs to exactly one linked clip");
        for (k, m) in clips.iter().enumerate() {
            let index = (k + 1) as u64;
            assert_eq!(m["chain"]["index"], index, "{}", m["id"]);
            assert!(m["parts"].as_array().unwrap().len() <= 3, "a clip holds at most the bound plus the part in progress");
            if k > 0 {
                assert_eq!(m["chain"]["prev_clip"], clips[k - 1]["id"]);
                assert_eq!(clips[k - 1]["chain"]["next_clip"], m["id"]);
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn finalizer_waits_for_the_shared_heavy_permit() {
        let (dir, c) = ready_store();
        let mut j = job(&c);
        let contract = *lock(&c.sh.contract);
        c.write(&mut j, &[segment(1, 1, 1, 0, 100)], contract.as_ref(), &[], u64::MAX).unwrap();
        let id = j.id.clone();
        lock(&c.jobs).clear();
        lock(&c.building).push(id.clone());
        let permit = c.sh.heavy.clone().try_acquire_owned().unwrap();
        let (started, ready) = std::sync::mpsc::channel();
        let (resume, resumed) = std::sync::mpsc::channel();
        *lock(&c.finalizer_hook) = Some((started, resumed));
        let me = c.clone();
        let finalizer = std::thread::spawn(move || me.finalize(j));
        ready.recv().unwrap();
        assert!(!finalizer.is_finished());
        assert!(!c.dir.join(format!("{id}.png")).exists());
        drop(permit);
        resume.send(()).unwrap();
        finalizer.join().unwrap();
        assert!(c.dir.join(format!("{id}.png")).exists());
        assert_eq!(c.sh.heavy.available_permits(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn failed_metadata_is_named_at_shutdown_and_keeps_recoverable_state() {
        let (dir, c) = ready_store();
        let mut j = job(&c);
        let contract = *lock(&c.sh.contract);
        c.write(&mut j, &[segment(1, 1, 1, 0, 100)], contract.as_ref(), &[], u64::MAX).unwrap();
        let id = j.id.clone();
        let archive = c.dir.join(&j.parts[0].file);
        let manifest = c.dir.join(format!("{id}.json"));
        std::fs::remove_file(&manifest).unwrap();
        std::fs::create_dir(&manifest).unwrap(); // force final metadata publication to fail
        lock(&c.jobs).clear();
        lock(&c.building).push(id.clone());
        c.clone().finalize(j);
        assert_eq!(c.shutdown(), (0,1));
        assert_eq!(c.unfinished_ids(), vec![id]);
        assert!(archive.is_file());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn an_acknowledged_recorder_end_can_confirm_the_tail() {
        let (dir, c) = ready_store();
        let mut j = job(&c);
        let contract = *lock(&c.sh.contract);
        lock(&c.sh.ring).ended_gen = Some(1);
        assert!(c.advance(&mut j, &[segment(1, 1, 1, 0, 100)], contract.as_ref(), &[], u64::MAX, Some((1, c.now() - Duration::from_secs(4))), 1, None, Some(EndBoundary { gen:1, segment:1, seq:1 })));
        assert!(!j.tail_incomplete);
        finish(&c, j);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn older_generations_only_advance_the_scan() {
        let (dir, c) = ready_store();
        let mut j = job(&c);
        j.gen = 2;
        let original = (j.stop_t, j.stop_at, j.seen_t1, j.gap_after);
        c.write(&mut j, &[segment(4, 1, 1, 0, 10)], None, &[], u64::MAX).unwrap();
        assert_eq!(j.last_n, 4);
        assert_eq!((j.stop_t, j.stop_at, j.seen_t1, j.gap_after), original);
        assert!(!j.camera_lost);
        c.write(&mut j, &[segment(5, 3, 1, 0, 10)], None, &[], u64::MAX).unwrap();
        assert!(j.camera_lost && j.stop_at.is_some());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn stop_needs_a_later_packet_start_and_timeout_declares_missing_end() {
        let (dir, c) = ready_store();
        let mut j = job(&c);
        j.stop_t = Some(100);
        j.stop_at = Some(c.now() - Duration::from_millis(500));
        let contract = *lock(&c.sh.contract);
        let fresh = Some((1, c.now()));
        assert!(!c.advance(&mut j, &[segment(1, 1, 1, 0, 100)], contract.as_ref(), &[], u64::MAX, fresh, 1, None, None));
        assert!(!j.boundary_seen);
        assert!(!c.advance(&mut j, &[segment(2, 1, 2, 0, 100)], contract.as_ref(), &[], u64::MAX, fresh, 1, None, None));
        assert_eq!(j.tally.packets, 2);
        assert!(c.advance(&mut j, &[segment(3, 1, 3, 101, 120)], contract.as_ref(), &[], u64::MAX, fresh, 1, None, None));
        assert!(j.boundary_seen && !j.tail_incomplete);
        let mut other = job(&c);
        other.stop_t = Some(100);
        other.stop_at = Some(c.now() - Duration::from_secs(4));
        assert!(c.advance(&mut other, &[segment(1, 1, 1, 0, 100)], contract.as_ref(), &[], u64::MAX, fresh, 1, None, None));
        let m = finish(&c, other);
        assert_eq!(m["ledger"]["state"], "lossy");
        assert_eq!(m["ledger"]["tail_incomplete"], true);
        assert!(m["ledger"]["summary"].as_str().unwrap().contains("the end may be missing"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn clip_sensor_metadata_is_the_state_at_its_first_packet_and_the_changes_inside_its_packets() {
        let (dir, c) = ready_store();
        let note = |seq: u64, afk: bool| {
            lock(&c.sh.sensor_log).push_back(crate::state::SensorNote { cam: 1, seq, utc: String::new(), state: json!({ "afk": afk }), mask: None });
        };
        // another camera start, the state before the clip, a toggle on and back off inside it, one after it
        lock(&c.sh.sensor_log).push_back(crate::state::SensorNote { cam: 2, seq: 0, utc: String::new(), state: json!({ "afk": "other camera" }), mask: None });
        note(0, false);
        note(6, true);
        note(12, false);
        note(25, true);
        // a change made after the recording stopped but before it was finalized
        lock(&c.sh.noise).afk.on = true;
        let mut j = job(&c);
        let contract = *lock(&c.sh.contract);
        let segs: Vec<_> = (1..=20u64).map(|k| segment(k, 1, k, (k as i64 - 1) * 100, k as i64 * 100 - 1)).collect();
        c.write(&mut j, &segs, contract.as_ref(), &[], u64::MAX).unwrap();
        let m = finish(&c, j);
        assert_eq!(m["sensor"], json!({ "afk": false }), "{m}");
        let ch: Vec<(u64, bool)> = m["sensor_changes"].as_array().unwrap().iter().map(|x| (x["from_packet_seq"].as_u64().unwrap(), x["state"]["afk"].as_bool().unwrap())).collect();
        assert_eq!(ch, vec![(7, true), (13, false)], "both changes inside the clip, none from after it");
        // no confirmed state before the first packet: said, never guessed
        lock(&c.sh.sensor_log).clear();
        let mut j = job(&c);
        let segs: Vec<_> = (21..=30u64).map(|k| segment(k, 1, k, (k as i64 - 1) * 100, k as i64 * 100 - 1)).collect();
        c.write(&mut j, &segs, contract.as_ref(), &[], u64::MAX).unwrap();
        let m = finish(&c, j);
        assert_eq!(m["sensor"]["mask_state"], "unknown");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_recording_made_with_clean_on_keeps_every_event_and_names_its_sensor_mask() {
        let (dir, c) = ready_store();
        let mut made = Vec::new();
        for clean in [false, true] {
            {
                let mut n = lock(&c.sh.noise);
                n.mode = if clean { crate::noise::Mode::Clean } else { crate::noise::Mode::All };
                n.mask = clean.then(|| Arc::new(crate::noise::Mask::new(vec![(1, 0), (5, 7)], "m.npy".into(), json!({}))));
                // the sensor confirmed it in camera start 1 before the first packet
                (n.cam, n.streaming) = (1, true);
                n.held = Some(crate::noise::Held { rev: n.rev, cam: 1, mask: n.mask.clone(), utc: String::new() });
            }
            c.sh.last_seq.store(0, Relaxed);
            c.sh.sensor_note();
            let mut j = job(&c);
            let id = j.id.clone();
            let contract = *lock(&c.sh.contract);
            let segs: Vec<_> = (1..=20u64).map(|k| segment(k, 1, k, (k as i64 - 1) * 100, k as i64 * 100 - 1)).collect();
            c.write(&mut j, &segs, contract.as_ref(), &[], u64::MAX).unwrap();
            let m = finish(&c, j);
            assert_eq!(m["sensor"]["view_noise"], if clean { "clean" } else { "all" });
            assert_eq!(m["sensor"]["mask"]["pixels"], if clean { json!(2) } else { Value::Null });
            assert_eq!(m["sensor"]["mask"]["xy"], if clean { json!([[1, 0], [5, 7]]) } else { Value::Null }, "the recording lists its muted pixels");
            let v = c.verify(&id).unwrap();
            assert_eq!(v["match"], true, "{v}");
            made.push(v["read_back"].clone());
        }
        assert!(made[0]["events"].as_u64().unwrap() > 0);
        assert_eq!(made[0]["events"], made[1]["events"], "the noise filter never reaches the recording");
        assert_eq!(made[0]["hash"], made[1]["hash"]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn camera_silence_and_restart_leave_the_end_unconfirmed() {
        let (dir, c) = ready_store();
        for restart in [false, true] {
            let mut j = job(&c);
            let contract = *lock(&c.sh.contract);
            let at = if restart { c.now() } else { c.now() - Duration::from_secs(3) };
            let mut events = c.sh.events.subscribe();
            assert!(c.advance(&mut j, &[segment(1, 1, 1, 0, 100)], contract.as_ref(), &[], u64::MAX, Some((1, at)), if restart { 2 } else { 1 }, None, None));
            assert!(j.camera_lost && j.tail_incomplete);
            let m = finish(&c, j);
            assert_eq!(m["end"], "camera_lost");
            assert_eq!(m["ledger"]["tail_incomplete"], true);
            assert_eq!(m["ledger"]["tail_short_us"], 0);
            assert!(m["ledger"]["summary"].as_str().unwrap().contains("The recording ended because the camera was lost."));
            let mut saved = false;
            while let Ok(e) = events.try_recv() { saved |= e.contains("clip_saved") && e.contains("camera was lost"); }
            assert!(saved);
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn packet_evidence_and_terminal_notifications_make_the_clip_lossy() {
        let (dir, c) = ready_store();
        let mut j = job(&c);
        let contract = *lock(&c.sh.contract);
        let mut first = Arc::try_unwrap(segment(1, 1, 1, 0, 100)).unwrap();
        first.bytes = packet(1, 0, 100, 7).into();
        first.pk[0].len = first.bytes.len() as u32;
        let terminal = Arc::new(Seg { n: 2, gen: 1, t0: 100, t1: 100, lost: vec![(2, 4)], uncertain: 1, ..Seg::default() });
        c.write(&mut j, &[Arc::new(first), terminal], contract.as_ref(), &[], u64::MAX).unwrap();
        assert_eq!(j.lost_seqs, 3);
        assert_eq!(j.uncertain, 1);
        // The camera start had lost nothing before the boundary (no evidence, no declared gap), so the 7 frames
        // the clip's first packet reports missing are the clip's
        assert_eq!(j.tally.lost_frames, 7);
        let m = finish(&c, j);
        assert_eq!(m["ledger"]["lost_frames"], 7);
        assert_eq!(m["ledger"]["state"], "lossy");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn admitted_history_survives_eviction_and_stays_inside_its_budget() {
        let (dir, c) = ready_store();
        let retained = segment(1, 1, 1, 0, 100);
        { let mut r = lock(&c.sh.ring); r.segs.push_back(retained.clone()); r.bytes = retained.bytes.len() as u64; }
        let id = c.start(Kind::Last, 0, Some(100), None).unwrap();
        let mut j = lock(&c.jobs).iter_mut().find(|j| j.id == id).unwrap().pending.take().unwrap();
        { let mut r = lock(&c.sh.ring); r.segs.clear(); r.bytes = 0; }
        assert_eq!(j.history.len(), 1);
        let contract = *lock(&c.sh.contract);
        c.advance(&mut j, &[], contract.as_ref(), &[], 0, Some((1, c.now())), 1, None, None);
        assert_eq!(j.tally.packets, 1, "admitted history was dropped as writer backlog; error: {:?}", j.error);
        assert_eq!(j.dropped_packets, 0);
        let m = finish(&c, j);
        assert_eq!(m["events"], 1);
        { let mut r = lock(&c.sh.ring); r.max_bytes = 1; r.segs.push_back(retained); }
        assert!(c.start(Kind::Last, 0, Some(100), None).unwrap_err().contains("memory limit"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn gap_accounting_is_within_the_job_span_even_before_output() {
        let (dir, c) = ready_store();
        let mut j = job(&c);
        j.start_t = 100;
        let contract = *lock(&c.sh.contract);
        c.write(&mut j, &[segment(3, 0, 1, 0, 10), segment(8, 1, 2, 0, 90), segment(12, 1, 3, 100, 200)], contract.as_ref(), &[], u64::MAX).unwrap();
        assert_eq!(j.evicted_segs, 0);
        let mut other = job(&c);
        other.start_t = 100;
        other.last_n = 10;
        other.gap_after = Some(10);
        c.write(&mut other, &[segment(12, 1, 3, 100, 200)], contract.as_ref(), &[], u64::MAX).unwrap();
        assert_eq!(other.evicted_segs, 1);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn disk_floor_stops_a_job_that_is_already_stopping_and_counts_its_remainder() {
        let (dir, c) = ready_store();
        let mut j = job(&c);
        j.kind = Kind::Last;
        j.stop_t = Some(100);
        j.stop_at = Some(c.now());
        *lock(&c.test_space) = Some((1 << 30, 100 << 30));
        let floor = c.floor_ok().unwrap_err();
        assert!(c.advance(&mut j, &[segment(1, 1, 1, 0, 100)], None, &[], u64::MAX, Some((1, c.now())), 1, Some(&floor), None));
        assert_eq!(j.tally.packets, 0);
        assert_eq!(j.dropped_packets, 1);
        assert!(j.tail_incomplete && j.error.is_some());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn writer_owned_archives_leave_status_and_stop_available() {
        let (dir, c) = ready_store();
        let mut j = job(&c);
        let contract = *lock(&c.sh.contract);
        c.write(&mut j, &[segment(1, 1, 1, 0, 100)], contract.as_ref(), &[], u64::MAX).unwrap();
        assert!(c.jobs.try_lock().is_ok());
        assert_eq!(c.active()[0]["clip_id"], j.id);
        assert!(c.list().iter().any(|m| m["id"] == j.id));
        assert_eq!(c.stop(Some(&j.id), 100, None, None), Some(j.id.clone()));
        assert_eq!(c.active()[0]["state"], "stopping");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn closing_refuses_admission_and_stops_a_pending_job() {
        let (dir, c) = ready_store();
        let mut j = job(&c);
        c.closing.store(true, Relaxed);
        assert_eq!(c.start(Kind::Motion, 0, None, None).unwrap_err(), "Studio is closing, so a recording cannot start.");
        j.stop_at = Some(c.now() - Duration::from_secs(4));
        assert!(c.advance(&mut j, &[], None, &[], u64::MAX, Some((1, c.now())), 1, None, None));
        assert!(j.stop_t.is_some());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn shutdown_counts_each_finalizer_before_its_marker_goes() {
        let (dir, c) = ready_store();
        let contract = *lock(&c.sh.contract);
        let mut saved_job = job(&c);
        c.write(&mut saved_job, &[segment(1, 1, 1, 0, 100)], contract.as_ref(), &[], u64::MAX).unwrap();
        let empty_job = job(&c);
        let ids = vec![saved_job.id.clone(), empty_job.id.clone()];
        for id in &ids {
            lock(&c.jobs).retain(|j| j.id != *id);
            lock(&c.building).push(id.clone());
        }
        let stop = Arc::new(AtomicBool::new(false));
        let watcher = {
            let (c, ids, stop) = (c.clone(), ids.clone(), stop.clone());
            std::thread::spawn(move || {
                while !stop.load(Relaxed) {
                    let building = lock(&c.building);
                    let gone = ids.iter().filter(|id| !building.contains(id)).count() as u64;
                    assert_eq!(c.saved.load(Relaxed) + c.unsaved.load(Relaxed), gone, "a marker left before its outcome was counted");
                }
            })
        };
        let permit = c.sh.heavy.clone().try_acquire_owned().unwrap();
        let (started, shutting_down) = std::sync::mpsc::channel();
        *lock(&c.shutdown_started) = Some(started);
        let finalizers: Vec<_> = [saved_job, empty_job].into_iter().map(|j| { let c = c.clone(); std::thread::spawn(move || c.finalize(j)) }).collect();
        let shutdown = { let c = c.clone(); std::thread::spawn(move || c.shutdown()) };
        shutting_down.recv().unwrap();
        drop(permit);
        let (saved, not_saved) = shutdown.join().unwrap();
        for f in finalizers { f.join().unwrap(); }
        stop.store(true, Relaxed);
        watcher.join().unwrap();
        assert_eq!((saved, not_saved), (1, 1), "one recording saved, one cancelled for holding no events");
        assert!(lock(&c.building).is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn archive_name_collision_moves_to_the_next_free_counter() {
        let (dir, c) = ready_store();
        let mut j = job(&c);
        let taken = c.dir.join(format!("{}.p001.mcap", j.id));
        std::fs::write(&taken, "another archive").unwrap();
        let contract = *lock(&c.sh.contract);
        c.write(&mut j, &[segment(1, 1, 1, 0, 100)], contract.as_ref(), &[], u64::MAX).unwrap();
        assert_eq!(std::fs::read(&taken).unwrap(), b"another archive", "an existing archive was replaced");
        assert_eq!(j.parts.len(), 1);
        assert_eq!(j.parts[0].n, 2);
        assert!(j.parts[0].file.ends_with(".p002.mcap"));
        let m = finish(&c, j);
        assert_eq!(m["events"], 1);
        assert!(m["parts"][0]["file"].as_str().unwrap().ends_with(".p002.mcap"));
        assert_eq!(std::fs::read(&taken).unwrap(), b"another archive");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn archive_name_collisions_end_with_a_plain_error_after_the_bound() {
        let (dir, c) = ready_store();
        let mut j = job(&c);
        for n in 1..=PART_TRIES { std::fs::write(c.dir.join(format!("{}.p{n:03}.mcap", j.id)), "taken").unwrap(); }
        let contract = *lock(&c.sh.contract);
        let e = c.write(&mut j, &[segment(1, 1, 1, 0, 100)], contract.as_ref(), &[], u64::MAX).unwrap_err();
        assert!(e.contains("no free archive file name after 1000 tries"), "{e}");
        assert!(j.parts.is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn rotation_and_user_delete_remove_the_peak_snapshot() {
        let (dir, c) = store();
        let clip = "c_20261020T190000Z_0a1f";
        let snap = "s_20261020T190000Z_0a1f";
        std::fs::create_dir_all(crate::snap::snap_dir(&c.sh)).unwrap();
        for rotation in [false, true] {
            std::fs::write(c.dir.join(format!("{clip}.json")), json!({"id":clip,"status":"complete","kind":"motion","parts":[],"snap_id":snap}).to_string()).unwrap();
            for ext in ["png", "json"] { std::fs::write(crate::snap::snap_dir(&c.sh).join(format!("{snap}.{ext}")), "saved").unwrap(); }
            if rotation { c.delete_rotated(clip).unwrap(); } else { c.delete(clip).unwrap(); }
            assert_eq!(crate::snap::snap_dir(&c.sh).join(format!("{snap}.png")).exists(), false);
            assert_eq!(crate::snap::snap_dir(&c.sh).join(format!("{snap}.json")).exists(), false);
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn recovery_ignores_mismatched_manifest_ids_and_rejects_symlinks() {
        let (dir, c) = store();
        let a = "c_20261020T190000Z_0a1f";
        let b = "c_20261020T190000Z_0a20";
        let path = c.dir.join(format!("{a}.json"));
        let original = json!({"id":b,"status":"open","parts":[]}).to_string();
        std::fs::write(&path, &original).unwrap();
        c.recover_open();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
        assert!(c.get(a).is_none());
        #[cfg(unix)] {
            let link = format!("{a}.p001.mcap");
            std::os::unix::fs::symlink(&path, c.dir.join(&link)).unwrap();
            assert!(c.resolve_part(&json!({"id":a}), &json!({"file":link})).is_err());
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn ids_retain_old_format_and_include_every_counter_bit() {
        assert!(valid_id('c', "c_20261020T190000Z_0a1f"));
        let ids: HashSet<_> = (0..1000).map(|n| new_id('c', n)).collect();
        assert_eq!(ids.len(), 1000);
        assert!(ids.iter().all(|id| valid_id('c', id)));
        assert!(new_id('c', u64::MAX).ends_with("ffffffffffffffff"));
    }

    #[test]
    fn foreign_parts_cannot_be_resolved() {
        let (dir, c) = store();
        let id = "c_20261020T190000Z_0a1f";
        let m = json!({"id": id, "parts": [{"file": "c_20261020T190000Z_0a20.p001.mcap"}]});
        assert!(c.parts(&m)[0].path.is_none(), "another clip's part was accepted");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn unreadable_recovery_preserves_original_references() {
        let (dir, c) = store();
        let id = "c_20261020T190000Z_0a1f";
        let path = c.dir.join(format!("{id}.json"));
        let file = format!("{id}.p001.mcap");
        std::fs::write(&path, json!({"id": id, "status": "open", "parts": [{"file": file}]}).to_string()).unwrap();
        c.recover_open();
        let m = c.get(id).expect("unreadable recovery deleted the manifest");
        assert_eq!(m["parts"][0]["file"], file);
        assert_eq!(m["status"], "recovered-incomplete");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn building_clip_cannot_be_deleted() {
        let (dir, c) = store();
        let id = "c_20261020T190000Z_0a1f";
        std::fs::write(c.dir.join(format!("{id}.json")), json!({"id": id, "status":"open", "parts":[]}).to_string()).unwrap();
        lock(&c.building).push(id.into());
        assert!(c.delete(id).is_err(), "building manifest was deleted");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn part_names_stay_in_the_clip_folder() {
        assert!(part_name_ok("c_20261021T011656Z_3ab2.p001.mcap"));
        for bad in ["../imports/x.raw", "/etc/passwd", "..", "", ".hidden", "a/b", "a\\b", "c:x"] {
            assert!(!part_name_ok(bad), "{bad}");
        }
    }

    #[test]
    fn tally_hash_depends_on_every_byte() {
        let mut a = Tally::default();
        let mut b = Tally::default();
        a.add(&[1, 2, 3]);
        b.add(&[1, 2, 4]);
        assert_ne!(a.hash.hex(), b.hash.hex());
        assert_eq!(a.packets, 1);
        assert!(valid_file_id(&file_id(Path::new("/x/y.raw"))));
    }

    #[test]
    fn the_lane_digest_counts_the_events_the_sdk_decoder_decodes() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hand_wave2_6chunks.raw");
        let b = std::fs::read(&path).expect("required RAW fixture");
        let mut off = 0;
        while b.get(off) == Some(&b'%') {
            off += b[off..].iter().position(|&c| c == b'\n').expect("header line") + 1;
        }
        let payload = &b[off..off + (b.len() - off) / 8 * 8];
        let mut dec = Evt21Decoder::new().with_geometry(320, 320).with_time_base(TimeBase::Absolute);
        let (mut sdk, mut lane) = (0u64, 0u64);
        for p in payload.chunks(4096) {
            dec.decode(p, &mut Each(|_x, _y, _p, _t| sdk += 1));
            lane += LanePacket::digest(p).0 as u64;
        }
        assert!(sdk > 100_000, "{sdk}");
        assert_eq!(lane, sdk, "the ledger lane's count is the SDK decoder's");
    }
    #[test]
    fn regression_r01_ack_after_snapshot_does_not_confirm_older_tail() {
        use unievent_session::Recorder as _;
        let (dir, c) = ready_store();
        let mut rec = crate::ring::RingRecorder { ring: c.sh.ring.clone(), gen: 1, t0: c.now() };
        rec.packet(1, &packet(1, 0, 100, 0), c.now()).unwrap();
        let id = c.start(Kind::Last, 0, Some(100), None).unwrap();
        let mut j = lock(&c.jobs).iter_mut().find(|j| j.id == id).unwrap().pending.take().unwrap();
        j.stop_at = Some(c.now() - Duration::from_millis(500));
        let (snapshot, end) = lock(&c.sh.ring).offer(0);
        rec.packet(2, &packet(2, 0, 100, 0), c.now()).unwrap();
        rec.close(&unievent_session::Reason::Stopped).unwrap();
        let contract = *lock(&c.sh.contract);
        let done = c.advance(&mut j, &snapshot, contract.as_ref(), &[], u64::MAX, Some((1, c.now())), 1, None, end);
        assert!(!done, "acknowledgement confirmed a packet absent from the writer snapshot");
        let (next, end) = lock(&c.sh.ring).offer(j.last_n);
        assert!(c.advance(&mut j, &next, contract.as_ref(), &[], u64::MAX, Some((1, c.now())), 1, None, end));
        assert_eq!(j.tally.packets, 2);
        assert!(!j.tail_incomplete);
        drop(j);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn regression_r04_concurrent_cold_lists_only_offer_indexing_metadata() {
        let (dir, c) = ready_store();
        let imports = dir.join("imports");
        std::fs::create_dir_all(&imports).unwrap();
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw");
        let path = imports.join("cold.raw");
        std::fs::copy(fixture, &path).unwrap();
        let permit = c.sh.heavy.clone().try_acquire_owned().unwrap();
        let (done, indexed) = std::sync::mpsc::channel();
        *lock(&c.index_done) = Some(done);
        let barrier = Arc::new(std::sync::Barrier::new(3));
        let handles: Vec<_> = (0..2).map(|_| { let c=c.clone(); let b=barrier.clone(); std::thread::spawn(move || { b.wait(); c.list() }) }).collect();
        barrier.wait();
        let lists: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for list in lists {
            assert_eq!(list.len(), 1);
            assert_eq!(list[0]["status"], "indexing");
            assert!(list[0]["events"].is_null());
        }
        assert!(!c.dir.join(format!("{}.png", file_id(&path))).exists());
        drop(permit);
        assert_eq!(indexed.recv().unwrap(), path);
        assert_eq!(c.get(&file_id(&path)).unwrap()["status"], "complete");
        assert_eq!(c.index_count.load(Relaxed), 1);
        assert_eq!(c.list().len(), 1);
        assert_eq!(c.index_count.load(Relaxed), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn regression_r18_refusals_do_not_reserve_ids() {
        let (dir, c) = ready_store();
        c.start(Kind::Manual, 0, None, None).unwrap();
        let initial = lock(&c.reserved_ids).len();
        for _ in 0..1000 { assert!(c.start(Kind::Manual, 0, None, None).is_err()); }
        assert_eq!(lock(&c.reserved_ids).len(), initial);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn regression_r21_loss_after_requested_start_is_counted() {
        let (dir, c) = ready_store();
        let mut before = Seg { n:1, gen:1, t0:0, t1:90, ..Seg::default() };
        before.pk.push(crate::ring::Pk { off:0, len:packet(1,0,90,7).len() as u32, seq:1, lo:0, hi:90, arr_ns:0, kind:1 });
        before.bytes = packet(1, 0, 90, 7).into();
        use unievent_session::Recorder as _;
        let mut rec = crate::ring::RingRecorder { ring:c.sh.ring.clone(), gen:1, t0:c.now() };
        rec.packet(1, &before.bytes, c.now()).unwrap();
        let id = c.start(Kind::Last, 100, Some(300), None).unwrap();
        let mut j = lock(&c.jobs).iter_mut().find(|j| j.id == id).unwrap().pending.take().unwrap();
        let mut after = Seg { n: 2, gen: 1, t0: 200, t1: 300, ..Seg::default() };
        after.bytes = packet(2, 200, 300, 10).into();
        after.pk.push(crate::ring::Pk { off:0, len:after.bytes.len() as u32, seq:2, lo:200, hi:300, arr_ns:0, kind:1 });
        c.write(&mut j, &[Arc::new(after)], lock(&c.sh.contract).as_ref(), &[], u64::MAX).unwrap();
        assert_eq!(j.tally.lost_frames, 3, "loss inside the requested span was baselined away");
        drop(j);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn regression_r18_completed_deleted_rotated_and_failed_ids_are_bounded() {
        let (dir, c) = ready_store();
        for rotate in [false, true] {
            let mut j = job(&c);
            let id = j.id.clone();
            assert!(lock(&c.reserved_ids).contains(&id));
            c.write(&mut j, &[segment(1,1,1,0,100)], lock(&c.sh.contract).as_ref(), &[], u64::MAX).unwrap();
            finish(&c, j);
            assert!(!lock(&c.reserved_ids).contains(&id));
            if rotate { c.delete_rotated(&id).unwrap(); } else { c.delete(&id).unwrap(); }
            assert!(lock(&c.reserved_ids).is_empty());
        }
        let mut failed = Vec::new();
        for _ in 0..300 {
            let j = job(&c);
            failed.push(j.id.clone());
            lock(&c.jobs).retain(|c| c.id != j.id);
            lock(&c.building).push(j.id.clone());
            c.clone().finalize(j); // actual empty-job cancellation
        }
        assert_eq!(*lock(&c.failed_ids), failed[44..]);
        assert!(lock(&c.reserved_ids).is_empty());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn regression_r21_missing_boundary_evidence_is_unknown_in_saved_summary() {
        use unievent_session::Recorder as _;
        let (dir, c) = ready_store();
        // the recorder lane lost packets before the boundary: one of them may have carried loss evidence
        crate::ring::RingRecorder { ring: c.sh.ring.clone(), gen: 1, t0: c.now() }.lost(1, 2, unievent_session::LostBy::Lane).unwrap();
        let mut j = job(&c);
        c.write(&mut j, &[segment(1,1,1,0,100)], lock(&c.sh.contract).as_ref(), &[], u64::MAX).unwrap();
        let m = finish(&c, j);
        assert_eq!(m["ledger"]["frame_loss_start_unknown"], true);
        assert!(m["ledger"]["summary"].as_str().unwrap().contains("start is not confirmed"));
        assert_eq!(m["ledger"]["state"], "lossy");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// R21 with the backend's semantics: a camera start with no loss evidence and no declared gap before the
    /// boundary has lost no frame there, so the clip's start is known and the clip can be clean.
    #[test]
    fn a_clip_of_a_camera_start_without_loss_evidence_has_a_known_start() {
        use unievent_session::Recorder as _;
        let (dir, c) = ready_store();
        let mut rec = crate::ring::RingRecorder { ring: c.sh.ring.clone(), gen: 1, t0: c.now() };
        // a packet with no loss evidence at all (the earlier test planted an explicit 0)
        let bare = wire_packet(1, 0, 100, None, false);
        assert!(Packet::decode(&bare).unwrap().evidence.is_empty());
        rec.packet(1, &bare, c.now()).unwrap();
        let id = c.start(Kind::Last, 0, Some(100), None).unwrap();
        let j = lock(&c.jobs).iter_mut().find(|j| j.id == id).unwrap().pending.take().unwrap();
        assert!(!j.tally.frame_loss_start_unknown && j.tally.loss_base == Some(0));
        drop(j);
        rec.lost(2, 3, unievent_session::LostBy::Lane).unwrap();
        // the loss was declared after the packet at 100 (whose count was 0): a boundary at 150 cannot know the count
        let id = c.start(Kind::Last, 150, Some(300), None).unwrap();
        let j = lock(&c.jobs).iter_mut().find(|j| j.id == id).unwrap().pending.take().unwrap();
        assert!(j.tally.frame_loss_start_unknown, "a declared loss before the boundary: not known");
        drop(j);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn regression_r04_lazy_part_load_waits_then_loads_once() {
        let (dir,c) = ready_store();
        let mut j = job(&c);
        c.write(&mut j, &[segment(1,1,1,0,100)], lock(&c.sh.contract).as_ref(), &[], u64::MAX).unwrap();
        close_part(&mut j.parts[0]).unwrap();
        let path = c.dir.join(&j.parts[0].file);
        let mut cur = PacketCursor::new(vec![PartRef { path:Some(path), t0:0, t1:100, seg:None }]);
        cur.set_disk_gate(c.sh.heavy.clone());
        let permit = c.sh.heavy.clone().try_acquire_owned().unwrap();
        cur.seek(0);
        cur.feed(100, &mut |_,_,_,_| panic!("loaded while heavy work held"));
        assert!(cur.waiting_for_disk());
        assert_eq!(cur.disk_loads, 0);
        drop(permit);
        cur.seek(0);
        let mut events = 0;
        cur.feed(100, &mut |_,_,_,_| events += 1);
        assert!(!cur.waiting_for_disk());
        assert_eq!(events, 1);
        assert_eq!(cur.disk_loads, 1);
        cur.seek(0);
        cur.feed(100, &mut |_,_,_,_| {});
        assert_eq!(cur.disk_loads, 1);
        drop(cur); drop(j);
        std::fs::remove_dir_all(dir).unwrap();
    }


    #[test]
    fn fix5_d07_waiting_finalizer_precedes_continuous_indexing() {
        let (dir, c) = ready_store();
        // Drive the worker's actual admission step; a job is always ready to take it.
        let mut j = job(&c);
        c.write(&mut j, &[segment(1, 1, 1, 0, 100)], lock(&c.sh.contract).as_ref(), &[], u64::MAX).unwrap();
        let id = j.id.clone();
        lock(&c.jobs).retain(|row| row.id != id);
        lock(&c.building).push(id.clone());
        let running_index = c.try_index_heavy().unwrap();
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (resume_tx, resume_rx) = std::sync::mpsc::channel();
        *lock(&c.finalizer_hook) = Some((started_tx, resume_rx));
        let finalizer = { let c = c.clone(); std::thread::spawn(move || c.finalize(j)) };
        started_rx.recv().unwrap();
        drop(running_index);
        let bypassed = (0..1000).filter(|_| c.try_index_heavy().is_some()).count();
        resume_tx.send(()).unwrap();
        finalizer.join().unwrap();
        assert_eq!(c.get(&id).unwrap()["status"], "complete");
        assert_eq!(*lock(&c.finalizers_waiting), 0);
        assert!(c.try_index_heavy().is_some(), "indexing did not resume");
        std::fs::remove_dir_all(dir).unwrap();
        assert_eq!(bypassed, 0, "index jobs overtook a registered finalizer");
    }

    #[test]
    fn fix5_d08_index_queue_is_bounded() {
        let (dir, c) = store();
        let _permit = c.sh.heavy.clone().try_acquire_owned().unwrap();
        for n in 0..200 {
            let path = dir.join("imports").join(format!("{n}.raw"));
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, b"raw").unwrap();
            c.file_info(&path);
        }
        let queued = c.index_queued.load(Relaxed);
        drop(c);
        let _ = std::fs::remove_dir_all(dir);
        assert!(queued <= 64, "{queued} waiting paths, limit 64");
    }

    #[test]
    fn fix5_d08_metadata_cache_is_bounded() {
        let (dir, c) = store();
        let _permit = c.sh.heavy.clone().try_acquire_owned().unwrap();
        for n in 0..4200 {
            let path = dir.join("imports").join(format!("{n}.raw"));
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, b"raw").unwrap();
            c.file_info(&path);
        }
        let retained = lock(&c.files).len();
        drop(c);
        let _ = std::fs::remove_dir_all(dir);
        assert!(retained <= 4096, "{retained} retained cache entries, limit 4096");
    }


    #[test]
    fn fix5_d08_full_queue_retries_on_list_and_coalesces_paths() {
        let (dir, c) = store();
        let permit = c.sh.heavy.clone().try_acquire_owned().unwrap();
        let imports = dir.join("imports");
        std::fs::create_dir(&imports).unwrap();
        let paths: Vec<_> = (0..66).map(|n| {
            let p = imports.join(format!("{n:03}.raw"));
            std::fs::write(&p, b"invalid raw").unwrap();
            p
        }).collect();
        let (tx, rx) = std::sync::mpsc::channel();
        *lock(&c.index_done) = Some(tx);
        assert!(c.list().iter().all(|m| m["status"] == "indexing"));
        let pending = lock(&c.index_pending).clone();
        assert!(pending.len() <= 65);
        assert!(c.index_queued.load(Relaxed) <= 64);
        let retry = paths.iter().find(|p| !pending.contains(*p)).unwrap().clone();
        assert_eq!(c.file_info(&retry).unwrap()["status"], "indexing");
        for _ in 0..3 { c.list(); }
        let admitted = lock(&c.index_pending).len();
        assert!(admitted <= 65);
        drop(permit);
        let mut completed = HashSet::new();
        for _ in 0..admitted {
            assert!(completed.insert(rx.recv().unwrap()), "duplicate index job");
        }
        assert!(lock(&c.index_pending).is_empty());
        c.list();
        for _ in admitted..66 {
            assert!(completed.insert(rx.recv().unwrap()), "duplicate retry");
        }
        assert!(completed.contains(&retry));
        assert_eq!(c.index_count.load(Relaxed), 66);
        assert!(lock(&c.index_pending).is_empty());
        drop(c);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fix5_d08_cache_drops_missing_then_least_recently_used() {
        let (dir, c) = store();
        let paths: Vec<_> = (0..4098).map(|n| {
            let p = dir.join(format!("{n}.raw"));
            std::fs::write(&p, b"raw").unwrap();
            p
        }).collect();
        let mut cache = lock(&c.files);
        for p in &paths[..4096] { cache.insert(p.clone(), json!({"status":"complete"})); }
        cache.get(&paths[0]).unwrap();
        std::fs::remove_file(&paths[100]).unwrap();
        cache.insert(paths[4096].clone(), json!({}));
        assert_eq!(cache.len(), 4096);
        assert!(!cache.entries.contains_key(&paths[100]));
        assert!(cache.entries.contains_key(&paths[1]), "evicted a live LRU before the missing entry");
        cache.insert(paths[4097].clone(), json!({}));
        assert_eq!(cache.len(), 4096);
        assert!(!cache.entries.contains_key(&paths[1]));
        assert!(cache.entries.contains_key(&paths[0]), "recently read entry was evicted");
        drop(cache);
        drop(c);
        std::fs::remove_dir_all(dir).unwrap();
    }

}
