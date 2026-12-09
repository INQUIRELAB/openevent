//! The player: one thread that plays a RAW file, a recorded clip or the replay buffer through the same
//! renderer as the live view, on a steady clock: each display frame moves the playhead by exactly `speed` frame
//! periods of sensor time. Seek, step, speed from 1/1000x to 100x, and loop A-B.

use crate::engine::{lock, Frame, RenderCfg, Renderer};
use crate::noise;
use crate::ring::{Pk, Seg};
use crate::state::{Shared, Transport};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{Chain, Cursor as IoCursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::Arc;
use std::time::{Duration, Instant};
use unievent_backend_genx320::Follow;
use unievent_contract::{Packet, Record};
use unievent_core::Each;
use unievent_evt::{AnyDecoder, Decoder as _, Evt21Decoder, TimeBase};
use unievent_filter_k::Counts;
use unievent_raw::{Break, RawHeader, RawReader};

/// Rate tape bin (us).
pub const BIN_US: i64 = 100_000;

/// A source of time-ordered events that can seek.
pub trait Cursor: Send {
    fn set_disk_gate(&mut self, _gate: Arc<tokio::sync::Semaphore>) {}
    fn waiting_for_disk(&self) -> bool { false }
    /// First and last sensor time (absolute us).
    fn span(&self) -> (i64, i64);
    /// Positions the cursor at a boundary at or before `t`; events before `t` may still follow.
    fn seek(&mut self, t: i64);
    /// Delivers every event with time `<= upto`; false at the end of the source.
    fn feed(&mut self, upto: i64, f: &mut dyn FnMut(u16, u16, u8, i64)) -> bool;
    /// Source bytes consumed so far.
    fn bytes(&self) -> u64;
    fn geometry(&self) -> (usize, usize);
    /// Takes newer replay-buffer segments (the replay buffer only).
    /// Returns the last accepted segment number; refused segments must be offered again.
    fn extend(&mut self, _segs: Vec<Arc<Seg>>) -> Option<u64> {
        None
    }
    /// Archive parts that could not be read (skipped by playback).
    fn unreadable(&self) -> Vec<String> {
        Vec::new()
    }
    /// The source's rate tape: events per `BIN_US` from its first time, when the source has one.
    fn tape(&self) -> Option<(i64, &[u32])> {
        None
    }
}

/// `t` inside `[a, b]`, also when a damaged source gives `b < a`.
fn within(t: i64, a: i64, b: i64) -> i64 {
    t.max(a).min(b.max(a))
}

/// Folds a source of any geometry into the 320 x 320 view by an integer factor, centred.
#[derive(Clone, Copy)]
pub struct Fit {
    f: u16,
    ox: u16,
    oy: u16,
}

impl Fit {
    pub fn new(w: usize, h: usize) -> Fit {
        let f = w.max(h).div_ceil(320).max(1);
        Fit { f: f as u16, ox: ((320 - w / f) / 2) as u16, oy: ((320 - h / f) / 2) as u16 }
    }
    #[inline(always)]
    pub fn map(&self, x: u16, y: u16) -> (u16, u16) {
        if self.f == 1 && self.ox == 0 && self.oy == 0 {
            (x, y)
        } else {
            (x / self.f + self.ox, y / self.f + self.oy)
        }
    }
}

/// A RAW file (EVT 2, 2.1, 3), indexed once at open: a skip table of (payload offset, first event time) per chunk and
/// a 100 ms rate tape. Each chunk retains a decoder checkpoint for stateful formats and timestamp rollovers.
pub struct RawCursor {
    path: PathBuf,
    header: Vec<u8>,
    index: Vec<(u64, i64)>,
    checkpoints: Vec<AnyDecoder>,
    pub tape: Vec<u32>,
    pub on_tape: Vec<u32>,
    t0: i64,
    t1: i64,
    geo: (usize, usize),
    reader: RawReader<Chain<IoCursor<Vec<u8>>, File>>,
    breaks: Vec<Break>,
    base_off: u64,
    pending: Vec<(u16, u16, u8, i64)>,
    idx: usize,
    eof: bool,
    pub events: u64,
    pub holes: u64,
    /// The SDK's full-source ledger from indexing; seeks use separate readers and never alter it.
    pub ledger: crate::state::Ledger,
}

const RAW_CHUNK: usize = 1 << 18;

fn open_at(path: &Path, header: &[u8], off: u64, breaks: &[Break]) -> std::io::Result<RawReader<Chain<IoCursor<Vec<u8>>, File>>> {
    let mut f = File::open(path)?;
    f.seek(SeekFrom::Start(header.len() as u64 + off))?;
    let r = IoCursor::new(header.to_vec()).chain(f);
    let after = breaks.iter().filter(|b| b.offset > off).map(|b| Break { offset: b.offset - off, ..*b }).collect();
    RawReader::new(r, TimeBase::Absolute).map(|r| r.with_chunk_size(RAW_CHUNK).with_breaks(after)).map_err(|e| std::io::Error::other(format!("{e:?}")))
}

impl RawCursor {
    pub fn open(path: &Path) -> Result<RawCursor, String> {
        let mut head = Vec::new();
        {
            let mut f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let mut buf = vec![0u8; 1 << 16];
            let n = f.read(&mut buf).map_err(|e| e.to_string())?;
            let mut at = 0;
            while at < n && buf[at] == b'%' {
                match buf[at..n].iter().position(|&c| c == b'\n') {
                    Some(e) => at += e + 1,
                    None => break,
                }
            }
            head.extend_from_slice(&buf[..at]);
        }
        let header = RawHeader::read(&mut &head[..]).map_err(|e| format!("This file cannot be read: {e}"))?;
        let breaks = unievent_raw::breaks_for(path, &header).map_err(|e| format!("This file cannot be read: {e}"))?;
        let mut rr = open_at(path, &head, 0, &breaks).map_err(|e| format!("This file cannot be read: {e}"))?;
        let g = rr.geometry();
        let geo = (g.width.max(1) as usize, g.height.max(1) as usize);
        let (mut index, mut tape, mut on_tape) = (Vec::new(), Vec::<u32>::new(), Vec::<u32>::new());
        let mut checkpoints = Vec::new();
        let (mut t0, mut t1, mut events) = (i64::MAX, i64::MIN, 0u64);
        loop {
            let off = rr.payload_bytes_read();
            let checkpoint = rr.decoder.clone();
            let mut first = None;
            let mut evs: Vec<(u8, i64)> = Vec::with_capacity(1 << 16);
            let more = rr.next_chunk(&mut Each(|_x, _y, p, t| evs.push((p, t)))).map_err(|e| format!("This file cannot be read: {e:?}"))?;
            for &(p, t) in &evs {
                if first.is_none() {
                    first = Some(t);
                }
                if t < t0 {
                    t0 = t;
                }
                t1 = t1.max(t);
                let b = ((t - t0) / BIN_US).max(0) as usize;
                if b < 1 << 22 {
                    if tape.len() <= b {
                        tape.resize(b + 1, 0);
                        on_tape.resize(b + 1, 0);
                    }
                    tape[b] += 1;
                    on_tape[b] += p as u32;
                }
            }
            events += evs.len() as u64;
            if let Some(t) = first {
                index.push((off, t));
                checkpoints.push(checkpoint);
            }
            if !more {
                break;
            }
        }
        if events == 0 {
            return Err("This file holds no events.".into());
        }
        let counters = rr.decoder.counters();
        let holes = counters.time_high_jumps;
        let sdk = rr.ledger();
        let lost = sdk.events_lost();
        let ledger = crate::state::Ledger {
            sdk: Some(serde_json::from_str(&sdk.to_json()).map_err(|e| format!("The SDK loss ledger cannot be read: {e}"))?),
            events_lost: lost.lo(),
            events_lost_hi: lost.hi(),
            // the SDK declares the physical end of a fully read RAW file (it cannot prove the camera stopped there);
            // that declared end alone leaves the file clean, every other loss or anomaly does not
            sdk_clean: sdk.is_clean_except_declared(),
            sdk_end_declared: !sdk.is_clean() && sdk.is_declared(),
            holes,
            out_of_range: counters.out_of_range_events,
            reserved: counters.reserved_words,
            before_base: counters.events_before_base,
            ..Default::default()
        };
        let reader = open_at(path, &head, 0, &breaks).map_err(|e| e.to_string())?;
        Ok(RawCursor { path: path.to_path_buf(), header: head, index, checkpoints, tape, on_tape, t0, t1, geo, reader, breaks, base_off: 0, pending: Vec::new(), idx: 0, eof: false, events, holes, ledger })
    }
}

impl Cursor for RawCursor {
    fn span(&self) -> (i64, i64) {
        (self.t0, self.t1)
    }
    fn seek(&mut self, t: i64) {
        // Start before equal timestamps, since one timestamp may straddle a chunk boundary.
        let k = self.index.partition_point(|&(_, ft)| ft < t).saturating_sub(1);
        let off = self.index.get(k).map_or(0, |e| e.0);
        if let Ok(mut r) = open_at(&self.path, &self.header, off, &self.breaks) {
            let fresh = off > 0 && self.breaks.iter().any(|b| b.offset == off);
            if let Some(checkpoint) = self.checkpoints.get(k).filter(|_| !fresh) { r.decoder = checkpoint.clone(); }
            self.reader = r;
            self.base_off = off;
        }
        self.pending.clear();
        self.idx = 0;
        self.eof = false;
    }
    fn feed(&mut self, upto: i64, f: &mut dyn FnMut(u16, u16, u8, i64)) -> bool {
        loop {
            while self.idx < self.pending.len() {
                let (x, y, p, t) = self.pending[self.idx];
                if t > upto {
                    return true;
                }
                f(x, y, p, t);
                self.idx += 1;
            }
            if self.eof {
                return false;
            }
            self.pending.clear();
            self.idx = 0;
            let pend = &mut self.pending;
            match self.reader.next_chunk(&mut Each(|x, y, p, t| pend.push((x, y, p, t)))) {
                Ok(true) => {}
                _ => self.eof = true,
            }
        }
    }
    fn bytes(&self) -> u64 {
        self.base_off + self.reader.payload_bytes_read()
    }
    fn tape(&self) -> Option<(i64, &[u32])> {
        Some((self.t0, &self.tape))
    }
    fn geometry(&self) -> (usize, usize) {
        self.geo
    }
}

/// Wire packets in memory: a clip's archive parts (each recovered whole when first needed, at most two kept) or the
/// replay buffer's segments. Decoded like the live view: `Follow` plus an EVT 2.1 decoder, seeded at the start of a
/// sensor frame on a seek.
pub struct PacketCursor {
    parts: Vec<PartRef>,
    pos: (usize, usize),
    dec: Evt21Decoder,
    follow: Follow,
    pending: Vec<(u16, u16, u8, i64)>,
    idx: usize,
    bytes: u64,
    loaded: Vec<usize>,
    /// Replay-buffer bytes this cursor may hold (see `extend`).
    hold_max: usize,
    /// Names of parts whose file could not be read.
    bad: Vec<String>,
    disk_gate: Option<Arc<tokio::sync::Semaphore>>,
    waiting_for_disk: bool,
    #[cfg(test)]
    pub(crate) disk_loads: usize,
}

pub struct PartRef {
    pub path: Option<PathBuf>,
    pub t0: i64,
    pub t1: i64,
    pub seg: Option<Arc<Seg>>,
}

fn fresh(origin: Option<i64>) -> Evt21Decoder {
    let d = Evt21Decoder::new().with_geometry(320, 320).with_time_base(TimeBase::Absolute);
    match origin {
        Some(o) if o > 0 => d.with_origin(o as u64),
        _ => d,
    }
}

/// Reads one archive part into a segment of wire packets (the reader returns each packet's wire bytes exactly).
pub fn load_part(path: &Path) -> Result<Seg, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let max = 4 * crate::clips::PART_WIRE;
    if file.metadata().map_err(|e| format!("{}: {e}", path.display()))?.len() > max {
        return Err("This clip part is too large to read.".into());
    }
    let mut bytes = Vec::new();
    file.take(max + 1).read_to_end(&mut bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() as u64 > max {
        return Err("This clip part is too large to read.".into());
    }
    let rec = unievent_record::recover(&bytes, unievent_record::Mode::PointInTime, &[], &[]).map_err(|e| format!("{}: {e:?}", path.display()))?;
    let mut s = Seg::default();
    let mut last_hi = 0i64;
    for r in rec.records {
        if let unievent_record::Body::Packet { seq, bytes: wire, .. } = r.body {
            let (lo, hi, kind) = match Packet::decode(&wire) {
                Ok(p) => {
                    let kind = match p.record {
                        Record::RawPacket(_) => 1,
                        Record::Clock { .. } => 2,
                        Record::Config(_) => 3,
                        _ => 4,
                    };
                    let (lo, hi) = p.ticks.map_or((last_hi, last_hi), |(a, b)| (a as i64, b as i64));
                    (lo, hi, kind)
                }
                Err(_) => continue,
            };
            if kind == 1 {
                last_hi = hi;
                if s.pk.iter().all(|p| p.kind != 1) {
                    s.t0 = lo;
                }
                s.t1 = s.t1.max(hi);
            }
            s.pk.push(Pk { off: s.bytes.len() as u32, len: wire.len() as u32, seq, lo, hi, arr_ns: r.arrival_ns, kind });
            s.bytes.extend_from_slice(&wire);
        }
    }
    Ok(s)
}

impl PacketCursor {
    pub fn new(parts: Vec<PartRef>) -> PacketCursor {
        PacketCursor { hold_max: usize::MAX, bad: Vec::new(), disk_gate: None, waiting_for_disk: false, #[cfg(test)] disk_loads: 0, parts, pos: (0, 0), dec: fresh(None), follow: Follow::default(), pending: Vec::new(), idx: 0, bytes: 0, loaded: Vec::new() }
    }

    fn part(&mut self, i: usize) -> Option<Arc<Seg>> {
        self.waiting_for_disk = false;
        if self.parts[i].seg.is_none() {
            let p = self.parts[i].path.clone()?;
            let _permit = if let Some(gate) = &self.disk_gate {
                match gate.clone().try_acquire_owned() {
                    Ok(p) => Some(p),
                    Err(_) => { self.waiting_for_disk = true; return None; }
                }
            } else { None };
            #[cfg(test)]
            { self.disk_loads += 1; }
            let s = match load_part(&p) {
                Ok(s) => Arc::new(s),
                Err(_) => {
                    let name = p.file_name().map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().into_owned());
                    if !self.bad.contains(&name) {
                        self.bad.push(name);
                    }
                    return None;
                }
            };
            self.parts[i].seg = Some(s);
            self.loaded.push(i);
            while self.loaded.len() > 2 {
                let j = self.loaded.remove(0);
                if self.parts[j].path.is_some() {
                    self.parts[j].seg = None;
                }
            }
        }
        self.parts[i].seg.clone()
    }
}

impl Cursor for PacketCursor {
    fn set_disk_gate(&mut self, gate: Arc<tokio::sync::Semaphore>) { self.disk_gate = Some(gate); }
    fn waiting_for_disk(&self) -> bool { self.waiting_for_disk }
    fn unreadable(&self) -> Vec<String> {
        self.bad.clone()
    }
    fn span(&self) -> (i64, i64) {
        (self.parts.first().map_or(0, |p| p.t0), self.parts.last().map_or(0, |p| p.t1))
    }
    fn seek(&mut self, t: i64) {
        if self.parts.is_empty() {
            return;
        }
        let pi = self.parts.partition_point(|p| p.t1 < t).min(self.parts.len().saturating_sub(1));
        let mut pos = (pi, 0usize);
        if let Some(s) = self.part(pi) {
            let mut k = s.pk.partition_point(|p| p.hi < t || p.kind != 1 && p.hi <= t);
            k = k.min(s.pk.len().saturating_sub(1));
            // back to the first packet of that sensor frame (the packets of one frame share its tick span)
            while k > 0 && s.pk[k - 1].lo == s.pk[k].lo && s.pk[k - 1].hi == s.pk[k].hi {
                k -= 1;
            }
            pos.1 = k;
            self.dec = fresh(s.pk.get(k).map(|p| p.lo));
        }
        self.pos = pos;
        self.follow = Follow::default();
        self.pending.clear();
        self.idx = 0;
    }
    fn feed(&mut self, upto: i64, f: &mut dyn FnMut(u16, u16, u8, i64)) -> bool {
        loop {
            while self.idx < self.pending.len() {
                let (x, y, p, t) = self.pending[self.idx];
                if t > upto {
                    return true;
                }
                f(x, y, p, t);
                self.idx += 1;
            }
            self.pending.clear();
            self.idx = 0;
            let (pi, k) = self.pos;
            if pi >= self.parts.len() {
                return false;
            }
            let Some(s) = self.part(pi) else {
                if self.waiting_for_disk { return true; }
                self.pos = (pi + 1, 0);
                continue;
            };
            if k >= s.pk.len() {
                self.pos = (pi + 1, 0);
                continue;
            }
            if s.pk[k].lo > upto && s.pk[k].kind == 1 {
                return true;
            }
            let wire = s.packet(k);
            self.bytes += wire.len() as u64;
            if let Ok(p) = Packet::decode(wire) {
                self.follow.before(&p, &mut self.dec);
                if let Record::RawPacket(b) = p.record {
                    let pend = &mut self.pending;
                    self.dec.decode(b, &mut Each(|x, y, pol, t| pend.push((x, y, pol, t))));
                }
            }
            self.pos = (pi, k + 1);
        }
    }
    fn bytes(&self) -> u64 {
        self.bytes
    }
    fn geometry(&self) -> (usize, usize) {
        (320, 320)
    }
    /// Adds the replay buffer's newer segments (the playhead keeps its place). A slow replay of the buffer would
    /// otherwise hold every segment the camera adds while it plays: past that many bytes the segments already
    /// played are let go first (`hold_max`, the buffer's own byte bound), and when the rest is still ahead of the playhead new segments are not taken.
    fn extend(&mut self, segs: Vec<Arc<Seg>>) -> Option<u64> {
        let mut held: usize = self.parts.iter().filter(|p| p.path.is_none()).filter_map(|p| p.seg.as_ref()).map(|s| s.bytes.len()).sum();
        let mut accepted = None;
        for s in segs {
            // Evidence-only segments hold no events and need no playback metadata.
            if s.bytes.is_empty() {
                accepted = Some(s.n);
                continue;
            }
            let mut i = 0;
            while held.saturating_add(s.bytes.len()) > self.hold_max && i < self.pos.0 {
                if let Some(old) = self.parts[i].seg.as_ref() {
                    held -= old.bytes.len();
                }
                i += 1;
            }
            if i > 0 {
                self.parts.drain(..i);
                self.pos.0 -= i;
                self.loaded.retain_mut(|j| {
                    if *j < i { false } else { *j -= i; true }
                });
            }
            if held.saturating_add(s.bytes.len()) > self.hold_max {
                return accepted;
            }
            held += s.bytes.len();
            accepted = Some(s.n);
            self.parts.push(PartRef { path: None, t0: s.t0, t1: s.t1, seg: Some(s) });
        }
        accepted
    }
}

pub enum Src {
    /// A recorded clip: its metadata and its parts.
    Clip { meta: Value, parts: Vec<PartRef> },
    File(PathBuf),
    /// The replay buffer, from `behind_us` behind the live picture, playing at `speed` or paused.
    Ring { behind_us: i64, speed: f64, play: bool },
}

pub enum Cmd {
    Open(Src),
    /// The caller reserves admission immediately; ownership crosses the queue until opening finishes.
    AdmittedOpen(Src, tokio::sync::OwnedSemaphorePermit),
    Close,
    Play,
    Pause,
    /// To an absolute sensor time.
    Seek(i64),
    Step(i32),
    Speed(f64),
    Loop(Option<(i64, i64)>, bool),
    #[cfg(test)]
    TestTick(std::sync::mpsc::Sender<()>),
}

/// Frame flag: the picture's history was cut by the accumulator's event bound (display only).
pub const FLAG_TRUNCATED: u8 = 32;
/// The span the playback rate covers.
const RATE_US: i64 = 100_000;
/// Header flag: a live frame whose step from the previous one is not exactly one display period (the clock held,
/// caught up or resynchronised); every other live frame is one period after the last.
pub const FLAG_CLOCK: u8 = 64;
/// Header flag: a live frame drawn after a declared gap; the picture holds no event from before the gap.
pub const FLAG_GAP: u8 = 128;

/// Renders one frame from `r` at `t` with the main settings (its afterglow covering the `step` of sensor time since the
/// last frame), plus the tiles when a client shows the Views page and they are due, and the deflated copies when a
/// client takes them. It is published only if the drawer (`by_player`) still owns the view in the owner generation
/// read before drawing.
#[allow(clippy::too_many_arguments)]
pub fn render_frame(sh: &Shared, r: &mut Renderer, cfg: &RenderCfg, t: i64, step: i64, source: &'static str, paused: bool, t_arr: u64, flags: u8, by_player: bool) -> Arc<Frame> {
    let frame_at = crate::perf::start();
    let gen = sh.owner_gen();
    let advance_at = crate::perf::start();
    r.advance(t);
    crate::perf::finish("window_advance", advance_at);
    let main_at = crate::perf::start();
    let (main, n) = r.main_plane_step(cfg, t, step);
    crate::perf::finish("render_main", main_at);
    let (tot, on) = r.acc.rate_in(t - 100_000, t);
    let views_on = sh.views_clients.load(Relaxed) > 0;
    let lb = if views_on { cfg.lookback_us().max(lock(&sh.views).lookback_us()) } else { cfg.lookback_us() };
    let truncated = r.acc.span(t - lb, t).2;
    let (tiles, info) = if views_on && r.tiles_due(sh) {
        let v = *lock(&sh.views);
        let tiles_at = crate::perf::start();
        let (t, i) = r.tiles(&v, cfg, t, sh.views_px.load(Relaxed) as usize);
        crate::perf::finish("render_tiles", tiles_at);
        crate::perf::count("tiles_bundles_produced", 1);
        (t, Some(i))
    } else {
        if !views_on {
            if cfg.mode != crate::engine::Mode::Rhythm {
                r.want_rhythm(false, 0, t);
            }
            r.rhythm_tile = None;
            lock(&sh.latest_tiles).take();
        }
        (Vec::new(), None)
    };
    let flags = flags | if truncated { FLAG_TRUNCATED } else { 0 };
    let z = sh.deflate_clients.load(Relaxed) > 0;
    let zip_at = crate::perf::start();
    let main_z = if z { crate::engine::deflate(&main.data) } else { None };
    let tiles_z = if z { tiles.iter().map(|p| crate::engine::deflate(&p.data)).collect() } else { Vec::new() };
    crate::perf::finish("compress_main_and_tiles", zip_at);
    let seq = sh.seq.fetch_add(1, Relaxed).wrapping_add(1);
    let f = Arc::new(Frame {
        seq,
        flags: flags | if paused { 4 } else { 0 },
        t_us: t,
        t_arr_us: t_arr,
        cfg: *cfg,
        main,
        main_z,
        events_in_window: n,
        rate: [tot * 10, on * 10, (tot - on) * 10],
        paused,
        source,
        tiles,
        tiles_z,
        tiles_info: info,
        gen,
    });
    // a frame of the previous owner is not sent: it would follow the next owner's first
    crate::perf::render_delay();
    let publish_at = crate::perf::start();
    sh.publish(f.clone(), by_player);
    crate::perf::finish("publish", publish_at);
    crate::perf::finish("render_frame_total", frame_at);
    crate::perf::count("frames_produced", 1);
    crate::perf::gauge("produced_seq", seq as i64);
    crate::perf::gauge("produced_frame_sensor_us", t);
    crate::perf::gauge("produced_frame_mono_us", sh.mono_us() as i64);
    f
}

/// A live picture at `t` for a motion snapshot, drawn while the player owns the view; never published.
pub fn still_frame(r: &mut Renderer, cfg: &RenderCfg, t: i64) -> Arc<Frame> {
    r.advance(t);
    let (main, n) = r.main_plane(cfg, t);
    let (tot, on) = r.acc.rate_in(t - 100_000, t);
    Arc::new(Frame {
        seq: 0,
        flags: 0,
        t_us: t,
        t_arr_us: 0,
        cfg: *cfg,
        main,
        main_z: None,
        events_in_window: n,
        rate: [tot * 10, on * 10, (tot - on) * 10],
        paused: false,
        source: "live",
        tiles: Vec::new(),
        tiles_z: Vec::new(),
        tiles_info: None,
        gen: 0,
    })
}

/// The transport fields that name a frame's source and how it plays, written whole before that frame is published.
fn identity(tr: &mut Transport, p: &Play, t0: i64, t1: i64) {
    tr.mode = p.kind;
    let (w, h) = p.cur.geometry();
    let factor = p.fit.f as usize;
    tr.geometry = [w.div_ceil(factor) as u16, h.div_ceil(factor) as u16];
    tr.shrink_factor = p.fit.f;
    tr.playing = p.playing;
    tr.speed = p.speed;
    tr.t_us = p.t;
    tr.t0_us = t0;
    tr.t1_us = t1;
    tr.clip = p.meta.clone();
    tr.loop_ab = p.loop_ab;
    tr.looping = p.looping;
    tr.ended = p.ended;
    tr.decimated = p.decimated;
}

/// Hands the main view to an opened source with that source's own transport, in the same step as the new
/// owner generation, so a page that matches a frame's generation also names the frame's clip.
fn take_view(sh: &Shared, p: &Play) -> u32 {
    let (t0, t1) = p.cur.span();
    let mut tr = Transport::default();
    identity(&mut tr, p, t0, t1);
    sh.set_owner(Some(tr))
}

struct Play {
    cur: Box<dyn Cursor>,
    r: Renderer,
    fit: Fit,
    kind: &'static str,
    t: i64,
    fed_to: i64,
    playing: bool,
    speed: f64,
    loop_ab: Option<(i64, i64)>,
    looping: bool,
    file_loop: bool,
    ended: bool,
    meta: Option<Value>,
    /// (instant, sensor time played, source bytes read): the achieved speed and bandwidth, unaffected by seeks and loops.
    hist: Vec<(Instant, i64, u64)>,
    played: i64,
    /// Sensor time owed to the next frame (below 1 us).
    frac: f64,
    read: u64,
    decimated: bool,
    ring_n: u64,
    /// Lookback of the last rebuild; a larger need (tiles shown) rebuilds.
    built_lb: i64,
    /// The camera start the replay buffer was opened in; a restart ends the replay.
    ring_gen: u64,
    /// Unreadable parts already reported.
    bad_seen: usize,
    /// Every event fed (before the noise filter) per 10 ms of sensor time, and its ON events: the source's own rate
    /// at the playhead.
    raw: VecDeque<(i64, u64, u64)>,
    /// Events after these times are counted into `raw` and go through the noise filter (`fed_to`: drawn too).
    count_from: i64,
    filt_from: i64,
}

impl Play {
    /// Starts the picture again at the playhead: the events of the lookback, and before them `WARM_US` that only the
    /// noise filter sees, so the first drawn events find their neighbours.
    fn rebuild(&mut self, lookback: i64, fast: bool, vf: Option<&mut noise::View>) {
        self.r.clear();
        self.raw.clear();
        let mut lb = lookback;
        self.decimated = false;
        if fast && lb > 150_000 {
            lb = 150_000;
            self.decimated = true;
        }
        let warm = if vf.as_ref().is_some_and(|v| v.mode.baf().is_some()) { noise::WARM_US } else { 0 };
        // the rate needs the full 100 ms before the playhead, whatever the picture's window
        self.count_from = self.t - RATE_US;
        self.filt_from = self.t - lb - warm;
        self.cur.seek(self.count_from.min(self.filt_from));
        self.fed_to = self.t - lb;
        let vf = vf.map(|v| {
            v.fresh();
            v
        });
        self.feed(vf);
    }

    /// One tick of the picture at the playhead: the fixed window the source's recorded rates give here (`tape`), then
    /// the new events (continuous play), or the whole lookback again after a jump, a gap, a longer lookback, or a new
    /// window: events kept from earlier frames were decided with the old window, and a seek here decides every one
    /// with the new window, so the picture is the same however the playhead got here.
    #[allow(clippy::too_many_arguments)]
    fn tick(&mut self, vf: Option<&mut noise::View>, tape: Option<&(i64, i64, Vec<u32>)>, active: u64, lb: i64, adv: i64, fast: bool, jump: bool) {
        let mut vf = vf;
        let mut window_changed = false;
        if let Some(v) = vf.as_deref_mut() {
            let dt = tape.filter(|_| v.mode.baf().is_some()).map(|(t0, bin, b)| noise::playback_dt(*t0, b, *bin, self.t, active));
            v.flush(&mut |_, _, _, _| {});
            window_changed = v.fixed() != dt;
            v.set_fixed(dt);
        }
        if jump || window_changed || self.t < self.fed_to || self.t - self.fed_to > lb.max(adv * 2).max(200_000) || (fast && adv > 150_000) || lb > self.built_lb {
            self.rebuild(lb, fast, vf);
            self.built_lb = lb;
        } else {
            self.feed(vf);
        }
    }

    /// Feeds the events up to the playhead through the noise filter into the picture; events at or before `fed_to`
    /// only warm the filter.
    fn feed(&mut self, vf: Option<&mut noise::View>) {
        let b0 = self.cur.bytes();
        let Play { cur, r, fit, raw, fed_to, t, count_from, filt_from, .. } = self;
        let (fit, lo, upto, clo, flo) = (*fit, *fed_to, *t, *count_from, *filt_from);
        let mut count = |t: i64, p: u8| {
            if t <= clo {
                return;
            }
            let b = t.div_euclid(10_000);
            match raw.back_mut() {
                Some(last) if last.0 == b => {
                    last.1 += 1;
                    last.2 += p as u64;
                }
                _ => raw.push_back((b, 1, p as u64)),
            }
        };
        match vf {
            Some(v) => {
                let acc = &mut r.acc;
                cur.feed(upto, &mut |x, y, p, t| {
                    let (x, y) = fit.map(x, y);
                    count(t, p);
                    if t <= flo {
                        return;
                    }
                    if v.push(x, y, p, t) {
                        v.flush(&mut |x, y, p, t| {
                            if t > lo {
                                acc.push(x, y, p, t)
                            }
                        });
                    }
                });
                v.flush(&mut |x, y, p, t| {
                    if t > lo {
                        acc.push(x, y, p, t)
                    }
                });
            }
            None => {
                cur.feed(upto, &mut |x, y, p, t| {
                    count(t, p);
                    if t > lo {
                        let (x, y) = fit.map(x, y);
                        r.acc.push(x, y, p, t);
                    }
                });
            }
        }
        while raw.front().is_some_and(|f| (f.0 + 1) * 10_000 <= upto - RATE_US) {
            raw.pop_front();
        }
        self.fed_to = self.t;
        self.count_from = self.t;
        self.filt_from = self.t;
        self.read += self.cur.bytes().saturating_sub(b0);
    }

    /// Events and ON events per second the source holds over the 100 ms before the playhead, before the noise filter.
    fn raw_rate(&self) -> (u64, u64) {
        let lo = (self.t - RATE_US).div_euclid(10_000);
        let (n, on) = self.raw.iter().filter(|b| b.0 >= lo).fold((0, 0), |a, b| (a.0 + b.1, a.1 + b.2));
        (n * 1_000_000 / RATE_US as u64, on * 1_000_000 / RATE_US as u64)
    }
}

/// A source's rate tape for the filter window: `(t0, bin_us, events per bin)`, from a RAW file's index or a clip's
/// rate history; none for the replay buffer, which keeps the adaptive window from the seek point on.
fn source_tape(p: &Play) -> Option<(i64, i64, Vec<u32>)> {
    if let Some((t0, b)) = p.cur.tape() {
        return Some((t0, BIN_US, b.to_vec()));
    }
    let m = p.meta.as_ref()?;
    let rate = m.get("rate")?;
    let bin = rate.get("bin_us")?.as_i64()?;
    let ev: Vec<u32> = rate.get("ev_s")?.as_array()?.iter().map(|v| (v.as_u64().unwrap_or(0) * bin as u64 / 1_000_000) as u32).collect();
    Some((m.get("t0_us")?.as_i64()?, bin, ev))
}

const COMMAND_BATCH: usize = 64;

fn drain_commands(rx: &Receiver<Cmd>, cmds: &mut Vec<Cmd>) {
    // Count received commands rather than the coalesced length: producers cannot extend this pass indefinitely.
    for _ in cmds.len()..COMMAND_BATCH {
        let Ok(c) = rx.try_recv() else { break };
        match &c {
            Cmd::Seek(_) | Cmd::Speed(_) => {
                let replace = cmds.iter().rposition(|previous| {
                    matches!((&c, previous), (Cmd::Seek(_), Cmd::Seek(_)) | (Cmd::Speed(_), Cmd::Speed(_)))
                        || !matches!(previous, Cmd::Seek(_) | Cmd::Speed(_))
                });
                if let Some(k) = replace.filter(|&k| matches!((&c, &cmds[k]), (Cmd::Seek(_), Cmd::Seek(_)) | (Cmd::Speed(_), Cmd::Speed(_)))) {
                    cmds.remove(k);
                }
            }
            _ => {}
        }
        cmds.push(c);
    }
}

/// The player thread: waits for a source, then plays it on the display clock until closed.
pub fn run(sh: Arc<Shared>, rx: Receiver<Cmd>) {
    run_inner(sh, rx, false)
}

fn run_inner(sh: Arc<Shared>, rx: Receiver<Cmd>, manual: bool) {
    // the noise filter of this view lane, rebuilt when the mask changes (`vf` borrows `nb`)
    let mut nb = noise::Bufs::default();
    let mut nf = noise::Follow::read(&sh);
    nb.set_mask(nf.mask.as_deref());
    let mut base = Counts::default();
    let mut vf = noise::View::new(&mut nb.state, &nb.mask, nf.mode, base).ok();
    let mut pl: Option<Play> = None;
    // the open source's rate tape, for the filter's window at the playhead (`noise::playback_dt`)
    let mut tape: Option<(i64, i64, Vec<u32>)> = None;
    let mut next = Instant::now();
    loop {
        let wait = if pl.is_some() { next.saturating_duration_since(Instant::now()) } else { Duration::from_millis(200) };
        let mut cmds = Vec::new();
        let received = if manual { rx.recv().map_err(|_| RecvTimeoutError::Disconnected) } else { rx.recv_timeout(wait) };
        match received {
            Ok(c) => cmds.push(c),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return,
        }
        drain_commands(&rx, &mut cmds);
        #[cfg(test)]
        if manual {
            while !cmds.iter().any(|c| matches!(c, Cmd::TestTick(_))) {
                match rx.recv() { Ok(c) => cmds.push(c), Err(_) => return }
            }
        }
        let cfg = *lock(&sh.cfg);
        let period = cfg.period_us();
        let mut jump = false;
        #[cfg(test)]
        struct TickAck(Option<std::sync::mpsc::Sender<()>>);
        #[cfg(test)]
        impl Drop for TickAck { fn drop(&mut self) { if let Some(tx) = self.0.take() { let _ = tx.send(()); } } }
        #[cfg(test)]
        let mut tick_ack = TickAck(None);
        for c in cmds {
            let (c, permit) = match c {
                Cmd::AdmittedOpen(src, permit) => (Cmd::Open(src), Some(permit)),
                c => (c, None),
            };
            match c {
                #[cfg(test)]
                Cmd::TestTick(tx) => { tick_ack.0 = Some(tx); }
                Cmd::Open(src) => {
                    let opened = match permit {
                        Some(permit) => open_admitted(&sh, src, permit),
                        None => open(&sh, src),
                    };
                    match opened {
                        Ok(p) => {
                            tape = source_tape(&p);
                            take_view(&sh, &p);
                            pl = Some(p);
                            jump = true;
                            next = Instant::now();
                        }
                        Err(e) => {
                            sh.event("error", "file_error", &e, json!({}));
                            lock(&sh.transport).message = Some(e);
                        }
                    }
                }
                Cmd::AdmittedOpen(..) => unreachable!("normalized above"),
                Cmd::Close => {
                    pl = None;
                    sh.set_owner(None);
                }
                _ if pl.is_none() => {}
                Cmd::Play => {
                    let p = pl.as_mut().expect("open");
                    let (t0, t1) = p.cur.span();
                    if p.t >= t1 - period {
                        p.t = p.loop_ab.filter(|_| p.looping).map_or(t0, |ab| ab.0);
                        jump = true;
                    }
                    p.playing = true;
                    p.ended = false;
                }
                Cmd::Pause => pl.as_mut().expect("open").playing = false,
                Cmd::Seek(t) => {
                    let p = pl.as_mut().expect("open");
                    let (t0, t1) = p.cur.span();
                    p.t = within(t, t0, t1);
                    p.ended = false;
                    jump = true;
                }
                Cmd::Step(n) => {
                    let p = pl.as_mut().expect("open");
                    let (t0, t1) = p.cur.span();
                    let step = cfg.window_us.max(1_000) as i64;
                    p.playing = false;
                    p.t = within(p.t.saturating_add(n as i64 * step), t0, t1);
                    jump = n < 0;
                }
                Cmd::Speed(x) => pl.as_mut().expect("open").speed = x.clamp(0.001, 100.0),
                Cmd::Loop(ab, on) => {
                    let p = pl.as_mut().expect("open");
                    let (t0, t1) = p.cur.span();
                    // endpoints inside the source and at least one microsecond apart, else no loop
                    p.loop_ab = ab.map(|(a, b)| (within(a, t0, t1), within(b, t0, t1))).filter(|(a, b)| b > a);
                    p.looping = on && p.loop_ab.is_some();
                }
            }
        }
        // a new noise choice or mask: a new filter for a new mask, and the picture drawn again with it
        if sh.noise_gen.load(Relaxed) != nf.gen {
            let next_nf = noise::Follow::read(&sh);
            if nf.mask_changed(&next_nf) {
                base = vf.as_ref().map_or(base, |v| v.counts());
                drop(vf);
                nb.set_mask(next_nf.mask.as_deref());
                vf = noise::View::new(&mut nb.state, &nb.mask, next_nf.mode, base).ok();
            } else if let Some(v) = vf.as_mut() {
                v.set_mode(next_nf.mode, &mut |_, _, _, _| {});
            }
            nf = next_nf;
            jump = true;
        }
        let Some(p) = pl.as_mut() else { continue };
        let now = if manual { next } else { Instant::now() };
        if now < next && !jump {
            continue;
        }
        next += Duration::from_micros(period as u64);
        if now > next + Duration::from_micros(2 * period as u64) {
            next = now + Duration::from_micros(period as u64);
        }
        let (mut t0, mut t1) = p.cur.span();
        // the replay buffer grows while it is played: take its new segments
        if p.kind == "ring" {
            let (segs, gen) = {
                let mut r = lock(&sh.ring);
                if p.playing && p.t >= t1 - 4 * period {
                    r.close();
                }
                let g = p.ring_gen;
                (r.since(p.ring_n).into_iter().filter(|s| s.gen == g).collect::<Vec<_>>(), r.gen)
            };
            if gen != p.ring_gen {
                pl = None;
                sh.set_owner(None);
                sh.event("info", "back_to_live", "The camera restarted, so the replay ended. Back to live.", json!({}));
                continue;
            }
            if !segs.is_empty() {
                if segs[0].n > p.ring_n.saturating_add(1) {
                    pl = None;
                    sh.set_owner(None);
                    sh.event("warn", "replay_expired", "The replay buffer no longer holds the next segment, so replay ended and returned to live.", json!({}));
                    continue;
                }
                if let Some(n) = p.cur.extend(segs) {
                    p.ring_n = n;
                }
                (t0, t1) = p.cur.span();
            }
        }
        let before_tick = (p.t, p.played, p.frac, p.playing, p.ended);
        // the fraction of a microsecond carries over, so 1/1000x advances 16.667 us per frame on average, not 17
        let exact = p.speed * period as f64 + p.frac;
        let adv = exact.floor() as i64;
        p.frac = if p.playing { exact - adv as f64 } else { 0.0 };
        if p.playing && !jump {
            p.t += adv.max(1);
            p.played += adv.max(1);
            if let (true, Some((a, b))) = (p.looping, p.loop_ab) {
                if p.t >= b {
                    p.t = a + (p.t - b) % (b - a);
                    jump = true;
                }
            }
            if p.t >= t1 {
                if p.kind == "ring" {
                    // caught up with the live picture: back to live
                    pl = None;
                    sh.set_owner(None);
                    sh.event("info", "back_to_live", "The replay caught up with the live picture. Speed is 1x.", json!({}));
                    continue;
                }
                if p.file_loop {
                    p.t = t0;
                    jump = true;
                } else {
                    p.t = t1;
                    p.playing = false;
                    p.ended = true;
                }
            }
        }
        let fast = p.playing && p.speed > 3.0;
        // the tiles need their own history when a client shows them
        let lb = if sh.views_clients.load(Relaxed) > 0 { cfg.lookback_us().max(lock(&sh.views).lookback_us()) } else { cfg.lookback_us() };
        // a recorded source: the window its own rates give at the playhead, the same however it was reached
        let active = (noise::N - nf.mask.as_ref().map_or(0, |m| m.xy.len())) as u64;
        p.tick(vf.as_mut(), tape.as_ref(), active, lb, adv, fast, jump);
        if p.cur.waiting_for_disk() {
            if !jump { (p.t, p.played, p.frac, p.playing, p.ended) = before_tick; }
            // Partial feeding was not published; rebuild the same target on the next tick.
            p.built_lb = 0;
            lock(&sh.transport).message = Some("Waiting for the disk".into());
            continue;
        }
        // what this lane's filter hid from the replayed picture; playing a file, it is the display line itself
        if let Some(v) = vf.as_ref() {
            let c = v.counts();
            let mut l = lock(&sh.ledger);
            l.replay_filtered = c.excluded();
            l.replay_label = v.mode.label().to_string();
            if !sh.live {
                l.filtered_display = c.excluded();
                l.filter_masked = c.masked;
                l.filter_unsupported = c.unsupported + c.unsupported_uncertain;
                l.filter_label = v.mode.label().to_string();
            }
        }
        let bad = p.cur.unreadable();
        if bad.len() > p.bad_seen {
            p.bad_seen = bad.len();
            let e = format!("Part of this clip cannot be read, so playback skips it: {}", bad[bad.len() - 1]);
            sh.event("warn", "part_unreadable", &e, json!({}));
        }
        // the transport this frame belongs to goes out first: a page never gets a frame ahead of its source's metadata
        identity(&mut lock(&sh.transport), p, t0, t1);
        let flags = if jump { 8 } else { 0 };
        let f = render_frame(&sh, &mut p.r, &cfg, p.t, period, p.kind, !p.playing, 0, flags | if p.decimated { 16 } else { 0 }, true);
        if f.paused {
            *lock(&sh.peak_frame) = None;
        }
        // achieved speed over the last second
        p.hist.push((now, p.played, p.read));
        p.hist.retain(|h| now.duration_since(h.0) <= Duration::from_millis(1100));
        let (speed_eff, bw) = match (p.hist.first(), p.hist.last()) {
            (Some(a), Some(b)) if b.0 > a.0 && p.playing => {
                let dt = b.0.duration_since(a.0).as_secs_f64();
                ((b.1 - a.1) as f64 / 1e6 / dt, b.2.saturating_sub(a.2) as f64 * 8.0 / dt / 1e6)
            }
            _ => (0.0, 0.0),
        };
        let mut tr = lock(&sh.transport);
        identity(&mut tr, p, t0, t1);
        tr.speed_eff = speed_eff;
        tr.capped = p.playing && p.speed > 1.5 && speed_eff > 0.0 && speed_eff < p.speed * 0.8;
        tr.truncated = f.flags & FLAG_TRUNCATED != 0;
        // the source's rates before the filter (all and ON), and what the picture shows apart
        let (raw_ev, raw_on) = p.raw_rate();
        tr.shown_s = f.rate[0];
        tr.ev_s = raw_ev;
        tr.on_s = raw_on;
        tr.bw_mbps = bw;
        tr.message = if bad.is_empty() { None } else { Some(format!("Some clip parts cannot be read, so playback skips them: {}.", bad.join(", "))) };
        tr.unreadable = bad;
        drop(tr);
        if !sh.live {
            // playing a file: the noise section's line reads this lane's filter (live, the live thread writes it)
            let (ev, shown) = (raw_ev, f.rate[0]);
            let hidden = if ev > 0 { 1.0 - (shown as f64 / ev as f64).min(1.0) } else { 0.0 };
            lock(&sh.noise).view = json!({ "mode": nf.mode.name(), "dt_ms": vf.as_ref().and_then(|v| v.dt_us()).map(|d| d as f64 / 1000.0),
                "hidden_share": hidden, "sensor_ev_s": ev, "shown_ev_s": shown });
        }
    }
}

fn open(sh: &Arc<Shared>, src: Src) -> Result<Play, String> {
    let permit = sh.heavy.clone().try_acquire_owned().map_err(|_| crate::BUSY.to_string())?;
    open_admitted(sh, src, permit)
}

fn open_admitted(sh: &Arc<Shared>, src: Src, _permit: tokio::sync::OwnedSemaphorePermit) -> Result<Play, String> {
    let cfg = *lock(&sh.cfg);
    let ring_gen = lock(&sh.ring).gen;
    let (cur, kind, meta, start, playing, speed, file_loop, ring_n): (Box<dyn Cursor>, &'static str, Option<Value>, Option<i64>, bool, f64, bool, u64) = match src {
        Src::File(path) => {
            let c = crate::filecur::FileCursor::open(&path)?;
            let (t0, t1) = c.span();
            let name = path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
            if !sh.live {
                *lock(&sh.ledger) = c.ledger().clone();
                sh.set_source(|s| {
                    s.kind = "file".into();
                    s.name = name.clone();
                    s.state = "playing".into();
                    s.message = None;
                    s.geometry = [c.geometry().0 as u16, c.geometry().1 as u16];
                    s.path = Some(path.display().to_string());
                });
            }
            let meta = json!({
                "id": crate::clips::file_id(&path), "name": name, "kind": "file", "format": c.format(), "t0_us": t0, "dur_us": t1 - t0, "events": c.events(),
                "geometry": [c.geometry().0, c.geometry().1], "path": path.display().to_string(), "holes": c.holes(),
                "ledger": c.ledger().json(false),
            });
            (Box::new(c), "file", Some(meta), None, true, 1.0, !sh.live, 0)
        }
        Src::Clip { meta, parts } => {
            if parts.is_empty() || parts.iter().any(|p| p.path.is_none() || p.t1 < p.t0) || parts.windows(2).any(|w| w[1].t0 < w[0].t0) {
                return Err("This clip's metadata is damaged, so it cannot be played.".into());
            }
            (Box::new(PacketCursor::new(parts)), "clip", Some(meta), None, true, 1.0, false, 0)
        }
        Src::Ring { behind_us, speed, play } => {
            let (segs, hold) = {
                let mut r = lock(&sh.ring);
                r.close();
                let hold = r.max_bytes as usize;
                let g = r.gen;
                let segs: Vec<Arc<Seg>> = r.since(0).into_iter().filter(|s| s.gen == g).collect();
                (segs, hold)
            };
            if segs.is_empty() {
                return Err("The replay buffer is empty: no camera data yet.".into());
            }
            let mut pc = PacketCursor::new(Vec::new());
            pc.hold_max = hold;
            let n = Cursor::extend(&mut pc, segs).ok_or_else(|| "The replay buffer is too large to open within its memory limit.".to_string())?;
            if pc.parts.is_empty() {
                return Err("The replay buffer is empty: no camera data yet.".into());
            }
            let disp = lock(&sh.live_stats).t_display_us;
            let (a, b) = pc.span();
            let t = if disp > 0 { disp - behind_us } else { b - behind_us };
            (Box::new(pc), "ring", None, Some(within(t, a, b)), play, speed, false, n)
        }
    };
    let (w, h) = cur.geometry();
    let (t0, _) = cur.span();
    let mut p = Play {
        cur,
        r: Renderer::new(320, 320),
        fit: Fit::new(w, h),
        kind,
        t: start.unwrap_or(t0),
        fed_to: i64::MIN,
        playing,
        speed,
        loop_ab: None,
        looping: false,
        file_loop,
        ended: false,
        meta,
        hist: Vec::new(),
        played: 0,
        frac: 0.0,
        read: 0,
        decimated: false,
        ring_n,
        built_lb: 0,
        ring_gen,
        bad_seen: 0,
        raw: VecDeque::new(),
        count_from: i64::MIN,
        filt_from: i64::MIN,
    };
    p.rebuild(cfg.lookback_us(), false, None);
    p.built_lb = cfg.lookback_us();
    p.cur.set_disk_gate(sh.heavy.clone());
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_path(name: &str) -> PathBuf {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        crate::test_root().join(format!("studio-player-{}-{}-{name}", std::process::id(), N.fetch_add(1, Relaxed)))
    }

    fn replay_segment(n: u64, bytes: usize) -> Arc<Seg> {
        let t0 = n as i64 * 100_000;
        Arc::new(Seg {
            n, gen: 1, t0, t1: t0 + 99_999, bytes: vec![0; bytes].into(),
            pk: if bytes == 0 { Vec::new() } else { vec![Pk { off: 0, len: bytes as u32, seq: n, lo: t0 + 1, hi: t0 + 99_999, arr_ns: 0, kind: 1 }] },
            ..Seg::default()
        })
    }

    fn tick(tx: &std::sync::mpsc::Sender<Cmd>) {
        let (done, finished) = std::sync::mpsc::channel();
        tx.send(Cmd::TestTick(done)).unwrap();
        finished.recv().unwrap();
    }

    #[test]
    fn front_door_playback_final_frame_equals_the_painter() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hand_wave2_6chunks.raw");
        let sh = Shared::new(scratch_path("painter-end"), true);
        lock(&sh.noise).mode = crate::noise::Mode::All;
        let cfg = lock(&sh.cfg).clone();
        let theme = crate::snap::Theme::from_json(None);
        let (tx, rx) = std::sync::mpsc::channel();
        let shared = sh.clone();
        let player = std::thread::spawn(move || run_inner(shared, rx, true));
        tx.send(Cmd::Open(Src::File(path.clone()))).unwrap();
        tick(&tx);
        tx.send(Cmd::Play).unwrap();
        let mut shown: Vec<(i64, Vec<u8>)> = Vec::new();
        for _ in 0..10_000 {
            tick(&tx);
            if let Some(f) = sh.frames.borrow().clone() {
                if shown.last().is_none_or(|l| l.0 != f.t_us) {
                    shown.push((f.t_us, crate::snap::to_rgb(&f.main, &theme, 1).2));
                }
            }
            if lock(&sh.transport).ended {
                break;
            }
        }
        drop(tx);
        player.join().unwrap();
        let mut c = crate::filecur::FileCursor::open(&path).unwrap();
        let (w, h) = c.geometry();
        let (mut x, mut y, mut p, mut t) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        c.feed(i64::MAX, &mut |a, b, q, s| {
            x.push(a);
            y.push(b);
            p.push(q);
            t.push(s);
        });
        let show = unievent_show::Theme::named("okabe").unwrap();
        let mut painter = unievent_show::Painter::new((w as u16, h as u16), &show, unievent_show::Pol::Both, cfg.window_us as i64, cfg.period_us(), cfg.afterglow).unwrap();
        let mut frames = Vec::new();
        painter.feed(&x, &y, &p, &t, usize::MAX, &mut frames);
        frames.extend(painter.finish());
        assert!(lock(&sh.transport).ended && shown.len() > 3, "playback did not reach the end: {} frames", shown.len());
        let (last, end) = (shown.last().unwrap(), frames.last().unwrap());
        assert!(last.0 == end.0 && last.1 == end.1, "PLAYBACK_FINAL_FRAME_MUST_EQUAL_THE_PAINTER: playback ends at {}, the painter at {}", last.0, end.0);
        for f in &frames {
            let same = shown.iter().find(|s| s.0 == f.0);
            assert!(same.is_some_and(|s| s.1 == f.1), "painter frame at {} differs from playback", f.0);
        }
    }

    fn lossy_sdk_fixture(name: &str) -> std::path::PathBuf {
        let mut raw = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw")).unwrap();
        raw.extend_from_slice(&((1u64 << 60) | (400 << 43) | (5 << 32) | 1).to_le_bytes());
        let dir = scratch_path(name);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("lossy.raw");
        std::fs::write(&path, raw).unwrap();
        path
    }

    #[test]
    fn file_loss_line_uses_the_sdk_reader_ledger() {
        let path = lossy_sdk_fixture("player-lossy-fixture");
        let path_dir = path.parent().unwrap().to_path_buf();
        assert!(path.is_file(), "required SDK fixture is absent: {}", path.display());
        let mut rr = RawReader::new(File::open(&path).unwrap(), TimeBase::Absolute).unwrap();
        rr.decode_all(&mut Each(|_, _, _, _| {})).unwrap();
        let expected = rr.ledger();
        assert_eq!(expected.events_lost().lo(), 1, "the SDK fixture must exercise one known lost event");
        let sh = Shared::new(scratch_path("player-file-ledger"), false);
        let mut p = open(&sh, Src::File(path)).unwrap();
        let v = lock(&sh.ledger).json(false);
        // Independent SDK readers have distinct acquisition ids; compare every record/anomaly/overlap
        // while retaining the branch and incident identities within each acquisition.
        let normalize = |mut sdk: Value| {
            if let Some(pairs) = sdk["overlaps"].as_array_mut() {
                for pair in pairs {
                    for id in pair.as_array_mut().unwrap() {
                        let local = id.as_str().unwrap().split_once('.').unwrap().1.to_string();
                        *id = json!(local);
                    }
                }
            }
            sdk
        };
        assert_eq!(normalize(v["sdk"].clone()), normalize(serde_json::from_str::<Value>(&expected.to_json()).unwrap()));
        assert_eq!(v["events_lost"], expected.events_lost().lo());
        assert_eq!(v["events_lost_hi"], json!(expected.events_lost().hi()));
        assert_eq!(v["state"], "lossy");
        let summary = v["summary"].as_str().unwrap();
        assert!(summary.contains("1") && summary.contains("lost event"), "{summary}");
        assert!(summary.contains("at least") && summary.contains("unknown"), "SDK EOF uncertainty must remain visible: {summary}");
        let end = p.cur.span().1;
        p.cur.seek(end);
        p.cur.feed(i64::MAX, &mut |_, _, _, _| {});
        assert_eq!(lock(&sh.ledger).json(false)["sdk"], v["sdk"], "playback and seeking must not recount file loss");
        let _ = std::fs::remove_dir_all(path_dir);
        let _ = std::fs::remove_dir_all(&sh.data_dir);
    }

    /// OpenEvent declares the physical end of a fully read RAW file. A file whose only incident is that declared
    /// end reads clean, and its line says the end is not proof that the camera stopped there.
    #[test]
    fn m6_a_file_with_only_its_declared_end_reads_clean() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hand_wave2_6chunks.raw");
        assert!(path.is_file(), "required Studio fixture is absent: {}", path.display());
        let mut rr = RawReader::new(File::open(&path).unwrap(), TimeBase::Absolute).unwrap();
        rr.decode_all(&mut Each(|_, _, _, _| {})).unwrap();
        let sdk = rr.ledger();
        assert!(!sdk.is_clean() && sdk.is_declared(), "the fixture's only SDK incident is its declared end: {}", sdk.to_json());
        let sh = Shared::new(scratch_path("m6-file-declared-end"), false);
        let _p = open(&sh, Src::File(path)).unwrap();
        let v = lock(&sh.ledger).json(false);
        assert_eq!(v["state"], "unknown", "{v}");
        assert!(v["summary"].as_str().unwrap().contains("read the whole file"), "{v}");
        let _ = std::fs::remove_dir_all(&sh.data_dir);
    }

    #[test]
    fn file_replay_exposes_its_ledger_without_replacing_live_capture_loss() {
        let path = lossy_sdk_fixture("player-lossy-replay");
        let path_dir = path.parent().unwrap().to_path_buf();
        let sh = Shared::new(scratch_path("player-live-file-ledger"), true);
        lock(&sh.ledger).lost_frames = 7;
        let p = open(&sh, Src::File(path)).unwrap();
        assert_eq!(lock(&sh.ledger).lost_frames, 7, "opening a replay must retain live capture evidence");
        take_view(&sh, &p);
        let tr = serde_json::to_value(lock(&sh.transport).clone()).unwrap();
        assert_eq!(tr["clip"]["ledger"]["events_lost"], 1);
        assert_eq!(tr["clip"]["ledger"]["state"], "lossy");
        assert!(tr["clip"]["ledger"]["summary"].as_str().unwrap().contains("at least 1 lost event"));
        let _ = std::fs::remove_dir_all(path_dir);
        let _ = std::fs::remove_dir_all(&sh.data_dir);
    }

    #[test]
    fn file_transport_keeps_file_and_clip_distinct() {
        let sh = Shared::new(scratch_path("player-file-mode"), false);
        let mut p = synth_play();
        p.kind = "file";
        take_view(&sh, &p);
        assert_eq!(lock(&sh.transport).mode, "file");
        p.kind = "clip";
        take_view(&sh, &p);
        assert_eq!(lock(&sh.transport).mode, "clip");
    }

    #[test]
    fn file_reports_original_geometry_and_shrink_factor() {
        let path = scratch_path("player-wide.raw");
        let mut raw = b"% format EVT2;width=640;height=480\n% end\n".to_vec();
        raw.extend_from_slice(&((8u32 << 28) | 1).to_le_bytes());
        raw.extend_from_slice(&((1u32 << 28) | (4 << 11) | 3).to_le_bytes());
        std::fs::write(&path, raw).unwrap();
        let sh = Shared::new(scratch_path("player-wide-data"), false);
        let p = open(&sh, Src::File(path.clone())).unwrap();
        take_view(&sh, &p);
        let tr = serde_json::to_value(lock(&sh.transport).clone()).unwrap();
        assert_eq!(serde_json::to_value(lock(&sh.source).clone()).unwrap()["geometry"], json!([640, 480]));
        assert_eq!(tr["geometry"], json!([320, 240]));
        assert_eq!(tr["shrink_factor"], 2);
        std::fs::remove_file(path).unwrap();
        let _ = std::fs::remove_dir_all(&sh.data_dir);
    }

    #[test]
    fn command_batches_are_bounded_coalesced_and_respect_barriers() {
        let (tx, rx) = std::sync::mpsc::channel();
        for n in 0..1000 { tx.send(Cmd::Seek(n)).unwrap(); }
        let mut batch = Vec::new();
        drain_commands(&rx, &mut batch);
        assert_eq!(batch.len(), 1);
        assert!(matches!(batch[0], Cmd::Seek(63)));
        assert_eq!(rx.try_iter().count(), 936);
        for c in [Cmd::Seek(1),Cmd::Speed(2.0),Cmd::Seek(3),Cmd::Speed(4.0),Cmd::Pause,Cmd::Seek(5)] { tx.send(c).unwrap(); }
        batch.clear();
        drain_commands(&rx, &mut batch);
        assert_eq!(batch.len(), 4);
        assert!(matches!(batch[0],Cmd::Seek(3)) && matches!(batch[1],Cmd::Speed(4.0)) && matches!(batch[2],Cmd::Pause) && matches!(batch[3],Cmd::Seek(5)));
    }

    #[test]
    fn player_open_checks_heavy_admission_before_file_or_archive_work() {
        let path = scratch_path("admission");
        let sh = Shared::new(path.clone(), true);
        let permit = sh.heavy.clone().try_acquire_owned().unwrap();
        let result = open(&sh, Src::File(path.join("missing.raw")));
        assert!(matches!(result, Err(ref e) if e == crate::BUSY));
        let result = open(&sh, Src::Clip { meta: json!({}), parts: vec![] });
        assert!(matches!(result, Err(ref e) if e == crate::BUSY));
        drop(permit);
        assert!(matches!(open(&sh, Src::File(path.join("missing.raw"))), Err(e) if e != crate::BUSY));
        let _ = std::fs::remove_dir_all(path);
    }

    #[test]
    fn replay_extension_retries_refused_segments_and_drops_expired_rows() {
        let mut cur = PacketCursor::new(Vec::new());
        cur.hold_max = 8;
        assert_eq!(cur.extend(vec![replay_segment(1, 4), replay_segment(2, 4), replay_segment(3, 4)]), Some(2));
        assert_eq!(cur.extend(vec![replay_segment(3, 4)]), None);
        assert_eq!(cur.span(), (100_000, 299_999));
        assert!(!cur.feed(i64::MAX, &mut |_, _, _, _| {}));
        assert_eq!(cur.extend(vec![replay_segment(3, 4)]), Some(3));
        assert_eq!(cur.parts.len(), 2);
        assert_eq!(cur.pos, (1, 0));
        assert_eq!(cur.span(), (200_000, 399_999));
        for n in 4..100 {
            assert!(!cur.feed(i64::MAX, &mut |_, _, _, _| {}));
            assert_eq!(cur.extend(vec![replay_segment(n, 4)]), Some(n));
            assert_eq!(cur.parts.len(), 2);
            assert!(cur.parts.iter().all(|p| p.seg.is_some()));
            assert_eq!(cur.span(), ((n as i64 - 1) * 100_000, n as i64 * 100_000 + 99_999));
        }
        cur.seek(0);
        assert_eq!(cur.pos.0, 0);
    }

    #[test]
    fn evidence_only_replay_segments_do_not_accumulate_metadata() {
        let mut cur = PacketCursor::new(Vec::new());
        cur.hold_max = 8;
        assert_eq!(cur.extend((1..=1000).map(|n| replay_segment(n, 0)).collect()), Some(1000));
        assert!(cur.parts.is_empty());
    }

    #[test]
    fn playback_speed_and_effective_speed_follow_the_injected_frame_clock() {
        for speed in [0.001, 0.1, 1.0, 10.0] {
            let sh = Shared::new(scratch_path("speed-clock"), true);
            let period = lock(&sh.cfg).period_us();
            {
                let mut ring = lock(&sh.ring);
                ring.max_bytes = 4096;
                ring.gen = 1;
                ring.segs.extend((1..=100).map(|n| replay_segment(n, 4)));
                ring.bytes = 400;
            }
            let (tx, rx) = std::sync::mpsc::channel();
            let shared = sh.clone();
            let player = std::thread::spawn(move || run_inner(shared, rx, true));
            tx.send(Cmd::Open(Src::Ring { behind_us: 20_000_000, speed, play: false })).unwrap();
            tick(&tx);
            let initial_t = lock(&sh.transport).t_us;
            let initial_seq = sh.seq.load(Relaxed);
            tx.send(Cmd::Play).unwrap();
            for _ in 0..6 { tick(&tx); }
            let tr = lock(&sh.transport);
            let advanced = (speed * period as f64 * 6.0).floor() as i64;
            assert_eq!(tr.t_us - initial_t, advanced, "PLAYBACK_ADVANCES_BY_SYNTHETIC_TICKS: {speed}");
            assert!((tr.speed_eff - advanced as f64 / (period * 6) as f64).abs() < 1e-9,
                "PLAYBACK_EFFECTIVE_SPEED_USES_SYNTHETIC_TIME: {speed}, {}", tr.speed_eff);
            assert_eq!(sh.seq.load(Relaxed) - initial_seq, 6, "one frame per injected tick");
            drop(tr);
            drop(tx);
            player.join().unwrap();
            let _ = std::fs::remove_dir_all(&sh.data_dir);
        }
    }

    #[test]
    fn player_retries_refused_ring_data_and_reports_an_expired_gap() {
        let sh = Shared::new(scratch_path("ring"), true);
        {
            let mut ring = lock(&sh.ring);
            ring.max_bytes = 8;
            ring.gen = 1;
            ring.segs.extend([replay_segment(1, 4), replay_segment(2, 4)]);
            ring.bytes = 8;
        }
        let mut events = sh.events.subscribe();
        let (tx, rx) = std::sync::mpsc::channel();
        let shared = sh.clone();
        let player = std::thread::spawn(move || run_inner(shared, rx, true));
        tx.send(Cmd::Open(Src::Ring { behind_us: 1_000_000, speed: 1.0, play: false })).unwrap();
        tick(&tx);
        let opened = lock(&sh.transport).mode == "ring";
        {
            let mut ring = lock(&sh.ring);
            ring.segs.pop_front();
            ring.segs.push_back(replay_segment(3, 4));
        }
        let seq = sh.seq.load(Relaxed);
        tick(&tx); tick(&tx);
        let offered = sh.seq.load(Relaxed) >= seq + 2;
        tx.send(Cmd::Seek(299_999)).unwrap();
        // Seek frees retained rows after this pass offered the tail; the following pass retries it.
        tick(&tx); tick(&tx);
        let retried = lock(&sh.transport).t1_us == 399_999;
        {
            let mut ring = lock(&sh.ring);
            ring.segs.clear();
            ring.segs.push_back(replay_segment(5, 4));
            ring.bytes = 4;
        }
        tick(&tx);
        let expired = lock(&sh.transport).mode == "live";
        let mut reported = false;
        while let Ok(event) = events.try_recv() {
            reported |= event.contains("\"code\":\"replay_expired\"");
        }
        drop(tx);
        player.join().unwrap();
        assert!(opened && offered, "the player must open and offer newer ring data");
        assert!(retried, "a refused segment must be offered again after playback frees space");
        assert!(expired && reported, "a missing next segment must end replay with an explicit event");
    }

    #[test]
    fn oversized_archive_part_is_refused_before_recovery() {
        let path = scratch_path("oversize.part");
        let file = File::create_new(&path).unwrap();
        file.set_len(4 * crate::clips::PART_WIRE + 1).unwrap();
        drop(file);
        let result = load_part(&path);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(result.unwrap_err(), "This clip part is too large to read.");
    }

    #[test]
    fn unreadable_part_names_and_message_persist_until_playback_closes() {
        let sh = Shared::new(scratch_path("unreadable"), true);
        let path = scratch_path("missing.part");
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let (tx, rx) = std::sync::mpsc::channel();
        let shared = sh.clone();
        let player = std::thread::spawn(move || run_inner(shared, rx, true));
        tx.send(Cmd::Open(Src::Clip { meta: json!({}), parts: vec![PartRef { path: Some(path), t0: 1, t1: 1_000_000, seg: None }] })).unwrap();
        tick(&tx);
        let visible = lock(&sh.transport).unreadable == vec![name.clone()];
        let first = lock(&sh.transport).message.clone();
        let seq = sh.seq.load(Relaxed);
        tick(&tx); tick(&tx);
        let advanced = sh.seq.load(Relaxed) >= seq + 2;
        let persisted = {
            let tr = lock(&sh.transport);
            tr.unreadable == vec![name] && tr.message == first && tr.message.is_some()
        };
        tx.send(Cmd::Close).unwrap();
        tick(&tx);
        let cleared = {
            let tr = lock(&sh.transport);
            tr.mode == "live" && tr.unreadable.is_empty() && tr.message.is_none()
        };
        drop(tx);
        player.join().unwrap();
        assert!(visible && advanced && persisted, "unreadable part names and their message must survive later frames");
        assert!(cleared, "closing playback must clear its unreadable parts");
    }

    #[test]
    fn a_raw_file_is_played_with_its_bound_breaks_and_refused_without_them() {
        let dir = std::env::temp_dir().join(format!("studio_breaks_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let raw = dir.join("drop.raw");
        let header = b"% evt 3.0\n% format EVT3;height=720;width=1280\n% event_vision_sdk_breaks sidecar\n% end\n";
        let mut file = header.to_vec();
        file.extend([0x8001u16, 0x0005, 0x2010, 0x2011, 0x2012, 0x8002, 0x0006, 0x2013].iter().flat_map(|w| w.to_le_bytes()));
        std::fs::write(&raw, &file).unwrap();
        let missing = RawCursor::open(&raw).map(|c| c.events);
        let sidecar = format!("% event-vision-sdk breaks 2\n% header_sha256 {}\n% payload_bytes 16\n% tail complete\noffset=6 bytes=128 packets=unknown\n% end\n", unievent_raw::header_sha256(header));
        std::fs::write(dir.join("drop.raw.breaks"), sidecar).unwrap();
        let bound = RawCursor::open(&raw).map(|c| c.events);
        std::fs::remove_dir_all(dir).unwrap();
        assert!(missing.is_err(), "STUDIO_MUST_REFUSE_A_MISSING_BREAKS_SIDECAR: {missing:?}");
        assert_eq!(bound, Ok(2), "STUDIO_MUST_RESTART_AT_EACH_BREAK");
    }

    #[test]
    fn raw_seek_matches_sequential_at_every_indexed_chunk() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw");
        assert!(path.is_file(), "required RAW seek fixture is absent: {}", path.display());
        check_raw_seek(&path, 1);
    }

    #[test]
    fn raw_seek_matches_sequential_at_every_large_fixture_chunk() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hand_wave2_6chunks.raw");
        assert!(path.is_file(), "required RAW seek fixture is absent: {}", path.display());
        check_raw_seek(&path, 5);
    }

    fn check_raw_seek(path: &Path, min_chunks: usize) {
        let mut cur = RawCursor::open(&path).unwrap();
        let index = cur.index.clone();
        assert!(index.len() >= min_chunks, "fixture has too few index chunks: {}", index.len());
        let mut sequential = Vec::new();
        assert!(!cur.feed(i64::MAX, &mut |x, y, p, t| sequential.push((x, y, p, t))));
        assert_eq!(sequential.len() as u64, cur.events);
        eprintln!("Checking RAW seek at all {} indexed chunks", index.len());
        for (chunk, (off, from)) in index.into_iter().enumerate() {
            cur.seek(from);
            let mut actual = Vec::new();
            assert!(!cur.feed(i64::MAX, &mut |x, y, p, t| {
                if t >= from {
                    actual.push((x, y, p, t));
                }
            }));
            let expected: Vec<_> = sequential.iter().copied().filter(|e| e.3 >= from).collect();
            assert_eq!(actual.len(), expected.len(), "event count after chunk {chunk}, payload offset {off}, time {from}");
            if let Some((event, (got, want))) = actual.iter().zip(&expected).enumerate().find(|(_, (a, b))| a != b) {
                panic!("event {event} after chunk {chunk}, payload offset {off}, time {from}: got {got:?}, expected {want:?}");
            }
        }
    }

    #[test]
    fn within_survives_a_reversed_span() {
        assert_eq!(within(5, 0, 10), 5);
        assert_eq!(within(-5, 0, 10), 0);
        assert_eq!(within(50, 0, 10), 10);
        assert_eq!(within(50, 20, 10), 20);
    }

    #[test]
    fn fit_folds_big_sensors() {
        let f = Fit::new(1280, 720);
        assert_eq!(f.map(0, 0), (0, 70));
        assert_eq!(f.map(1279, 719), (319, 249));
        let g = Fit::new(320, 320);
        assert_eq!(g.map(5, 7), (5, 7));
    }

    /// The filtered picture at `t`, as the player loop draws it after a seek.
    fn picture(p: &mut Play, v: &mut noise::View<'_>, cfg: &RenderCfg, t: i64) -> Vec<u8> {
        p.t = t;
        let (t0, bin, b) = source_tape(p).expect("a RAW file has a rate tape");
        v.set_fixed(Some(noise::playback_dt(t0, &b, bin, t, noise::N as u64)));
        p.rebuild(cfg.lookback_us(), false, Some(v));
        still_frame(&mut p.r, cfg, t).main.data.clone()
    }

    /// Events in memory, in time order: pairs of neighbouring events 6 ms apart, so whether the second is kept depends
    /// on whether the window is longer than 6 ms.
    struct Synth {
        evs: Vec<(u16, u16, u8, i64)>,
        pos: usize,
    }

    impl Cursor for Synth {
        fn span(&self) -> (i64, i64) {
            (self.evs[0].3, self.evs[self.evs.len() - 1].3)
        }
        fn seek(&mut self, t: i64) {
            self.pos = self.evs.partition_point(|e| e.3 < t);
        }
        fn feed(&mut self, upto: i64, f: &mut dyn FnMut(u16, u16, u8, i64)) -> bool {
            while let Some(&(x, y, p, t)) = self.evs.get(self.pos).filter(|e| e.3 <= upto) {
                f(x, y, p, t);
                self.pos += 1;
            }
            self.pos < self.evs.len()
        }
        fn bytes(&self) -> u64 {
            self.pos as u64 * 4
        }
        fn geometry(&self) -> (usize, usize) {
            (320, 320)
        }
    }

    fn synth_play() -> Play {
        let mut evs: Vec<(u16, u16, u8, i64)> = (0..20_000i64)
            .flat_map(|k| {
                let (x, y, t) = (((k * 7) % 300) as u16, ((k * 13) % 320) as u16, 500_000 + k * 100);
                [(x, y, 1, t), (x + 1, y, 1, t + 6_000)]
            })
            .collect();
        evs.sort_by_key(|e| e.3);
        Play {
            cur: Box::new(Synth { evs, pos: 0 }), r: Renderer::new(320, 320), fit: Fit::new(320, 320), kind: "clip", t: 500_000, fed_to: i64::MIN,
            playing: true, speed: 1.0, loop_ab: None, looping: false, file_loop: false, ended: false, meta: None, hist: Vec::new(), played: 0,
            frac: 0.0, read: 0, decimated: false, ring_n: 0, built_lb: 0, ring_gen: 0, bad_seen: 0, raw: VecDeque::new(), count_from: i64::MIN, filt_from: i64::MIN,
        }
    }

    /// Opening a source while another one plays publishes the new owner generation together with the new
    /// source's clip, mode and play state, so a frame whose generation a page accepts is never named by the previous
    /// clip.
    #[test]
    fn a_new_owner_generation_never_names_the_previous_clip() {
        let sh = Shared::new(scratch_path("hand-over"), true);
        let mut a = synth_play();
        a.meta = Some(json!({"id": "old"}));
        let ga = take_view(&sh, &a);
        let mut b = synth_play();
        (b.meta, b.kind, b.playing, b.speed) = (Some(json!({"id": "new"})), "ring", false, 4.0);
        (b.loop_ab, b.looping) = (Some((600_000, 700_000)), true);
        let gb = take_view(&sh, &b);
        assert_ne!(ga, gb);
        assert_eq!(sh.owner_gen(), gb);
        let tr = lock(&sh.transport).clone();
        assert_eq!(tr.gen, gb);
        assert_eq!(tr.clip, b.meta, "the new generation names the new clip");
        assert_eq!((tr.mode, tr.playing, tr.speed), ("ring", false, 4.0));
        assert_eq!((tr.loop_ab, tr.looping), (b.loop_ab, true));
        assert_eq!((tr.t0_us, tr.t1_us), b.cur.span());
    }

    /// Playing on through a change of the window the rate tape gives (the loop's own tick) draws exactly the
    /// picture a fresh seek to that playhead draws. The tape makes every second quieter than the one before, so the
    /// window changes at each second boundary.
    #[test]
    fn playing_through_a_window_change_draws_what_a_seek_draws() {
        let cfg = RenderCfg::default();
        let (mut b1, mut b2) = (noise::Bufs::default(), noise::Bufs::default());
        let mut played = noise::View::new(&mut b1.state, &b1.mask, noise::Mode::Clean, Counts::default()).unwrap();
        let mut seeked = noise::View::new(&mut b2.state, &b2.mask, noise::Mode::Clean, Counts::default()).unwrap();
        let mut a = synth_play();
        let bins: Vec<u32> = (0..40).map(|k| (1_000_000 - (k / 10) * 200_000) as u32 / 10).collect();
        let tape = (-1_000_000i64, BIN_US, bins);
        let dt = |t: i64| noise::playback_dt(tape.0, &tape.2, tape.1, t, noise::N as u64);
        assert_ne!(dt(999_000), dt(1_001_000), "the tape changes the window at 1 s");
        let (step, lb) = (16_667, cfg.lookback_us());
        a.t = 800_000;
        a.tick(Some(&mut played), Some(&tape), noise::N as u64, lb, step, false, true);
        // play on to the first frame after the change: the events it still shows from before 1 s were kept or hidden
        // with the old window while playing
        loop {
            let before = played.fixed();
            a.t += step;
            a.tick(Some(&mut played), Some(&tape), noise::N as u64, lb, step, false, false);
            if played.fixed() != before {
                break;
            }
            assert!(a.t < 1_100_000, "the window changed while playing");
        }
        let continuous = still_frame(&mut a.r, &cfg, a.t).main.data.clone();
        assert!(continuous.iter().any(|&b| b != 0), "the picture shows events");
        // a fresh seek to the same playhead
        let mut c = synth_play();
        c.t = a.t;
        seeked.set_fixed(Some(dt(a.t)));
        c.rebuild(lb, false, Some(&mut seeked));
        assert_eq!(still_frame(&mut c.r, &cfg, c.t).main.data, continuous);
    }

    #[test]
    fn a_playhead_shows_the_same_filtered_picture_however_it_was_reached() {
        let big = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hand_wave2_6chunks.raw");
        let small = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw");
        assert!(big.is_file() && small.is_file(), "required RAW fixtures are absent");
        let sh = Shared::new(scratch_path("same-picture"), false);
        let cfg = RenderCfg::default();
        let mut bufs: Vec<noise::Bufs> = (0..3).map(|_| noise::Bufs::default()).collect();
        let mut views: Vec<noise::View<'_>> = bufs.iter_mut().map(|b| noise::View::new(&mut b.state, &b.mask, noise::Mode::Max, Counts::default()).unwrap()).collect();
        let mut a = open(&sh, Src::File(big.clone())).unwrap();
        let (t0, t1) = a.cur.span();
        let target = t0 + (t1 - t0) * 3 / 4;
        let direct = picture(&mut a, &mut views[0], &cfg, target);
        assert!(direct.iter().any(|&b| b != 0), "the picture shows events");
        // elsewhere first, played forward frame by frame, then the same seek
        let mut b = open(&sh, Src::File(big.clone())).unwrap();
        let _ = picture(&mut b, &mut views[1], &cfg, t0 + (t1 - t0) / 4);
        for _ in 0..12 {
            b.t += 33_334;
            let (s0, bin, tape) = source_tape(&b).unwrap();
            views[1].set_fixed(Some(noise::playback_dt(s0, &tape, bin, b.t, noise::N as u64)));
            b.feed(Some(&mut views[1]));
        }
        assert_eq!(picture(&mut b, &mut views[1], &cfg, target), direct, "seeking after playing elsewhere");
        // another source first, through the same filter
        let mut s = open(&sh, Src::File(small)).unwrap();
        let (u0, u1) = s.cur.span();
        let _ = picture(&mut s, &mut views[2], &cfg, (u0 + u1) / 2);
        let mut c = open(&sh, Src::File(big)).unwrap();
        assert_eq!(picture(&mut c, &mut views[2], &cfg, target), direct, "opening after another source");
        let _ = std::fs::remove_dir_all(&sh.data_dir);
    }
}
