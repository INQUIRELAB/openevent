use crate::live::Binning;
use crate::noise;
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use unievent_filter_k::Counts;
use unievent_session::{LostBy, Reason};

pub const WORKERS: usize = 3;
pub const MAX_OUTSTANDING: usize = 64;
pub const MAX_PICTURE_AGE: Duration = Duration::from_millis(50);

pub struct Job {
    pub fork: unievent_evt::Evt3Decoder,
    pub binning: Binning,
    pub loops: Option<u64>,
    pub bytes: Vec<u8>,
    pub ticks: Option<(u64, u64)>,
    pub seq: u64,
    pub arrived: Instant,
}

struct Done {
    evs: Vec<(u32, i64)>,
    on: u64,
    hi: Option<i64>,
    seq: u64,
    digest: [u8; 32],
    unplaced: u64,
    carry: (usize, usize),
    arrived: Instant,
    thinned: bool,
}

pub fn hash_event(h: &mut Sha256, x: u16, y: u16, p: u8, t: i64) {
    let mut b = [0u8; 13];
    b[..2].copy_from_slice(&x.to_le_bytes());
    b[2..4].copy_from_slice(&y.to_le_bytes());
    b[4] = p;
    b[5..].copy_from_slice(&t.to_le_bytes());
    h.update(b);
}

pub enum Ctl {
    Config(noise::Mode, Option<Arc<noise::Mask>>),
    Gap,
    Reset,
}

enum Slot {
    Packet(usize),
    Ctl(Ctl),
}

enum Merged {
    Packet(Out),
    Gap,
}

pub struct Out {
    pub kept: Vec<(u32, i64)>,
    pub events: u64,
    pub on: u64,
    pub counts: Option<Counts>,
    pub dt_us: Option<u32>,
    pub hi: Option<i64>,
    pub seq: u64,
    pub digest: [u8; 32],
    pub unplaced: u64,
    pub carry: (usize, usize),
    pub arrived: Instant,
    pub thinned: bool,
}

pub fn unpack(k: u32) -> (u16, u16, u8) {
    ((k & 0x3FF) as u16, (k >> 10 & 0x3FF) as u16, (k >> 20 & 1) as u8)
}

fn pack(x: u16, y: u16, p: u8) -> u32 {
    u32::from(x) | u32::from(y) << 10 | u32::from(p & 1) << 20
}

pub struct Pool {
    tx: Vec<Sender<Job>>,
    order: Option<Sender<Slot>>,
    out: Receiver<Merged>,
    threads: Vec<JoinHandle<()>>,
    sent: u64,
    merged: u64,
    pub gaps: u64,
    cutoff: Arc<Mutex<Option<Instant>>>,
}

impl Pool {
    pub fn new(workers: usize, mode: noise::Mode, mask: Option<Arc<noise::Mask>>, delay_us: Arc<AtomicU64>) -> Result<Pool, String> {
        let (mut tx, mut done, mut threads) = (Vec::new(), Vec::new(), Vec::new());
        let cutoff: Arc<Mutex<Option<Instant>>> = Arc::default();
        for k in 0..workers {
            let (jt, jr) = channel::<Job>();
            let (dt, dr) = channel::<Done>();
            let (delay, cut) = (delay_us.clone(), cutoff.clone());
            threads.push(std::thread::Builder::new().name(format!("view-decode-{k}")).spawn(move || work(jr, dt, delay, cut)).map_err(|e| format!("view decode worker: {e}"))?);
            tx.push(jt);
            done.push(dr);
        }
        let (order, slots) = channel::<Slot>();
        let (ot, out) = channel::<Merged>();
        threads.push(std::thread::Builder::new().name("view-filter".into()).spawn(move || picture(slots, done, ot, mode, mask)).map_err(|e| format!("view filter: {e}"))?);
        Ok(Pool { tx, order: Some(order), out, threads, sent: 0, merged: 0, gaps: 0, cutoff })
    }

    pub fn thin_before(&self, at: Option<Instant>) {
        *held(&self.cutoff) = at;
    }

    pub fn full(&self) -> bool {
        self.outstanding() >= MAX_OUTSTANDING
    }

    pub fn outstanding(&self) -> usize {
        (self.sent - self.merged) as usize
    }

    pub fn submit(&mut self, job: Job) {
        let k = (self.sent % self.tx.len() as u64) as usize;
        if self.tx[k].send(job).is_ok() && self.order.as_ref().is_some_and(|o| o.send(Slot::Packet(k)).is_ok()) {
            self.sent += 1;
        }
    }

    pub fn idle(&self) -> bool {
        self.merged == self.sent
    }

    pub fn ctl(&mut self, c: Ctl) {
        if let Some(o) = self.order.as_ref() {
            let _ = o.send(Slot::Ctl(c));
        }
    }

    pub fn ready(&mut self, block: bool) -> Option<Out> {
        loop {
            let idle = self.merged == self.sent;
            let m = if block && !idle { self.out.recv().ok() } else { self.out.try_recv().ok() };
            match m {
                Some(Merged::Gap) => self.gaps += 1,
                Some(Merged::Packet(o)) => {
                    self.merged += 1;
                    return Some(o);
                }
                None => {
                    if block && !idle {
                        self.merged = self.sent;
                    }
                    return None;
                }
            }
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.tx.clear();
        self.order = None;
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

fn work(jobs: Receiver<Job>, done: Sender<Done>, delay_us: Arc<AtomicU64>, cutoff: Arc<Mutex<Option<Instant>>>) {
    use unievent_evt::Decoder;
    for j in jobs {
        if held(&cutoff).is_some_and(|c| j.arrived < c) {
            let mut d = j.fork;
            let (carry_in, unplaced, mut n) = (d.pending_bytes(), d.counters().events_before_base, 0usize);
            d.decode(&j.bytes, &mut unievent_core::Each(|_: u16, _: u16, _: u8, _: i64| n += 1));
            let evs = vec![(0, 0); n];
            if done.send(Done { evs, on: 0, hi: j.ticks.map(|t| t.1 as i64), seq: j.seq, digest: [0; 32], unplaced: d.counters().events_before_base - unplaced, carry: (carry_in, d.pending_bytes()), arrived: j.arrived, thinned: true }).is_err() {
                return;
            }
            continue;
        }
        let delay = delay_us.load(Ordering::Relaxed);
        if delay > 0 {
            std::thread::sleep(Duration::from_micros(delay));
        }
        let mut d = j.fork;
        let loops = if j.loops.is_none() && d.high_loops().is_none() { j.ticks.map(|t| t.0 >> 24) } else { j.loops };
        let (b, shift) = (j.binning, (loops.unwrap_or(0) << 24) as i64);
        let unplaced = d.counters().events_before_base;
        let mut evs = Vec::with_capacity(j.bytes.len() / 2);
        let mut on = 0u64;
        let (carry_in, mut h) = (d.pending_bytes(), Sha256::new());
        d.decode(&j.bytes, &mut unievent_core::Each(|x: u16, y: u16, p: u8, t: i64| {
            on += u64::from(p & 1);
            hash_event(&mut h, x, y, p, t);
            evs.push((pack(x / b.bin + b.left, y / b.bin + b.top, p), t + shift));
        }));
        let (digest, carry) = (h.finalize().into(), (carry_in, d.pending_bytes()));
        if done.send(Done { evs, on, hi: j.ticks.map(|t| t.1 as i64), seq: j.seq, digest, unplaced: d.counters().events_before_base - unplaced, carry, arrived: j.arrived, thinned: false }).is_err() {
            return;
        }
    }
}

fn picture(slots: Receiver<Slot>, done: Vec<Receiver<Done>>, out: Sender<Merged>, mode: noise::Mode, mask: Option<Arc<noise::Mask>>) {
    let mut nb = noise::Bufs::default();
    nb.set_mask(mask.as_deref());
    let mut held = mask;
    let mut base = Counts::default();
    let mut v = noise::View::new(&mut nb.state, &nb.mask, mode, base).ok();
    let mut thinning = false;
    for s in slots {
        match s {
            Slot::Packet(k) => {
                let Ok(d) = done[k].recv() else { return };
                let events = d.evs.len() as u64;
                if d.thinned && !thinning {
                    if let Some(v) = v.as_mut() {
                        v.gap();
                    }
                }
                thinning = d.thinned;
                let kept = match v.as_mut().filter(|_| !d.thinned) {
                    Some(v) => {
                        let mut kept = Vec::with_capacity(d.evs.len());
                        for &(e, t) in &d.evs {
                            let (x, y, p) = unpack(e);
                            if v.push(x, y, p, t) {
                                v.flush(&mut |x, y, p, t| kept.push((pack(x, y, p), t)));
                            }
                        }
                        v.flush(&mut |x, y, p, t| kept.push((pack(x, y, p), t)));
                        kept
                    }
                    None if d.thinned => Vec::new(),
                    None => d.evs,
                };
                let o = Out { kept, events, on: d.on, counts: v.as_ref().map(|v| v.counts()), dt_us: v.as_ref().and_then(|v| v.dt_us()), hi: d.hi, seq: d.seq, digest: d.digest, unplaced: d.unplaced, carry: d.carry, arrived: d.arrived, thinned: d.thinned };
                if out.send(Merged::Packet(o)).is_err() {
                    return;
                }
            }
            Slot::Ctl(Ctl::Gap) => {
                if let Some(v) = v.as_mut() {
                    v.gap();
                }
                if out.send(Merged::Gap).is_err() {
                    return;
                }
            }
            Slot::Ctl(Ctl::Reset) => {
                if let Some(v) = v.as_mut() {
                    v.reset();
                }
            }
            Slot::Ctl(Ctl::Config(mode, mask)) => {
                let same = match (&held, &mask) {
                    (None, None) => true,
                    (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                    _ => false,
                };
                if same {
                    if let Some(v) = v.as_mut() {
                        v.set_mode(mode, &mut |_, _, _, _| {});
                    }
                } else {
                    if let Some(x) = v.as_ref() {
                        base = x.counts();
                    }
                    drop(v);
                    nb.set_mask(mask.as_deref());
                    held = mask;
                    v = noise::View::new(&mut nb.state, &nb.mask, mode, base).ok();
                }
            }
        }
    }
}

pub const WRITER_QUEUE_BYTES: u64 = 2 << 30;
const SETTLE_BYTES: u64 = 8 << 20;

enum Rec {
    Packet(u64, u64, Option<u64>, u32, Vec<u8>),
    Close(Vec<(u64, u64)>, Option<u64>, String),
}

pub type Drains = Arc<Mutex<Vec<Arc<Pending>>>>;

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A RAW recording's packets accepted and not yet on the disk, in sequence order, with their events and bytes.
#[derive(Default)]
pub struct Pending {
    pub path: PathBuf,
    queue: Mutex<VecDeque<(u64, u32, u64)>>,
    queued: AtomicU64,
    disk_bytes: AtomicU64,
    disk_packets: AtomicU64,
    done: AtomicBool,
    failed: Mutex<Option<(u64, String)>>,
    slow_us: AtomicU64,
    frozen: AtomicBool,
    /// Accepted records with no RAW bytes (the clock opening, the End): the closing summary names them.
    records: Mutex<Vec<(u64, String)>>,
    summarized: AtomicBool,
}

impl Pending {
    pub fn done(&self) -> bool {
        self.done.load(Ordering::SeqCst)
    }

    pub fn left(&self) -> (u64, u64) {
        (held(&self.queue).len() as u64, self.queued.load(Ordering::SeqCst))
    }

    pub fn failed(&self) -> Option<(u64, String)> {
        held(&self.failed).clone()
    }

    pub fn disk_packets(&self) -> u64 {
        self.disk_packets.load(Ordering::SeqCst)
    }

    pub fn slow(&self, us: u64) {
        self.slow_us.store(us, Ordering::SeqCst);
    }

    fn fail_at(&self, seq: u64, why: String) -> (u64, String) {
        let mut f = held(&self.failed);
        if f.as_ref().is_none_or(|f| f.0 > seq) {
            *f = Some((seq, why));
        }
        f.clone().expect("set")
    }

    pub fn declaration(&self) -> PathBuf {
        self.path.with_extension("unwritten.json")
    }

    /// Names the packets still unwritten, by sequence with their events, beside the recording.
    pub fn declare_unwritten(&self) -> Result<PathBuf, String> {
        let q: Vec<(u64, u32)> = {
            let q = held(&self.queue);
            self.frozen.store(true, Ordering::SeqCst);
            q.iter().map(|&(s, n, _)| (s, n)).collect()
        };
        let v = serde_json::json!({ "raw": self.path.display().to_string(), "held_bytes": self.disk_bytes.load(Ordering::SeqCst), "held_packets": self.disk_packets(),
            "unwritten": q, "unwritten_packets": q.len(), "unwritten_events": q.iter().map(|q| u64::from(q.1)).sum::<u64>(), "unwritten_bytes": self.queued.load(Ordering::SeqCst),
            "lost_from_seq": self.failed().map(|f| f.0), "error": self.failed().map(|f| f.1), "reason": "Studio was stopped again before the recording reached the disk" });
        let (path, text) = (self.declaration(), v.to_string());
        let wrote = File::create(&path).and_then(|mut f| f.write_all(text.as_bytes()).and_then(|()| f.sync_all()));
        wrote.map(|()| path.clone()).map_err(|e| format!("{} could not be written ({e}); the declaration is {text}", path.display()))
    }
}

/// Waits, with no time limit, until every recording's accepted packets are on the disk, calling `progress` with the
/// packets and bytes left about once a second. When `abandon` is set first, it names the unwritten packets beside each
/// recording still writing and returns those declarations.
pub fn drain_recordings(drains: &Drains, abandon: &AtomicBool, mut progress: impl FnMut(u64, u64)) -> Result<(), Vec<Result<PathBuf, String>>> {
    let mut said = Instant::now();
    loop {
        let open: Vec<Arc<Pending>> = held(drains).iter().filter(|p| !p.done()).cloned().collect();
        if open.is_empty() {
            return Ok(());
        }
        if abandon.load(Ordering::SeqCst) {
            return Err(open.iter().map(|p| p.declare_unwritten()).collect());
        }
        if said.elapsed() >= Duration::from_secs(1) {
            said = Instant::now();
            let (n, b) = open.iter().map(|p| p.left()).fold((0, 0), |a, l| (a.0 + l.0, a.1 + l.1));
            progress(n, b);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

pub struct RawFile {
    tx: Option<Sender<Rec>>,
    writer: Option<JoinHandle<io::Result<()>>>,
    t0: Instant,
    p: Arc<Pending>,
    lost: Vec<(u64, u64)>,
    uncertain_after: Option<u64>,
    cap: u64,
}

struct Disk {
    out: File,
    side: File,
    path: PathBuf,
    at: u64,
    side_at: u64,
    settled: u64,
    events: u64,
    packets: u64,
}

impl Disk {
    fn write(&mut self, seq: u64, arr: u64, hi: Option<u64>, n: u32, b: &[u8]) -> io::Result<()> {
        let line = format!("{seq}\t{arr}\t{}\t{}\t{n}\t{}\n", self.at, b.len(), hi.map_or(-1, |h| h as i64));
        if let Err(e) = self.out.write_all(b).and_then(|()| self.side.write_all(line.as_bytes())) {
            let _ = self.out.set_len(self.at).and_then(|()| self.out.seek(io::SeekFrom::Start(self.at)));
            let _ = self.side.set_len(self.side_at).and_then(|()| self.side.seek(io::SeekFrom::Start(self.side_at)));
            return Err(e);
        }
        self.at += b.len() as u64;
        self.side_at += line.len() as u64;
        self.events += u64::from(n);
        self.packets += 1;
        if self.at - self.settled >= SETTLE_BYTES {
            settle(&self.out, self.settled, self.at);
            self.settled = self.at;
        }
        Ok(())
    }

    fn summary(&self, failed: &Option<(u64, String)>, lost: &[(u64, u64)], uncertain_after: Option<u64>, reason: &str, records: &[(u64, String)]) -> io::Result<()> {
        let s = serde_json::json!({ "raw": self.path.display().to_string(), "bytes": self.at, "packets": self.packets, "events": self.events, "lost": lost,
            "uncertain_after": uncertain_after, "records": records, "lost_from_seq": failed.as_ref().map(|f| f.0), "error": failed.as_ref().map(|f| f.1.clone()), "reason": reason });
        std::fs::write(self.path.with_extension("summary.json"), s.to_string())
    }
}

#[cfg(target_os = "linux")]
fn settle(f: &File, from: u64, to: u64) {
    use std::os::unix::io::AsRawFd;
    let (fd, off, len) = (f.as_raw_fd(), from as libc::off64_t, (to - from) as libc::off64_t);
    unsafe {
        libc::sync_file_range(fd, off, len, libc::SYNC_FILE_RANGE_WAIT_BEFORE | libc::SYNC_FILE_RANGE_WRITE | libc::SYNC_FILE_RANGE_WAIT_AFTER);
        libc::posix_fadvise(fd, off, len, libc::POSIX_FADV_DONTNEED);
    }
}

#[cfg(not(target_os = "linux"))]
fn settle(_: &File, _: u64, _: u64) {}

fn write_raw(rx: Receiver<Rec>, mut d: Disk, p: Arc<Pending>) -> io::Result<()> {
    let mut error = None;
    let r = (|| {
        for m in rx {
            match m {
                Rec::Packet(seq, arr, hi, n, b) => {
                    let slow = p.slow_us.load(Ordering::SeqCst);
                    if slow > 0 {
                        std::thread::sleep(Duration::from_micros(slow));
                    }
                    if error.is_none() {
                        match d.write(seq, arr, hi, n, &b) {
                            Ok(()) => {
                                p.disk_bytes.store(d.at, Ordering::SeqCst);
                                p.disk_packets.store(d.packets, Ordering::SeqCst);
                            }
                            Err(e) => {
                                let f = p.fail_at(seq, e.to_string());
                                let _ = d.summary(&Some(f.clone()), &[], None, "the writer failed", &held(&p.records));
                                error = Some(io::Error::new(e.kind(), format!("the RAW recording holds nothing from packet {} on: {}", f.0, f.1)));
                            }
                        }
                    }
                    p.queued.fetch_sub(b.len() as u64, Ordering::SeqCst);
                    held(&p.queue).pop_front();
                }
                Rec::Close(lost, uncertain_after, reason) => {
                    if error.is_none() {
                        d.out.sync_data()?;
                        d.side.sync_data()?;
                    }
                    let records = held(&p.records).clone();
                    d.summary(&p.failed(), &lost, uncertain_after, &reason, &records)?;
                    p.summarized.store(true, Ordering::SeqCst);
                    break;
                }
            }
        }
        Ok(())
    })();
    p.done.store(true, Ordering::SeqCst);
    r.and(error.map_or(Ok(()), Err))
}

impl RawFile {
    pub fn create(path: &Path, t0: Instant, drains: &Drains) -> io::Result<RawFile> {
        let d = Disk { out: File::create(path)?, side: File::create(path.with_extension("packets.tsv"))?, path: path.to_path_buf(), at: 0, side_at: 0, settled: 0, events: 0, packets: 0 };
        let (tx, rx) = channel::<Rec>();
        let p = Arc::new(Pending { path: path.to_path_buf(), ..Pending::default() });
        let w = p.clone();
        let writer = std::thread::Builder::new().name("raw-record".into()).spawn(move || write_raw(rx, d, w))?;
        held(drains).push(p.clone());
        Ok(RawFile { tx: Some(tx), writer: Some(writer), t0, p, lost: Vec::new(), uncertain_after: None, cap: WRITER_QUEUE_BYTES })
    }

    pub fn pending(&self) -> Arc<Pending> {
        self.p.clone()
    }

    pub fn with_queue_cap(mut self, bytes: u64) -> Self {
        self.cap = bytes;
        self
    }

    fn fail(&self, seq: u64, why: String) -> io::Error {
        let (at, why) = self.p.fail_at(seq, why);
        io::Error::other(format!("the RAW recording holds nothing from packet {at} on: {why}"))
    }
}

impl unievent_session::PacketRecorder for RawFile {
    fn packet(&mut self, seq: u64, wire: &[u8], arrived: Instant) -> io::Result<()> {
        if let Some((at, why)) = self.p.failed() {
            return Err(io::Error::other(format!("the RAW recording holds nothing from packet {at} on: {why}")));
        }
        let p = unievent_contract::Packet::decode(wire).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{e:?}")))?;
        if let unievent_contract::Record::RawPacket(b) = p.record {
            let n = b.len() as u64;
            if self.p.queued.load(Ordering::SeqCst) + n > self.cap {
                return Err(self.fail(seq, format!("the writer queue holds {} bytes the disk has not taken", self.cap)));
            }
            let events = crate::state::LanePacket::events_evt3(b);
            {
                let mut q = held(&self.p.queue);
                if self.p.frozen.load(Ordering::SeqCst) {
                    drop(q);
                    return Err(self.fail(seq, "Studio was stopped again and the recording takes no more packets".into()));
                }
                q.push_back((seq, events, n));
            }
            self.p.queued.fetch_add(n, Ordering::SeqCst);
            let arr = arrived.saturating_duration_since(self.t0).as_micros() as u64;
            let sent = self.tx.as_ref().is_some_and(|tx| tx.send(Rec::Packet(seq, arr, p.ticks.map(|t| t.1), events, b.to_vec())).is_ok());
            if !sent {
                return Err(self.fail(seq, "the writer is gone".into()));
            }
        } else {
            held(&self.p.records).push((seq, format!("{:?}", p.record)));
        }
        Ok(())
    }
    fn lost(&mut self, first: u64, last: u64, _by: LostBy) -> io::Result<()> {
        self.lost.push((first, last));
        Ok(())
    }
    fn uncertain(&mut self, after: u64) -> io::Result<()> {
        self.uncertain_after = Some(after);
        Ok(())
    }
    fn close(&mut self, reason: &Reason) -> io::Result<()> {
        self.finish(format!("{reason:?}"))
    }
}

impl RawFile {
    fn finish(&mut self, reason: String) -> io::Result<()> {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(Rec::Close(std::mem::take(&mut self.lost), self.uncertain_after, reason));
        }
        match self.writer.take().map(JoinHandle::join) {
            Some(Ok(r)) => r,
            Some(Err(_)) => Err(io::Error::other("the RAW writer panicked")),
            None => Ok(()),
        }
    }
}

impl Drop for RawFile {
    fn drop(&mut self) {
        let _ = self.finish("the recorder branch ended without its close".into());
    }
}

/// The session's record branch as the disk holds it: a writer failure found after the branch closed names the
/// earliest packet the recording lacks, and once the writer is done, accepted packets it never wrote are unwritten. The
/// records with no RAW bytes are held once the closing summary that names them is on the disk.
pub fn recorded_health(h: &unievent_session::Health, p: &Pending) -> unievent_session::Health {
    let mut h = h.clone();
    if let Some(b) = h.branches.iter_mut().find(|b| b.name == "record") {
        if let Some((at, why)) = p.failed() {
            b.failed = Some(format!("the RAW recording holds nothing from packet {at} on: {why}"));
        }
        let on_disk = p.disk_packets() + if p.summarized.load(Ordering::SeqCst) { held(&p.records).len() as u64 } else { 0 };
        if p.done() && on_disk < b.written {
            b.unwritten += b.written - on_disk;
            b.written = on_disk;
        }
    }
    h
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::{Drains, RawFile};
    use std::path::Path;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};
    use unievent_backend_imx636::fake::FakeLink;
    use unievent_session::{Builder, Config, Lane, Policy, Session};

    fn in_tmpfs(name: &str, size: &str, body: fn(&Path)) {
        if let Some(dir) = std::env::var_os("STUDIO_SMALL_TMPFS") {
            return body(Path::new(&dir));
        }
        let dir = crate::test_root().join(format!("studio-small-tmpfs-{}-{size}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = format!(r#"mount -t tmpfs -o size={size} none "$1" && STUDIO_SMALL_TMPFS="$1" exec "$0" "$2" --exact --nocapture --test-threads=1"#);
        let out = std::process::Command::new("unshare").args(["-rm", "sh", "-c", &script]).arg(std::env::current_exe().unwrap()).arg(&dir).arg(format!("viewpool::tests::{name}")).output().expect("unshare");
        let _ = std::fs::remove_dir_all(&dir);
        let text = String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
        println!("{text}");
        if !out.status.success() && text.contains("unshare failed") && !text.contains("running 1 test") {
            println!("SKIPPED {name}: it runs on its own {size} tmpfs in a private mount namespace, and this host refused one: {}", text.trim());
            return;
        }
        assert!(out.status.success() && text.contains("1 passed"), "the run on a {size} tmpfs failed: {text}");
    }

    const EVENTS_PER_TRANSFER: u64 = 512;

    fn camera(transfers: u32) -> FakeLink {
        let mut payload = Vec::new();
        for k in 0..transfers * 512 {
            for w in [0x8000 | ((k >> 4) & 0xFFF) as u16, 0x6000 | (k & 0xF) as u16, 0x0005, 0x2007] {
                payload.extend(w.to_le_bytes());
            }
        }
        FakeLink::new(payload, 4096).hold(0)
    }

    fn start(rec: RawFile, link: FakeLink) -> Session {
        let mut b = Builder::new(Config { slots: 1024, slot_bytes: 1 << 16, max_bytes: 1 << 16, ..Config::default() }).unwrap();
        b.record("record", Lane { credits: 384, control: 56, policy: Policy::Required { fail: false } }, Box::new(rec)).unwrap();
        b.start(unievent_backend_imx636::Imx636::open(link, unievent_backend_imx636::Options::default()).unwrap())
    }

    fn rows(path: &Path) -> Vec<Vec<u64>> {
        let tsv = std::fs::read_to_string(path.with_extension("packets.tsv")).unwrap_or_default();
        tsv.lines().map(|l| l.split('\t').take(5).map(|v| v.parse().unwrap()).collect()).collect()
    }

    fn record_branch(s: &Session) -> unievent_session::BranchHealth {
        s.health().branches.iter().find(|b| b.name == "record").cloned().expect("the record branch")
    }

    #[test]
    fn a_full_disk_reaches_session_accounting_at_once_and_names_the_lost_packets() {
        in_tmpfs("a_full_disk_reaches_session_accounting_at_once_and_names_the_lost_packets", "256k", |dir| {
            let path = dir.join("rec.raw");
            let rec = RawFile::create(&path, Instant::now(), &Drains::default()).unwrap();
            let link = camera(200);
            let cam = FakeLink(link.0.clone());
            let session = start(rec, link);
            cam.release(128);
            let deadline = Instant::now() + Duration::from_secs(5);
            let failed = loop {
                cam.release(1);
                let r = record_branch(&session);
                if r.failed.is_some() {
                    break r;
                }
                assert!(Instant::now() < deadline, "IMX636_RECORDING_FAILURE_MUST_REACH_ACCOUNTING_AT_ONCE: the disk is full and the recording still reports success: {:?}", session.health());
                std::thread::sleep(Duration::from_millis(2));
            };
            std::thread::sleep(Duration::from_millis(100));
            let rows = rows(&path);
            let held: u64 = rows.iter().map(|r| r[3]).sum();
            assert_eq!(std::fs::metadata(&path).unwrap().len(), held, "the file holds exactly the packets it acknowledged");
            assert!(rows.windows(2).all(|w| w[1][0] == w[0][0] + 1 && w[1][2] == w[0][2] + w[0][3]), "the packets it holds are contiguous");
            let lost = rows.last().map_or(0, |r| r[0]) + 1;
            let why = failed.failed.clone().unwrap();
            assert!(why.contains(&format!("from packet {lost} on")), "IMX636_RECORDING_FAILURE_MUST_NAME_THE_LOST_PACKETS: {why}");
            assert!(failed.unwritten >= 1 && failed.written + 1 >= lost, "{failed:?}");
            cam.release(1 << 20);
            session.stop();
            let h = session.finish(Duration::from_secs(10)).map_err(|e| e.to_string()).unwrap();
            let r = h.branches.iter().find(|b| b.name == "record").unwrap();
            assert!(r.failed.as_deref() == Some(why.as_str()) && r.unwritten >= 1, "the failure stays the first one: {r:?}");
        });
    }

    #[test]
    fn a_disk_failure_found_after_a_queue_overflow_reaches_session_accounting_with_its_earliest_packet() {
        in_tmpfs("a_disk_failure_found_after_a_queue_overflow_reaches_session_accounting_with_its_earliest_packet", "64k", |dir| {
            let path = dir.join("rec.raw");
            let rec = RawFile::create(&path, Instant::now(), &Drains::default()).unwrap().with_queue_cap(256 << 10);
            let p = rec.pending();
            p.slow(1_000_000);
            let link = camera(400);
            let cam = FakeLink(link.0.clone());
            let session = start(rec, link);
            let deadline = Instant::now() + Duration::from_secs(10);
            let overflow = loop {
                cam.release(1);
                if let Some(f) = record_branch(&session).failed {
                    break f;
                }
                assert!(Instant::now() < deadline, "the writer queue overflows");
                std::thread::sleep(Duration::from_millis(1));
            };
            assert!(overflow.contains("writer queue"), "the branch failed at the queue first: {overflow}");
            p.slow(0);
            session.stop();
            cam.release(1 << 20);
            let h = session.finish(Duration::from_secs(20)).map_err(|e| e.to_string()).unwrap();
            let rows = rows(&path);
            let first_missing = rows.last().map_or(0, |r| r[0]) + 1;
            assert!(!overflow.contains(&format!("from packet {first_missing} on")), "the disk fills before the packet the queue overflowed at: {overflow}");
            let shown = crate::viewpool::recorded_health(&h, &p);
            let r = shown.branches.iter().find(|b| b.name == "record").unwrap();
            let why = r.failed.clone().unwrap_or_default();
            assert!(why.contains(&format!("from packet {first_missing} on")), "IMX636_WRITER_FAILURE_AFTER_THE_BRANCH_CLOSED_MUST_REACH_ACCOUNTING: the disk holds packets before {first_missing}, accounting says: {why} (the branch said {overflow})");
            assert_eq!(r.written, rows.len() as u64, "IMX636_ACCOUNTING_MUST_COUNT_ONLY_PACKETS_ON_THE_DISK: {r:?}");
            assert!(r.unwritten >= 1);
        });
    }

    fn slow_recording(dir: &Path, transfers: u32) -> (std::path::PathBuf, Drains, Session, FakeLink) {
        let path = dir.join("slow.raw");
        let drains = Drains::default();
        let rec = RawFile::create(&path, Instant::now(), &drains).unwrap();
        rec.pending().slow(100_000);
        let link = camera(transfers);
        let cam = FakeLink(link.0.clone());
        let session = start(rec, link);
        cam.release(transfers as usize);
        let deadline = Instant::now() + Duration::from_secs(10);
        while record_branch(&session).written < transfers as u64 {
            assert!(Instant::now() < deadline, "the recorder accepted every transfer: {:?}", record_branch(&session));
            std::thread::sleep(Duration::from_millis(5));
        }
        session.stop();
        (path, drains, session, cam)
    }

    #[test]
    fn a_closed_recording_holds_its_clock_and_end_records_and_counts_nothing_unwritten() {
        let dir = crate::test_root().join(format!("studio-closed-rec-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("closed.raw");
        let rec = RawFile::create(&path, Instant::now(), &Drains::default()).unwrap();
        let p = rec.pending();
        let link = camera(20);
        let cam = FakeLink(link.0.clone());
        let session = start(rec, link);
        cam.release(20);
        let deadline = Instant::now() + Duration::from_secs(10);
        while record_branch(&session).written < 20 {
            assert!(Instant::now() < deadline, "the recorder accepted every transfer: {:?}", record_branch(&session));
            std::thread::sleep(Duration::from_millis(5));
        }
        session.stop();
        let h = session.finish(Duration::from_secs(10)).map_err(|e| e.to_string()).unwrap();
        let shown = crate::viewpool::recorded_health(&h, &p);
        let r = shown.branches.iter().find(|b| b.name == "record").unwrap();
        assert_eq!(rows(&path).len(), 20, "every transfer is on the disk");
        assert!(r.unwritten == 0 && r.failed.is_none(), "IMX636_A_CLOSED_RECORDING_MUST_NOT_COUNT_ITS_CLOCK_AND_END_AS_UNWRITTEN: {r:?} of {} admitted", h.admitted);
        assert_eq!(r.written, h.admitted, "the closed recording holds every admitted record");
        let summary: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path.with_extension("summary.json")).unwrap()).unwrap();
        assert_eq!(summary["records"].as_array().map_or(0, Vec::len) as u64, h.admitted - 20, "the summary names the records a RAW file has no bytes for: {summary}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn exit_waits_for_every_accepted_packet_to_reach_a_slow_disk() {
        let dir = crate::test_root().join(format!("studio-slow-sink-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (path, drains, session, _cam) = slow_recording(&dir, 80);
        let finish = std::thread::spawn(move || session.finish(Duration::from_secs(60)).is_ok());
        let mut said = 0;
        let r = crate::viewpool::drain_recordings(&drains, &AtomicBool::new(false), |_, _| said += 1);
        let rows = rows(&path);
        assert!(r.is_ok() && finish.join().unwrap());
        assert_eq!(rows.len(), 80, "IMX636_EXIT_MUST_WAIT_FOR_THE_RECORDING: {} of 80 accepted packets reached the disk", rows.len());
        assert_eq!(rows.iter().map(|r| r[4]).sum::<u64>(), 80 * EVENTS_PER_TRANSFER);
        assert!(said >= 6, "progress is printed each second ({said})");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_second_stop_names_every_accepted_packet_not_yet_on_the_disk() {
        let dir = crate::test_root().join(format!("studio-slow-sink2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (path, drains, session, _cam) = slow_recording(&dir, 60);
        let finish = std::thread::spawn(move || session.finish(Duration::from_secs(60)).is_ok());
        let abandon = AtomicBool::new(false);
        let t = Instant::now();
        let r = crate::viewpool::drain_recordings(&drains, &abandon, |_, _| if t.elapsed() > Duration::from_secs(2) { abandon.store(true, std::sync::atomic::Ordering::SeqCst) });
        let declared = r.expect_err("the second stop declares");
        let d: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(declared[0].as_ref().unwrap()).unwrap()).unwrap();
        let rows = rows(&path);
        let held_rows = d["held_packets"].as_u64().unwrap() as usize;
        let named: Vec<(u64, u64)> = d["unwritten"].as_array().unwrap().iter().map(|v| (v[0].as_u64().unwrap(), v[1].as_u64().unwrap())).collect();
        let mut seqs: Vec<u64> = rows[..held_rows].iter().map(|r| r[0]).collect();
        let events: u64 = rows[..held_rows].iter().map(|r| r[4]).sum::<u64>() + named.iter().map(|n| n.1).sum::<u64>();
        seqs.extend(named.iter().map(|n| n.0));
        assert!(!named.is_empty(), "packets were still unwritten at the second stop");
        assert!(seqs.windows(2).all(|w| w[1] == w[0] + 1) && seqs.len() == 60, "IMX636_SECOND_STOP_MUST_NAME_EVERY_UNWRITTEN_PACKET: on the disk or named, by seq: {seqs:?}");
        assert_eq!(events, 60 * EVENTS_PER_TRANSFER, "each named packet carries its events");
        drains.lock().unwrap()[0].slow(0);
        assert!(finish.join().unwrap());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_second_stop_whose_declaration_cannot_be_written_still_reports_the_unwritten_packets() {
        let dir = crate::test_root().join(format!("studio-slow-sink3-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (path, drains, session, _cam) = slow_recording(&dir, 40);
        std::fs::create_dir_all(path.with_extension("unwritten.json")).unwrap();
        let finish = std::thread::spawn(move || session.finish(Duration::from_secs(60)).is_ok());
        let r = crate::viewpool::drain_recordings(&drains, &AtomicBool::new(true), |_, _| {});
        let declared = r.expect_err("the second stop declares");
        assert_eq!(declared.len(), 1, "IMX636_SECOND_STOP_MUST_REPORT_A_DECLARATION_IT_COULD_NOT_WRITE: {declared:?}");
        let why = declared[0].as_ref().expect_err("the declaration's path is a directory");
        assert!(why.contains("\"unwritten\":[["), "the report names the unwritten packets: {why}");
        drains.lock().unwrap()[0].slow(0);
        assert!(finish.join().unwrap());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_fresh_picture_worker_after_the_clock_wrap_places_its_events_on_the_sensor_clock() {
        let words: [u16; 4] = [0x8001, 0x6010, 0x0005, 0x2007];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let fresh = unievent_evt::Evt3Decoder::new(unievent_backend_imx636::GEOMETRY).with_time_base(unievent_evt::TimeBase::Absolute);
        let sensor = (1i64 << 24) + 0x1010;
        let mut pool = super::Pool::new(1, crate::noise::Mode::All, None, Default::default()).unwrap();
        let binning = crate::live::Binning::into_view(unievent_backend_imx636::GEOMETRY);
        pool.submit(super::Job { fork: fresh, binning, loops: None, bytes, ticks: Some((sensor as u64, sensor as u64)), seq: 3, arrived: Instant::now() });
        let o = pool.ready(true).expect("the job's result");
        let times: Vec<i64> = o.kept.iter().map(|e| e.1).collect();
        assert_eq!(o.events, 1, "{times:?}");
        assert!(times == [sensor], "IMX636_A_FRESH_WORKER_DECODE_MUST_FOLLOW_THE_SENSOR_CLOCK_PAST_A_WRAP: the packet's ticks say {sensor} us, the worker placed its event at {times:?}");
    }

    #[test]
    fn a_picture_worker_hashes_the_events_it_emits_in_order() {
        use sha2::{Digest, Sha256};
        let words: [u16; 11] = [0x8001, 0x6010, 0x0005, 0x2007, 0x3000 | 1 << 11 | 100, 0x4005, 0x4001, 0x5080, 0x6020, 0x0009, 0x2003];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let fresh = || unievent_evt::Evt3Decoder::new(unievent_backend_imx636::GEOMETRY).with_time_base(unievent_evt::TimeBase::Absolute);
        let by_hand: [(u16, u16, u8, i64); 6] = [(7, 5, 0, 0x1010), (100, 5, 1, 0x1010), (102, 5, 1, 0x1010), (112, 5, 1, 0x1010), (131, 5, 1, 0x1010), (3, 9, 0, 0x1020)];
        let mut want = Sha256::new();
        for &(x, y, p, t) in &by_hand {
            let mut b = [0u8; 13];
            b[..2].copy_from_slice(&x.to_le_bytes());
            b[2..4].copy_from_slice(&y.to_le_bytes());
            b[4] = p;
            b[5..].copy_from_slice(&t.to_le_bytes());
            want.update(b);
        }
        let (want, n): ([u8; 32], u64) = (want.finalize().into(), by_hand.len() as u64);
        let mut pool = super::Pool::new(1, crate::noise::Mode::All, None, Default::default()).unwrap();
        let binning = crate::live::Binning::into_view(unievent_backend_imx636::GEOMETRY);
        pool.submit(super::Job { fork: fresh(), binning, loops: Some(0), bytes, ticks: None, seq: 7, arrived: Instant::now() });
        let o = pool.ready(true).expect("the job's result");
        assert_eq!((o.seq, o.events), (7, n));
        assert_eq!(o.digest, want, "IMX636_ORDERED_HASH_MUST_COVER_THE_EMITTED_EVENTS: the digest is not over (x, y, polarity, timestamp) in emitted order");
    }
}
