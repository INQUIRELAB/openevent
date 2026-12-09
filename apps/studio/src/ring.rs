//! The instant-replay ring: the wire packets of the session's lossless record branch, in immutable
//! segments shared by reference, bounded by bytes and seconds. Recordings, Save last N s and the paused view read
//! segments from here; the branch adapter only copies bytes (INV2).

use crate::engine::lock;
use std::collections::VecDeque;
use std::io;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use unievent_contract::{Packet, Record};
use unievent_session::{LostBy, Reason};

/// One packet inside a segment.
#[derive(Clone, Copy, Debug)]
pub struct Pk {
    pub off: u32,
    pub len: u32,
    pub seq: u64,
    /// Tick span (sensor us); a packet without ticks carries the previous packet's `hi` for both.
    pub lo: i64,
    pub hi: i64,
    pub arr_ns: u64,
    /// 1 raw packet, 2 clock, 3 config, 4 other control.
    pub kind: u8,
}

/// An immutable run of packets.
#[derive(Debug, Default)]
pub struct Seg {
    pub n: u64,
    /// Source generation (each camera start is one).
    pub gen: u64,
    pub bytes: SegBytes,
    pub pk: Vec<Pk>,
    pub t0: i64,
    pub t1: i64,
    /// Seqs the record lane missed inside this segment (source or lane loss), as `(first, last)`.
    pub lost: Vec<(u64, u64)>,
    /// Stream ends the session could not vouch for, inside this segment.
    pub uncertain: u32,
    /// When the segment began, on the host clock (for display) and on the monotonic clock (for its age).
    pub wall_ms: u64,
    pub mono_ms: u64,
}

impl Seg {
    pub fn packet(&self, k: usize) -> &[u8] {
        let p = &self.pk[k];
        &self.bytes[p.off as usize..(p.off + p.len) as usize]
    }
}

/// A segments bytes. The rings own segments live in named anonymous mappings (`[anon:event-vision-sdk-studio-ring]` in
/// /proc/<pid>/smaps), so the resident bytes the ring holds are measured, not inferred; other segments stay on the heap.
#[derive(Debug)]
pub enum SegBytes {
    Heap(Vec<u8>),
    #[cfg(target_os = "linux")]
    Mapped(RingMap),
}

impl Default for SegBytes {
    fn default() -> Self {
        SegBytes::Heap(Vec::new())
    }
}

impl From<Vec<u8>> for SegBytes {
    fn from(v: Vec<u8>) -> Self {
        SegBytes::Heap(v)
    }
}

impl std::ops::Deref for SegBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            SegBytes::Heap(v) => v,
            #[cfg(target_os = "linux")]
            SegBytes::Mapped(m) => unsafe { std::slice::from_raw_parts(m.at, m.len) },
        }
    }
}

pub const RING_REGION: &str = "[anon:event-vision-sdk-studio-ring]";
pub static RING_MAP_FAILURES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl SegBytes {
    pub fn ring(cap: usize) -> Self {
        #[cfg(target_os = "linux")]
        {
            if let Some(m) = RingMap::new(cap) {
                return SegBytes::Mapped(m);
            }
            RING_MAP_FAILURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        SegBytes::Heap(Vec::with_capacity(cap))
    }

    pub fn extend_from_slice(&mut self, b: &[u8]) {
        match self {
            SegBytes::Heap(v) => v.extend_from_slice(b),
            #[cfg(target_os = "linux")]
            SegBytes::Mapped(m) => {
                if m.len + b.len() > m.cap {
                    let Some(mut bigger) = RingMap::new((m.len + b.len()).max(2 * m.cap)) else {
                        RING_MAP_FAILURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let mut v = Vec::with_capacity(m.len + b.len());
                        v.extend_from_slice(&self[..]);
                        v.extend_from_slice(b);
                        *self = SegBytes::Heap(v);
                        return;
                    };
                    unsafe { std::ptr::copy_nonoverlapping(m.at, bigger.at, m.len) };
                    bigger.len = m.len;
                    *m = bigger;
                }
                unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), m.at.add(m.len), b.len()) };
                m.len += b.len();
            }
        }
    }

    pub fn shrink_to_fit(&mut self) {
        match self {
            SegBytes::Heap(v) => v.shrink_to_fit(),
            #[cfg(target_os = "linux")]
            SegBytes::Mapped(m) => m.shrink(),
        }
    }
}

#[cfg(target_os = "linux")]
#[derive(Debug)]
pub struct RingMap {
    at: *mut u8,
    len: usize,
    cap: usize,
}

// SAFETY: a RingMap owns its mapping alone; it is written only through `&mut` and read through `&`.
#[cfg(target_os = "linux")]
unsafe impl Send for RingMap {}
#[cfg(target_os = "linux")]
unsafe impl Sync for RingMap {}

#[cfg(target_os = "linux")]
impl RingMap {
    fn page() -> usize {
        match unsafe { libc::sysconf(libc::_SC_PAGESIZE) } {
            n if n > 0 => n as usize,
            _ => 4096,
        }
    }

    fn new(want: usize) -> Option<RingMap> {
        const PR_SET_VMA: libc::c_int = 0x5356_4d41;
        let cap = want.max(1).div_ceil(Self::page()) * Self::page();
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
        let at = unsafe { libc::mmap(std::ptr::null_mut(), cap, libc::PROT_READ | libc::PROT_WRITE, flags, -1, 0) };
        if at == libc::MAP_FAILED {
            return None;
        }
        unsafe {
            libc::madvise(at, cap, libc::MADV_NOHUGEPAGE);
            libc::prctl(PR_SET_VMA, 0 as libc::c_ulong, at as libc::c_ulong, cap as libc::c_ulong, c"event-vision-sdk-studio-ring".as_ptr() as libc::c_ulong);
        }
        Some(RingMap { at: at.cast(), len: 0, cap })
    }

    fn shrink(&mut self) {
        let keep = self.len.max(1).div_ceil(Self::page()) * Self::page();
        if keep < self.cap {
            unsafe { libc::munmap(self.at.add(keep).cast(), self.cap - keep) };
            self.cap = keep;
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for RingMap {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.at.cast(), self.cap) };
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EndBoundary { pub gen: u64, pub segment: u64, pub seq: u64 }

pub struct Ring {
    pub segs: VecDeque<Arc<Seg>>,
    open: Seg,
    pub bytes: u64,
    pub max_bytes: u64,
    pub max_us: i64,
    next_n: u64,
    pub gen: u64,
    /// The last Clock and Config packets per generation, prepended to every archive part.
    pub ctrl: Vec<(u64, Vec<u8>)>,
    pub evicted_bytes: u64,
    pub lost_seqs: u64,
    last_hi: i64,
    pub uncertain: u64,
    /// Last packet arrival at the record branch, with its camera generation.
    pub last_packet: Option<(u64, Instant)>,
    /// Recorder callback acknowledgement; closing a buffer segment alone never sets this.
    pub ended_gen: Option<u64>,
    ended_boundary: Option<EndBoundary>,
    loss_evidence: VecDeque<(u64, i64, u64, u64)>,
    last_record: Option<(u64, u64)>,
}

/// A loss-evidence entry that stands for "not known": the recorder lane declared lost packets here, and one of them
/// may have carried a newer count.
const LOSS_UNKNOWN: u64 = u64::MAX;

pub const SEG_BYTES: usize = 1 << 20;
pub const SEG_US: i64 = 250_000;

pub const RSS_BUDGET_BYTES: u64 = 512 << 20;
pub const RSS_BASE_BYTES: u64 = RSS_BUDGET_BYTES - 256_000_000;
pub const MAX_RING_MB: f64 = (RSS_BUDGET_BYTES - RSS_BASE_BYTES) as f64 / 1e6;

impl Ring {
    pub fn new(max_bytes: u64, max_s: f64) -> Ring {
        Ring {
            segs: VecDeque::new(),
            open: Seg::default(),
            bytes: 0,
            max_bytes,
            max_us: (max_s * 1e6) as i64,
            next_n: 1,
            gen: 0,
            ctrl: Vec::new(),
            evicted_bytes: 0,
            lost_seqs: 0,
            last_hi: 0,
            uncertain: 0,
            last_packet: None,
            ended_gen: None,
            ended_boundary: None,
            loss_evidence: VecDeque::new(),
            last_record: None,
        }
    }

    /// Offered segments and the terminal boundary belong to the same ring-lock observation.
    pub fn offer(&self, after: u64) -> (Vec<Arc<Seg>>, Option<EndBoundary>) {
        let end = self.ended_boundary.or_else(|| self.ended_gen.map(|gen| {
            let last = self.segs.iter().rev().find(|s| s.gen == gen);
            EndBoundary { gen, segment: last.map_or(0, |s| s.n), seq: self.last_record.filter(|&(g, _)| g == gen).map_or_else(|| self.segs.iter().rev().filter(|s| s.gen == gen).find_map(|s| s.pk.last()).map_or(0, |p| p.seq), |(_, seq)| seq) }
        }));
        (self.since(after), end)
    }

    /// The cumulative count of frames lost in camera start `gen` in force at sensor time `start`: the newest evidence
    /// at or before it. Without any, the count is 0 (the backend starts it at 0 at each camera start and announces
    /// every change). When the newest entry is a loss the recorder lane declared, the count is not known (`None`)
    /// until a later packet carries it again.
    pub fn loss_at(&self, gen: u64, start: i64) -> Option<u64> {
        match self.loss_evidence.iter().rev().find(|&&(g, t, _, _)| g == gen && t <= start) {
            Some(e) => (e.3 != LOSS_UNKNOWN).then_some(e.3),
            None => Some(0),
        }
    }

    fn gap(&mut self, gen: u64) {
        if self.loss_evidence.back().is_none_or(|&(g, _, _, v)| g != gen || v != LOSS_UNKNOWN) {
            let seq = self.last_record.filter(|&(g, _)| g == gen).map_or(0, |(_, s)| s);
            self.loss_evidence.push_back((gen, self.last_hi, seq, LOSS_UNKNOWN));
        }
    }

    pub fn set_limits(&mut self, max_bytes: u64, max_s: f64) {
        self.max_bytes = max_bytes;
        self.max_us = (max_s * 1e6) as i64;
        self.evict();
    }

    pub(crate) fn push(&mut self, seq: u64, wire: &[u8], arr_ns: u64, gen: u64) {
        if gen != self.open.gen {
            self.close();
        }
        self.gen = gen;
        self.last_record = Some((gen, seq));
        let (lo, hi, kind) = match Packet::decode(wire) {
            Ok(p) => {
                let kind = match p.record {
                    Record::RawPacket(_) => 1,
                    Record::Clock { .. } => 2,
                    Record::Config(_) => 3,
                    _ => 4,
                };
                let (lo, hi) = p.ticks.map_or((self.last_hi, self.last_hi), |(a, b)| (a as i64, b as i64));
                (lo, hi, kind)
            }
            Err(_) => (self.last_hi, self.last_hi, 4),
        };
        if let Some(value) = Packet::decode(wire).ok().as_ref().and_then(frame_loss) {
            if self.loss_evidence.back().is_none_or(|&(g, _, _, v)| g != gen || v != value) {
                self.loss_evidence.push_back((gen, hi, seq, value));
            }
        }
        if kind == 1 {
            self.last_hi = hi;
        }
        if kind == 2 || kind == 3 {
            self.ctrl.retain(|(g, _)| *g == gen);
            self.ctrl.push((gen, wire.to_vec()));
            if self.ctrl.len() > 16 {
                self.ctrl.remove(0);
            }
        }
        let s = &mut self.open;
        if s.pk.is_empty() {
            s.gen = gen;
            s.t0 = lo;
            s.wall_ms = crate::engine::unix_ms();
            s.mono_ms = crate::engine::mono_ms();
            s.bytes = SegBytes::ring(SEG_BYTES + (SEG_BYTES >> 2));
        }
        s.pk.push(Pk { off: s.bytes.len() as u32, len: wire.len() as u32, seq, lo, hi, arr_ns, kind });
        s.bytes.extend_from_slice(wire);
        s.t1 = s.t1.max(hi);
        if s.bytes.len() >= SEG_BYTES || s.t1 - s.t0 >= SEG_US {
            self.close();
        }
    }

    /// Closes the open segment (also on a recording stop, so the writer sees every packet so far).
    pub fn close(&mut self) {
        if self.open.pk.is_empty() && self.open.lost.is_empty() && self.open.uncertain == 0 {
            return;
        }
        if self.open.pk.is_empty() {
            self.open.gen = self.gen;
            self.open.t0 = self.last_hi;
            self.open.t1 = self.last_hi;
            self.open.wall_ms = crate::engine::unix_ms();
            self.open.mono_ms = crate::engine::mono_ms();
        }
        let mut s = std::mem::take(&mut self.open);
        s.n = self.next_n;
        self.next_n += 1;
        s.bytes.shrink_to_fit();
        self.bytes += s.bytes.len() as u64;
        self.segs.push_back(Arc::new(s));
        self.evict();
    }

    fn evidence_generation(&mut self, gen: u64) {
        if self.open.gen != gen { self.close(); }
        if self.gen != gen { self.last_hi = 0; }
        self.gen = gen;
        self.open.gen = gen;
    }

    fn evict(&mut self) {
        // Time is bounded by the monotonic arrival clock, so segments of an earlier camera start (another sensor clock)
        // age out too, and a step of the host clock (a Pi without a battery clock syncing) changes nothing.
        while self.segs.len() > 1 {
            let (a, b) = (self.segs.front().expect("len > 1"), self.segs.back().expect("len > 1"));
            let span_us = (b.mono_ms.saturating_sub(a.mono_ms) as i64) * 1000;
            if self.bytes <= self.max_bytes && span_us <= self.max_us {
                break;
            }
            let s = self.segs.pop_front().expect("len > 1");
            self.bytes -= s.bytes.len() as u64;
            self.evicted_bytes += s.bytes.len() as u64;
        }
        // Retain the newest predecessor of the surviving buffer, including evidence evicted from it.
        if let Some(first) = self.segs.front().and_then(|s| s.pk.first()) {
            while self.loss_evidence.len() > 1 && (self.loss_evidence[1].0 < self.gen || self.loss_evidence[1].0 == self.gen && self.loss_evidence[1].2 <= first.seq) {
                self.loss_evidence.pop_front();
            }
        }

    }

    /// Closed segments with `n > after`.
    pub fn since(&self, after: u64) -> Vec<Arc<Seg>> {
        self.segs.iter().filter(|s| s.n > after).cloned().collect()
    }

    /// What the ring holds now, of the current generation: (oldest tick, newest tick).
    pub fn span(&self) -> Option<(i64, i64)> {
        let g = self.gen;
        let first = self.segs.iter().find(|s| s.gen == g)?;
        let last = if !self.open.pk.is_empty() && self.open.gen == g { self.open.t1 } else { self.segs.back()?.t1 };
        Some((first.t0, last))
    }
}

/// The session's recorder branch: copies each admitted packet into the ring and nothing else.
/// The cumulative count of frames missing from the receiver's sequence in the packet's camera start, when the packet
/// carries it. The GenX320 backend starts it at 0 in each camera start and puts each change on the first RawPacket of
/// the frame that follows the loss, or on a heartbeat when that frame publishes nothing; the ring and every clip tally
/// read it here, on any record type alike.
pub fn frame_loss(p: &Packet) -> Option<u64> {
    p.evidence.iter().filter(|ev| ev.counter == unievent_backend_genx320::SEQUENCE_GAP).find_map(|ev| ev.value)
}

pub struct RingRecorder {
    pub ring: Arc<Mutex<Ring>>,
    pub gen: u64,
    pub t0: Instant,
}

impl unievent_session::Recorder for RingRecorder {
    fn packet(&mut self, seq: u64, wire: &[u8], arrived: Instant) -> io::Result<()> {
        let ns = arrived.saturating_duration_since(self.t0).as_nanos() as u64;
        let mut r = lock(&self.ring);
        r.last_packet = Some((self.gen, arrived));
        r.push(seq, wire, ns, self.gen);
        Ok(())
    }
    fn lost(&mut self, first: u64, last: u64, _by: LostBy) -> io::Result<()> {
        let mut r = lock(&self.ring);
        r.evidence_generation(self.gen);
        r.gap(self.gen);
        r.lost_seqs += last - first + 1;
        r.open.lost.push((first, last));
        Ok(())
    }
    fn uncertain(&mut self, _after: u64) -> io::Result<()> {
        let mut r = lock(&self.ring);
        r.evidence_generation(self.gen);
        r.gap(self.gen);
        r.uncertain += 1;
        r.open.uncertain += 1;
        Ok(())
    }
    fn close(&mut self, _reason: &Reason) -> io::Result<()> {
        let mut ring = lock(&self.ring);
        ring.close();
        ring.ended_gen = Some(self.gen);
        let last = ring.segs.iter().rev().find(|s| s.gen == self.gen);
        ring.ended_boundary = Some(EndBoundary { gen: self.gen, segment: last.map_or(0, |s| s.n), seq: ring.last_record.filter(|&(g, _)| g == self.gen).map_or(0, |(_, seq)| seq) });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recorder_stamps_each_arrival_for_the_writer() {
        use unievent_session::Recorder;
        let ring = Arc::new(Mutex::new(Ring::new(1024, 30.0)));
        let arrived = Instant::now();
        let mut rec = RingRecorder { ring: ring.clone(), gen: 9, t0: arrived };
        rec.packet(1, b"first", arrived).unwrap();
        assert_eq!(lock(&ring).last_packet, Some((9, arrived)));
        let later = arrived + std::time::Duration::from_millis(1);
        rec.packet(2, b"second", later).unwrap();
        assert_eq!(lock(&ring).last_packet, Some((9, later)));
    }

    #[test]
    fn terminal_evidence_is_published_without_packets() {
        let mut r = Ring::new(1024, 30.0);
        r.gen = 7;
        r.open.gen = 7;
        r.open.lost.push((3, 5));
        r.open.uncertain = 1;
        r.close();
        let segs = r.since(0);
        assert_eq!(segs.len(), 1, "terminal evidence disappeared");
        assert_eq!(segs[0].gen, 7);
        assert_eq!(segs[0].lost, vec![(3, 5)]);
        assert_eq!(segs[0].uncertain, 1);
    }

    fn timed_seg(n: u64, mono_ms: u64, wall_ms: u64) -> Arc<Seg> {
        Arc::new(Seg { n, gen: 1, t0: 0, t1: 0, mono_ms, wall_ms, bytes: vec![0; 10].into(), ..Seg::default() })
    }

    /// Replay history age used the host clock, so a forward step (a Pi without a battery clock syncing at boot)
    /// evicted all but one segment and a backward step stopped time eviction. It follows the monotonic clock.
    #[test]
    fn replay_age_follows_the_monotonic_clock_when_the_host_clock_steps() {
        let load = |wall: &dyn Fn(u64) -> u64| {
            let mut r = Ring::new(1 << 20, 5.0);
            // ten segments, one per second of real time
            for k in 0..10u64 {
                r.bytes += 10;
                r.segs.push_back(timed_seg(k + 1, k * 1000, wall(k)));
            }
            r.evict();
            r.segs.iter().map(|s| s.n).collect::<Vec<_>>()
        };
        let steady = load(&|k| 1_000_000 + k * 1000);
        assert_eq!(steady, (5..=10).collect::<Vec<_>>(), "five seconds of history with a steady host clock");
        let forward = load(&|k| if k < 5 { 1_000_000 + k * 1000 } else { 90_000_000 + k * 1000 });
        assert_eq!(forward, steady, "a forward step of the host clock must not evict the history");
        let backward = load(&|k| if k < 5 { 90_000_000 + k * 1000 } else { 1_000_000 + k * 1000 });
        assert_eq!(backward, steady, "a backward step of the host clock must not stop age eviction");
    }

    #[test]
    fn ring_is_bounded_by_bytes() {
        let mut r = Ring::new(3 << 20, 30.0);
        let junk = vec![0u8; 100_000];
        for k in 0..100u64 {
            r.push(k + 1, &junk, k, 1);
        }
        r.close();
        assert!(r.bytes <= 3 << 20, "{} bytes", r.bytes);
        assert!(r.evicted_bytes > 0);
        let n = r.since(0).len();
        assert!(n >= 2, "{n} segments");
    }
    /// No loss evidence in a camera start means no frame lost so far (the count starts at 0 and every change is
    /// announced); a loss the recorder lane declared before the boundary makes it unknown.
    #[test]
    fn the_loss_count_at_a_boundary_is_zero_without_evidence_and_unknown_after_a_declared_gap() {
        use unievent_session::Recorder as _;
        let ring = Arc::new(Mutex::new(Ring::new(1 << 20, 30.0)));
        let mut rec = RingRecorder { ring: ring.clone(), gen: 3, t0: Instant::now() };
        rec.packet(1, b"x", Instant::now()).unwrap();
        assert_eq!(lock(&ring).loss_at(3, 1_000), Some(0));
        rec.lost(2, 4, LostBy::Lane).unwrap();
        assert_eq!(lock(&ring).loss_at(3, 1_000), None);
        assert_eq!(lock(&ring).loss_at(3, -1), Some(0), "a boundary before the declared loss");
        // a later packet carrying the count makes it known again
        lock(&ring).loss_evidence.push_back((3, 2_000, 5, 4));
        assert_eq!(lock(&ring).loss_at(3, 2_500), Some(4));
        rec.gen = 4;
        rec.packet(1, b"x", Instant::now()).unwrap();
        assert_eq!(lock(&ring).loss_at(4, 1_000), Some(0), "each camera start counts from 0");
    }

    #[test]
    fn terminal_ack_keeps_sequence_when_last_segment_only_holds_evidence() {
        use unievent_session::Recorder as _;
        let ring = Arc::new(Mutex::new(Ring::new(1024, 30.0)));
        let mut rec = RingRecorder { ring: ring.clone(), gen:9, t0:Instant::now() };
        rec.packet(41, b"packet", Instant::now()).unwrap();
        lock(&ring).close();
        rec.uncertain(41).unwrap();
        rec.close(&Reason::Stopped).unwrap();
        let (segs, end) = lock(&ring).offer(0);
        let end = end.unwrap();
        assert_eq!(segs.len(), 2);
        assert_eq!((end.gen, end.segment, end.seq), (9, 2, 41));
    }

}
