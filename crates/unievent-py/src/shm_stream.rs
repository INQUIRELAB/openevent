use crate::serve_engine::{built_to_py, Assembler, Built};
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use std::sync::atomic::{fence, AtomicI64, AtomicU16, AtomicU32, AtomicU64, Ordering::*};
use std::time::{Duration, Instant};
use unievent_core::EventCD;

pub const MAGIC: u32 = 0x5348_4D45;
pub const VERSION: u32 = 1;
pub const HEADER_BYTES: usize = 4096;
pub const MAX_READERS: usize = 16;
pub const READERS_OFFSET: usize = 192;
pub const READER_SLOT_BYTES: usize = 64;
pub const READER_STALE_US: u64 = 5_000_000;
const FLAG_GAP: u8 = 1;

const OFF_WIDTH: usize = 8;
const OFF_HEIGHT: usize = 10;
const OFF_CAPACITY: usize = 16;
const OFF_RING_OFFSET: usize = 24;
const OFF_WRITER_PID: usize = 48;
const OFF_GENERATION: usize = 64;
const OFF_WRITE_SEQ: usize = 72;
const OFF_LAST_WRITE_MONO_US: usize = 80;
const OFF_LAST_SENSOR_T_US: usize = 88;
const OFF_EVENTS_WRITTEN: usize = 104;
const OFF_WRITE_START_SEQ: usize = 112;
const OFF_NOTIFY_SEQ: usize = 120;
const OFF_ACTIVE_READERS: usize = 128;
const OFF_WAITERS: usize = 132;

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub struct ShmEvent {
    pub t_us: i64,
    pub x: u16,
    pub y: u16,
    pub p: u8,
    pub flags: u8,
    pub pad: u16,
}

const _: () = assert!(std::mem::size_of::<ShmEvent>() == 16);

pub fn mono_ns() -> u64 {
    let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    (ts.tv_sec as u64) * 1_000_000_000 + ts.tv_nsec as u64
}

fn mono_us() -> u64 {
    mono_ns() / 1000
}

fn futex_wait(addr: &AtomicU32, expected: u32, timeout: Duration) -> bool {
    let ts = libc::timespec { tv_sec: timeout.as_secs() as libc::time_t, tv_nsec: timeout.subsec_nanos() as libc::c_long };
    let rc = unsafe { libc::syscall(libc::SYS_futex, addr as *const AtomicU32, libc::FUTEX_WAIT, expected, &ts as *const libc::timespec, std::ptr::null::<u32>(), 0) };
    rc == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR)
}

const SIGNAL_POLL: Duration = Duration::from_millis(10);

struct Live {
    path: String,
    slot: usize,
    token: u32,
    pid: u32,
}

static LIVE: std::sync::Mutex<Vec<Live>> = std::sync::Mutex::new(Vec::new());

fn live() -> std::sync::MutexGuard<'static, Vec<Live>> {
    LIVE.lock().unwrap_or_else(|e| e.into_inner())
}

fn release_slot(m: &Map, slot: usize, token: u32, pid: u32) {
    if m.lock(true) {
        let o = m.slot(slot);
        if m.u32(o).load(Acquire) == token && m.u32(o + 4).load(Relaxed) == pid {
            m.u32(o).store(0, Release);
            m.u32(o + 4).store(0, Relaxed);
        }
        let active = (0..MAX_READERS).filter(|&i| m.u32(m.slot(i)).load(Acquire) != 0).count() as u32;
        m.u32(OFF_ACTIVE_READERS).store(active, Release);
        m.lock(false);
    }
}

#[pyfunction]
pub fn shm_release_all() -> usize {
    let me = std::process::id();
    let mut g = live();
    let mut n = 0;
    for l in g.iter().filter(|l| l.pid == me) {
        if let Ok(m) = Map::open(&l.path, true) {
            release_slot(&m, l.slot, l.token, l.pid);
            n += 1;
        }
    }
    g.retain(|l| l.pid != me);
    n
}

fn on_main_thread() -> bool {
    unsafe { libc::syscall(libc::SYS_gettid) as libc::pid_t == libc::getpid() }
}

fn pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    if unsafe { libc::kill(pid as libc::pid_t, 0) } == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
}

struct Map {
    fd: libc::c_int,
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for Map {}
unsafe impl Sync for Map {}

impl Map {
    fn open(path: &str, write: bool) -> Result<Map, String> {
        let c = std::ffi::CString::new(path).map_err(|_| format!("{path}: path holds a NUL byte"))?;
        let flags = if write { libc::O_RDWR } else { libc::O_RDONLY } | libc::O_NOFOLLOW | libc::O_CLOEXEC;
        let fd = unsafe { libc::open(c.as_ptr(), flags) };
        if fd < 0 {
            return Err(format!("{path}: {}", std::io::Error::last_os_error()));
        }
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        let fail = |fd: libc::c_int, m: String| {
            unsafe { libc::close(fd) };
            Err(m)
        };
        if unsafe { libc::fstat(fd, &mut st) } != 0 {
            return fail(fd, format!("{path}: {}", std::io::Error::last_os_error()));
        }
        if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
            return fail(fd, format!("{path}: not a regular file"));
        }
        if st.st_uid != unsafe { libc::getuid() } {
            return fail(fd, format!("{path}: owned by uid {}, not by this user", st.st_uid));
        }
        let len = st.st_size as usize;
        if len < HEADER_BYTES {
            return fail(fd, format!("{path}: {len} bytes is smaller than the {HEADER_BYTES}-byte header"));
        }
        let prot = if write { libc::PROT_READ | libc::PROT_WRITE } else { libc::PROT_READ };
        let ptr = unsafe { libc::mmap(std::ptr::null_mut(), len, prot, libc::MAP_SHARED, fd, 0) };
        if ptr == libc::MAP_FAILED {
            return fail(fd, format!("mmap {path}: {}", std::io::Error::last_os_error()));
        }
        Ok(Map { fd, ptr: ptr.cast(), len })
    }

    #[inline(always)]
    fn u16(&self, off: usize) -> &AtomicU16 {
        unsafe { &*(self.ptr.add(off) as *const AtomicU16) }
    }
    #[inline(always)]
    fn u32(&self, off: usize) -> &AtomicU32 {
        unsafe { &*(self.ptr.add(off) as *const AtomicU32) }
    }
    #[inline(always)]
    fn u64(&self, off: usize) -> &AtomicU64 {
        unsafe { &*(self.ptr.add(off) as *const AtomicU64) }
    }
    #[inline(always)]
    fn i64(&self, off: usize) -> &AtomicI64 {
        unsafe { &*(self.ptr.add(off) as *const AtomicI64) }
    }
    fn magic(&self) -> (u32, u32) {
        unsafe { ((self.ptr as *const u32).read(), (self.ptr.add(4) as *const u32).read()) }
    }
    fn slot(&self, i: usize) -> usize {
        READERS_OFFSET + i * READER_SLOT_BYTES
    }
    fn lock(&self, on: bool) -> bool {
        unsafe { libc::flock(self.fd, if on { libc::LOCK_EX } else { libc::LOCK_UN }) == 0 }
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr.cast(), self.len);
            libc::close(self.fd);
        }
    }
}

fn header_dict<'py>(py: Python<'py>, m: &Map) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let (magic, version) = m.magic();
    d.set_item("magic", magic)?;
    d.set_item("version", version)?;
    d.set_item("width", m.u16(OFF_WIDTH).load(Acquire))?;
    d.set_item("height", m.u16(OFF_HEIGHT).load(Acquire))?;
    d.set_item("capacity_events", m.u64(OFF_CAPACITY).load(Relaxed))?;
    d.set_item("writer_pid", m.u64(OFF_WRITER_PID).load(Relaxed))?;
    d.set_item("generation", m.u64(OFF_GENERATION).load(Acquire))?;
    d.set_item("write_seq", m.u64(OFF_WRITE_SEQ).load(Acquire))?;
    d.set_item("events_written", m.u64(OFF_EVENTS_WRITTEN).load(Relaxed))?;
    d.set_item("last_write_mono_us", m.u64(OFF_LAST_WRITE_MONO_US).load(Relaxed))?;
    d.set_item("last_sensor_t_us", m.i64(OFF_LAST_SENSOR_T_US).load(Relaxed))?;
    d.set_item("active_readers", m.u32(OFF_ACTIVE_READERS).load(Acquire))?;
    let mut slots = Vec::new();
    for i in 0..MAX_READERS {
        let o = m.slot(i);
        if m.u32(o).load(Acquire) != 0 {
            slots.push((i, m.u32(o + 4).load(Relaxed), m.u64(o + 16).load(Relaxed)));
        }
    }
    d.set_item("slots", slots)?;
    d.set_item("bytes_total", m.len)?;
    Ok(d)
}

#[pyfunction]
pub fn shm_info<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let m = Map::open(path, false).map_err(PyOSError::new_err)?;
    header_dict(py, &m)
}

struct Inner {
    map: Option<Map>,
    path: String,
    cap: u64,
    mask: u64,
    ring_off: usize,
    slot: usize,
    token: u32,
    pid: u32,
    read_seq: u64,
    gen: u64,
    dropped: u64,
    torn: u64,
    gaps: u64,
    events: u64,
    windows: u64,
    resets_gen: u64,
    last_hb: u64,
    scratch: Vec<ShmEvent>,
    asm: Option<Assembler>,
    last_handoff_us: f64,
    max_batch: usize,
    spin: Duration,
    drained: u64,
}

impl Inner {
    fn owns(&self) -> bool {
        let m = self.map.as_ref().unwrap();
        let o = m.slot(self.slot);
        m.u32(o).load(Acquire) == self.token && m.u32(o + 4).load(Relaxed) == self.pid
    }

    fn heartbeat(&mut self, now: u64, every: u64, read: bool) {
        if now.saturating_sub(self.last_hb) < every || !self.owns() {
            return;
        }
        let m = self.map.as_ref().unwrap();
        let o = m.slot(self.slot);
        if read {
            m.u64(o + 8).store(self.read_seq, Relaxed);
            m.u64(o + 24).store(self.dropped, Relaxed);
        }
        m.u64(o + 16).store(now, Relaxed);
        self.last_hb = now;
    }

    fn read_batch(&mut self, deadline: Instant, abort: &mut dyn FnMut() -> bool) -> Option<(usize, Option<f64>)> {
        self.scratch.clear();
        let mut polled = Instant::now();
        loop {
            let m = self.map.as_ref().unwrap();
            let gen1 = m.u64(OFF_GENERATION).load(Acquire);
            let w = m.u64(OFF_WRITE_SEQ).load(Acquire);
            if gen1 != self.gen {
                self.gen = gen1;
                self.resets_gen += 1;
                if w.wrapping_sub(self.read_seq) > self.cap {
                    self.read_seq = w;
                }
            }
            let r0 = self.read_seq;
            if w == r0 {
                let now = Instant::now();
                self.heartbeat(mono_us(), 250_000, true);
                if now >= deadline {
                    return Some((0, None));
                }
                let m = self.map.as_ref().unwrap();
                let spin_end = (now + self.spin).min(deadline);
                while m.u64(OFF_WRITE_SEQ).load(Acquire) == r0 && Instant::now() < spin_end {
                    std::hint::spin_loop();
                }
                if m.u64(OFF_WRITE_SEQ).load(Acquire) != r0 {
                    continue;
                }
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    return Some((0, None));
                }
                let nseq = m.u32(OFF_NOTIFY_SEQ).load(Acquire);
                m.u32(OFF_WAITERS).store(1, Release);
                fence(SeqCst);
                let mut intr = false;
                if m.u64(OFF_WRITE_SEQ).load(Acquire) == r0 {
                    intr = futex_wait(m.u32(OFF_NOTIFY_SEQ), nseq, rem.min(Duration::from_millis(2)));
                }
                if intr || polled.elapsed() >= SIGNAL_POLL {
                    polled = Instant::now();
                    if abort() {
                        return None;
                    }
                }
                continue;
            }
            let mut r = r0;
            let mut dropped = 0u64;
            if w.wrapping_sub(r) > self.cap {
                let nr = w.wrapping_sub(self.cap);
                dropped = nr.wrapping_sub(r);
                r = nr;
            }
            let n = (w.wrapping_sub(r) as usize).min(self.max_batch);
            let idx = (r & self.mask) as usize;
            let first = n.min(self.cap as usize - idx);
            self.scratch.reserve(n);
            unsafe {
                let ring = m.ptr.add(self.ring_off) as *const ShmEvent;
                let dst = self.scratch.as_mut_ptr();
                std::ptr::copy_nonoverlapping(ring.add(idx), dst, first);
                if first < n {
                    std::ptr::copy_nonoverlapping(ring, dst.add(first), n - first);
                }
                self.scratch.set_len(n);
            }
            fence(SeqCst);
            let ws = m.u64(OFF_WRITE_START_SEQ).load(Acquire);
            let gen2 = m.u64(OFF_GENERATION).load(Acquire);
            if gen2 != gen1 || ws.wrapping_sub(r) > self.cap {
                let fresh = m.u64(OFF_WRITE_SEQ).load(Acquire);
                self.dropped = self.dropped.wrapping_add(fresh.wrapping_sub(self.read_seq));
                self.read_seq = fresh;
                self.gen = gen2;
                self.torn += 1;
                self.scratch.clear();
                self.heartbeat(mono_us(), 0, true);
                continue;
            }
            let now = mono_us();
            let lw = m.u64(OFF_LAST_WRITE_MONO_US).load(Relaxed);
            let handoff = if lw > 0 && now >= lw { (now - lw) as f64 } else { 0.0 };
            self.read_seq = r.wrapping_add(n as u64);
            self.dropped = self.dropped.wrapping_add(dropped);
            self.heartbeat(now, 50_000, true);
            return Some((n, Some(handoff)));
        }
    }

    #[cfg(test)]
    fn next_window(&mut self, timeout: Duration) -> Built {
        self.next_window_or_abort(timeout, &mut || false).unwrap()
    }

    fn next_window_or_abort(&mut self, timeout: Duration, abort: &mut dyn FnMut() -> bool) -> Option<Built> {
        if let Some(b) = self.asm.as_mut().unwrap().ready.pop_front() {
            return Some(b);
        }
        let deadline = Instant::now() + timeout;
        loop {
            let (n, handoff) = self.read_batch(deadline, abort)?;
            if let Some(h) = handoff {
                self.last_handoff_us = h;
            }
            if n > 0 {
                self.events += n as u64;
                let asm = self.asm.as_mut().unwrap();
                for e in &self.scratch[..n] {
                    if e.flags & FLAG_GAP != 0 {
                        self.gaps += 1;
                    }
                    asm.push(EventCD { x: e.x, y: e.y, p: e.p as i16, t: e.t_us });
                }
                if let Some(b) = asm.ready.pop_front() {
                    return Some(b);
                }
            }
            if Instant::now() >= deadline {
                return Some(self.asm.as_mut().unwrap().flush_timeout());
            }
        }
    }

    fn unregister(&mut self) {
        if let Some(m) = self.map.as_ref() {
            release_slot(m, self.slot, self.token, self.pid);
            live().retain(|l| !(l.token == self.token && l.slot == self.slot && l.pid == self.pid && l.path == self.path));
        }
        self.map = None;
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        self.unregister();
    }
}

#[pyclass(module = "event_vision_sdk._native")]
pub struct ShmRingReader {
    inner: Inner,
    grid: usize,
    width: u32,
    height: u32,
}

static TOKEN_SEQ: AtomicU32 = AtomicU32::new(0);

#[pymethods]
impl ShmRingReader {
    #[new]
    #[pyo3(signature = (path, *, window_us=50_000, grid=8, rvt=false, name="openevent", start_at="latest", spin_us=200, max_batch=65536, keep_events=true))]
    #[allow(clippy::too_many_arguments)]
    fn new(path: &str, window_us: i64, grid: usize, rvt: bool, name: &str, start_at: &str, spin_us: u64, max_batch: usize, keep_events: bool) -> PyResult<Self> {
        let earliest = match start_at {
            "latest" => false,
            "earliest" => true,
            s => return Err(PyValueError::new_err(format!("start_at must be 'latest' or 'earliest', not {s:?}"))),
        };
        let m = Map::open(path, true).map_err(PyOSError::new_err)?;
        let (magic, version) = m.magic();
        if magic != MAGIC || version != VERSION {
            return Err(PyValueError::new_err(format!("{path}: not an event ring (magic 0x{magic:08x}, version {version})")));
        }
        let cap = m.u64(OFF_CAPACITY).load(Relaxed);
        let ring_off = m.u64(OFF_RING_OFFSET).load(Relaxed) as usize;
        if cap == 0 || !cap.is_power_of_two() || ring_off < HEADER_BYTES || ring_off as u64 + cap * 16 > m.len as u64 {
            return Err(PyValueError::new_err(format!("{path}: ring capacity {cap} at offset {ring_off} does not fit {} bytes", m.len)));
        }
        let (width, height) = (m.u16(OFF_WIDTH).load(Acquire) as u32, m.u16(OFF_HEIGHT).load(Acquire) as u32);
        let (w, h) = (if width == 0 { 1280 } else { width }, if height == 0 { 720 } else { height });
        let asm = Assembler::new(window_us, w, h, grid, rvt).map_err(PyValueError::new_err)?.with_keep(keep_events);
        let pid = std::process::id();
        let seq = TOKEN_SEQ.fetch_add(1, Relaxed).wrapping_add(1) & 0xFFFF;
        let token = ((pid & 0x7FFF) << 16 | ((seq ^ (mono_ns() as u32 & 0xFFFF)) & 0xFFFF)) | 1;
        if !m.lock(true) {
            return Err(PyOSError::new_err(format!("{path}: flock failed: {}", std::io::Error::last_os_error())));
        }
        let now = mono_us();
        let mut chosen = None;
        let mut active = 0u32;
        for i in 0..MAX_READERS {
            let o = m.slot(i);
            if m.u32(o).load(Acquire) != 0 {
                let spid = m.u32(o + 4).load(Relaxed);
                let seen = m.u64(o + 16).load(Relaxed);
                if now.saturating_sub(seen) > READER_STALE_US || !pid_alive(spid) {
                    m.u32(o).store(0, Release);
                    m.u32(o + 4).store(0, Relaxed);
                } else {
                    active += 1;
                }
            }
            if chosen.is_none() && m.u32(o).load(Acquire) == 0 {
                chosen = Some(i);
            }
        }
        let Some(slot) = chosen else {
            m.lock(false);
            return Err(PyRuntimeError::new_err(format!("{path}: all {MAX_READERS} reader slots are busy")));
        };
        let w_seq = m.u64(OFF_WRITE_SEQ).load(Acquire);
        let gen = m.u64(OFF_GENERATION).load(Acquire);
        let start = if earliest { w_seq.saturating_sub(cap) } else { w_seq };
        let o = m.slot(slot);
        m.u32(o + 4).store(pid, Relaxed);
        m.u64(o + 8).store(start, Relaxed);
        m.u64(o + 16).store(now, Relaxed);
        m.u64(o + 24).store(0, Relaxed);
        let mut nm = [0u8; 32];
        let b = name.as_bytes();
        nm[..b.len().min(31)].copy_from_slice(&b[..b.len().min(31)]);
        unsafe { std::ptr::copy_nonoverlapping(nm.as_ptr(), m.ptr.add(o + 32), 32) };
        m.u32(o).store(token, Release);
        m.u32(OFF_ACTIVE_READERS).store(active + 1, Release);
        m.lock(false);
        live().push(Live { path: path.to_string(), slot, token, pid });
        Ok(ShmRingReader {
            inner: Inner {
                map: Some(m),
                path: path.to_string(),
                cap,
                mask: cap - 1,
                ring_off,
                slot,
                token,
                pid,
                read_seq: start,
                gen,
                dropped: 0,
                torn: 0,
                gaps: 0,
                events: 0,
                windows: 0,
                resets_gen: 0,
                last_hb: now,
                scratch: Vec::with_capacity(max_batch.max(1024)),
                asm: Some(asm),
                last_handoff_us: 0.0,
                max_batch: max_batch.max(1024),
                spin: Duration::from_micros(spin_us),
                drained: 0,
            },
            grid,
            width: w,
            height: h,
        })
    }

    #[pyo3(signature = (timeout_ms=200.0))]
    fn read_window_fused<'py>(&mut self, py: Python<'py>, timeout_ms: f64) -> PyResult<Bound<'py, PyTuple>> {
        if self.inner.map.is_none() {
            return Err(PyValueError::new_err("the reader is closed"));
        }
        let timeout = Duration::from_secs_f64(timeout_ms.max(0.0) / 1000.0);
        let inner = &mut self.inner;
        let main = on_main_thread();
        let mut sig: Option<PyErr> = None;
        let (b, close_ns, d0, handoff) = py.detach(|| {
            let d0 = inner.dropped;
            let mut abort = || main && Python::attach(|py| py.check_signals()).map_err(|e| sig = Some(e)).is_err();
            let b = inner.next_window_or_abort(timeout, &mut abort);
            if b.is_some() {
                inner.windows += 1;
            }
            (b, mono_ns(), d0, inner.last_handoff_us)
        });
        if let Some(e) = sig {
            return Err(e);
        }
        let b = b.ok_or_else(|| PyRuntimeError::new_err("the read was interrupted"))?;
        let dropped = self.inner.dropped - d0;
        let base = built_to_py(py, b, self.grid)?;
        let mut items: Vec<Bound<'py, PyAny>> = base.iter().collect();
        items.push(close_ns.into_pyobject(py)?.into_any());
        items.push(handoff.into_pyobject(py)?.into_any());
        items.push(dropped.into_pyobject(py)?.into_any());
        PyTuple::new(py, items)
    }

    fn close(&mut self) {
        self.inner.unregister();
    }

    fn drain_to_latest(&mut self) -> PyResult<u64> {
        let i = &mut self.inner;
        let Some(m) = i.map.as_ref() else {
            return Err(PyValueError::new_err("the reader is closed"));
        };
        let w = m.u64(OFF_WRITE_SEQ).load(Acquire);
        let g = m.u64(OFF_GENERATION).load(Acquire);
        let skipped = w.wrapping_sub(i.read_seq);
        i.read_seq = w;
        i.gen = g;
        i.asm.as_mut().unwrap().reset();
        i.drained = i.drained.wrapping_add(skipped);
        i.heartbeat(mono_us(), 0, true);
        Ok(skipped)
    }

    #[getter]
    fn closed(&self) -> bool {
        self.inner.map.is_none()
    }

    #[getter]
    fn slot(&self) -> usize {
        self.inner.slot
    }

    #[getter]
    fn geometry(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = match self.inner.map.as_ref() {
            Some(m) => header_dict(py, m)?,
            None => PyDict::new(py),
        };
        let i = &self.inner;
        d.set_item("path", &i.path)?;
        d.set_item("slot", i.slot)?;
        d.set_item("read_seq", i.read_seq)?;
        d.set_item("dropped_events", i.dropped)?;
        d.set_item("torn_retries", i.torn)?;
        d.set_item("gap_flags", i.gaps)?;
        d.set_item("events_total", i.events)?;
        d.set_item("windows", i.windows)?;
        d.set_item("generation_changes", i.resets_gen)?;
        d.set_item("clock_resets", i.asm.as_ref().map_or(0, |a| a.resets))?;
        d.set_item("late_events", i.asm.as_ref().map_or(0, |a| a.late))?;
        d.set_item("drained_events", i.drained)?;
        d.set_item("closed", i.map.is_none())?;
        Ok(d)
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&mut self, _args: &Bound<'_, PyTuple>) -> bool {
        self.close();
        false
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ShmRingReader>()?;
    m.add_function(wrap_pyfunction!(shm_info, m)?)?;
    m.add_function(wrap_pyfunction!(shm_release_all, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_ring(cap: u64) -> (String, Map) {
        let path = std::env::temp_dir().join(format!("oe_shm_test_{}_{}.shm", std::process::id(), mono_ns()));
        let ring_off = HEADER_BYTES + 64 * 65536;
        let len = ring_off + cap as usize * 16;
        let f = std::fs::File::create(&path).unwrap();
        f.set_len(len as u64).unwrap();
        drop(f);
        let p = path.to_str().unwrap().to_string();
        let m = Map::open(&p, true).unwrap();
        unsafe {
            (m.ptr as *mut u32).write(MAGIC);
            (m.ptr.add(4) as *mut u32).write(VERSION);
        }
        m.u16(OFF_WIDTH).store(1280, Release);
        m.u16(OFF_HEIGHT).store(720, Release);
        m.u64(OFF_CAPACITY).store(cap, Release);
        m.u64(OFF_RING_OFFSET).store(ring_off as u64, Release);
        (p, m)
    }

    fn publish(m: &Map, evs: &[ShmEvent]) {
        let cap = m.u64(OFF_CAPACITY).load(Relaxed);
        let ro = m.u64(OFF_RING_OFFSET).load(Relaxed) as usize;
        let cur = m.u64(OFF_WRITE_SEQ).load(Relaxed);
        let new = cur + evs.len() as u64;
        m.u64(OFF_WRITE_START_SEQ).store(new, Release);
        fence(SeqCst);
        for (i, e) in evs.iter().enumerate() {
            let idx = ((cur + i as u64) & (cap - 1)) as usize;
            unsafe { (m.ptr.add(ro) as *mut ShmEvent).add(idx).write(*e) };
        }
        m.u64(OFF_LAST_WRITE_MONO_US).store(mono_us(), Relaxed);
        m.u64(OFF_WRITE_SEQ).store(new, Release);
    }

    fn evs(t0: i64, n: usize, dt: i64) -> Vec<ShmEvent> {
        (0..n).map(|i| ShmEvent { t_us: t0 + i as i64 * dt, x: (i % 1280) as u16, y: (i % 720) as u16, p: (i % 2) as u8, flags: 0, pad: 0 }).collect()
    }

    fn reader(p: &str) -> Inner {
        let m = Map::open(p, true).unwrap();
        let cap = m.u64(OFF_CAPACITY).load(Relaxed);
        m.u32(m.slot(0)).store(7, Release);
        m.u32(m.slot(0) + 4).store(std::process::id(), Relaxed);
        m.u32(OFF_ACTIVE_READERS).store(1, Release);
        Inner {
            cap,
            mask: cap - 1,
            ring_off: m.u64(OFF_RING_OFFSET).load(Relaxed) as usize,
            map: Some(m),
            path: p.into(),
            slot: 0,
            token: 7,
            pid: std::process::id(),
            read_seq: 0,
            gen: 0,
            dropped: 0,
            torn: 0,
            gaps: 0,
            events: 0,
            windows: 0,
            resets_gen: 0,
            last_hb: 0,
            scratch: Vec::new(),
            asm: Some(Assembler::new(1000, 1280, 720, 8, false).unwrap()),
            last_handoff_us: 0.0,
            max_batch: 1 << 16,
            spin: Duration::from_micros(10),
            drained: 0,
        }
    }

    #[test]
    fn windows_drops_and_unregister() {
        let (p, w) = make_ring(1024);
        let mut r = reader(&p);
        publish(&w, &evs(0, 500, 4));
        let b = r.next_window(Duration::from_millis(5));
        assert!(!b.partial);
        assert_eq!((b.t_start, b.t_end, b.events.len()), (0, 1000, 250));
        publish(&w, &evs(2000, 3000, 1));
        let b = r.next_window(Duration::from_millis(5));
        assert_eq!(r.dropped, 3000 - 1024);
        assert_eq!((b.t_start, b.events.len()), (1000, 250));
        let b = r.next_window(Duration::from_millis(5));
        assert_eq!((b.t_start, b.events.len()), (2000, 0));
        let b = r.next_window(Duration::from_millis(5));
        assert_eq!((b.t_start, b.events.len()), (3000, 24));
        assert!(b.events.iter().all(|e| e.t >= 3976));
        let b = r.next_window(Duration::from_millis(5));
        assert_eq!((b.t_start, b.events.len(), b.partial), (4000, 1000, true));
        drop(r);
        assert_eq!(w.u32(OFF_ACTIVE_READERS).load(Acquire), 0);
        assert_eq!(w.u32(w.slot(0)).load(Acquire), 0);
        std::fs::remove_file(&p).unwrap();
    }

    #[test]
    fn dark_camera_times_out_with_heartbeat_window() {
        let (p, _w) = make_ring(1024);
        let mut r = reader(&p);
        let t0 = Instant::now();
        let b = r.next_window(Duration::from_millis(20));
        assert!(t0.elapsed() >= Duration::from_millis(20));
        assert!(t0.elapsed() < Duration::from_millis(500));
        assert_eq!((b.events.len(), b.partial), (0, true));
        drop(r);
        std::fs::remove_file(&p).unwrap();
    }
}
