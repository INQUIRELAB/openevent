use std::collections::{HashMap, VecDeque};
use std::ffi::{c_int, c_void, CString};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::cuda::{self, driver, Ptr};
use crate::stream_sparse::{self, PersistentPool, PinSlotSync, ReadySeg, SegDesc, SegStorage, MAX_SEGS};
use crate::{Error, Fallback, NEAREST};

const STREAM_SRC: &str = include_str!("stream.cu");
const S_TPB: u32 = 128;
const S_WPB: usize = 1024;
const S_SCAN: u32 = 1024;
const MAX_SLOTS: usize = 6;
const PLAN_SLOTS: usize = 3;
const SP_BUFS: usize = stream_sparse::SP_BUFS;
const SEG_RING: usize = 16;
const SEG_STRIDE: usize = 8192;
const SMALL_HOST_BYTES: usize = 8192 + SEG_RING * SEG_STRIDE;
const STAGE_SLOTS: usize = 2;
const STAGE_CAP_BYTES: usize = 8 << 20;
const MAX_FP_WORKERS: usize = 16;
const FIXED_OVF_OFF: usize = 512 + MAX_FP_WORKERS * 256;
pub const OVF_CAP: usize = 524_288;
pub const CARRY_CAP: usize = 524_288;
pub const HEADROOM_DEF: usize = 6 << 20;
pub const HEADROOM_SMALL: usize = 2 << 20;

fn headroom_for(sh: u32, sw: u32) -> usize {
    if (sh as u64) * (sw as u64) <= 100_000 {
        HEADROOM_SMALL
    } else {
        HEADROOM_DEF
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Evt3State {
    pub first_th: i32,
    pub last_th: i32,
    pub wraps: i32,
    pub tl_any: i32,
    pub tl_after_th: i32,
    pub first_tl: i32,
    pub y_vbc: u32,
    pub g01: u32,
    pub ev0: u32,
    pub ev1: u32,
    pub flags: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ChunkStatus {
    t_end: i64,
    events: i64,
    tail_events: i64,
    w_ready: i64,
    b_keep: i32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WinRange {
    lo: i64,
    hi: i64,
    rcp: u64,
    b0: i32,
    b1: i32,
}

#[derive(Default)]
struct Buf {
    ptr: u64,
    cap: usize,
    owned: bool,
}

impl Buf {
    fn borrowed(ptr: u64, cap: usize) -> Self {
        if ptr != 0 && cap > 0 {
            Buf { ptr, cap, owned: false }
        } else {
            Buf::default()
        }
    }

    unsafe fn ensure(&mut self, need: usize, stream: Ptr) -> Result<u64, Error> {
        if self.cap >= need {
            return Ok(self.ptr);
        }
        let d = driver()?;
        if self.owned && self.ptr != 0 {
            d.check((d.sync)(stream), "cuStreamSynchronize")?;
            d.check((d.free)(self.ptr), "cuMemFree")?;
        }
        self.ptr = 0;
        self.cap = 0;
        self.owned = false;
        let cap = need.max(256).div_ceil(256) * 256;
        let mut p = 0u64;
        d.check((d.alloc)(&mut p, cap), "cuMemAlloc")?;
        self.ptr = p;
        self.cap = cap;
        self.owned = true;
        Ok(p)
    }

    unsafe fn free_now(&mut self) {
        if self.owned && self.ptr != 0 {
            if let Ok(d) = driver() {
                let _ = (d.free)(self.ptr);
            }
        }
        self.ptr = 0;
        self.cap = 0;
        self.owned = false;
    }
}

struct IoTask {
    file: Option<Arc<File>>,
    dst: usize,
    len: usize,
    off: u64,
    nt: usize,
    stripe: usize,
    gpu_dst: u64,
    copy_stream: usize,
    ctx: usize,
    gen: u64,
    done: usize,
    err: Option<String>,
    stop: bool,
}

struct IoPool {
    shared: Arc<(Mutex<IoTask>, Condvar, Condvar, Mutex<()>)>,
    workers: Vec<JoinHandle<()>>,
}

impl IoPool {
    fn new() -> Self {
        let task = IoTask {
            file: None,
            dst: 0,
            len: 0,
            off: 0,
            nt: 0,
            stripe: 0,
            gpu_dst: 0,
            copy_stream: 0,
            ctx: 0,
            gen: 0,
            done: 0,
            err: None,
            stop: false,
        };
        IoPool {
            shared: Arc::new((Mutex::new(task), Condvar::new(), Condvar::new(), Mutex::new(()))),
            workers: Vec::new(),
        }
    }

    fn ensure_workers(&mut self, want: usize) {
        let target = want.min(15);
        if self.workers.len() >= target {
            return;
        }
        let cur_gen = {
            let g = self.shared.0.lock().unwrap_or_else(|e| e.into_inner());
            g.gen
        };
        while self.workers.len() < target {
            let id = self.workers.len() + 1;
            let sh = Arc::clone(&self.shared);
            let h = thread::spawn(move || {
                let mut seen = cur_gen;
                let mut bound_ctx: usize = 0;
                loop {
                    let (f, dst_p, start, len, off, active_nt, gpu_dst, cs_u, ctx_u) = {
                        let (lk, cv_w, _, _) = &*sh;
                        let mut t = lk.lock().unwrap_or_else(|e| e.into_inner());
                        while t.gen == seen && !t.stop {
                            t = cv_w.wait(t).unwrap_or_else(|e| e.into_inner());
                        }
                        if t.stop {
                            return;
                        }
                        seen = t.gen;
                        if id >= t.nt {
                            continue;
                        }
                        let start = id * t.stripe;
                        let end = (start + t.stripe).min(t.len);
                        (
                            Arc::clone(t.file.as_ref().unwrap()),
                            t.dst + start,
                            start,
                            end.saturating_sub(start),
                            t.off + start as u64,
                            t.nt,
                            t.gpu_dst,
                            t.copy_stream,
                            t.ctx,
                        )
                    };
                    let res = if len > 0 {
                        let sl = unsafe { std::slice::from_raw_parts_mut(dst_p as *mut u8, len) };
                        let r = read_exact_at(&f, sl, off);
                        if r.is_ok() && gpu_dst != 0 && id + 1 < active_nt {
                            if let Ok(drv) = driver() {
                                unsafe {
                                    if bound_ctx != ctx_u {
                                        let _ = (drv.set_current)(ctx_u as Ptr);
                                        bound_ctx = ctx_u;
                                    }
                                    let _hg = sh.3.lock().unwrap_or_else(|e| e.into_inner());
                                    let _ = (drv.htod)(gpu_dst + start as u64, dst_p as *const c_void, len, cs_u as Ptr);
                                }
                            }
                        }
                        r
                    } else {
                        Ok(())
                    };
                    let (lk, _, cv_d, _) = &*sh;
                    let mut t = lk.lock().unwrap_or_else(|e| e.into_inner());
                    if let Err(e) = res {
                        if t.err.is_none() {
                            t.err = Some(e.to_string());
                        }
                    }
                    t.done += 1;
                    if t.done == active_nt - 1 {
                        cv_d.notify_one();
                    }
                }
            });
            self.workers.push(h);
        }
    }

    fn read_at_opt(
        &mut self,
        f: &Arc<File>,
        dst: &mut [u8],
        off: u64,
        threads: usize,
        gpu_dst: u64,
        copy_stream: usize,
        ctx: usize,
    ) -> std::io::Result<usize> {
        let n = dst.len();
        if threads <= 1 || n < (2 << 20) {
            read_exact_at(f, dst, off)?;
            return Ok(0);
        }
        let nt = threads.min(16).min(n / (1 << 20)).max(1);
        if nt <= 1 {
            read_exact_at(f, dst, off)?;
            return Ok(0);
        }
        let stripe = n.div_ceil(nt).div_ceil(4096) * 4096;
        let active_nt = n.div_ceil(stripe);
        if active_nt <= 1 {
            read_exact_at(f, dst, off)?;
            return Ok(0);
        }
        self.ensure_workers(active_nt - 1);
        let dst_addr = dst.as_mut_ptr() as usize;
        {
            let (lk, cv_w, _, _) = &*self.shared;
            let mut t = lk.lock().unwrap_or_else(|e| e.into_inner());
            t.file = Some(Arc::clone(f));
            t.dst = dst_addr;
            t.len = n;
            t.off = off;
            t.nt = active_nt;
            t.stripe = stripe;
            t.gpu_dst = gpu_dst;
            t.copy_stream = copy_stream;
            t.ctx = ctx;
            t.done = 0;
            t.err = None;
            t.gen = t.gen.wrapping_add(1);
            cv_w.notify_all();
        }
        let s0_end = stripe.min(n);
        let r0 = read_exact_at(f, &mut dst[..s0_end], off);
        if r0.is_ok() && gpu_dst != 0 {
            if let Ok(drv) = driver() {
                unsafe {
                    let _hg = self.shared.3.lock().unwrap_or_else(|e| e.into_inner());
                    let _ = (drv.htod)(gpu_dst, dst_addr as *const c_void, s0_end, copy_stream as Ptr);
                }
            }
        }
        let w_err = {
            let (lk, _, cv_d, _) = &*self.shared;
            let mut t = lk.lock().unwrap_or_else(|e| e.into_inner());
            while t.done < active_nt - 1 {
                t = cv_d.wait(t).unwrap_or_else(|e| e.into_inner());
            }
            t.file = None;
            t.err.take()
        };
        r0?;
        if let Some(es) = w_err {
            return Err(std::io::Error::new(std::io::ErrorKind::Other, es));
        }
        let uploaded = if gpu_dst != 0 { (active_nt - 1) * stripe } else { 0 };
        Ok(uploaded)
    }
}

impl Drop for IoPool {
    fn drop(&mut self) {
        {
            let (lk, cv_w, _, _) = &*self.shared;
            let mut t = lk.lock().unwrap_or_else(|e| e.into_inner());
            t.stop = true;
            t.gen = t.gen.wrapping_add(1);
            cv_w.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

struct CachedHost {
    copy_stream: Ptr,
    plan_stream: Ptr,
    ev_h2d: [Ptr; MAX_SLOTS],
    ev_comp: [Ptr; MAX_SLOTS],
    ev_scan: Ptr,
    ev_ends: Ptr,
    ev_plan_done: [Ptr; PLAN_SLOTS],
    ev_meta_free: [Ptr; PLAN_SLOTS],
    ev_seg_h2d: [Ptr; SEG_RING],
    small_host: *mut u8,
    ends_host: *mut u8,
    ends_cap: usize,
    host_pin: [*mut u8; MAX_SLOTS],
    host_cap: [usize; MAX_SLOTS],
    fp_host_pin: [*mut u8; MAX_FP_WORKERS * 2],
    fp_host_cap: [usize; MAX_FP_WORKERS * 2],
    fp_ev_h2d: [Ptr; MAX_FP_WORKERS * 2],
    sp_host_pin: [*mut u8; MAX_FP_WORKERS * SP_BUFS],
    sp_host_cap: [usize; MAX_FP_WORKERS * SP_BUFS],
    sp_ev_h2d: [Ptr; MAX_FP_WORKERS * SP_BUFS],
    stage_pin: [*mut u8; STAGE_SLOTS],
    stage_cap: [usize; STAGE_SLOTS],
    ev_stage_h2d: [Ptr; STAGE_SLOTS],
    io_pool: Arc<Mutex<IoPool>>,
    work_pool: PersistentPool,
}

unsafe impl Send for CachedHost {}

static HOST_POOL: Mutex<Option<HashMap<c_int, CachedHost>>> = Mutex::new(None);

unsafe fn take_host(
    dev: c_int,
    slots: usize,
    need_cap: usize,
    need_ends: usize,
    fp_bufs: usize,
    fp_cap: usize,
    sp_bufs: usize,
    sp_cap: usize,
) -> Result<CachedHost, Error> {
    let d = driver()?;
    let mut ch = {
        let mut g = HOST_POOL.lock().unwrap_or_else(|e| e.into_inner());
        g.get_or_insert_with(HashMap::new).remove(&dev)
    };
    if ch.is_none() {
        let mut copy_stream: Ptr = std::ptr::null_mut();
        let mut plan_stream: Ptr = std::ptr::null_mut();
        let mut ev_h2d = [std::ptr::null_mut(); MAX_SLOTS];
        let mut ev_comp = [std::ptr::null_mut(); MAX_SLOTS];
        let mut ev_scan: Ptr = std::ptr::null_mut();
        let mut ev_ends: Ptr = std::ptr::null_mut();
        let mut ev_plan_done = [std::ptr::null_mut(); PLAN_SLOTS];
        let mut ev_meta_free = [std::ptr::null_mut(); PLAN_SLOTS];
        let mut fp_ev_h2d = [std::ptr::null_mut(); MAX_FP_WORKERS * 2];
        let mut sp_ev_h2d = [std::ptr::null_mut(); MAX_FP_WORKERS * SP_BUFS];
        let mut ev_seg_h2d = [std::ptr::null_mut(); SEG_RING];
        for i in 0..SEG_RING {
            d.check((d.event_create)(&mut ev_seg_h2d[i], 2), "cuEventCreate")?;
        }
        d.check((d.stream_create)(&mut copy_stream, 1), "cuStreamCreate")?;
        d.check((d.stream_create)(&mut plan_stream, 1), "cuStreamCreate")?;
        for i in 0..MAX_SLOTS {
            d.check((d.event_create)(&mut ev_h2d[i], 2), "cuEventCreate")?;
            d.check((d.event_create)(&mut ev_comp[i], 2), "cuEventCreate")?;
        }
        d.check((d.event_create)(&mut ev_scan, 2), "cuEventCreate")?;
        d.check((d.event_create)(&mut ev_ends, 2), "cuEventCreate")?;
        for i in 0..PLAN_SLOTS {
            d.check((d.event_create)(&mut ev_plan_done[i], 2), "cuEventCreate")?;
            d.check((d.event_create)(&mut ev_meta_free[i], 2), "cuEventCreate")?;
        }
        for i in 0..(MAX_FP_WORKERS * 2) {
            d.check((d.event_create)(&mut fp_ev_h2d[i], 3), "cuEventCreate")?;
        }
        for i in 0..(MAX_FP_WORKERS * SP_BUFS) {
            d.check((d.event_create)(&mut sp_ev_h2d[i], 3), "cuEventCreate")?;
        }
        let mut ev_stage_h2d = [std::ptr::null_mut(); STAGE_SLOTS];
        for i in 0..STAGE_SLOTS {
            d.check((d.event_create)(&mut ev_stage_h2d[i], 2), "cuEventCreate")?;
        }
        let mut sh: Ptr = std::ptr::null_mut();
        d.check((d.alloc_host)(&mut sh, SMALL_HOST_BYTES), "cuMemAllocHost")?;
        ch = Some(CachedHost {
            copy_stream,
            plan_stream,
            ev_h2d,
            ev_comp,
            ev_scan,
            ev_ends,
            ev_plan_done,
            ev_meta_free,
            ev_seg_h2d,
            small_host: sh as *mut u8,
            ends_host: std::ptr::null_mut(),
            ends_cap: 0,
            host_pin: [std::ptr::null_mut(); MAX_SLOTS],
            host_cap: [0; MAX_SLOTS],
            fp_host_pin: [std::ptr::null_mut(); MAX_FP_WORKERS * 2],
            fp_host_cap: [0; MAX_FP_WORKERS * 2],
            fp_ev_h2d,
            sp_host_pin: [std::ptr::null_mut(); MAX_FP_WORKERS * SP_BUFS],
            sp_host_cap: [0; MAX_FP_WORKERS * SP_BUFS],
            sp_ev_h2d,
            stage_pin: [std::ptr::null_mut(); STAGE_SLOTS],
            stage_cap: [0; STAGE_SLOTS],
            ev_stage_h2d,
            io_pool: Arc::new(Mutex::new(IoPool::new())),
            work_pool: PersistentPool::new(),
        });
    }
    let mut h = ch.unwrap();
    for i in 0..slots {
        if h.host_cap[i] < need_cap {
            if !h.host_pin[i].is_null() {
                let _ = (d.free_host)(h.host_pin[i] as Ptr);
                h.host_pin[i] = std::ptr::null_mut();
                h.host_cap[i] = 0;
            }
            let alloc_sz = need_cap.max(4096).div_ceil(4096) * 4096;
            let mut hp: Ptr = std::ptr::null_mut();
            d.check((d.alloc_host)(&mut hp, alloc_sz), "cuMemAllocHost")?;
            h.host_pin[i] = hp as *mut u8;
            h.host_cap[i] = alloc_sz;
        }
    }
    for i in 0..fp_bufs {
        if h.fp_host_cap[i] < fp_cap {
            if !h.fp_host_pin[i].is_null() {
                let _ = (d.free_host)(h.fp_host_pin[i] as Ptr);
                h.fp_host_pin[i] = std::ptr::null_mut();
                h.fp_host_cap[i] = 0;
            }
            let alloc_sz = fp_cap.max(4096).div_ceil(4096) * 4096;
            let mut hp: Ptr = std::ptr::null_mut();
            d.check((d.alloc_host)(&mut hp, alloc_sz), "cuMemAllocHost")?;
            h.fp_host_pin[i] = hp as *mut u8;
            h.fp_host_cap[i] = alloc_sz;
        }
    }
    for i in 0..sp_bufs {
        if h.sp_host_cap[i] < sp_cap {
            if !h.sp_host_pin[i].is_null() {
                let _ = (d.free_host)(h.sp_host_pin[i] as Ptr);
                h.sp_host_pin[i] = std::ptr::null_mut();
                h.sp_host_cap[i] = 0;
            }
            let alloc_sz = sp_cap.max(4096).div_ceil(4096) * 4096;
            let mut hp: Ptr = std::ptr::null_mut();
            if (d.host_alloc)(&mut hp, alloc_sz, 4) != 0 {
                d.check((d.alloc_host)(&mut hp, alloc_sz), "cuMemAllocHost")?;
            }
            h.sp_host_pin[i] = hp as *mut u8;
            h.sp_host_cap[i] = alloc_sz;
        }
    }
    if need_ends > h.ends_cap {
        if !h.ends_host.is_null() {
            let _ = (d.free_host)(h.ends_host as Ptr);
            h.ends_host = std::ptr::null_mut();
            h.ends_cap = 0;
        }
        let alloc_sz = need_ends.max(4096).div_ceil(4096) * 4096;
        let mut eh: Ptr = std::ptr::null_mut();
        d.check((d.alloc_host)(&mut eh, alloc_sz), "cuMemAllocHost")?;
        h.ends_host = eh as *mut u8;
        h.ends_cap = alloc_sz;
    }
    Ok(h)
}

unsafe fn put_host(dev: c_int, h: CachedHost) {
    let prev = {
        let mut g = HOST_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let map = g.get_or_insert_with(HashMap::new);
        if map.contains_key(&dev) {
            Some(h)
        } else {
            map.insert(dev, h);
            None
        }
    };
    if let Some(old) = prev {
        if let Ok(d) = driver() {
            for hp in old.host_pin {
                if !hp.is_null() { let _ = (d.free_host)(hp as Ptr); }
            }
            for hp in old.fp_host_pin {
                if !hp.is_null() { let _ = (d.free_host)(hp as Ptr); }
            }
            for hp in old.sp_host_pin {
                if !hp.is_null() { let _ = (d.free_host)(hp as Ptr); }
            }
            for hp in old.stage_pin {
                if !hp.is_null() { let _ = (d.free_host)(hp as Ptr); }
            }
            if !old.ends_host.is_null() { let _ = (d.free_host)(old.ends_host as Ptr); }
            if !old.small_host.is_null() { let _ = (d.free_host)(old.small_host as Ptr); }
            for i in 0..MAX_SLOTS {
                if !old.ev_h2d[i].is_null() { let _ = (d.event_destroy)(old.ev_h2d[i]); }
                if !old.ev_comp[i].is_null() { let _ = (d.event_destroy)(old.ev_comp[i]); }
            }
            for i in 0..PLAN_SLOTS {
                if !old.ev_plan_done[i].is_null() { let _ = (d.event_destroy)(old.ev_plan_done[i]); }
                if !old.ev_meta_free[i].is_null() { let _ = (d.event_destroy)(old.ev_meta_free[i]); }
            }
            for i in 0..(MAX_FP_WORKERS * 2) {
                if !old.fp_ev_h2d[i].is_null() { let _ = (d.event_destroy)(old.fp_ev_h2d[i]); }
            }
            for i in 0..(MAX_FP_WORKERS * SP_BUFS) {
                if !old.sp_ev_h2d[i].is_null() { let _ = (d.event_destroy)(old.sp_ev_h2d[i]); }
            }
            for i in 0..SEG_RING {
                if !old.ev_seg_h2d[i].is_null() { let _ = (d.event_destroy)(old.ev_seg_h2d[i]); }
            }
            for i in 0..STAGE_SLOTS {
                if !old.ev_stage_h2d[i].is_null() { let _ = (d.event_destroy)(old.ev_stage_h2d[i]); }
            }
            if !old.ev_scan.is_null() { let _ = (d.event_destroy)(old.ev_scan); }
            if !old.ev_ends.is_null() { let _ = (d.event_destroy)(old.ev_ends); }
            if !old.copy_stream.is_null() { let _ = (d.stream_destroy)(old.copy_stream); }
            if !old.plan_stream.is_null() { let _ = (d.stream_destroy)(old.plan_stream); }
        }
    }
}

struct StreamKernels {
    summ: Ptr,
    scan: Ptr,
    scan_p1: Ptr,
    scan_p2: Ptr,
    scan_p3: Ptr,
    scan_fin: Ptr,
    last_t: Ptr,
    bounds: Ptr,
    decode: Ptr,
    fix_carry: Ptr,
    clamp: Ptr,
    m_summ: Ptr,
    m_scan: Ptr,
    m_bounds: Ptr,
    m_decode: Ptr,
}

#[derive(Clone)]
pub struct FileSpec {
    pub path: String,
    pub data_offset: u64,
    pub data_bytes: u64,
    pub ends: Vec<i64>,
}

pub struct StreamConfig {
    pub sensor_height: u32,
    pub sensor_width: u32,
    pub height: u32,
    pub width: u32,
    pub downsample: u32,
    pub bins: u32,
    pub cutoff: u32,
    pub closed: bool,
    pub window_us: i64,
    pub io_threads: usize,
    pub ext_raw_base: u64,
    pub ext_raw_stride: usize,
    pub ext_raw_slots: usize,
    pub ext_work: u64,
    pub ext_work_cap: usize,
    pub max_batch: u64,
}

struct Prefetched {
    worker_id: usize,
    file_idx: usize,
    chunk_idx: usize,
    slot: usize,
    n_bytes: usize,
    is_eof: bool,
    first_hv: i32,
    no_time_high: bool,
    io_err: Option<String>,
}

pub enum Step {
    Batch { file_idx: usize, first_win: u64, count: u64 },
    Fallback { file_idx: usize, reason: &'static str },
    Done,
}

pub enum SuperItem {
    Batch { file_idx: usize, first_win: u64, out_off: u64, count: u64 },
    Fallback { file_idx: usize, reason: &'static str },
}

struct PreparedSuper {
    slot: usize,
    ps: usize,
    raw_ptr: u64,
    segs_dev: u64,
    summ_p: u64,
    bpre_p: u64,
    ts_p: u64,
    te_p: u64,
    wr_p: u64,
    n_segs: i32,
    total_nb: i32,
    total_wins: i32,
    items: Vec<SuperItem>,
    fallback: Option<(usize, &'static str)>,
}

fn arg<T>(v: &T) -> Ptr {
    v as *const T as Ptr
}

fn align256(n: usize) -> usize {
    n.max(256).div_ceil(256) * 256
}

fn read_exact_at(f: &File, buf: &mut [u8], off: u64) -> std::io::Result<()> {
    stream_sparse::read_at_l2(f, buf, off)
}

fn find_first_th(buf: &[u8]) -> Option<(usize, i32)> {
    let nw = buf.len() / 2;
    for i in 0..nw {
        let w = u16::from_le_bytes([buf[2 * i], buf[2 * i + 1]]);
        if (w >> 12) == 8 {
            return Some((i, (w & 0x0FFF) as i32));
        }
    }
    None
}

fn safe_cut_bytes(buf: &[u8], is_eof: bool) -> usize {
    let mut nb = buf.len() & !1usize;
    if is_eof || nb <= 32 {
        return nb;
    }
    nb &= !15usize;
    while nb > 32 {
        let w1 = u16::from_le_bytes([buf[nb - 2], buf[nb - 1]]);
        let w2 = u16::from_le_bytes([buf[nb - 4], buf[nb - 3]]);
        if (w1 >> 12) != 4 && (w2 >> 12) != 4 {
            break;
        }
        nb -= 16;
    }
    nb
}

struct WorkerState {
    carry_dev: [u64; 2],
    carry_slot: usize,
    tail_buf: Buf,
    tail_bytes: usize,
    tail_ev: i64,
    w_next: i64,
    shift: i64,
}

struct ActiveChunk {
    file_idx: usize,
    slot: usize,
    ps: usize,
    waited_plan: bool,
    raw_ptr: u64,
    total_bytes: usize,
    nw: i64,
    nb: i32,
    shift: i64,
    w_chunk0: i64,
    w_cursor: i64,
    w_ready: i64,
    b_keep: i32,
    tail_events: i64,
    is_eof: bool,
    ends_ptr: u64,
    summ_p: u64,
    bpre_p: u64,
    ts_p: u64,
    te_p: u64,
}

pub struct StreamGpu {
    dev: c_int,
    ctx: Ptr,
    k: StreamKernels,
    cfg: StreamConfig,
    files: Vec<FileSpec>,
    file_ends_off: Vec<usize>,
    total_ends: usize,
    ends_waited: bool,
    single_shot: bool,
    file_par: bool,
    sparse_mode: bool,
    used_work_pool: bool,
    headroom_bytes: usize,
    raw_slot_bytes: usize,
    sm_count: i32,
    host: Option<CachedHost>,
    raw_buf: [Buf; MAX_SLOTS],
    spill_buf: Buf,
    meta_buf: [Buf; PLAN_SLOTS],
    wr: [Buf; PLAN_SLOTS],
    ends_dev: Buf,
    fixed_buf: Buf,
    ovf_cnt: u64,
    ovf_list: u64,
    carry_list: u64,
    status_dev: [u64; 2],
    wstate: Vec<WorkerState>,
    plan_slot: usize,
    plan_slots: usize,
    meta_used: [bool; PLAN_SLOTS],
    slot_free: Arc<(Mutex<([bool; MAX_SLOTS], usize)>, Condvar)>,
    stop: Arc<AtomicBool>,
    skip_file: Arc<Vec<AtomicBool>>,
    rx: Option<Receiver<Prefetched>>,
    sparse_rx: Option<Receiver<ReadySeg>>,
    peek_seg: Option<ReadySeg>,
    pending_super: VecDeque<PreparedSuper>,
    pin_syncs: Vec<Arc<PinSlotSync>>,
    err_flags_dev: u64,
    ev_total_dev: u64,
    super_done: bool,
    raw_used: [bool; MAX_SLOTS],
    seg_ring_pos: usize,
    seg_ring_used: [bool; SEG_RING],
    stage_pos: usize,
    stage_used: [bool; STAGE_SLOTS],
    prefetch_ths: Vec<JoinHandle<()>>,
    held_slot: Option<usize>,
    prev_tail_ptr: u64,
    prev_tail_bytes: usize,
    prev_tail_ev: i64,
    active: Option<ActiveChunk>,
    single_done: bool,
    finished_cleanly: bool,
    last_stream: Ptr,
    pub total_events: u64,
    pub native_files: u64,
}

unsafe impl Send for StreamGpu {}

impl StreamGpu {
    pub fn new(device: i32, nvrtc: &[PathBuf], cfg: StreamConfig, files: Vec<FileSpec>) -> Result<Self, Error> {
        let d = driver()?;
        let chunk_env = std::env::var("EVS_GPU_CHUNK_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(24);
        let chunk_def = (chunk_env.clamp(1, 128) << 20).max(65536);
        let max_bytes = files.iter().map(|f| f.data_bytes as usize).max().unwrap_or(0);
        let sparse_mode = stream_sparse::is_sparse_schedule(&files, cfg.window_us, cfg.closed, chunk_def);
        let single_shot = !sparse_mode && files.len() == 1 && max_bytes <= chunk_def;
        let fp_env = std::env::var("EVS_GPU_FILEPAR").ok().map(|v| v != "0").unwrap_or(true);
        let file_par = !sparse_mode && fp_env && !single_shot && files.len() >= 2 && cfg.io_threads >= 2;
        let n_workers = if sparse_mode {
            cfg.io_threads.clamp(1, MAX_FP_WORKERS).min(files.len().max(1) * 2)
        } else if file_par {
            cfg.io_threads.min(files.len()).min(MAX_FP_WORKERS)
        } else {
            1
        };
        let small_sensor = (cfg.sensor_height as u64) * (cfg.sensor_width as u64) <= 100_000;
        let slots = if sparse_mode {
            4
        } else if single_shot {
            1
        } else if file_par {
            if small_sensor && chunk_def <= (16 << 20) { 6 } else { 4 }
        } else {
            3
        };
        let chunk_bytes = if sparse_mode {
            chunk_def.clamp(8 << 20, 24 << 20)
        } else if single_shot {
            align256(max_bytes)
        } else {
            chunk_def.min(max_bytes.max(65536).div_ceil(4096) * 4096)
        };
        let headroom_bytes = if single_shot || sparse_mode { 0 } else { headroom_for(cfg.sensor_height, cfg.sensor_width) };
        let mut file_ends_off = Vec::with_capacity(files.len());
        let mut total_ends = 0usize;
        for f in &files {
            file_ends_off.push(total_ends * 8);
            total_ends += f.ends.len();
        }
        let total_ends_bytes = total_ends * 8;

        unsafe {
            let mut dev: c_int = 0;
            d.check((d.device_get)(&mut dev, device), "cuDeviceGet")?;
            let (mut major, mut minor, mut sm_count) = (0, 0, 1);
            d.check((d.attribute)(&mut major, 75, dev), "compute capability")?;
            d.check((d.attribute)(&mut minor, 76, dev), "compute capability")?;
            let _ = (d.attribute)(&mut sm_count, 16, dev);
            let mut ctx: Ptr = std::ptr::null_mut();
            d.check((d.retain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            d.check((d.set_current)(ctx), "cuCtxSetCurrent")?;
            let module = cuda::cached_module(dev, (major, minor), nvrtc, STREAM_SRC, "")?;
            let f = |name: &str| -> Result<Ptr, Error> {
                let c = CString::new(name).unwrap();
                let mut p: Ptr = std::ptr::null_mut();
                d.check((d.function)(&mut p, module, c.as_ptr()), name)?;
                Ok(p)
            };
            let k = StreamKernels {
                summ: f("k_s_summ")?,
                scan: f("k_s_scan")?,
                scan_p1: f("k_s_scan_p1")?,
                scan_p2: f("k_s_scan_p2")?,
                scan_p3: f("k_s_scan_p3")?,
                scan_fin: f("k_s_scan_fin")?,
                last_t: f("k_s_last_t")?,
                bounds: f("k_s_bounds")?,
                decode: f("k_s_decode")?,
                fix_carry: f("k_s_fix_carry")?,
                clamp: f("k_s_clamp")?,
                m_summ: f("k_m_summ")?,
                m_scan: f("k_m_scan")?,
                m_bounds: f("k_m_bounds")?,
                m_decode: f("k_m_decode")?,
            };
            let need_host_slots = if file_par || sparse_mode { 0 } else { slots };
            let fp_bufs = if file_par { n_workers * 2 } else { 0 };
            let fp_cap = if file_par { chunk_bytes } else { 0 };
            let sp_bufs = if sparse_mode { n_workers * SP_BUFS } else { 0 };
            let sp_cap = if sparse_mode { chunk_bytes.clamp(12 << 20, 16 << 20) } else { 0 };
            let mut ch = take_host(dev, need_host_slots, chunk_bytes, total_ends_bytes, fp_bufs, fp_cap, sp_bufs, sp_cap)?;

            let raw_need = headroom_bytes + chunk_bytes;
            let raw_buf = if cfg.ext_raw_base != 0 && cfg.ext_raw_stride >= raw_need && cfg.ext_raw_slots >= slots {
                std::array::from_fn(|i| {
                    if i < slots {
                        Buf::borrowed(cfg.ext_raw_base + (i as u64) * (cfg.ext_raw_stride as u64), cfg.ext_raw_stride)
                    } else {
                        Buf::default()
                    }
                })
            } else {
                let mut rb: [Buf; MAX_SLOTS] = std::array::from_fn(|_| Buf::default());
                for i in 0..slots {
                    rb[i].ensure(raw_need, std::ptr::null_mut())?;
                }
                rb
            };

            let fixed_sz = align256(FIXED_OVF_OFF + OVF_CAP * 4 + CARRY_CAP * 4);
            let max_nb = ((raw_need / 2) + S_WPB - 1) / S_WPB + 1;
            let segs_sz = align256(MAX_SEGS * std::mem::size_of::<SegDesc>());
            let tiles_sz = align256(256 * std::mem::size_of::<Evt3State>());
            let meta_each = segs_sz + align256((max_nb + MAX_SEGS) * std::mem::size_of::<Evt3State>())
                + align256((max_nb + MAX_SEGS + 1) * std::mem::size_of::<Evt3State>())
                + 2 * align256((max_nb + MAX_SEGS) * 8)
                + tiles_sz;
            let max_ends = files.iter().map(|f| f.ends.len()).max().unwrap_or(0);
            let wr_each = align256(max_ends.max(1024) * std::mem::size_of::<WinRange>());
            let ends_need = align256(total_ends.max(16) * 8);
            let p_slots = if sparse_mode { PLAN_SLOTS } else if single_shot { 1 } else { 2 };
            let tail_each = if file_par { align256(headroom_bytes) } else { 0 };
            let fp_tails_sz = if file_par { n_workers * tail_each } else { 0 };
            let work_need = fixed_sz + p_slots * meta_each + p_slots * wr_each + ends_need + fp_tails_sz;

            let (fixed_buf, meta_buf, wr, mut ends_dev, mut tail_bufs) = if cfg.ext_work != 0 && cfg.ext_work_cap >= work_need {
                let b0 = cfg.ext_work;
                let m0 = b0 + fixed_sz as u64;
                let w0 = m0 + (p_slots * meta_each) as u64;
                let e0 = w0 + (p_slots * wr_each) as u64;
                let t0 = e0 + ends_need as u64;
                let mut tbs = Vec::with_capacity(n_workers);
                for wi in 0..n_workers {
                    if file_par {
                        tbs.push(Buf::borrowed(t0 + (wi * tail_each) as u64, tail_each));
                    } else {
                        tbs.push(Buf::default());
                    }
                }
                (
                    Buf::borrowed(b0, fixed_sz),
                    std::array::from_fn(|k| if k < p_slots { Buf::borrowed(m0 + (k * meta_each) as u64, meta_each) } else { Buf::default() }),
                    std::array::from_fn(|k| if k < p_slots { Buf::borrowed(w0 + (k * wr_each) as u64, wr_each) } else { Buf::default() }),
                    Buf::borrowed(e0, ends_need),
                    tbs,
                )
            } else {
                let mut fb = Buf::default();
                fb.ensure(fixed_sz, std::ptr::null_mut())?;
                let mut tbs = Vec::with_capacity(n_workers);
                for _ in 0..n_workers {
                    let mut tb = Buf::default();
                    if file_par {
                        tb.ensure(tail_each, std::ptr::null_mut())?;
                    }
                    tbs.push(tb);
                }
                (fb, std::array::from_fn(|_| Buf::default()), std::array::from_fn(|_| Buf::default()), Buf::default(), tbs)
            };

            if total_ends_bytes > 0 {
                let ep = ends_dev.ensure(total_ends_bytes, ch.copy_stream)?;
                let mut dst_off = 0usize;
                for spec in &files {
                    let nb = spec.ends.len() * 8;
                    if nb > 0 {
                        std::ptr::copy_nonoverlapping(spec.ends.as_ptr() as *const u8, ch.ends_host.add(dst_off), nb);
                        dst_off += nb;
                    }
                }
                d.check((d.htod)(ep, ch.ends_host as *const c_void, total_ends_bytes, ch.copy_stream), "cuMemcpyHtoDAsync")?;
                d.check((d.event_record)(ch.ev_ends, ch.copy_stream), "cuEventRecord")?;
            }

            let ovf_cnt = fixed_buf.ptr;
            let err_flags_dev = fixed_buf.ptr + 128;
            let ev_total_dev = fixed_buf.ptr + 136;
            if sparse_mode {
                d.check((d.memset)(err_flags_dev, 0, 16, ch.plan_stream), "cuMemsetD8Async")?;
            }
            let status_dev = [fixed_buf.ptr + 256, fixed_buf.ptr + 384];
            let ovf_list = fixed_buf.ptr + FIXED_OVF_OFF as u64;
            let carry_list = ovf_list + (OVF_CAP * 4) as u64;
            let mut wstate = Vec::with_capacity(n_workers);
            for wi in 0..n_workers {
                let cbase = fixed_buf.ptr + 512 + (wi as u64) * 256;
                wstate.push(WorkerState {
                    carry_dev: [cbase, cbase + 128],
                    carry_slot: 0,
                    tail_buf: tail_bufs.remove(0),
                    tail_bytes: 0,
                    tail_ev: 0,
                    w_next: 0,
                    shift: 0,
                });
            }

            let mut init_free = [false; MAX_SLOTS];
            for i in 0..slots {
                init_free[i] = true;
            }
            let slot_free = Arc::new((Mutex::new((init_free, 0usize)), Condvar::new()));
            let stop = Arc::new(AtomicBool::new(false));
            let skip_file = Arc::new((0..files.len()).map(|_| AtomicBool::new(false)).collect::<Vec<_>>());
            let mut rx = None;
            let mut sparse_rx = None;
            let mut pin_syncs: Vec<Arc<PinSlotSync>> = Vec::new();
            let mut used_work_pool = false;
            let mut prefetch_ths = Vec::new();

            if sparse_mode && !files.is_empty() {
                let (tx, r) = mpsc::channel::<ReadySeg>();
                let tasks = Arc::new(Mutex::new(stream_sparse::build_sparse_tasks(&files, cfg.window_us, cfg.sensor_height, n_workers)));
                let files_arc = Arc::new(files.clone());
                let stop_th = Arc::clone(&stop);
                let max_b = (cfg.max_batch as usize).max(1);
                let seg_target = chunk_bytes.saturating_sub(1 << 20).min(sp_cap.saturating_sub(512 << 10)).max(4 << 20);
                let seg_cap = (chunk_bytes - 262144).min(sp_cap.saturating_sub(262144)).max(seg_target);
                let mut w_ptrs: Vec<[usize; SP_BUFS]> = Vec::with_capacity(n_workers);
                let mut w_syncs: Vec<[Arc<PinSlotSync>; SP_BUFS]> = Vec::with_capacity(n_workers);
                for wi in 0..n_workers {
                    let mut arr_p = [0usize; SP_BUFS];
                    let arr_s: [Arc<PinSlotSync>; SP_BUFS] = std::array::from_fn(|k| {
                        let idx = wi * SP_BUFS + k;
                        let s = Arc::new(PinSlotSync { free: Mutex::new(true), cv: Condvar::new(), ev_h2d: ch.sp_ev_h2d[idx] as usize });
                        let _ = (d.event_record)(ch.sp_ev_h2d[idx], ch.copy_stream);
                        pin_syncs.push(Arc::clone(&s));
                        arr_p[k] = ch.sp_host_pin[idx] as usize;
                        s
                    });
                    w_ptrs.push(arr_p);
                    w_syncs.push(arr_s);
                }
                let w_ptrs = Arc::new(w_ptrs);
                let w_syncs = Arc::new(w_syncs);
                let w_us = cfg.window_us;
                let sh = cfg.sensor_height;
                let job = Arc::new(move |wid: usize, scratch: &mut [u8]| {
                    let syncs: [Arc<PinSlotSync>; SP_BUFS] = std::array::from_fn(|k| Arc::clone(&w_syncs[wid][k]));
                    stream_sparse::run_sparse_worker(
                        wid, &tasks, &files_arc, w_us, sh, max_b, seg_target, seg_cap,
                        w_ptrs[wid], syncs, sp_cap, &tx, &stop_th, scratch,
                    );
                });
                ch.work_pool.launch(n_workers, ctx as usize, job);
                used_work_pool = true;
                sparse_rx = Some(r);
            } else if file_par && !files.is_empty() {
                struct BuddyState {
                    file: Option<Arc<File>>,
                    dst: usize,
                    len: usize,
                    off: u64,
                    gen: u64,
                    done: u64,
                    err: Option<String>,
                    stop: bool,
                }
                struct Buddy {
                    sh: Arc<(Mutex<BuddyState>, Condvar, Condvar)>,
                    th: Option<JoinHandle<()>>,
                }
                impl Buddy {
                    fn new() -> Self {
                        let st = BuddyState { file: None, dst: 0, len: 0, off: 0, gen: 0, done: 0, err: None, stop: false };
                        let sh = Arc::new((Mutex::new(st), Condvar::new(), Condvar::new()));
                        let sh2 = Arc::clone(&sh);
                        let th = thread::spawn(move || {
                            let mut seen = 0u64;
                            loop {
                                let (f, dst_p, len, off, g) = {
                                    let (lk, cv_w, _) = &*sh2;
                                    let mut s = lk.lock().unwrap_or_else(|e| e.into_inner());
                                    while s.gen == seen && !s.stop {
                                        s = cv_w.wait(s).unwrap_or_else(|e| e.into_inner());
                                    }
                                    if s.stop {
                                        return;
                                    }
                                    seen = s.gen;
                                    (s.file.clone().unwrap(), s.dst, s.len, s.off, seen)
                                };
                                let slice = unsafe { std::slice::from_raw_parts_mut(dst_p as *mut u8, len) };
                                let res = read_exact_at(&f, slice, off);
                                let (lk, _, cv_d) = &*sh2;
                                let mut s = lk.lock().unwrap_or_else(|e| e.into_inner());
                                if let Err(e) = res {
                                    s.err = Some(e.to_string());
                                }
                                s.file = None;
                                s.done = g;
                                cv_d.notify_one();
                            }
                        });
                        Buddy { sh, th: Some(th) }
                    }
                    fn read_split(&self, f: &Arc<File>, dst: &mut [u8], off: u64) -> Result<(), String> {
                        let want = dst.len();
                        let mid = (want / 2) & !4095usize;
                        if mid == 0 || want - mid == 0 {
                            return read_exact_at(f, dst, off).map_err(|e| e.to_string());
                        }
                        let my_gen = {
                            let (lk, cv_w, _) = &*self.sh;
                            let mut s = lk.lock().unwrap_or_else(|e| e.into_inner());
                            s.file = Some(Arc::clone(f));
                            s.dst = unsafe { dst.as_mut_ptr().add(mid) as usize };
                            s.len = want - mid;
                            s.off = off + mid as u64;
                            s.err = None;
                            s.gen = s.gen.wrapping_add(1);
                            let g = s.gen;
                            cv_w.notify_one();
                            g
                        };
                        let r0 = read_exact_at(f, &mut dst[..mid], off);
                        let r1 = {
                            let (lk, _, cv_d) = &*self.sh;
                            let mut s = lk.lock().unwrap_or_else(|e| e.into_inner());
                            while s.done != my_gen {
                                s = cv_d.wait(s).unwrap_or_else(|e| e.into_inner());
                            }
                            s.err.take()
                        };
                        if let Err(e) = r0 {
                            return Err(e.to_string());
                        }
                        if let Some(e) = r1 {
                            return Err(e);
                        }
                        Ok(())
                    }
                }
                impl Drop for Buddy {
                    fn drop(&mut self) {
                        {
                            let (lk, cv_w, _) = &*self.sh;
                            let mut s = lk.lock().unwrap_or_else(|e| e.into_inner());
                            s.stop = true;
                            s.gen = s.gen.wrapping_add(1);
                            cv_w.notify_one();
                        }
                        if let Some(th) = self.th.take() {
                            let _ = th.join();
                        }
                    }
                }
                let (tx, r) = mpsc::sync_channel::<Prefetched>(slots + n_workers + 4);
                let job_files: Arc<Vec<(String, u64, u64)>> = Arc::new(
                    files.iter().map(|f| (f.path.clone(), f.data_offset, f.data_bytes)).collect(),
                );
                let mut order: Vec<usize> = (0..files.len()).collect();
                order.sort_by(|&a, &b| files[b].data_bytes.cmp(&files[a].data_bytes).then(a.cmp(&b)));
                let order = Arc::new(order);
                let extra_buddies = cfg.io_threads.saturating_sub(n_workers).min(n_workers);
                let next_file = Arc::new(AtomicUsize::new(0));
                let copy_mu = Arc::new(Mutex::new([false; MAX_SLOTS]));
                let ctx_u = ctx as usize;
                let cs_u = ch.copy_stream as usize;
                let ev_h_u: [usize; MAX_SLOTS] = std::array::from_fn(|i| ch.ev_h2d[i] as usize);
                let ev_c_u: [usize; MAX_SLOTS] = std::array::from_fn(|i| ch.ev_comp[i] as usize);
                let rb_u: [u64; MAX_SLOTS] = std::array::from_fn(|i| raw_buf[i].ptr);
                let cb = chunk_bytes;
                let hb = headroom_bytes;
                for wid in 0..n_workers {
                    let tx_w = tx.clone();
                    let sf = Arc::clone(&slot_free);
                    let stop_th = Arc::clone(&stop);
                    let skip_th = Arc::clone(&skip_file);
                    let jf = Arc::clone(&job_files);
                    let ord = Arc::clone(&order);
                    let nf = Arc::clone(&next_file);
                    let cmu = Arc::clone(&copy_mu);
                    let fp_hp = [ch.fp_host_pin[wid * 2] as usize, ch.fp_host_pin[wid * 2 + 1] as usize];
                    let fp_ev = [ch.fp_ev_h2d[wid * 2] as usize, ch.fp_ev_h2d[wid * 2 + 1] as usize];
                    let use_buddy = wid < extra_buddies;
                    let h = thread::spawn(move || {
                        let Ok(drv) = driver() else { return };
                        let _ = (drv.set_current)(ctx_u as Ptr);
                        let buddy = if use_buddy { Some(Buddy::new()) } else { None };
                        let mut parity = 0usize;
                        let mut p_used = [false; 2];
                        loop {
                            if stop_th.load(Ordering::Acquire) {
                                return;
                            }
                            let oi = nf.fetch_add(1, Ordering::AcqRel);
                            if oi >= ord.len() {
                                return;
                            }
                            let fi = ord[oi];
                            let (ref path, data_offset, data_bytes) = jf[fi];
                            let f = match File::open(path) {
                                Ok(f) => Arc::new(f),
                                Err(e) => {
                                    let _ = tx_w.send(Prefetched {
                                        worker_id: wid, file_idx: fi, chunk_idx: 0, slot: usize::MAX, n_bytes: 0,
                                        is_eof: true, first_hv: 0, no_time_high: false, io_err: Some(e.to_string()),
                                    });
                                    return;
                                }
                            };
                            let total = data_bytes as usize;
                            if total < 2 {
                                if tx_w.send(Prefetched {
                                    worker_id: wid, file_idx: fi, chunk_idx: 0, slot: usize::MAX, n_bytes: 0,
                                    is_eof: true, first_hv: 0, no_time_high: true, io_err: None,
                                }).is_err() {
                                    return;
                                }
                                continue;
                            }
                            let mut pos = 0usize;
                            let mut chunk_idx = 0usize;
                            let mut found_th = false;
                            let mut first_hv = 0i32;
                            while pos < total {
                                if stop_th.load(Ordering::Acquire) {
                                    return;
                                }
                                if skip_th[fi].load(Ordering::Acquire) {
                                    break;
                                }
                                if p_used[parity] {
                                    let _ = (drv.event_sync)(fp_ev[parity] as Ptr);
                                }
                                let dst = std::slice::from_raw_parts_mut(fp_hp[parity] as *mut u8, cb);
                                let mut cur_n = 0usize;
                                let mut src_off = 0usize;
                                let mut is_eof = false;
                                let mut err_s = None;
                                while pos < total {
                                    let want = (total - pos).min(cb);
                                    let rres = if let Some(ref bd) = buddy {
                                        if want >= (2 << 20) {
                                            bd.read_split(&f, &mut dst[..want], data_offset + pos as u64)
                                        } else {
                                            read_exact_at(&f, &mut dst[..want], data_offset + pos as u64).map_err(|e| e.to_string())
                                        }
                                    } else {
                                        read_exact_at(&f, &mut dst[..want], data_offset + pos as u64).map_err(|e| e.to_string())
                                    };
                                    if let Err(e) = rres {
                                        err_s = Some(e);
                                        break;
                                    }
                                    let eof_now = pos + want >= total;
                                    let mut cut = safe_cut_bytes(&dst[..want], eof_now);
                                    if cut == 0 {
                                        cut = want & !1usize;
                                    }
                                    if !found_th {
                                        if let Some((f0, hv)) = find_first_th(&dst[..cut]) {
                                            found_th = true;
                                            first_hv = hv;
                                            src_off = f0 * 2;
                                            cur_n = cut - src_off;
                                            pos += cut;
                                            is_eof = pos >= total;
                                            break;
                                        } else {
                                            pos += cut;
                                            if pos >= total {
                                                is_eof = true;
                                                cur_n = 0;
                                                break;
                                            }
                                            continue;
                                        }
                                    } else {
                                        src_off = 0;
                                        cur_n = cut;
                                        pos += cut;
                                        is_eof = pos >= total;
                                        break;
                                    }
                                }
                                if let Some(es) = err_s {
                                    let _ = tx_w.send(Prefetched {
                                        worker_id: wid, file_idx: fi, chunk_idx, slot: usize::MAX, n_bytes: 0,
                                        is_eof: true, first_hv: 0, no_time_high: false, io_err: Some(es),
                                    });
                                    return;
                                }
                                if !found_th {
                                    if tx_w.send(Prefetched {
                                        worker_id: wid, file_idx: fi, chunk_idx: 0, slot: usize::MAX, n_bytes: 0,
                                        is_eof: true, first_hv: 0, no_time_high: true, io_err: None,
                                    }).is_err() {
                                        return;
                                    }
                                    break;
                                }
                                let my_slot = {
                                    let (lk, cv) = &*sf;
                                    let mut g = lk.lock().unwrap_or_else(|e| e.into_inner());
                                    let mut picked = usize::MAX;
                                    loop {
                                        if stop_th.load(Ordering::Acquire) {
                                            return;
                                        }
                                        let rr = g.1;
                                        for k in 0..slots {
                                            let s = (rr + k) % slots;
                                            if g.0[s] {
                                                g.0[s] = false;
                                                g.1 = (s + 1) % slots;
                                                picked = s;
                                                break;
                                            }
                                        }
                                        if picked != usize::MAX {
                                            break;
                                        }
                                        g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
                                    }
                                    picked
                                };
                                if stop_th.load(Ordering::Acquire) {
                                    return;
                                }
                                {
                                    let mut used = cmu.lock().unwrap_or_else(|e| e.into_inner());
                                    if used[my_slot] {
                                        let _ = (drv.stream_wait_event)(cs_u as Ptr, ev_c_u[my_slot] as Ptr, 0);
                                    }
                                    let _ = (drv.htod)(
                                        rb_u[my_slot] + hb as u64,
                                        (fp_hp[parity] + src_off) as *const c_void,
                                        cur_n,
                                        cs_u as Ptr,
                                    );
                                    let _ = (drv.event_record)(ev_h_u[my_slot] as Ptr, cs_u as Ptr);
                                    let _ = (drv.event_record)(fp_ev[parity] as Ptr, cs_u as Ptr);
                                    used[my_slot] = true;
                                }
                                p_used[parity] = true;
                                parity ^= 1;
                                if tx_w.send(Prefetched {
                                    worker_id: wid, file_idx: fi, chunk_idx, slot: my_slot, n_bytes: cur_n,
                                    is_eof, first_hv, no_time_high: false, io_err: None,
                                }).is_err() {
                                    return;
                                }
                                chunk_idx += 1;
                            }
                        }
                    });
                    prefetch_ths.push(h);
                }
                drop(tx);
                rx = Some(r);
            } else if !single_shot && !files.is_empty() {
                let (tx, r) = mpsc::sync_channel::<Prefetched>(slots);
                let sf = Arc::clone(&slot_free);
                let stop_th = Arc::clone(&stop);
                let io_pool = Arc::clone(&ch.io_pool);
                let job_files: Vec<(String, u64, u64)> = files.iter().map(|f| (f.path.clone(), f.data_offset, f.data_bytes)).collect();
                let ctx_u = ctx as usize;
                let cs_u = ch.copy_stream as usize;
                let ev_h_u: [usize; MAX_SLOTS] = std::array::from_fn(|i| ch.ev_h2d[i] as usize);
                let ev_c_u: [usize; MAX_SLOTS] = std::array::from_fn(|i| ch.ev_comp[i] as usize);
                let hp_u: [usize; MAX_SLOTS] = std::array::from_fn(|i| ch.host_pin[i] as usize);
                let rb_u: [u64; MAX_SLOTS] = std::array::from_fn(|i| raw_buf[i].ptr);
                let cb = chunk_bytes;
                let hb = headroom_bytes;
                let io_th = cfg.io_threads;
                let handle = thread::spawn(move || {
                    let Ok(drv) = driver() else { return };
                    let _ = (drv.set_current)(ctx_u as Ptr);
                    let mut slot = 0usize;
                    let mut used = [false; MAX_SLOTS];
                    for (fi, (path, data_offset, data_bytes)) in job_files.into_iter().enumerate() {
                        let f = match File::open(&path) {
                            Ok(f) => Arc::new(f),
                            Err(e) => {
                                let _ = tx.send(Prefetched {
                                    worker_id: 0, file_idx: fi, chunk_idx: 0, slot: usize::MAX, n_bytes: 0, is_eof: true,
                                    first_hv: 0, no_time_high: false, io_err: Some(e.to_string()),
                                });
                                return;
                            }
                        };
                        let total = data_bytes as usize;
                        let mut pos = 0usize;
                        let mut chunk_idx = 0usize;
                        let mut found_th = false;
                        let mut first_hv = 0i32;
                        if total < 2 {
                            let _ = tx.send(Prefetched {
                                worker_id: 0, file_idx: fi, chunk_idx: 0, slot: usize::MAX, n_bytes: 0, is_eof: true,
                                first_hv: 0, no_time_high: true, io_err: None,
                            });
                            continue;
                        }
                        while pos < total {
                            let my_slot = slot;
                            {
                                let (lk, cv) = &*sf;
                                let mut g = lk.lock().unwrap_or_else(|e| e.into_inner());
                                while !g.0[my_slot] && !stop_th.load(Ordering::Acquire) {
                                    g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
                                }
                                if stop_th.load(Ordering::Acquire) {
                                    return;
                                }
                                g.0[my_slot] = false;
                            }
                            if stop_th.load(Ordering::Acquire) {
                                return;
                            }
                            if used[my_slot] {
                                let _ = (drv.stream_wait_event)(cs_u as Ptr, ev_c_u[my_slot] as Ptr, 0);
                            }
                            let dst = std::slice::from_raw_parts_mut(hp_u[my_slot] as *mut u8, cb);
                            let mut cur_n = 0usize;
                            let mut src_off = 0usize;
                            let mut pre_up = 0usize;
                            let mut is_eof = false;
                            let mut err_s = None;
                            while pos < total {
                                let want = (total - pos).min(cb);
                                let gpu_pipe = if found_th { rb_u[my_slot] + hb as u64 } else { 0u64 };
                                let rr = {
                                    let mut pool = io_pool.lock().unwrap_or_else(|e| e.into_inner());
                                    pool.read_at_opt(&f, &mut dst[..want], data_offset + pos as u64, io_th, gpu_pipe, cs_u, ctx_u)
                                };
                                let up = match rr {
                                    Ok(u) => u,
                                    Err(e) => {
                                        err_s = Some(e.to_string());
                                        break;
                                    }
                                };
                                let eof_now = pos + want >= total;
                                let mut cut = safe_cut_bytes(&dst[..want], eof_now);
                                if cut == 0 {
                                    cut = want & !1usize;
                                }
                                if !found_th {
                                    if let Some((f0, hv)) = find_first_th(&dst[..cut]) {
                                        found_th = true;
                                        first_hv = hv;
                                        src_off = f0 * 2;
                                        cur_n = cut - src_off;
                                        pre_up = 0;
                                        pos += cut;
                                        is_eof = pos >= total;
                                        break;
                                    } else {
                                        pos += cut;
                                        if pos >= total {
                                            is_eof = true;
                                            cur_n = 0;
                                            break;
                                        }
                                        continue;
                                    }
                                } else {
                                    src_off = 0;
                                    cur_n = cut;
                                    pre_up = up.min(cut);
                                    pos += cut;
                                    is_eof = pos >= total;
                                    break;
                                }
                            }
                            if let Some(es) = err_s {
                                let _ = tx.send(Prefetched {
                                    worker_id: 0, file_idx: fi, chunk_idx, slot: usize::MAX, n_bytes: 0, is_eof: true,
                                    first_hv: 0, no_time_high: false, io_err: Some(es),
                                });
                                return;
                            }
                            if !found_th {
                                {
                                    let (lk, cv) = &*sf;
                                    let mut g = lk.lock().unwrap_or_else(|e| e.into_inner());
                                    g.0[my_slot] = true;
                                    cv.notify_all();
                                }
                                let _ = tx.send(Prefetched {
                                    worker_id: 0, file_idx: fi, chunk_idx: 0, slot: usize::MAX, n_bytes: 0, is_eof: true,
                                    first_hv: 0, no_time_high: true, io_err: None,
                                });
                                break;
                            }
                            if pre_up < cur_n {
                                let rem = cur_n - pre_up;
                                let src_p = (hp_u[my_slot] + src_off + pre_up) as *const c_void;
                                let _ = (drv.htod)(rb_u[my_slot] + (hb + pre_up) as u64, src_p, rem, cs_u as Ptr);
                            }
                            let _ = (drv.event_record)(ev_h_u[my_slot] as Ptr, cs_u as Ptr);
                            used[my_slot] = true;
                            slot = (slot + 1) % slots;
                            if tx.send(Prefetched {
                                worker_id: 0, file_idx: fi, chunk_idx, slot: my_slot, n_bytes: cur_n, is_eof,
                                first_hv, no_time_high: false, io_err: None,
                            }).is_err() {
                                return;
                            }
                            chunk_idx += 1;
                        }
                    }
                });
                rx = Some(r);
                prefetch_ths.push(handle);
            }

            Ok(StreamGpu {
                dev,
                ctx,
                k,
                cfg,
                files,
                file_ends_off,
                total_ends,
                ends_waited: false,
                single_shot,
                file_par,
                sparse_mode,
                used_work_pool,
                headroom_bytes,
                raw_slot_bytes: raw_need,
                sm_count: sm_count.max(1),
                host: Some(ch),
                raw_buf,
                spill_buf: Buf::default(),
                meta_buf,
                wr,
                ends_dev,
                fixed_buf,
                ovf_cnt,
                ovf_list,
                carry_list,
                status_dev,
                wstate,
                plan_slot: 0,
                plan_slots: p_slots,
                meta_used: [false; PLAN_SLOTS],
                slot_free,
                stop,
                skip_file,
                rx,
                sparse_rx,
                peek_seg: None,
                pending_super: VecDeque::with_capacity(4),
                pin_syncs,
                err_flags_dev,
                ev_total_dev,
                super_done: false,
                raw_used: [false; MAX_SLOTS],
                seg_ring_pos: 0,
                seg_ring_used: [false; SEG_RING],
                stage_pos: 0,
                stage_used: [false; STAGE_SLOTS],
                prefetch_ths,
                held_slot: None,
                prev_tail_ptr: 0,
                prev_tail_bytes: 0,
                prev_tail_ev: 0,
                active: None,
                single_done: false,
                finished_cleanly: false,
                last_stream: std::ptr::null_mut(),
                total_events: 0,
                native_files: 0,
            })
        }
    }

    unsafe fn release_slot(&self, slot: usize, stream: Ptr) -> Result<(), Error> {
        if slot >= MAX_SLOTS {
            return Ok(());
        }
        let d = driver()?;
        let ev = self.host.as_ref().unwrap().ev_comp[slot];
        d.check((d.event_record)(ev, stream), "cuEventRecord")?;
        let (lk, cv) = &*self.slot_free;
        let mut g = lk.lock().unwrap_or_else(|e| e.into_inner());
        g.0[slot] = true;
        cv.notify_all();
        Ok(())
    }

    unsafe fn launch(&self, f: Ptr, gx: u32, block: u32, stream: Ptr, args: &[Ptr]) -> Result<(), Error> {
        if gx == 0 {
            return Ok(());
        }
        let d = driver()?;
        let mut a = args.to_vec();
        d.check((d.launch)(f, gx, 1, 1, block, 1, 1, 0, stream, a.as_mut_ptr(), std::ptr::null_mut()), "cuLaunchKernel")
    }

    unsafe fn prepare_chunk(&mut self, main_stream: Ptr) -> Result<Option<Result<(), (usize, &'static str)>>, Error> {
        let d = driver()?;
        let p = if self.single_shot {
            if self.single_done || self.files.is_empty() {
                return Ok(None);
            }
            self.single_done = true;
            let fi = 0usize;
            let spec = &self.files[fi];
            let total = spec.data_bytes as usize;
            if total < 2 {
                return Ok(Some(Err((fi, Fallback::NoTimeHigh.as_str()))));
            }
            let ch = self.host.as_ref().unwrap();
            let hp0 = ch.host_pin[0];
            let dst = std::slice::from_raw_parts_mut(hp0, total);
            if self.cfg.io_threads <= 1 || total < (2 << 20) {
                let mut f = File::open(&spec.path).map_err(|e| Error(e.to_string()))?;
                f.seek(SeekFrom::Start(spec.data_offset)).map_err(|e| Error(e.to_string()))?;
                f.read_exact(dst).map_err(|e| Error(e.to_string()))?;
            } else {
                let f = Arc::new(File::open(&spec.path).map_err(|e| Error(e.to_string()))?);
                let mut pool = ch.io_pool.lock().unwrap_or_else(|e| e.into_inner());
                pool.read_at_opt(&f, dst, spec.data_offset, self.cfg.io_threads, 0, 0, 0).map_err(|e| Error(e.to_string()))?;
            }
            let Some((f0, hv)) = find_first_th(dst) else {
                return Ok(Some(Err((fi, Fallback::NoTimeHigh.as_str()))));
            };
            let drop_b = f0 * 2;
            let rem = (total - drop_b) & !1usize;
            d.check((d.htod)(self.raw_buf[0].ptr, hp0.add(drop_b) as *const c_void, rem, main_stream), "cuMemcpyHtoDAsync")?;
            Prefetched {
                worker_id: 0,
                file_idx: fi,
                chunk_idx: 0,
                slot: 0,
                n_bytes: rem,
                is_eof: true,
                first_hv: hv,
                no_time_high: false,
                io_err: None,
            }
        } else {
            let Some(rx) = self.rx.as_ref() else {
                return Ok(None);
            };
            match rx.recv() {
                Ok(p) => p,
                Err(_) => return Ok(None),
            }
        };

        if let Some(es) = p.io_err {
            return Err(Error(es));
        }
        if p.no_time_high {
            if !self.file_par {
                if let Some(hs) = self.held_slot.take() {
                    self.release_slot(hs, main_stream)?;
                }
            }
            return Ok(Some(Err((p.file_idx, Fallback::NoTimeHigh.as_str()))));
        }

        let ps = if self.single_shot { 0 } else { self.plan_slot };
        let pstream = if self.single_shot { main_stream } else { self.host.as_ref().unwrap().plan_stream };

        if self.file_par && self.skip_file[p.file_idx].load(Ordering::Acquire) {
            let ch = self.host.as_ref().unwrap();
            d.check((d.stream_wait_event)(pstream, ch.ev_h2d[p.slot], 0), "cuStreamWaitEvent")?;
            self.release_slot(p.slot, pstream)?;
            return Ok(Some(Ok(())));
        }

        if !self.ends_waited && self.total_ends > 0 {
            let ev_ends = self.host.as_ref().unwrap().ev_ends;
            d.check((d.stream_wait_event)(pstream, ev_ends, 0), "cuStreamWaitEvent")?;
            self.ends_waited = true;
        }
        if !self.single_shot {
            let ch = self.host.as_ref().unwrap();
            d.check((d.stream_wait_event)(pstream, ch.ev_h2d[p.slot], 0), "cuStreamWaitEvent")?;
            if self.meta_used[ps] {
                d.check((d.stream_wait_event)(pstream, ch.ev_meta_free[ps], 0), "cuStreamWaitEvent")?;
            }
        }

        let wid = p.worker_id;
        let mut release_after_scan: Option<usize> = None;
        let (raw_ptr, total_bytes) = if p.chunk_idx == 0 {
            if !self.file_par {
                if let Some(hs) = self.held_slot.take() {
                    release_after_scan = Some(hs);
                }
                self.prev_tail_bytes = 0;
                self.prev_tail_ev = 0;
            }
            let ws = &mut self.wstate[wid];
            ws.w_next = 0;
            ws.tail_bytes = 0;
            ws.tail_ev = 0;
            ws.carry_slot = 0;
            let prev = (p.first_hv - 1).max(0);
            ws.shift = (prev as i64) << 12;
            let ch_s = self.host.as_ref().unwrap().small_host as *mut Evt3State;
            *ch_s = Evt3State {
                first_th: prev,
                last_th: prev,
                wraps: 0,
                tl_any: -1,
                tl_after_th: -1,
                first_tl: -1,
                y_vbc: 0,
                g01: 0,
                ev0: 0,
                ev1: 0,
                flags: 1 | 4,
                pad: 0,
            };
            d.check(
                (d.htod)(ws.carry_dev[0], ch_s as *const c_void, std::mem::size_of::<Evt3State>(), pstream),
                "cuMemcpyHtoDAsync",
            )?;
            (self.raw_buf[p.slot].ptr + self.headroom_bytes as u64, p.n_bytes)
        } else if self.file_par {
            let tb = self.wstate[wid].tail_bytes;
            let tptr = self.wstate[wid].tail_buf.ptr;
            if tb == 0 {
                (self.raw_buf[p.slot].ptr + self.headroom_bytes as u64, p.n_bytes)
            } else if tb <= self.headroom_bytes {
                let dst = self.raw_buf[p.slot].ptr + (self.headroom_bytes - tb) as u64;
                d.check((d.dtod)(dst, tptr, tb, pstream), "cuMemcpyDtoDAsync")?;
                (dst, tb + p.n_bytes)
            } else {
                d.check((d.sync)(main_stream), "cuStreamSynchronize")?;
                let tot = tb + p.n_bytes;
                let sp = self.spill_buf.ensure(tot, pstream)?;
                d.check((d.dtod)(sp, tptr, tb, pstream), "cuMemcpyDtoDAsync")?;
                d.check((d.dtod)(sp + tb as u64, self.raw_buf[p.slot].ptr + self.headroom_bytes as u64, p.n_bytes, pstream), "cuMemcpyDtoDAsync")?;
                (sp, tot)
            }
        } else {
            let res = if self.prev_tail_bytes == 0 {
                (self.raw_buf[p.slot].ptr + self.headroom_bytes as u64, p.n_bytes)
            } else if self.prev_tail_bytes <= self.headroom_bytes {
                let dst = self.raw_buf[p.slot].ptr + (self.headroom_bytes - self.prev_tail_bytes) as u64;
                d.check((d.dtod)(dst, self.prev_tail_ptr, self.prev_tail_bytes, pstream), "cuMemcpyDtoDAsync")?;
                (dst, self.prev_tail_bytes + p.n_bytes)
            } else {
                d.check((d.sync)(main_stream), "cuStreamSynchronize")?;
                let tot = self.prev_tail_bytes + p.n_bytes;
                let sp = self.spill_buf.ensure(tot, pstream)?;
                d.check((d.dtod)(sp, self.prev_tail_ptr, self.prev_tail_bytes, pstream), "cuMemcpyDtoDAsync")?;
                d.check((d.dtod)(sp + self.prev_tail_bytes as u64, self.raw_buf[p.slot].ptr + self.headroom_bytes as u64, p.n_bytes, pstream), "cuMemcpyDtoDAsync")?;
                (sp, tot)
            };
            if let Some(hs) = self.held_slot.take() {
                release_after_scan = Some(hs);
            }
            res
        };

        let nw = (total_bytes / 2) as i64;
        let nb = ((nw + S_WPB as i64 - 1) / S_WPB as i64) as i32;
        if nb <= 0 {
            if let Some(hs) = release_after_scan {
                self.release_slot(hs, pstream)?;
            }
            if !self.single_shot {
                self.release_slot(p.slot, pstream)?;
            }
            return Ok(Some(Ok(())));
        }
        let nb_u = nb as usize;
        let s_sz = align256(nb_u * std::mem::size_of::<Evt3State>());
        let bp_sz = align256((nb_u + 1) * std::mem::size_of::<Evt3State>());
        let t_sz = align256(nb_u * 8);
        let tiles_sz = align256(256 * std::mem::size_of::<Evt3State>());
        let meta_base = self.meta_buf[ps].ensure(s_sz + bp_sz + 2 * t_sz + tiles_sz, pstream)?;
        let summ_p = meta_base;
        let bpre_p = meta_base + s_sz as u64;
        let ts_p = bpre_p + bp_sz as u64;
        let te_p = ts_p + t_sz as u64;
        let tile_tot_p = te_p + t_sz as u64;
        let tile_pre_p = tile_tot_p + (128 * std::mem::size_of::<Evt3State>()) as u64;

        let f_abs = (self.cfg.downsample & 0xFF) as i32;
        let wf = self.cfg.width as i32 * f_abs;
        let hf = self.cfg.height as i32 * f_abs;
        let sh = self.cfg.sensor_height as i32;
        let sw = self.cfg.sensor_width as i32;

        self.launch(
            self.k.summ,
            nb as u32,
            S_TPB,
            pstream,
            &[arg(&raw_ptr), arg(&nw), arg(&sh), arg(&wf), arg(&hf), arg(&summ_p)],
        )?;

        let ends = &self.files[p.file_idx].ends;
        let ends_ptr = if ends.is_empty() { 0u64 } else { self.ends_dev.ptr + self.file_ends_off[p.file_idx] as u64 };
        let n_ends = ends.len() as i64;
        let ws_cs = self.wstate[wid].carry_slot;
        let cin_p = self.wstate[wid].carry_dev[ws_cs];
        let cout_p = self.wstate[wid].carry_dev[ws_cs ^ 1];
        let closed_i = self.cfg.closed as i32;
        let is_eof_i = p.is_eof as i32;
        let l_us = self.cfg.window_us;
        let w_next = self.wstate[wid].w_next;
        let prev_tev = if self.file_par { self.wstate[wid].tail_ev } else { self.prev_tail_ev };
        let shift = self.wstate[wid].shift;
        let st_dev = self.status_dev[ps];

        let nt = ((nb as usize) + (S_SCAN as usize) - 1) / (S_SCAN as usize);
        if nt > 1 && nt <= 128 {
            let nt_i = nt as i32;
            self.launch(
                self.k.scan_p1,
                nt as u32,
                S_SCAN,
                pstream,
                &[arg(&summ_p), arg(&bpre_p), arg(&tile_tot_p), arg(&nb)],
            )?;
            self.launch(
                self.k.scan_p2,
                1,
                128,
                pstream,
                &[arg(&tile_tot_p), arg(&tile_pre_p), arg(&nt_i), arg(&cin_p), arg(&bpre_p), arg(&nb)],
            )?;
            self.launch(
                self.k.scan_p3,
                nt as u32,
                S_SCAN,
                pstream,
                &[arg(&summ_p), arg(&bpre_p), arg(&tile_pre_p), arg(&ts_p), arg(&te_p), arg(&nb), arg(&shift)],
            )?;
            self.launch(
                self.k.scan_fin,
                1,
                1,
                pstream,
                &[
                    arg(&bpre_p), arg(&te_p), arg(&nb), arg(&cout_p), arg(&shift),
                    arg(&ends_ptr), arg(&n_ends), arg(&w_next), arg(&l_us), arg(&closed_i),
                    arg(&is_eof_i), arg(&prev_tev), arg(&st_dev),
                ],
            )?;
        } else {
            self.launch(
                self.k.scan,
                1,
                S_SCAN,
                pstream,
                &[
                    arg(&summ_p), arg(&bpre_p), arg(&ts_p), arg(&te_p), arg(&nb),
                    arg(&cin_p), arg(&cout_p), arg(&shift), arg(&ends_ptr), arg(&n_ends),
                    arg(&w_next), arg(&l_us), arg(&closed_i), arg(&is_eof_i), arg(&prev_tev),
                    arg(&st_dev),
                ],
            )?;
        }

        if p.is_eof && ends.is_empty() {
            self.launch(
                self.k.last_t,
                1,
                S_TPB,
                pstream,
                &[
                    arg(&raw_ptr), arg(&nw), arg(&summ_p), arg(&bpre_p), arg(&nb),
                    arg(&shift), arg(&sh), arg(&sw), arg(&l_us), arg(&w_next),
                    arg(&st_dev),
                ],
            )?;
        }

        let sh_p = self.host.as_ref().unwrap().small_host.add(256 + ps * 128) as *mut ChunkStatus;
        let ev_scan = self.host.as_ref().unwrap().ev_scan;
        d.check((d.dtoh)(sh_p as Ptr, st_dev, std::mem::size_of::<ChunkStatus>(), pstream), "cuMemcpyDtoHAsync")?;
        d.check((d.event_record)(ev_scan, pstream), "cuEventRecord")?;
        d.check((d.event_sync)(ev_scan), "cuEventSynchronize")?;
        let st = *sh_p;

        if let Some(hs) = release_after_scan {
            self.release_slot(hs, main_stream)?;
        }

        if (st.flags & 8) != 0 {
            if self.file_par { self.skip_file[p.file_idx].store(true, Ordering::Release); }
            if !self.single_shot { self.release_slot(p.slot, pstream)?; }
            return Ok(Some(Err((p.file_idx, Fallback::TimeHighOrder.as_str()))));
        }
        if (st.flags & 64) != 0 {
            if self.file_par { self.skip_file[p.file_idx].store(true, Ordering::Release); }
            if !self.single_shot { self.release_slot(p.slot, pstream)?; }
            return Ok(Some(Err((p.file_idx, Fallback::OutsideGeometry.as_str()))));
        }
        if (st.flags & 32) != 0 {
            if self.file_par { self.skip_file[p.file_idx].store(true, Ordering::Release); }
            if !self.single_shot { self.release_slot(p.slot, pstream)?; }
            return Ok(Some(Err((p.file_idx, Fallback::Unsorted.as_str()))));
        }

        self.total_events += st.events.max(0) as u64;
        if p.is_eof {
            self.native_files += 1;
        }

        let n_win = (st.w_ready - w_next).max(0) as i32;
        if n_win > 0 {
            let wr_p = self.wr[ps].ensure(n_win as usize * std::mem::size_of::<WinRange>(), pstream)?;
            self.launch(
                self.k.bounds,
                n_win as u32,
                S_TPB,
                pstream,
                &[
                    arg(&raw_ptr), arg(&nw), arg(&summ_p), arg(&bpre_p), arg(&ts_p), arg(&te_p),
                    arg(&nb), arg(&shift), arg(&ends_ptr), arg(&w_next), arg(&n_win),
                    arg(&l_us), arg(&closed_i), arg(&sh), arg(&sw), arg(&wr_p),
                ],
            )?;
        }

        if self.file_par {
            if !p.is_eof {
                let keep_off = (st.b_keep as usize) * S_WPB * 2;
                if keep_off < total_bytes {
                    let new_tb = total_bytes - keep_off;
                    let tdst = self.wstate[wid].tail_buf.ensure(new_tb, pstream)?;
                    d.check((d.dtod)(tdst, raw_ptr + keep_off as u64, new_tb, pstream), "cuMemcpyDtoDAsync")?;
                    self.wstate[wid].tail_bytes = new_tb;
                } else {
                    self.wstate[wid].tail_bytes = 0;
                }
                self.wstate[wid].tail_ev = st.tail_events;
            } else {
                self.wstate[wid].tail_bytes = 0;
                self.wstate[wid].tail_ev = 0;
            }
            self.wstate[wid].w_next = st.w_ready;
            self.wstate[wid].carry_slot ^= 1;
        }

        if !self.single_shot {
            let ev_pd = self.host.as_ref().unwrap().ev_plan_done[ps];
            d.check((d.event_record)(ev_pd, pstream), "cuEventRecord")?;
            self.plan_slot ^= 1;
            self.meta_used[ps] = true;
        }

        self.active = Some(ActiveChunk {
            file_idx: p.file_idx,
            slot: p.slot,
            ps,
            waited_plan: self.single_shot,
            raw_ptr,
            total_bytes,
            nw,
            nb,
            shift,
            w_chunk0: w_next,
            w_cursor: w_next,
            w_ready: st.w_ready,
            b_keep: st.b_keep,
            tail_events: st.tail_events,
            is_eof: p.is_eof,
            ends_ptr,
            summ_p,
            bpre_p,
            ts_p,
            te_p,
        });
        Ok(Some(Ok(())))
    }

    pub unsafe fn next_step(&mut self, max_batch: u64, stream: u64) -> Result<Step, Error> {
        let d = driver()?;
        d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
        let main_stream = stream as Ptr;
        self.last_stream = main_stream;
        loop {
            if let Some(ac) = self.active.as_ref() {
                if ac.w_cursor < ac.w_ready {
                    let count = ((ac.w_ready - ac.w_cursor) as u64).min(max_batch);
                    return Ok(Step::Batch { file_idx: ac.file_idx, first_win: ac.w_cursor as u64, count });
                }
                let done = self.active.take().unwrap();
                let rel_stream = if done.waited_plan || self.single_shot {
                    main_stream
                } else {
                    self.host.as_ref().unwrap().plan_stream
                };
                if !self.single_shot {
                    let ev_mf = self.host.as_ref().unwrap().ev_meta_free[done.ps];
                    d.check((d.event_record)(ev_mf, rel_stream), "cuEventRecord")?;
                }
                if self.file_par {
                    self.release_slot(done.slot, rel_stream)?;
                } else {
                    self.wstate[0].w_next = done.w_ready;
                    self.wstate[0].carry_slot ^= 1;
                    if done.is_eof {
                        self.prev_tail_bytes = 0;
                        self.prev_tail_ev = 0;
                        if !self.single_shot {
                            self.release_slot(done.slot, rel_stream)?;
                        }
                    } else {
                        let keep_off = (done.b_keep as usize) * S_WPB * 2;
                        if keep_off < done.total_bytes {
                            self.prev_tail_ptr = done.raw_ptr + keep_off as u64;
                            self.prev_tail_bytes = done.total_bytes - keep_off;
                        } else {
                            self.prev_tail_ptr = 0;
                            self.prev_tail_bytes = 0;
                        }
                        self.prev_tail_ev = done.tail_events;
                        self.held_slot = Some(done.slot);
                    }
                }
            }
            match self.prepare_chunk(main_stream)? {
                None => {
                    self.finished_cleanly = true;
                    return Ok(Step::Done);
                }
                Some(Ok(())) => continue,
                Some(Err((file_idx, reason))) => return Ok(Step::Fallback { file_idx, reason }),
            }
        }
    }

    pub unsafe fn fill_current(&mut self, out_ptr: u64, count: u64, stream: u64) -> Result<(), Error> {
        let Some(ac) = self.active.as_mut() else {
            return Err(Error("fill_current without active chunk".into()));
        };
        if out_ptr % 4 != 0 {
            return Err(Error("output pointer not 4-byte aligned".into()));
        }
        let d = driver()?;
        d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
        let main_stream = stream as Ptr;
        let ho = self.cfg.height as i32;
        let wo = self.cfg.width as i32;
        let bins = self.cfg.bins as i32;
        let cutoff = self.cfg.cutoff;
        let closed_i = self.cfg.closed as i32;
        let total_bytes = count as i64 * 2 * bins as i64 * ho as i64 * wo as i64;
        d.check((d.memset)(out_ptr, 0, total_bytes as usize, main_stream), "cuMemsetD8Async")?;
        if self.cfg.closed {
            d.check((d.memset)(self.ovf_cnt, 0, 8, main_stream), "cuMemsetD8Async")?;
        }
        if !ac.waited_plan {
            let ev_pd = self.host.as_ref().unwrap().ev_plan_done[ac.ps];
            d.check((d.stream_wait_event)(main_stream, ev_pd, 0), "cuStreamWaitEvent")?;
            ac.waited_plan = true;
        }
        let off = ac.w_cursor - ac.w_chunk0;
        let wr_off = self.wr[ac.ps].ptr + (off as u64) * (std::mem::size_of::<WinRange>() as u64);
        let f_signed = if (self.cfg.downsample & NEAREST) != 0 {
            -((self.cfg.downsample & 0xFF) as i32)
        } else {
            (self.cfg.downsample & 0xFF) as i32
        };
        let b_base = 0i32;
        let nb_launch = ac.nb;
        let w_batch0 = ac.w_cursor;
        let n_batch = count as i32;
        let sh = self.cfg.sensor_height as i32;
        let sw = self.cfg.sensor_width as i32;
        let l_us = self.cfg.window_us;
        let summ_p = ac.summ_p;
        let bpre_p = ac.bpre_p;
        let ts_p = ac.ts_p;
        let te_p = ac.te_p;
        let raw_ptr = ac.raw_ptr;
        let nw = ac.nw;
        let shift = ac.shift;
        let ends_ptr = ac.ends_ptr;
        let ovf_cnt = self.ovf_cnt;
        let carry_cnt = self.ovf_cnt + 4;
        let ovf_list = self.ovf_list;
        let carry_list = self.carry_list;

        let mut a = vec![
            arg(&raw_ptr), arg(&nw), arg(&summ_p), arg(&bpre_p), arg(&ts_p), arg(&te_p),
            arg(&b_base), arg(&nb_launch), arg(&shift), arg(&ends_ptr), arg(&w_batch0), arg(&n_batch),
            arg(&wr_off), arg(&l_us), arg(&closed_i), arg(&sh), arg(&sw), arg(&ho), arg(&wo),
            arg(&f_signed), arg(&bins), arg(&cutoff), arg(&out_ptr), arg(&ovf_cnt), arg(&ovf_list),
            arg(&carry_cnt), arg(&carry_list),
        ];
        let gx_dec = (nb_launch as u32).min((self.sm_count as u32 * 4).max(64));
        d.check((d.launch)(self.k.decode, gx_dec, 1, 1, S_TPB, 1, 1, 0, main_stream, a.as_mut_ptr(), std::ptr::null_mut()), "cuLaunchKernel")?;

        if self.cfg.closed {
            let mut fa = vec![arg(&out_ptr), arg(&cutoff), arg(&carry_cnt), arg(&carry_list)];
            d.check((d.launch)(self.k.fix_carry, 1, 1, 1, 1, 1, 1, 0, main_stream, fa.as_mut_ptr(), std::ptr::null_mut()), "cuLaunchKernel")?;
            let blocks = (self.sm_count as u32 * 4).max(16);
            let mut ca = vec![arg(&out_ptr), arg(&total_bytes), arg(&cutoff), arg(&ovf_cnt), arg(&ovf_list)];
            d.check((d.launch)(self.k.clamp, blocks, 1, 1, 256, 1, 1, 0, main_stream, ca.as_mut_ptr(), std::ptr::null_mut()), "cuLaunchKernel")?;
        }
        ac.w_cursor += count as i64;
        Ok(())
    }
}


impl StreamGpu {
    pub fn is_super(&self) -> bool {
        self.sparse_mode
    }

    unsafe fn acquire_raw_slot(&self) -> Result<usize, Error> {
        let slots = self.raw_buf.iter().take_while(|b| b.ptr != 0).count().max(1);
        let (lk, cv) = &*self.slot_free;
        let mut g = lk.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let rr = g.1;
            for k in 0..slots {
                let s = (rr + k) % slots;
                if g.0[s] {
                    g.0[s] = false;
                    g.1 = (s + 1) % slots;
                    return Ok(s);
                }
            }
            g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    unsafe fn next_ready_seg(&mut self, blocking: bool, wait_us: u64) -> Option<ReadySeg> {
        if let Some(seg) = self.peek_seg.take() {
            return Some(seg);
        }
        let rx = self.sparse_rx.as_ref()?;
        if blocking {
            rx.recv().ok()
        } else if let Ok(s) = rx.try_recv() {
            Some(s)
        } else if wait_us > 0 {
            rx.recv_timeout(Duration::from_micros(wait_us)).ok()
        } else {
            None
        }
    }

    unsafe fn upload_owned_staged(&mut self, dst_gpu: u64, data: &[u8], cstream: Ptr) -> Result<(), Error> {
        let d = driver()?;
        let mut off = 0usize;
        while off < data.len() {
            let take = (data.len() - off).min(STAGE_CAP_BYTES);
            let sp = self.stage_pos;
            let (hp, ev_st) = {
                let ch = self.host.as_mut().unwrap();
                if ch.stage_cap[sp] < take {
                    if self.stage_used[sp] {
                        d.check((d.event_sync)(ch.ev_stage_h2d[sp]), "cuEventSynchronize")?;
                    }
                    if !ch.stage_pin[sp].is_null() {
                        let _ = (d.free_host)(ch.stage_pin[sp] as Ptr);
                        ch.stage_pin[sp] = std::ptr::null_mut();
                        ch.stage_cap[sp] = 0;
                    }
                    let alloc_sz = STAGE_CAP_BYTES.max(take).div_ceil(4096) * 4096;
                    let mut p: Ptr = std::ptr::null_mut();
                    if (d.host_alloc)(&mut p, alloc_sz, 4) != 0 {
                        d.check((d.alloc_host)(&mut p, alloc_sz), "cuMemAllocHost")?;
                    }
                    ch.stage_pin[sp] = p as *mut u8;
                    ch.stage_cap[sp] = alloc_sz;
                } else if self.stage_used[sp] {
                    d.check((d.event_sync)(ch.ev_stage_h2d[sp]), "cuEventSynchronize")?;
                }
                (ch.stage_pin[sp], ch.ev_stage_h2d[sp])
            };
            std::ptr::copy_nonoverlapping(data.as_ptr().add(off), hp, take);
            d.check((d.htod)(dst_gpu + off as u64, hp as *const c_void, take, cstream), "cuMemcpyHtoDAsync")?;
            d.check((d.event_record)(ev_st, cstream), "cuEventRecord")?;
            self.stage_used[sp] = true;
            self.stage_pos = (sp + 1) % STAGE_SLOTS;
            off += take;
        }
        Ok(())
    }

    unsafe fn prepare_super(&mut self, max_batch: usize, coalesce: bool) -> Result<Option<PreparedSuper>, Error> {
        let d = driver()?;
        let mut first = match self.next_ready_seg(true, 0) {
            Some(s) => s,
            None => return Ok(None),
        };
        loop {
            if let Some(es) = first.io_err {
                return Err(Error(es));
            }
            if let Some(reason) = first.fallback {
                return Ok(Some(PreparedSuper {
                    slot: usize::MAX, ps: 0, raw_ptr: 0, segs_dev: 0, summ_p: 0, bpre_p: 0, ts_p: 0, te_p: 0, wr_p: 0,
                    n_segs: 0, total_nb: 0, total_wins: 0, items: Vec::new(), fallback: Some((first.file_idx, reason)),
                }));
            }
            if first.is_file_eof {
                self.native_files += 1;
            }
            if first.w_count == 0 {
                if let SegStorage::Pinned { sync, .. } = first.storage {
                    let mut g = sync.free.lock().unwrap_or_else(|e| e.into_inner());
                    *g = true;
                    sync.cv.notify_all();
                }
                match self.next_ready_seg(true, 0) {
                    Some(s) => { first = s; continue; }
                    None => return Ok(None),
                }
            }
            break;
        }

        let slot = self.acquire_raw_slot()?;
        let ps = self.plan_slot;
        let (cstream, pstream, ev_comp_s, ev_h2d_s, ev_ends_s, ev_mf_s) = {
            let ch = self.host.as_ref().unwrap();
            (ch.copy_stream, ch.plan_stream, ch.ev_comp[slot], ch.ev_h2d[slot], ch.ev_ends, ch.ev_meta_free[ps])
        };
        if self.raw_used[slot] {
            d.check((d.stream_wait_event)(cstream, ev_comp_s, 0), "cuStreamWaitEvent")?;
        }

        let raw_ptr = self.raw_buf[slot].ptr;
        let raw_cap = self.raw_slot_bytes;
        let mut cur_byte_off = 0usize;
        let mut cur_b_off = 0i32;
        let mut cur_win_off = 0i32;
        let mut descs: Vec<SegDesc> = Vec::with_capacity(MAX_SEGS);
        let mut items: Vec<SuperItem> = Vec::with_capacity(MAX_SEGS);
        let mut cur_seg = Some(first);

        while let Some(seg) = cur_seg {
            if let Some(es) = seg.io_err {
                self.release_slot(slot, cstream)?;
                return Err(Error(es));
            }
            if seg.fallback.is_some() {
                self.peek_seg = Some(seg);
                break;
            }
            if seg.w_count == 0 {
                if seg.is_file_eof {
                    self.native_files += 1;
                }
                if let SegStorage::Pinned { sync, .. } = seg.storage {
                    let mut g = sync.free.lock().unwrap_or_else(|e| e.into_inner());
                    *g = true;
                    sync.cv.notify_all();
                }
                let _ = coalesce;
                cur_seg = self.next_ready_seg(false, 0);
                continue;
            }
            let aligned_nb = (seg.n_bytes + 15) & !15usize;
            if !descs.is_empty()
                && (descs.len() >= MAX_SEGS
                    || (cur_win_off as usize) + seg.w_count > max_batch
                    || cur_byte_off + aligned_nb > raw_cap)
            {
                self.peek_seg = Some(seg);
                break;
            }
            if seg.is_file_eof && !descs.is_empty() {
                self.native_files += 1;
            }
            if seg.n_bytes > 0 {
                match seg.storage {
                    SegStorage::Pinned { ptr, sync } => {
                        d.check((d.htod)(raw_ptr + cur_byte_off as u64, ptr as *const c_void, seg.n_bytes, cstream), "cuMemcpyHtoDAsync")?;
                        if sync.ev_h2d != 0 {
                            d.check((d.event_record)(sync.ev_h2d as Ptr, cstream), "cuEventRecord")?;
                        }
                        let mut g = sync.free.lock().unwrap_or_else(|e| e.into_inner());
                        *g = true;
                        sync.cv.notify_all();
                    }
                    SegStorage::Owned(v) => {
                        self.upload_owned_staged(raw_ptr + cur_byte_off as u64, &v[..seg.n_bytes], cstream)?;
                    }
                }
            }
            let nw = (seg.n_bytes / 2) as i64;
            let nb = if nw > 0 { ((nw + S_WPB as i64 - 1) / S_WPB as i64) as i32 } else { 0 };
            let ends_p = self.ends_dev.ptr + self.file_ends_off[seg.file_idx] as u64;
            descs.push(SegDesc {
                carry_in: seg.carry_in,
                raw_off_words: (cur_byte_off / 2) as i64,
                nw,
                shift: seg.shift,
                ends: ends_p,
                w_first: seg.w_first as i64,
                b_off: cur_b_off,
                nb,
                w_count: seg.w_count as i32,
                out_win_off: cur_win_off,
            });
            items.push(SuperItem::Batch {
                file_idx: seg.file_idx,
                first_win: seg.w_first as u64,
                out_off: cur_win_off as u64,
                count: seg.w_count as u64,
            });
            cur_byte_off += aligned_nb;
            cur_b_off += nb;
            cur_win_off += seg.w_count as i32;
            if descs.len() >= MAX_SEGS || (cur_win_off as usize) >= max_batch || cur_byte_off + 262144 >= raw_cap {
                break;
            }
            let _ = coalesce;
            cur_seg = self.next_ready_seg(false, 0);
        }

        d.check((d.event_record)(ev_h2d_s, cstream), "cuEventRecord")?;
        self.raw_used[slot] = true;

        if !self.ends_waited && self.total_ends > 0 {
            d.check((d.stream_wait_event)(pstream, ev_ends_s, 0), "cuStreamWaitEvent")?;
            self.ends_waited = true;
        }
        d.check((d.stream_wait_event)(pstream, ev_h2d_s, 0), "cuStreamWaitEvent")?;
        if self.meta_used[ps] {
            d.check((d.stream_wait_event)(pstream, ev_mf_s, 0), "cuStreamWaitEvent")?;
        }

        let n_segs = descs.len() as i32;
        let total_nb = cur_b_off;
        let total_wins = cur_win_off;
        let nb_u = (total_nb.max(1)) as usize;
        let segs_sz = align256(MAX_SEGS * std::mem::size_of::<SegDesc>());
        let s_sz = align256(nb_u * std::mem::size_of::<Evt3State>());
        let bp_sz = align256((nb_u + 1) * std::mem::size_of::<Evt3State>());
        let t_sz = align256(nb_u * 8);
        let meta_base = self.meta_buf[ps].ensure(segs_sz + s_sz + bp_sz + 2 * t_sz, pstream)?;
        let segs_dev = meta_base;
        let summ_p = segs_dev + segs_sz as u64;
        let bpre_p = summ_p + s_sz as u64;
        let ts_p = bpre_p + bp_sz as u64;
        let te_p = ts_p + t_sz as u64;
        let wr_p = self.wr[ps].ensure((total_wins.max(1) as usize) * std::mem::size_of::<WinRange>(), pstream)?;

        let desc_bytes = descs.len() * std::mem::size_of::<SegDesc>();
        let sr = self.seg_ring_pos;
        let (sh_dst, ev_sr) = {
            let ch = self.host.as_ref().unwrap();
            (ch.small_host.add(8192 + sr * SEG_STRIDE), ch.ev_seg_h2d[sr])
        };
        if self.seg_ring_used[sr] {
            d.check((d.event_sync)(ev_sr), "cuEventSynchronize")?;
        }
        std::ptr::copy_nonoverlapping(descs.as_ptr() as *const u8, sh_dst, desc_bytes);
        d.check((d.htod)(segs_dev, sh_dst as *const c_void, desc_bytes, pstream), "cuMemcpyHtoDAsync")?;
        d.check((d.event_record)(ev_sr, pstream), "cuEventRecord")?;
        self.seg_ring_used[sr] = true;
        self.seg_ring_pos = (sr + 1) % SEG_RING;

        let f_abs = (self.cfg.downsample & 0xFF) as i32;
        let wf = self.cfg.width as i32 * f_abs;
        let hf = self.cfg.height as i32 * f_abs;
        let sh = self.cfg.sensor_height as i32;
        let sw = self.cfg.sensor_width as i32;
        let l_us = self.cfg.window_us;
        let closed_i = self.cfg.closed as i32;

        if total_nb > 0 {
            self.launch(
                self.k.m_summ,
                total_nb as u32,
                S_TPB,
                pstream,
                &[arg(&raw_ptr), arg(&segs_dev), arg(&n_segs), arg(&total_nb), arg(&sh), arg(&wf), arg(&hf), arg(&summ_p)],
            )?;
            let err_p = self.err_flags_dev;
            let evt_p = self.ev_total_dev;
            self.launch(
                self.k.m_scan,
                n_segs as u32,
                S_SCAN,
                pstream,
                &[arg(&segs_dev), arg(&n_segs), arg(&summ_p), arg(&bpre_p), arg(&ts_p), arg(&te_p), arg(&err_p), arg(&evt_p)],
            )?;
        }
        if total_wins > 0 {
            self.launch(
                self.k.m_bounds,
                total_wins as u32,
                S_TPB,
                pstream,
                &[
                    arg(&raw_ptr), arg(&segs_dev), arg(&n_segs), arg(&total_wins),
                    arg(&summ_p), arg(&bpre_p), arg(&ts_p), arg(&te_p),
                    arg(&l_us), arg(&closed_i), arg(&sh), arg(&sw), arg(&wr_p),
                ],
            )?;
        }
        let ev_pd = self.host.as_ref().unwrap().ev_plan_done[ps];
        d.check((d.event_record)(ev_pd, pstream), "cuEventRecord")?;
        self.plan_slot = (ps + 1) % self.plan_slots;
        self.meta_used[ps] = true;

        Ok(Some(PreparedSuper {
            slot,
            ps,
            raw_ptr,
            segs_dev,
            summ_p,
            bpre_p,
            ts_p,
            te_p,
            wr_p,
            n_segs,
            total_nb,
            total_wins,
            items,
            fallback: None,
        }))
    }

    pub unsafe fn fill_super(&mut self, out_ptr: u64, max_batch: u64, stream: u64) -> Result<Option<Vec<SuperItem>>, Error> {
        if out_ptr % 4 != 0 {
            return Err(Error("output pointer not 4-byte aligned".into()));
        }
        let d = driver()?;
        d.check((d.set_current)(self.ctx), "cuCtxSetCurrent")?;
        let main_stream = stream as Ptr;
        self.last_stream = main_stream;
        let max_b = (max_batch as usize).max(1);

        if self.pending_super.is_empty() && !self.super_done {
            match self.prepare_super(max_b, false)? {
                Some(p) => self.pending_super.push_back(p),
                None => self.super_done = true,
            }
        }
        let cur = self.pending_super.pop_front();
        let Some(cur) = cur else {
            self.super_done = true;
            self.finished_cleanly = true;
            if let Some(ref ch) = self.host {
                let sh_err = ch.small_host as *mut u32;
                let sh_ev = ch.small_host.add(8) as *mut u64;
                d.check((d.dtoh)(sh_err as *mut c_void, self.err_flags_dev, 16, ch.plan_stream), "cuMemcpyDtoHAsync")?;
                d.check((d.sync)(ch.plan_stream), "cuStreamSynchronize")?;
                let ef = *sh_err;
                self.total_events = *sh_ev;
                if (ef & 8) != 0 {
                    return Err(Error(Fallback::TimeHighOrder.as_str().into()));
                }
                if (ef & 64) != 0 {
                    return Err(Error(Fallback::OutsideGeometry.as_str().into()));
                }
                if (ef & 32) != 0 {
                    return Err(Error(Fallback::Unsorted.as_str().into()));
                }
            }
            return Ok(None);
        };
        if let Some((fi, reason)) = cur.fallback {
            return Ok(Some(vec![SuperItem::Fallback { file_idx: fi, reason }]));
        }

        let ho = self.cfg.height as i32;
        let wo = self.cfg.width as i32;
        let bins = self.cfg.bins as i32;
        let cutoff = self.cfg.cutoff;
        let closed_i = self.cfg.closed as i32;
        let total_bytes = cur.total_wins as i64 * 2 * bins as i64 * ho as i64 * wo as i64;
        d.check((d.memset)(out_ptr, 0, total_bytes as usize, main_stream), "cuMemsetD8Async")?;
        if self.cfg.closed {
            d.check((d.memset)(self.ovf_cnt, 0, 8, main_stream), "cuMemsetD8Async")?;
        }
        let ev_pd = self.host.as_ref().unwrap().ev_plan_done[cur.ps];
        d.check((d.stream_wait_event)(main_stream, ev_pd, 0), "cuStreamWaitEvent")?;

        if cur.total_nb > 0 {
            let f_signed = if (self.cfg.downsample & NEAREST) != 0 {
                -((self.cfg.downsample & 0xFF) as i32)
            } else {
                (self.cfg.downsample & 0xFF) as i32
            };
            let sh = self.cfg.sensor_height as i32;
            let sw = self.cfg.sensor_width as i32;
            let l_us = self.cfg.window_us;
            let ovf_cnt = self.ovf_cnt;
            let carry_cnt = self.ovf_cnt + 4;
            let ovf_list = self.ovf_list;
            let carry_list = self.carry_list;
            let mut a = vec![
                arg(&cur.raw_ptr), arg(&cur.segs_dev), arg(&cur.n_segs), arg(&cur.total_nb),
                arg(&cur.summ_p), arg(&cur.bpre_p), arg(&cur.ts_p), arg(&cur.te_p),
                arg(&cur.wr_p), arg(&l_us), arg(&closed_i), arg(&sh), arg(&sw), arg(&ho), arg(&wo),
                arg(&f_signed), arg(&bins), arg(&cutoff), arg(&out_ptr), arg(&ovf_cnt), arg(&ovf_list),
                arg(&carry_cnt), arg(&carry_list),
            ];
            d.check((d.launch)(self.k.m_decode, cur.total_nb as u32, 1, 1, S_TPB, 1, 1, 0, main_stream, a.as_mut_ptr(), std::ptr::null_mut()), "cuLaunchKernel")?;
            if self.cfg.closed {
                let mut fa = vec![arg(&out_ptr), arg(&cutoff), arg(&carry_cnt), arg(&carry_list)];
                d.check((d.launch)(self.k.fix_carry, 1, 1, 1, 1, 1, 1, 0, main_stream, fa.as_mut_ptr(), std::ptr::null_mut()), "cuLaunchKernel")?;
                let blocks = (self.sm_count as u32 * 4).max(16);
                let mut ca = vec![arg(&out_ptr), arg(&total_bytes), arg(&cutoff), arg(&ovf_cnt), arg(&ovf_list)];
                d.check((d.launch)(self.k.clamp, blocks, 1, 1, 256, 1, 1, 0, main_stream, ca.as_mut_ptr(), std::ptr::null_mut()), "cuLaunchKernel")?;
            }
        }
        let ev_mf = self.host.as_ref().unwrap().ev_meta_free[cur.ps];
        d.check((d.event_record)(ev_mf, main_stream), "cuEventRecord")?;
        self.release_slot(cur.slot, main_stream)?;

        while !self.super_done && self.pending_super.len() < 2 {
            match self.prepare_super(max_b, true)? {
                Some(p) => {
                    let is_fb = p.fallback.is_some();
                    self.pending_super.push_back(p);
                    if is_fb {
                        break;
                    }
                }
                None => {
                    self.super_done = true;
                    break;
                }
            }
        }
        Ok(Some(cur.items))
    }
}

impl Drop for StreamGpu {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.rx = None;
        self.sparse_rx = None;
        self.peek_seg = None;
        self.pending_super.clear();
        for ps in &self.pin_syncs {
            let mut g = ps.free.lock().unwrap_or_else(|e| e.into_inner());
            *g = true;
            ps.cv.notify_all();
        }
        {
            let (lk, cv) = &*self.slot_free;
            let mut g = lk.lock().unwrap_or_else(|e| e.into_inner());
            for s in g.0.iter_mut() {
                *s = true;
            }
            cv.notify_all();
        }
        for th in self.prefetch_ths.drain(..) {
            let _ = th.join();
        }
        if let Ok(d) = driver() {
            unsafe {
                let _ = (d.set_current)(self.ctx);
                let has_owned = self.raw_buf.iter().any(|b| b.owned)
                    || self.spill_buf.owned
                    || self.meta_buf.iter().any(|b| b.owned)
                    || self.wr.iter().any(|b| b.owned)
                    || self.ends_dev.owned
                    || self.fixed_buf.owned
                    || self.wstate.iter().any(|w| w.tail_buf.owned);
                if let Some(h) = self.host.take() {
                    if self.used_work_pool {
                        h.work_pool.wait_done();
                    }
                    if !self.single_shot || !self.finished_cleanly {
                        let _ = (d.sync)(h.copy_stream);
                        let _ = (d.sync)(h.plan_stream);
                    }
                    if !self.finished_cleanly || has_owned {
                        let _ = (d.sync)(self.last_stream);
                    } else {
                        let _ = (d.event_record)(h.ev_comp[0], self.last_stream);
                        let _ = (d.stream_wait_event)(h.copy_stream, h.ev_comp[0], 0);
                        let _ = (d.stream_wait_event)(h.plan_stream, h.ev_comp[0], 0);
                    }
                    put_host(self.dev, h);
                } else if !self.finished_cleanly || has_owned {
                    let _ = (d.sync)(self.last_stream);
                }
                for b in &mut self.raw_buf { b.free_now(); }
                self.spill_buf.free_now();
                for b in &mut self.meta_buf { b.free_now(); }
                for b in &mut self.wr { b.free_now(); }
                for ws in &mut self.wstate { ws.tail_buf.free_now(); }
                self.ends_dev.free_now();
                self.fixed_buf.free_now();
                let _ = (d.release)(self.dev);
            }
        }
    }
}
