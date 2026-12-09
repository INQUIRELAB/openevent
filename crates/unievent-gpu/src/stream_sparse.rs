use std::collections::VecDeque;
use std::fs::File;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::cuda::{driver, Ptr};
use crate::stream::{Evt3State, FileSpec};
use crate::Fallback;

pub const MAX_SEGS: usize = 64;
pub const SP_BUFS: usize = 3;
pub const SPARSE_READ_CAP: usize = 256 << 10;
pub const SPARSE_SPLIT_MIN_BYTES: u64 = 350 << 20;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SegDesc {
    pub carry_in: Evt3State,
    pub raw_off_words: i64,
    pub nw: i64,
    pub shift: i64,
    pub ends: u64,
    pub w_first: i64,
    pub b_off: i32,
    pub nb: i32,
    pub w_count: i32,
    pub out_win_off: i32,
}

#[derive(Clone, Copy)]
pub struct MergedSpan {
    pub s_us: i64,
    pub e_us: i64,
    pub w_lo: usize,
    pub w_hi: usize,
}

pub fn merge_spans(ends: &[i64], window_us: i64) -> (Vec<MergedSpan>, i64, i64) {
    if ends.is_empty() {
        return (Vec::new(), 0, 0);
    }
    let mut out: Vec<MergedSpan> = Vec::with_capacity(ends.len());
    let mut cur = MergedSpan {
        s_us: (ends[0] - window_us).max(0),
        e_us: ends[0],
        w_lo: 0,
        w_hi: 1,
    };
    for (idx, &e) in ends.iter().enumerate().skip(1) {
        let s = (e - window_us).max(0);
        if s <= cur.e_us + 4096 {
            cur.e_us = cur.e_us.max(e);
            cur.w_hi = idx + 1;
        } else {
            out.push(cur);
            cur = MergedSpan { s_us: s, e_us: e, w_lo: idx, w_hi: idx + 1 };
        }
    }
    out.push(cur);
    let cov: i64 = out.iter().map(|sp| (sp.e_us - sp.s_us).max(0)).sum();
    let last_end = *ends.last().unwrap_or(&0);
    (out, cov, last_end)
}

pub fn is_sparse_schedule(files: &[FileSpec], window_us: i64, closed: bool, chunk_def: usize) -> bool {
    if !closed || files.is_empty() {
        return false;
    }
    if std::env::var("EVS_GPU_SPARSE").ok().as_deref() == Some("0") {
        return false;
    }
    if files.len() == 1 && (files[0].data_bytes as usize) <= chunk_def {
        return false;
    }
    let mut tot_cov = 0i128;
    let mut tot_last = 0i128;
    let mut tot_bytes = 0u64;
    for f in files {
        if f.ends.is_empty() {
            return false;
        }
        tot_bytes += f.data_bytes;
        let (_, cov, last_e) = merge_spans(&f.ends, window_us);
        tot_cov += cov as i128;
        tot_last += last_e.max(0) as i128;
    }
    if tot_bytes < (1 << 20) || tot_last <= 0 {
        return false;
    }
    tot_cov * 100 < tot_last * 85
}

pub struct PinSlotSync {
    pub free: Mutex<bool>,
    pub cv: Condvar,
    pub ev_h2d: usize,
}

pub enum SegStorage {
    Pinned { ptr: usize, sync: Arc<PinSlotSync> },
    Owned(Vec<u8>),
}

pub struct ReadySeg {
    pub file_idx: usize,
    pub w_first: usize,
    pub w_count: usize,
    pub carry_in: Evt3State,
    pub shift: i64,
    pub n_bytes: usize,
    pub storage: SegStorage,
    pub is_file_eof: bool,
    pub fallback: Option<&'static str>,
    pub io_err: Option<String>,
}

pub struct PersistentPool {
    shared: Arc<(Mutex<PoolState>, Condvar, Condvar)>,
    workers: Vec<JoinHandle<()>>,
}

struct PoolState {
    gen: u64,
    active: usize,
    done: usize,
    job: Option<Arc<dyn Fn(usize, &mut [u8]) + Send + Sync>>,
    stop: bool,
}

impl PersistentPool {
    pub fn new() -> Self {
        let st = PoolState { gen: 0, active: 0, done: 0, job: None, stop: false };
        PersistentPool {
            shared: Arc::new((Mutex::new(st), Condvar::new(), Condvar::new())),
            workers: Vec::new(),
        }
    }

    pub fn ensure(&mut self, want: usize, ctx_u: usize) {
        while self.workers.len() < want {
            let wid = self.workers.len();
            let sh = Arc::clone(&self.shared);
            let h = thread::spawn(move || {
                if let Ok(drv) = driver() {
                    unsafe {
                        let _ = (drv.set_current)(ctx_u as Ptr);
                    }
                }
                let mut scratch = vec![0u8; SPARSE_READ_CAP];
                let mut seen = 0u64;
                loop {
                    let (job_opt, g) = {
                        let (lk, cv_w, _) = &*sh;
                        let mut s = lk.lock().unwrap_or_else(|e| e.into_inner());
                        while s.gen == seen && !s.stop {
                            s = cv_w.wait(s).unwrap_or_else(|e| e.into_inner());
                        }
                        if s.stop {
                            return;
                        }
                        seen = s.gen;
                        if wid < s.active {
                            (s.job.clone(), seen)
                        } else {
                            (None, seen)
                        }
                    };
                    if let Some(job) = job_opt {
                        job(wid, &mut scratch);
                        let (lk, _, cv_d) = &*sh;
                        let mut s = lk.lock().unwrap_or_else(|e| e.into_inner());
                        if s.gen == g {
                            s.done += 1;
                            if s.done >= s.active {
                                s.job = None;
                                cv_d.notify_all();
                            }
                        }
                    }
                }
            });
            self.workers.push(h);
        }
    }

    pub fn launch(&mut self, n_workers: usize, ctx_u: usize, job: Arc<dyn Fn(usize, &mut [u8]) + Send + Sync>) {
        self.ensure(n_workers, ctx_u);
        let (lk, cv_w, _) = &*self.shared;
        let mut s = lk.lock().unwrap_or_else(|e| e.into_inner());
        s.active = n_workers;
        s.done = 0;
        s.job = Some(job);
        s.gen = s.gen.wrapping_add(1);
        cv_w.notify_all();
    }

    pub fn wait_done(&self) {
        let (lk, _, cv_d) = &*self.shared;
        let mut s = lk.lock().unwrap_or_else(|e| e.into_inner());
        while s.done < s.active {
            s = cv_d.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        s.job = None;
    }
}

impl Drop for PersistentPool {
    fn drop(&mut self) {
        {
            let (lk, cv_w, _) = &*self.shared;
            let mut s = lk.lock().unwrap_or_else(|e| e.into_inner());
            s.stop = true;
            s.gen = s.gen.wrapping_add(1);
            cv_w.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[cfg(unix)]
fn file_read_at(f: &File, buf: &mut [u8], off: u64) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;
    f.read_at(buf, off)
}

#[cfg(windows)]
fn file_read_at(f: &File, buf: &mut [u8], off: u64) -> std::io::Result<usize> {
    use std::os::windows::fs::FileExt;
    f.seek_read(buf, off)
}

pub fn read_at_l2(f: &File, dst: &mut [u8], off: u64) -> std::io::Result<()> {
    let mut done = 0usize;
    let total = dst.len();
    while done < total {
        let step = (total - done).min(SPARSE_READ_CAP);
        let mut sub = 0usize;
        while sub < step {
            let n = file_read_at(f, &mut dst[done + sub..done + step], off + (done + sub) as u64)?;
            if n == 0 {
                return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "short read"));
            }
            sub += n;
        }
        done += step;
    }
    Ok(())
}

fn read_at_loop(f: &File, mut buf: &mut [u8], mut off: u64) -> std::io::Result<usize> {
    let mut got = 0usize;
    while !buf.is_empty() {
        let n = file_read_at(f, buf, off)?;
        if n == 0 {
            break;
        }
        got += n;
        off += n as u64;
        buf = &mut buf[n..];
    }
    Ok(got)
}

fn safe_cut(buf: &[u8], is_eof: bool) -> usize {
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_th_mask_avx2(w: &[u16], start: usize, saw_vb: &mut bool, saw_v12: &mut bool) -> Option<(usize, u32, usize)> {
    use std::arch::x86_64::*;
    let nw = w.len();
    let vmask = _mm256_set1_epi16(0xF000u16 as i16);
    let vth = _mm256_set1_epi16(0x8000u16 as i16);
    let vvb = _mm256_set1_epi16(0x3000u16 as i16);
    let vv12 = _mm256_set1_epi16(0x4000u16 as i16);
    let mut vb_acc = _mm256_setzero_si256();
    let mut v12_acc = _mm256_setzero_si256();
    let ptr = w.as_ptr();
    let mut i = start;
    while i + 32 <= nw {
        let v0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        let v1 = _mm256_loadu_si256(ptr.add(i + 16) as *const __m256i);
        let m0 = _mm256_and_si256(v0, vmask);
        let m1 = _mm256_and_si256(v1, vmask);
        vb_acc = _mm256_or_si256(vb_acc, _mm256_or_si256(_mm256_cmpeq_epi16(m0, vvb), _mm256_cmpeq_epi16(m1, vvb)));
        v12_acc = _mm256_or_si256(v12_acc, _mm256_or_si256(_mm256_cmpeq_epi16(m0, vv12), _mm256_cmpeq_epi16(m1, vv12)));
        let e0 = _mm256_cmpeq_epi16(m0, vth);
        let e1 = _mm256_cmpeq_epi16(m1, vth);
        if _mm256_movemask_epi8(_mm256_or_si256(e0, e1)) != 0 {
            if !*saw_vb && _mm256_movemask_epi8(vb_acc) != 0 {
                *saw_vb = true;
            }
            if !*saw_v12 && _mm256_movemask_epi8(v12_acc) != 0 {
                *saw_v12 = true;
            }
            let k0 = _mm256_movemask_epi8(e0) as u32;
            if k0 != 0 {
                return Some((i, k0, i + 16));
            }
            return Some((i + 16, _mm256_movemask_epi8(e1) as u32, i + 32));
        }
        i += 32;
    }
    while i + 16 <= nw {
        let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        let masked = _mm256_and_si256(v, vmask);
        vb_acc = _mm256_or_si256(vb_acc, _mm256_cmpeq_epi16(masked, vvb));
        v12_acc = _mm256_or_si256(v12_acc, _mm256_cmpeq_epi16(masked, vv12));
        let eq = _mm256_cmpeq_epi16(masked, vth);
        let m = _mm256_movemask_epi8(eq) as u32;
        if m != 0 {
            if !*saw_vb && _mm256_movemask_epi8(vb_acc) != 0 {
                *saw_vb = true;
            }
            if !*saw_v12 && _mm256_movemask_epi8(v12_acc) != 0 {
                *saw_v12 = true;
            }
            return Some((i, m, i + 16));
        }
        i += 16;
    }
    if !*saw_vb && _mm256_movemask_epi8(vb_acc) != 0 {
        *saw_vb = true;
    }
    if !*saw_v12 && _mm256_movemask_epi8(v12_acc) != 0 {
        *saw_v12 = true;
    }
    while i < nw {
        let ty = w[i] >> 12;
        if ty == 3 {
            *saw_vb = true;
        } else if ty == 4 {
            *saw_v12 = true;
        }
        if ty == 8 {
            return Some((i, 3u32, i + 1));
        }
        i += 1;
    }
    None
}

#[inline]
fn find_th_mask(w: &[u16], start: usize, has_avx2: bool, saw_vb: &mut bool, saw_v12: &mut bool) -> Option<(usize, u32, usize)> {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2 {
            return unsafe { find_th_mask_avx2(w, start, saw_vb, saw_v12) };
        }
    }
    let _ = has_avx2;
    let mut i = start;
    let nw = w.len();
    while i < nw {
        let ty = w[i] >> 12;
        if ty == 3 {
            *saw_vb = true;
        } else if ty == 4 {
            *saw_v12 = true;
        }
        if ty == 8 {
            return Some((i, 3u32, i + 1));
        }
        i += 1;
    }
    None
}

fn find_first_th_u16(w: &[u16], has_avx2: bool) -> Option<(usize, i32)> {
    let mut d1 = false;
    let mut d2 = false;
    let (base, m, _) = find_th_mask(w, 0, has_avx2, &mut d1, &mut d2)?;
    let bit = m.trailing_zeros() as usize;
    let idx = base + (bit >> 1);
    Some((idx, (w[idx] & 0x0FFF) as i32))
}

#[inline]
fn y_is_valid_row(yw: Option<u16>, h: u32) -> bool {
    match yw {
        Some(w) => (w >> 12) == 0 && ((w & 0x0FFF) as u32) < h,
        None => false,
    }
}

#[inline]
fn update_spatial_range_fast(
    w: &[u16],
    start: usize,
    end: usize,
    h: u32,
    may_have_vb: bool,
    may_have_v12: bool,
    last_y: &mut Option<u16>,
    last_vb: &mut Option<(u16, u32)>,
) {
    if start >= end {
        return;
    }
    if (!may_have_vb && last_vb.is_none()) || (!may_have_vb && !may_have_v12) {
        let mut j = end;
        while j > start {
            j -= 1;
            let wd = w[j];
            if (wd >> 12) <= 1 {
                *last_y = Some(wd);
                return;
            }
        }
        return;
    }
    update_spatial_range(w, start, end, h, last_y, last_vb);
}

fn update_spatial_range(
    w: &[u16],
    start: usize,
    end: usize,
    h: u32,
    last_y: &mut Option<u16>,
    last_vb: &mut Option<(u16, u32)>,
) {
    if start >= end {
        return;
    }
    let mut found_y: Option<(usize, u16)> = None;
    let mut found_vb: Option<(usize, u16)> = None;
    let mut j = end;
    while j > start {
        j -= 1;
        let wd = w[j];
        let ty = wd >> 12;
        if found_y.is_none() && ty <= 1 {
            found_y = Some((j, wd));
            if found_vb.is_some() {
                break;
            }
        } else if found_vb.is_none() && ty == 3 {
            found_vb = Some((j, wd));
            if found_y.is_some() {
                break;
            }
        }
    }
    if let Some((vb_pos, vbw)) = found_vb {
        let mut row_init = *last_y;
        let mut k = vb_pos;
        while k > start {
            k -= 1;
            let wd = w[k];
            if (wd >> 12) <= 1 {
                row_init = Some(wd);
                break;
            }
        }
        let mut row = y_is_valid_row(row_init, h);
        let mut g = 0u32;
        let mut p = vb_pos + 1;
        while p < end {
            let wd = w[p];
            let ty = wd >> 12;
            if ty <= 1 {
                row = ty == 0 && ((wd & 0x0FFF) as u32) < h;
            } else if ty == 4 && row && p + 2 < end && (w[p + 1] >> 12) == 4 && (w[p + 2] >> 12) == 5 {
                g = (g + 1).min(1024);
            }
            p += 1;
        }
        *last_vb = Some((vbw, g));
    } else if let Some((_, ref mut g)) = *last_vb {
        let mut row = y_is_valid_row(*last_y, h);
        let mut p = start;
        while p < end {
            let wd = w[p];
            let ty = wd >> 12;
            if ty <= 1 {
                row = ty == 0 && ((wd & 0x0FFF) as u32) < h;
            } else if ty == 4 && row && p + 2 < end && (w[p + 1] >> 12) == 4 && (w[p + 2] >> 12) == 5 {
                *g = (*g + 1).min(1024);
            }
            p += 1;
        }
    }
    if let Some((_, yw)) = found_y {
        *last_y = Some(yw);
    }
}

fn make_carry(start_loops: i64, start_hv: i32, start_y: Option<u16>, start_vb: Option<(u16, u32)>, h: u32) -> Evt3State {
    let mut flags = 4u32;
    let mut y_vbc = 0u32;
    let mut g01 = 0u32;
    if let Some(yw) = start_y {
        let ty = yw >> 12;
        let c = (yw & 0x0FFF) as u32;
        let row = if ty == 0 && c < h { 1u32 } else { 0u32 };
        y_vbc |= c | (row << 12);
        flags |= 1;
    }
    if let Some((vbw, g)) = start_vb {
        let c = (vbw & 0x0FFF) as u32;
        y_vbc |= c << 16;
        let gc = g.min(1024);
        g01 = gc | (gc << 16);
        flags |= 2;
    }
    Evt3State {
        first_th: start_hv,
        last_th: start_hv,
        wraps: start_loops as i32,
        tl_any: -1,
        tl_after_th: -1,
        first_tl: -1,
        y_vbc,
        g01,
        ev0: 0,
        ev1: 0,
        flags,
        pad: 0,
    }
}

pub enum OutSink<'a> {
    Pinned {
        fp_ptrs: [usize; SP_BUFS],
        fp_syncs: [Arc<PinSlotSync>; SP_BUFS],
        cap: usize,
        parity: usize,
        len: usize,
        spill: Vec<u8>,
        spilled: bool,
        tx: &'a Sender<ReadySeg>,
    },
    VecSink {
        buf: Vec<u8>,
        tx: &'a Sender<ReadySeg>,
    },
}

impl<'a> OutSink<'a> {
    fn acquire_pinned(sync: &PinSlotSync, stop: &AtomicBool) -> bool {
        let mut g = sync.free.lock().unwrap_or_else(|e| e.into_inner());
        while !*g && !stop.load(Ordering::Acquire) {
            g = sync.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        if stop.load(Ordering::Acquire) {
            return false;
        }
        *g = false;
        drop(g);
        if sync.ev_h2d != 0 {
            if let Ok(drv) = driver() {
                unsafe {
                    let _ = (drv.event_sync)(sync.ev_h2d as Ptr);
                }
            }
        }
        true
    }

    fn ensure_started(&mut self, stop: &AtomicBool) -> bool {
        match self {
            OutSink::Pinned { fp_syncs, parity, len, spilled, .. } => {
                if !*spilled && *len == usize::MAX {
                    if !Self::acquire_pinned(&fp_syncs[*parity], stop) {
                        return false;
                    }
                    *len = 0;
                }
                true
            }
            OutSink::VecSink { .. } => true,
        }
    }

    fn len(&self) -> usize {
        match self {
            OutSink::Pinned { len, spill, spilled, .. } => {
                if *spilled {
                    spill.len()
                } else if *len == usize::MAX {
                    0
                } else {
                    *len
                }
            }
            OutSink::VecSink { buf, .. } => buf.len(),
        }
    }

    fn cap(&self) -> usize {
        match self {
            OutSink::Pinned { cap, .. } => *cap,
            OutSink::VecSink { .. } => 12 << 20,
        }
    }

    fn push_bytes(&mut self, src: &[u8], stop: &AtomicBool) -> bool {
        if src.is_empty() {
            return true;
        }
        if !self.ensure_started(stop) {
            return false;
        }
        match self {
            OutSink::Pinned { fp_ptrs, fp_syncs, parity, len, cap, spill, spilled, .. } => {
                if *spilled {
                    spill.extend_from_slice(src);
                    return true;
                }
                if *len + src.len() <= *cap {
                    unsafe {
                        std::ptr::copy_nonoverlapping(src.as_ptr(), (fp_ptrs[*parity] as *mut u8).add(*len), src.len());
                    }
                    *len += src.len();
                    return true;
                }
                spill.clear();
                spill.reserve(*len + src.len());
                if *len > 0 {
                    let prev = unsafe { std::slice::from_raw_parts(fp_ptrs[*parity] as *const u8, *len) };
                    spill.extend_from_slice(prev);
                }
                spill.extend_from_slice(src);
                let mut g = fp_syncs[*parity].free.lock().unwrap_or_else(|e| e.into_inner());
                *g = true;
                fp_syncs[*parity].cv.notify_all();
                *len = usize::MAX;
                *spilled = true;
                true
            }
            OutSink::VecSink { buf, .. } => {
                buf.extend_from_slice(src);
                true
            }
        }
    }

    fn push_u16(&mut self, w: u16, stop: &AtomicBool) -> bool {
        self.push_bytes(&w.to_le_bytes(), stop)
    }

    fn flush_split(
        &mut self,
        file_idx: usize,
        mut w_first: usize,
        mut w_count: usize,
        max_batch: usize,
        carry_in: Evt3State,
        shift: i64,
        is_file_eof: bool,
        stop: &AtomicBool,
    ) -> bool {
        if w_count == 0 && !is_file_eof {
            return true;
        }
        if w_count <= max_batch {
            return self.flush_one(file_idx, w_first, w_count, carry_in, shift, is_file_eof, stop);
        }
        let cloned: Vec<u8> = match self {
            OutSink::Pinned { fp_ptrs, parity, len, spill, spilled, .. } => {
                if *spilled {
                    spill.clone()
                } else if *len != usize::MAX && *len > 0 {
                    unsafe { std::slice::from_raw_parts(fp_ptrs[*parity] as *const u8, *len) }.to_vec()
                } else {
                    Vec::new()
                }
            }
            OutSink::VecSink { buf, .. } => buf.clone(),
        };
        if !self.flush_one(file_idx, w_first, max_batch, carry_in, shift, false, stop) {
            return false;
        }
        w_first += max_batch;
        w_count -= max_batch;
        let tx = match self {
            OutSink::Pinned { tx, .. } | OutSink::VecSink { tx, .. } => *tx,
        };
        while w_count > 0 {
            let take = w_count.min(max_batch);
            let last = w_count == take;
            let data = cloned.clone();
            let nb = data.len();
            let seg = ReadySeg {
                file_idx,
                w_first,
                w_count: take,
                carry_in,
                shift,
                n_bytes: nb,
                storage: SegStorage::Owned(data),
                is_file_eof: last && is_file_eof,
                fallback: None,
                io_err: None,
            };
            if stop.load(Ordering::Acquire) || tx.send(seg).is_err() {
                return false;
            }
            w_first += take;
            w_count -= take;
        }
        true
    }

    fn flush_one(
        &mut self,
        file_idx: usize,
        w_first: usize,
        w_count: usize,
        carry_in: Evt3State,
        shift: i64,
        is_file_eof: bool,
        stop: &AtomicBool,
    ) -> bool {
        if stop.load(Ordering::Acquire) {
            self.release_unused();
            return false;
        }
        match self {
            OutSink::Pinned { fp_ptrs, fp_syncs, parity, len, spill, spilled, tx, .. } => {
                if *spilled {
                    let data = std::mem::take(spill);
                    let nb = data.len();
                    *spilled = false;
                    let seg = ReadySeg {
                        file_idx,
                        w_first,
                        w_count,
                        carry_in,
                        shift,
                        n_bytes: nb,
                        storage: SegStorage::Owned(data),
                        is_file_eof,
                        fallback: None,
                        io_err: None,
                    };
                    return tx.send(seg).is_ok();
                }
                if *len == usize::MAX || *len == 0 {
                    if *len != usize::MAX {
                        let mut g = fp_syncs[*parity].free.lock().unwrap_or_else(|e| e.into_inner());
                        *g = true;
                        fp_syncs[*parity].cv.notify_all();
                        *len = usize::MAX;
                    }
                    let seg = ReadySeg {
                        file_idx,
                        w_first,
                        w_count,
                        carry_in,
                        shift,
                        n_bytes: 0,
                        storage: SegStorage::Owned(Vec::new()),
                        is_file_eof,
                        fallback: None,
                        io_err: None,
                    };
                    return tx.send(seg).is_ok();
                }
                let p = *parity;
                let nb = *len;
                *len = usize::MAX;
                *parity = (p + 1) % SP_BUFS;
                let seg = ReadySeg {
                    file_idx,
                    w_first,
                    w_count,
                    carry_in,
                    shift,
                    n_bytes: nb,
                    storage: SegStorage::Pinned { ptr: fp_ptrs[p], sync: Arc::clone(&fp_syncs[p]) },
                    is_file_eof,
                    fallback: None,
                    io_err: None,
                };
                tx.send(seg).is_ok()
            }
            OutSink::VecSink { buf, tx } => {
                let data = std::mem::take(buf);
                let nb = data.len();
                let seg = ReadySeg {
                    file_idx,
                    w_first,
                    w_count,
                    carry_in,
                    shift,
                    n_bytes: nb,
                    storage: SegStorage::Owned(data),
                    is_file_eof,
                    fallback: None,
                    io_err: None,
                };
                tx.send(seg).is_ok()
            }
        }
    }

    fn release_unused(&mut self) {
        if let OutSink::Pinned { fp_syncs, parity, len, spill, spilled, .. } = self {
            spill.clear();
            *spilled = false;
            if *len != usize::MAX {
                let mut g = fp_syncs[*parity].free.lock().unwrap_or_else(|e| e.into_inner());
                *g = true;
                fp_syncs[*parity].cv.notify_all();
                *len = usize::MAX;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct ThCheckpoint {
    abs_byte: usize,
    loops: i64,
    hv: i32,
    base_t: i64,
}

pub struct SplitInfo {
    pub mid_byte: usize,
    pub mid_loops: i64,
    pub mid_hv: i32,
    pub shift: i64,
    pub w_split: usize,
    pub init_y: Option<u16>,
    pub init_vb: Option<(u16, u32)>,
}

fn probe_th_at(f: &File, data_off: u64, total: usize, pos: usize, has_avx2: bool) -> Option<(usize, i32)> {
    if pos + 2 > total {
        return None;
    }
    let want = (total - pos).min(4096) & !1usize;
    let mut buf = [0u8; 4096];
    let got = read_at_loop(f, &mut buf[..want], data_off + pos as u64).ok()? & !1usize;
    if got < 2 {
        return None;
    }
    let w = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u16, got / 2) };
    let (idx, hv) = find_first_th_u16(w, has_avx2)?;
    Some((pos + idx * 2, hv))
}

fn probe_walk(
    f: &File,
    data_off: u64,
    total: usize,
    a_pos: usize,
    a_hv: i32,
    b_pos: usize,
    b_hv: i32,
    depth: u32,
    has_avx2: bool,
) -> Option<i64> {
    let diff = if b_hv >= a_hv { b_hv - a_hv } else { 4096 + b_hv - a_hv };
    if diff <= 1024 {
        let wr = if a_hv >= b_hv + 2048 { 1 } else { 0 };
        if b_hv < a_hv && wr == 0 {
            return None;
        }
        return Some(wr);
    }
    if depth >= 5 || b_pos <= a_pos + 8192 {
        let wr = if a_hv >= b_hv + 2048 { 1 } else { 0 };
        if b_hv < a_hv && wr == 0 {
            return None;
        }
        return Some(wr);
    }
    let mid = ((a_pos + b_pos) / 2) & !1usize;
    let (m_pos, m_hv) = probe_th_at(f, data_off, total, mid, has_avx2)?;
    if m_pos <= a_pos || m_pos >= b_pos {
        return None;
    }
    let w1 = probe_walk(f, data_off, total, a_pos, a_hv, m_pos, m_hv, depth + 1, has_avx2)?;
    let w2 = probe_walk(f, data_off, total, m_pos, m_hv, b_pos, b_hv, depth + 1, has_avx2)?;
    Some(w1 + w2)
}

pub fn probe_file_split(spec: &FileSpec, window_us: i64, sensor_h: u32, has_avx2: bool) -> Option<SplitInfo> {
    if spec.data_bytes < SPARSE_SPLIT_MIN_BYTES || spec.ends.len() < 32 {
        return None;
    }
    let f = File::open(&spec.path).ok()?;
    let total = spec.data_bytes as usize;
    let (f0_pos, first_hv) = probe_th_at(&f, spec.data_offset, total, 0, has_avx2)?;
    let prev0 = (first_hv - 1).max(0);
    let shift = (prev0 as i64) << 12;
    let mid_target = (total / 2) & !1usize;
    let step = (16 << 20).min((mid_target - f0_pos).max(16384));
    let mut cur_pos = f0_pos;
    let mut cur_hv = first_hv;
    let mut cur_loops = 0i64;
    let mut probe_p = f0_pos + step;
    while probe_p < mid_target {
        let (np, nhv) = probe_th_at(&f, spec.data_offset, total, probe_p & !1usize, has_avx2)?;
        if np > cur_pos {
            let dw = probe_walk(&f, spec.data_offset, total, cur_pos, cur_hv, np, nhv, 0, has_avx2)?;
            cur_loops += dw;
            cur_pos = np;
            cur_hv = nhv;
        }
        probe_p += step;
    }
    let (mid_byte, mid_hv) = probe_th_at(&f, spec.data_offset, total, mid_target, has_avx2)?;
    if mid_byte <= cur_pos {
        return None;
    }
    let dw = probe_walk(&f, spec.data_offset, total, cur_pos, cur_hv, mid_byte, mid_hv, 0, has_avx2)?;
    let mid_loops = cur_loops + dw;
    let mid_base = ((mid_loops << 24) | ((mid_hv as i64) << 12)) - shift;

    let (spans, _, _) = merge_spans(&spec.ends, window_us);
    let mut w_split = None;
    for sp in &spans {
        if sp.s_us > mid_base + 4095 {
            w_split = Some(sp.w_lo);
            break;
        }
    }
    let w_split = w_split?;
    if w_split < 16 || w_split + 16 > spec.ends.len() {
        return None;
    }
    let mut init_y = None;
    let mut init_vb = None;
    let pre_start = mid_byte.saturating_sub(4096) & !1usize;
    let pre_len = (mid_byte - pre_start) & !1usize;
    if pre_len >= 2 {
        let mut pbuf = vec![0u8; pre_len];
        if let Ok(got) = read_at_loop(&f, &mut pbuf, spec.data_offset + pre_start as u64) {
            let nw = (got & !1usize) / 2;
            let pw = unsafe { std::slice::from_raw_parts(pbuf.as_ptr() as *const u16, nw) };
            update_spatial_range(pw, 0, nw, sensor_h, &mut init_y, &mut init_vb);
        }
    }
    Some(SplitInfo { mid_byte, mid_loops, mid_hv, shift, w_split, init_y, init_vb })
}

fn validate_time_high(
    f: &File,
    spec: &FileSpec,
    scratch: &mut [u8],
    stop: &AtomicBool,
    has_avx2: bool,
) -> Result<bool, String> {
    let mut pos = 0;
    let mut prev = 0;
    let end = spec.data_bytes & !1;
    while pos < end {
        if stop.load(Ordering::Acquire) {
            return Ok(false);
        }
        let want = ((end - pos) as usize).min(scratch.len() & !1);
        let got = read_at_loop(f, &mut scratch[..want], spec.data_offset + pos)
            .map_err(|e| e.to_string())?;
        if got != want || got == 0 {
            return Err(format!("{}: truncated EVT3 stream", spec.path));
        }
        let words = unsafe { std::slice::from_raw_parts(scratch.as_ptr() as *const u16, got / 2) };
        let mut i = 0;
        let mut saw_vb = false;
        let mut saw_v12 = false;
        while let Some((base, mut mask, next)) = find_th_mask(words, i, has_avx2, &mut saw_vb, &mut saw_v12) {
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= !(3u32 << (bit & !1));
                let high = words[base + (bit >> 1)] & 0x0FFF;
                if high < prev && prev - high < 2048 {
                    return Err(format!("{}: {}", spec.path, Fallback::TimeHighOrder.as_str()));
                }
                prev = high;
            }
            i = next;
        }
        pos += got as u64;
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub fn filter_file_range(
    file_idx: usize,
    spec: &FileSpec,
    window_us: i64,
    sensor_h: u32,
    max_batch: usize,
    seg_byte_target: usize,
    seg_byte_cap: usize,
    start_byte: usize,
    init_state_opt: Option<(i64, i32, i64, Option<u16>, Option<(u16, u32)>)>,
    w_begin: usize,
    w_end: usize,
    emit_eof_flag: bool,
    verify_mid: Option<(usize, i64, i32)>,
    scratch: &mut [u8],
    sink: &mut OutSink<'_>,
    stop: &AtomicBool,
    has_avx2: bool,
) -> Result<bool, String> {
    let f = File::open(&spec.path).map_err(|e| e.to_string())?;
    let total = spec.data_bytes as usize;
    if total < 2 {
        let tx = match sink {
            OutSink::Pinned { tx, .. } | OutSink::VecSink { tx, .. } => *tx,
        };
        let _ = tx.send(ReadySeg {
            file_idx,
            w_first: w_begin,
            w_count: 0,
            carry_in: Evt3State::default(),
            shift: 0,
            n_bytes: 0,
            storage: SegStorage::Owned(Vec::new()),
            is_file_eof: true,
            fallback: Some(Fallback::NoTimeHigh.as_str()),
            io_err: None,
        });
        return Ok(false);
    }

    if init_state_opt.is_none() && !validate_time_high(&f, spec, scratch, stop, has_avx2)? {
        return Ok(false);
    }

    let ends = &spec.ends;
    let last_end = if w_end > w_begin { ends[w_end - 1] } else { 0 };
    let mut pos = start_byte;
    let mut found_th;
    let mut prev: i32;
    let mut loops: i64;
    let mut shift: i64;
    let mut last_y: Option<u16>;
    let mut last_vb: Option<(u16, u32)>;
    if let Some((il, ihv, ish, iy, ivb)) = init_state_opt {
        found_th = true;
        loops = il;
        prev = ihv;
        shift = ish;
        last_y = iy;
        last_vb = ivb;
    } else {
        found_th = false;
        loops = 0;
        prev = 0;
        shift = 0;
        last_y = None;
        last_vb = None;
    }

    let mut wi = w_begin;
    let mut seg_w0 = w_begin;
    let mut seg_has_bytes = false;
    let mut seg_carry = Evt3State::default();
    let mut emitted_tick = 0i64;
    let mut active = false;
    let mut last_active_tick = 0i64;
    let mut cps: VecDeque<ThCheckpoint> = VecDeque::with_capacity(64);
    let mut chunk_cps: VecDeque<(usize, Option<u16>, Option<(u16, u32)>)> = VecDeque::with_capacity(16);
    if init_state_opt.is_some() {
        chunk_cps.push_back((start_byte, last_y, last_vb));
    }
    let mut mid_checked = verify_mid.is_none();
    let mut mid_matched = verify_mid.is_none();

    let send_fallback = |sink: &mut OutSink<'_>, reason: &'static str| {
        sink.release_unused();
        let tx = match sink {
            OutSink::Pinned { tx, .. } | OutSink::VecSink { tx, .. } => *tx,
        };
        let _ = tx.send(ReadySeg {
            file_idx,
            w_first: w_begin,
            w_count: 0,
            carry_in: Evt3State::default(),
            shift: 0,
            n_bytes: 0,
            storage: SegStorage::Owned(Vec::new()),
            is_file_eof: true,
            fallback: Some(reason),
            io_err: None,
        });
    };

    while pos < total {
        if stop.load(Ordering::Acquire) {
            sink.release_unused();
            return Ok(false);
        }
        let want = (total - pos).min(scratch.len());
        let got = read_at_loop(&f, &mut scratch[..want], spec.data_offset + pos as u64).map_err(|e| e.to_string())?;
        if got < 2 {
            break;
        }
        let eof_now = pos + got >= total;
        let mut cut = safe_cut(&scratch[..got], eof_now);
        if cut == 0 {
            cut = got & !1usize;
        }
        let chunk_file_pos = pos;
        pos += cut;

        let w = unsafe { std::slice::from_raw_parts(scratch.as_ptr() as *const u16, cut / 2) };
        let nw = w.len();
        let mut i = 0usize;
        if !found_th {
            if let Some((f0, fhv)) = find_first_th_u16(w, has_avx2) {
                found_th = true;
                prev = (fhv - 1).max(0);
                shift = (prev as i64) << 12;
                i = f0;
            } else {
                continue;
            }
        }

        let chunk_init_wi = i;
        let chunk_init_byte = chunk_file_pos + i * 2;
        let chunk_init_y = last_y;
        let chunk_init_vb = last_vb;
        if chunk_cps.is_empty() {
            chunk_cps.push_back((chunk_init_byte, chunk_init_y, chunk_init_vb));
        }
        let mut span_start = if active { 0 } else { i };
        let mut spatial_pos = i;
        let mut chunk_saw_vb = false;
        let mut chunk_saw_v12 = false;
        let mut done_range = false;
        let mut rewind_to: Option<ThCheckpoint> = None;

        while i < nw {
            let Some((base_i, mut m, next)) = find_th_mask(w, i, has_avx2, &mut chunk_saw_vb, &mut chunk_saw_v12) else {
                break;
            };
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                let idx = base_i + (bit >> 1);
                m &= !(3u32 << (bit & !1));
                if idx >= nw {
                    break;
                }
                let hv = (w[idx] & 0x0FFF) as i32;
                if prev >= hv + 2048 {
                    loops += 1;
                } else if hv < prev {
                    send_fallback(sink, Fallback::TimeHighOrder.as_str());
                    return Ok(false);
                }
                prev = hv;
                let cur_tick = (loops << 12) | (hv as i64);
                let cur_base = (cur_tick << 12) - shift;
                let abs_byte = chunk_file_pos + idx * 2;

                if let Some((m_byte, m_loops, m_hv)) = verify_mid {
                    if !mid_checked && abs_byte >= m_byte {
                        mid_checked = true;
                        mid_matched = abs_byte == m_byte && loops == m_loops && hv == m_hv;
                    }
                }

                while wi < w_end && ends[wi] < cur_base {
                    wi += 1;
                }
                let want_w = wi < w_end && (cur_base + 4095 >= ends[wi] - window_us);

                if want_w && !active {
                    update_spatial_range_fast(w, spatial_pos, idx, sensor_h, chunk_saw_vb, chunk_saw_v12, &mut last_y, &mut last_vb);
                    spatial_pos = idx;
                    if !seg_has_bytes {
                        seg_carry = make_carry(loops, hv, last_y, last_vb, sensor_h);
                        emitted_tick = cur_tick;
                        seg_has_bytes = true;
                    } else {
                        if let Some(yw) = last_y {
                            if !sink.push_u16(yw, stop) { return Ok(false); }
                        }
                        if let Some((vbw, g)) = last_vb {
                            let bx = ((vbw & 0x07FF) as u32 + 32 * g).min(2047) as u16;
                            let adj = 0x3000u16 | (vbw & 0x0800) | bx;
                            if !sink.push_u16(adj, stop) { return Ok(false); }
                        }
                        let mut t_cur = emitted_tick;
                        while cur_tick - t_cur >= 2048 {
                            t_cur += 2048;
                            let bhv = (t_cur & 0x0FFF) as u16;
                            if !sink.push_u16(0x8000u16 | bhv, stop) { return Ok(false); }
                        }
                        emitted_tick = cur_tick;
                    }
                    active = true;
                    span_start = idx;
                    last_active_tick = cur_tick;
                    cps.push_back(ThCheckpoint { abs_byte, loops, hv, base_t: cur_base });
                    if cps.len() > 96 {
                        cps.pop_front();
                    }
                } else if !want_w && active {
                    let bytes = unsafe {
                        std::slice::from_raw_parts((w.as_ptr().add(span_start)) as *const u8, (idx - span_start) * 2)
                    };
                    if !sink.push_bytes(bytes, stop) { return Ok(false); }
                    emitted_tick = last_active_tick;
                    active = false;
                    cps.clear();

                    let w_done = wi - seg_w0;
                    if w_done > 0 {
                        let need_flush = w_done >= max_batch
                            || sink.len() >= seg_byte_target
                            || sink.len() + 65536 >= sink.cap();
                        if need_flush {
                            if !sink.flush_split(file_idx, seg_w0, w_done, max_batch, seg_carry, shift, false, stop) {
                                return Ok(false);
                            }
                            seg_w0 = wi;
                            seg_has_bytes = false;
                        }
                    }
                } else if want_w && active {
                    let w_done = wi - seg_w0;
                    let cur_active_bytes = (idx - span_start) * 2;
                    let proj_len = sink.len() + cur_active_bytes;
                    let must_cut = w_done >= max_batch
                        || (w_done > 0 && (proj_len >= seg_byte_cap || proj_len + 131072 >= sink.cap()));
                    if must_cut {
                        let bytes = unsafe {
                            std::slice::from_raw_parts((w.as_ptr().add(span_start)) as *const u8, cur_active_bytes)
                        };
                        if !sink.push_bytes(bytes, stop) { return Ok(false); }
                        let flush_n = w_done.min(max_batch);
                        if !sink.flush_one(file_idx, seg_w0, flush_n, seg_carry, shift, false, stop) {
                            return Ok(false);
                        }
                        seg_w0 += flush_n;
                        seg_has_bytes = false;
                        active = false;
                        if seg_w0 < w_end {
                            let need_s = ends[seg_w0] - window_us;
                            let mut chosen = ThCheckpoint { abs_byte, loops, hv, base_t: cur_base };
                            for cp in cps.iter().rev() {
                                if cp.base_t + 4095 < need_s {
                                    chosen = *cp;
                                    break;
                                }
                                chosen = *cp;
                            }
                            cps.clear();
                            rewind_to = Some(chosen);
                            break;
                        }
                    } else {
                        last_active_tick = cur_tick;
                        cps.push_back(ThCheckpoint { abs_byte, loops, hv, base_t: cur_base });
                        let keep_t = if wi < w_end { ends[wi] - window_us - 8192 } else { cur_base };
                        while cps.len() > 2 && cps[1].base_t < keep_t {
                            cps.pop_front();
                        }
                    }
                }

                if cur_base > last_end && mid_checked {
                    if active {
                        let bytes = unsafe {
                            std::slice::from_raw_parts((w.as_ptr().add(span_start)) as *const u8, (idx - span_start) * 2)
                        };
                        if !sink.push_bytes(bytes, stop) { return Ok(false); }
                        active = false;
                    }
                    done_range = true;
                    break;
                }
            }
            if done_range || rewind_to.is_some() {
                break;
            }
            i = next;
        }

        if let Some(cp) = rewind_to {
            if cp.abs_byte >= chunk_init_byte {
                let target_wi = (cp.abs_byte - chunk_file_pos) / 2;
                if target_wi >= spatial_pos {
                    update_spatial_range(w, spatial_pos, target_wi, sensor_h, &mut last_y, &mut last_vb);
                } else {
                    last_y = chunk_init_y;
                    last_vb = chunk_init_vb;
                    update_spatial_range(w, chunk_init_wi, target_wi, sensor_h, &mut last_y, &mut last_vb);
                }
            } else {
                let mut base_entry = (start_byte, None, None);
                for &(cb, cy, cvb) in chunk_cps.iter().rev() {
                    if cb <= cp.abs_byte {
                        base_entry = (cb, cy, cvb);
                        break;
                    }
                }
                let (mut rpos, mut ry, mut rvb) = base_entry;
                while rpos < cp.abs_byte {
                    let want_r = (cp.abs_byte - rpos).min(scratch.len()) & !1usize;
                    if want_r < 2 {
                        break;
                    }
                    let got_r = read_at_loop(&f, &mut scratch[..want_r], spec.data_offset + rpos as u64).map_err(|e| e.to_string())? & !1usize;
                    if got_r < 2 {
                        break;
                    }
                    let rw = unsafe { std::slice::from_raw_parts(scratch.as_ptr() as *const u16, got_r / 2) };
                    update_spatial_range(rw, 0, rw.len(), sensor_h, &mut ry, &mut rvb);
                    rpos += got_r;
                }
                last_y = ry;
                last_vb = rvb;
            }
            while let Some(&(cb, _, _)) = chunk_cps.back() {
                if cb > cp.abs_byte {
                    chunk_cps.pop_back();
                } else {
                    break;
                }
            }
            if chunk_cps.back().map(|x| x.0) != Some(cp.abs_byte) {
                chunk_cps.push_back((cp.abs_byte, last_y, last_vb));
            }
            pos = cp.abs_byte;
            loops = cp.loops;
            prev = cp.hv;
            wi = seg_w0;
            continue;
        }

        if active && !done_range {
            let bytes = unsafe {
                std::slice::from_raw_parts((w.as_ptr().add(span_start)) as *const u8, (nw - span_start) * 2)
            };
            if !sink.push_bytes(bytes, stop) { return Ok(false); }
            emitted_tick = last_active_tick;
            update_spatial_range_fast(w, spatial_pos, nw, sensor_h, chunk_saw_vb, chunk_saw_v12, &mut last_y, &mut last_vb);
            chunk_cps.push_back((pos, last_y, last_vb));
            if let Some(first_cp) = cps.front() {
                while chunk_cps.len() > 2 && chunk_cps[1].0 <= first_cp.abs_byte {
                    chunk_cps.pop_front();
                }
            }
        } else if !active && !done_range {
            update_spatial_range_fast(w, spatial_pos, nw, sensor_h, chunk_saw_vb, chunk_saw_v12, &mut last_y, &mut last_vb);
            chunk_cps.clear();
            chunk_cps.push_back((pos, last_y, last_vb));
        }

        if done_range {
            break;
        }
    }

    if !found_th {
        send_fallback(sink, Fallback::NoTimeHigh.as_str());
        return Ok(false);
    }

    let rem = w_end.saturating_sub(seg_w0);
    if rem == 0 {
        if emit_eof_flag {
            if !sink.flush_one(file_idx, seg_w0, 0, seg_carry, shift, true, stop) {
                return Ok(false);
            }
        } else {
            sink.release_unused();
        }
    } else if !sink.flush_split(file_idx, seg_w0, rem, max_batch, seg_carry, shift, emit_eof_flag, stop) {
        return Ok(false);
    }
    sink.release_unused();
    Ok(mid_matched)
}

pub enum SparseTask {
    Whole(usize),
    HalfA {
        file_idx: usize,
        split: SplitInfo,
        hb_rx: Receiver<ReadySeg>,
    },
    HalfB {
        file_idx: usize,
        split: SplitInfo,
        hb_tx: Sender<ReadySeg>,
    },
}

#[allow(clippy::too_many_arguments)]
pub fn run_sparse_worker(
    _wid: usize,
    tasks: &Arc<Mutex<VecDeque<SparseTask>>>,
    files: &[FileSpec],
    window_us: i64,
    sensor_h: u32,
    max_batch: usize,
    seg_byte_target: usize,
    seg_byte_cap: usize,
    fp_ptrs: [usize; SP_BUFS],
    fp_syncs: [Arc<PinSlotSync>; SP_BUFS],
    fp_cap: usize,
    tx: &Sender<ReadySeg>,
    stop: &AtomicBool,
    scratch: &mut [u8],
) {
    let has_avx2 = {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };
    let mut parity = 0usize;
    loop {
        if stop.load(Ordering::Acquire) {
            return;
        }
        let task = {
            let mut q = tasks.lock().unwrap_or_else(|e| e.into_inner());
            q.pop_front()
        };
        let Some(task) = task else {
            return;
        };
        match task {
            SparseTask::Whole(fi) => {
                let spec = &files[fi];
                let mut sink = OutSink::Pinned {
                    fp_ptrs,
                    fp_syncs: std::array::from_fn(|k| Arc::clone(&fp_syncs[k])),
                    cap: fp_cap,
                    parity,
                    len: usize::MAX,
                    spill: Vec::new(),
                    spilled: false,
                    tx,
                };
                let res = filter_file_range(
                    fi, spec, window_us, sensor_h, max_batch, seg_byte_target, seg_byte_cap,
                    0, None, 0, spec.ends.len(), true, None, scratch, &mut sink, stop, has_avx2,
                );
                if let OutSink::Pinned { parity: p, .. } = sink {
                    parity = p;
                }
                if let Err(es) = res {
                    let _ = tx.send(ReadySeg {
                        file_idx: fi, w_first: 0, w_count: 0, carry_in: Evt3State::default(),
                        shift: 0, n_bytes: 0, storage: SegStorage::Owned(Vec::new()),
                        is_file_eof: true, fallback: None, io_err: Some(es),
                    });
                    return;
                }
            }
            SparseTask::HalfB { file_idx: fi, split, hb_tx } => {
                let spec = &files[fi];
                let mut sink = OutSink::VecSink { buf: Vec::with_capacity(seg_byte_target), tx: &hb_tx };
                let init = (split.mid_loops, split.mid_hv, split.shift, split.init_y, split.init_vb);
                let res = filter_file_range(
                    fi, spec, window_us, sensor_h, max_batch, seg_byte_target, seg_byte_cap,
                    split.mid_byte, Some(init), split.w_split, spec.ends.len(), true, None,
                    scratch, &mut sink, stop, has_avx2,
                );
                if let Err(es) = res {
                    let _ = hb_tx.send(ReadySeg {
                        file_idx: fi, w_first: split.w_split, w_count: 0, carry_in: Evt3State::default(),
                        shift: split.shift, n_bytes: 0, storage: SegStorage::Owned(Vec::new()),
                        is_file_eof: true, fallback: None, io_err: Some(es),
                    });
                }
            }
            SparseTask::HalfA { file_idx: fi, split, hb_rx } => {
                let spec = &files[fi];
                let mut sink = OutSink::Pinned {
                    fp_ptrs,
                    fp_syncs: std::array::from_fn(|k| Arc::clone(&fp_syncs[k])),
                    cap: fp_cap,
                    parity,
                    len: usize::MAX,
                    spill: Vec::new(),
                    spilled: false,
                    tx,
                };
                let res = filter_file_range(
                    fi, spec, window_us, sensor_h, max_batch, seg_byte_target, seg_byte_cap,
                    0, None, 0, split.w_split, false,
                    Some((split.mid_byte, split.mid_loops, split.mid_hv)),
                    scratch, &mut sink, stop, has_avx2,
                );
                if let OutSink::Pinned { parity: p, .. } = sink {
                    parity = p;
                }
                match res {
                    Err(es) => {
                        let _ = tx.send(ReadySeg {
                            file_idx: fi, w_first: 0, w_count: 0, carry_in: Evt3State::default(),
                            shift: 0, n_bytes: 0, storage: SegStorage::Owned(Vec::new()),
                            is_file_eof: true, fallback: None, io_err: Some(es),
                        });
                        return;
                    }
                    Ok(true) => {
                        for mut seg in hb_rx {
                            if stop.load(Ordering::Acquire) {
                                return;
                            }
                            if seg.n_bytes > 0 && seg.n_bytes <= fp_cap {
                                if let SegStorage::Owned(ref v) = seg.storage {
                                    if !OutSink::acquire_pinned(&fp_syncs[parity], stop) {
                                        return;
                                    }
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(v.as_ptr(), fp_ptrs[parity] as *mut u8, v.len());
                                    }
                                    seg.storage = SegStorage::Pinned {
                                        ptr: fp_ptrs[parity],
                                        sync: Arc::clone(&fp_syncs[parity]),
                                    };
                                    parity = (parity + 1) % SP_BUFS;
                                }
                            }
                            if tx.send(seg).is_err() {
                                return;
                            }
                        }
                    }
                    Ok(false) => {
                        drop(hb_rx);
                        if stop.load(Ordering::Acquire) {
                            return;
                        }
                        let mut sink2 = OutSink::Pinned {
                            fp_ptrs,
                            fp_syncs: std::array::from_fn(|k| Arc::clone(&fp_syncs[k])),
                            cap: fp_cap,
                            parity,
                            len: usize::MAX,
                            spill: Vec::new(),
                            spilled: false,
                            tx,
                        };
                        let _ = filter_file_range(
                            fi, spec, window_us, sensor_h, max_batch, seg_byte_target, seg_byte_cap,
                            0, None, split.w_split, spec.ends.len(), true, None,
                            scratch, &mut sink2, stop, has_avx2,
                        );
                        if let OutSink::Pinned { parity: p, .. } = sink2 {
                            parity = p;
                        }
                    }
                }
            }
        }
    }
}

pub fn build_sparse_tasks(files: &[FileSpec], window_us: i64, sensor_h: u32, n_workers: usize) -> VecDeque<SparseTask> {
    let mut order: Vec<usize> = (0..files.len()).collect();
    order.sort_by(|&a, &b| files[b].data_bytes.cmp(&files[a].data_bytes));
    let has_avx2 = {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };
    let mut q = VecDeque::with_capacity(files.len() + 12);
    let max_splits = if n_workers >= 4 { (n_workers / 2).min(2) } else { 0 };
    let mut splits_used = 0usize;
    for fi in order {
        if splits_used < max_splits && files[fi].data_bytes >= SPARSE_SPLIT_MIN_BYTES {
            if let Some(sp) = probe_file_split(&files[fi], window_us, sensor_h, has_avx2) {
                let (hb_tx, hb_rx) = mpsc::channel::<ReadySeg>();
                let sp_b = SplitInfo {
                    mid_byte: sp.mid_byte,
                    mid_loops: sp.mid_loops,
                    mid_hv: sp.mid_hv,
                    shift: sp.shift,
                    w_split: sp.w_split,
                    init_y: sp.init_y,
                    init_vb: sp.init_vb,
                };
                q.push_back(SparseTask::HalfB { file_idx: fi, split: sp_b, hb_tx });
                q.push_back(SparseTask::HalfA { file_idx: fi, split: sp, hb_rx });
                splits_used += 1;
                continue;
            }
        }
        q.push_back(SparseTask::Whole(fi));
    }
    if q.len() >= 12 {
        for _ in 0..2 {
            let pick = (q.len() * 3) / 4;
            if let Some(t) = q.remove(pick) {
                q.push_front(t);
            }
        }
    }
    q
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filter_words(
        words: &[u16],
        ends: Vec<i64>,
        has_avx2: bool,
    ) -> (Result<bool, String>, Vec<ReadySeg>) {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("evt3-{}-{unique}.raw", std::process::id()));
        let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        std::fs::write(&path, &bytes).unwrap();
        let spec = FileSpec {
            path: path.to_str().unwrap().into(),
            data_offset: 0,
            data_bytes: bytes.len() as u64,
            ends,
        };
        let (tx, rx) = mpsc::channel();
        let mut sink = OutSink::VecSink { buf: Vec::new(), tx: &tx };
        let result = filter_file_range(
            0, &spec, 300, 240, 1, 12 << 20, 12 << 20, 0, None, 0,
            spec.ends.len(), true, None, &mut vec![0; SPARSE_READ_CAP], &mut sink,
            &AtomicBool::new(false), has_avx2,
        );
        std::fs::remove_file(path).unwrap();
        (result, rx.try_iter().collect())
    }

    #[test]
    fn scalar_sparse_scan_preserves_the_second_time_high() {
        let mut words = vec![0x8000, 0x8001, 0x60c8, 0x0000, 0x2801];
        words.resize(30, 0x60c8);
        words.push(0x8002);
        let (result, rows) = filter_words(&words, vec![4500], false);
        assert!(result.unwrap());
        assert!(rows.last().unwrap().is_file_eof);
        let rows: Vec<_> = rows.iter().filter(|row| row.w_count != 0).collect();
        assert_eq!(rows.len(), 1);
        let row = rows[0];
        assert_eq!((row.w_first, row.w_count, row.n_bytes), (0, 1, 58));
        let SegStorage::Owned(bytes) = &row.storage else { panic!("expected owned bytes") };
        assert_eq!(bytes, &words[1..30].iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>());
    }

    #[test]
    fn sparse_scan_rejects_late_time_high_regression_before_output() {
        let words = [0x8000, 0x8001, 0x60c8, 0x0000, 0x2801, 0x8002, 0x8001];
        let mut modes = vec![false];
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            modes.push(true);
        }
        for has_avx2 in modes {
            let (result, rows) = filter_words(&words, vec![4500, 20000], has_avx2);
            assert!(result.unwrap_err().contains(Fallback::TimeHighOrder.as_str()));
            assert!(rows.is_empty());
        }
    }
}
