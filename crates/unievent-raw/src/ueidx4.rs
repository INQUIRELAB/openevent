use crate::{RawError, RawReader};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;
use unievent_evt::evt3_exact::{Cols, State, SLACK, THETA};
use unievent_evt::evt3_win::{
    boundary_bytes, build_rows_chunk_ex, decode_window_chunk, lookback_state, scan_highs_bytes,
    seek_t0, start_bytes, FineRow,
};
use unievent_evt::{EvtFormat, TimeBase};

pub const UEIDX4_MAGIC: &[u8; 8] = b"UEIDX4\0\x01";
pub const UEIDX5_MAGIC: &[u8; 8] = b"UEIDX5\0\x01";
pub const UEIDX4_HDR_LEN: usize = 128;
pub const UEIDX4_DEFAULT_STEP: u32 = 16384;
pub const UEIDX5_DEFAULT_STEP: u32 = 8192;
pub const UEIDX5_MS_STEP_US: u32 = 1000;
pub const UEIDX4_TOP_STRIDE: u32 = 256;
const HUGE_THRESHOLD: usize = 2 << 20;
const PAR_MIN_WORDS: usize = 4_194_304;
const PIPE_CHUNK_BYTES: usize = 2 << 20;

pub fn ueidx4_path(raw: &Path) -> PathBuf {
    let mut s = raw.as_os_str().to_owned();
    s.push(".ueidx4");
    s.into()
}

pub fn ueidx5_path(raw: &Path) -> PathBuf {
    let mut s = raw.as_os_str().to_owned();
    s.push(".ueidx5");
    s.into()
}

pub fn header_fp128(head: &[u8]) -> (u64, u64) {
    let d = Sha256::digest(head);
    let lo = u64::from_le_bytes(d[0..8].try_into().unwrap());
    let hi = u64::from_le_bytes(d[8..16].try_into().unwrap());
    (lo, hi)
}

#[cfg(target_os = "linux")]
pub fn available_cpus() -> usize {
    unsafe {
        let mut set: libc::cpu_set_t = core::mem::zeroed();
        if libc::sched_getaffinity(0, core::mem::size_of::<libc::cpu_set_t>(), &mut set) == 0 {
            let n = libc::CPU_COUNT(&set) as usize;
            if n > 0 {
                return n;
            }
        }
    }
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

#[cfg(not(target_os = "linux"))]
pub fn available_cpus() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

fn allow_win_par() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("UE_WIN_PAR").ok().as_deref() != Some("0"))
}

#[cfg(target_os = "linux")]
fn is_remote_fd(file: &File) -> bool {
    unsafe {
        let mut st: libc::statfs = core::mem::zeroed();
        if libc::fstatfs(file.as_raw_fd(), &mut st) != 0 {
            return false;
        }
        let ft = st.f_type as u64;
        ft == 0xFF534D42 || ft == 0xFE534D42 || ft == 0x6969 || ft == 0x65735546 || ft == 0x517B
    }
}

#[cfg(not(target_os = "linux"))]
fn is_remote_fd(_file: &File) -> bool {
    false
}

pub struct MmapRo {
    ptr: *const u8,
    len: usize,
}

unsafe impl Send for MmapRo {}
unsafe impl Sync for MmapRo {}

impl MmapRo {
    pub fn open(file: &File, len: u64) -> Result<Self, String> {
        let sz = usize::try_from(len).map_err(|_| "file too large to map".to_string())?;
        if sz == 0 {
            return Ok(Self { ptr: core::ptr::NonNull::<u8>::dangling().as_ptr(), len: 0 });
        }
        let p = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                sz,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(format!("mmap failed: {}", std::io::Error::last_os_error()));
        }
        Ok(Self { ptr: p as *const u8, len: sz })
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    pub fn advise_random(&self) {
        if self.len > 0 {
            unsafe {
                libc::madvise(self.ptr as *mut libc::c_void, self.len, libc::MADV_RANDOM);
            }
        }
    }

    pub fn advise_willneed(&self, off: usize, len: usize) {
        if self.len == 0 || len == 0 || off >= self.len {
            return;
        }
        let end = off.saturating_add(len).min(self.len);
        let page_off = off & !4095usize;
        let span = end - page_off;
        if span > 0 {
            unsafe {
                libc::madvise(self.ptr.add(page_off) as *mut libc::c_void, span, libc::MADV_WILLNEED);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[inline(always)]
    pub fn is_range_resident(&self, off: usize, len: usize) -> bool {
        if self.len == 0 || len == 0 || off >= self.len {
            return true;
        }
        let end = off.saturating_add(len).min(self.len);
        let p0 = off & !4095usize;
        let mut v = 0u8;
        let rc = unsafe { libc::mincore(self.ptr.add(p0) as *mut libc::c_void, 4096, &mut v) };
        if rc != 0 || (v & 1) == 0 {
            return false;
        }
        let p_end = end.saturating_sub(1) & !4095usize;
        if p_end != p0 {
            let mut ve = 0u8;
            let rce = unsafe { libc::mincore(self.ptr.add(p_end) as *mut libc::c_void, 4096, &mut ve) };
            if rce != 0 || (ve & 1) == 0 {
                return false;
            }
        }
        if len > (256 << 10) {
            let p_mid = ((off + end) >> 1) & !4095usize;
            let mut vm = 0u8;
            let rcm = unsafe { libc::mincore(self.ptr.add(p_mid) as *mut libc::c_void, 4096, &mut vm) };
            if rcm != 0 || (vm & 1) == 0 {
                return false;
            }
        }
        true
    }

    #[cfg(not(target_os = "linux"))]
    pub fn is_range_resident(&self, _off: usize, _len: usize) -> bool {
        false
    }
}

impl Drop for MmapRo {
    fn drop(&mut self) {
        if self.len > 0 {
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn thp_force_enable() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| std::env::var("UE_THP").ok().as_deref() == Some("1"))
}

struct RawPoolSlot {
    ptr: *mut u8,
    cap_bytes: usize,
    mmap_bytes: usize,
}

unsafe impl Send for RawPoolSlot {}

impl RawPoolSlot {
    fn alloc_raw(bytes: usize) -> Self {
        let need = bytes.max(64);
        if need >= HUGE_THRESHOLD {
            let map_len = (need + 4095) & !4095;
            let p = unsafe {
                libc::mmap(
                    core::ptr::null_mut(),
                    map_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if p != libc::MAP_FAILED {
                #[cfg(target_os = "linux")]
                unsafe {
                    if thp_force_enable() {
                        libc::madvise(p, map_len, libc::MADV_HUGEPAGE);
                    } else {
                        libc::madvise(p, map_len, libc::MADV_NOHUGEPAGE);
                    }
                }
                return Self { ptr: p as *mut u8, cap_bytes: map_len, mmap_bytes: map_len };
            }
        }
        let layout = std::alloc::Layout::from_size_align(need, 64).unwrap();
        let p = unsafe { std::alloc::alloc(layout) };
        if p.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Self { ptr: p, cap_bytes: need, mmap_bytes: 0 }
    }

    fn free_raw(self) {
        if self.ptr.is_null() || self.cap_bytes == 0 {
            return;
        }
        if self.mmap_bytes > 0 {
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.mmap_bytes);
            }
        } else {
            let layout = std::alloc::Layout::from_size_align(self.cap_bytes, 64).unwrap();
            unsafe {
                std::alloc::dealloc(self.ptr, layout);
            }
        }
    }
}

struct BytePool {
    pid: u32,
    slots: Mutex<Vec<RawPoolSlot>>,
}

impl BytePool {
    fn global() -> &'static Self {
        static P: OnceLock<BytePool> = OnceLock::new();
        P.get_or_init(|| BytePool {
            pid: std::process::id(),
            slots: Mutex::new(Vec::with_capacity(96)),
        })
    }

    fn take(&self, bytes: usize) -> RawPoolSlot {
        if std::process::id() != self.pid {
            return RawPoolSlot::alloc_raw(bytes);
        }
        let mut g = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let mut best_i: Option<usize> = None;
        let mut best_cap = usize::MAX;
        for (i, s) in g.iter().enumerate() {
            if s.cap_bytes >= bytes && s.cap_bytes < best_cap {
                best_cap = s.cap_bytes;
                best_i = Some(i);
            }
        }
        if let Some(i) = best_i {
            return g.swap_remove(i);
        }
        drop(g);
        RawPoolSlot::alloc_raw(bytes)
    }

    fn give(&self, slot: RawPoolSlot) {
        if std::process::id() != self.pid || slot.cap_bytes == 0 || slot.cap_bytes > (1024 << 20) {
            slot.free_raw();
            return;
        }
        let mut g = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        if g.len() < 96 {
            g.push(slot);
        } else {
            let mut small_i = 0usize;
            for i in 1..g.len() {
                if g[i].cap_bytes < g[small_i].cap_bytes {
                    small_i = i;
                }
            }
            if slot.cap_bytes > g[small_i].cap_bytes {
                let evicted = core::mem::replace(&mut g[small_i], slot);
                drop(g);
                evicted.free_raw();
            } else {
                drop(g);
                slot.free_raw();
            }
        }
    }
}

pub struct HugeBuf<T: Copy> {
    ptr: *mut T,
    len: usize,
    cap: usize,
    cap_bytes: usize,
    mmap_bytes: usize,
}

unsafe impl<T: Copy + Send> Send for HugeBuf<T> {}
unsafe impl<T: Copy + Sync> Sync for HugeBuf<T> {}

impl<T: Copy> HugeBuf<T> {
    pub fn empty() -> Self {
        Self {
            ptr: core::ptr::NonNull::<T>::dangling().as_ptr(),
            len: 0,
            cap: 0,
            cap_bytes: 0,
            mmap_bytes: 0,
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        if cap == 0 {
            return Self::empty();
        }
        let bytes = cap.checked_mul(core::mem::size_of::<T>()).unwrap();
        let slot = BytePool::global().take(bytes);
        Self {
            ptr: slot.ptr as *mut T,
            len: 0,
            cap: slot.cap_bytes / core::mem::size_of::<T>(),
            cap_bytes: slot.cap_bytes,
            mmap_bytes: slot.mmap_bytes,
        }
    }

    #[inline(always)]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    #[inline(always)]
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[inline(always)]
    pub unsafe fn set_len(&mut self, n: usize) {
        debug_assert!(n <= self.cap);
        self.len = n;
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    pub fn ensure_cap(&mut self, want: usize) {
        if self.cap >= want {
            return;
        }
        let new_cap = want.max(self.cap.saturating_mul(2)).max(4096);
        let mut nb = Self::with_capacity(new_cap);
        if self.len > 0 {
            unsafe {
                core::ptr::copy_nonoverlapping(self.ptr, nb.ptr, self.len);
                nb.set_len(self.len);
            }
        }
        *self = nb;
    }

    pub fn reserve_fresh(&mut self, want: usize) {
        self.len = 0;
        if self.cap >= want {
            return;
        }
        let new_cap = want.max(self.cap.saturating_mul(2)).max(4096);
        *self = Self::with_capacity(new_cap);
    }
}

impl<T: Copy> Drop for HugeBuf<T> {
    fn drop(&mut self) {
        if self.cap_bytes > 0 {
            let slot = RawPoolSlot {
                ptr: self.ptr as *mut u8,
                cap_bytes: self.cap_bytes,
                mmap_bytes: self.mmap_bytes,
            };
            self.cap_bytes = 0;
            self.cap = 0;
            self.len = 0;
            BytePool::global().give(slot);
        }
    }
}

pub struct WinCols {
    pub x: HugeBuf<u16>,
    pub y: HugeBuf<u16>,
    pub p: HugeBuf<u8>,
    pub t: HugeBuf<i64>,
}

pub struct WinView<'a> {
    pub x: &'a [u16],
    pub y: &'a [u16],
    pub p: &'a [u8],
    pub t: &'a [i64],
}

impl<'a> WinView<'a> {
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.t.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }
}

pub struct WinArena {
    pub cols: WinCols,
}

impl WinArena {
    pub fn new() -> Self {
        Self { cols: WinCols::empty() }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self { cols: WinCols::with_capacity(cap) }
    }

    #[inline(always)]
    pub fn view(&self) -> WinView<'_> {
        WinView {
            x: self.cols.x.as_slice(),
            y: self.cols.y.as_slice(),
            p: self.cols.p.as_slice(),
            t: self.cols.t.as_slice(),
        }
    }
}

impl Default for WinArena {
    fn default() -> Self {
        Self::new()
    }
}

impl WinCols {
    #[inline(always)]
    pub fn min_cap(&self) -> usize {
        self.x.capacity().min(self.y.capacity()).min(self.p.capacity()).min(self.t.capacity())
    }

    pub fn empty() -> Self {
        Self {
            x: HugeBuf::empty(),
            y: HugeBuf::empty(),
            p: HugeBuf::empty(),
            t: HugeBuf::empty(),
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            x: HugeBuf::with_capacity(cap),
            y: HugeBuf::with_capacity(cap),
            p: HugeBuf::with_capacity(cap),
            t: HugeBuf::with_capacity(cap),
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.t.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }

    pub fn ensure_cap(&mut self, want: usize) {
        self.x.ensure_cap(want);
        self.y.ensure_cap(want);
        self.p.ensure_cap(want);
        self.t.ensure_cap(want);
    }

    pub fn reserve_fresh(&mut self, want: usize) {
        self.x.reserve_fresh(want);
        self.y.reserve_fresh(want);
        self.p.reserve_fresh(want);
        self.t.reserve_fresh(want);
    }

    #[inline(always)]
    pub unsafe fn set_len(&mut self, n: usize) {
        self.x.set_len(n);
        self.y.set_len(n);
        self.p.set_len(n);
        self.t.set_len(n);
    }

    #[inline(always)]
    pub fn as_view(&self) -> WinView<'_> {
        WinView {
            x: self.x.as_slice(),
            y: self.y.as_slice(),
            p: self.p.as_slice(),
            t: self.t.as_slice(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WinProfile {
    pub idx_us: f64,
    pub io_us: f64,
    pub seek_us: f64,
    pub alloc_us: f64,
    pub dec_us: f64,
    pub raw_bytes: usize,
    pub skipped_bytes: usize,
    pub events: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct UeIdx4Meta {
    pub flags: u64,
    pub raw_file_len: u64,
    pub header_bytes: u64,
    pub payload_bytes: u64,
    pub total_events: u64,
    pub t_first: i64,
    pub t_last: i64,
    pub shift: i64,
    pub n_rows: u64,
    pub width: u32,
    pub height: u32,
    pub step_bytes: u32,
    pub top_stride: u32,
    pub top_offset: u64,
    pub rows_offset: u64,
    pub header_fp: (u64, u64),
}

impl UeIdx4Meta {
    pub fn absolute(&self) -> bool {
        self.flags & 1 != 0
    }
    pub fn monotone(&self) -> bool {
        self.flags & 2 != 0
    }
    pub fn has_span(&self) -> bool {
        self.flags & 4 != 0
    }
    pub fn clock_ok(&self) -> bool {
        self.flags & 8 != 0
    }
    pub fn is_v5(&self) -> bool {
        self.flags & 16 != 0
    }

    fn encode(&self, magic: &[u8; 8]) -> [u8; UEIDX4_HDR_LEN] {
        let mut b = [0u8; UEIDX4_HDR_LEN];
        b[0..8].copy_from_slice(magic);
        b[8..16].copy_from_slice(&self.flags.to_le_bytes());
        b[16..24].copy_from_slice(&self.raw_file_len.to_le_bytes());
        b[24..32].copy_from_slice(&self.header_bytes.to_le_bytes());
        b[32..40].copy_from_slice(&self.payload_bytes.to_le_bytes());
        b[40..48].copy_from_slice(&self.total_events.to_le_bytes());
        b[48..56].copy_from_slice(&self.t_first.to_le_bytes());
        b[56..64].copy_from_slice(&self.t_last.to_le_bytes());
        b[64..72].copy_from_slice(&self.shift.to_le_bytes());
        b[72..80].copy_from_slice(&self.n_rows.to_le_bytes());
        b[80..84].copy_from_slice(&self.width.to_le_bytes());
        b[84..88].copy_from_slice(&self.height.to_le_bytes());
        b[88..92].copy_from_slice(&self.step_bytes.to_le_bytes());
        b[92..96].copy_from_slice(&self.top_stride.to_le_bytes());
        b[96..104].copy_from_slice(&self.top_offset.to_le_bytes());
        b[104..112].copy_from_slice(&self.rows_offset.to_le_bytes());
        b[112..120].copy_from_slice(&self.header_fp.0.to_le_bytes());
        b[120..128].copy_from_slice(&self.header_fp.1.to_le_bytes());
        b
    }

    fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < UEIDX4_HDR_LEN {
            return None;
        }
        let is_v4 = &b[0..8] == UEIDX4_MAGIC;
        let is_v5 = &b[0..8] == UEIDX5_MAGIC;
        if !is_v4 && !is_v5 {
            return None;
        }
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let mut flags = u64_at(8);
        if is_v5 {
            flags |= 16;
        }
        Some(Self {
            flags,
            raw_file_len: u64_at(16),
            header_bytes: u64_at(24),
            payload_bytes: u64_at(32),
            total_events: u64_at(40),
            t_first: u64_at(48) as i64,
            t_last: u64_at(56) as i64,
            shift: u64_at(64) as i64,
            n_rows: u64_at(72),
            width: u32_at(80),
            height: u32_at(84),
            step_bytes: u32_at(88),
            top_stride: u32_at(92),
            top_offset: u64_at(96),
            rows_offset: u64_at(104),
            header_fp: (u64_at(112), u64_at(120)),
        })
    }
}

pub fn build_ueidx4(
    raw_path: &Path,
    out_path: &Path,
    tb: TimeBase,
    step_bytes: u32,
    workers: usize,
) -> Result<UeIdx4Meta, RawError> {
    build_index_inner(raw_path, out_path, tb, step_bytes, workers, false, 0)
}

pub fn build_ueidx5(
    raw_path: &Path,
    out_path: &Path,
    tb: TimeBase,
    step_bytes: u32,
    workers: usize,
) -> Result<UeIdx4Meta, RawError> {
    build_index_inner(raw_path, out_path, tb, step_bytes, workers, true, UEIDX5_MS_STEP_US)
}

fn build_index_inner(
    raw_path: &Path,
    out_path: &Path,
    tb: TimeBase,
    step_bytes: u32,
    workers: usize,
    v5: bool,
    ms_step_us: u32,
) -> Result<UeIdx4Meta, RawError> {
    let rd = RawReader::open_with(raw_path, tb)?;
    if rd.spec.format != EvtFormat::Evt3 {
        return Err(RawError::UnsupportedFormat("UEIDX supports EVT3 only".into()));
    }
    let geo = rd.spec.geometry.ok_or_else(|| RawError::BadHeader("missing geometry".into()))?;
    let header_bytes = rd.header.header_bytes;
    drop(rd);

    let rf = File::open(raw_path)?;
    let raw_file_len = rf.metadata()?.len();
    let payload_bytes = raw_file_len.saturating_sub(header_bytes);
    let raw_map = MmapRo::open(&rf, raw_file_len).map_err(|e| RawError::Io(std::io::Error::other(e)))?;
    let all_bytes = raw_map.as_slice();
    let header_fp = header_fp128(&all_bytes[..header_bytes as usize]);
    let payload = &all_bytes[header_bytes as usize..];
    let n_words = payload.len() >> 1;
    let step_b = step_bytes.max(1024) & !1;
    let step_w = (step_b as usize) >> 1;
    let nt = if workers == 0 { available_cpus().min(32).max(1) } else { workers };
    let ms_step_u64 = if v5 { ms_step_us.max(100) as u64 } else { 0 };

    let (p0, s0, fth_shift) = match start_bytes(payload) {
        Some(v) => v,
        None => {
            let meta = UeIdx4Meta {
                flags: (tb == TimeBase::Absolute) as u64 | 2 | 8 | ((v5 as u64) << 4),
                raw_file_len,
                header_bytes,
                payload_bytes,
                total_events: 0,
                t_first: 0,
                t_last: 0,
                shift: 0,
                n_rows: 0,
                width: geo.width as u32,
                height: geo.height as u32,
                step_bytes: step_b,
                top_stride: if v5 { ms_step_u64 as u32 } else { UEIDX4_TOP_STRIDE },
                top_offset: UEIDX4_HDR_LEN as u64,
                rows_offset: 4096,
                header_fp,
            };
            let magic = if v5 { UEIDX5_MAGIC } else { UEIDX4_MAGIC };
            write_index_file(out_path, magic, &meta, &[], &[])?;
            return Ok(meta);
        }
    };
    let shift = if tb == TimeBase::Absolute { 0 } else { fth_shift };

    let mut bounds = vec![p0];
    if nt > 1 && n_words.saturating_sub(p0) >= (2 << 20) {
        let macro_words = (n_words.saturating_sub(p0) / (nt * 2).max(1)).max(1 << 20);
        let mut cur = p0 + macro_words;
        while cur + 1024 < n_words {
            let mut j = cur;
            while j < n_words && !boundary_bytes(payload, j) {
                j += 1;
            }
            if j < n_words {
                bounds.push(j);
                cur = j + macro_words;
            } else {
                break;
            }
        }
    }
    bounds.push(n_words);
    let m = bounds.len() - 1;

    let (mut clock_ok, mut entries, mut chunks) = if m > 1 && nt > 1 {
        let highs: Vec<_> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..m)
                .map(|i| {
                    let (lo, hi) = (bounds[i], bounds[i + 1]);
                    sc.spawn(move || scan_highs_bytes(payload, lo, hi))
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut entry_loops = vec![0u64; m];
        let mut entry_hi = vec![0u32; m];
        let mut cur_loops = s0.t >> 24;
        let mut cur_hi = ((s0.t >> 12) & 0xFFF) as u32;
        let mut ok = true;
        for i in 0..m {
            entry_loops[i] = cur_loops;
            entry_hi[i] = cur_hi;
            let hs = highs[i];
            if hs.bad > 0 || hs.max_adv > 4096 - THETA {
                ok = false;
            }
            if let Some(f) = hs.first {
                if f != cur_hi {
                    let wrap = cur_hi >= THETA + f;
                    let adv = if wrap {
                        f + 4096 - cur_hi
                    } else if f >= cur_hi {
                        f - cur_hi
                    } else {
                        ok = false;
                        0
                    };
                    if adv > 4096 - THETA {
                        ok = false;
                    }
                    cur_loops += wrap as u64;
                }
                cur_loops += hs.wraps;
                cur_hi = hs.last;
            }
        }
        let entries: Vec<State> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..m)
                .map(|i| {
                    let j = bounds[i];
                    let lp = entry_loops[i];
                    let hi = entry_hi[i];
                    sc.spawn(move || {
                        if i == 0 {
                            s0
                        } else {
                            lookback_state(payload, p0, s0, j, lp, hi, geo.width as u32, geo.height as u32)
                        }
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let chunks: Vec<_> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..m)
                .map(|i| {
                    let (lo, hi) = (bounds[i], bounds[i + 1]);
                    let e = entries[i];
                    sc.spawn(move || {
                        build_rows_chunk_ex(payload, lo, hi, e, step_w, ms_step_u64, shift, geo.width as u32, geo.height as u32)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        (ok, entries, chunks)
    } else {
        let c = build_rows_chunk_ex(payload, bounds[0], bounds[1], s0, step_w, ms_step_u64, shift, geo.width as u32, geo.height as u32);
        let ok = c.clock.hypothesis_holds();
        (ok, vec![s0], vec![c])
    };

    for i in 0..m.saturating_sub(1) {
        if chunks[i].exit != entries[i + 1] {
            let e = chunks[i].exit;
            entries[i + 1] = e;
            chunks[i + 1] = build_rows_chunk_ex(
                payload,
                bounds[i + 1],
                bounds[i + 2],
                e,
                step_w,
                ms_step_u64,
                shift,
                geo.width as u32,
                geo.height as u32,
            );
        }
    }

    let total_rows: usize = 1 + chunks.iter().map(|c| c.rows.len() + 1).sum::<usize>();
    let mut rows = Vec::with_capacity(total_rows);
    rows.push(FineRow::pack(p0 as u64, s0, true));
    let mut total_events = 0u64;
    let mut t_min = i64::MAX;
    let mut t_max = i64::MIN;
    let mut mono = true;
    let mut prev_chunk_last = i64::MIN;
    for (i, c) in chunks.into_iter().enumerate() {
        if i > 0 {
            let entry_st = if rows.last().map_or(true, |r| r.word_off() as usize != bounds[i]) {
                Some(FineRow::pack(bounds[i] as u64, entries[i], !v5))
            } else {
                None
            };
            if let Some(r) = entry_st {
                if r.t_state >= rows.last().unwrap().t_state {
                    rows.push(r);
                }
            }
        }
        rows.extend(c.rows);
        total_events += c.events;
        if c.events > 0 {
            t_min = t_min.min(c.t_min);
            t_max = t_max.max(c.t_max);
            if let Some(fe) = c.first_ev_t {
                mono &= fe >= prev_chunk_last;
            }
            if let Some(le) = c.last_ev_t {
                prev_chunk_last = le;
            }
        }
        mono &= c.mono;
        if !c.clock.hypothesis_holds() {
            clock_ok = false;
        }
    }
    for w in rows.windows(2) {
        if w[1].t_state < w[0].t_state {
            mono = false;
        }
    }
    if shift != 0 {
        for r in &mut rows {
            r.t_state = r.t_state.wrapping_sub(shift);
        }
    }

    let has_span = total_events > 0;
    let t_first = if has_span { t_min.wrapping_sub(shift) } else { 0 };
    let t_last = if has_span { t_max.wrapping_sub(shift) } else { 0 };
    let flags = (tb == TimeBase::Absolute) as u64
        | ((mono as u64) << 1)
        | ((has_span as u64) << 2)
        | ((clock_ok as u64) << 3)
        | ((v5 as u64) << 4);

    if v5 {
        let ms_step_i64 = ms_step_u64 as i64;
        let ms_dir_bytes = if has_span && mono && rows.len() <= u32::MAX as usize {
            let ms_base = t_first.div_euclid(ms_step_i64);
            let ms_end = t_last.div_euclid(ms_step_i64);
            let n_ms = (ms_end - ms_base + 1).max(1) as usize;
            let mut dir = Vec::<u32>::with_capacity(n_ms + 1);
            let mut r = 0usize;
            for k in 0..=n_ms {
                let target = (ms_base + k as i64) * ms_step_i64;
                while r < rows.len() && rows[r].t_state < target {
                    r += 1;
                }
                dir.push(r as u32);
            }
            let mut bytes = Vec::with_capacity(dir.len() * 4);
            for d in dir {
                bytes.extend_from_slice(&d.to_le_bytes());
            }
            bytes
        } else {
            Vec::new()
        };
        let dir_end = UEIDX4_HDR_LEN + ms_dir_bytes.len();
        let rows_offset = ((dir_end + 4095) & !4095) as u64;
        let meta = UeIdx4Meta {
            flags,
            raw_file_len,
            header_bytes,
            payload_bytes,
            total_events,
            t_first,
            t_last,
            shift,
            n_rows: rows.len() as u64,
            width: geo.width as u32,
            height: geo.height as u32,
            step_bytes: step_b,
            top_stride: ms_step_u64 as u32,
            top_offset: UEIDX4_HDR_LEN as u64,
            rows_offset,
            header_fp,
        };
        write_index_file(out_path, UEIDX5_MAGIC, &meta, &ms_dir_bytes, &rows)?;
        return Ok(meta);
    }

    let top_stride = UEIDX4_TOP_STRIDE;
    let n_top = rows.len().div_ceil(top_stride as usize);
    let mut top_bytes = Vec::with_capacity(n_top * 8);
    for i in (0..rows.len()).step_by(top_stride as usize) {
        top_bytes.extend_from_slice(&rows[i].t_state.to_le_bytes());
    }
    let top_end = UEIDX4_HDR_LEN + top_bytes.len();
    let rows_offset = ((top_end + 4095) & !4095) as u64;
    let meta = UeIdx4Meta {
        flags,
        raw_file_len,
        header_bytes,
        payload_bytes,
        total_events,
        t_first,
        t_last,
        shift,
        n_rows: rows.len() as u64,
        width: geo.width as u32,
        height: geo.height as u32,
        step_bytes: step_b,
        top_stride,
        top_offset: UEIDX4_HDR_LEN as u64,
        rows_offset,
        header_fp,
    };
    write_index_file(out_path, UEIDX4_MAGIC, &meta, &top_bytes, &rows)?;
    Ok(meta)
}

fn write_index_file(out_path: &Path, magic: &[u8; 8], meta: &UeIdx4Meta, dir_bytes: &[u8], rows: &[FineRow]) -> Result<(), RawError> {
    if let Some(dir) = out_path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let mut tmp = out_path.as_os_str().to_owned();
    tmp.push(format!(".{}.tmp", std::process::id()));
    let tmp_p = PathBuf::from(tmp);
    {
        let mut f = File::create(&tmp_p)?;
        let hdr = meta.encode(magic);
        f.write_all(&hdr)?;
        if !dir_bytes.is_empty() {
            f.write_all(dir_bytes)?;
        }
        let written = UEIDX4_HDR_LEN + dir_bytes.len();
        let pad = (meta.rows_offset as usize).saturating_sub(written);
        if pad > 0 {
            let zeros = vec![0u8; pad];
            f.write_all(&zeros)?;
        }
        let row_bytes = unsafe { core::slice::from_raw_parts(rows.as_ptr() as *const u8, rows.len() * 16) };
        f.write_all(row_bytes)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp_p, out_path)?;
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawIoMode {
    Mmap,
    MmapWillneed,
    Pread,
    Pipe,
    Auto,
}

impl RawIoMode {
    pub fn from_env() -> Self {
        match std::env::var("UE_RAW_IO").ok().as_deref() {
            Some("mmap") => Self::Mmap,
            Some("mmap_wn") => Self::MmapWillneed,
            Some("pread") => Self::Pread,
            Some("pipe") => Self::Pipe,
            _ => Self::Auto,
        }
    }
}

pub struct UeIdx4Reader {
    pub meta: UeIdx4Meta,
    pub raw_file: File,
    idx_file: File,
    raw_map: Option<MmapRo>,
    idx_map: Option<MmapRo>,
    top: Vec<i64>,
    ms_base: i64,
    n_ms: usize,
    io_mode: RawIoMode,
    is_remote: bool,
}

impl UeIdx4Reader {
    pub fn open_auto(raw_path: &Path, tb: TimeBase) -> Result<Self, String> {
        let p5 = ueidx5_path(raw_path);
        if p5.exists() {
            return Self::open(raw_path, &p5, tb);
        }
        let p4 = ueidx4_path(raw_path);
        Self::open(raw_path, &p4, tb)
    }

    pub fn open(raw_path: &Path, idx_path: &Path, tb: TimeBase) -> Result<Self, String> {
        let idx_file = File::open(idx_path).map_err(|e| format!("open idx: {e}"))?;
        let idx_len = idx_file.metadata().map_err(|e| format!("stat idx: {e}"))?.len();
        if idx_len < UEIDX4_HDR_LEN as u64 {
            return Err("idx too short".into());
        }
        let is_remote = is_remote_fd(&idx_file);
        #[cfg(target_os = "linux")]
        unsafe {
            libc::posix_fadvise(idx_file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM);
        }

        let init_read = (idx_len as usize).min(24576);
        let mut init_buf = [0u8; 24576];
        let got_init = idx_file.read_at(&mut init_buf[..init_read], 0).map_err(|e| e.to_string())?;
        if got_init < UEIDX4_HDR_LEN {
            return Err("short idx header".into());
        }
        let meta = UeIdx4Meta::decode(&init_buf[..UEIDX4_HDR_LEN]).ok_or_else(|| "invalid UEIDX header".to_string())?;
        if meta.absolute() != (tb == TimeBase::Absolute) {
            return Err("time_base mismatch".into());
        }
        let expect_len = meta.rows_offset + meta.n_rows * 16;
        if idx_len != expect_len {
            return Err("idx length mismatch".into());
        }

        let (top, ms_base, n_ms) = if meta.is_v5() {
            if meta.has_span() && meta.monotone() && meta.top_stride > 0 {
                let step = meta.top_stride as i64;
                let mb = meta.t_first.div_euclid(step);
                let me = meta.t_last.div_euclid(step);
                let cnt = (me - mb + 1).max(1) as usize;
                let dir_end = meta.top_offset as usize + (cnt + 1) * 4;
                if dir_end > meta.rows_offset as usize {
                    return Err("bad v5 ms_dir table".into());
                }
                (Vec::new(), mb, cnt)
            } else {
                (Vec::new(), 0, 0)
            }
        } else {
            let n_top = (meta.n_rows as usize).div_ceil(meta.top_stride as usize);
            let top_bytes_len = n_top * 8;
            let top_end = meta.top_offset as usize + top_bytes_len;
            if top_end > meta.rows_offset as usize {
                return Err("bad top table".into());
            }
            let mut top = vec![0i64; n_top];
            if n_top > 0 {
                let dst = unsafe { core::slice::from_raw_parts_mut(top.as_mut_ptr() as *mut u8, top_bytes_len) };
                if top_end <= got_init {
                    dst.copy_from_slice(&init_buf[meta.top_offset as usize..top_end]);
                } else {
                    idx_file.read_exact_at(dst, meta.top_offset).map_err(|e| e.to_string())?;
                }
            }
            (top, 0, 0)
        };

        let raw_file = File::open(raw_path).map_err(|e| format!("open raw: {e}"))?;
        let raw_len = raw_file.metadata().map_err(|e| format!("stat raw: {e}"))?.len();
        if raw_len != meta.raw_file_len {
            return Err("raw length mismatch".into());
        }
        let raw_remote = is_remote || is_remote_fd(&raw_file);
        if raw_remote {
            #[cfg(target_os = "linux")]
            unsafe {
                libc::posix_fadvise(raw_file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM);
            }
        }

        let hb = meta.header_bytes as usize;
        if hb > raw_len as usize {
            return Err("header past eof".into());
        }
        let mut hdr_stack = [0u8; 4096];
        let fp = if hb <= hdr_stack.len() {
            raw_file.read_exact_at(&mut hdr_stack[..hb], 0).map_err(|e| e.to_string())?;
            header_fp128(&hdr_stack[..hb])
        } else {
            let mut v = vec![0u8; hb];
            raw_file.read_exact_at(&mut v, 0).map_err(|e| e.to_string())?;
            header_fp128(&v)
        };
        if fp != meta.header_fp {
            return Err("header fingerprint mismatch".into());
        }

        let force_no_mmap = raw_remote || std::env::var("UE_IDX_IO").ok().as_deref() == Some("pread");
        let (raw_map, idx_map) = if force_no_mmap {
            (None, None)
        } else {
            let rm = MmapRo::open(&raw_file, raw_len)?;
            rm.advise_random();
            let im = MmapRo::open(&idx_file, idx_len)?;
            im.advise_random();
            (Some(rm), Some(im))
        };

        Ok(Self {
            meta,
            raw_file,
            idx_file,
            raw_map,
            idx_map,
            top,
            ms_base,
            n_ms,
            io_mode: RawIoMode::from_env(),
            is_remote: raw_remote,
        })
    }

    fn read_row_pread(&self, idx: usize) -> FineRow {
        let mut b = [0u8; 16];
        let _ = self.idx_file.read_exact_at(&mut b, self.meta.rows_offset + (idx * 16) as u64);
        unsafe { core::ptr::read_unaligned(b.as_ptr() as *const FineRow) }
    }

    #[inline(always)]
    fn locate_rows(&self, t0: i64, t1: i64) -> (usize, usize, FineRow, u64) {
        let n = self.meta.n_rows as usize;
        let total_words = self.meta.payload_bytes >> 1;
        if n == 0 {
            return (0, 0, FineRow::default(), total_words);
        }

        if self.meta.is_v5() && self.n_ms > 0 {
            let step = self.meta.top_stride as i64;
            if let Some(im) = &self.idx_map {
                let ib = im.as_slice().as_ptr();
                let ms_dir = unsafe {
                    core::slice::from_raw_parts(ib.add(self.meta.top_offset as usize) as *const u32, self.n_ms + 1)
                };
                let rows = unsafe {
                    core::slice::from_raw_parts(ib.add(self.meta.rows_offset as usize) as *const FineRow, n)
                };
                let s = if t0 <= self.meta.t_first {
                    0
                } else {
                    let k0 = (t0.div_euclid(step) - self.ms_base).clamp(0, self.n_ms as i64 - 1) as usize;
                    let lo0 = ms_dir[k0] as usize;
                    let hi0 = ms_dir[k0 + 1] as usize;
                    let r = lo0 + rows[lo0..hi0].partition_point(|row| row.t_state < t0);
                    if r < n && rows[r].exact_ts() && rows[r].t_state == t0 {
                        r
                    } else {
                        r.saturating_sub(1)
                    }
                };
                let (e, end_word) = if t1 > self.meta.t_last {
                    (n, total_words)
                } else {
                    let k1 = (t1.div_euclid(step) - self.ms_base).clamp(0, self.n_ms as i64 - 1) as usize;
                    let lo1 = ms_dir[k1] as usize;
                    let hi1 = ms_dir[k1 + 1] as usize;
                    let e_idx = lo1 + rows[lo1..hi1].partition_point(|row| row.t_state < t1);
                    let ew = if e_idx < n { rows[e_idx].word_off() } else { total_words };
                    (e_idx, ew)
                };
                return (s, e, rows[s], end_word);
            }
            let read_pair = |k: usize| -> (usize, usize) {
                let mut b = [0u8; 8];
                let _ = self.idx_file.read_exact_at(&mut b, self.meta.top_offset + (k * 4) as u64);
                let a = u32::from_le_bytes(b[0..4].try_into().unwrap()) as usize;
                let c = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
                (a, c)
            };
            let (s, start_row) = if t0 <= self.meta.t_first {
                (0, self.read_row_pread(0))
            } else {
                let k0 = (t0.div_euclid(step) - self.ms_base).clamp(0, self.n_ms as i64 - 1) as usize;
                let (lo0, hi0) = read_pair(k0);
                let cnt0 = hi0 - lo0;
                let mut buf = vec![FineRow::default(); cnt0];
                if cnt0 > 0 {
                    let dst = unsafe { core::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, cnt0 * 16) };
                    let _ = self.idx_file.read_exact_at(dst, self.meta.rows_offset + (lo0 * 16) as u64);
                }
                let r = lo0 + buf.partition_point(|row| row.t_state < t0);
                if r < hi0 && buf[r - lo0].exact_ts() && buf[r - lo0].t_state == t0 {
                    (r, buf[r - lo0])
                } else {
                    let si = r.saturating_sub(1);
                    let sr = if si >= lo0 && si < hi0 { buf[si - lo0] } else { self.read_row_pread(si) };
                    (si, sr)
                }
            };
            let (e, end_word) = if t1 > self.meta.t_last {
                (n, total_words)
            } else {
                let k1 = (t1.div_euclid(step) - self.ms_base).clamp(0, self.n_ms as i64 - 1) as usize;
                let (lo1, hi1) = read_pair(k1);
                let cnt1 = hi1 - lo1;
                let mut buf = vec![FineRow::default(); cnt1];
                if cnt1 > 0 {
                    let dst = unsafe { core::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, cnt1 * 16) };
                    let _ = self.idx_file.read_exact_at(dst, self.meta.rows_offset + (lo1 * 16) as u64);
                }
                let e_idx = lo1 + buf.partition_point(|row| row.t_state < t1);
                let ew = if e_idx < hi1 {
                    buf[e_idx - lo1].word_off()
                } else if e_idx < n {
                    self.read_row_pread(e_idx).word_off()
                } else {
                    total_words
                };
                (e_idx, ew)
            };
            return (s, e, start_row, end_word);
        }

        let stride = self.meta.top_stride as usize;
        let b0 = self.top.partition_point(|&v| v < t0).saturating_sub(1);
        let lo0 = b0 * stride;
        let hi0 = (lo0 + stride).min(n);
        let b1 = self.top.partition_point(|&v| v < t1);
        let b1_bucket = b1.saturating_sub(1);
        let lo1 = b1_bucket * stride;
        let hi1 = (lo1 + stride).min(n);

        if let Some(im) = &self.idx_map {
            let base = unsafe { im.as_slice().as_ptr().add(self.meta.rows_offset as usize) };
            let rows = unsafe { core::slice::from_raw_parts(base as *const FineRow, n) };
            let s_rel = rows[lo0..hi0].partition_point(|r| r.t_state < t0);
            let s = (lo0 + s_rel).saturating_sub(1);
            let e = if b1 == 0 {
                0
            } else {
                let e_rel = rows[lo1..hi1].partition_point(|r| r.t_state < t1);
                lo1 + e_rel
            };
            let end_word = if e < n { rows[e].word_off() } else { total_words };
            return (s, e, rows[s], end_word);
        }

        let mut page0 = [FineRow::default(); 256];
        let cnt0 = hi0 - lo0;
        let dst0 = unsafe { core::slice::from_raw_parts_mut(page0.as_mut_ptr() as *mut u8, cnt0 * 16) };
        let _ = self.idx_file.read_exact_at(dst0, self.meta.rows_offset + (lo0 * 16) as u64);
        let s_rel = page0[..cnt0].partition_point(|r| r.t_state < t0);
        let s = (lo0 + s_rel).saturating_sub(1);
        let start_row = if s >= lo0 && s < hi0 { page0[s - lo0] } else { self.read_row_pread(s) };
        let (e, end_word) = if b1 == 0 {
            (0, page0[0].word_off())
        } else if lo1 == lo0 {
            let e_rel = page0[..cnt0].partition_point(|r| r.t_state < t1);
            let e_idx = lo0 + e_rel;
            let ew = if e_idx < hi0 {
                page0[e_idx - lo0].word_off()
            } else if e_idx < n {
                self.read_row_pread(e_idx).word_off()
            } else {
                total_words
            };
            (e_idx, ew)
        } else {
            let mut page1 = [FineRow::default(); 256];
            let cnt1 = hi1 - lo1;
            let dst1 = unsafe { core::slice::from_raw_parts_mut(page1.as_mut_ptr() as *mut u8, cnt1 * 16) };
            let _ = self.idx_file.read_exact_at(dst1, self.meta.rows_offset + (lo1 * 16) as u64);
            let e_rel = page1[..cnt1].partition_point(|r| r.t_state < t1);
            let e_idx = lo1 + e_rel;
            let ew = if e_idx < hi1 {
                page1[e_idx - lo1].word_off()
            } else if e_idx < n {
                self.read_row_pread(e_idx).word_off()
            } else {
                total_words
            };
            (e_idx, ew)
        };
        (s, e, start_row, end_word)
    }

    pub fn plan_byte_range(&self, t0: i64, t1: i64) -> Option<(u64, u64, FineRow, usize, usize)> {
        if !self.meta.monotone() || !self.meta.has_span() || t1 <= t0 {
            return None;
        }
        if t0 > self.meta.t_last || t1 <= self.meta.t_first {
            return None;
        }
        let (s, e, row_s, end_word) = self.locate_rows(t0, t1);
        let w0 = row_s.word_off();
        if end_word <= w0 {
            return None;
        }
        Some((w0 * 2, end_word * 2, row_s, s, e))
    }

    fn validate_window(t0: i64, t1: i64) -> Result<(), String> {
        if t0 < 0 || t1 < t0 {
            return Err(format!("invalid indexed window [{t0}, {t1}): require 0 <= start <= end"));
        }
        Ok(())
    }

    pub fn read_window(&self, t0: i64, t1: i64) -> Result<WinCols, String> {
        let mut cols = WinCols::empty();
        self.read_window_into(t0, t1, &mut cols)?;
        Ok(cols)
    }

    pub fn read_window_view<'a>(&self, t0: i64, t1: i64, arena: &'a mut WinArena) -> Result<WinView<'a>, String> {
        self.read_window_into(t0, t1, &mut arena.cols)?;
        Ok(arena.view())
    }

    pub fn read_window_into(&self, t0: i64, t1: i64, cols: &mut WinCols) -> Result<usize, String> {
        Self::validate_window(t0, t1)?;
        if !self.meta.monotone() {
            return Err("UEIDX non-monotone recording requires sequential fallback".into());
        }
        if !self.meta.has_span() || t1 <= t0 || t0 > self.meta.t_last || t1 <= self.meta.t_first {
            unsafe { cols.set_len(0) };
            return Ok(0);
        }
        let (s_idx, e_idx, row_s, end_word) = self.locate_rows(t0, t1);
        let w0 = row_s.word_off();
        if end_word <= w0 {
            unsafe { cols.set_len(0) };
            return Ok(0);
        }
        let byte_off0 = self.meta.header_bytes + w0 * 2;
        let byte_len = ((end_word - w0) * 2) as usize;
        let t0_abs = t0.wrapping_add(self.meta.shift) as u64;
        let t1_abs = t1.wrapping_add(self.meta.shift) as u64;

        let use_mmap = match (&self.raw_map, self.io_mode) {
            (Some(_), RawIoMode::Mmap) | (Some(_), RawIoMode::MmapWillneed) => true,
            (Some(rm), RawIoMode::Auto) => !self.is_remote && rm.is_range_resident(byte_off0 as usize, byte_len),
            _ => false,
        };

        if !use_mmap {
            let mut prof = WinProfile::default();
            if self.io_mode == RawIoMode::Pread || byte_len <= (512 << 10) {
                #[cfg(target_os = "linux")]
                if !self.is_remote && byte_len > (256 << 10) {
                    unsafe {
                        libc::posix_fadvise(
                            self.raw_file.as_raw_fd(),
                            byte_off0 as libc::off_t,
                            byte_len as libc::off_t,
                            libc::POSIX_FADV_WILLNEED,
                        );
                    }
                }
                let mut buf = HugeBuf::<u8>::with_capacity(byte_len);
                let dst = unsafe { core::slice::from_raw_parts_mut(buf.as_mut_ptr(), byte_len) };
                self.raw_file.read_exact_at(dst, byte_off0).map_err(|e| e.to_string())?;
                unsafe { buf.set_len(byte_len) };
                return self.decode_slice_into(buf.as_slice(), w0, row_s, s_idx, e_idx, t0_abs, t1_abs, cols, 0, None);
            }
            self.decode_pipelined_into(byte_off0, byte_len, row_s, t0_abs, t1_abs, cols, &mut prof)?;
            return Ok(cols.len());
        }

        let rm = self.raw_map.as_ref().unwrap();
        if self.io_mode == RawIoMode::MmapWillneed {
            rm.advise_willneed(byte_off0 as usize, byte_len);
        }
        let raw_slice = &rm.as_slice()[byte_off0 as usize..byte_off0 as usize + byte_len];
        self.decode_slice_into(raw_slice, w0, row_s, s_idx, e_idx, t0_abs, t1_abs, cols, 0, None)
    }

    pub fn read_window_into_profiled(&self, t0: i64, t1: i64, cols: &mut WinCols) -> Result<WinProfile, String> {
        Self::validate_window(t0, t1)?;
        let mut prof = WinProfile::default();
        if !self.meta.monotone() {
            return Err("UEIDX non-monotone recording requires sequential fallback".into());
        }
        if !self.meta.has_span() || t1 <= t0 || t0 > self.meta.t_last || t1 <= self.meta.t_first {
            unsafe { cols.set_len(0) };
            return Ok(prof);
        }
        let t_a = Instant::now();
        let (s_idx, e_idx, row_s, end_word) = self.locate_rows(t0, t1);
        let w0 = row_s.word_off();
        if end_word <= w0 {
            unsafe { cols.set_len(0) };
            return Ok(prof);
        }
        let byte_off0 = self.meta.header_bytes + w0 * 2;
        let byte_len = ((end_word - w0) * 2) as usize;
        prof.raw_bytes = byte_len;
        let t_b = Instant::now();
        prof.idx_us = (t_b - t_a).as_secs_f64() * 1e6;

        let t0_abs = t0.wrapping_add(self.meta.shift) as u64;
        let t1_abs = t1.wrapping_add(self.meta.shift) as u64;

        let use_mmap = match (&self.raw_map, self.io_mode) {
            (Some(_), RawIoMode::Mmap) | (Some(_), RawIoMode::MmapWillneed) => true,
            (Some(rm), RawIoMode::Auto) => !self.is_remote && rm.is_range_resident(byte_off0 as usize, byte_len),
            _ => false,
        };

        if !use_mmap {
            if self.io_mode == RawIoMode::Pread || byte_len <= (512 << 10) {
                #[cfg(target_os = "linux")]
                if !self.is_remote && byte_len > (256 << 10) {
                    unsafe {
                        libc::posix_fadvise(
                            self.raw_file.as_raw_fd(),
                            byte_off0 as libc::off_t,
                            byte_len as libc::off_t,
                            libc::POSIX_FADV_WILLNEED,
                        );
                    }
                }
                let t_io0 = Instant::now();
                let mut buf = HugeBuf::<u8>::with_capacity(byte_len);
                let dst = unsafe { core::slice::from_raw_parts_mut(buf.as_mut_ptr(), byte_len) };
                self.raw_file.read_exact_at(dst, byte_off0).map_err(|e| e.to_string())?;
                unsafe { buf.set_len(byte_len) };
                prof.io_us = t_io0.elapsed().as_secs_f64() * 1e6;
                let n = self.decode_slice_into(buf.as_slice(), w0, row_s, s_idx, e_idx, t0_abs, t1_abs, cols, 0, Some(&mut prof))?;
                prof.events = n;
                return Ok(prof);
            }
            self.decode_pipelined_into(byte_off0, byte_len, row_s, t0_abs, t1_abs, cols, &mut prof)?;
            prof.events = cols.len();
            return Ok(prof);
        }

        let rm = self.raw_map.as_ref().unwrap();
        if self.io_mode == RawIoMode::MmapWillneed {
            rm.advise_willneed(byte_off0 as usize, byte_len);
        }
        let raw_slice = &rm.as_slice()[byte_off0 as usize..byte_off0 as usize + byte_len];
        prof.io_us = (Instant::now() - t_b).as_secs_f64() * 1e6;
        let n = self.decode_slice_into(raw_slice, w0, row_s, s_idx, e_idx, t0_abs, t1_abs, cols, 0, Some(&mut prof))?;
        prof.events = n;
        Ok(prof)
    }

    pub fn read_window_profiled(&self, t0: i64, t1: i64) -> Result<(WinCols, WinProfile), String> {
        let mut cols = WinCols::empty();
        let prof = self.read_window_into_profiled(t0, t1, &mut cols)?;
        Ok((cols, prof))
    }

    fn decode_slice_into(
        &self,
        raw_slice: &[u8],
        w0: u64,
        row_s: FineRow,
        s_idx: usize,
        e_idx: usize,
        t0_abs: u64,
        t1_abs: u64,
        cols: &mut WinCols,
        base_out: usize,
        mut prof: Option<&mut WinProfile>,
    ) -> Result<usize, String> {
        let shift = self.meta.shift;
        let width = self.meta.width;
        let height = self.meta.height;
        let t_c = if prof.is_some() { Some(Instant::now()) } else { None };
        let mut st = State {
            y: row_s.y(),
            vb: row_s.vb(),
            hvb: row_s.hvb(),
            t: row_s.t_state.wrapping_add(shift) as u64,
        };
        let mut pos = 0usize;
        if st.t < t0_abs {
            seek_t0(raw_slice, &mut pos, &mut st, t0_abs, width, height);
        }
        if let Some(p) = prof.as_deref_mut() {
            p.skipped_bytes = pos * 2;
            p.seek_us = t_c.unwrap().elapsed().as_secs_f64() * 1e6;
        }
        let nw = raw_slice.len() >> 1;
        if pos >= nw || st.t >= t1_abs {
            unsafe { cols.set_len(base_out) };
            return Ok(0);
        }

        let rem_words = nw - pos;
        if base_out == 0 && rem_words >= PAR_MIN_WORDS && e_idx > s_idx + 2 && self.idx_map.is_some() && allow_win_par() {
            let avail = available_cpus();
            if avail > 1 {
                let t_e = if prof.is_some() { Some(Instant::now()) } else { None };
                let n = self.decode_parallel_rows_into(raw_slice, w0, pos, st, s_idx, e_idx, t1_abs, shift, avail.min(16), cols);
                if let Some(p) = prof.as_deref_mut() {
                    p.dec_us = t_e.unwrap().elapsed().as_secs_f64() * 1e6;
                }
                return Ok(n);
            }
        }

        let t_d = if prof.is_some() { Some(Instant::now()) } else { None };
        let est = ((rem_words * 4) / 5).max(2048) + SLACK + 256;
        let need_total = base_out + est;
        if base_out == 0 {
            cols.reserve_fresh(need_total);
        } else if cols.min_cap() < need_total {
            unsafe { cols.set_len(base_out) };
            cols.ensure_cap(need_total);
        }
        let t_e = if prof.is_some() { Some(Instant::now()) } else { None };
        if let Some(p) = prof.as_deref_mut() {
            p.alloc_us = (t_e.unwrap() - t_d.unwrap()).as_secs_f64() * 1e6;
        }

        let mut written = base_out;
        while pos < nw {
            let rem_cap = cols.min_cap() - written;
            if rem_cap <= SLACK + 256 {
                let grow_to = (cols.min_cap() * 2).max(written + SLACK + 8192);
                unsafe { cols.set_len(written) };
                cols.ensure_cap(grow_to);
            }
            let cap_now = cols.min_cap() - written;
            let o = Cols {
                x: unsafe { cols.x.as_mut_ptr().add(written) },
                y: unsafe { cols.y.as_mut_ptr().add(written) },
                p: unsafe { cols.p.as_mut_ptr().add(written) },
                t: unsafe { cols.t.as_mut_ptr().add(written) },
            };
            let (got, hit_end) = unsafe {
                decode_window_chunk(raw_slice, &mut pos, &mut st, t1_abs, shift, o, cap_now, width, height)
            };
            written += got;
            if hit_end {
                break;
            }
        }
        unsafe { cols.set_len(written) };
        if let Some(p) = prof.as_deref_mut() {
            p.dec_us = t_e.unwrap().elapsed().as_secs_f64() * 1e6;
        }
        Ok(written - base_out)
    }

    fn decode_pipelined_into(
        &self,
        byte_off0: u64,
        byte_len: usize,
        row_s: FineRow,
        t0_abs: u64,
        t1_abs: u64,
        cols: &mut WinCols,
        prof: &mut WinProfile,
    ) -> Result<(), String> {
        let shift = self.meta.shift;
        let width = self.meta.width;
        let height = self.meta.height;

        #[cfg(target_os = "linux")]
        unsafe {
            libc::posix_fadvise(self.raw_file.as_raw_fd(), 0, 0, libc::POSIX_FADV_SEQUENTIAL);
            libc::posix_fadvise(
                self.raw_file.as_raw_fd(),
                byte_off0 as libc::off_t,
                byte_len as libc::off_t,
                libc::POSIX_FADV_WILLNEED,
            );
        }

        let chunk_sz = byte_len.min(PIPE_CHUNK_BYTES);
        let total_words = byte_len >> 1;
        let est = ((total_words * 4) / 5).max(2048) + SLACK + 256;
        cols.reserve_fresh(est);

        let mut st = State {
            y: row_s.y(),
            vb: row_s.vb(),
            hvb: row_s.hvb(),
            t: row_s.t_state.wrapping_add(shift) as u64,
        };
        let mut found_t0 = st.t >= t0_abs;
        let mut written = 0usize;
        let mut carry = Vec::<u8>::with_capacity(64);

        if byte_len <= chunk_sz {
            let mut raw_buf = HugeBuf::<u8>::with_capacity(byte_len);
            let dst = unsafe { core::slice::from_raw_parts_mut(raw_buf.as_mut_ptr(), byte_len) };
            let io_s = Instant::now();
            self.raw_file.read_exact_at(dst, byte_off0).map_err(|e| e.to_string())?;
            prof.io_us += io_s.elapsed().as_secs_f64() * 1e6;
            let mut pos = 0usize;
            if !found_t0 {
                let sk_s = Instant::now();
                seek_t0(dst, &mut pos, &mut st, t0_abs, width, height);
                prof.seek_us += sk_s.elapsed().as_secs_f64() * 1e6;
                prof.skipped_bytes += pos * 2;
            }
            if st.t < t1_abs {
                let dec_s = Instant::now();
                let nw = byte_len >> 1;
                while pos < nw {
                    if cols.min_cap() - written <= SLACK + 256 {
                        let grow_to = (cols.min_cap() * 2).max(written + SLACK + 8192);
                        unsafe { cols.set_len(written) };
                        cols.ensure_cap(grow_to);
                    }
                    let cap_now = cols.min_cap() - written;
                    let o = Cols {
                        x: unsafe { cols.x.as_mut_ptr().add(written) },
                        y: unsafe { cols.y.as_mut_ptr().add(written) },
                        p: unsafe { cols.p.as_mut_ptr().add(written) },
                        t: unsafe { cols.t.as_mut_ptr().add(written) },
                    };
                    let (got, end_now) = unsafe {
                        decode_window_chunk(dst, &mut pos, &mut st, t1_abs, shift, o, cap_now, width, height)
                    };
                    written += got;
                    if end_now {
                        break;
                    }
                }
                prof.dec_us += dec_s.elapsed().as_secs_f64() * 1e6;
            }
            unsafe { cols.set_len(written) };
            prof.events = written;
            return Ok(());
        }

        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<(Vec<u8>, bool), String>>(2);
        let rf = &self.raw_file;
        let mut decode_err: Option<String> = None;

        std::thread::scope(|sc| {
            sc.spawn(move || {
                let mut fpos = 0usize;
                while fpos < byte_len {
                    let take = (byte_len - fpos).min(chunk_sz);
                    let is_last = fpos + take >= byte_len;
                    let mut v = Vec::<u8>::with_capacity(take);
                    unsafe { v.set_len(take) };
                    let res = rf.read_exact_at(&mut v, byte_off0 + fpos as u64).map_err(|e| e.to_string());
                    fpos += take;
                    match res {
                        Ok(()) => {
                            if tx.send(Ok((v, is_last))).is_err() {
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = tx.send(Err(e));
                            break;
                        }
                    }
                }
            });

            let mut work = Vec::<u8>::with_capacity(chunk_sz + 64);
            {
                let rx = rx;
                while let Ok(msg) = {
                    let io_s = Instant::now();
                    let r = rx.recv();
                    prof.io_us += io_s.elapsed().as_secs_f64() * 1e6;
                    r
                } {
                    let (chunk, is_last) = match msg {
                        Ok(v) => v,
                        Err(e) => {
                            decode_err = Some(e);
                            break;
                        }
                    };

                    let slice: &[u8] = if carry.is_empty() {
                        &chunk
                    } else {
                        work.clear();
                        work.extend_from_slice(&carry);
                        work.extend_from_slice(&chunk);
                        carry.clear();
                        &work
                    };

                    let nw = slice.len() >> 1;
                    let mut safe_words = nw;
                    if !is_last && nw > 8 {
                        let mut cut = nw - 4;
                        while cut > 3 && !boundary_bytes(slice, cut) {
                            cut -= 1;
                        }
                        if cut > 3 {
                            safe_words = cut;
                            carry.extend_from_slice(&slice[safe_words * 2..]);
                        }
                    }
                    let sub = &slice[..safe_words * 2];
                    let mut pos = 0usize;
                    if !found_t0 {
                        let sk_s = Instant::now();
                        seek_t0(sub, &mut pos, &mut st, t0_abs, width, height);
                        prof.seek_us += sk_s.elapsed().as_secs_f64() * 1e6;
                        prof.skipped_bytes += pos * 2;
                        if st.t >= t0_abs {
                            found_t0 = true;
                        } else {
                            continue;
                        }
                    }
                    if st.t >= t1_abs {
                        break;
                    }
                    let dec_s = Instant::now();
                    let mut hit_end = false;
                    while pos < safe_words {
                        if cols.min_cap() - written <= SLACK + 256 {
                            let grow_to = (cols.min_cap() * 2).max(written + SLACK + 8192);
                            unsafe { cols.set_len(written) };
                            cols.ensure_cap(grow_to);
                        }
                        let cap_now = cols.min_cap() - written;
                        let o = Cols {
                            x: unsafe { cols.x.as_mut_ptr().add(written) },
                            y: unsafe { cols.y.as_mut_ptr().add(written) },
                            p: unsafe { cols.p.as_mut_ptr().add(written) },
                            t: unsafe { cols.t.as_mut_ptr().add(written) },
                        };
                        let (got, end_now) = unsafe {
                            decode_window_chunk(sub, &mut pos, &mut st, t1_abs, shift, o, cap_now, width, height)
                        };
                        written += got;
                        if end_now {
                            hit_end = true;
                            break;
                        }
                    }
                    prof.dec_us += dec_s.elapsed().as_secs_f64() * 1e6;
                    if hit_end {
                        break;
                    }
                }
            }
        });

        if let Some(e) = decode_err {
            return Err(e);
        }
        unsafe { cols.set_len(written) };
        prof.events = written;
        Ok(())
    }

    pub fn read_batch_views(&self, t0s: &[i64], t1s: &[i64]) -> Result<(Vec<i64>, Vec<i64>, WinCols), String> {
        let k = t0s.len();
        if k != t1s.len() {
            return Err("t0s and t1s length mismatch".into());
        }
        for (&t0, &t1) in t0s.iter().zip(t1s) {
            Self::validate_window(t0, t1)?;
        }
        if k == 0 || !self.meta.monotone() || !self.meta.has_span() {
            return Ok((vec![0; k], vec![0; k], WinCols::empty()));
        }
        let mut ord: Vec<usize> = (0..k).collect();
        ord.sort_unstable_by(|&i, &j| t0s[i].cmp(&t0s[j]).then_with(|| t1s[i].cmp(&t1s[j])));

        struct Run {
            t0: i64,
            t1: i64,
            members: Vec<usize>,
        }
        let mut runs: Vec<Run> = Vec::with_capacity(k);
        for idx in ord {
            let (a, b) = (t0s[idx], t1s[idx]);
            if b <= a || a > self.meta.t_last || b <= self.meta.t_first {
                continue;
            }
            if let Some(last) = runs.last_mut() {
                if a <= last.t1.saturating_add(1000) {
                    last.t1 = last.t1.max(b);
                    last.members.push(idx);
                    continue;
                }
            }
            runs.push(Run { t0: a, t1: b, members: vec![idx] });
        }

        let mut est_words = 0usize;
        let mut plans = Vec::with_capacity(runs.len());
        for run in &runs {
            if let Some((b0, b1, row_s, s_i, e_i)) = self.plan_byte_range(run.t0, run.t1) {
                let blen = (b1 - b0) as usize;
                est_words += blen >> 1;
                plans.push(Some((b0, blen, row_s, s_i, e_i)));
            } else {
                plans.push(None);
            }
        }

        let mut cols = WinCols::with_capacity(((est_words * 4) / 5).max(4096) + SLACK + 256);
        let mut starts = vec![0i64; k];
        let mut ends = vec![0i64; k];
        let mut cur_len = 0usize;

        for (ri, run) in runs.iter().enumerate() {
            let Some((b0, blen, row_s, s_i, e_i)) = plans[ri] else { continue };
            let byte_off0 = self.meta.header_bytes + b0;
            let t0_abs = run.t0.wrapping_add(self.meta.shift) as u64;
            let t1_abs = run.t1.wrapping_add(self.meta.shift) as u64;
            let base = cur_len;
            let use_mmap = match (&self.raw_map, self.io_mode) {
                (Some(_), RawIoMode::Mmap) | (Some(_), RawIoMode::MmapWillneed) => true,
                (Some(rm), RawIoMode::Auto) => !self.is_remote && rm.is_range_resident(byte_off0 as usize, blen),
                _ => false,
            };
            let got = if use_mmap {
                let rm = self.raw_map.as_ref().unwrap();
                let raw_slice = &rm.as_slice()[byte_off0 as usize..byte_off0 as usize + blen];
                self.decode_slice_into(raw_slice, row_s.word_off(), row_s, s_i, e_i, t0_abs, t1_abs, &mut cols, base, None)?
            } else {
                let mut raw_buf = HugeBuf::<u8>::with_capacity(blen);
                let dst = unsafe { core::slice::from_raw_parts_mut(raw_buf.as_mut_ptr(), blen) };
                self.raw_file.read_exact_at(dst, byte_off0).map_err(|e| e.to_string())?;
                unsafe { raw_buf.set_len(blen) };
                self.decode_slice_into(raw_buf.as_slice(), row_s.word_off(), row_s, s_i, e_i, t0_abs, t1_abs, &mut cols, base, None)?
            };
            cur_len = base + got;
            if run.members.len() == 1 {
                let idx = run.members[0];
                starts[idx] = base as i64;
                ends[idx] = cur_len as i64;
            } else {
                let ts = &cols.t.as_slice()[base..cur_len];
                for &idx in &run.members {
                    let lo = ts.partition_point(|&v| v < t0s[idx]);
                    let hi = lo + ts[lo..].partition_point(|&v| v < t1s[idx]);
                    starts[idx] = (base + lo) as i64;
                    ends[idx] = (base + hi) as i64;
                }
            }
        }
        unsafe { cols.set_len(cur_len) };
        Ok((starts, ends, cols))
    }

    pub fn read_batch(&self, t0s: &[i64], t1s: &[i64]) -> Result<(Vec<i64>, WinCols), String> {
        let k = t0s.len();
        if k != t1s.len() {
            return Err("t0s and t1s length mismatch".into());
        }
        for (&t0, &t1) in t0s.iter().zip(t1s) {
            Self::validate_window(t0, t1)?;
        }
        if k == 0 || !self.meta.monotone() || !self.meta.has_span() {
            return Ok((vec![0; k + 1], WinCols::empty()));
        }
        let mut ord: Vec<usize> = (0..k).collect();
        ord.sort_unstable_by(|&i, &j| t0s[i].cmp(&t0s[j]).then_with(|| t1s[i].cmp(&t1s[j])));
        let mut direct_us = 0u64;
        let mut merged_us = 0u64;
        let mut cur_a = 0i64;
        let mut cur_b = 0i64;
        let mut have_run = false;
        for &idx in &ord {
            let (a, b) = (t0s[idx], t1s[idx]);
            if b <= a || a > self.meta.t_last || b <= self.meta.t_first {
                continue;
            }
            direct_us += (b - a) as u64;
            if have_run && a <= cur_b {
                cur_b = cur_b.max(b);
            } else {
                if have_run {
                    merged_us += (cur_b - cur_a) as u64;
                }
                cur_a = a;
                cur_b = b;
                have_run = true;
            }
        }
        if have_run {
            merged_us += (cur_b - cur_a) as u64;
        }

        if direct_us * 100 <= merged_us.saturating_mul(120).max(1) {
            let mut plans = Vec::with_capacity(k);
            let mut est_words = 0usize;
            for i in 0..k {
                if let Some((b0, b1, row_s, s_i, e_i)) = self.plan_byte_range(t0s[i], t1s[i]) {
                    let blen = (b1 - b0) as usize;
                    est_words += blen >> 1;
                    plans.push(Some((b0, blen, row_s, s_i, e_i)));
                } else {
                    plans.push(None);
                }
            }
            let avail = available_cpus();
            if avail > 1 && k >= 16 && est_words >= (512 << 10) && allow_win_par() {
                let nt = avail.min(16).min(k);
                let chunk = k.div_ceil(nt).max(1);
                let mut part_res: Vec<Result<(Vec<usize>, WinCols), String>> = (0..nt).map(|_| Ok((Vec::new(), WinCols::empty()))).collect();
                std::thread::scope(|sc| {
                    for (ti, slot) in part_res.iter_mut().enumerate() {
                        let i0 = ti * chunk;
                        let i1 = (i0 + chunk).min(k);
                        if i0 >= i1 {
                            continue;
                        }
                        let ps = &plans[i0..i1];
                        let t0_sub = &t0s[i0..i1];
                        let t1_sub = &t1s[i0..i1];
                        sc.spawn(move || {
                            let pw: usize = ps.iter().flatten().map(|x| x.1 >> 1).sum();
                            let mut c = WinCols::with_capacity(((pw * 3) / 4).max(2048) + SLACK + 256);
                            let mut lens = Vec::with_capacity(ps.len());
                            let mut clen = 0usize;
                            for (j, pl) in ps.iter().enumerate() {
                                if let Some(&(b0, blen, row_s, s_i, e_i)) = pl.as_ref() {
                                    let byte_off0 = self.meta.header_bytes + b0;
                                    let t0_abs = t0_sub[j].wrapping_add(self.meta.shift) as u64;
                                    let t1_abs = t1_sub[j].wrapping_add(self.meta.shift) as u64;
                                    let use_mmap = match (&self.raw_map, self.io_mode) {
                                        (Some(_), RawIoMode::Mmap) | (Some(_), RawIoMode::MmapWillneed) => true,
                                        (Some(rm), RawIoMode::Auto) => !self.is_remote && rm.is_range_resident(byte_off0 as usize, blen),
                                        _ => false,
                                    };
                                    let got = if use_mmap {
                                        let rm = self.raw_map.as_ref().unwrap();
                                        let raw_slice = &rm.as_slice()[byte_off0 as usize..byte_off0 as usize + blen];
                                        match self.decode_slice_into(raw_slice, row_s.word_off(), row_s, s_i, e_i, t0_abs, t1_abs, &mut c, clen, None) {
                                            Ok(g) => g,
                                            Err(e) => { *slot = Err(e); return; }
                                        }
                                    } else {
                                        let mut raw_buf = HugeBuf::<u8>::with_capacity(blen);
                                        let dst = unsafe { core::slice::from_raw_parts_mut(raw_buf.as_mut_ptr(), blen) };
                                        if let Err(e) = self.raw_file.read_exact_at(dst, byte_off0) {
                                            *slot = Err(e.to_string());
                                            return;
                                        }
                                        unsafe { raw_buf.set_len(blen) };
                                        match self.decode_slice_into(raw_buf.as_slice(), row_s.word_off(), row_s, s_i, e_i, t0_abs, t1_abs, &mut c, clen, None) {
                                            Ok(g) => g,
                                            Err(e) => { *slot = Err(e); return; }
                                        }
                                    };
                                    clen += got;
                                    lens.push(got);
                                } else {
                                    lens.push(0);
                                }
                            }
                            unsafe { c.set_len(clen) };
                            *slot = Ok((lens, c));
                        });
                    }
                });
                let mut parts = Vec::with_capacity(nt);
                let mut offsets = Vec::with_capacity(k + 1);
                offsets.push(0i64);
                let mut total = 0usize;
                let mut part_base = Vec::with_capacity(nt);
                for r in part_res {
                    let (lens, c) = r?;
                    part_base.push(total);
                    for l in lens {
                        total += l;
                        offsets.push(total as i64);
                    }
                    parts.push(c);
                }
                let mut out = WinCols::with_capacity(total.max(1));
                let dx = out.x.as_mut_ptr() as usize;
                let dy = out.y.as_mut_ptr() as usize;
                let dp = out.p.as_mut_ptr() as usize;
                let dt = out.t.as_mut_ptr() as usize;
                std::thread::scope(|sc| {
                    for (c, base) in parts.iter().zip(part_base.into_iter()) {
                        let len = c.len();
                        if len == 0 {
                            continue;
                        }
                        sc.spawn(move || unsafe {
                            core::ptr::copy_nonoverlapping(c.x.as_ptr(), (dx as *mut u16).add(base), len);
                            core::ptr::copy_nonoverlapping(c.y.as_ptr(), (dy as *mut u16).add(base), len);
                            core::ptr::copy_nonoverlapping(c.p.as_ptr(), (dp as *mut u8).add(base), len);
                            core::ptr::copy_nonoverlapping(c.t.as_ptr(), (dt as *mut i64).add(base), len);
                        });
                    }
                });
                unsafe { out.set_len(total) };
                return Ok((offsets, out));
            }
            let mut cols = WinCols::with_capacity(((est_words * 4) / 5).max(4096) + SLACK + 256);
            let mut offsets = Vec::with_capacity(k + 1);
            offsets.push(0i64);
            let mut cur_len = 0usize;
            for i in 0..k {
                if let Some((b0, blen, row_s, s_i, e_i)) = plans[i] {
                    let byte_off0 = self.meta.header_bytes + b0;
                    let t0_abs = t0s[i].wrapping_add(self.meta.shift) as u64;
                    let t1_abs = t1s[i].wrapping_add(self.meta.shift) as u64;
                    let use_mmap = match (&self.raw_map, self.io_mode) {
                        (Some(_), RawIoMode::Mmap) | (Some(_), RawIoMode::MmapWillneed) => true,
                        (Some(rm), RawIoMode::Auto) => !self.is_remote && rm.is_range_resident(byte_off0 as usize, blen),
                        _ => false,
                    };
                    let got = if use_mmap {
                        let rm = self.raw_map.as_ref().unwrap();
                        let raw_slice = &rm.as_slice()[byte_off0 as usize..byte_off0 as usize + blen];
                        self.decode_slice_into(raw_slice, row_s.word_off(), row_s, s_i, e_i, t0_abs, t1_abs, &mut cols, cur_len, None)?
                    } else {
                        let mut raw_buf = HugeBuf::<u8>::with_capacity(blen);
                        let dst = unsafe { core::slice::from_raw_parts_mut(raw_buf.as_mut_ptr(), blen) };
                        self.raw_file.read_exact_at(dst, byte_off0).map_err(|e| e.to_string())?;
                        unsafe { raw_buf.set_len(blen) };
                        self.decode_slice_into(raw_buf.as_slice(), row_s.word_off(), row_s, s_i, e_i, t0_abs, t1_abs, &mut cols, cur_len, None)?
                    };
                    cur_len += got;
                }
                offsets.push(cur_len as i64);
            }
            unsafe { cols.set_len(cur_len) };
            return Ok((offsets, cols));
        }

        let (starts, ends, staged) = self.read_batch_views(t0s, t1s)?;
        let mut need_gather = false;
        let mut total = 0usize;
        let mut offsets = Vec::with_capacity(k + 1);
        offsets.push(0i64);
        for i in 0..k {
            if i == 0 && starts[0] != 0 {
                need_gather = true;
            }
            if i > 0 && starts[i] != ends[i - 1] {
                need_gather = true;
            }
            let len = (ends[i] - starts[i]).max(0) as usize;
            total += len;
            offsets.push(total as i64);
        }
        if !need_gather && total == staged.len() {
            return Ok((offsets, staged));
        }
        let mut out = WinCols::with_capacity(total.max(1));
        let mut pos = 0usize;
        let sx = staged.x.as_ptr();
        let sy = staged.y.as_ptr();
        let sp = staged.p.as_ptr();
        let st = staged.t.as_ptr();
        let dx = out.x.as_mut_ptr();
        let dy = out.y.as_mut_ptr();
        let dp = out.p.as_mut_ptr();
        let dt = out.t.as_mut_ptr();
        for i in 0..k {
            let s = starts[i] as usize;
            let len = (ends[i] - starts[i]).max(0) as usize;
            if len > 0 {
                unsafe {
                    core::ptr::copy_nonoverlapping(sx.add(s), dx.add(pos), len);
                    core::ptr::copy_nonoverlapping(sy.add(s), dy.add(pos), len);
                    core::ptr::copy_nonoverlapping(sp.add(s), dp.add(pos), len);
                    core::ptr::copy_nonoverlapping(st.add(s), dt.add(pos), len);
                }
                pos += len;
            }
        }
        unsafe { out.set_len(total) };
        Ok((offsets, out))
    }

    fn decode_parallel_rows_into(
        &self,
        raw_slice: &[u8],
        w0: u64,
        pos0: usize,
        st0: State,
        s_idx: usize,
        e_idx: usize,
        t1_abs: u64,
        shift: i64,
        nt: usize,
        out: &mut WinCols,
    ) -> usize {
        let im = self.idx_map.as_ref().unwrap();
        let base = unsafe { im.as_slice().as_ptr().add(self.meta.rows_offset as usize) };
        let rows = unsafe { core::slice::from_raw_parts(base as *const FineRow, self.meta.n_rows as usize) };
        let nw = raw_slice.len() >> 1;
        let width = self.meta.width;
        let height = self.meta.height;

        let max_parts = (nw.saturating_sub(pos0) / 262_144).max(1);
        let mut cuts: Vec<(usize, State)> = Vec::with_capacity(nt.min(max_parts) + 1);
        cuts.push((pos0, st0));
        let first_row = s_idx + 1;
        let last_row = e_idx.min(rows.len());
        if last_row > first_row && max_parts > 1 {
            let span_rows = last_row - first_row;
            let parts = nt.min(span_rows + 1).min(max_parts);
            for k in 1..parts {
                let r_i = first_row + (span_rows * k) / parts;
                let r = rows[r_i];
                let rel_w = (r.word_off() - w0) as usize;
                if rel_w > cuts.last().unwrap().0 && rel_w < nw {
                    let st = State {
                        y: r.y(),
                        vb: r.vb(),
                        hvb: r.hvb(),
                        t: r.t_state.wrapping_add(shift) as u64,
                    };
                    if st.t < t1_abs {
                        cuts.push((rel_w, st));
                    }
                }
            }
        }
        let n_parts = cuts.len();
        let pool = (!unievent_parallel::in_worker()).then(|| unievent_parallel::pool_for(n_parts)).flatten();
        let mut parts_cols: Vec<WinCols> = (0..n_parts).map(|_| WinCols::empty()).collect();
        fn decode_part(sub: &[u8], mut st: State, t1_abs: u64, shift: i64, width: u32, height: u32) -> WinCols {
            let sub_nw = sub.len() >> 1;
            if sub_nw == 0 || st.t >= t1_abs {
                return WinCols::empty();
            }
            let est = ((sub_nw * 4) / 5).max(1024) + SLACK + 256;
            let mut c = WinCols::with_capacity(est);
            let mut p = 0usize;
            let mut written = 0usize;
            while p < sub_nw {
                let rem_cap = c.min_cap() - written;
                if rem_cap <= SLACK + 256 {
                    let grow_to = (c.min_cap() * 2).max(written + SLACK + 8192);
                    unsafe { c.set_len(written) };
                    c.ensure_cap(grow_to);
                }
                let cap_now = c.min_cap() - written;
                let o = Cols {
                    x: unsafe { c.x.as_mut_ptr().add(written) },
                    y: unsafe { c.y.as_mut_ptr().add(written) },
                    p: unsafe { c.p.as_mut_ptr().add(written) },
                    t: unsafe { c.t.as_mut_ptr().add(written) },
                };
                let (got, hit_end) = unsafe {
                    decode_window_chunk(sub, &mut p, &mut st, t1_abs, shift, o, cap_now, width, height)
                };
                written += got;
                if hit_end {
                    break;
                }
            }
            unsafe { c.set_len(written) };
            c
        }
        match pool.as_ref() {
            Some(pl) => pl.scope(|sc| {
                for (i, slot) in parts_cols.iter_mut().enumerate() {
                    let lo_w = cuts[i].0;
                    let hi_w = if i + 1 < n_parts { cuts[i + 1].0 } else { nw };
                    let st = cuts[i].1;
                    let sub = &raw_slice[lo_w * 2..hi_w * 2];
                    sc.spawn(move |_| {
                        *slot = decode_part(sub, st, t1_abs, shift, width, height);
                    });
                }
            }),
            None => std::thread::scope(|sc| {
                for (i, slot) in parts_cols.iter_mut().enumerate() {
                    let lo_w = cuts[i].0;
                    let hi_w = if i + 1 < n_parts { cuts[i + 1].0 } else { nw };
                    let st = cuts[i].1;
                    let sub = &raw_slice[lo_w * 2..hi_w * 2];
                    sc.spawn(move || {
                        *slot = decode_part(sub, st, t1_abs, shift, width, height);
                    });
                }
            }),
        }
        let mut offsets = Vec::with_capacity(n_parts);
        let mut total = 0usize;
        for c in &parts_cols {
            offsets.push(total);
            total += c.len();
        }
        if total == 0 {
            unsafe { out.set_len(0) };
            return 0;
        }
        out.reserve_fresh(total + 64);
        let ox = out.x.as_mut_ptr() as usize;
        let oy = out.y.as_mut_ptr() as usize;
        let op = out.p.as_mut_ptr() as usize;
        let ot = out.t.as_mut_ptr() as usize;
        match pool.as_ref() {
            Some(pl) => pl.scope(|sc| {
                for (c, off) in parts_cols.iter().zip(offsets.iter().copied()) {
                    let cnt = c.len();
                    if cnt == 0 {
                        continue;
                    }
                    sc.spawn(move |_| unsafe {
                        core::ptr::copy_nonoverlapping(c.x.as_ptr(), (ox as *mut u16).add(off), cnt);
                        core::ptr::copy_nonoverlapping(c.y.as_ptr(), (oy as *mut u16).add(off), cnt);
                        core::ptr::copy_nonoverlapping(c.p.as_ptr(), (op as *mut u8).add(off), cnt);
                        core::ptr::copy_nonoverlapping(c.t.as_ptr(), (ot as *mut i64).add(off), cnt);
                    });
                }
            }),
            None => std::thread::scope(|sc| {
                for (c, off) in parts_cols.iter().zip(offsets.iter().copied()) {
                    let cnt = c.len();
                    if cnt == 0 {
                        continue;
                    }
                    sc.spawn(move || unsafe {
                        core::ptr::copy_nonoverlapping(c.x.as_ptr(), (ox as *mut u16).add(off), cnt);
                        core::ptr::copy_nonoverlapping(c.y.as_ptr(), (oy as *mut u16).add(off), cnt);
                        core::ptr::copy_nonoverlapping(c.p.as_ptr(), (op as *mut u8).add(off), cnt);
                        core::ptr::copy_nonoverlapping(c.t.as_ptr(), (ot as *mut i64).add(off), cnt);
                    });
                }
            }),
        }
        unsafe { out.set_len(total) };
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use unievent_evt::evt3_exact::reference;

    struct VecSink {
        x: Vec<u16>,
        y: Vec<u16>,
        p: Vec<u8>,
        t: Vec<i64>,
    }

    fn make_test_raw(dir: &Path) -> (PathBuf, VecSink) {
        let hdr = b"% format EVT3;height=720;width=1280\n% pad1\n% end\n".to_vec();
        assert_eq!(hdr.len() % 2, 1);

        let mut words: Vec<u16> = Vec::new();
        let mut st_hi = 4094u32;
        words.push((8u16 << 12) | (st_hi as u16));
        words.push((6u16 << 12) | 10);
        for blk in 0..80u32 {
            st_hi = (st_hi + 1) & 0xFFF;
            words.push((8u16 << 12) | (st_hi as u16));
            if blk % 2 == 0 {
                words.push((8u16 << 12) | (st_hi as u16));
            }
            for step in 0..40u32 {
                let lo = ((step * 97) & 0xFFF) as u16;
                if step == 0 || (step % 4 == 0 && lo > (((step - 1) * 97) & 0xFFF) as u16) {
                    words.push((6u16 << 12) | lo);
                }
                let yv = ((blk * 7 + step * 3) % 720) as u16;
                words.push(yv);
                let pol = ((blk + step) & 1) as u16;
                for dx in 0..5u32 {
                    let xv = ((blk * 13 + step * 5 + dx * 17) % 1280) as u16;
                    words.push((2u16 << 12) | (pol << 11) | xv);
                }
                if step % 2 == 0 {
                    let vbase = (((step * 32) % 1216) as u16) | (pol << 11);
                    words.push((3u16 << 12) | vbase);
                    let mask: u32 = match (blk + step) % 5 {
                        0 => (1u32 << 1) | (1u32 << 19),
                        1 => (1u32 << 0) | (1u32 << 7) | (1u32 << 28),
                        2 => (1u32 << 2) | (1u32 << 5) | (1u32 << 14) | (1u32 << 25) | (1u32 << 31),
                        3 => 1u32 << 11,
                        _ => (1u32 << 3) | (1u32 << 30),
                    };
                    words.push((4u16 << 12) | (mask & 0xFFF) as u16);
                    words.push((4u16 << 12) | ((mask >> 12) & 0xFFF) as u16);
                    words.push((5u16 << 12) | ((mask >> 24) & 0xFF) as u16);
                }
            }
        }
        let mut payload = Vec::with_capacity(words.len() * 2);
        for w in &words {
            payload.extend_from_slice(&w.to_le_bytes());
        }
        let mut raw_bytes = hdr;
        raw_bytes.extend_from_slice(&payload);
        let raw_p = dir.join("syn.raw");
        std::fs::write(&raw_p, &raw_bytes).unwrap();

        let mut sink = VecSink { x: Vec::new(), y: Vec::new(), p: Vec::new(), t: Vec::new() };
        reference(&words, 1280, 720, |x, y, p, t| {
            sink.x.push(x);
            sink.y.push(y);
            sink.p.push(p);
            sink.t.push(t);
        });
        (raw_p, sink)
    }

    #[test]
    fn ueidx5_rejects_invalid_windows_in_all_read_modes() {
        let dir = tempfile::tempdir().unwrap();
        let (raw, reference) = make_test_raw(dir.path());
        let index = dir.path().join("recording.ueidx5");
        build_ueidx5(&raw, &index, TimeBase::Absolute, 1024, 1).unwrap();
        let reader = UeIdx4Reader::open(&raw, &index, TimeBase::Absolute).unwrap();
        let end = *reference.t.last().unwrap() + 1;
        for (start, stop) in [(-1, end), (end, end - 1)] {
            assert!(reader.read_window(start, stop).is_err());
            assert!(reader.read_batch(&[0, start], &[end, stop]).is_err());
            assert!(reader.read_batch_views(&[0, start], &[end, stop]).is_err());
        }
        assert_eq!(reader.read_window(0, end).unwrap().len(), reference.t.len());
        assert!(reader.read_window(end, end).unwrap().is_empty());
    }

    #[test]
    fn ueidx4_ueidx5_workers_views_and_batch_match_reference() {
        let dir = tempfile::tempdir().unwrap();
        let (raw_p, ref_s) = make_test_raw(dir.path());
        assert!(ref_s.t.len() > 15_000);
        let t_first = ref_s.t[0];
        let t_last = *ref_s.t.last().unwrap();

        let idx4_1 = dir.path().join("syn_1w.ueidx4");
        let idx4_2 = dir.path().join("syn_2w.ueidx4");
        let idx5_1 = dir.path().join("syn_1w.ueidx5");
        let idx5_2 = dir.path().join("syn_2w.ueidx5");
        let m41 = build_ueidx4(&raw_p, &idx4_1, TimeBase::Absolute, 1024, 1).unwrap();
        let m42 = build_ueidx4(&raw_p, &idx4_2, TimeBase::Absolute, 1024, 2).unwrap();
        let m51 = build_ueidx5(&raw_p, &idx5_1, TimeBase::Absolute, 1024, 1).unwrap();
        let m52 = build_ueidx5(&raw_p, &idx5_2, TimeBase::Absolute, 1024, 2).unwrap();
        for m in [m41, m42, m51, m52] {
            assert_eq!(m.total_events as usize, ref_s.t.len());
            assert_eq!(m.t_first, t_first);
            assert_eq!(m.t_last, t_last);
            assert!(m.monotone());
        }

        let mut t0s = Vec::new();
        let mut t1s = Vec::new();
        let span = (t_last - t_first).max(10_000);
        for i in 0..40i64 {
            let a = t_first + (span * i) / 42;
            let dur = match i % 4 {
                0 => 250,
                1 => 1000,
                2 => 5000,
                _ => 12000,
            };
            t0s.push(a);
            t1s.push(a + dur);
        }

        for idxp in [&idx4_1, &idx5_1, &idx5_2] {
            let rd = UeIdx4Reader::open(&raw_p, idxp, TimeBase::Absolute).unwrap();
            let mut arena = WinArena::new();
            for (&a, &b) in t0s.iter().zip(t1s.iter()) {
                let lo = ref_s.t.partition_point(|&v| v < a);
                let hi = ref_s.t.partition_point(|&v| v < b);
                let own = rd.read_window(a, b).unwrap();
                assert_eq!(own.x.as_slice(), &ref_s.x[lo..hi]);
                assert_eq!(own.y.as_slice(), &ref_s.y[lo..hi]);
                assert_eq!(own.p.as_slice(), &ref_s.p[lo..hi]);
                assert_eq!(own.t.as_slice(), &ref_s.t[lo..hi]);
                let v = rd.read_window_view(a, b, &mut arena).unwrap();
                assert_eq!(v.x, &ref_s.x[lo..hi]);
                assert_eq!(v.y, &ref_s.y[lo..hi]);
                assert_eq!(v.p, &ref_s.p[lo..hi]);
                assert_eq!(v.t, &ref_s.t[lo..hi]);
            }
            let (offs, bcols) = rd.read_batch(&t0s, &t1s).unwrap();
            let (starts, ends, vcols) = rd.read_batch_views(&t0s, &t1s).unwrap();
            assert_eq!(offs.len(), t0s.len() + 1);
            for i in 0..t0s.len() {
                let lo = ref_s.t.partition_point(|&v| v < t0s[i]);
                let hi = ref_s.t.partition_point(|&v| v < t1s[i]);
                let (ba, bb) = (offs[i] as usize, offs[i + 1] as usize);
                assert_eq!(&bcols.x.as_slice()[ba..bb], &ref_s.x[lo..hi]);
                assert_eq!(&bcols.y.as_slice()[ba..bb], &ref_s.y[lo..hi]);
                assert_eq!(&bcols.p.as_slice()[ba..bb], &ref_s.p[lo..hi]);
                assert_eq!(&bcols.t.as_slice()[ba..bb], &ref_s.t[lo..hi]);
                let (va, vb) = (starts[i] as usize, ends[i] as usize);
                assert_eq!(&vcols.x.as_slice()[va..vb], &ref_s.x[lo..hi]);
                assert_eq!(&vcols.y.as_slice()[va..vb], &ref_s.y[lo..hi]);
                assert_eq!(&vcols.p.as_slice()[va..vb], &ref_s.p[lo..hi]);
                assert_eq!(&vcols.t.as_slice()[va..vb], &ref_s.t[lo..hi]);
            }
        }
    }
}
