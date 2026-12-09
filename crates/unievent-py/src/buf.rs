//! Buffers the decoders write into and numpy reads from, without a copy.
//!
//! A decode chunk owns its columns ([`Cols`]); the numpy arrays handed to Python are views of that memory whose
//! `base` is a small Python object holding an `Arc` of the chunk, so the memory lives as long as any view does. A
//! buffer returns to its [`Pool`] only when the last owner is gone, so a recycled buffer is never one a view
//! can still see.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(not(target_endian = "little"))]
compile_error!("unievent-py writes OpenEB's little-endian EventCD layout");

/// One event in OpenEB's `EventCD` layout: 16 bytes, no padding bytes (`pad` is always zero).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rec {
    pub x: u16,
    pub y: u16,
    pub p: i16,
    pub pad: u16,
    pub t: i64,
}

const _: () = assert!(std::mem::size_of::<Rec>() == 16 && std::mem::align_of::<Rec>() == 8);
const _: () = assert!(std::mem::size_of::<Rec>() == std::mem::size_of::<unievent_core::EventCD>());
const _: () = {
    use std::mem::{align_of, offset_of};
    use unievent_core::EventCD;
    assert!(align_of::<Rec>() == align_of::<EventCD>());
    assert!(offset_of!(Rec, x) == offset_of!(EventCD, x));
    assert!(offset_of!(Rec, y) == offset_of!(EventCD, y));
    assert!(offset_of!(Rec, p) == offset_of!(EventCD, p));
    assert!(offset_of!(Rec, t) == offset_of!(EventCD, t));
};

/// Largest buffer (in elements) the pools keep; bigger ones (whole-file reads) are freed.
const POOL_ELEMS: usize = 1 << 24;
/// Buffers a pool keeps.
const POOL_MAX: usize = 6;

/// Recycled vectors of one element type.
pub struct Pool<T> {
    creator_pid: u32,
    free: Mutex<Vec<(Vec<T>, usize)>>,
    big: Mutex<Vec<(Vec<T>, usize)>>,
}

const BIG_MAX: usize = 2;

fn big_budget() -> usize {
    static B: OnceLock<usize> = OnceLock::new();
    *B.get_or_init(|| {
        let total = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|m| m.lines().find(|l| l.starts_with("MemTotal:")).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<usize>().ok()))
            .map_or(0, |kib| kib.saturating_mul(1024));
        (total / 8).min(8 << 30)
    })
}

#[cfg(target_os = "linux")]
fn lazy_free(p: *const u8, bytes: usize) {
    extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: std::ffi::c_int) -> std::ffi::c_int;
    }
    let page = 4096usize;
    let lo = (p as usize).div_ceil(page) * page;
    let hi = (p as usize + bytes) / page * page;
    if hi > lo {
        unsafe { madvise(lo as *mut std::ffi::c_void, hi - lo, 8) };
    }
}

#[cfg(not(target_os = "linux"))]
fn lazy_free(_: *const u8, _: usize) {}

impl<T> Pool<T> {
    pub fn new() -> Self {
        Pool { creator_pid: std::process::id(), free: Mutex::new(Vec::new()), big: Mutex::new(Vec::new()) }
    }

    pub fn take_big(&self) -> Option<(Vec<T>, usize)> {
        if self.creator_pid != std::process::id() {
            return None;
        }
        let mut g = self.big.lock().unwrap_or_else(|e| e.into_inner());
        let i = (0..g.len()).max_by_key(|&i| g[i].0.capacity())?;
        let (mut v, w) = g.swap_remove(i);
        drop(g);
        v.clear();
        if frozen_pair(&v) {
            return None;
        }
        if is_pair(&v) {
            crate::seal::checkout(v.as_ptr().cast());
        }
        Some((v, w))
    }

    fn keep_big(&self, v: Vec<T>, written: usize) {
        let size = std::mem::size_of::<T>();
        let bytes = v.capacity().saturating_mul(size);
        if size == 0 || bytes > big_budget() {
            return;
        }
        if !is_pair(&v) {
            lazy_free(v.as_ptr().cast(), bytes);
        }
        let mut g = self.big.lock().unwrap_or_else(|e| e.into_inner());
        g.push((v, written));
        if g.len() > BIG_MAX {
            let i = (0..g.len()).min_by_key(|&i| g[i].0.capacity()).unwrap_or(0);
            g.swap_remove(i);
        }
    }

    /// An empty vector with room for at least `want` elements.
    pub fn take(&self, want: usize) -> Vec<T> {
        self.take_written(want).0
    }

    pub fn take_written(&self, want: usize) -> (Vec<T>, usize) {
        // A vanished parent thread may hold the inherited cache mutex. Child allocations
        // remain usable, but never reuse or return vectors through that cache.
        if self.creator_pid != std::process::id() {
            return (Vec::with_capacity(want), 0);
        }
        if let Some((v, w)) = crate::slab::vec(want) {
            return (v, w);
        }
        if want > POOL_ELEMS {
            if let Some((v, w)) = self.take_big() {
                if v.capacity() >= want {
                    return (v, w);
                }
                self.keep_back(v, w);
            }
        }
        let (mut v, mut written) = self.free.lock().unwrap_or_else(|e| e.into_inner()).pop().unwrap_or_default();
        v.clear();
        if frozen_pair(&v) {
            (v, written) = (Vec::new(), 0);
        }
        let size = std::mem::size_of::<T>();
        // SAFETY: a vector's pointer, capacity and element alignment describe its allocation.
        let plain = || unsafe { crate::seal::alias_of(v.as_ptr().cast(), v.capacity() * size, std::mem::align_of::<T>()) }.is_none();
        if v.capacity() < want || (want.saturating_mul(size) <= crate::seal::ALIAS_MAX && plain()) {
            if let Some(a) = crate::seal::alias_vec(want) {
                return (a, 0);
            }
            v.reserve(want);
        }
        if is_pair(&v) {
            crate::seal::checkout(v.as_ptr().cast());
        }
        (v, written)
    }

    pub fn keep_back(&self, mut v: Vec<T>, written: usize) {
        v.clear();
        let mut g = self.big.lock().unwrap_or_else(|e| e.into_inner());
        g.push((v, written));
    }

    pub fn give(&self, mut v: Vec<T>) {
        if self.creator_pid != std::process::id() { return; }
        if crate::slab::owns(v.as_ptr().cast()).is_some() {
            return;
        }
        let written = v.len();
        v.clear();
        if v.capacity() > POOL_ELEMS {
            self.keep_big(v, written);
            return;
        }
        if v.capacity() == 0 {
            return;
        }
        let mut g = self.free.lock().unwrap_or_else(|e| e.into_inner());
        if g.len() < POOL_MAX {
            g.push((v, written));
        }
    }
}

fn is_pair<T>(v: &Vec<T>) -> bool {
    // SAFETY: a vector's pointer, capacity and element alignment describe its allocation.
    unsafe { crate::seal::alias_of(v.as_ptr().cast(), v.capacity() * std::mem::size_of::<T>(), std::mem::align_of::<T>()) }.is_some()
}

/// True when `v` is a double-mapped buffer that was in use at a fork ([`crate::seal::frozen`]).
fn frozen_pair<T>(v: &Vec<T>) -> bool {
    // SAFETY: a vector's pointer, capacity and element alignment describe its allocation.
    unsafe { crate::seal::alias_of(v.as_ptr().cast(), v.capacity() * std::mem::size_of::<T>(), std::mem::align_of::<T>()) }.is_some_and(|_| crate::seal::frozen(v.as_ptr().cast()))
}

/// Moves the events of `v` into storage of this process's own when `v` is being filled into a pair frozen by a fork,
/// so the fill never writes pages another process shows. A forked child refuses a fill the parent may still write.
pub fn own<T>(v: &mut Vec<T>, pool: &'static Pool<T>) -> pyo3::PyResult<()> {
    if !frozen_pair(v) {
        return Ok(());
    }
    if crate::seal::dead(v.as_ptr().cast()) {
        return Err(crate::signals::split_error());
    }
    let mut n = pool.take(v.capacity());
    // SAFETY: `n` has room for every element of `v`, which gives them up without dropping them.
    unsafe {
        std::ptr::copy_nonoverlapping(v.as_ptr(), n.as_mut_ptr(), v.len());
        n.set_len(v.len());
        v.set_len(0);
    }
    *v = n;
    Ok(())
}

struct Home<T> {
    pid: AtomicU32,
    pool: OnceLock<Pool<T>>,
    foreign: Pool<T>,
}

impl<T> Home<T> {
    const fn new() -> Self {
        Home { pid: AtomicU32::new(0), pool: OnceLock::new(), foreign: Pool { creator_pid: 0, free: Mutex::new(Vec::new()), big: Mutex::new(Vec::new()) } }
    }

    fn get(&'static self) -> &'static Pool<T> {
        let me = std::process::id();
        let owner = self.pid.compare_exchange(0, me, Ordering::AcqRel, Ordering::Acquire).unwrap_or_else(|o| o);
        if owner != 0 && owner != me {
            return self.pool.get().unwrap_or(&self.foreign);
        }
        self.pool.get_or_init(|| {
            #[cfg(test)]
            crate::seal::fault::hold(&crate::seal::fault::POOL_HOLD, &crate::seal::fault::POOL_IN);
            Pool::new()
        })
    }
}

impl<T> Default for Pool<T> {
    fn default() -> Self {
        Self::new()
    }
}

macro_rules! pool_fn {
    ($name:ident, $t:ty) => {
        pub fn $name() -> &'static Pool<$t> {
            static P: Home<$t> = Home::new();
            P.get()
        }
    };
}
pool_fn!(rec_pool, Rec);
pool_fn!(u16_pool, u16);

fn pooled_column<T: Copy + Default>(pool: &'static Pool<T>, n: usize) -> Vec<T> {
    match pool.take_big() {
        Some((mut v, w)) if v.capacity() >= n => {
            if w >= n {
                unsafe { v.set_len(n) }
            } else {
                v.resize(n, T::default());
            }
            v
        }
        Some((v, w)) => {
            pool.keep_back(v, w);
            vec![T::default(); n]
        }
        None => vec![T::default(); n],
    }
}

pub fn pooled_empty<T>(pool: &'static Pool<T>, n: usize) -> Vec<T> {
    match pool.take_big() {
        Some((v, _)) if v.capacity() >= n => v,
        Some((v, w)) => {
            pool.keep_back(v, w);
            Vec::with_capacity(n)
        }
        None => Vec::with_capacity(n),
    }
}

pub fn pooled_columns(n: usize) -> (Vec<u16>, Vec<u16>, Vec<u8>, Vec<i64>) {
    (pooled_column(u16_pool(), n), pooled_column(u16_pool(), n), pooled_column(u8_pool(), n), pooled_column(i64_pool(), n))
}
pool_fn!(u8_pool, u8);
pub fn i64_pool() -> &'static Pool<i64> {
    static P: Home<i64> = Home::new();
    P.get()
}

#[cfg(any(test, feature = "test-seams"))]
thread_local! {
    pub static SEAL_REFUSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A vector that goes back to its pool when dropped, read-only at the page level once Python can see it ([`crate::seal`]).
pub struct Buf<T: 'static> {
    v: Vec<T>,
    ptr: *mut T,
    alias: *const T,
    pool: Option<&'static Pool<T>>,
    ro: AtomicBool,
    open: AtomicBool,
    stuck: AtomicBool,
    slab: Option<usize>,
    solo: AtomicBool,
    len: usize,
    cap: usize,
    region: Option<Arc<Region>>,
}

impl<T: 'static> Buf<T> {
    pub fn pooled(v: Vec<T>, pool: &'static Pool<T>) -> Self {
        Self::sealed(v, Some(pool))
    }
    pub fn owned(v: Vec<T>) -> Self {
        Self::sealed(v, None)
    }
    fn sealed(mut v: Vec<T>, pool: Option<&'static Pool<T>>) -> Self {
        let least = crate::seal::least() / std::mem::size_of::<T>().max(1);
        if !v.is_empty() && v.capacity() < least {
            v.reserve_exact(least - v.len());
        }
        let size = std::mem::size_of::<T>();
        // SAFETY: a vector's pointer, capacity and element alignment describe its allocation.
        let alias = unsafe { crate::seal::alias_of(v.as_ptr().cast(), v.capacity() * size, std::mem::align_of::<T>()) }.map_or(std::ptr::null(), |a| a.cast::<T>());
        if !alias.is_null() {
            if crate::seal::dead(v.as_ptr().cast()) {
                crate::signals::split();
            }
            crate::seal::filled(v.as_ptr().cast());
        }
        let ptr = v.as_mut_ptr();
        let slab = crate::slab::owns(ptr.cast());
        let (len, cap) = (v.len(), v.capacity());
        Buf { v, ptr, alias, pool, ro: AtomicBool::new(false), open: AtomicBool::new(false), stuck: AtomicBool::new(false), slab, solo: AtomicBool::new(false), len, cap, region: None }
    }
    pub unsafe fn in_region(region: Arc<Region>, ptr: *mut T, len: usize, cap: usize) -> Self {
        Buf { v: Vec::new(), ptr, alias: std::ptr::null(), pool: None, ro: AtomicBool::new(false), open: AtomicBool::new(false), stuck: AtomicBool::new(false), slab: None, solo: AtomicBool::new(false), len, cap, region: Some(region) }
    }
    fn bytes(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }
    fn protect(&self, write: bool) -> bool {
        if self.region.is_some() {
            return Region::protect(self.ptr.cast(), self.bytes(), write);
        }
        if let Some(i) = self.slab {
            if write {
                self.solo.store(true, Ordering::Release);
            } else if !self.solo.load(Ordering::Acquire) && crate::slab::sealed(i, self.ptr.cast(), self.bytes()) {
                return true;
            }
        }
        if !self.alias.is_null() {
            return !write || !self.open.swap(false, Ordering::AcqRel) || self.reprotect(false);
        }
        let size = std::mem::size_of::<T>();
        crate::seal::protect(self.ptr.cast(), self.bytes(), self.cap * size, std::mem::align_of::<T>(), write)
    }
    /// Seals the pages the events fill read-only, before a NumPy view or an Arrow export lets Python see them; false
    /// when the storage cannot be sealed, and Python must then receive a copy.
    pub fn seal(&self) -> bool {
        if self.stuck.load(Ordering::Acquire) {
            return false;
        }
        if self.ro.load(Ordering::Acquire) {
            return true;
        }
        if !crate::seal::enabled() {
            return false;
        }
        #[cfg(any(test, feature = "test-seams"))]
        if SEAL_REFUSED.get() {
            return false;
        }
        if !self.protect(false) {
            return false;
        }
        self.ro.store(true, Ordering::Release);
        true
    }
    pub fn seal_always(&self) -> bool {
        if self.stuck.load(Ordering::Acquire) {
            return false;
        }
        if self.ro.load(Ordering::Acquire) {
            return true;
        }
        #[cfg(any(test, feature = "test-seams"))]
        if SEAL_REFUSED.get() {
            return false;
        }
        if !self.protect(false) {
            return false;
        }
        self.ro.store(true, Ordering::Release);
        true
    }
    fn reprotect(&self, write: bool) -> bool {
        crate::seal::alias_protect(self.ptr.cast(), self.cap * std::mem::size_of::<T>(), write)
    }
    /// Makes the storage writable at the address Python saw, for `take()`; false when the kernel refuses or it could
    /// not be sealed again after an earlier refusal. A refusal leaves the storage sealed ([`Self::shut`]).
    pub fn open(&self) -> bool {
        if self.stuck.load(Ordering::Acquire) {
            return false;
        }
        let opened = if self.alias.is_null() {
            self.unseal()
        } else {
            self.open.store(true, Ordering::Release);
            self.ro.store(true, Ordering::Release);
            self.reprotect(true)
        };
        if !opened {
            self.shut();
        }
        opened
    }
    /// Seals storage `open` made writable again, for a `take()` that fails after opening it; when the kernel refuses,
    /// the storage is never exported again and Python receives copies.
    pub fn shut(&self) -> bool {
        let sealed = if self.alias.is_null() { self.protect(false) } else { self.reprotect(false) };
        self.ro.store(true, Ordering::Release);
        if sealed {
            self.open.store(false, Ordering::Release);
        } else {
            self.stuck.store(true, Ordering::Release);
        }
        sealed
    }
    /// Makes sealed storage writable again; false when the kernel refuses.
    pub fn unseal(&self) -> bool {
        if self.ro.load(Ordering::Acquire) {
            if !self.protect(true) {
                return false;
            }
            self.ro.store(false, Ordering::Release);
        }
        true
    }
    #[inline]
    pub fn private(&self, a: usize, b: usize) -> Option<(Private, *const T)> {
        let r = self.region.as_ref()?;
        if a > b || b > self.len {
            return None;
        }
        let (m, p) = r.private(self.ptr.wrapping_add(a).cast_const().cast(), (b - a) * std::mem::size_of::<T>())?;
        Some((m, p.cast()))
    }
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `ptr` is the vector's own pointer, taken at seal time; the vector is never touched again until drop.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    /// The events as Python may see them: the read-only mapping of a sealed double-mapped buffer, else the storage.
    #[inline]
    pub fn shown(&self) -> &[T] {
        if self.alias.is_null() || !self.ro.load(Ordering::Acquire) {
            return self.as_slice();
        }
        // SAFETY: `alias` maps the same pages as `ptr` read-only for the buffer's whole capacity and lives as long as it.
        unsafe { std::slice::from_raw_parts(self.alias, self.len) }
    }
    /// # Safety
    /// No other owner may read or write the buffer while the view lives: `take()` calls it only when it holds the
    /// chunk's only reference and the storage is unsealed.
    pub unsafe fn handover(&self, a: usize, b: usize) -> numpy::ndarray::ArrayViewMut1<'_, T> {
        assert!(a <= b && b <= self.len);
        if !self.alias.is_null() {
            // SAFETY: the view keeps the address Python saw; `take()` opens that mapping for writes before it returns
            // the view and drops the view if the kernel refuses, and the caller guarantees no other owner can read it.
            return unsafe { numpy::ndarray::ArrayViewMut1::from_shape_ptr(b - a, self.alias.cast_mut().add(a)) };
        }
        assert!(!self.ro.load(Ordering::Acquire), "take() builds writable views only over unsealed storage");
        // SAFETY: the range lies inside the vector, and the caller guarantees no other owner can read it.
        unsafe { numpy::ndarray::ArrayViewMut1::from_shape_ptr(b - a, self.ptr.add(a)) }
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }
    /// True when the storage is a pair a fork froze: `take()` must copy it.
    pub fn frozen(&self) -> bool {
        !self.alias.is_null() && crate::seal::frozen(self.ptr.cast())
    }
    fn slab_end(&self) -> Option<(usize, usize)> {
        self.slab.map(|i| (i, self.ptr as usize + self.bytes()))
    }
}

// SAFETY: `ptr` is the vector's own heap pointer; sharing follows the element type, as for `Vec<T>`.
unsafe impl<T: Send> Send for Buf<T> {}
unsafe impl<T: Sync> Sync for Buf<T> {}

impl<T: 'static> Drop for Buf<T> {
    fn drop(&mut self) {
        if self.region.is_some() {
            return;
        }
        if self.slab.is_some() {
            crate::slab::wrote(self.ptr.cast::<u8>(), self.bytes(), crate::slab::key::<T>());
            return;
        }
        if !self.unseal() {
            std::mem::forget(std::mem::take(&mut self.v));
        } else if let Some(p) = self.pool {
            p.give(std::mem::take(&mut self.v));
        }
    }
}

pub struct Region {
    base: *mut u8,
    bytes: usize,
    fd: i32,
    privs: Arc<std::sync::atomic::AtomicUsize>,
    born: (u32, u64),
}

pub struct Private {
    base: *mut u8,
    bytes: usize,
    privs: Option<Arc<std::sync::atomic::AtomicUsize>>,
}

unsafe impl Send for Private {}
unsafe impl Sync for Private {}

impl Drop for Private {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe {
            region_sys::munmap(self.base.cast(), self.bytes);
        }
        if let Some(c) = self.privs.take() {
            c.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

static SPARE_REGION: Mutex<Option<Region>> = Mutex::new(None);

fn retire(r: Option<Region>) {
    if let Some(mut r) = r {
        r.born = (0, 0);
    }
}

#[cfg(all(target_os = "linux", not(miri)))]
fn region_epoch() -> (u32, u64) {
    (std::process::id(), crate::seal::forks())
}

#[cfg(not(all(target_os = "linux", not(miri))))]
fn region_epoch() -> (u32, u64) {
    (std::process::id(), 0)
}

fn spare_region(bytes: usize, align: usize) -> Option<Region> {
    let mut g = SPARE_REGION.lock().unwrap_or_else(|e| e.into_inner());
    let fits = g.as_ref().is_some_and(|r| r.born == region_epoch() && r.bytes >= bytes && r.bytes / 2 <= bytes && r.base as usize % align == 0);
    if fits {
        return g.take();
    }
    let old = g.take();
    drop(g);
    retire(old);
    None
}

unsafe impl Send for Region {}
unsafe impl Sync for Region {}

#[cfg(target_os = "linux")]
mod region_sys {
    use std::ffi::{c_int, c_void};
    extern "C" {
        pub fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> c_int;
        pub fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
        pub fn memfd_create(name: *const std::ffi::c_char, flags: std::ffi::c_uint) -> c_int;
        pub fn ftruncate(fd: c_int, len: i64) -> c_int;
        pub fn close(fd: c_int) -> c_int;
        pub fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }
    pub const MADV_POPULATE_WRITE: c_int = 23;
    pub const PROT_NONE: c_int = 0;
    pub const PROT_READ: c_int = 1;
    pub const MAP_SHARED: c_int = 1;
    pub const MAP_FIXED: c_int = 0x10;
    pub const PROT_WRITE: c_int = 2;
    pub const MAP_PRIVATE: c_int = 2;
    pub const MAP_ANONYMOUS: c_int = 0x20;
}

impl Region {
    #[cfg(target_os = "linux")]
    pub fn map(bytes: usize, align: usize) -> Option<Region> {
        use region_sys::*;
        use std::ffi::c_void;
        let page = crate::seal::least();
        if bytes == 0 || page == 0 || !align.is_power_of_two() || align < page || bytes % page != 0 {
            return None;
        }
        if let Some(r) = spare_region(bytes, align) {
            return Some(r);
        }
        let len = bytes.checked_add(align)?;
        let mut fd = unsafe { memfd_create(c"event-vision-sdk-columns".as_ptr(), 1) };
        if fd >= 0 && unsafe { ftruncate(fd, bytes as i64) } != 0 {
            unsafe { close(fd) };
            fd = -1;
        }
        let prot = if fd >= 0 { PROT_NONE } else { PROT_READ | PROT_WRITE };
        let p = unsafe { mmap(std::ptr::null_mut(), len, prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) };
        if p as isize == -1 {
            if fd >= 0 {
                unsafe { close(fd) };
            }
            return None;
        }
        let start = p as usize;
        let base = (start + align - 1) & !(align - 1);
        let (head, tail) = (base - start, start + len - base - bytes);
        unsafe {
            if head > 0 {
                munmap(p, head);
            }
            if tail > 0 {
                munmap((base + bytes) as *mut c_void, tail);
            }
            if fd >= 0 && mmap(base as *mut c_void, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0) as usize != base {
                munmap(base as *mut c_void, bytes);
                close(fd);
                return None;
            }
        }
        Some(Region { base: base as *mut u8, bytes, fd, privs: Arc::new(std::sync::atomic::AtomicUsize::new(0)), born: region_epoch() })
    }
    #[cfg(target_os = "linux")]
    pub fn private(&self, at: *const u8, len: usize) -> Option<(Private, *const u8)> {
        use region_sys::*;
        let page = crate::seal::least();
        let off = (at as usize).checked_sub(self.base as usize)?;
        if self.fd < 0 || len == 0 || page == 0 || off.checked_add(len)? > self.bytes {
            return None;
        }
        let lo = off / page * page;
        let n = (off + len - lo).div_ceil(page) * page;
        let p = unsafe { mmap(std::ptr::null_mut(), n, PROT_READ | PROT_WRITE, MAP_PRIVATE, self.fd, lo as i64) };
        if p as isize == -1 {
            return None;
        }
        self.privs.fetch_add(1, Ordering::AcqRel);
        Some((Private { base: p.cast(), bytes: n, privs: Some(self.privs.clone()) }, p.cast::<u8>().wrapping_add(off - lo).cast_const()))
    }
    #[cfg(not(target_os = "linux"))]
    pub fn private(&self, _: *const u8, _: usize) -> Option<(Private, *const u8)> {
        None
    }
    #[cfg(not(target_os = "linux"))]
    pub fn map(_: usize, _: usize) -> Option<Region> {
        None
    }
    #[cfg(target_os = "linux")]
    pub fn populate(&self, at: *mut u8, len: usize) {
        let page = crate::seal::least();
        let (lo, hi) = ((at as usize).max(self.base as usize), (at as usize).saturating_add(len).min(self.base as usize + self.bytes));
        if self.fd < 0 || page == 0 || lo >= hi {
            return;
        }
        let a = lo / page * page;
        unsafe { region_sys::madvise(a as *mut std::ffi::c_void, hi.div_ceil(page) * page - a, region_sys::MADV_POPULATE_WRITE) };
    }
    #[cfg(not(target_os = "linux"))]
    pub fn populate(&self, _: *mut u8, _: usize) {}
    pub fn base(&self) -> *mut u8 {
        self.base
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    #[cfg(target_os = "linux")]
    fn protect(p: *const u8, bytes: usize, write: bool) -> bool {
        use region_sys::*;
        let page = crate::seal::least();
        if bytes == 0 {
            return true;
        }
        if page == 0 || p as usize & (page - 1) != 0 {
            return false;
        }
        unsafe { mprotect(p as *mut std::ffi::c_void, bytes.div_ceil(page) * page, if write { PROT_READ | PROT_WRITE } else { PROT_READ }) == 0 }
    }
    #[cfg(not(target_os = "linux"))]
    fn protect(_: *const u8, bytes: usize, _: bool) -> bool {
        bytes == 0
    }
}

impl Region {
    #[cfg(target_os = "linux")]
    fn resident(&self) -> usize {
        extern "C" {
            fn fstat(fd: std::ffi::c_int, buf: *mut u64) -> std::ffi::c_int;
        }
        let mut st = [0u64; 32];
        if self.fd < 0 || unsafe { fstat(self.fd, st.as_mut_ptr()) } != 0 {
            return usize::MAX;
        }
        (st[8] as usize).saturating_mul(512)
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if self.fd >= 0 && self.privs.load(Ordering::Acquire) == 0 && self.born == region_epoch() && self.resident() <= big_budget() && Region::protect(self.base, self.bytes, true) {
            let keep = Region { base: std::mem::replace(&mut self.base, std::ptr::null_mut()), bytes: self.bytes, fd: std::mem::replace(&mut self.fd, -1), privs: Arc::new(std::sync::atomic::AtomicUsize::new(0)), born: self.born };
            let old = SPARE_REGION.lock().unwrap_or_else(|e| e.into_inner()).replace(keep);
            retire(old);
            return;
        }
        #[cfg(target_os = "linux")]
        unsafe {
            region_sys::munmap(self.base.cast(), self.bytes);
            if self.fd >= 0 {
                region_sys::close(self.fd);
            }
        }
    }
}

/// Which layout a stream or read produces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Aos,
    Soa,
}

impl Layout {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "aos" | "records" => Ok(Layout::Aos),
            "soa" | "columns" => Ok(Layout::Soa),
            o => Err(format!("layout must be 'aos' or 'soa', not '{o}'")),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Layout::Aos => "aos",
            Layout::Soa => "soa",
        }
    }
}

/// The columns of one chunk.
pub enum Cols {
    Aos(Buf<Rec>),
    Soa { x: Buf<u16>, y: Buf<u16>, p: Buf<u8>, t: Buf<i64> },
}

/// A decoded run of events with the facts the slicer needs. Immutable once built.
pub struct ChunkData {
    pub cols: Cols,
    /// Event times never step back inside this chunk.
    pub mono: bool,
    pub geometry: (u16, u16),
}

impl ChunkData {
    #[inline]
    pub fn len(&self) -> usize {
        match &self.cols {
            Cols::Aos(b) => b.len(),
            Cols::Soa { t, .. } => t.len(),
        }
    }

    pub fn layout(&self) -> Layout {
        match &self.cols {
            Cols::Aos(_) => Layout::Aos,
            Cols::Soa { .. } => Layout::Soa,
        }
    }

    /// Seals every column before an Arrow export hands them out; false when one cannot be sealed.
    pub fn seal(&self) -> bool {
        match &self.cols {
            Cols::Aos(b) => b.seal(),
            Cols::Soa { x, y, p, t } => x.seal() & y.seal() & p.seal() & t.seal(),
        }
    }

    pub fn slab_end(&self) -> Option<(usize, usize)> {
        match &self.cols {
            Cols::Aos(b) => b.slab_end(),
            Cols::Soa { .. } => None,
        }
    }

    /// True when a column is a pair a fork froze ([`Buf::frozen`]).
    pub fn frozen(&self) -> bool {
        match &self.cols {
            Cols::Aos(b) => b.frozen(),
            Cols::Soa { x, y, p, t } => x.frozen() || y.frozen() || p.frozen() || t.frozen(),
        }
    }

    /// Makes every column writable again (for `take()`); false when the kernel refuses. A refusal seals the columns
    /// already opened again, and a column the kernel will not seal again is never exported again.
    pub fn unseal(&self) -> bool {
        match &self.cols {
            Cols::Aos(b) => b.open(),
            Cols::Soa { x, y, p, t } => {
                let open: [&dyn Fn() -> bool; 4] = [&|| x.open(), &|| y.open(), &|| p.open(), &|| t.open()];
                let shut: [&dyn Fn() -> bool; 4] = [&|| x.shut(), &|| y.shut(), &|| p.shut(), &|| t.shut()];
                let Some(n) = open.iter().position(|o| !o()) else { return true };
                shut[..n].iter().for_each(|s| {
                    s();
                });
                false
            }
        }
    }

    #[inline]
    pub fn t_at(&self, i: usize) -> i64 {
        match &self.cols {
            Cols::Aos(b) => b.as_slice()[i].t,
            Cols::Soa { t, .. } => t.as_slice()[i],
        }
    }

    /// First index in `[from, to)` whose time is `>= bound`, in stream order; `to` when there is none. Binary search
    /// when the chunk's times never step back, a scan when they do.
    pub fn first_at_or_after(&self, from: usize, to: usize, bound: i64) -> usize {
        if from >= to {
            return to;
        }
        if self.mono {
            let (mut lo, mut hi) = (from, to);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if self.t_at(mid) < bound {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            lo
        } else {
            match &self.cols {
                Cols::Aos(b) => b.as_slice()[from..to].iter().position(|r| r.t >= bound).map_or(to, |i| from + i),
                Cols::Soa { t, .. } => t.as_slice()[from..to].iter().position(|&v| v >= bound).map_or(to, |i| from + i),
            }
        }
    }

    /// Copies events `[a, b)` of `self` onto the end of the vectors of `dst` (same layout).
    pub fn copy_range_to(&self, a: usize, b: usize, dst: &mut Vecs) {
        match (&self.cols, dst) {
            (Cols::Aos(s), Vecs::Aos(d)) => d.extend_from_slice(&s.as_slice()[a..b]),
            (Cols::Soa { x, y, p, t }, Vecs::Soa { x: dx, y: dy, p: dp, t: dt }) => {
                dx.extend_from_slice(&x.as_slice()[a..b]);
                dy.extend_from_slice(&y.as_slice()[a..b]);
                dp.extend_from_slice(&p.as_slice()[a..b]);
                dt.extend_from_slice(&t.as_slice()[a..b]);
            }
            _ => unreachable!("layouts are checked by the caller"),
        }
    }
}

/// Plain vectors of one layout, being filled.
pub enum Vecs {
    Aos(Vec<Rec>),
    Soa { x: Vec<u16>, y: Vec<u16>, p: Vec<u8>, t: Vec<i64> },
}

impl Vecs {
    pub fn new(layout: Layout, cap: usize) -> Vecs {
        match layout {
            Layout::Aos => Vecs::Aos(rec_pool().take(cap)),
            Layout::Soa => Vecs::Soa { x: u16_pool().take(cap), y: u16_pool().take(cap), p: u8_pool().take(cap), t: i64_pool().take(cap) },
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Vecs::Aos(v) => v.len(),
            Vecs::Soa { t, .. } => t.len(),
        }
    }

    /// Moves any vector a fork froze mid-fill to storage of this process's own ([`own`]).
    pub fn own(&mut self) -> pyo3::PyResult<()> {
        match self {
            Vecs::Aos(v) => own(v, rec_pool()),
            Vecs::Soa { x, y, p, t } => {
                own(x, u16_pool())?;
                own(y, u16_pool())?;
                own(p, u8_pool())?;
                own(t, i64_pool())
            }
        }
    }

    /// Seals the vectors into an immutable chunk that returns them to the pools when dropped.
    pub fn seal(self, mono: bool, geometry: (u16, u16)) -> ChunkData {
        let cols = match self {
            Vecs::Aos(v) => Cols::Aos(Buf::pooled(v, rec_pool())),
            Vecs::Soa { x, y, p, t } => Cols::Soa { x: Buf::pooled(x, u16_pool()), y: Buf::pooled(y, u16_pool()), p: Buf::pooled(p, u8_pool()), t: Buf::pooled(t, i64_pool()) },
        };
        ChunkData { cols, mono, geometry }
    }
}

/// A run of one chunk: the unit the slicer moves around without copying.
#[derive(Clone)]
pub struct Piece {
    pub data: Arc<ChunkData>,
    pub off: usize,
    pub len: usize,
}

impl Piece {
    pub fn whole(data: Arc<ChunkData>) -> Piece {
        let len = data.len();
        Piece { data, off: 0, len }
    }
    #[inline]
    pub fn first_t(&self) -> i64 {
        self.data.t_at(self.off)
    }
    #[inline]
    pub fn last_t(&self) -> i64 {
        self.data.t_at(self.off + self.len - 1)
    }
}

/// The pieces of one delivered slice, stitched into one chunk when it has more than one.
pub fn stitch(pieces: &[Piece], layout: Layout, geometry: (u16, u16)) -> Piece {
    if pieces.len() == 1 {
        return pieces[0].clone();
    }
    let total: usize = pieces.iter().map(|p| p.len).sum();
    let mut v = Vecs::new(layout, total);
    let mut mono = true;
    let mut prev: Option<i64> = None;
    for p in pieces {
        if p.len == 0 {
            continue;
        }
        mono &= p.data.mono && prev.map_or(true, |t| t <= p.first_t());
        prev = Some(p.last_t());
        p.data.copy_range_to(p.off, p.off + p.len, &mut v);
    }
    Piece::whole(Arc::new(v.seal(mono, geometry)))
}


#[cfg(test)]
mod fork_tests {
    use super::*;

    #[test]
    fn a_big_take_reuses_a_big_buffer_given_back() {
        let pool = Pool::<u32>::new();
        let n = POOL_ELEMS + 9;
        let v: Vec<u32> = vec![3; n];
        let at = v.as_ptr() as usize;
        pool.give(v);
        let (again, written) = pool.take_written(n - 2);
        assert_eq!((again.as_ptr() as usize, again.len(), written), (at, 0, n));
        let (fresh, _) = pool.take_written(n);
        assert!(fresh.capacity() >= n && fresh.as_ptr() as usize != at);
    }

    #[test]
    fn pooled_columns_have_the_asked_length_and_reuse_given_back_storage() {
        let n = (POOL_ELEMS + 5) as usize;
        let (x, y, p, t) = pooled_columns(n);
        assert_eq!((x.len(), y.len(), p.len(), t.len()), (n, n, n, n));
        assert!(t.iter().all(|&v| v == 0) && p.iter().all(|&v| v == 0));
        let at = t.as_ptr() as usize;
        i64_pool().give(t);
        let again = pooled_empty(i64_pool(), n - 1);
        assert_eq!((again.len(), again.as_ptr() as usize), (0, at), "a big column given back must be taken again");
        i64_pool().give(again);
        let small = pooled_empty(i64_pool(), 2 * n);
        assert!(small.capacity() >= 2 * n);
        drop((x, y, p));
    }

    #[test]
    fn today_inherited_pool_neither_takes_nor_returns_parent_buffers() {
        let mut pool = Pool::<u8>::new();
        pool.give(Vec::with_capacity(64));
        pool.creator_pid = std::process::id().wrapping_add(1);
        let fresh = pool.take(0);
        assert_eq!(fresh.capacity(), 0, "child reused an inherited cache buffer");
        pool.give(Vec::with_capacity(32));
        assert_eq!(pool.free.lock().unwrap().len(), 1, "child returned a buffer to its inherited cache");
    }
}

#[cfg(all(test, target_os = "linux", not(miri)))]
mod seal_tests {
    use super::*;

    fn perms(at: usize) -> String {
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        maps.lines().find_map(|l| {
            let (range, rest) = l.split_once(' ')?;
            let (a, b) = range.split_once('-')?;
            let (a, b) = (usize::from_str_radix(a, 16).ok()?, usize::from_str_radix(b, 16).ok()?);
            (a <= at && at < b).then(|| rest[..4].to_string())
        }).unwrap()
    }

    #[test]
    fn today_sealed_storage_is_read_only() {
        let n = crate::seal::MIN_BYTES / 8;
        let b = Buf::pooled(vec![7i64; n], i64_pool());
        let at = b.as_slice().as_ptr() as usize;
        b.seal();
        assert!(perms(at).starts_with("r-"), "SEALED_STORAGE_MUST_BE_READ_ONLY");
        assert!(perms(at + n * 8 - 1).starts_with("r-"), "the last event is sealed too");
        assert!(b.unseal() && perms(at).starts_with("rw"), "unseal makes the storage writable for take()");
        let again = Buf::pooled(vec![7i64; n], i64_pool());
        let at = again.as_slice().as_ptr() as usize;
        again.seal();
        drop(again);
        assert!(perms(at).starts_with("rw"), "a sealed buffer returns to its pool writable");
        let small = Buf::owned(vec![7i64; 16]);
        assert!(small.seal() && perms(small.as_slice().as_ptr() as usize).starts_with("r-"), "SMALL_STORAGE_MUST_BE_SEALED");
        drop(b);
    }

    #[test]
    fn today_storage_stays_writable_until_python_sees_it() {
        let n = crate::seal::MIN_BYTES / 8;
        let b = Buf::pooled(vec![7i64; n], i64_pool());
        assert!(perms(b.as_slice().as_ptr() as usize).starts_with("rw"), "SEAL_WAITS_FOR_EXPOSURE");
        let mut v = Vec::<i64>::with_capacity(4 * n);
        v.extend(0..16);
        let small = Buf::pooled(v, i64_pool());
        small.seal();
        assert!(perms(small.as_slice().as_ptr() as usize + crate::seal::least()).starts_with("rw"), "SEAL_COVERS_EVENTS_NOT_CAPACITY");
        let mut v = Vec::<i64>::with_capacity(4 * n);
        v.extend(0..n as i64);
        let full = Buf::pooled(v, i64_pool());
        full.seal();
        let at = full.as_slice().as_ptr() as usize;
        assert!(perms(at + n * 8 - 1).starts_with("r-") && perms(at + n * 8).starts_with("rw"), "SEAL_STOPS_AT_THE_LAST_EVENT");
    }

    fn gone(at: usize) -> bool {
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        !maps.lines().any(|l| {
            let r = l.split(' ').next().unwrap().split_once('-').unwrap();
            usize::from_str_radix(r.0, 16).unwrap() <= at && at < usize::from_str_radix(r.1, 16).unwrap()
        })
    }

    #[test]
    fn today_pooled_storage_is_shown_through_its_read_only_alias() {
        if !pairs_on() {
            return;
        }
        use crate::seal::{alias_vec, bound_for, pairs, set_bound};
        let pool: &'static Pool<i64> = Box::leak(Box::new(Pool::new()));
        pool.give(Vec::with_capacity(1 << 16));
        let mut v = pool.take(1000);
        assert!(unsafe { crate::seal::alias_of(v.as_ptr().cast(), v.capacity() * 8, 8) }.is_some(), "POOLS_MUST_PREFER_DOUBLE_MAPPED_STORAGE");
        v.extend(0..1000);
        let b = Buf::pooled(v, pool);
        let rw = b.as_slice().as_ptr() as usize;
        assert!(b.seal());
        let shown = b.shown().as_ptr() as usize;
        assert!(shown != rw && perms(shown).starts_with("r-"), "EXPOSED_STORAGE_MUST_BE_THE_READ_ONLY_ALIAS");
        assert!(perms(rw).starts_with("rw"), "SEALING_A_DOUBLE_MAPPED_BUFFER_NEEDS_NO_MPROTECT");
        assert_eq!(b.shown(), b.as_slice());
        drop(b);
        assert_eq!(pool.take(1000).as_ptr() as usize, rw, "a dropped buffer is reused with its pair");

        let mut g: Vec<i64> = alias_vec(1000).unwrap();
        g.extend(0..1000);
        g.extend(1000..6000);
        assert!(unsafe { crate::seal::alias_of(g.as_ptr().cast(), g.capacity() * 8, 8) }.is_some(), "a grown buffer stays double-mapped");
        g.extend(6000..(5 << 20) / 8);
        assert!(g.iter().enumerate().all(|(i, &x)| x == i as i64), "GROWN_ALIAS_STORAGE_MUST_KEEP_ITS_VALUES");
        drop(g);

        let many: Vec<Vec<u8>> = (0..20).map(|_| alias_vec::<u8>(3 << 20).unwrap()).collect();
        let at: Vec<usize> = many.iter().map(|v| v.as_ptr() as usize).collect();
        drop(many);
        assert_eq!(at.iter().filter(|&&a| gone(a)).count(), 4, "POOLED_PAIRS_MUST_BE_BOUNDED");

        let before = pairs().2;
        let keep: Vec<Vec<u8>> = (0..16).map(|_| alias_vec::<u8>(3 << 20).unwrap()).collect();
        let old = set_bound(0);
        assert!(alias_vec::<u8>(3 << 20).is_none() && pairs().2 > before, "AN_EXHAUSTED_ARENA_MUST_REFUSE");
        let mut v = Pool::<u8>::new().take(3 << 20);
        v.resize(3 << 20, 1);
        let plain = Buf::owned(v);
        assert!(plain.alias.is_null() && plain.seal() && perms(plain.shown().as_ptr() as usize).starts_with("r-"), "AN_EXHAUSTED_ARENA_FALLS_BACK_TO_SEALED_STORAGE");
        set_bound(old);
        drop((keep, plain));
        assert_eq!((bound_for(65530), bound_for(1000), bound_for(0)), (1024, 62, 0), "MAPPING_LIMIT_BOUNDS_THE_PAIRS");
    }

    #[test]
    fn today_a_failed_take_leaves_no_column_writable() {
        if !pairs_on() {
            return;
        }
        use crate::seal::fault::fail_calls;
        let chunk = |k: i64| {
            let mut v = Vecs::new(Layout::Soa, 1000);
            let Vecs::Soa { x, y, p, t } = &mut v else { unreachable!() };
            x.extend([1u16; 1000]);
            y.extend([2u16; 1000]);
            p.extend([1u8; 1000]);
            t.extend(k..k + 1000);
            v.seal(true, (8, 8))
        };
        let data = chunk(0);
        let Cols::Soa { x, y, .. } = &data.cols else { unreachable!() };
        assert!(!x.alias.is_null() && !y.alias.is_null() && data.seal());
        fail_calls(&[2]);
        assert!(!data.unseal(), "the second column's mprotect was made to fail");
        assert!(data.seal() && perms(x.shown().as_ptr() as usize).starts_with("r-"), "A_FAILED_TAKE_MUST_LEAVE_NO_COLUMN_WRITABLE");
        let stuck = chunk(5);
        assert!(stuck.seal());
        fail_calls(&[2, 4]);
        assert!(!stuck.unseal(), "the second column fails to open and the first fails to close again");
        fail_calls(&[]);
        assert!(!stuck.seal() && !stuck.unseal(), "STORAGE_THAT_CANNOT_BE_RESEALED_MUST_NEVER_BE_EXPORTED");
    }

    #[test]
    fn today_over_aligned_storage_is_never_taken_for_a_pair() {
        #[repr(C, align(8192))]
        #[derive(Clone, Copy)]
        struct Wide([u8; 8192]);
        let pool: &'static Pool<Wide> = Box::leak(Box::new(Pool::new()));
        for _ in 0..8 {
            pool.give(Vec::with_capacity(1));
            let mut v = pool.take(1);
            v.push(Wide([1; 8192]));
            let b = Buf::pooled(v, pool);
            b.seal();
            assert!(b.alias.is_null() && b.shown().as_ptr() == b.as_slice().as_ptr(), "an over-aligned pool buffer is shown as itself");
        }
        let least = crate::seal::least();
        let wide = std::alloc::Layout::from_size_align(least, 2 * least).unwrap();
        // SAFETY: a nonzero size and a power-of-two alignment.
        let at = unsafe { std::alloc::alloc(wide) };
        let probes = crate::seal::fault::PROBES.with(|n| n.get());
        // SAFETY: `at` starts a live allocation made with this layout.
        let none = unsafe { crate::seal::alias_of(at, least, 2 * least) }.is_none();
        assert!(none && crate::seal::fault::PROBES.with(|n| n.get()) == probes, "AN_OVER_ALIGNED_ALLOCATION_IS_NOT_A_PAIR");
        // SAFETY: `at` was allocated above with `wide`.
        unsafe { std::alloc::dealloc(at, wide) };
    }

    #[test]
    #[cfg(debug_assertions)]
    fn today_a_pointer_inside_an_allocation_trips_the_probe() {
        let least = crate::seal::least();
        let mut room = vec![0usize; 3 * least / 8];
        let at = (room.as_mut_ptr() as usize + 2 * least - 1) & !(least - 1);
        // SAFETY: `at` lies at least one page inside `room`, so the word before it is `room`'s own.
        unsafe { (at as *mut usize).sub(1).write(1) };
        // SAFETY: deliberately broken: `at` is inside `room`, not the start of an allocation; the probe must notice.
        let caught = std::panic::catch_unwind(|| unsafe { crate::seal::alias_of(at as *const u8, least, least) });
        assert!(caught.is_err(), "the debug probe must refuse a pointer inside an allocation");
    }

    fn pairs_on() -> bool {
        std::env::var_os("EVENT_VISION_SDK_DOUBLE_MAP").map_or(true, |v| v != "0")
    }

    fn alone(test: &str) -> (bool, String) {
        alone_with(test, None)
    }

    fn alone_with(test: &str, opt_in: Option<&str>) -> (bool, String) {
        let exe = std::env::current_exe().unwrap();
        let mut c = std::process::Command::new(exe);
        match opt_in {
            Some(v) => c.env("EVENT_VISION_SDK_DOUBLE_MAP", v),
            None => c.env_remove("EVENT_VISION_SDK_DOUBLE_MAP"),
        };
        let out = c.args(["--exact", test, "--ignored", "--nocapture", "--test-threads=1"]).output().unwrap();
        (out.status.success(), format!("status={}\n{}\n{}", out.status, String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
    }

    #[test]
    #[ignore = "launched by the parent test in a process of its own"]
    fn opted_out_child() {
        let v = i64_pool().take(1000);
        assert!(!is_pair(&v) && crate::seal::alias_vec::<u8>(1 << 20).is_none() && crate::seal::pairs().0 == 0, "a pair was made after the opt-out");
        assert_eq!(crate::seal::pairs().1, 0, "the pairs were initialized after the opt-out");
    }

    #[test]
    #[ignore = "launched by the parent test in a process of its own"]
    fn pool_init_fork_child() {
        use crate::seal::fault::{POOL_HOLD, POOL_IN};
        POOL_HOLD.store(true, Ordering::Release);
        let init = std::thread::spawn(|| u8_pool().take(10).capacity());
        while !POOL_IN.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        // SAFETY: the forked child runs only the code below and ends with `_exit`.
        let pid = unsafe { fork() };
        if pid == 0 {
            let v = u8_pool().take(1000);
            let ok = v.capacity() >= 1000;
            u8_pool().give(v);
            // SAFETY: the forked child ends here.
            unsafe { _exit(if ok { 0 } else { 3 }) };
        }
        let child = reaped(pid, 60);
        POOL_HOLD.store(false, Ordering::Release);
        assert!(init.join().unwrap() >= 10, "the parent's initialization finishes");
        assert_eq!(child, Some(0), "the child's first pool read did not complete in 60 s");
    }

    #[test]
    fn today_a_fork_during_pool_initialization_never_hangs_the_child() {
        let (ok, report) = alone("buf::seal_tests::pool_init_fork_child");
        assert!(ok, "A_FORK_DURING_POOL_INITIALIZATION_MUST_NOT_HANG_THE_CHILD: {report}");
    }

    #[test]
    #[ignore = "launched by the parent test in a process of its own"]
    fn default_child() {
        let v = i64_pool().take(1000);
        assert!(is_pair(&v) && crate::seal::pairs().0 > 0, "no pair was made by default");
    }

    #[test]
    fn today_pairs_are_on_unless_opted_out() {
        let (ok, report) = alone_with("buf::seal_tests::opted_out_child", Some("0"));
        assert!(ok, "PAIRS_MUST_STAY_OFF_AFTER_THE_OPT_OUT: {report}");
        let (ok, report) = alone_with("buf::seal_tests::default_child", None);
        assert!(ok, "PAIRS_MUST_BE_ON_BY_DEFAULT: {report}");
    }

    #[test]
    #[ignore = "launched by the parent test in a process of its own"]
    fn registration_failure_child() {
        crate::seal::fault::REGISTRATION_FAILS.store(true, Ordering::Relaxed);
        let v = i64_pool().take(1000);
        assert!(crate::seal::alias_vec::<u8>(1 << 20).is_none(), "no pair after a failed registration");
        assert!(unsafe { crate::seal::alias_of(v.as_ptr().cast(), v.capacity() * 8, 8) }.is_none(), "no pooled pair after a failed registration");
    }

    #[test]
    fn today_a_failed_fork_registration_disables_pairs() {
        let (ok, report) = alone("buf::seal_tests::registration_failure_child");
        assert!(ok, "A_FAILED_FORK_REGISTRATION_MUST_DISABLE_PAIRS: {report}");
    }

    #[test]
    #[ignore = "launched by the parent test in a process of its own"]
    fn freeze_child() {
        use crate::seal::{alias_vec, fork_now, frozen};
        let pool: &'static Pool<i64> = Box::leak(Box::new(Pool::new()));
        let mut resized: Vec<i64> = alias_vec(1000).unwrap();
        let mut filling: Vec<i64> = alias_vec(1000).unwrap();
        let mut late: Vec<i64> = alias_vec(1000).unwrap();
        resized.extend(0..600);
        filling.extend(0..10);
        late.extend(0..20);
        let mut v = pool.take(1000);
        v.extend(0..1000);
        let shown = Buf::pooled(v, pool);
        assert!(!shown.alias.is_null() && shown.seal());
        let rw = shown.as_slice().as_ptr() as usize;
        drop((0..3).map(|_| alias_vec::<i64>(1000).unwrap()).collect::<Vec<_>>());
        fork_now(false);
        assert!(shown.frozen() && frozen(resized.as_ptr().cast()) && frozen(filling.as_ptr().cast()), "every pair in use is frozen");
        let fresh: Vec<i64> = alias_vec(1000).unwrap();
        assert!(!frozen(fresh.as_ptr().cast()), "a pair handed out after the fork is not frozen");
        let at = resized.as_ptr() as usize;
        resized.shrink_to(600);
        assert!(resized.as_ptr() as usize != at && resized.iter().enumerate().all(|(i, &x)| x == i as i64), "a frozen pair is never resized in place");
        drop(shown);
        let again = pool.take(1000);
        assert!(again.as_ptr() as usize != rw && gone(rw), "a frozen pair is never reused");
        let at = filling.as_ptr() as usize;
        own(&mut filling, pool).unwrap();
        assert!(filling.as_ptr() as usize != at && filling == (0..10).collect::<Vec<i64>>(), "a fill a fork froze moves before it writes again");
        fork_now(true);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Buf::pooled(late, pool)));
        assert!(caught.is_err_and(|p| crate::signals::is_split(&*p)), "a child refuses a pair it inherited mid-fill");
    }

    #[test]
    fn today_a_fork_freezes_every_pair_in_use() {
        let (ok, report) = alone("buf::seal_tests::freeze_child");
        assert!(ok, "A_FORK_MUST_FREEZE_EVERY_PAIR_IN_USE: {report}");
    }

    #[test]
    fn today_a_recycled_taken_pair_shows_its_new_events() {
        if !pairs_on() {
            return;
        }
        let pool: &'static Pool<i64> = Box::leak(Box::new(Pool::new()));
        let mut v = pool.take(1000);
        v.extend(0..1000);
        let b = Buf::pooled(v, pool);
        let rw = b.as_slice().as_ptr() as usize;
        assert!(!b.alias.is_null() && b.seal() && b.open());
        // SAFETY: the test holds the buffer's only reference.
        unsafe { b.handover(0, 1000) }.fill(-1);
        drop(b);
        let mut v = pool.take(1000);
        assert_eq!(v.as_ptr() as usize, rw, "the pair is reused");
        v.extend(5..1005);
        let b = Buf::pooled(v, pool);
        assert!(b.seal() && b.shown() == b.as_slice() && b.shown()[0] == 5, "A_REUSED_TAKEN_PAIR_MUST_SHOW_ITS_NEW_EVENTS");
    }

    extern "C" {
        fn fork() -> i32;
        fn _exit(code: i32) -> !;
        fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
        fn kill(pid: i32, sig: i32) -> i32;
        fn pthread_atfork(prepare: Option<extern "C" fn()>, parent: Option<extern "C" fn()>, child: Option<extern "C" fn()>) -> i32;
        fn pipe(fds: *mut i32) -> i32;
        fn poll(fds: *mut PollFd, n: u64, timeout_ms: i32) -> i32;
        fn read(fd: i32, buf: *mut u8, n: usize) -> isize;
        fn write(fd: i32, buf: *const u8, n: usize) -> isize;
    }

    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }

    struct Gate([i32; 2]);

    impl Gate {
        fn new() -> Self {
            let mut fds = [0; 2];
            // SAFETY: `fds` has room for the two descriptors.
            assert_eq!(unsafe { pipe(fds.as_mut_ptr()) }, 0);
            Gate(fds)
        }

        fn open(&self, n: usize) {
            let ones = vec![1u8; n];
            // SAFETY: `ones` holds `n` bytes.
            assert_eq!(unsafe { write(self.0[1], ones.as_ptr(), n) }, n as isize);
        }

        fn wait(&self) -> bool {
            let mut p = PollFd { fd: self.0[0], events: 1, revents: 0 };
            let mut b = 0u8;
            // SAFETY: one descriptor to poll and one byte to read into.
            unsafe { poll(&mut p, 1, 60_000) == 1 && read(self.0[0], &mut b, 1) == 1 }
        }
    }

    fn reaped(pid: i32, secs: u64) -> Option<i32> {
        let end = std::time::Instant::now() + std::time::Duration::from_secs(secs);
        let mut status = 0;
        while std::time::Instant::now() < end {
            // SAFETY: `pid` is a child of this process.
            if unsafe { waitpid(pid, &mut status, 1) } == pid {
                return Some(status);
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        // SAFETY: as above; the child is stuck, so it is killed and reaped.
        unsafe {
            kill(pid, 9);
            waitpid(pid, &mut status, 0);
        }
        None
    }

    #[test]
    #[ignore = "launched by the parent test in a process of its own"]
    fn pooled_refill_child() {
        let pool: &'static Pool<i64> = Box::leak(Box::new(Pool::new()));
        let mut v = pool.take(1000);
        v.extend(0..1000);
        drop(Buf::pooled(v, pool));
        let mut v = pool.take(1000);
        assert!(unsafe { crate::seal::alias_of(v.as_ptr().cast(), v.capacity() * 8, 8) }.is_some(), "the refill is a pooled pair");
        v.extend(0..500);
        let at = v.as_mut_ptr() as usize;
        let sealed = sealed_pair(pool);
        let (entered, written) = (Gate::new(), Gate::new());
        // SAFETY: a test process with one test thread.
        let pid = unsafe { fork() };
        if pid == 0 {
            entered.open(1);
            let go = written.wait();
            let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Buf::pooled(v, pool))).is_err_and(|p| crate::signals::is_split(&*p));
            let ok = go && refused && reads_sealed(&sealed);
            // SAFETY: the forked child ends here without running the parent's destructors.
            unsafe { _exit(if ok { 0 } else { 3 }) };
        }
        assert!(entered.wait(), "the child started");
        // SAFETY: the fill goes on in place, as a decoder's does, over the 500 events it already wrote.
        unsafe { std::slice::from_raw_parts_mut(at as *mut i64, 500) }.fill(-1);
        written.open(1);
        assert_eq!(reaped(pid, 60), Some(0), "the child showed the parent's later writes or a writable view");
    }

    fn sealed_pair(pool: &'static Pool<i64>) -> Buf<i64> {
        let mut v = pool.take(1000);
        v.extend(0..1000);
        let b = Buf::pooled(v, pool);
        assert!(b.alias.is_null() != pairs_on() && b.seal());
        b
    }

    fn reads_sealed(b: &Buf<i64>) -> bool {
        perms(b.shown().as_ptr() as usize).starts_with("r-") && b.shown() == (0..1000).collect::<Vec<i64>>() && b.as_slice() == b.shown()
    }

    #[test]
    #[ignore = "launched by the parent test in a process of its own"]
    fn decoder_fill_child() {
        use crate::sinks::{AosOut, OutSink};
        use unievent_core::Sink;
        let sealed = sealed_pair(i64_pool());
        let mut sink = AosOut::create((8, 8), 1000);
        (0..500).for_each(|t| sink.cd(1, 2, 1, t));
        let (entered, written) = (Gate::new(), Gate::new());
        // SAFETY: a test process with one test thread.
        let pid = unsafe { fork() };
        if pid == 0 {
            entered.open(1);
            let go = written.wait();
            let mine = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sink.take(0)));
            let kept = if pairs_on() {
                mine.is_err_and(|p| crate::signals::is_split(&*p))
            } else {
                mine.is_ok_and(|c| c.len() == 500 && (0..500).all(|i| c.t_at(i) == i as i64))
            };
            // SAFETY: the forked child ends here.
            unsafe { _exit(if go && kept && reads_sealed(&sealed) { 0 } else { 3 }) };
        }
        assert!(entered.wait(), "the child started");
        (500..1000).for_each(|t| sink.cd(1, 2, 1, t));
        written.open(1);
        let c = sink.take(0);
        assert!(c.len() == 1000 && (0..1000).all(|i| c.t_at(i) == i as i64), "the parent's fill is unchanged");
        assert_eq!(reaped(pid, 60), Some(0), "the child read a pair the parent was filling at the fork");
    }

    #[test]
    fn today_a_child_refuses_a_decoder_fill_split_by_a_fork() {
        for mode in ["1", "0"] {
            let (ok, report) = alone_with("buf::seal_tests::decoder_fill_child", Some(mode));
            assert!(ok, "A_CHILD_MUST_REFUSE_A_FILL_SPLIT_BY_A_FORK EVENT_VISION_SDK_DOUBLE_MAP={mode}: {report}");
        }
    }

    fn recs(c: &ChunkData) -> &[Rec] {
        match &c.cols {
            Cols::Aos(b) => b.as_slice(),
            Cols::Soa { .. } => panic!("an AoS sink made SoA columns"),
        }
    }

    struct ForkAt {
        out: crate::sinks::WholeAosOut,
        at: Vec<usize>,
        kids: Vec<i32>,
        want: &'static ChunkData,
        entered: Gate,
        done: Gate,
    }

    impl ForkAt {
        fn poll(&mut self) {
            use crate::sinks::OutSink;
            while self.at.first().is_some_and(|&n| n <= self.out.count()) {
                self.at.remove(0);
                let n = self.out.count();
                // SAFETY: a test process with one test thread.
                let pid = unsafe { fork() };
                if pid == 0 {
                    self.entered.open(1);
                    let go = self.done.wait();
                    let mine = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.out.take(0)));
                    let refused = pairs_on() && matches!(&mine, Err(p) if crate::signals::is_split(&**p));
                    let same = mine.is_ok_and(|c| recs(&c) == &recs(self.want)[..n]);
                    let shown = match &self.want.cols {
                        Cols::Aos(b) => perms(b.shown().as_ptr() as usize).starts_with("r-") && b.shown() == recs(self.want),
                        Cols::Soa { .. } => false,
                    };
                    // SAFETY: the forked child ends here.
                    unsafe { _exit(if go && shown && same { 0 } else if go && shown && refused { 4 } else { 3 }) };
                }
                assert!(self.entered.wait(), "a child started");
                self.kids.push(pid);
            }
        }
    }

    impl unievent_core::Sink for ForkAt {
        fn cd_vector(&mut self, x: u16, y: u16, p: u8, t: unievent_core::Timestamp, mask: u32) {
            self.out.cd_vector(x, y, p, t, mask);
            self.poll();
        }
        fn cd(&mut self, x: u16, y: u16, p: u8, t: unievent_core::Timestamp) {
            self.out.cd(x, y, p, t);
            self.poll();
        }
        fn cd_columns(&mut self, x: &[u16], y: &[u16], p: &[u8], t: &[unievent_core::Timestamp]) {
            self.out.cd_columns(x, y, p, t);
            self.poll();
        }
        fn reserve_events(&mut self, n: usize) { self.out.reserve_events(n); }
        fn cd_spare(&mut self, n: usize) -> Option<unievent_core::CdSpare<'_>> { self.out.cd_spare(n) }
        fn cd_slots(&mut self, n: usize) -> Option<&mut [unievent_core::EventCD]> { self.out.cd_slots(n) }
        fn cd_commit(&mut self, k: usize) {
            self.out.cd_commit(k);
            self.poll();
        }
        unsafe fn cd_commit_written(&mut self, k: usize, ordered: bool) {
            // SAFETY: forwarded unchanged; the caller's promise about the lent rows holds for the inner sink.
            unsafe { self.out.cd_commit_written(k, ordered) };
            self.poll();
        }
        fn cd_records(&mut self, recs: &[unievent_core::EventCD]) {
            self.out.cd_records(recs);
            self.poll();
        }
        fn cd_slots_keep_tail(&self) -> bool { self.out.cd_slots_keep_tail() }
        fn trigger(&mut self, t: unievent_core::Timestamp, id: u8, value: bool) { self.out.trigger(t, id, value); }
        fn others(&mut self, t: unievent_core::Timestamp, subtype: u16, payload: u32) { self.out.others(t, subtype, payload); }
        fn clock_epoch(&mut self, epoch: unievent_core::ClockEpoch, t: unievent_core::Timestamp) { self.out.clock_epoch(epoch, t); }
        fn flush(&mut self) {
            self.out.flush();
            self.poll();
        }
        fn coalesces_flushes(&self) -> bool { self.out.coalesces_flushes() }
    }

    #[test]
    #[ignore = "launched by the parent test in a process of its own"]
    fn real_fill_fork_child() {
        use crate::sinks::{OutSink, WholeAosOut};
        let path = std::env::var("EVENT_VISION_SDK_FORK_FILE").expect("EVENT_VISION_SDK_FORK_FILE names a RAW recording");
        let open = || unievent_raw::RawReader::open(&path).unwrap();
        let geometry = open().spec.geometry.map_or((1280, 720), |g| (g.width, g.height));
        let mut whole = WholeAosOut::create(geometry, 1 << 16);
        open().decode_all(&mut whole).unwrap();
        let want: &'static ChunkData = Box::leak(Box::new(whole.take(0)));
        assert!(want.seal(), "the reference read is sealed");
        let n = want.len();
        let points = 20;
        let mut sink = ForkAt { out: WholeAosOut::create(geometry, 1 << 16), at: (1..=points).map(|i| n * i / (points + 1)).collect(), kids: Vec::new(), want, entered: Gate::new(), done: Gate::new() };
        open().decode_all(&mut sink).unwrap();
        let got = sink.out.take(0);
        sink.done.open(sink.kids.len());
        assert!(recs(&got) == recs(want), "the parent's fill changed across the forks");
        assert!(pairs_on() || crate::seal::pairs().0 == 0, "a pair was made with pairs off");
        let kids = std::mem::take(&mut sink.kids);
        let status: Vec<Option<i32>> = kids.iter().map(|&pid| reaped(pid, 60)).collect();
        let refused = status.iter().filter(|&&s| s == Some(4 << 8)).count();
        let diverged = status.iter().filter(|&&s| s != Some(0) && s != Some(4 << 8)).count();
        println!("FORKDIV file={path} pairs_on={} events={n} points={} exact={} refused={refused} divergences={diverged}", pairs_on(), kids.len(), kids.len() - refused - diverged);
        assert!(kids.len() == points && diverged == 0, "a child saw events other than the parent's at its fork");
    }

    #[test]
    #[ignore = "needs EVENT_VISION_SDK_FORK_FILE, a RAW recording"]
    fn a_fork_during_a_real_decoder_fill_with_pairs_off_stays_exact() {
        let (ok, report) = alone_with("buf::seal_tests::real_fill_fork_child", Some("0"));
        println!("{report}");
        assert!(ok, "A_FORK_DURING_A_REAL_FILL_MUST_STAY_EXACT: {report}");
    }

    #[test]
    #[ignore = "needs EVENT_VISION_SDK_FORK_FILE, a RAW recording"]
    fn a_fork_during_a_real_decoder_fill_with_pairs_on_stays_exact_or_refuses() {
        let (ok, report) = alone_with("buf::seal_tests::real_fill_fork_child", Some("1"));
        println!("{report}");
        assert!(ok, "A_FORK_DURING_A_REAL_FILL_WITH_PAIRS_MUST_STAY_EXACT_OR_REFUSE: {report}");
    }

    #[test]
    #[ignore = "launched by the parent test in a process of its own"]
    fn batch_fill_child() {
        let pool: &'static Pool<i64> = Box::leak(Box::new(Pool::new()));
        let sealed = sealed_pair(pool);
        let mut v = pool.take(1000);
        v.extend(0..500);
        let w = crate::seal::writing();
        let (entered, written) = (Gate::new(), Gate::new());
        // SAFETY: a test process with one test thread.
        let pid = unsafe { fork() };
        if pid == 0 {
            entered.open(1);
            let go = written.wait();
            let at = v.as_ptr() as usize;
            let kept = if pairs_on() {
                let refused = own(&mut v, pool).is_err() && v.as_ptr() as usize == at;
                refused && std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Buf::pooled(v, pool))).is_err_and(|p| crate::signals::is_split(&*p))
            } else {
                own(&mut v, pool).is_ok() && Buf::pooled(v, pool).as_slice() == (0..500).collect::<Vec<i64>>()
            };
            // SAFETY: the forked child ends here.
            unsafe { _exit(if go && kept && reads_sealed(&sealed) { 0 } else { 3 }) };
        }
        assert!(entered.wait(), "the child started");
        v.extend(500..1000);
        drop(w);
        written.open(1);
        let b = Buf::pooled(v, pool);
        assert!(b.as_slice() == (0..1000).collect::<Vec<i64>>(), "the parent's batch is unchanged");
        assert_eq!(reaped(pid, 60), Some(0), "the child read a pair the batch was filling at the fork");
    }

    #[test]
    fn today_a_child_refuses_a_batch_fill_split_by_a_fork() {
        for mode in ["1", "0"] {
            let (ok, report) = alone_with("buf::seal_tests::batch_fill_child", Some(mode));
            assert!(ok, "A_CHILD_MUST_NEVER_READ_A_FILLING_PAIR EVENT_VISION_SDK_DOUBLE_MAP={mode}: {report}");
        }
    }

    #[test]
    fn today_a_pooled_refill_forked_mid_fill_stays_private() {
        let (ok, report) = alone("buf::seal_tests::pooled_refill_child");
        assert!(ok, "A_POOLED_REFILL_FORKED_MID_FILL_MUST_STAY_PRIVATE_IN_THE_CHILD: {report}");
    }

    #[test]
    #[ignore = "launched by the parent test in a process of its own"]
    fn batch_child() {
        static IN: AtomicBool = AtomicBool::new(false);
        let pool: &'static Pool<i64> = Box::leak(Box::new(Pool::new()));
        let mut v = pool.take(1000);
        v.extend(0..1000);
        let at = v.as_mut_ptr() as usize;
        let writer = std::thread::spawn(move || {
            let _w = crate::seal::writing();
            IN.store(true, Ordering::Release);
            std::thread::sleep(std::time::Duration::from_millis(300));
            // SAFETY: the batch's last write, into the vector the test keeps alive.
            unsafe { (at as *mut i64).write(-7) };
        });
        while !IN.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        // SAFETY: the forked child only reads memory and ends with `_exit`.
        let pid = unsafe { fork() };
        if pid == 0 {
            // SAFETY: `at` is the vector's storage, inherited by the child.
            let first = unsafe { (at as *const i64).read_volatile() };
            std::thread::sleep(std::time::Duration::from_millis(600));
            // SAFETY: as above.
            let later = unsafe { (at as *const i64).read_volatile() };
            // SAFETY: the forked child ends here.
            unsafe { _exit(if first == -7 && later == -7 { 0 } else { 3 }) };
        }
        writer.join().unwrap();
        assert_eq!(reaped(pid, 60), Some(0), "the child saw a write the batch made after the fork");
        drop(v);
        {
            let _w = crate::seal::writing();
            crate::seal::fork_now(false);
        }
        assert!(crate::seal::alias_vec::<u8>(1 << 20).is_none(), "A_FORK_INSIDE_A_BATCH_MUST_DISABLE_PAIRS");
    }

    #[test]
    #[ignore = "launched by the parent test in a process of its own"]
    fn concurrent_fork_child() {
        drop(crate::seal::alias_vec::<i64>(1000));
        let (tx, rx) = std::sync::mpsc::channel();
        let gate = Arc::new(std::sync::Barrier::new(2));
        for _ in 0..2 {
            let (tx, gate) = (tx.clone(), gate.clone());
            std::thread::spawn(move || {
                let _w = crate::seal::writing();
                gate.wait();
                // SAFETY: the forked child ends at once with `_exit`.
                let pid = unsafe { fork() };
                if pid == 0 {
                    // SAFETY: the forked child ends here.
                    unsafe { _exit(0) };
                }
                let _ = tx.send(reaped(pid, 20));
            });
        }
        let end = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let done = (0..2).all(|_| rx.recv_timeout(end.saturating_duration_since(std::time::Instant::now())) == Ok(Some(0)));
        if !done {
            // SAFETY: two forks are stuck in their prepare handlers; the process ends without them.
            unsafe { _exit(3) };
        }
    }

    #[test]
    fn today_two_forks_from_inside_batches_complete() {
        let (ok, report) = alone("buf::seal_tests::concurrent_fork_child");
        assert!(ok, "TWO_FORKS_FROM_INSIDE_BATCHES_MUST_COMPLETE: {report}");
    }

    #[test]
    fn today_a_fork_waits_for_a_batch_underway() {
        let (ok, report) = alone("buf::seal_tests::batch_child");
        assert!(ok, "A_FORK_MUST_WAIT_FOR_A_BATCH_UNDERWAY: {report}");
    }

    #[test]
    #[ignore = "launched by the parent test in a process of its own"]
    fn init_fork_child() {
        use crate::seal::fault::{INIT_HOLD, INIT_IN};
        INIT_HOLD.store(true, Ordering::Release);
        let first = std::thread::spawn(|| crate::seal::alias_vec::<i64>(1000).is_some());
        while !INIT_IN.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        // SAFETY: the forked child allocates once and ends with `_exit`.
        let pid = unsafe { fork() };
        if pid == 0 {
            let refused = crate::seal::alias_vec::<i64>(1000).is_none();
            // SAFETY: the forked child ends here.
            unsafe { _exit(if refused { 0 } else { 3 }) };
        }
        INIT_HOLD.store(false, Ordering::Release);
        let made = first.join().unwrap();
        assert_eq!(reaped(pid, 20), Some(0), "the child waited on an initialization its parent's thread began");
        assert!(made, "the parent makes its first pair");
    }

    #[test]
    fn today_a_fork_during_initialization_leaves_the_child_refusing() {
        let (ok, report) = alone("buf::seal_tests::init_fork_child");
        assert!(ok, "A_FORK_DURING_INITIALIZATION_MUST_NOT_HANG_THE_CHILD: {report}");
    }

    #[test]
    #[ignore = "launched by the parent test in a process of its own"]
    fn lock_check_child() {
        use crate::seal::fault::{LOCK_HOLD, LOCK_IN};
        drop(crate::seal::alias_vec::<i64>(1000));
        LOCK_HOLD.store(true, Ordering::Release);
        let late = std::thread::spawn(|| crate::seal::alias_vec::<i64>(1000).is_none());
        while !LOCK_IN.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        let mut refused = false;
        crate::seal::forking(|| {
            LOCK_HOLD.store(false, Ordering::Release);
            refused = late.join().unwrap();
        });
        assert!(refused, "a fork that began between the first check and the lock refuses the pair");
    }

    #[test]
    fn today_a_fork_between_the_check_and_the_lock_refuses() {
        let (ok, report) = alone("buf::seal_tests::lock_check_child");
        assert!(ok, "A_FORK_BETWEEN_THE_CHECK_AND_THE_LOCK_MUST_REFUSE: {report}");
    }

    static GRAB: AtomicBool = AtomicBool::new(false);
    static HELD: AtomicBool = AtomicBool::new(false);
    static LET_GO: AtomicBool = AtomicBool::new(false);

    extern "C" fn foreign_prepare() {
        GRAB.store(true, Ordering::Release);
        while !HELD.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
    }

    extern "C" fn foreign_child() {
        let v = Pool::<i64>::new().take(1000);
        std::hint::black_box(&v);
    }

    #[test]
    #[ignore = "launched by the parent test in a process of its own"]
    fn foreign_child_handler_child() {
        // SAFETY: registered before this process makes its first pair, so it runs before the crate's child handler.
        assert_eq!(unsafe { pthread_atfork(Some(foreign_prepare), None, Some(foreign_child)) }, 0);
        drop(crate::seal::alias_vec::<i64>(1000));
        let holder = std::thread::spawn(|| {
            while !GRAB.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            crate::seal::hold_arena(&HELD, &LET_GO);
        });
        // SAFETY: the child runs the fork handlers and ends with `_exit`.
        let pid = unsafe { fork() };
        if pid == 0 {
            // SAFETY: the forked child ends here.
            unsafe { _exit(0) };
        }
        LET_GO.store(true, Ordering::Release);
        holder.join().unwrap();
        assert_eq!(reaped(pid, 60), Some(0), "the child did not get through its fork handlers within 60 s");
    }

    #[test]
    fn today_an_earlier_foreign_child_handler_may_allocate() {
        let (ok, report) = alone("buf::seal_tests::foreign_child_handler_child");
        assert!(ok, "A_FOREIGN_CHILD_HANDLER_MUST_NOT_DEADLOCK: {report}");
    }

    #[test]
    fn today_grown_large_buffers_keep_their_values() {
        extern "C" {
            fn mallopt(param: i32, value: i32) -> i32;
        }
        unsafe { assert!(mallopt(-3, 256 << 20) == 1 && mallopt(-1, 1 << 30) == 1) };
        let mut v: Vec<u64> = (0..1 << 17).collect();
        let mut keep = Vec::new();
        for _ in 0..5 {
            keep.push(vec![1u8; 3 << 20]);
            let n = v.len();
            v.reserve_exact(n);
            v.extend(n as u64..2 * n as u64);
            assert!(v.iter().enumerate().all(|(i, &x)| x == i as u64), "GROWN_STORAGE_MUST_KEEP_ITS_VALUES");
        }
    }
}
