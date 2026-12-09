
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Duration;

thread_local!(static SCOPE: Cell<*mut Cursor> = const { Cell::new(std::ptr::null_mut()) });

static MODE: std::sync::OnceLock<Result<usize, String>> = std::sync::OnceLock::new();

pub fn per() -> Result<usize, String> {
    MODE.get_or_init(parse).clone()
}

fn parse() -> Result<usize, String> {
    let v = match std::env::var("EVENT_VISION_SDK_SLAB") {
        Ok(v) if v != "0" => v,
        _ => return Ok(0),
    };
    let k = v.parse().ok().filter(|k: &usize| (1..=64).contains(k)).ok_or_else(|| format!("EVENT_VISION_SDK_SLAB must be 0 or a whole number from 1 to 64, not {v:?}"))?;
    if std::env::var("EVENT_VISION_SDK_DOUBLE_MAP").as_deref() != Ok("0") {
        return Err("EVENT_VISION_SDK_SLAB needs EVENT_VISION_SDK_DOUBLE_MAP=0".into());
    }
    let thp = std::env::var("EVENT_VISION_SDK_SLAB_THP").as_deref() != Ok("0");
    if thp && !huge_pages() {
        return Err("EVENT_VISION_SDK_SLAB needs transparent huge pages set to madvise or always, with 2 MiB pages".into());
    }
    let hold = match std::env::var("EVENT_VISION_SDK_SLAB_HOLD_US") {
        Ok(h) => h.parse().map_err(|_| format!("EVENT_VISION_SDK_SLAB_HOLD_US must be a whole number of microseconds, not {h:?}"))?,
        Err(_) => 0,
    };
    THP.store(u8::from(thp), Ordering::Release);
    HOLD_US.store(hold, Ordering::Release);
    Ok(k)
}

fn huge_pages() -> bool {
    let read = |f: &str| std::fs::read_to_string(format!("/sys/kernel/mm/transparent_hugepage/{f}")).unwrap_or_default();
    let on = read("enabled");
    (on.contains("[madvise]") || on.contains("[always]")) && read("hpage_pmd_size").trim() == (2usize << 20).to_string()
}

#[pyo3::pyfunction]
pub fn _slab_mode() -> pyo3::PyResult<(usize, u64, bool)> {
    let k = MODE.get_or_init(parse).clone().map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok((k, HOLD_US.load(Ordering::Acquire), thp()))
}

static THP: AtomicU8 = AtomicU8::new(1);
static HOLD_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn deadline() -> Duration {
    Duration::from_micros(HOLD_US.load(Ordering::Acquire))
}

fn whole_pages() -> bool {
    thp() && HOLD_US.load(Ordering::Acquire) == 0
}

fn thp() -> bool {
    THP.load(Ordering::Acquire) == 1
}

static RET: [std::sync::atomic::AtomicUsize; 3] = [const { std::sync::atomic::AtomicUsize::new(0) }; 3];

pub fn retired_early(i: usize, used: Option<usize>) {
    let (base, len) = imp::span(i);
    let unused = base + len - used.unwrap_or(base).max(base);
    RET[0].fetch_add(1, Ordering::Relaxed);
    RET[1].fetch_add(unused, Ordering::Relaxed);
    RET[2].fetch_max(unused, Ordering::Relaxed);
}

#[pyo3::pyfunction]
pub fn _slab_retention() -> Vec<usize> {
    RET.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect()
}

#[pyo3::pyfunction]
pub fn _slab_owns(addr: usize) -> isize {
    owns(addr as *const u8).map_or(-1, |i| i as isize)
}

pub fn key<T>() -> usize {
    std::any::type_name::<T>().as_ptr() as usize
}

#[cfg(feature = "test-seams")]
fn full() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("EVENT_VISION_SDK_TEST_SLAB_FULL").is_ok_and(|v| v == "1"))
}

#[cfg(not(feature = "test-seams"))]
fn full() -> bool {
    false
}

#[cfg(feature = "test-seams")]
fn noprot() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("EVENT_VISION_SDK_TEST_SLAB_NOPROT").is_ok_and(|v| v == "1"))
}

#[cfg(not(feature = "test-seams"))]
fn noprot() -> bool {
    false
}

#[cfg(feature = "test-seams")]
static PROF: [(std::sync::atomic::AtomicU64, std::sync::atomic::AtomicU64); 8] = [const { (std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)) }; 8];

#[cfg(feature = "test-seams")]
pub fn timed<R>(k: usize, f: impl FnOnce() -> R) -> R {
    let t = std::time::Instant::now();
    let r = f();
    PROF[k].0.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    PROF[k].1.fetch_add(1, Ordering::Relaxed);
    r
}

#[cfg(not(feature = "test-seams"))]
#[inline(always)]
pub fn timed<R>(_: usize, f: impl FnOnce() -> R) -> R {
    f()
}

#[cfg(feature = "test-seams")]
#[pyo3::pyfunction]
pub fn _slab_prof() -> Vec<(u64, u64)> {
    PROF.iter().map(|(a, b)| (a.swap(0, Ordering::Relaxed), b.swap(0, Ordering::Relaxed))).collect()
}

#[pyo3::pyfunction]
pub fn _slab_ranges() -> Vec<(usize, usize)> {
    imp::ranges()
}

pub struct Cursor {
    k: usize,
    cur: Option<usize>,
    next: usize,
    big: usize,
}

impl Cursor {
    pub fn new(k: usize) -> Cursor {
        Cursor { k, cur: None, next: 0, big: 0 }
    }
    pub fn current(&self) -> Option<usize> {
        self.cur
    }
    pub fn retire(&mut self) {
        if let Some(i) = self.cur.take() {
            imp::retire(i);
        }
    }
}

impl Drop for Cursor {
    fn drop(&mut self) {
        self.retire();
    }
}

struct Scope(*mut Cursor);

impl Drop for Scope {
    fn drop(&mut self) {
        SCOPE.with(|s| s.set(self.0));
    }
}

pub fn scoped<R>(cursor: &mut Cursor, f: impl FnOnce() -> R) -> R {
    let _old = Scope(SCOPE.with(|s| s.replace(cursor)));
    f()
}

pub fn vec<T>(want: usize) -> Option<(Vec<T>, usize)> {
    let size = std::mem::size_of::<T>();
    let page = crate::seal::least();
    if size == 0 || page == 0 || page % size != 0 || std::mem::align_of::<T>() > page {
        return None;
    }
    let c = SCOPE.with(|s| s.get());
    if c.is_null() {
        return None;
    }
    let bytes = want.checked_mul(size)?.max(page);
    // SAFETY: the scope points at a cursor the calling frame borrows mutably for the scope's whole length.
    let (p, room, init) = imp::carve(unsafe { &mut *c }, bytes, key::<T>())?;
    // SAFETY: `p` starts `room` writable bytes on a page boundary inside a slab that only this vector uses; `Pages`
    // hands them back to the slab when the vector is freed or grown.
    Some((unsafe { Vec::from_raw_parts(p.cast::<T>(), 0, room / size) }, init / size))
}

pub fn grow(p: *mut u8, i: usize, old: usize, new: usize) -> Option<*mut u8> {
    let c = SCOPE.with(|s| s.get());
    if c.is_null() {
        return None;
    }
    // SAFETY: as in `vec`.
    imp::grow(unsafe { &mut *c }, p, i, old, new)
}

#[cfg(all(target_os = "linux", not(miri)))]
mod imp {
    use super::Cursor;
    use std::ffi::{c_int, c_void};
    use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
    use std::sync::{Mutex, MutexGuard};

    extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
        fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }

    const HUGE: usize = 2 << 20;
    const SLABS: usize = 64;
    const IDLE_MAX: usize = 8;
    pub const BYTES_MAX: usize = 64 << 20;
    const OPEN: u8 = 0;
    const RETIRED: u8 = 1;
    const IDLE: u8 = 2;
    const MARKS: usize = 64;

    struct Entry {
        base: AtomicUsize,
        len: AtomicUsize,
        live: AtomicUsize,
        sealed: AtomicUsize,
        state: AtomicU8,
        split: AtomicU8,
        touched: AtomicUsize,
        marks: AtomicUsize,
    }

    static TABLE: [Entry; SLABS] = [const { Entry { base: AtomicUsize::new(0), len: AtomicUsize::new(0), live: AtomicUsize::new(0), sealed: AtomicUsize::new(0), state: AtomicU8::new(IDLE), split: AtomicU8::new(0), touched: AtomicUsize::new(0), marks: AtomicUsize::new(0) } }; SLABS];
    static MARK: [[AtomicUsize; 3]; SLABS * MARKS] = [const { [const { AtomicUsize::new(0) }; 3] }; SLABS * MARKS];
    static TOP: AtomicUsize = AtomicUsize::new(0);
    static PID: AtomicUsize = AtomicUsize::new(0);
    static MAPPED: AtomicUsize = AtomicUsize::new(0);
    static HIGH: AtomicUsize = AtomicUsize::new(0);
    static IDLE_LIST: Mutex<([usize; IDLE_MAX], usize)> = Mutex::new(([0; IDLE_MAX], 0));

    fn page() -> usize {
        crate::seal::least()
    }

    fn up(n: usize, to: usize) -> usize {
        n.div_ceil(to) * to
    }

    fn home() -> bool {
        let me = std::process::id() as usize;
        match PID.compare_exchange(0, me, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => true,
            Err(o) => o == me,
        }
    }

    fn idle() -> MutexGuard<'static, ([usize; IDLE_MAX], usize)> {
        IDLE_LIST.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn owns(p: *const u8) -> Option<usize> {
        let a = p as usize;
        (0..TOP.load(Ordering::Acquire)).find(|&i| {
            let b = TABLE[i].base.load(Ordering::Acquire);
            b != 0 && a >= b && a < b + TABLE[i].len.load(Ordering::Acquire)
        })
    }

    fn slab_len(bytes: usize, k: usize) -> usize {
        let raw = k.saturating_mul(bytes);
        if raw >= HUGE / 2 || super::whole_pages() { up(raw, HUGE) } else { up(raw, page()) }
    }

    fn fresh(len: usize) -> Option<usize> {
        if MAPPED.load(Ordering::Acquire) + len > BYTES_MAX {
            return None;
        }
        let i = (0..SLABS).find(|&i| TABLE[i].base.load(Ordering::Acquire) == 0 && TABLE[i].len.load(Ordering::Acquire) == 0)?;
        let huge = len % HUGE == 0;
        let extra = if huge { HUGE } else { 0 };
        // SAFETY: a fresh private anonymous mapping, trimmed to a huge-page boundary; only this module unmaps it.
        let base = unsafe {
            let raw = super::timed(2, || mmap(std::ptr::null_mut(), len + extra, 3, 0x22, -1, 0));
            if raw as isize == -1 {
                return None;
            }
            let raw = raw as usize;
            let base = up(raw, if huge { HUGE } else { page() });
            if base > raw {
                munmap(raw as *mut c_void, base - raw);
            }
            if raw + len + extra > base + len {
                munmap((base + len) as *mut c_void, raw + len + extra - base - len);
            }
            if huge && super::thp() {
                super::timed(6, || madvise(base as *mut c_void, len, 14));
            }
            base
        };
        let e = &TABLE[i];
        e.len.store(len, Ordering::Release);
        e.live.store(0, Ordering::Release);
        e.sealed.store(0, Ordering::Release);
        e.split.store(0, Ordering::Release);
        e.touched.store(0, Ordering::Release);
        e.marks.store(0, Ordering::Release);
        for m in &MARK[i * MARKS..(i + 1) * MARKS] {
            m[0].store(usize::MAX, Ordering::Release);
        }
        e.state.store(OPEN, Ordering::Release);
        e.base.store(base, Ordering::Release);
        TOP.fetch_max(i + 1, Ordering::AcqRel);
        let m = MAPPED.fetch_add(len, Ordering::AcqRel) + len;
        HIGH.fetch_max(m, Ordering::AcqRel);
        Some(i)
    }

    fn obtain(len: usize) -> Option<usize> {
        let mut g = idle();
        let (list, n) = &mut *g;
        let Some(at) = (0..*n).find(|&j| {
            let l = TABLE[list[j]].len.load(Ordering::Acquire);
            l >= len && l <= 2 * len
        }) else {
            return fresh(len);
        };
        let i = list[at];
        list[at] = list[*n - 1];
        *n -= 1;
        TABLE[i].state.store(OPEN, Ordering::Release);
        Some(i)
    }

    pub fn carve(c: &mut Cursor, bytes: usize, key: usize) -> Option<(*mut u8, usize, usize)> {
        if !home() || super::full() {
            return None;
        }
        let room = up(bytes, page());
        c.big = c.big.max(room);
        if let Some(i) = c.cur {
            let e = &TABLE[i];
            if c.next + room <= e.base.load(Ordering::Acquire) + e.len.load(Ordering::Acquire) {
                let p = c.next;
                c.next += room;
                e.live.fetch_add(1, Ordering::AcqRel);
                return Some((p as *mut u8, room, mark(i, p, room, key)));
            }
            c.cur = None;
            retire(i);
        }
        let len = slab_len(c.big, c.k);
        if len > BYTES_MAX / 2 {
            return None;
        }
        let i = obtain(len)?;
        let e = &TABLE[i];
        e.live.store(1, Ordering::Release);
        e.marks.store(0, Ordering::Release);
        let p = e.base.load(Ordering::Acquire);
        c.cur = Some(i);
        c.next = p + room;
        Some((p as *mut u8, room, mark(i, p, room, key)))
    }

    fn mark(i: usize, p: usize, room: usize, key: usize) -> usize {
        let e = &TABLE[i];
        let off = p - e.base.load(Ordering::Acquire);
        let clean = e.touched.fetch_max(off + room, Ordering::AcqRel);
        let j = e.marks.fetch_add(1, Ordering::AcqRel);
        if off >= clean {
            if j < MARKS {
                let m = &MARK[i * MARKS + j];
                m[0].store(off, Ordering::Release);
                m[1].store(0, Ordering::Release);
                m[2].store(key, Ordering::Release);
            }
            return room;
        }
        if j >= MARKS {
            return 0;
        }
        let m = &MARK[i * MARKS + j];
        let (o, w, k) = (m[0].load(Ordering::Acquire), m[1].load(Ordering::Acquire), m[2].load(Ordering::Acquire));
        m[0].store(off, Ordering::Release);
        m[1].store(0, Ordering::Release);
        m[2].store(key, Ordering::Release);
        if o == off && k == key { w.min(room) } else { 0 }
    }

    pub fn wrote(p: *const u8, bytes: usize, key: usize) {
        let Some(i) = owns(p) else { return };
        let e = &TABLE[i];
        let off = p as usize - e.base.load(Ordering::Acquire);
        let n = e.marks.load(Ordering::Acquire).min(MARKS);
        if let Some(m) = MARK[i * MARKS..i * MARKS + n].iter().find(|m| m[0].load(Ordering::Acquire) == off && m[2].load(Ordering::Acquire) == key) {
            m[1].store(bytes, Ordering::Release);
        }
    }

    pub fn span(i: usize) -> (usize, usize) {
        (TABLE[i].base.load(Ordering::Acquire), TABLE[i].len.load(Ordering::Acquire))
    }

    pub fn grow(c: &mut Cursor, p: *mut u8, i: usize, old: usize, new: usize) -> Option<*mut u8> {
        let e = &TABLE[i];
        let (at, end) = (p as usize, e.base.load(Ordering::Acquire) + e.len.load(Ordering::Acquire));
        if c.cur == Some(i) && c.next == at + up(old, page()) && at + up(new, page()) <= end {
            c.next = at + up(new, page());
            c.big = c.big.max(up(new, page()));
            e.touched.fetch_max(c.next - e.base.load(Ordering::Acquire), Ordering::AcqRel);
            return Some(p);
        }
        let (q, _, _) = carve(c, new, 0)?;
        // SAFETY: `q` is a fresh slice of at least `new` bytes and `p` a live slice of `old` bytes; slices never overlap.
        super::timed(5, || unsafe { std::ptr::copy_nonoverlapping(p, q, old.min(new)) });
        release(i);
        Some(q)
    }

    pub fn retire(i: usize) {
        let e = &TABLE[i];
        e.state.store(RETIRED, Ordering::Release);
        if e.live.load(Ordering::Acquire) == 0 {
            recycle(i);
        }
    }

    pub fn release(i: usize) {
        let e = &TABLE[i];
        if e.live.fetch_sub(1, Ordering::AcqRel) == 1 && e.state.load(Ordering::Acquire) == RETIRED {
            recycle(i);
        }
    }

    fn recycle(i: usize) {
        if !home() {
            return;
        }
        let e = &TABLE[i];
        let mut g = idle();
        if e.live.load(Ordering::Acquire) != 0 || e.state.compare_exchange(RETIRED, IDLE, Ordering::AcqRel, Ordering::Acquire).is_err() {
            return;
        }
        let (base, len) = (e.base.load(Ordering::Acquire), e.len.load(Ordering::Acquire));
        // SAFETY: the slab is this module's mapping and no slice of it is alive.
        let writable = e.sealed.load(Ordering::Acquire) == 0 || (super::noprot() || super::timed(1, || unsafe { mprotect(base as *mut c_void, len, 3) }) == 0);
        e.sealed.store(0, Ordering::Release);
        let (list, n) = &mut *g;
        if writable && *n < IDLE_MAX && e.split.load(Ordering::Acquire) == 0 {
            e.split.store(0, Ordering::Release);
            list[*n] = i;
            *n += 1;
            return;
        }
        e.base.store(0, Ordering::Release);
        // SAFETY: as above; the entry no longer names the range, so no pointer can be traced to it.
        super::timed(3, || unsafe { munmap(base as *mut c_void, len) });
        MAPPED.fetch_sub(len, Ordering::AcqRel);
        e.len.store(0, Ordering::Release);
    }

    pub fn seal(i: usize, end: Option<usize>) -> bool {
        let e = &TABLE[i];
        let (base, len) = (e.base.load(Ordering::Acquire), e.len.load(Ordering::Acquire));
        let to = end.map_or(len, |x| up(x - base, page()).min(len));
        let from = e.sealed.load(Ordering::Acquire);
        if to <= from {
            return true;
        }
        // SAFETY: `[base + from, base + to)` lies in the slab, and every slice in it is filled and never written again.
        let ok = super::noprot() || super::timed(0, || unsafe { mprotect((base + from) as *mut c_void, to - from, 1) }) == 0;
        if ok {
            e.sealed.store(to, Ordering::Release);
            if (to != len || from % HUGE != 0) && len % HUGE == 0 {
                e.split.store(1, Ordering::Release);
            }
        }
        ok
    }

    pub fn sealed(i: usize, p: *const u8, bytes: usize) -> bool {
        let e = &TABLE[i];
        p as usize + up(bytes, page()) <= e.base.load(Ordering::Acquire) + e.sealed.load(Ordering::Acquire)
    }

    pub fn ranges() -> Vec<(usize, usize)> {
        (0..TOP.load(Ordering::Acquire)).map(|i| (TABLE[i].base.load(Ordering::Acquire), TABLE[i].len.load(Ordering::Acquire))).filter(|r| r.0 != 0).collect()
    }

    pub fn stats() -> (usize, usize, usize, usize) {
        let live = (0..TOP.load(Ordering::Acquire)).filter(|&i| TABLE[i].base.load(Ordering::Acquire) != 0).count();
        (MAPPED.load(Ordering::Acquire), HIGH.load(Ordering::Acquire), live, idle().1)
    }
}

#[cfg(not(all(target_os = "linux", not(miri))))]
mod imp {
    use super::Cursor;
    pub fn owns(_: *const u8) -> Option<usize> {
        None
    }
    pub fn carve(_: &mut Cursor, _: usize, _: usize) -> Option<(*mut u8, usize, usize)> {
        None
    }
    pub fn wrote(_: *const u8, _: usize, _: usize) {}
    pub fn span(_: usize) -> (usize, usize) {
        (0, 0)
    }
    pub fn retire(_: usize) {}
    pub fn release(_: usize) {}
    pub fn grow(_: &mut Cursor, _: *mut u8, _: usize, _: usize, _: usize) -> Option<*mut u8> {
        None
    }
    pub fn seal(_: usize, _: Option<usize>) -> bool {
        false
    }
    pub fn sealed(_: usize, _: *const u8, _: usize) -> bool {
        false
    }
    pub fn stats() -> (usize, usize, usize, usize) {
        (0, 0, 0, 0)
    }
    pub fn ranges() -> Vec<(usize, usize)> {
        Vec::new()
    }
}

pub use imp::{owns, release, seal, sealed, stats, wrote};

#[cfg(feature = "test-seams")]
static HOLDS: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());

#[cfg(feature = "test-seams")]
pub fn held_for(d: Duration) {
    let mut h = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
    if h.len() < 1 << 20 {
        h.push(d.as_micros().min(u32::MAX as u128) as u32);
    }
}

#[cfg(feature = "test-seams")]
#[pyo3::pyfunction]
pub fn _slab_holds() -> Vec<u32> {
    std::mem::take(&mut *HOLDS.lock().unwrap_or_else(|e| e.into_inner()))
}

#[pyo3::pyfunction]
pub fn _slab_stats() -> (usize, usize, usize, usize) {
    stats()
}
