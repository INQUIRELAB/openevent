//! Sealed event storage is read-only at the page level. Allocations of at least one page take whole pages on a page
//! boundary inside a slightly larger system allocation, which reuses freed memory as it does for any large request,
//! and event buffers are given at least one page ([`least`]), so a sealed buffer covers whole pages and `mprotect`
//! makes them read-only: a write through any alias (pyarrow DLPack, `torch.from_numpy`, `torch.as_tensor`, ctypes)
//! faults instead of changing events. A buffer is sealed when Python first sees it (a NumPy view or an Arrow export),
//! over the pages its events fill, and made writable before the allocator gets it back. Storage that cannot be sealed
//! (another platform, or the kernel refuses) is never shown to Python: NumPy and Arrow receive a copy. Page
//! protection is Linux only.
//!
//! Pairs are on unless the environment variable `EVENT_VISION_SDK_DOUBLE_MAP` is `0`, read once before the first pair is made.
//! While they are on, pooled buffers up to [`ALIAS_MAX`] bytes are one memfd mapped twice: the decoders write through the
//! writable mapping and Python is shown only the read-only one, so sealing them needs no system call. A size-class free
//! list reuses the pairs, and their number is bounded by `vm.max_map_count`; past the bound a buffer is an ordinary
//! one. The read-only mapping is private, so a write through arrays `take()` handed out stays in the process that made
//! it.
//!
//! A fork never copies a pair. Every pair in use when a process forks is frozen in both processes, in process-private
//! state: it is never reused or grown in place, and `take()` copies its events. Every checkout of a pair (a new one,
//! the arena's or a pool's) marks it as being filled until it is sealed, and a sealed pair is never written again, so
//! after a fork the parent writes only pairs that were being filled at the fork instant. The child sees the marks as
//! they were at that instant and never reads, copies, exports or seals such a pair ([`dead`]): touching one raises
//! the error of a read split by a fork. A forked child makes no new pairs, and a process whose fork handlers could not
//! be registered makes none at all.

pub const MIN_BYTES: usize = 1 << 20;
pub const ALIAS_MAX: usize = 4 << 20;

use std::sync::atomic::{AtomicU64, Ordering as Ord};

static COPIES: AtomicU64 = AtomicU64::new(0);

pub fn copied() {
    COPIES.fetch_add(1, Ord::Relaxed);
}

pub fn copies() -> u64 {
    COPIES.load(Ord::Relaxed)
}

static SEALING: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn enabled() -> bool {
    if cfg!(test) {
        return true;
    }
    match SEALING.load(Ord::Relaxed) {
        2 => {
            let on = std::env::var_os("EVENT_VISION_SDK_SEAL").is_some_and(|v| v == "1");
            SEALING.store(on as u8, Ord::Relaxed);
            on
        }
        v => v == 1,
    }
}

#[cfg(test)]
pub mod fault {
    use std::cell::Cell;

    thread_local!(static AT: Cell<(u64, u32)> = const { Cell::new((0, 0)) });

    pub static INIT_HOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    pub static INIT_IN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    pub static LOCK_HOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    pub static LOCK_IN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    pub static POOL_HOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    pub static POOL_IN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    pub fn hold(hold: &std::sync::atomic::AtomicBool, at: &std::sync::atomic::AtomicBool) {
        use std::sync::atomic::Ordering;
        if hold.load(Ordering::Acquire) {
            at.store(true, Ordering::Release);
            while hold.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
        }
    }

    pub fn fail_calls(calls: &[u32]) {
        AT.with(|a| a.set((calls.iter().fold(0, |m, c| m | 1 << c), 0)));
    }

    pub fn hit() -> bool {
        AT.with(|a| {
            let (mask, n) = a.get();
            a.set((mask, n + 1));
            mask >> (n + 1) & 1 == 1
        })
    }

    pub static REGISTRATION_FAILS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    thread_local!(pub static PROBES: Cell<usize> = const { Cell::new(0) });
}

#[cfg(all(target_os = "linux", not(miri)))]
mod imp {
    use super::{ALIAS_MAX, MIN_BYTES};
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::ffi::{c_char, c_int, c_long, c_uint, c_void};
    use std::cell::Cell;
    use std::sync::atomic::{fence, AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
    use std::sync::{Mutex, MutexGuard, Once};

    extern "C" {
        fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
        fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
        fn sysconf(name: c_int) -> c_long;
        fn malloc_usable_size(p: *mut c_void) -> usize;
        fn memfd_create(name: *const c_char, flags: c_uint) -> c_int;
        fn ftruncate(fd: c_int, len: i64) -> c_int;
        fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn close(fd: c_int) -> c_int;
        fn pthread_atfork(prepare: Option<extern "C" fn()>, parent: Option<extern "C" fn()>, child: Option<extern "C" fn()>) -> c_int;
    }
    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const SC_PAGESIZE: c_int = 30;
    const MAP_SHARED: c_int = 1;
    const MAP_PRIVATE: c_int = 2;
    const MADV_DONTNEED: c_int = 4;
    const MFD_CLOEXEC: c_uint = 1;
    const CLASSES: usize = 24;
    const FREE_MAX: usize = 16;
    const PAIRS_MAX: usize = 1024;

    struct Arena {
        free: [[usize; FREE_MAX]; CLASSES],
        held: [usize; CLASSES],
    }

    struct Slot {
        at: AtomicUsize,
        born: AtomicU64,
        filling: AtomicBool,
    }

    static ARENA: Mutex<Arena> = Mutex::new(Arena { free: [[0; FREE_MAX]; CLASSES], held: [0; CLASSES] });
    static SLOTS: [Slot; PAIRS_MAX] = [const { Slot { at: AtomicUsize::new(0), born: AtomicU64::new(0), filling: AtomicBool::new(false) } }; PAIRS_MAX];
    static LIVE: AtomicUsize = AtomicUsize::new(0);
    static BOUND: AtomicUsize = AtomicUsize::new(0);
    static EPOCH: AtomicU64 = AtomicU64::new(0);
    static FORKING: AtomicUsize = AtomicUsize::new(0);
    static CHILD: AtomicBool = AtomicBool::new(false);
    static OFF: AtomicBool = AtomicBool::new(false);
    static REFUSED: AtomicU64 = AtomicU64::new(0);
    static WRITERS: AtomicUsize = AtomicUsize::new(0);
    static PID: AtomicUsize = AtomicUsize::new(0);
    static START: Once = Once::new();
    static OPTED: AtomicU8 = AtomicU8::new(0);

    thread_local! {
        static FORKER: Cell<bool> = const { Cell::new(false) };
        static DEPTH: Cell<usize> = const { Cell::new(0) };
    }

    // A forked child never takes this lock: a thread the child does not have may have held it at the fork.
    fn arena() -> MutexGuard<'static, Arena> {
        ARENA.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn span_of(p: *mut u8) -> usize {
        // SAFETY: `p` is a registered pair, whose header holds its size class.
        page() + (page() << unsafe { header(p).read() })
    }

    // A process that is not the one that claimed the pairs is a child whose handler has not run yet, or whose parent
    // was making its first pair when it forked.
    fn home() -> bool {
        PID.load(Ordering::Acquire) == std::process::id() as usize
    }

    // Every pair handed out before this point is frozen in both processes, and none is handed out until the fork is
    // over. The lock is held only for the two stores, so a fork handler that runs after this one may allocate. A forked
    // child makes no pairs, so it never takes the lock, which a thread it does not have may hold. While pairs are on,
    // the fork then waits for the batches under way, each one batch long, so that fewer pairs are dead in the child;
    // one this thread is inside cannot end first, so pairs end here, and with pairs off no fork waits.
    extern "C" fn before_fork() {
        let home = !CHILD.load(Ordering::Acquire) && home();
        {
            let _a = home.then(arena);
            EPOCH.fetch_add(1, Ordering::AcqRel);
            FORKING.fetch_add(1, Ordering::AcqRel);
        }
        FORKER.with(|f| f.set(true));
        fence(Ordering::SeqCst);
        if home {
            let mine = DEPTH.with(|d| d.get());
            if mine > 0 {
                OFF.store(true, Ordering::Release);
            }
            while !OFF.load(Ordering::Acquire) && WRITERS.load(Ordering::SeqCst) > mine {
                std::thread::yield_now();
            }
        }
    }

    extern "C" fn after_fork_parent() {
        FORKER.with(|f| f.set(false));
        FORKING.fetch_sub(1, Ordering::AcqRel);
    }

    extern "C" fn after_fork_child() {
        CHILD.store(true, Ordering::Release);
        FORKER.with(|f| f.set(false));
        WRITERS.store(DEPTH.with(|d| d.get()), Ordering::Release);
        FORKING.store(0, Ordering::Release);
    }

    /// Counts a batch that may write a pair, from before its [`frozen`] check to its end: a fork waits for it while
    /// pairs are on, and a batch on another thread does not start while a fork runs its prepare handler. A batch in a
    /// fork handler of the forking thread may start.
    pub fn writing() -> super::Writing {
        DEPTH.with(|d| d.set(d.get() + 1));
        loop {
            WRITERS.fetch_add(1, Ordering::AcqRel);
            fence(Ordering::SeqCst);
            if FORKING.load(Ordering::Acquire) == 0 || FORKER.with(|f| f.get()) {
                return super::Writing(());
            }
            WRITERS.fetch_sub(1, Ordering::AcqRel);
            while FORKING.load(Ordering::Acquire) > 0 {
                std::thread::yield_now();
            }
        }
    }

    impl Drop for super::Writing {
        fn drop(&mut self) {
            WRITERS.fetch_sub(1, Ordering::AcqRel);
            DEPTH.with(|d| d.set(d.get() - 1));
        }
    }

    /// Marks the pair `p` as being filled when a pool hands it out again, as a new or arena pair is.
    pub fn checkout(p: *const u8) {
        if let Some(s) = slot(p) {
            s.filling.store(true, Ordering::Release);
        }
    }

    pub fn bound_for(max_map_count: usize) -> usize {
        (max_map_count / 16).min(PAIRS_MAX)
    }

    fn register() -> c_int {
        #[cfg(test)]
        if super::fault::REGISTRATION_FAILS.load(Ordering::Relaxed) {
            return 12;
        }
        // SAFETY: the handlers only take the arena lock briefly and store to atomics.
        unsafe { pthread_atfork(Some(before_fork), Some(after_fork_parent), Some(after_fork_child)) }
    }

    fn opted() -> bool {
        match OPTED.load(Ordering::Acquire) {
            0 => {
                let on = std::env::var_os("EVENT_VISION_SDK_DOUBLE_MAP").map_or(true, |v| v != "0");
                OPTED.store(1 + on as u8, Ordering::Release);
                on
            }
            v => v == 2,
        }
    }

    fn claim() -> bool {
        let me = std::process::id() as usize;
        match PID.compare_exchange(0, me, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => true,
            Err(owner) => owner == me,
        }
    }

    fn start() {
        START.call_once(|| {
            #[cfg(test)]
            super::fault::hold(&super::fault::INIT_HOLD, &super::fault::INIT_IN);
            let max = std::fs::read_to_string("/proc/sys/vm/max_map_count").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(65530);
            BOUND.store(bound_for(max), Ordering::Relaxed);
            if register() != 0 {
                OFF.store(true, Ordering::Release);
            }
        });
    }

    fn class_of(bytes: usize) -> Option<usize> {
        let pages = bytes.div_ceil(page()).max(1);
        let c = pages.next_power_of_two().trailing_zeros() as usize;
        (bytes <= ALIAS_MAX && c < CLASSES).then_some(c)
    }

    unsafe fn header(p: *mut u8) -> *mut usize {
        p.cast::<usize>().sub(2)
    }

    fn alias_word(p: *const u8) -> usize {
        // SAFETY: callers pass a pair or a page-boundary `Pages` allocation, both of which own the 8 bytes before it.
        unsafe { p.cast::<usize>().sub(1).read() }
    }

    fn slot(p: *const u8) -> Option<&'static Slot> {
        // SAFETY: callers pass an allocation whose word before it is odd, which only `pair` writes; a pair owns its
        // header page, where `pair` stored its slot before handing it out.
        let i = unsafe { p.cast::<usize>().sub(3).read() };
        SLOTS.get(i).filter(|s| s.at.load(Ordering::Acquire) == p as usize)
    }

    /// The read-only mapping of a double-mapped buffer, or `None` for any other allocation.
    ///
    /// # Safety
    /// `p` must start a live allocation of the global allocator made with `capacity` bytes and alignment `align`.
    pub unsafe fn alias_of(p: *const u8, capacity: usize, align: usize) -> Option<*const u8> {
        debug_assert!(!p.is_null() && align.is_power_of_two() && p as usize % align == 0, "alias_of: {p:p} does not start an allocation aligned to {align}");
        if !mapped(capacity, align) || p as usize & (page() - 1) != 0 || crate::slab::owns(p).is_some() {
            return None;
        }
        #[cfg(test)]
        super::fault::PROBES.with(|n| n.set(n.get() + 1));
        // SAFETY: by the caller's contract `p` comes from `Pages` with a layout `mapped` accepts, so `place` or `pair`
        // put it on a page boundary and own the 8 bytes before it: `place` stores the (even) system base there, `pair`
        // the read-only address with bit 0 set.
        let w = alias_word(p);
        debug_assert!(w & 1 == 0 || slot(p).is_some(), "alias_of: an odd word before {p:p} that no pair registered: the caller broke the allocation-start contract");
        (w & 1 == 1).then_some((w & !1) as *const u8)
    }

    pub fn dead(p: *const u8) -> bool {
        CHILD.load(Ordering::Acquire) && slot(p).is_some_and(|s| s.filling.load(Ordering::Acquire))
    }

    /// True when the pair `p` was in use when this process forked or was forked: neither process may then write it.
    pub fn frozen(p: *const u8) -> bool {
        CHILD.load(Ordering::Acquire) || slot(p).is_none_or(|s| s.born.load(Ordering::Acquire) < EPOCH.load(Ordering::Acquire))
    }

    /// Ends the fill of the pair `p`. A forked child keeps the marks it inherited ([`dead`]).
    pub fn filled(p: *const u8) {
        if let Some(s) = slot(p).filter(|_| !CHILD.load(Ordering::Acquire)) {
            s.filling.store(false, Ordering::Release);
        }
    }

    /// The number of forks this process has gone through, as parent or child.
    pub fn forks() -> u64 {
        EPOCH.load(Ordering::Acquire)
    }

    /// Sets the read-only mapping of the pair `p` of `bytes` writable (for `take()`) or read-only again. Sealing it
    /// again drops the pages a `take()` wrote privately, so the mapping shows the pair's events once more.
    pub fn alias_protect(p: *const u8, bytes: usize, write: bool) -> bool {
        let ro = (alias_word(p) & !1) as *const u8;
        // SAFETY: `ro` is the pair's private mapping of `bytes` bytes, which only this buffer uses.
        protect(ro, bytes, bytes, 1, write) && (write || unsafe { madvise(ro.cast_mut().cast(), span(bytes), MADV_DONTNEED) } == 0)
    }

    unsafe fn pair(c: usize, born: u64) -> Option<*mut u8> {
        let bytes = page() << c;
        let fd = memfd_create(c"event-vision-sdk-events".as_ptr(), MFD_CLOEXEC);
        if fd < 0 {
            return None;
        }
        let rw = if ftruncate(fd, (page() + bytes) as i64) == 0 { mmap(std::ptr::null_mut(), page() + bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) } else { !0 as *mut c_void };
        let ro = if rw as isize != -1 { mmap(std::ptr::null_mut(), bytes, PROT_READ, MAP_PRIVATE, fd, page() as i64) } else { !0 as *mut c_void };
        close(fd);
        if ro as isize == -1 {
            if rw as isize != -1 {
                munmap(rw, page() + bytes);
            }
            return None;
        }
        let p = rw.cast::<u8>().add(page());
        header(p).write(c);
        p.cast::<usize>().sub(1).write(ro as usize | 1);
        let _a = arena();
        let i = SLOTS.iter().position(|s| s.at.load(Ordering::Relaxed) == 0).expect("live pairs never outnumber the slots");
        p.cast::<usize>().sub(3).write(i);
        SLOTS[i].born.store(born, Ordering::Relaxed);
        SLOTS[i].filling.store(true, Ordering::Relaxed);
        SLOTS[i].at.store(p as usize, Ordering::Release);
        Some(p)
    }

    unsafe fn unmap(p: *mut u8) {
        let len = span_of(p);
        if let Some(s) = slot(p) {
            s.at.store(0, Ordering::Release);
        }
        LIVE.fetch_sub(1, Ordering::AcqRel);
        munmap((alias_word(p) & !1) as *mut c_void, len - page());
        munmap(p.sub(page()).cast(), len);
    }

    // Checked before the arena lock, which a child whose handler has not run yet may have inherited held, and again
    // under it, since a fork may begin in between.
    fn refused() -> bool {
        OFF.load(Ordering::Acquire) || CHILD.load(Ordering::Acquire) || FORKING.load(Ordering::Acquire) > 0 || !home()
    }

    pub fn alias_alloc(bytes: usize) -> Option<(*mut u8, usize)> {
        if !opted() {
            return None;
        }
        let c = class_of(bytes)?;
        if !claim() {
            return None;
        }
        start();
        if refused() {
            return None;
        }
        #[cfg(test)]
        super::fault::hold(&super::fault::LOCK_HOLD, &super::fault::LOCK_IN);
        let born = {
            let mut a = arena();
            if refused() {
                return None;
            }
            let born = EPOCH.load(Ordering::Acquire);
            if a.held[c] > 0 {
                a.held[c] -= 1;
                let n = a.held[c];
                let p = std::mem::take(&mut a.free[c][n]) as *mut u8;
                let s = slot(p).expect("a free pair keeps its slot");
                s.born.store(born, Ordering::Release);
                s.filling.store(true, Ordering::Release);
                return Some((p, page() << c));
            }
            if LIVE.load(Ordering::Acquire) >= BOUND.load(Ordering::Acquire) {
                REFUSED.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            LIVE.fetch_add(1, Ordering::AcqRel);
            born
        };
        // SAFETY: `pair` only maps fresh memory and writes inside it.
        match unsafe { pair(c, born) } {
            Some(p) => Some((p, page() << c)),
            None => {
                LIVE.fetch_sub(1, Ordering::AcqRel);
                REFUSED.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    unsafe fn alias_free(p: *mut u8) {
        if !frozen(p) {
            let c = header(p).read();
            let mut a = arena();
            if a.held[c] < FREE_MAX {
                let n = a.held[c];
                a.free[c][n] = p as usize;
                a.held[c] += 1;
                return;
            }
        }
        unmap(p);
    }

    pub fn pairs() -> (usize, usize, u64) {
        (LIVE.load(Ordering::Acquire), BOUND.load(Ordering::Acquire), REFUSED.load(Ordering::Relaxed))
    }

    #[cfg(test)]
    pub fn set_bound(n: usize) -> usize {
        claim();
        start();
        BOUND.swap(n, Ordering::AcqRel)
    }

    #[cfg(test)]
    pub fn hold_arena(held: &AtomicBool, go: &AtomicBool) {
        let _a = arena();
        held.store(true, Ordering::Release);
        while !go.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
    }

    #[cfg(test)]
    pub fn forking(f: impl FnOnce()) {
        before_fork();
        f();
        after_fork_parent();
    }

    #[cfg(test)]
    pub fn fork_now(child: bool) {
        before_fork();
        if child {
            after_fork_child();
        } else {
            after_fork_parent();
        }
    }

    fn page() -> usize {
        static PAGE: AtomicUsize = AtomicUsize::new(0);
        match PAGE.load(Ordering::Relaxed) {
            0 => {
                // SAFETY: sysconf reads a constant of the system; _SC_PAGESIZE is 30 in glibc and musl on Linux.
                let p = usize::try_from(unsafe { sysconf(SC_PAGESIZE) }).ok().filter(|p| p.is_power_of_two()).unwrap_or(4096);
                PAGE.store(p, Ordering::Relaxed);
                p
            }
            p => p,
        }
    }

    #[allow(dead_code)]
    pub fn least() -> usize {
        page()
    }

    fn mapped(size: usize, align: usize) -> bool {
        size >= page() && align <= page()
    }

    fn span(size: usize) -> usize {
        (size + page() - 1) & !(page() - 1)
    }

    fn whole(size: usize) -> Layout {
        // SAFETY: 16 is a power of two and the size, a request `Layout` allowed plus two pages, stays below `isize::MAX`.
        unsafe { Layout::from_size_align_unchecked(span(size) + page(), 16) }
    }

    fn roomy(size: usize) -> Layout {
        whole(if size >= MIN_BYTES { size + size.min(4 * MIN_BYTES) } else { size })
    }

    fn boundary(base: *mut u8) -> *mut u8 {
        ((base as usize + 16 + page() - 1) & !(page() - 1)) as *mut u8
    }

    unsafe fn place(base: *mut u8) -> *mut u8 {
        let p = boundary(base);
        p.cast::<*mut u8>().sub(1).write(base);
        p
    }

    unsafe fn base(p: *mut u8) -> *mut u8 {
        p.cast::<*mut u8>().sub(1).read()
    }

    pub struct Pages;

    // SAFETY: a large request takes `span(size)` bytes on a page boundary inside a system allocation at least one page
    // longer, whose start is stored in the 8 bytes before the boundary; every other request goes to the system allocator
    // unchanged. The system allocator reuses freed memory, so large buffers cost no fresh page faults. A buffer that
    // grows inside the usable size of its allocation keeps its place: a page-boundary buffer the system allocator moves
    // must be moved again onto a boundary, so a plain allocation leaves room for the next doubling (up to 4 MiB).
    unsafe impl GlobalAlloc for Pages {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            if !mapped(l.size(), l.align()) {
                return System.alloc(l);
            }
            let b = System.alloc(roomy(l.size()));
            if b.is_null() { b } else { place(b) }
        }
        unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
            if !mapped(l.size(), l.align()) {
                return System.alloc_zeroed(l);
            }
            let b = System.alloc_zeroed(whole(l.size()));
            if b.is_null() { b } else { place(b) }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            if !mapped(l.size(), l.align()) {
                System.dealloc(p, l)
            } else if let Some(i) = crate::slab::owns(p) {
                crate::slab::release(i)
            } else if alias_of(p, l.size(), l.align()).is_some() {
                alias_free(p)
            } else {
                System.dealloc(base(p), whole(l.size()))
            }
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
            if l.align() == 8 && size > FAIL_GROWTH_ABOVE.try_with(|c| c.get()).unwrap_or(usize::MAX) {
                return std::ptr::null_mut();
            }
            if let Some(i) = mapped(l.size(), l.align()).then(|| crate::slab::owns(p)).flatten() {
                if let Some(q) = crate::slab::grow(p, i, l.size(), size) {
                    return q;
                }
                let q = self.alloc(Layout::from_size_align_unchecked(size, l.align()));
                if !q.is_null() {
                    std::ptr::copy_nonoverlapping(p, q, l.size().min(size));
                    crate::slab::release(i);
                }
                return q;
            }
            match (mapped(l.size(), l.align()), mapped(size, l.align())) {
                (false, false) => System.realloc(p, l, size),
                (true, true) if alias_of(p, l.size(), l.align()).is_some() => {
                    if size <= page() << header(p).read() && !frozen(p) {
                        return p;
                    }
                    let q = match alias_alloc(size) {
                        Some((q, _)) => q,
                        None => self.alloc(Layout::from_size_align_unchecked(size, l.align())),
                    };
                    if !q.is_null() {
                        std::ptr::copy_nonoverlapping(p, q, l.size());
                        alias_free(p);
                    }
                    q
                }
                (true, true) => {
                    let old = base(p);
                    if p as usize - old as usize + span(size) <= malloc_usable_size(old.cast()) {
                        return p;
                    }
                    let b = System.realloc(old, whole(l.size()), roomy(size).size());
                    if b.is_null() {
                        return b;
                    }
                    let (q, moved) = (boundary(b), b.add(p as usize - old as usize));
                    if moved != q {
                        std::ptr::copy(moved, q, l.size().min(size));
                    }
                    place(b)
                }
                _ => {
                    let q = self.alloc(Layout::from_size_align_unchecked(size, l.align()));
                    if !q.is_null() {
                        std::ptr::copy_nonoverlapping(p, q, l.size().min(size));
                        self.dealloc(p, l);
                    }
                    q
                }
            }
        }
    }

    #[global_allocator]
    static ALLOC: Pages = Pages;

    thread_local!(static FAIL_GROWTH_ABOVE: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) });

    /// Test fault: on this thread, growing an 8-byte-aligned allocation past `bytes` fails as if memory ran out.
    #[allow(dead_code)]
    pub fn fail_growth_above(bytes: usize) { let _ = FAIL_GROWTH_ABOVE.try_with(|c| c.set(bytes)); }

    pub fn protect(p: *const u8, bytes: usize, capacity: usize, align: usize, write: bool) -> bool {
        if bytes == 0 {
            return true;
        }
        if bytes > capacity || !mapped(capacity, align) || p as usize & (page() - 1) != 0 {
            return false;
        }
        #[cfg(test)]
        if super::fault::hit() {
            return false;
        }
        // SAFETY: `p` starts a `Pages` allocation of `capacity` bytes on a page boundary, and `span(bytes)` lies inside
        // its `span(capacity)` pages, which the buffer owns.
        unsafe { mprotect(p as *mut c_void, span(bytes), if write { PROT_READ | PROT_WRITE } else { PROT_READ }) == 0 }
    }
}

#[cfg(all(target_os = "linux", not(miri)))]
#[allow(unused_imports)]
pub use imp::{alias_alloc, alias_of, alias_protect, bound_for, checkout, dead, fail_growth_above, filled, forks, frozen, least, pairs, protect, writing};

#[cfg(all(test, target_os = "linux", not(miri)))]
pub use imp::{fork_now, forking, hold_arena, set_bound};

#[cfg(not(all(target_os = "linux", not(miri))))]
#[allow(dead_code)]
pub fn fail_growth_above(_: usize) {}

#[cfg(not(all(target_os = "linux", not(miri))))]
pub fn least() -> usize {
    0
}

#[cfg(not(all(target_os = "linux", not(miri))))]
pub fn alias_alloc(_: usize) -> Option<(*mut u8, usize)> {
    None
}

#[cfg(not(all(target_os = "linux", not(miri))))]
/// # Safety
/// `p` must start a live allocation of the global allocator made with `capacity` bytes and alignment `align`.
pub unsafe fn alias_of(_: *const u8, _: usize, _: usize) -> Option<*const u8> {
    None
}

#[cfg(not(all(target_os = "linux", not(miri))))]
pub fn alias_protect(_: *const u8, _: usize, _: bool) -> bool {
    false
}

#[cfg(not(all(target_os = "linux", not(miri))))]
pub fn frozen(_: *const u8) -> bool {
    false
}

#[cfg(not(all(target_os = "linux", not(miri))))]
pub fn filled(_: *const u8) {}

#[cfg(not(all(target_os = "linux", not(miri))))]
pub fn dead(_: *const u8) -> bool {
    false
}

#[cfg(not(all(target_os = "linux", not(miri))))]
pub fn forks() -> u64 {
    0
}

#[cfg(not(all(target_os = "linux", not(miri))))]
pub fn checkout(_: *const u8) {}

#[cfg(not(all(target_os = "linux", not(miri))))]
pub fn writing() -> Writing {
    Writing(())
}

/// A batch under way ([`writing`]).
pub struct Writing(());

pub fn alias_vec<T>(want: usize) -> Option<Vec<T>> {
    let size = std::mem::size_of::<T>();
    let bytes = want.checked_mul(size)?;
    if size == 0 || bytes == 0 || bytes > ALIAS_MAX || std::mem::align_of::<T>() > least() || least() % size != 0 {
        return None;
    }
    let (p, room) = alias_alloc(bytes)?;
    // SAFETY: `p` starts `room` writable bytes on a page boundary that only this vector owns; its capacity fills them
    // exactly, since the element size divides a page, and `Pages` frees or grows it by its header.
    Some(unsafe { Vec::from_raw_parts(p.cast::<T>(), 0, room / size) })
}

#[cfg(not(all(target_os = "linux", not(miri))))]
pub fn protect(_: *const u8, bytes: usize, _: usize, _: usize, _: bool) -> bool {
    bytes == 0
}
