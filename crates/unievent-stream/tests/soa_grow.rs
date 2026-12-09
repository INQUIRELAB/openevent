//! `SoaSink` reserves its four columns one by one. When a later column's reservation
//! fails after earlier columns moved, the sink takes the new pointers before it panics, so the events written after
//! the panic land in the batch. An allocator that refuses large requests while armed makes the time column's
//! reservation fail after x and y moved; while armed it also keeps every block a move frees, so a stale pointer shows
//! as a wrong event rather than heap damage. Falsifies: "a reservation that fails part way leaves the sink writing
//! into the columns' old storage".

use std::alloc::{GlobalAlloc, Layout, System};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::Mutex;
use unievent_core::{Geometry, Sink};
use unievent_stream::{EventBatch, SoaSink};

/// The system allocator, refusing any block larger than `LIMIT`; while `KEEP` is set, moves allocate a new block and
/// keep the old one, and frees are skipped.
struct Refuses;
static LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);
static KEEP: AtomicBool = AtomicBool::new(false);
// Fixed storage avoids recursively allocating from this allocator while remembering moved/freed blocks.
static KEPT: Mutex<[Option<(usize, Layout)>; 128]> = Mutex::new([None; 128]);

unsafe fn retire(p: *mut u8, l: Layout) {
    let mut kept = KEPT.lock().unwrap();
    if KEEP.load(SeqCst) {
        let Some(slot) = kept.iter_mut().find(|slot| slot.is_none()) else { std::process::abort() };
        *slot = Some((p as usize, l));
    } else {
        // SAFETY: the caller relinquished this System allocation with its original layout.
        unsafe { System.dealloc(p, l) };
    }
}

struct Release;
impl Drop for Release {
    fn drop(&mut self) {
        KEEP.store(false, SeqCst);
        for slot in KEPT.lock().unwrap().iter_mut() {
            if let Some((p, l)) = slot.take() {
                // SAFETY: retired allocations remain owned here until this one-time cleanup.
                unsafe { System.dealloc(p as *mut u8, l) };
            }
        }
    }
}

// SAFETY: every block comes from `System` with the caller's layout; kept blocks remain valid until Release drops.
unsafe impl GlobalAlloc for Refuses {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if l.size() > LIMIT.load(SeqCst) {
            return std::ptr::null_mut();
        }
        // SAFETY: the caller's layout, as `GlobalAlloc::alloc` requires.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: `p` came from System with layout `l`; retire owns it from now on.
        unsafe { retire(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        if n > LIMIT.load(SeqCst) {
            return std::ptr::null_mut();
        }
        if !KEEP.load(SeqCst) {
            // SAFETY: `p` came from `System` with layout `l`, and `n` is the caller's valid new size.
            return unsafe { System.realloc(p, l, n) };
        }
        // SAFETY: the new layout has the old alignment and the caller's valid size; both blocks hold min(old, new)
        // bytes, and the old block stays allocated.
        unsafe {
            let q = System.alloc(Layout::from_size_align_unchecked(n, l.align()));
            if !q.is_null() {
                std::ptr::copy_nonoverlapping(p, q, l.size().min(n));
                retire(p, l);
            }
            q
        }
    }
}

#[global_allocator]
static ALLOC: Refuses = Refuses;

#[test]
fn today_s1_soa_sink_survives_a_failed_reservation() {
    let _release = Release;
    let mut b = EventBatch::with_capacity(Geometry::new(64, 64), 8);
    {
        let mut s = SoaSink::new(&mut b);
        s.cd(1, 2, 1, 10);
        // x and y take 512 KiB each, the time column 2 MiB: refused
        KEEP.store(true, SeqCst);
        LIMIT.store(1 << 20, SeqCst);
        let failed = catch_unwind(AssertUnwindSafe(|| s.cd_spare(1 << 18).map(|sp| sp.room())));
        LIMIT.store(usize::MAX, SeqCst);
        assert!(failed.is_err(), "a reservation past the allocator's limit succeeded: {failed:?}");
        s.cd(3, 4, 0, 11);
        s.cd_columns(&[5, 6], &[7, 8], &[1, 0], &[12, 13]);
        s.cd_vector(32, 9, 1, 14, 0b101);
    }
    KEEP.store(false, SeqCst);
    let got: Vec<(u16, u16, u8, i64)> = (0..b.len()).map(|i| (b.x()[i], b.y()[i], b.p()[i], b.t()[i])).collect();
    let want = vec![(1, 2, 1, 10), (3, 4, 0, 11), (5, 7, 1, 12), (6, 8, 0, 13), (32, 9, 1, 14), (34, 9, 1, 14)];
    assert_eq!(got, want, "the events written after a failed reservation");
}
