//! Allocation accounting excludes the output file and measures live Rust heap across 2,000 more chunks.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io;
use unievent_record::{CloseReason, Level, Probe, Recorder, Settings, Storage};
thread_local! {
    static LIVE: Cell<i64> = const { Cell::new(0) };
    static WATCH: Cell<bool> = const { Cell::new(false) };
}
struct Heap;
fn note(n: i64) { let _ = WATCH.try_with(|w| if w.get() { let _ = LIVE.try_with(|v| v.set(v.get() + n)); }); }
unsafe impl GlobalAlloc for Heap {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) }; if !p.is_null() { note(layout.size() as i64); } p
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) }; if !p.is_null() { note(layout.size() as i64); } p
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) { note(-(layout.size() as i64)); unsafe { System.dealloc(p, layout) }; }
    unsafe fn realloc(&self, p: *mut u8, old: Layout, new: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, old, new) }; if !q.is_null() { note(new as i64 - old.size() as i64); } q
    }
}
#[global_allocator] static ALLOCATOR: Heap = Heap;
struct Discard(u64);
impl Storage for Discard {
    fn write_all(&mut self, b: &[u8]) -> io::Result<()> { self.0 += b.len() as u64; Ok(()) }
    fn sync_data(&mut self) -> io::Result<()> { Ok(()) }
}
struct Fast;
impl Probe for Fast {
    fn elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::from_nanos(1) }
    fn write_all(&mut self, _: &[u8]) -> io::Result<()> { Ok(()) }
    fn sync_data(&mut self) -> io::Result<()> { Ok(()) }
}
#[test]
fn chunk_history_does_not_accumulate_on_the_heap() {
    let _runtime = unievent_record::seam::deterministic();
    let mut s = Settings { chunk_raw_bytes: 1, level: Level::Close, ..Settings::default() };
    s.storage.probe_bytes = 4096;
    s.storage.frame_ceiling = 1; s.storage.byte_ceiling = 1; s.storage.evidence_ceiling = 0;
    let mut r = Recorder::open(Discard(0), s, &mut Fast, [1; 16], 0, 0).unwrap();
    for i in 0..100 { r.refused(1, 1, b"frame", i).unwrap(); }
    WATCH.with(|w| w.set(true));
    let start = LIVE.with(Cell::get);
    for i in 100..2100 { r.refused(1, 1, b"frame", i).unwrap(); }
    let retained = LIVE.with(Cell::get) - start;
    WATCH.with(|w| w.set(false));
    assert!(r.storage().0 > 200_000, "test never wrote its chunk history");
    assert!(retained <= 32 * 1024, "chunk index history retained {retained} heap bytes beyond warm-up");
    let (out, state) = r.close(CloseReason::Stop, 2100).unwrap();
    assert!(out.0 > 300_000 && matches!(state, unievent_record::CloseState::Done));
}
