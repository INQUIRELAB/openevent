//! Capture bookkeeping stays flat between 100,000 and 1,000,000 frames, including recurring anomalies.
//! The allocator samples every allocation/reallocation, including temporary intra-call memory.
use unievent_capture::{CaptureAccounting, FrameMeta};
use unievent_evidence::Cause;
use unievent_evt::FrameEnd;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering::SeqCst};

static LIVE: AtomicIsize = AtomicIsize::new(0);
static PEAK: AtomicIsize = AtomicIsize::new(0);
struct Counting;
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            let n = LIVE.fetch_add(l.size() as isize, SeqCst) + l.size() as isize;
            PEAK.fetch_max(n, SeqCst);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
        LIVE.fetch_sub(l.size() as isize, SeqCst);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, n) };
        if !q.is_null() {
            let live = LIVE.fetch_add(n as isize - l.size() as isize, SeqCst) + n as isize - l.size() as isize;
            PEAK.fetch_max(live, SeqCst);
        }
        q
    }
}
#[global_allocator]
static A: Counting = Counting;

#[test]
fn accounting_heap_is_bounded_over_a_million_frames() {
    let mut outcomes = Vec::with_capacity(2);
    for known_period in [true, false] {
        let base = LIVE.load(SeqCst);
        PEAK.store(base, SeqCst);
        let mut a = CaptureAccounting::default();
        let (mut warm_live, mut warm_peak) = (0, 0);
        let mut sequence = 0;
        for i in 0..1_000_000u32 {
            // With sequence +2 there are no +1 samples, so the period remains unknown throughout.
            sequence += if known_period { 1 } else { 2 };
            a.on_frame(&FrameMeta { sequence, timestamp_us: i as i64 * 4000, error: i % 991 == 0, bytesused: 64 }, 64);
            a.on_decoded(64, FrameEnd { valid_len: 56, marker: i % 997 != 0 });
            if i % 1000 == 0 {
                a.on_injected_drop(i as u64, 3984);
                a.on_before_base(1, 1);
                a.on_cut(Cause::MarkerMidFrame, 8, i as u64 * 4000);
            }
            if i % 1000 == 1 {
                a.on_hole(i as u64, 3984);
                a.on_time_high_regained(i as u64 * 4000 + 64);
            }
            if i == 99_999 {
                warm_live = LIVE.load(SeqCst);
                warm_peak = PEAK.swap(warm_live, SeqCst);
            }
        }
        let grown = LIVE.load(SeqCst);
        let peak = PEAK.load(SeqCst);
        eprintln!("known_period={known_period}: live 100k={} B, 1M={} B; peaks {} / {} B", warm_live-base, grown-base, warm_peak-base, peak-base);
        assert_eq!(a.timing().period_us, known_period.then_some(4000), "period scenario");
        outcomes.push((known_period, grown - warm_live, peak - warm_peak));
    }
    assert!(outcomes.iter().all(|(_, live, _)| *live <= 4096), "accounting retained heap grew after warmup: {outcomes:?}");
    assert!(outcomes.iter().all(|(_, _, peak)| *peak <= 4096), "accounting transient peak grew after warmup: {outcomes:?}");
}
