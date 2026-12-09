use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::process::Command;

use unievent_core::EventCD;
use unievent_repr::ops::{hats, HatsCfg, OpError};

struct Failing;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static SEEN: Cell<usize> = const { Cell::new(0) };
    static FAIL_AT: Cell<usize> = const { Cell::new(usize::MAX) };
}

fn refuse() -> bool {
    ARMED.with(|a| {
        if !a.get() {
            return false;
        }
        let n = SEEN.with(|s| {
            let n = s.get();
            s.set(n + 1);
            n
        });
        n == FAIL_AT.with(Cell::get)
    })
}

unsafe impl GlobalAlloc for Failing {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if refuse() { std::ptr::null_mut() } else { unsafe { System.alloc(layout) } }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if refuse() { std::ptr::null_mut() } else { unsafe { System.realloc(ptr, layout, new_size) } }
    }
}

#[global_allocator]
static ALLOCATOR: Failing = Failing;

fn run(fail_at: usize) -> (Result<(), OpError>, usize) {
    let ev: Vec<EventCD> = (0..200).map(|i| EventCD { x: (i % 3) as u16, y: 0, p: 1, t: i as i64 }).collect();
    let cfg = HatsCfg { cell: 4, radius: 1, delta_t: 1_000, tau: 50.0 };
    FAIL_AT.with(|f| f.set(fail_at));
    SEEN.with(|s| s.set(0));
    ARMED.with(|a| a.set(true));
    let out = hats(&ev, (4, 4), &cfg).map(|_| ());
    ARMED.with(|a| a.set(false));
    (out, SEEN.with(Cell::get))
}

#[test]
fn today_hats_allocation_failures_are_errors() {
    if std::env::args().any(|a| a == "hats_alloc_child") {
        let (ok, total) = run(usize::MAX);
        assert!(ok.is_ok() && total > 4);
        for n in 0..total {
            assert_eq!(run(n).0, Err(OpError::OutOfMemory), "allocation {n} of {total}");
        }
        return;
    }
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "today_hats_allocation_failures_are_errors", "hats_alloc_child", "--nocapture", "--test-threads=1"])
        .output()
        .unwrap();
    assert!(out.status.success(), "OPS_HATS_ALLOCATION_MUST_BE_FALLIBLE: {:?} {}", out.status, String::from_utf8_lossy(&out.stderr));
}
