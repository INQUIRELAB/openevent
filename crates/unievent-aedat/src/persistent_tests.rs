//! The observations are made by the actual whole-reader codec initializers.
use super::*;
use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::{Arc, Barrier, Mutex};
use std::thread::ThreadId;

pub(crate) struct Trace {
    phase: &'static str,
    entry: Option<Barrier>,
    ids: Mutex<HashSet<ThreadId>>,
}
thread_local! { static TRACE: RefCell<Option<Arc<Trace>>> = const { RefCell::new(None) }; }
pub(crate) fn trace(phase: &'static str) -> Option<Arc<Trace>> {
    TRACE.with(|t| t.borrow().as_ref().filter(|t| t.phase == phase).cloned())
}
impl Trace {
    pub(crate) fn enter(&self) {
        self.ids.lock().unwrap().insert(std::thread::current().id());
        if let Some(entry)=&self.entry { entry.wait(); }
    }
}

// Share the existing real NONE/FTAB wire fixture, including its independent decoder comparisons.
mod wire {
    include!("persistent_wire.rs");
}

fn read(rows: bool, workers: usize, trace: Option<Arc<Trace>>) -> (Vec<(u16, u16, u8, i64)>, AedatCounters, String) {
    let packets: Vec<_> = (0..40).map(|k| (0, (0..4096).map(|i| k * 4096 + i).collect())).collect();
    let bytes = wire::file(&packets, false);
    let mut rd = Aedat4Reader::new(std::io::Cursor::new(bytes)).unwrap().with_workers(workers)
        .with_acquisition(AcquisitionId::durable(777).unwrap()).unwrap();
    TRACE.with(|t| *t.borrow_mut() = trace);
    let mut out = Vec::new();
    if rows {
        let mut batch = EventBatch::new(Geometry::new(100, 100));
        rd.decode_all(None, &mut SoaSink::new(&mut batch)).unwrap();
        out.extend((0..batch.len()).map(|i| (batch.x()[i], batch.y()[i], batch.p()[i], batch.t()[i])));
    } else {
        rd.decode_all(None, &mut unievent_core::Each(|x, y, p, t| out.push((x, y, p, t)))).unwrap();
    }
    TRACE.with(|t| *t.borrow_mut() = None);
    (out, rd.counters, rd.ledger().to_json())
}

fn observe(rows: bool) -> HashSet<ThreadId> {
    // These two guards can run in the same harness process: give their entry barriers distinct pools.
    let workers = if rows { 3 } else { 4 };
    let trace = Arc::new(Trace { phase: if rows { "rows" } else { "direct" }, entry: Some(Barrier::new(workers)), ids: Mutex::new(HashSet::new()) });
    let expected = read(rows, 1, None);
    let actual = read(rows, workers, Some(trace.clone()));
    assert_eq!(actual, expected, "persistent reader events and counters differ from serial");
    let ids = trace.ids.lock().unwrap().clone();
    assert_eq!(ids.len(), workers, "identity guard must observe every configured worker");
    ids
}

#[test]
fn today_aedat_persistent_rows_workers() {
    let warm = std::thread::spawn(|| observe(true)).join().unwrap();
    for _ in 0..3 {
        let next = std::thread::spawn(|| observe(true)).join().unwrap();
        assert_eq!(next, warm, "persistent workers were recreated: rows");
    }
}

#[test]
fn today_aedat_persistent_direct_workers() {
    let warm = std::thread::spawn(|| observe(false)).join().unwrap();
    for _ in 0..3 {
        let next = std::thread::spawn(|| observe(false)).join().unwrap();
        assert_eq!(next, warm, "persistent workers were recreated: direct");
    }
}

fn contract_body() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    // Caller-only explicit serial behavior; fill and emit deliberately capture !Send state.
    let caller = std::thread::current().id();
    let seen = std::rc::Rc::new(std::cell::Cell::new(0));
    let (mut next, mut output) = (0usize, Vec::new());
    super::parallel::ordered(1, |job: &mut usize| { *job = next; next += 1; next <= 9 },
        || { assert_eq!(std::thread::current().id(), caller); },
        |_, job| { assert_eq!(std::thread::current().id(), caller); *job },
        |_, v| { seen.set(seen.get() + 1); output.push(v); });
    assert_eq!(output, (0..9).collect::<Vec<_>>());
    assert_eq!(seen.get(), 9);

    // Force a later error to arrive first, preserving ordinary errors in source order.
    let ready = AtomicBool::new(false);
    let (mut next, mut output) = (0usize, Vec::new());
    super::parallel::ordered(2, |job: &mut usize| { *job = next; next += 1; next <= 12 }, || (),
        |_, job| { if *job == 0 { while !ready.load(Ordering::Acquire) { std::thread::yield_now(); } }
            if *job == 2 { ready.store(true, Ordering::Release); }
            if *job == 2 { Err(*job) } else { Ok(*job) } },
        |_, v| output.push(v));
    assert_eq!(output, (0..12).map(|v| if v == 2 { Err(v) } else { Ok(v) }).collect::<Vec<_>>());

    // Initialization and decode panic payloads survive; every task completes and the next call still works.
    for during_init in [true, false] {
        let first = AtomicBool::new(true);
        let mut next = 0;
        let result = catch_unwind(AssertUnwindSafe(|| super::parallel::ordered(2,
            |job: &mut usize| { *job = next; next += 1; next <= 9 },
            || { if during_init && first.swap(false, Ordering::Relaxed) { std::panic::panic_any(91usize); } },
            |_, job| { if !during_init && *job == 0 { std::panic::panic_any(91usize); } *job }, |_, _| ())));
        assert_eq!(*result.unwrap_err().downcast::<usize>().unwrap(), 91);
        assert_eq!(read(true, 2, None), read(true, 1, None));
    }

    // Borrowed jobs are dropped only after all live row tasks finish on fill and emit cancellation.
    for in_fill in [true, false] {
        struct Borrowed<'a>(Option<&'a mut usize>);
        impl Default for Borrowed<'_> { fn default() -> Self { Self(None) } }
        let mut rows = [0; 40];
        let completed = AtomicUsize::new(0);
        let mut slots = rows.iter_mut();
        let mut filled = 0;
        let result = catch_unwind(AssertUnwindSafe(|| super::parallel::ordered(2,
            |job: &mut Borrowed<'_>| { if in_fill && filled == 4 { std::panic::panic_any(92usize); }
                job.0 = slots.next(); filled += usize::from(job.0.is_some()); job.0.is_some() }, || (),
            |_, job| { **job.0.as_mut().unwrap() = 7; completed.fetch_add(1, Ordering::Release); },
            |_, _| { if !in_fill { std::panic::panic_any(92usize); } })));
        assert_eq!(*result.unwrap_err().downcast::<usize>().unwrap(), 92);
        assert_eq!(rows.iter().filter(|&&v| v == 7).count(), completed.load(Ordering::Acquire));
        assert!(completed.load(Ordering::Acquire) > 0);
    }

    // Emit recursion from an external coordinator can use the same pool while outer tasks are in flight.
    let (mut next, mut emitted) = (0, 0);
    super::parallel::ordered(2, |job: &mut usize| { *job = next; next += 1; next <= 10 }, || (), |_, j| *j,
        |_, _| { assert_eq!(read(true, 2, None), read(true, 1, None)); emitted += 1; });
    assert_eq!(emitted, 10);

    // Occupy every selected worker with a nested coordinator: the inner path must stay on that worker.
    let pool = unievent_parallel::pool_for(2).unwrap();
    let barrier = Barrier::new(2);
    pool.in_place_scope(|scope| for _ in 0..2 { scope.spawn(|_| {
        barrier.wait();
        assert_eq!(read(true, 2, None), read(true, 1, None));
    }); });

    // No trace barriers here: independent readers share one finite-task pool concurrently.
    std::thread::scope(|scope| for _ in 0..6 { scope.spawn(|| {
        assert_eq!(read(true, 2, None), read(false, 1, None));
    }); });
}

#[test]
fn contract_child() {
    if policy_child() { return; }
    if std::env::var_os("EVENT_VISION_SDK_AEDAT_CONTRACT_CHILD").is_some() { contract_body(); }
}

#[test]
fn today_aedat_persistent_execution_contract() {
    use std::process::{Command, Stdio};
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "persistent_tests::contract_child", "--nocapture"])
        .env("EVENT_VISION_SDK_AEDAT_CONTRACT_CHILD", "1").stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(25);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() { break status; }
        if std::time::Instant::now() >= deadline { child.kill().unwrap(); break child.wait().unwrap(); }
        std::thread::sleep(std::time::Duration::from_millis(10));
    };
    let output = child.wait_with_output().unwrap();
    if !status.success() {
        for line in String::from_utf8_lossy(&output.stdout).lines().chain(String::from_utf8_lossy(&output.stderr).lines()) { eprintln!("child: {line}"); }
    }
    assert!(status.success(), "AEDAT_PERSISTENT_EXECUTION_CONTRACT: child failed or timed out");
}

include!("policy_tests.rs");
