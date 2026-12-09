//! These guards enter through the public reader on self-contained, valid HDF5 bytes. The archived
//! libhdf5 fixture supplies the container/schema, and the established conformance encoder supplies ECF.
use super::*;
use crate::parallel::test_trace::{self, Snapshot, Trace};
use std::collections::HashSet;
use std::io::Cursor;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

#[path = "../../unievent-conformance/tests/speed1_ecf/mod.rs"]
mod ecf_fixture_codec;

const WORKERS: usize = 2;
const CHUNKS: usize = 24;
const CHUNK_EVENTS: usize = 4096;
type Row = (u16, u16, u8, i64);
// These two guards may share a process-owned pool after the fix. Do not let their private
// all-worker barriers occupy one worker each while waiting for the other guard to release it.
static IDENTITY_GUARD: Mutex<()> = Mutex::new(());

#[derive(Debug, Default, PartialEq, Eq)]
struct Rows {
    events: Vec<Row>,
    epochs: Vec<(usize, ClockEpoch, i64)>,
    boundaries: Vec<usize>,
    publishers: HashSet<ThreadId>,
}
impl Sink for Rows {
    fn cd_vector(&mut self, x: u16, y: u16, p: u8, t: i64, mut mask: u32) {
        while mask != 0 {
            self.cd(x.wrapping_add(mask.trailing_zeros() as u16), y, p, t);
            mask &= mask - 1;
        }
    }
    fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) {
        self.publishers.insert(thread::current().id());
        self.events.push((x, y, p, t));
    }
    fn clock_epoch(&mut self, epoch: ClockEpoch, t: i64) { self.epochs.push((self.events.len(), epoch, t)); }
    fn trigger(&mut self, _: i64, _: u8, _: bool) { panic!("unexpected trigger"); }
    fn others(&mut self, _: i64, _: u16, _: u32) { panic!("unexpected other event"); }
    fn flush(&mut self) { self.boundaries.push(self.events.len()); }
}

fn le64(bytes: &[u8], p: usize) -> u64 { u64::from_le_bytes(bytes[p..p + 8].try_into().unwrap()) }

// Follow the classic object header and its continuation blocks, just as h5::File::header does.
// Returning the physical message payload lets us update the existing valid container without an
// independent HDF5 writer or direct mutation of the reader's in-memory dataset on the clean path.
fn message_offset(bytes: &[u8], header: u64, wanted: u16) -> usize {
    let header = header as usize;
    assert_eq!(bytes[header], 1);
    let size = u32::from_le_bytes(bytes[header + 8..header + 12].try_into().unwrap()) as usize;
    let mut blocks = vec![(header + 16, size)];
    let mut bi = 0;
    while bi < blocks.len() {
        let (start, size) = blocks[bi];
        bi += 1;
        let mut p = start;
        while p + 8 <= start + size {
            let typ = u16::from_le_bytes(bytes[p..p + 2].try_into().unwrap());
            let len = u16::from_le_bytes(bytes[p + 2..p + 4].try_into().unwrap()) as usize;
            assert!(p + 8 + len <= start + size);
            if typ == wanted { return p + 8; }
            if typ == 0x10 { blocks.push((le64(bytes, p + 8) as usize, le64(bytes, p + 16) as usize)); }
            p += 8 + len;
        }
    }
    panic!("committed HDF5 fixture has no message {wanted:#x}");
}

fn fixture(raw_filter: bool) -> (Vec<u8>, Vec<Row>) {
    fixture_shape(|_| raw_filter, CHUNKS, CHUNK_EVENTS)
}

fn fixture_shape(raw_chunk: impl Fn(usize) -> bool, chunks: usize, chunk_events: usize) -> (Vec<u8>, Vec<Row>) {
    use ecf_fixture_codec::{encode, model_decode, Layout};
    assert!(((1..=64).contains(&chunks) || chunks == 128) && (1..=65535).contains(&chunk_events));
    let mut bytes = include_bytes!("../fixtures/tiny_1.hdf5").to_vec();
    let header = h5::File::open(Cursor::new(&bytes)).unwrap().resolve("CD/events").unwrap();
    let ds = message_offset(&bytes, header, h5::MSG_DATASPACE);
    let ly = message_offset(&bytes, header, h5::MSG_LAYOUT);
    assert_eq!(&bytes[ds..ds + 2], &[1, 1]);
    assert_eq!(&bytes[ly..ly + 3], &[3, 2, 2]);
    let len = (chunks * chunk_events) as u64;
    bytes[ds + 8..ds + 16].copy_from_slice(&len.to_le_bytes());
    if bytes[ds + 2] & 1 != 0 { bytes[ds + 16..ds + 24].copy_from_slice(&len.to_le_bytes()); }
    bytes[ly + 11..ly + 15].copy_from_slice(&(chunk_events as u32).to_le_bytes());
    let (mut refs, mut truth) = (Vec::new(), Vec::new());
    for c in 0..chunks {
        let raw_filter = raw_chunk(c);
        let events: Vec<Row> = (0..chunk_events).map(|i| {
            let k = c * chunk_events + i;
            ((k % 640) as u16, ((k / 5) % 480) as u16, (k % 2) as u8, 10_000 + k as i64 * 3)
        }).collect();
        let encoded = if raw_filter {
            events.iter().flat_map(|&(x, y, p, t)| {
                [&x.to_le_bytes()[..], &y.to_le_bytes(), &(p as i16).to_le_bytes(), &[0; 2], &t.to_le_bytes()].concat()
            }).collect::<Vec<_>>()
        } else {
            let layout = [Layout::YsXsPsPacked, Layout::XsPsPacked, Layout::Masked][c % 3];
            let encoded = encode(&events, layout);
            assert_eq!(model_decode(&encoded).unwrap(), events);
            encoded
        };
        refs.push(h5::ChunkRef { start: (c * chunk_events) as u64, addr: bytes.len() as u64, size: encoded.len() as u32, filter_mask: raw_filter as u32 });
        bytes.extend_from_slice(&encoded); truth.extend(events);
    }
    // Classic v0 raw-data chunk B-tree. K=32 from the committed superblock:
    // every reserved node holds 64 children plus 65 keys. Non-root leaves
    // use 32 children; the 128-chunk case has a level-1 root and sibling links.
    while bytes.len() % 8 != 0 { bytes.push(0); }
    let node_bytes = 24 + 64 * 32 + 24;
    let root = bytes.len() as u64;
    let mut append_node = |level: u8, entries: &[h5::ChunkRef], end: u64, left: u64, right: u64| {
        assert!(!entries.is_empty() && entries.len() <= 64);
        let base = bytes.len();
        bytes.extend_from_slice(b"TREE"); bytes.push(1); bytes.push(level);
        bytes.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        bytes.extend_from_slice(&left.to_le_bytes()); bytes.extend_from_slice(&right.to_le_bytes());
        for entry in entries {
            bytes.extend_from_slice(&entry.size.to_le_bytes()); bytes.extend_from_slice(&entry.filter_mask.to_le_bytes());
            bytes.extend_from_slice(&entry.start.to_le_bytes()); bytes.extend_from_slice(&0u64.to_le_bytes());
            bytes.extend_from_slice(&entry.addr.to_le_bytes());
        }
        bytes.extend_from_slice(&0u64.to_le_bytes()); bytes.extend_from_slice(&end.to_le_bytes()); bytes.extend_from_slice(&0u64.to_le_bytes());
        assert!(bytes.len() <= base + node_bytes);
        bytes.resize(base + node_bytes, 0);
    };
    if chunks <= 64 {
        append_node(0, &refs, len, u64::MAX, u64::MAX);
    } else {
        assert_eq!(chunks, 128);
        let leaves: Vec<_> = refs.chunks(32).collect();
        let leaf_addr = |i: usize| root + ((i + 1) * node_bytes) as u64;
        let root_entries: Vec<_> = leaves.iter().enumerate().map(|(i, leaf)| h5::ChunkRef { addr: leaf_addr(i), ..leaf[0] }).collect();
        append_node(1, &root_entries, len, u64::MAX, u64::MAX);
        for (i, leaf) in leaves.iter().enumerate() {
            let end = leaves.get(i + 1).map_or(len, |next| next[0].start);
            append_node(0, leaf, end,
                if i == 0 { u64::MAX } else { leaf_addr(i - 1) },
                if i + 1 == leaves.len() { u64::MAX } else { leaf_addr(i + 1) });
        }
    }
    bytes[ly + 3..ly + 11].copy_from_slice(&root.to_le_bytes());
    assert_eq!(bytes[8], 0);
    let eof = bytes.len() as u64; bytes[40..48].copy_from_slice(&eof.to_le_bytes());
    let reader = Hdf5Reader::new(Cursor::new(&bytes)).unwrap();
    assert_eq!((reader.len(), reader.dataset.chunks.len()), (len, chunks));
    assert!(reader.dataset.chunks.iter().enumerate().all(|(i, c)| c.filter_mask == raw_chunk(i) as u32));
    bytes.shrink_to_fit();
    truth.shrink_to_fit();
    (bytes, truth)
}

fn decode(bytes: &[u8], workers: Option<usize>, corrupt: bool) -> (Rows, Hdf5Counters, String) {
    let mut reader = Hdf5Reader::new(Cursor::new(bytes)).unwrap()
        .with_acquisition(AcquisitionId::durable(0x48444635).unwrap()).unwrap();
    if corrupt {
        // Existing hdf5_vs_libhdf5::chunk_diff covers these ordered accounting cases.
        reader.dataset.chunks[0].size = 2;
        let duplicate = reader.dataset.chunks[1];
        reader.dataset.chunks.insert(2, duplicate);
        let mut past = duplicate;
        past.start = reader.len() + reader.dataset.chunk_elems;
        reader.dataset.chunks.push(past);
        reader.dataset.chunks.remove(6); // a missing chunk below the extent
    }
    let mut rows = Rows::default();
    match workers {
        None => reader.decode_all(&mut rows).unwrap(),
        Some(n) => reader.decode_all_parallel(&mut rows, n).unwrap(),
    }
    (rows, reader.counters, reader.ledger().to_json())
}

fn task_ids(snapshot: &Snapshot, phase: &'static str) -> HashSet<ThreadId> {
    assert_eq!(snapshot.tasks.len(), CHUNKS, "real chunk decode entries");
    assert!(snapshot.tasks.iter().all(|(seen, _)| *seen == phase), "wrong filter branch");
    snapshot.tasks.iter().map(|(_, id)| *id).collect()
}

fn guard(raw_filter: bool) {
    let _isolated = IDENTITY_GUARD.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    assert_eq!(parallel::workers(WORKERS), WORKERS, "this isolated guard requires two available workers");
    let phase = if raw_filter { "raw-filter" } else { "ECF" };
    let caller = thread::current().id();
    let (bytes, truth) = fixture(raw_filter);
    let reference = decode(&bytes, None, false);
    assert_eq!(reference.0.events, truth, "the serial reader must match all source row fields");
    assert_eq!(reference.0.publishers, HashSet::from([caller]));
    assert_eq!(reference.1.events, (CHUNKS * CHUNK_EVENTS) as u64);
    assert_eq!(reference.1.bad_chunks, 0);
    assert_eq!(reference.1.lost_events, 0);
    let serial_trace = Trace::new(WORKERS);
    let one = test_trace::with_trace(Arc::clone(&serial_trace), || decode(&bytes, Some(1), false));
    assert_eq!(one, reference, "explicit one-worker rows, epochs, boundaries, counters and full ledger");
    let serial = serial_trace.snapshot();
    assert!(serial.first_seen.is_empty() && serial.contexts.is_empty() && serial.tasks.is_empty(), "one worker must stay on the caller");
    let malformed_reference = decode(&bytes, None, true);
    assert!(malformed_reference.1.bad_chunks > 0 && malformed_reference.1.bad_chunk_refs > 0 && malformed_reference.1.chunks_past_extent > 0);
    let warm = Trace::new(WORKERS);
    assert_eq!(test_trace::with_trace(Arc::clone(&warm), || decode(&bytes, Some(WORKERS), false)), reference);
    let warm = warm.snapshot();
    let warmed = task_ids(&warm, phase);
    assert!(warm.first_seen.len() <= WORKERS, "warm-up observes at most the configured new worker IDs");
    assert_eq!(warm.contexts.len(), WORKERS, "context barrier must activate all configured workers");
    assert_eq!(warmed.len(), WORKERS);
    assert!(!warmed.contains(&caller));
    let mut repeated = Vec::new();
    for run in 0..3 {
        let trace = Trace::new(WORKERS);
        assert_eq!(test_trace::with_trace(Arc::clone(&trace), || decode(&bytes, Some(WORKERS), false)), reference,
            "fresh reader {run}: full row fields, epochs, flush order, counters and ledger");
        let snapshot = trace.snapshot();
        let ids = task_ids(&snapshot, phase);
        assert_eq!(ids.len(), WORKERS, "repeat must execute on every configured worker");
        assert_eq!(snapshot.contexts.len(), WORKERS);
        assert!(!ids.contains(&caller));
        eprintln!("HDF5_REAL_PHASE phase={phase} run={run} chunks={} rows={} first_seen={} ids={ids:?} exact_rows_and_ledger=true", snapshot.tasks.len(), reference.0.events.len(), snapshot.first_seen.len());
        repeated.push((snapshot, ids));
    }
    assert_eq!(decode(&bytes, Some(WORKERS), true), malformed_reference, "malformed rows, epoch/flush order, counters and full ledger");
    eprintln!("HDF5_WARM phase={phase} first_seen={} ids={warmed:?} one_worker_caller_only=true malformed_exact=true", warm.first_seen.len());
    assert!(repeated.iter().all(|(snapshot, ids)| snapshot.first_seen.is_empty() && ids.is_subset(&warmed)),
        "HDF5_WORKERS_RECREATED phase={phase} warmed={warmed:?} repeated={repeated:?}");
}

#[test]
fn hdf5_ecf_workers_are_reused_across_real_readers() { guard(false); }

#[test]
fn hdf5_raw_filter_workers_are_reused_across_real_readers() { guard(true); }

#[test]
fn today_hdf5_one_worker_stays_on_caller() {
    let _isolated = IDENTITY_GUARD.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    assert_eq!(parallel::workers(WORKERS), WORKERS, "guard requires two available workers");
    for raw in [false, true] {
        let (bytes, _) = fixture(raw);
        let reference = decode(&bytes, None, false);
        let trace = Trace::new(WORKERS);
        let got = test_trace::with_trace(Arc::clone(&trace), || decode(&bytes, Some(1), false));
        let observed = trace.snapshot();
        assert_eq!(got, reference, "one-worker complete output and ledger");
        assert!(observed.contexts.is_empty() && observed.tasks.is_empty() && observed.first_seen.is_empty(),
            "HDF5_ONE_WORKER_NOT_CALLER_ONLY: {observed:?}");
    }
}

fn execution_contract_body() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    // Borrowed, !Send coordinator state is intentionally captured by fill and emit.
    let caller = thread::current().id();
    let publications = std::rc::Rc::new(std::cell::Cell::new(0));
    let (mut next, mut output) = (0usize, Vec::new());
    parallel::ordered(1,
        |job: &mut usize| { *job = next; next += 1; next <= 12 },
        || assert_eq!(thread::current().id(), caller),
        |_, job| { assert_eq!(thread::current().id(), caller); *job },
        |_, result| { publications.set(publications.get() + 1); output.push(result); });
    assert_eq!(output, (0..12).collect::<Vec<_>>());
    assert_eq!(publications.get(), 12);

    // Each logical lane retains its invocation-local context even if the next task migrates workers.
    let initialized = AtomicUsize::new(0);
    let (mut next, mut output) = (0usize, Vec::new());
    parallel::ordered(2,
        |job: &mut usize| { *job = next; next += 1; next <= 12 },
        || { initialized.fetch_add(1, Ordering::Relaxed); 0usize },
        |context, job| { let n = *context; *context += 1; (*job, n) },
        |_, result| output.push(result));
    assert_eq!(initialized.load(Ordering::Relaxed), 2);
    assert_eq!(output, (0..12).map(|i| (i, i / 2)).collect::<Vec<_>>());

    // Force a later ordinary error to finish first; commit remains round-robin source ordered.
    let ready = AtomicBool::new(false);
    let (mut next, mut output) = (0usize, Vec::new());
    parallel::ordered(2,
        |job: &mut usize| { *job = next; next += 1; next <= 12 }, || (),
        |_, job| {
            if *job == 0 { while !ready.load(Ordering::Acquire) { thread::yield_now(); } }
            if *job == 1 { ready.store(true, Ordering::Release); Err(*job) } else { Ok(*job) }
        }, |_, result| output.push(result));
    assert_eq!(output, (0..12).map(|i| if i == 1 { Err(i) } else { Ok(i) }).collect::<Vec<_>>());

    // Init and decode panics cannot strand a lane or change the private cancellation payload.
    for during_init in [true, false] {
        let first = AtomicBool::new(true);
        let mut next = 0;
        let result = catch_unwind(AssertUnwindSafe(|| parallel::ordered(2,
            |job: &mut usize| { *job = next; next += 1; next <= 8 },
            || { if during_init && first.swap(false, Ordering::Relaxed) { std::panic::panic_any(91usize); } },
            |_, job| { if !during_init && *job == 0 { std::panic::panic_any(91usize); } *job },
            |_, _| ())));
        assert_eq!(*result.unwrap_err().downcast::<usize>().unwrap(), 91);
        let (bytes, _) = fixture(false);
        assert_eq!(decode(&bytes, Some(2), false), decode(&bytes, None, false));
    }

    // A borrowed job stays alive until scope completion on fill/emit cancellation.
    for in_fill in [true, false] {
        struct Borrowed<'a>(Option<&'a mut usize>);
        impl Default for Borrowed<'_> { fn default() -> Self { Self(None) } }
        let mut rows = [0usize; 20];
        let completed = AtomicUsize::new(0);
        let mut slots = rows.iter_mut();
        let mut filled = 0;
        let result = catch_unwind(AssertUnwindSafe(|| parallel::ordered(2,
            |job: &mut Borrowed<'_>| {
                if in_fill && filled == 1 { std::panic::panic_any(92usize); }
                job.0 = slots.next(); filled += usize::from(job.0.is_some()); job.0.is_some()
            }, || (),
            |_, job| { **job.0.as_mut().unwrap() = 7; completed.fetch_add(1, Ordering::Release); },
            |_, _| { if !in_fill { std::panic::panic_any(92usize); } })));
        assert_eq!(*result.unwrap_err().downcast::<usize>().unwrap(), 92);
        assert_eq!(rows.iter().filter(|&&v| v == 7).count(), completed.load(Ordering::Acquire));
        assert!(completed.load(Ordering::Acquire) > 0);
    }

    // Preserve the whole pipeline's existing accounting checkpoint: counters are assigned only
    // at completed traversal. Cancellation retains the prior ledger and the serial output prefix.
    struct Cancel { rows: Rows, flushes: usize }
    impl Sink for Cancel {
        fn cd_vector(&mut self, x: u16, y: u16, p: u8, t: i64, mask: u32) { self.rows.cd_vector(x, y, p, t, mask); }
        fn cd(&mut self, x: u16, y: u16, p: u8, t: i64) { self.rows.cd(x, y, p, t); }
        fn clock_epoch(&mut self, epoch: ClockEpoch, t: i64) { self.rows.clock_epoch(epoch, t); }
        fn trigger(&mut self, _: i64, _: u8, _: bool) { unreachable!(); }
        fn others(&mut self, _: i64, _: u16, _: u32) { unreachable!(); }
        fn flush(&mut self) {
            self.rows.flush(); self.flushes += 1;
            if self.flushes == 3 { std::panic::panic_any(93usize); }
        }
    }
    for raw in [false, true] {
        let (bytes, _) = fixture(raw);
        let cancelled = |workers| {
            let mut reader = Hdf5Reader::new(Cursor::new(&bytes)).unwrap()
                .with_acquisition(AcquisitionId::durable(0x48444635).unwrap()).unwrap();
            let mut sink = Cancel { rows: Rows::default(), flushes: 0 };
            let result = catch_unwind(AssertUnwindSafe(|| reader.decode_all_parallel(&mut sink, workers)));
            assert_eq!(*result.unwrap_err().downcast::<usize>().unwrap(), 93);
            (sink.rows, reader.counters, reader.ledger().to_json())
        };
        let (rows, counters, ledger) = cancelled(2);
        let (serial_rows, _, _) = cancelled(1);
        assert_eq!(rows, serial_rows, "whole-reader cancellation prefix");
        assert_eq!(counters, Hdf5Counters::default(), "parallel cancellation preserves its accounting checkpoint");
        let initial = Hdf5Reader::new(Cursor::new(&bytes)).unwrap()
            .with_acquisition(AcquisitionId::durable(0x48444635).unwrap()).unwrap();
        assert_eq!(ledger, initial.ledger().to_json(), "cancelled parallel traversal retains the prior durable ledger");
    }

    // External emit recursion can reuse this pool while another outer lane is still outstanding.
    let (bytes, _) = fixture(true);
    let (mut next, mut emitted) = (0usize, 0);
    parallel::ordered(2,
        |job: &mut usize| { *job = next; next += 1; next <= 4 }, || (), |_, job| *job,
        |_, _| { assert_eq!(decode(&bytes, Some(2), false), decode(&bytes, None, false)); emitted += 1; });
    assert_eq!(emitted, 4);

    // Both selected workers enter a real nested reader. Their inner work must stay on that caller.
    let pool = unievent_parallel::pool_for(2).unwrap();
    let entry = std::sync::Barrier::new(2);
    pool.in_place_scope(|scope| for _ in 0..2 { scope.spawn(|_| {
        entry.wait();
        assert_eq!(decode(&bytes, Some(2), false), decode(&bytes, None, false));
    }); });

    // Independent coordinators share finite tasks without the test-only identity barriers.
    thread::scope(|scope| for _ in 0..6 { scope.spawn(|| {
        assert_eq!(decode(&bytes, Some(2), true), decode(&bytes, None, true));
    }); });
}

#[test]
fn execution_contract_child() {
    if std::env::var_os("EVENT_VISION_SDK_HDF5_CONTRACT_CHILD").is_some() { execution_contract_body(); }
}

#[test]
fn today_hdf5_execution_contract() {
    use std::process::{Command, Stdio};
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "whole::tests::execution_contract_child", "--nocapture"])
        .env("EVENT_VISION_SDK_HDF5_CONTRACT_CHILD", "1")
        .stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(25);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() { break status; }
        if std::time::Instant::now() >= deadline { child.kill().unwrap(); break child.wait().unwrap(); }
        thread::sleep(std::time::Duration::from_millis(10));
    };
    let output = child.wait_with_output().unwrap();
    if !status.success() {
        for line in String::from_utf8_lossy(&output.stdout).lines().chain(String::from_utf8_lossy(&output.stderr).lines()) {
            eprintln!("child: {line}");
        }
    }
    assert!(status.success(), "HDF5_EXECUTION_CONTRACT: child failed or timed out");
}

#[cfg(target_os = "linux")]
#[path = "auto_policy_tests.rs"]
mod auto_policy;
