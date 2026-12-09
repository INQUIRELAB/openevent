//! Private real-file regression guards. Probes are enabled only for the caller that installs one.

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Barrier, Mutex};
use std::thread::{self, ThreadId};
use unievent_core::{Geometry, Sink};
use unievent_stream::{EventBatch, SoaSink};

use crate::dat::{write_dat, DatReader};
use crate::{write_raw, FormatSpec, RawReader};
use unievent_evt::{Decoder, EvtFormat, WordOrder};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Evt2Scan,
    Evt2Rowfill,
    DatRowfill,
}

impl Phase {
    fn tag(self) -> &'static str {
        match self {
            Self::Evt2Scan => "EVT2_SCAN",
            Self::Evt2Rowfill => "EVT2_ROWFILL",
            Self::DatRowfill => "DAT_ROWFILL",
        }
    }
}

pub(crate) struct Trace {
    target: Phase,
    entries: Mutex<Vec<(Phase, ThreadId)>>,
    blocks: Mutex<Vec<(Phase, ThreadId)>>,
    // Exactly two real participants are requested by each isolated traversal.
    // The second rendezvous, after claiming a group, proves both did actual work.
    gate: Option<Barrier>,
}

impl Trace {
    fn new(target: Phase) -> Arc<Self> {
        Arc::new(Self { target, entries: Mutex::new(Vec::new()), blocks: Mutex::new(Vec::new()), gate: Some(Barrier::new(2)) })
    }

    fn caller_only(target: Phase) -> Arc<Self> {
        Arc::new(Self { target, entries: Mutex::new(Vec::new()), blocks: Mutex::new(Vec::new()), gate: None })
    }

    fn ids(&self, blocks: bool) -> HashSet<ThreadId> {
        let events = if blocks { &self.blocks } else { &self.entries };
        events.lock().unwrap().iter().filter_map(|&(phase, id)| (phase == self.target).then_some(id)).collect()
    }
}

thread_local! {
    static ACTIVE: RefCell<Option<Arc<Trace>>> = const { RefCell::new(None) };
    static PHASE: Cell<Option<Phase>> = const { Cell::new(None) };
}

pub(crate) struct PhaseGuard(Option<Phase>);

pub(crate) fn phase(value: Phase) -> PhaseGuard {
    PhaseGuard(PHASE.with(|current| current.replace(Some(value))))
}

impl Drop for PhaseGuard {
    fn drop(&mut self) {
        PHASE.with(|current| current.set(self.0));
    }
}

struct InstalledTrace(Option<Arc<Trace>>);

impl InstalledTrace {
    fn new(trace: Arc<Trace>) -> Self {
        Self(ACTIVE.with(|active| active.replace(Some(trace))))
    }
}

impl Drop for InstalledTrace {
    fn drop(&mut self) {
        ACTIVE.with(|active| { active.replace(self.0.take()); });
    }
}

pub(crate) type Probe = Option<(Arc<Trace>, Phase)>;

pub(crate) fn capture() -> Probe {
    let phase = PHASE.with(Cell::get)?;
    ACTIVE.with(|active| active.borrow().as_ref().map(|trace| (Arc::clone(trace), phase)))
}

pub(crate) fn task_entry(probe: &Probe) {
    if let Some((trace, phase)) = probe {
        trace.entries.lock().unwrap().push((*phase, thread::current().id()));
        if *phase == trace.target {
            if let Some(gate) = &trace.gate { gate.wait(); }
        }
    }
}

pub(crate) fn first_block(probe: &Probe) {
    if let Some((trace, phase)) = probe {
        trace.blocks.lock().unwrap().push((*phase, thread::current().id()));
        if *phase == trace.target {
            if let Some(gate) = &trace.gate { gate.wait(); }
        }
    }
}

static NEXT_FILE: AtomicUsize = AtomicUsize::new(0);

struct Input {
    dir: PathBuf,
    path: PathBuf,
}

impl Input {
    fn new(phase: Phase) -> Self {
        let dir = std::env::temp_dir().join(format!("event_vision_sdk_raw_workers_{}_{}_{}", std::process::id(), NEXT_FILE.fetch_add(1, Relaxed), phase.tag()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join(if phase == Phase::DatRowfill { "events.dat" } else { "events.raw" });
        let events = EventBatch::from_columns(
            (0..4096).map(|i| (i % 64) as u16).collect(),
            (0..4096).map(|i| ((i / 64) % 64) as u16).collect(),
            (0..4096).map(i64::from).collect(),
            (0..4096).map(|i| (i & 1) as u8).collect(),
            Geometry::new(64, 64),
        ).unwrap();
        if phase == Phase::DatRowfill {
            write_dat(&path, &events.as_slice(), "worker identity guard").unwrap();
        } else {
            let spec = FormatSpec { format: EvtFormat::Evt2, geometry: Some(events.geometry), word_order: WordOrder::Native };
            write_raw(&path, &spec, &events.as_slice(), &[]).unwrap();
        }
        // A nonempty truncation ledger/counter must agree too, beyond the ordinary EOF declaration.
        std::fs::OpenOptions::new().append(true).open(&path).unwrap().write_all(&[0xAB; 3]).unwrap();
        Self { dir, path }
    }
}

impl Drop for Input {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).unwrap();
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Output {
    batch: EventBatch,
    ledger: String,
    counters: String,
    bytes: u64,
}

fn read(path: &Path, phase: Phase, workers: usize) -> (Output, usize) {
    if phase == Phase::DatRowfill {
        let mut reader = DatReader::open(path).unwrap().with_workers(workers).with_range_bytes(32).with_chunk_size(8);
        let (batch, ledger) = reader.read_all().unwrap();
        (Output { batch, ledger: ledger.to_json(), counters: format!("{:?}", reader.counters), bytes: reader.payload_bytes_read() }, reader.parallel_ranges())
    } else {
        let mut reader = RawReader::open(path).unwrap().with_workers(workers).with_range_bytes(16).with_chunk_size(4);
        let (batch, ledger) = reader.read_all().unwrap();
        (Output { batch, ledger: ledger.to_json(), counters: format!("{:?}", reader.decoder.counters()), bytes: reader.payload_bytes_read() }, reader.parallel_ranges())
    }
}

fn background(trace: &Trace, caller: ThreadId) -> HashSet<ThreadId> {
    let entries = trace.ids(false);
    let blocks = trace.ids(true);
    assert_eq!(entries, blocks, "RAW_PHASE_ENTRY_WITHOUT_WORK_{}", trace.target.tag());
    assert!(blocks.contains(&caller), "RAW_CALLER_MISSING_{}", trace.target.tag());
    assert_eq!(blocks.len(), 2, "RAW_PHASE_NOT_EXECUTED_{}", trace.target.tag());
    blocks.into_iter().filter(|&id| id != caller).collect()
}

fn identity_guard(phase: Phase) {
    // read_all uses SoaSink, whose spare rows and coalescing opt in to the actual whole-file path.
    let mut batch = EventBatch::new(Geometry::new(64, 64));
    assert!(SoaSink::new(&mut batch).coalesces_flushes());
    let input = Input::new(phase);
    let (serial, serial_ranges) = read(&input.path, phase, 1);
    assert_eq!(serial.batch.len(), 4096);
    assert_eq!(serial_ranges, 0);
    let caller = thread::current().id();
    let mut observations = Vec::new();
    // One warm traversal and three fresh-reader traversals, all on this same calling thread.
    for traversal in 0..4 {
        let trace = Trace::new(phase);
        let (got, ranges) = {
            let _installed = InstalledTrace::new(Arc::clone(&trace));
            read(&input.path, phase, 2)
        };
        assert_eq!(got, serial, "RAW_ROWS_LEDGER_COUNTERS_DIFFER_{}", phase.tag());
        assert!(ranges > 32, "RAW_TOO_FEW_RANGES_{}: {ranges}", phase.tag());
        let workers = background(&trace, caller);
        assert_eq!(workers.len(), 1);
        eprintln!("RAW_PHASE_EXECUTED_{} traversal={traversal} rows={} ranges={ranges} caller={caller:?} background={workers:?} rows_ledger_counters=exact counters={}", phase.tag(), got.batch.len(), got.counters);
        observations.push(workers);
    }
    let warm = &observations[0];
    let fresh: HashSet<_> = observations[1..].iter().flat_map(|ids| ids.iter().copied()).filter(|id| !warm.contains(id)).collect();
    assert!(fresh.is_empty(), "RAW_WORKERS_RECREATED_{}: warm={warm:?}, new={fresh:?}", phase.tag());
}

#[test]
fn raw_evt2_scan_workers_persist_across_opened_file_reads() {
    identity_guard(Phase::Evt2Scan);
}

#[test]
fn raw_evt2_rowfill_workers_persist_across_opened_file_reads() {
    identity_guard(Phase::Evt2Rowfill);
}

#[test]
fn raw_dat_rowfill_workers_persist_across_opened_file_reads() {
    identity_guard(Phase::DatRowfill);
}

#[test]
fn raw_explicit_one_worker_stays_on_caller() {
    for phase in [Phase::Evt2Scan, Phase::Evt2Rowfill, Phase::DatRowfill] {
        let input = Input::new(phase);
        let (serial, _) = read(&input.path, phase, 1);
        let trace = Trace::new(phase);
        let (got, ranges) = {
            let _installed = InstalledTrace::new(Arc::clone(&trace));
            read(&input.path, phase, 1)
        };
        assert_eq!(got, serial);
        assert_eq!(ranges, 0, "RAW_ONE_WORKER_PARALLEL_PATH");
        assert!(trace.entries.lock().unwrap().is_empty(), "RAW_ONE_WORKER_SPAWNED_{}", phase.tag());
        eprintln!("RAW_ONE_WORKER_CALLER_ONLY_{} rows={} ranges={ranges}", phase.tag(), got.batch.len());
    }
}

#[test]
fn raw_worker_origin_read_stays_on_current_worker() {
    let pool = unievent_parallel::pool_for(2).unwrap();
    let observed = Mutex::new(Vec::new());
    pool.in_place_scope(|scope| {
        scope.spawn(|_| {
            assert!(unievent_parallel::in_worker());
            let caller = thread::current().id();
            for phase in [Phase::Evt2Scan, Phase::Evt2Rowfill, Phase::DatRowfill] {
                let input = Input::new(phase);
                let (serial, _) = read(&input.path, phase, 1);
                let trace = Trace::caller_only(phase);
                let (got, ranges) = {
                    let _installed = InstalledTrace::new(Arc::clone(&trace));
                    read(&input.path, phase, 2)
                };
                observed.lock().unwrap().push((phase, caller, got, serial, ranges, trace.ids(false), trace.ids(true)));
            }
        });
    });
    for (phase, caller, got, serial, ranges, ids, blocks) in observed.into_inner().unwrap() {
        assert_eq!(got, serial);
        assert!(ranges > 32);
        assert_eq!(ids, HashSet::from([caller]), "RAW_WORKER_ORIGIN_STARTED_BACKGROUND");
        assert_eq!(blocks, HashSet::from([caller]));
        eprintln!("RAW_WORKER_ORIGIN_CALLER_ONLY_{} caller={caller:?} ids={ids:?}", phase.tag());
    }
}
