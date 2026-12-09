//! Public sparse-path worker identity guards. Observations are local to the
//! calling test thread and explicitly carried into the real task closures.

use super::*;
use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::{Arc, Barrier, Mutex};
use std::thread::{self, ThreadId};
use unievent_core::Geometry;
use unievent_stream::EventBatch;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Phase {
    Extent,
    Bands,
    Merge,
}

impl Phase {
    fn failure(self) -> &'static str {
        match self {
            Self::Extent => "REPR_WORKERS_RECREATED_EXTENT",
            Self::Bands => "REPR_WORKERS_RECREATED_BANDS",
            Self::Merge => "REPR_WORKERS_RECREATED_MERGE",
        }
    }
}

#[derive(Clone, Debug)]
struct Entry {
    phase: Phase,
    id: ThreadId,
    task: usize,
    units: usize,
}

pub(super) struct Trace {
    phase: Option<Phase>,
    barrier: Option<Barrier>,
    entries: Mutex<Vec<Entry>>,
}

impl Trace {
    fn new(phase: Option<Phase>, participants: Option<usize>) -> Arc<Self> {
        Arc::new(Self { phase, barrier: participants.map(Barrier::new), entries: Mutex::new(Vec::new()) })
    }

    fn entries(&self) -> Vec<Entry> {
        self.entries.lock().unwrap().clone()
    }
}

thread_local! {
    static ACTIVE_TRACE: RefCell<Option<Arc<Trace>>> = const { RefCell::new(None) };
}

struct ActiveTrace(Option<Arc<Trace>>);

impl ActiveTrace {
    fn install(trace: Arc<Trace>) -> Self {
        Self(ACTIVE_TRACE.with(|active| active.replace(Some(trace))))
    }
}

impl Drop for ActiveTrace {
    fn drop(&mut self) {
        ACTIVE_TRACE.with(|active| {
            active.replace(self.0.take());
        });
    }
}

pub(super) fn current() -> Option<Arc<Trace>> {
    ACTIVE_TRACE.with(|active| active.borrow().clone())
}

pub(super) fn enter(trace: &Option<Arc<Trace>>, phase: Phase, task: usize, units: usize) {
    let Some(trace) = trace else { return };
    if trace.phase.is_some_and(|selected| selected != phase) {
        return;
    }
    trace.entries.lock().unwrap().push(Entry { phase, id: thread::current().id(), task, units });
    // Only the selected test invocation can carry this barrier. Requiring all
    // three tasks to enter prevents a reusable scheduler from using one worker
    // repeatedly and leaving the other configured workers unobserved.
    if let Some(barrier) = &trace.barrier {
        barrier.wait();
    }
}

fn fixture() -> (EventBatch, VoxelCfg) {
    let geometry = Geometry::new(37, 18);
    let mut events = EventBatch::new(geometry);
    let mut random = 0x9e37_79b9_7f4a_7c15u64;
    for i in 0..24_576usize {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        let mut x = ((i * 13 + i / 18) % 37) as u16;
        let mut y = (i % 18) as u16;
        if i % 53 == 0 {
            x = geometry.width;
        }
        if i % 71 == 0 {
            y = geometry.height;
        }
        // Unsorted timestamps, both time-window exclusions and geometry
        // exclusions, noncanonical polarity bytes, and populated row bands.
        events.push(x, y, (random % 4) as u8, (random % 3001) as i64 - 1500);
    }
    assert!(events.t().windows(2).any(|pair| pair[0] > pair[1]));
    let cfg = VoxelCfg {
        bins: 7,
        interp: Interp::Bilinear,
        polarity: Polarity::Split,
        normalize: Normalize::None,
        window: TimeWindow::Range { t0: -1000, t1: 1001 },
    };
    (events, cfg)
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn public_call(events: &EventBatch, cfg: &VoxelCfg, threads: usize, trace: Arc<Trace>) {
    // Use the real dense public builder as in tests/sparse.rs. None normalization
    // makes its nonzero cells exactly the stored sparse index/value reference.
    let (dense, expected_report) = represent(&events.as_slice(), &Repr::Voxel(*cfg)).unwrap();
    assert!(expected_report.used > 0);
    assert!(expected_report.out_of_geometry > 0);
    assert!(expected_report.outside_window > 0);
    let active = ActiveTrace::install(trace);
    let (sparse, report) = represent_voxel_sparse(&events.as_slice(), cfg, threads).unwrap();
    drop(active);
    let expected_indices: Vec<u32> = dense.data.iter().enumerate().filter_map(|(i, &v)| (v != 0.0).then_some(i as u32)).collect();
    let expected_values: Vec<f32> = dense.data.iter().copied().filter(|&v| v != 0.0).collect();
    assert_eq!(report, expected_report, "public sparse report must match dense");
    assert_eq!(sparse.shape, dense.shape);
    assert_eq!(sparse.indices, expected_indices, "complete C-order sparse indices");
    assert_eq!(bits(&sparse.values), bits(&expected_values), "complete sparse value bits");
    assert_eq!(bits(&sparse.to_dense().data), bits(&dense.data), "complete dense cell bits");
    eprintln!("REPR_OUTPUT_EXACT threads={threads} events={} nnz={} report={report:?}", events.len(), sparse.nnz());
}

fn participating_ids(trace: &Trace, phase: Phase) -> HashSet<ThreadId> {
    let entries = trace.entries();
    assert_eq!(entries.len(), 3, "fixture must enter three {phase:?} tasks: {entries:?}");
    assert!(entries.iter().all(|entry| entry.phase == phase && entry.units > 0), "every observed task must have real work: {entries:?}");
    let tasks: HashSet<usize> = entries.iter().map(|entry| entry.task).collect();
    assert_eq!(tasks.len(), 3, "three distinct task entries: {entries:?}");
    let ids: HashSet<ThreadId> = entries.iter().map(|entry| entry.id).collect();
    assert_eq!(ids.len(), 3, "test entry barrier must force all configured workers to participate: {entries:?}");
    ids
}

static WORKER_GUARDS: Mutex<()> = Mutex::new(());

fn assert_reused(phase: Phase) {
    // These test-only barriers share the process pool and must not interleave.
    let _isolated = WORKER_GUARDS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let (events, cfg) = fixture();
    let warm_trace = Trace::new(Some(phase), Some(3));
    public_call(&events, &cfg, 3, Arc::clone(&warm_trace));
    let warm = participating_ids(&warm_trace, phase);
    eprintln!("REPR_WARMED phase={phase:?} ids={warm:?} entries={:?}", warm_trace.entries());
    for repeat in 0..2 {
        let trace = Trace::new(Some(phase), Some(3));
        public_call(&events, &cfg, 3, Arc::clone(&trace));
        let actual = participating_ids(&trace, phase);
        eprintln!("REPR_REPEATED phase={phase:?} repeat={repeat} ids={actual:?} entries={:?}", trace.entries());
        assert!(actual.is_subset(&warm), "{}: repeated public call reached {phase:?} with new worker IDs; warmed={warm:?}, actual={actual:?}", phase.failure());
    }
}

#[test]
fn sparse_extent_workers_are_reused_public() {
    assert_reused(Phase::Extent);
}

#[test]
fn sparse_band_workers_are_reused_public() {
    assert_reused(Phase::Bands);
}

#[test]
fn sparse_merge_workers_are_reused_public() {
    assert_reused(Phase::Merge);
}

#[test]
fn sparse_single_worker_stays_on_caller_public() {
    let (events, cfg) = fixture();
    let caller = thread::current().id();
    let trace = Trace::new(None, None);
    public_call(&events, &cfg, 1, Arc::clone(&trace));
    let entries = trace.entries();
    assert_eq!(entries.iter().filter(|entry| entry.phase == Phase::Extent).count(), 1);
    assert_eq!(entries.iter().filter(|entry| entry.phase == Phase::Bands).count(), 1);
    // A single band returns its result directly, so there is no merge task.
    assert!(!entries.iter().any(|entry| entry.phase == Phase::Merge));
    eprintln!("REPR_SINGLE_WORKER_ENTRIES caller={caller:?} entries={entries:?}");
    assert!(entries.iter().all(|entry| entry.id == caller), "REPR_SINGLE_WORKER_MUST_NOT_SPAWN: public threads=1 call executed tasks off caller {caller:?}: {entries:?}");
}


#[test]
fn sparse_worker_origin_stays_on_caller_public() {
    let (events, cfg) = fixture();
    let pool = unievent_parallel::pool_for(2).unwrap();
    let entry = Barrier::new(2);
    let observed = Mutex::new(Vec::new());
    pool.in_place_scope(|scope| {
        for _ in 0..2 {
            let (events, entry, observed) = (&events, &entry, &observed);
            scope.spawn(move |_| {
                entry.wait();
                let caller = thread::current().id();
                let trace = Trace::new(None, None);
                public_call(events, &cfg, 3, Arc::clone(&trace));
                observed.lock().unwrap().push((caller, trace.entries()));
            });
        }
    });
    let observed = observed.into_inner().unwrap();
    assert_eq!(observed.len(), 2);
    for (caller, entries) in observed {
        for phase in [Phase::Extent, Phase::Bands, Phase::Merge] {
            assert_eq!(entries.iter().filter(|entry| entry.phase == phase).count(), 3);
        }
        assert!(entries.iter().all(|entry| entry.id == caller), "REPR_WORKER_ORIGIN_MUST_STAY_SERIAL: caller={caller:?}, entries={entries:?}");
    }
}
