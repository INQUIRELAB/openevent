//! Linux affinity children exercise the public automatic reader, never an internal policy mock.
use super::*;
use std::process::{Command, Stdio};

const AUTO_EVENTS: u64 = 64 * 65535;

fn extent(bytes: &mut [u8], len: u64) {
    let header = h5::File::open(Cursor::new(&bytes)).unwrap().resolve("CD/events").unwrap();
    let ds = message_offset(bytes, header, h5::MSG_DATASPACE);
    bytes[ds + 8..ds + 16].copy_from_slice(&len.to_le_bytes());
    if bytes[ds + 2] & 1 != 0 { bytes[ds + 16..ds + 24].copy_from_slice(&len.to_le_bytes()); }
}

fn automatic_case(label: &str, bytes: &[u8], truth: &[Row], parallel: bool, warmed: Option<&HashSet<ThreadId>>) -> HashSet<ThreadId> {
    let open = || Hdf5Reader::new(Cursor::new(bytes)).unwrap()
        .with_acquisition(AcquisitionId::durable(0x48444635).unwrap()).unwrap();
    let mut reference = open();
    let mut expected = EventBatch::new(reference.geometry());
    reference.decode_all(&mut SoaSink::new(&mut expected)).unwrap();
    let count = bytes.len();
    assert_eq!(expected.len(), truth.len());
    assert!(truth.iter().enumerate().all(|(i, &(x,y,p,t))|
        (expected.x()[i], expected.y()[i], expected.p()[i], expected.t()[i]) == (x,y,p,t)), "source row truth: {label}");
    let mut reader = open();
    let chunks = reader.dataset.chunks.len();
    let trace = Trace::new(if parallel { 4 } else { 1 });
    let (got, ledger) = test_trace::with_trace(Arc::clone(&trace), || reader.read_all().unwrap());
    assert_eq!(got.x(), expected.x(), "x: {label}");
    assert_eq!(got.y(), expected.y(), "y: {label}");
    assert_eq!(got.p(), expected.p(), "p: {label}");
    assert_eq!(got.t(), expected.t(), "t: {label}");
    assert_eq!(reader.counters, reference.counters, "all counters: {label}");
    assert_eq!(ledger.to_json(), reference.ledger().to_json(), "full durable ledger: {label}");
    let observed = trace.snapshot();
    let ids: HashSet<_> = observed.tasks.iter().map(|(_, id)| *id).collect();
    eprintln!("HDF5_AUTO_REAL case={label} bytes={count} rows={} chunks={chunks} contexts={} tasks={} ids={ids:?} exact_fields_counters_ledger=true", got.len(), observed.contexts.len(), observed.tasks.len());
    if parallel {
        assert_eq!(observed.tasks.len(), chunks, "HDF5_AUTO_PARALLEL_REQUIRED: {label}");
        assert!(observed.tasks.iter().all(|(phase, _)| *phase == "ECF"));
        assert_eq!(observed.contexts.len(), 4, "all configured workers enter the real pipeline");
        assert_eq!(ids.len(), 4);
        assert!(!ids.contains(&thread::current().id()));
        if let Some(warmed) = warmed {
            assert!(observed.first_seen.is_empty() && &ids == warmed, "HDF5_AUTO_WORKERS_RECREATED: {label}");
        }
    } else {
        assert!(observed.first_seen.is_empty() && observed.contexts.is_empty() && observed.tasks.is_empty(),
            "HDF5_AUTO_CALLER_ONLY: {label}; actual contexts={} tasks={} ids={ids:?}", observed.contexts.len(), observed.tasks.len());
    }
    ids
}

fn policy_body(workers: usize) {
    let _isolated = IDENTITY_GUARD.lock().unwrap_or_else(|p| p.into_inner());
    assert_eq!(parallel::workers(4), workers, "real affinity must select the requested available worker count");
    let (bytes, truth) = fixture_shape(|_| false, 64, 65535);
    if workers != 4 {
        automatic_case(&format!("ECF-large-{workers}-available"), &bytes, &truth, false, None);
        return;
    }
    let warmed = automatic_case("ECF-64x65535-at-cutoff-warm", &bytes, &truth, true, None);
    automatic_case("ECF-64x65535-at-cutoff-repeat", &bytes, &truth, true, Some(&warmed));
    // A padded edge chunk is valid; only the declared prefix is delivered.
    let mut below = bytes.clone();
    extent(&mut below, AUTO_EVENTS - 1);
    automatic_case("one-event-below-cutoff", &below, &truth[..truth.len() - 1], false, None);
    drop(below);
    drop(bytes);
    drop(truth);
    let (bytes, truth) = fixture_shape(|_| false, 128, 32768);
    automatic_case("ECF-128x32768-nominal-boundary", &bytes, &truth, true, Some(&warmed));
    drop(bytes);
    drop(truth);
    // Sparse, valid chunked datasets separate the two metadata cutoffs from total extent.
    let (mut bytes, truth) = fixture_shape(|_| false, 63, 65535);
    extent(&mut bytes, AUTO_EVENTS);
    automatic_case("63-stored-chunks-with-large-extent", &bytes, &truth, false, None);
    drop(bytes);
    drop(truth);
    let (mut bytes, truth) = fixture_shape(|_| false, 128, 32767);
    extent(&mut bytes, AUTO_EVENTS);
    automatic_case("nominal-32767-with-large-extent", &bytes, &truth, false, None);
    drop(bytes);
    drop(truth);
    let (bytes, truth) = fixture_shape(|_| true, 64, 65535);
    automatic_case("all-raw-masks-at-large-extent", &bytes, &truth, false, None);
    drop(bytes);
    drop(truth);
    let (bytes, truth) = fixture_shape(|i| i == 31, 64, 65535);
    automatic_case("one-raw-mask-among-ECF", &bytes, &truth, false, None);
}

#[test]
fn today_hdf5_auto_policy_at_four_workers() {
    let policy = |bytes: &[u8], workers: usize| crate::auto_parallel(workers, &Hdf5Reader::new(Cursor::new(bytes)).unwrap().dataset);
    let (bytes, _) = fixture_shape(|_| false, 64, 65535);
    assert!(policy(&bytes, 4), "HDF5_AUTO_POLICY_FOUR_WORKERS_AT_CUTOFF");
    assert!(!policy(&bytes, 3) && !policy(&bytes, 2) && !policy(&bytes, 1), "HDF5_AUTO_POLICY_FEWER_WORKERS_STAY_SERIAL");
    let mut below = bytes.clone();
    extent(&mut below, AUTO_EVENTS - 1);
    assert!(!policy(&below, 4), "HDF5_AUTO_POLICY_ONE_EVENT_BELOW_CUTOFF");
    drop((bytes, below));
    let (bytes, _) = fixture_shape(|_| false, 128, 32768);
    assert!(policy(&bytes, 4), "HDF5_AUTO_POLICY_NOMINAL_BOUNDARY");
    let (mut bytes, _) = fixture_shape(|_| false, 63, 65535);
    extent(&mut bytes, AUTO_EVENTS);
    assert!(!policy(&bytes, 4), "HDF5_AUTO_POLICY_63_CHUNKS_STAY_SERIAL");
    let (mut bytes, _) = fixture_shape(|_| false, 128, 32767);
    extent(&mut bytes, AUTO_EVENTS);
    assert!(!policy(&bytes, 4), "HDF5_AUTO_POLICY_SMALL_NOMINAL_CHUNKS_STAY_SERIAL");
    let (bytes, _) = fixture_shape(|_| true, 64, 65535);
    assert!(!policy(&bytes, 4), "HDF5_AUTO_POLICY_ALL_RAW_MASKS_STAY_SERIAL");
    let (bytes, _) = fixture_shape(|i| i == 31, 64, 65535);
    assert!(!policy(&bytes, 4), "HDF5_AUTO_POLICY_ONE_RAW_MASK_STAYS_SERIAL");
}

#[test]
fn measured_auto_child() {
    if let Ok(workers) = std::env::var("EVENT_VISION_SDK_HDF5_AUTO_CHILD") { policy_body(workers.parse().unwrap()); }
}

#[test]
fn today_hdf5_measured_auto_policy() {
    // Serialize whole barrier-bearing invocations in the package, even at default test parallelism.
    let _isolated = IDENTITY_GUARD.lock().unwrap_or_else(|p| p.into_inner());
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let allowed = status.lines().find_map(|s| s.strip_prefix("Cpus_allowed_list:\t")).unwrap();
    let cpus: Vec<usize> = allowed.split(',').flat_map(|part| {
        let (start,end) = part.split_once('-').map_or((part, part), |pair| pair);
        start.parse::<usize>().unwrap()..=end.parse::<usize>().unwrap()
    }).collect();
    assert!(!cpus.is_empty(), "measured auto-policy guard requires one admitted CPU");
    for workers in [4, 2, 3, 1] {
        if workers > cpus.len() {
            eprintln!("HDF5_AUTO_UNSUPPORTED workers={workers} admitted={}", cpus.len());
            continue;
        }
        let mask = cpus[..workers].iter().map(usize::to_string).collect::<Vec<_>>().join(",");
        let mut child = Command::new("taskset")
            .args(["-c", &mask]).arg(std::env::current_exe().unwrap())
            .args(["--exact", "whole::tests::auto_policy::measured_auto_child", "--nocapture"])
            .env("EVENT_VISION_SDK_HDF5_AUTO_CHILD", workers.to_string())
            .stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(240);
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() { break status; }
            if std::time::Instant::now() >= deadline { child.kill().unwrap(); break child.wait().unwrap(); }
            thread::sleep(std::time::Duration::from_millis(20));
        };
        let output = child.wait_with_output().unwrap();
        for line in String::from_utf8_lossy(&output.stdout).lines().chain(String::from_utf8_lossy(&output.stderr).lines()) { eprintln!("auto-{workers}: {line}"); }
        assert!(status.success(), "HDF5_MEASURED_AUTO_POLICY: child failed or timed out; available={workers}");
    }
}
