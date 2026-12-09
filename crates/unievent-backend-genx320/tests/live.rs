//! The B5 checks that need the GenX320 itself (Linux, the genx driver loaded, `/dev/video0`, `/dev/i2c-10` and the
//! `vidbuf_cached` dma-heap usable by the caller). Every test is ignored: run one at a time,
//! `timeout 1800 cargo test --release -p unievent-backend-genx320 --test live -- --ignored --test-threads=1 --nocapture <name>`.
//! The caller supplies the hang guard; certification observations are frozen for the semantic checks.
#![cfg(target_os = "linux")]

use std::io;
use std::sync::{mpsc, Arc, Mutex};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use unievent_backend::harness::{Counted, Delivered, Plan, Stimulus};
use unievent_backend::{Backend, Meter, Poll, Tap};
use unievent_backend_genx320::fake::{KeptTruth, Recording};
use unievent_backend_genx320::v4l2::{I2c, V4l2Device, I2C_BUS};
use unievent_backend_genx320::device::Ops;
use unievent_backend_genx320::{heap_path, tx, Device, Genx320, Options};
use unievent_capture::FrameMeta;
use unievent_contract::{ConfigOutcome, Record};
use unievent_session::{Builder, Config, Item, Lane, Policy, Reason, Tail};

#[path = "support/drain_fixture.rs"]
mod drain_fixture;

fn drain_geometry(device: &V4l2Device) -> drain_fixture::Geometry {
    let stream = device.stream().expect("live drain geometry needs an open stream");
    drain_fixture::Geometry { buffers: stream.buffer_count(), capacity: stream.buffer_capacity() }
}

fn open() -> V4l2Device {
    let i2c = I2c::open(I2C_BUS).expect("the sensor's registers");
    V4l2Device::open("/dev/video0", 32, &heap_path("vidbuf_cached"), Some(i2c)).expect("the V4L2 stream")
}

/// A device layer whose writes to one register succeed and change nothing: a planted partial apply.
struct Ignoring<D>(D, u16);

impl<D: Device> Stimulus for Ignoring<D> {
    type Meta = FrameMeta;
    fn advance(&mut self, deadline: Instant) -> io::Result<Delivered> {
        self.0.advance(deadline)
    }
    fn held(&self) -> Option<(&[u8], FrameMeta)> {
        self.0.held()
    }
}

impl<D: Device> Ops for Ignoring<D> {
    fn restart(&mut self) -> io::Result<()> {
        self.0.restart()
    }
    fn halt(&mut self) {
        self.0.halt()
    }
    fn now_us(&mut self) -> i64 {
        self.0.now_us()
    }
    fn read(&mut self, reg: u16) -> io::Result<u32> {
        self.0.read(reg)
    }
    fn write(&mut self, reg: u16, value: u32) -> io::Result<()> {
        if reg == self.1 { Ok(()) } else { self.0.write(reg, value) }
    }
    fn guarantees(&mut self) -> unievent_capture::SourceGuarantees {
        self.0.guarantees()
    }
}

#[test]
#[ignore = "needs the GenX320"]
fn live_harness() {
    // The fixture checks FIFO completion stamps on the V4L2 CLOCK_MONOTONIC microsecond clock;
    // its finite bound includes the receiver queue, packet splitting and clock/counter records.
    let worker = certify_selected("live_harness");
    let geometry = if worker {
        let value = std::env::var("EVENT_VISION_SDK_LIVE_DRAIN_GEOMETRY").expect("parent's checked live geometry");
        let values: Vec<usize> = value.split(',').map(|v| v.parse().expect("live geometry integer")).collect();
        assert_eq!(values.len(), 2);
        drain_fixture::Geometry { buffers: values[0], capacity: values[1] }
    } else {
        drain_geometry(&open())
    };
    let options = Options::default();
    let plan = Plan { stop_after: 60, settle: geometry.settle(options), budget: Duration::from_secs(1800), ..Plan::default() };
    let kept = Arc::new(Mutex::new(Vec::new()));
    let truth = KeptTruth(kept.clone());
    if worker {
        let now = Instant::now();
        unievent_backend::harness::certify_worker_with_clock(Arc::new(move || now), move |c, _| c.check(|tap: Tap| {
            let device = drain_fixture::Guarded::new(open(), geometry, drain_geometry);
            Genx320::new(Counted::new(Recording::new(device, kept.clone()), tap), options).unwrap()
        }, &truth));
    }
    let r = certify_case(plan, "live_harness", geometry);
    assert!(r.is_ok(), "{r:?}");
}

#[test]
#[ignore = "needs the GenX320"]
fn live_partial_apply() {
    // The real device and the offline Pending regression share this exact polling/configuration loop.
    let b = Genx320::new(Ignoring(open(), 0xD010), Options::default()).unwrap();
    let got = partial_apply_outcome(b);
    assert_eq!(got, Some(ConfigOutcome::PartiallyApplied));
}

fn partial_apply_outcome(mut b: impl Backend<'static>) -> Option<ConfigOutcome> {
    let (control, mut raw, mut got) = (b.control(), 0, None);
    loop {
        match b.poll(Instant::now() + Duration::from_secs(1)) {
            Ok(Poll::Packet(p)) => match p.record {
                Record::RawPacket(_) => raw += 1,
                Record::Config(c) => got = Some(c.outcome),
                _ => {}
            },
            Ok(Poll::Pending) => continue,
            Ok(Poll::Ended) | Err(_) => break,
        }
        if raw == 50 {
            control.configure(tx::STC, b"stc_cut_trail").unwrap();
            raw += 1;
        }
        if got.is_some() {
            b.stop();
        }
    }
    got
}

#[test]
fn partial_apply_waits_through_pending() {
    use unievent_backend_genx320::fake::{cut, FakeDevice, FakeFaults};
    // The first poll delegates to Genx320; the next reports a legitimate empty poll before frame/config progress.
    struct PendingOnce<B> { inner: B, polls: usize, seen: Arc<AtomicBool> }
    impl<B: Backend<'static>> Backend<'static> for PendingOnce<B> {
        fn contract(&self) -> unievent_contract::BackendContract<'static> { self.inner.contract() }
        fn control(&self) -> Arc<dyn unievent_backend::Control> { self.inner.control() }
        fn stop(&mut self) { self.inner.stop(); }
        fn restart(&mut self) -> io::Result<()> { self.inner.restart() }
        fn finished(&self) -> bool { self.inner.finished() }
        fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
            self.polls += 1;
            if self.polls == 2 { self.seen.store(true, Ordering::Release); return Ok(Poll::Pending); }
            self.inner.poll(deadline)
        }
    }
    let file = include_bytes!("../fixtures/hand_wave2_slice.raw");
    let mut bytes: &[u8] = file;
    let header = unievent_raw::RawHeader::read(&mut bytes).unwrap();
    let frames = cut(&file[header.header_bytes as usize..], 5, 128, |_| 4000).into();
    let now = Instant::now();
    let b = Genx320::new(Ignoring(FakeDevice::new(frames, FakeFaults::default()), 0xD010), Options::default()).unwrap()
        .with_clock(Arc::new(move || now));
    let seen = Arc::new(AtomicBool::new(false));
    let got = partial_apply_outcome(PendingOnce { inner: b, polls: 0, seen: seen.clone() });
    assert!(seen.load(Ordering::Acquire) && got == Some(ConfigOutcome::PartiallyApplied),
        "PARTIAL_APPLY_MUST_SURVIVE_PENDING: pending {}, outcome {got:?}", seen.load(Ordering::Acquire));
}

#[test]
#[ignore = "needs the GenX320 and a person to pull its cable"]
fn live_cable_pull() {
    // Pull the camera's ribbon cable once the test prints "established". The pull is stamped apart
    // from the stream: a second handle on the sensor's I2C bus, which runs through the same cable, reads a register
    // every 5 ms, and its first failed read is the pull. At least 200 actual data packets must precede the pull;
    // the announcement also samples two seconds of the stream. Pull and terminal observations finish the test,
    // while the caller owns its hang guard. Report the observed latency beside the semantic tail check.
    let b = Genx320::new(open(), Options::default()).unwrap();
    let mut builder = Builder::new(Config::default()).unwrap();
    let now = Instant::now();
    builder.clock(Arc::new(move || now));
    let lane = builder.subscribe("pull", Lane { credits: 256, control: 8, policy: Policy::Required { fail: false } }).unwrap();
    let s = builder.start(b);
    let probe = I2c::open(I2C_BUS).expect("a second handle on the sensor's registers");
    let (pull_tx, pull_rx) = mpsc::channel();
    let probe_done = Arc::new(AtomicBool::new(false));
    let stopped = probe_done.clone();
    let prober = std::thread::spawn(move || {
        while !stopped.load(Ordering::Acquire) {
            if probe.read(0xD000).is_err() {
                let _ = pull_tx.send(Instant::now());
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    });
    let (mut data, mut first, mut said) = (0u64, None::<Instant>, false);
    let (mut pulled, mut uncertain_at, mut ended) = (None::<(Instant, u64, Option<Instant>)>, None::<Instant>, None::<Reason>);
    while pulled.is_none() || uncertain_at.is_none() || ended.is_none() {
        match lane.recv(Duration::from_millis(5)) {
            Ok(Item::Packet(d)) if !d.control => {
                data += 1;
                first.get_or_insert_with(Instant::now);
            }
            Ok(Item::Ended(r)) => ended = Some(r),
            Ok(_) | Err(unievent_session::RecvError::Timeout) => {}
            Err(_) => std::thread::sleep(Duration::from_millis(1)),
        }
        if !said && data >= 200 && first.is_some_and(|f| f.elapsed() >= Duration::from_secs(2)) {
            eprintln!("established: pull the cable now");
            said = true;
        }
        if pulled.is_none() {
            pulled = pull_rx.try_recv().ok().map(|t| (t, data, first));
        }
        if matches!(s.health().tail, Tail::Uncertain { .. }) {
            uncertain_at.get_or_insert_with(Instant::now);
        }
    }
    probe_done.store(true, Ordering::Release);
    let _ = prober.join();
    let tail = s.finish(Duration::from_secs(5)).map(|h| h.tail).map_err(|s| s.0.tail);
    let established = pulled.is_some_and(|(_, n, _)| n >= 200);
    let took = pulled.zip(uncertain_at).map(|((t, _, _), u)| u.saturating_duration_since(t));
    assert!(
        established && ended == Some(Reason::SourceEnded) && matches!(tail, Ok(Tail::Uncertain { .. })),
        "pulled {:?} after {data} data packets, health uncertain {took:?} after the pull, ended {ended:?}, tail {tail:?}",
        pulled.map(|(t, n, f)| (n, f.map(|f| t.saturating_duration_since(f))))
    );
}

#[test]
#[ignore = "needs the GenX320 with its lens covered"]
fn live_quiet_cadence() {
    // Regression: 30 s of a quiet scene (lens covered, nothing moving). The longest wait between frames must stay
    // reported beside Options::silence. The offline injected-time test checks the silence timeout boundary.
    let mut d = open();
    let (start, mut last, mut worst, mut frames) = (Instant::now(), None::<Instant>, Duration::ZERO, 0u64);
    while !sampling_window_complete(frames, start.elapsed(), Duration::from_secs(30)) {
        match d.advance(Instant::now() + Duration::from_secs(2)).expect("the stream") {
            Delivered::Unit => {
                let now = Instant::now();
                worst = worst.max(last.map_or(Duration::ZERO, |l| now - l));
                (last, frames) = (Some(now), frames + 1);
            }
            Delivered::Pending => worst = worst.max(last.map_or(start.elapsed(), |l| l.elapsed())),
            Delivered::Finished => break,
        }
    }
    let silence = Options::default().silence;
    eprintln!("quiet scene: {frames} frames in 30 s, longest wait {worst:?}, silence bound {silence:?}");
    assert!(frames > 0, "{frames} frames, longest wait {worst:?}, silence {silence:?}");
}

#[test]
#[ignore = "needs the GenX320"]
fn live_stimulus_count() {
    // Ten seconds of streaming: the harness adapter's count equals every byte the V4L2 buffers handed across, and the
    // backend published exactly their sensor words. The recording keeps each frame's own bytes, not its buffer.
    let meter = Meter::default();
    let kept = Arc::new(Mutex::new(Vec::new()));
    let mut b = Genx320::new(Counted::new(Recording::new(open(), kept.clone()), meter.tap()), Options::default()).unwrap();
    let (start, mut published) = (Instant::now(), 0u64);
    loop {
        match b.poll(Instant::now() + Duration::from_secs(1)) {
            Ok(Poll::Packet(p)) => {
                if let Record::RawPacket(r) = p.record {
                    published += r.len() as u64;
                }
            }
            Ok(Poll::Pending) => {}
            Ok(Poll::Ended) => break,
            Err(e) => panic!("live stimulus failed: {e}"),
        }
        if sampling_window_complete(kept.lock().unwrap().len() as u64, start.elapsed(), Duration::from_secs(10)) {
            b.stop();
        }
    }
    let frames = kept.lock().unwrap().len();
    let (truth, handed) = KeptTruth(kept).frames(None).unwrap();
    let words = truth.bytes.len() as u64;
    eprintln!("{frames} frames, {handed} bytes handed across, {words} bytes of sensor words, {published} published");
    assert!(meter.units() == handed && published == words && frames > 0, "counted {} of {handed}, published {published} of {words}", meter.units());
}

/// A real sample window may stop only after an actual frame arrived; scheduling cannot consume the first sample.
fn sampling_window_complete(frames: u64, elapsed: Duration, window: Duration) -> bool {
    frames > 0 && elapsed >= window
}

#[test]
fn sampling_window_waits_for_actual_frame() {
    let window = Duration::from_secs(10);
    assert!(
        !sampling_window_complete(0, Duration::from_secs(3600), window)
            && !sampling_window_complete(1, window - Duration::from_nanos(1), window)
            && sampling_window_complete(1, window, window),
        "SAMPLE_WINDOW_REQUIRES_ACTUAL_FRAME_AND_PERIOD"
    );
}

const CERTIFY_DISPATCH: &str = "__certify_dispatch";
fn certify_selected(worker: &str) -> bool {
    let args: Vec<_> = std::env::args().collect();
    args.iter().any(|a| a == worker) && args.windows(2).any(|a| a[0] == "--skip" && a[1] == CERTIFY_DISPATCH)
}
fn certify_case(plan: unievent_backend::harness::Plan, worker: &str, geometry: drain_fixture::Geometry) -> Result<unievent_backend::harness::Report, String> {
    let mut command = std::process::Command::new(std::env::current_exe().map_err(|e| e.to_string())?);
    command.args(["--exact", worker, "--nocapture", "--include-ignored", "--skip", CERTIFY_DISPATCH]);
    command.env("EVENT_VISION_SDK_LIVE_DRAIN_GEOMETRY", format!("{},{}", geometry.buffers, geometry.capacity));
    let now = Instant::now();
    unievent_backend::harness::certify_process(plan, unievent_backend::harness::ProcessJob::new(command, Vec::new()).with_clock(Arc::new(move || now))).map_err(|e| e.to_string())
}

#[test]
fn live_drain_budget_covers_queued_split_frames() {
    use drain_fixture::{Geometry, Guarded};
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults, Recorded};
    use unievent_capture::FrameMeta;
    use unievent_contract::{Admission, Verdict};
    const GEOMETRY: Geometry = Geometry { buffers: 32, capacity: 4096 };
    let data = [vec![0x8000_0001_0000_0000u64; 511], vec![0xE7C0_0019_0000_0000u64]].concat().into_iter().flat_map(u64::to_le_bytes).collect::<Vec<_>>();
    let frames: Arc<[Recorded]> = (0..40).map(|i| (data.clone(), FrameMeta { sequence: i, timestamp_us: i as i64*4000, bytesused: 4096, error: false })).collect();
    let device = Guarded::new(FakeDevice::new(frames, FakeFaults::default()), GEOMETRY, |_| GEOMETRY).with_clock_ahead(31*4000);
    let options = Options { max_packet: 256, ..Options::default() };
    let now = Instant::now();
    let mut backend = Genx320::new(device, options).unwrap().with_clock(Arc::new(move || now));
    let declaration = backend.contract();
    let mut admission = Admission::new(&declaration);
    let (mut raw, mut after, mut bytes, mut ended) = (0, 0, Vec::new(), false);
    loop {
        match backend.poll(Instant::now() + Duration::from_secs(1)).unwrap() {
            Poll::Packet(packet) => {
                packet.validate().unwrap();
                assert_eq!(admission.admit(&packet), Verdict::Admitted { lost: None, bytes: None });
                if raw > 0 && !matches!(packet.record, Record::End { .. }) { after += 1; }
                if let Record::RawPacket(payload) = packet.record { bytes.extend_from_slice(payload); raw += 1; }
                if matches!(packet.record, Record::End { .. }) { ended = true; }
            }
            Poll::Ended => break,
            Poll::Pending => continue,
        }
        if raw == 1 { backend.stop(); }
    }
    assert!(ended && raw > 32, "the offline fixture must exercise splitting beyond the old32-record allowance");
    assert!(after <= GEOMETRY.settle(options), "{after} records exceed the source-derived live drain bound {}", GEOMETRY.settle(options));
    let expected: Vec<u8> = (0..33).flat_map(|_| data[..4088].iter().copied()).collect();
    assert_eq!(bytes, expected, "held frame plus31 queued frames and the first later frame publish their exact bytes");
    for _ in 0..3 { assert!(matches!(backend.poll(Instant::now()).unwrap(), Poll::Ended)); }
}

#[test]
fn live_drain_fixture_rejects_equal_timestamps_and_resets_on_restart() {
    use drain_fixture::{Geometry, Guarded};
    use unievent_backend_genx320::{device::Ops, fake::{FakeDevice, FakeFaults, Recorded}};
    use unievent_capture::FrameMeta;
    let frames: Arc<[Recorded]> = (0..2).map(|i| (vec![0; 16], FrameMeta { sequence: i, timestamp_us: 1, bytesused: 16, error: false })).collect();
    const G: Geometry = Geometry { buffers: 32, capacity: 16 };
    let mut device = Guarded::new(FakeDevice::new(frames, FakeFaults::default()), G, |_| G);
    assert_eq!(device.advance(Instant::now()).unwrap(), Delivered::Unit);
    let result = device.advance(Instant::now());
    assert!(result.is_err(), "LIVE_DRAIN_TIMESTAMP_MUST_INCREASE");
    let error = result.unwrap_err();
    assert!(error.to_string().contains("strictly increasing V4L2 completion timestamps"), "{error}");
    device.restart().unwrap();
    assert_eq!(device.advance(Instant::now()).unwrap(), Delivered::Unit, "the timestamp guard is per boot");
}
