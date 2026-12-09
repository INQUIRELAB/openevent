//! genx320 over the fake device, on the real GenX320 frames of the fixture: the source harness passes, a planted
//! partial apply is labelled `PartiallyApplied`, and a device that vanishes ends the source with an uncertain tail.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use unievent_backend::harness::{Counted, Delivered, Plan, Stimulus};
use unievent_backend::{Backend, Poll, Tap};
use unievent_backend_genx320::fake::{cut, own_bytes, FakeDevice, FakeFaults, FrameTruth, KeptTruth, Recorded, Recording};
use unievent_backend_genx320::{tx, Genx320, Options};
use unievent_capture::FrameMeta;
use unievent_contract::{ConfigOutcome, Record, Tail};

fn frames() -> Arc<[Recorded]> {
    let file = include_bytes!("../fixtures/hand_wave2_slice.raw");
    let mut r: &[u8] = file;
    let header = unievent_raw::RawHeader::read(&mut r).expect("a RAW header");
    cut(&file[header.header_bytes as usize..], 5, 128, |_| 4000).into()
}

/// Every packet until End, its records only: End as its tail, complete, uncertain to a bound, or unbounded.
fn drain(b: &mut Genx320<FakeDevice>, ask: Option<(usize, &str, &[u8])>) -> Vec<String> {
    let (control, mut raw, mut out) = (b.control(), 0, Vec::new());
    while let Ok(Poll::Packet(p)) = b.poll(Instant::now() + Duration::from_secs(1)) {
        raw += matches!(p.record, Record::RawPacket(_)) as usize;
        match p.record {
            Record::Config(c) => out.push(format!("{:?}", c.outcome)),
            Record::End { tail, .. } => out.push(match tail {
                Tail::Complete => "complete".into(),
                Tail::Uncertain(c) if c.hi().is_some() => "bounded".into(),
                Tail::Uncertain(_) => "unbounded".into(),
            }),
            _ => {}
        }
        if let Some((after, facility, value)) = ask.filter(|a| a.0 == raw) {
            control.configure(facility, value).expect("accepted");
            raw = after + 1;
        }
    }
    out
}

#[test]
fn harness_passes_offline() {
    let job = frames();
    if certify_selected("harness_passes_offline") {
        let now = Instant::now();
        unievent_backend::harness::certify_worker_with_clock(Arc::new(move || now), move |c, _| c.check(|tap: Tap| Genx320::new(Counted::new(FakeDevice::new(job.clone(), FakeFaults::default()), tap), Options::default()).unwrap(), &FrameTruth(job.clone())));
    }
    let r = certify_case(Plan::default(), "harness_passes_offline");
    assert!(r.as_ref().is_ok_and(|n| n.packets > 100), "{r:?}");
}

#[test]
fn partial_apply_labelled() {
    let mut b = Genx320::new(FakeDevice::new(frames(), FakeFaults { ignore_writes: Some(0xD010), ..FakeFaults::default() }), Options::default()).unwrap();
    let got = drain(&mut b, Some((3, tx::STC, b"stc_cut_trail")));
    // each frame's end-of-frame marker is withheld and announced, so End is uncertain up to those bytes
    assert_eq!(got, [format!("{:?}", ConfigOutcome::PartiallyApplied), "bounded".into()]);
}

#[test]
fn vanished_device_ends_uncertain() {
    let mut b = Genx320::new(FakeDevice::new(frames(), FakeFaults { vanish_after: Some(10), ..FakeFaults::default() }), Options::default()).unwrap();
    assert_eq!(drain(&mut b, None), ["unbounded"]);
}

#[test]
fn label_rule() {
    use tx::Seen::*;
    assert_eq!(tx::label(&[New, New]), ConfigOutcome::Committed);
    assert_eq!(tx::label(&[New, Old]), ConfigOutcome::PartiallyApplied);
    assert_eq!(tx::label(&[New, Unseen]), ConfigOutcome::EffectiveUnknown);
    assert_eq!(tx::label(&[Old, Old]), ConfigOutcome::Failed);
    assert_eq!(tx::label(&[Other, Unseen]), ConfigOutcome::PartiallyApplied);
}

/// The frames with the marker as the GenX320 sends it (timestamp bits set, as every marker of a live buffer dump reads)
/// and, from the 41st on, after it the stale bytes of an earlier frame that holds a TIME_HIGH (older sensor time, so
/// content tells them stale), as a reused buffer holds them.
fn live_shaped() -> (Arc<[Recorded]>, Vec<u8>) {
    let frames = frames();
    let own: Vec<u8> = frames.iter().flat_map(|f| f.0[..f.0.len() - 8].to_vec()).collect();
    let marked = |f: &Recorded| [&f.0[..f.0.len() - 8], &0xE7C0_0019_0000_0000u64.to_le_bytes()[..]].concat();
    let timed = |f: &Recorded| f.0.chunks_exact(8).any(|w| u64::from_le_bytes(w.try_into().unwrap()) >> 60 == 0x8);
    let stale = |i: usize| (0..=i.checked_sub(40)?).rev().find(|&j| timed(&frames[j]));
    let shaped = frames.iter().enumerate().map(|(i, f)| (stale(i).map_or_else(|| marked(f), |j| [marked(f), frames[j].0.clone()].concat()), f.1)).collect();
    (shaped, own)
}

#[test]
fn live_marker_ends_the_frame() {
    // A live buffer's marker carries timestamp bits: the truth ends each frame there, as the backend does, and the
    // harness passes against it.
    let (shaped, own) = live_shaped();
    let truth = FrameTruth(shaped.clone()).frames(None).map(|e| e.bytes);
    let job = shaped.clone();
    if certify_selected("live_marker_ends_the_frame") {
        let now = Instant::now();
        unievent_backend::harness::certify_worker_with_clock(Arc::new(move || now), move |c, _| c.check(|tap: Tap| Genx320::new(Counted::new(FakeDevice::new(job.clone(), FakeFaults::default()), tap), Options::default()).unwrap(), &FrameTruth(job.clone())));
    }
    let r = certify_case(Plan::default(), "live_marker_ends_the_frame");
    assert!(truth.as_ref().is_ok_and(|b| *b == own) && r.is_ok(), "the truth ends frames at the live marker: {}; harness: {r:?}", truth.is_ok_and(|b| b == own));
}

#[test]
fn recording_holds_its_own_boot() {
    // The live harness's truth: every backend the harness makes is a new device and a new boot, so its recording holds
    // that boot's frames only, never an earlier backend's. Each device serves other frames, as a live sensor's boots do.
    let job = frames();
    let kept = Arc::new(Mutex::new(Vec::new()));
    let truth = KeptTruth(kept.clone());
    let made = std::sync::atomic::AtomicUsize::new(0);
    if certify_selected("recording_holds_its_own_boot") {
        let now = Instant::now();
        unievent_backend::harness::certify_worker_with_clock(Arc::new(move || now), move |c, _| {
            c.check(
                |tap: Tap| {
                    // The same frames rotated: as long as the first boot's, renumbered so each boot runs contiguously.
                    let from = 7 * made.fetch_add(1, std::sync::atomic::Ordering::SeqCst) % job.len();
                    let boot: Arc<[Recorded]> = job[from..].iter().chain(&job[..from]).enumerate().map(|(i, f)| (f.0.clone(), FrameMeta { sequence: i as u32, timestamp_us: 4000 * i as i64, ..f.1 })).collect();
                    Genx320::new(Counted::new(Recording::new(FakeDevice::new(boot, FakeFaults::default()), kept.clone()), tap), Options::default()).unwrap()
                },
                &truth,
            )
        });
    }
    let r = certify_case(Plan::default(), "recording_holds_its_own_boot");
    assert!(r.as_ref().is_ok_and(|n| n.packets > 100), "{r:?}");
}

#[test]
fn recording_keeps_own_bytes_only() {
    // A GenX320 buffer is 1.6 MB and the sensor fills a few kB: the recording keeps each frame's own bytes, so ten
    // seconds of frames stay a few MB, and still counts every byte handed across.
    const BUFFER: usize = 1_601_536;
    let (shaped, _) = live_shaped();
    let padded: Arc<[Recorded]> = shaped.iter().map(|f| ([f.0.clone(), vec![0; BUFFER - f.0.len()]].concat(), f.1)).collect();
    let kept = Arc::new(Mutex::new(Vec::new()));
    let mut d = Recording::new(FakeDevice::new(padded.clone(), FakeFaults::default()), kept.clone());
    while matches!(d.advance(Instant::now()), Ok(Delivered::Unit)) {}
    let held: usize = kept.lock().unwrap().iter().map(|f| f.0.capacity()).sum();
    let own: usize = padded.iter().map(|f| own_bytes(&f.0).len()).sum();
    let (truth, handed) = KeptTruth(kept).frames(None).unwrap();
    assert!(held == own && handed == (BUFFER * padded.len()) as u64 && truth.bytes.len() == own, "held {held} of {own} own bytes; handed {handed}");
}


#[test]
fn today_silence_timeout_ends_with_uncertain_tail() {
    for before_first_frame in [true, false] {
        let frames: Arc<[Recorded]> = vec![(0x8000_0001_0000_0000u64.to_le_bytes().to_vec(), FrameMeta { sequence: 0, timestamp_us: 0, bytesused: 8, error: false })].into();
        let mut b = Genx320::new(
            FakeDevice::new(frames, FakeFaults { stall_after: Some(if before_first_frame { 0 } else { 1 }), ..FakeFaults::default() }),
            Options { startup: Duration::ZERO, silence: Duration::ZERO, ..Options::default() },
        ).unwrap();
        let mut ended = false;
        for _ in 0..16 {
            match b.poll(Instant::now()).expect("silent device poll") {
                Poll::Packet(p) => if let Record::End { tail, .. } = p.record {
                    assert!(matches!(tail, Tail::Uncertain(c) if c.lo() == 0 && c.hi().is_none()), "silence tail must remain unbounded");
                    ended = true;
                    break;
                },
                Poll::Pending => {}
                Poll::Ended => break,
            }
        }
        assert!(ended, "startup/silence timeout must emit End within a finite poll budget");
        assert!(matches!(b.poll(Instant::now()).unwrap(), Poll::Ended), "source must remain ended after silence");
    }
}

#[test]
fn today_startup_gap_declared_and_host_bounded() {
    let frames: Arc<[Recorded]> = (0..2).map(|i| {
        let data = [0x8000_0001_0000_0000u64.to_le_bytes(), 0xE7C0_0019_0000_0000u64.to_le_bytes()].concat();
        (data, FrameMeta { sequence: i, timestamp_us: 10_000 + 4_000 * i as i64, bytesused: 16, error: false })
    }).collect();
    let mut b = Genx320::new(FakeDevice::new(frames, FakeFaults::default()), Options::default()).unwrap();
    drain(&mut b, None);
    let accounts = b.accounts();
    let accounts = accounts.lock().unwrap();
    let a = accounts.as_ref().unwrap();
    let (ledger, _) = unievent_capture::build_ledger(&a.decoder, &a.acct);
    let gaps: Vec<_> = ledger.incidents().iter().flat_map(|i| &i.witnesses).filter(|w| format!("{:?}", w.record.cause).contains("Gap")).collect();
    assert!(gaps.len() == 1 && format!("{:?}", gaps[0].record.cause) == "DeclaredStartupGap" && gaps[0].record.frames == 1 && gaps[0].record.events.hi().is_none() && gaps[0].spans.poll.is_some_and(|p| p.start == 10_000 && p.end == 14_000), "startup gap must be declared with only its observed host bound: {gaps:?}");
    assert_eq!(a.acct.coverage_gaps, 1, "declaration retains the boundary count");
    assert!(!a.acct.startup_continuous, "declaration never claims hardware continuity");
}

#[test]
fn today_startup_declaration_requires_an_observed_interval() {
    for (first, second) in [(-1, 4000), (4000, 3000), (4000, 4000)] {
        let frames: Arc<[Recorded]> = [first, second].into_iter().enumerate().map(|(i, stamp)| {
            ([0x8000_0001_0000_0000u64.to_le_bytes(), 0xE7C0_0019_0000_0000u64.to_le_bytes()].concat(), FrameMeta { sequence: i as u32, timestamp_us: stamp, bytesused: 16, error: false })
        }).collect();
        let mut b = Genx320::new(FakeDevice::new(frames, FakeFaults::default()), Options::default()).unwrap();
        drain(&mut b, None);
        let accounts = b.accounts();
        let accounts = accounts.lock().unwrap();
        let a = accounts.as_ref().unwrap();
        let (ledger, _) = unievent_capture::build_ledger(&a.decoder, &a.acct);
        assert!(ledger.records().iter().all(|r| format!("{:?}", r.cause) != "DeclaredStartupGap"), "no startup declaration without a representable observed host interval: {first}..{second}");
        assert!(ledger.records().iter().any(|r| format!("{:?}", r.cause) == "CoverageGap"));
    }
}

const CERTIFY_DISPATCH: &str = "__certify_dispatch";
fn certify_selected(worker: &str) -> bool {
    let args: Vec<_> = std::env::args().collect();
    args.iter().any(|a| a == worker) && args.windows(2).any(|a| a[0] == "--skip" && a[1] == CERTIFY_DISPATCH)
}
fn certify_case(plan: unievent_backend::harness::Plan, worker: &str) -> Result<unievent_backend::harness::Report, String> {
    let mut command = std::process::Command::new(std::env::current_exe().map_err(|e| e.to_string())?);
    command.args(["--exact", worker, "--nocapture", "--include-ignored", "--skip", CERTIFY_DISPATCH]);
    let now = Instant::now();
    unievent_backend::harness::certify_process(plan, unievent_backend::harness::ProcessJob::new(command, Vec::new()).with_clock(Arc::new(move || now))).map_err(|e| e.to_string())
}
