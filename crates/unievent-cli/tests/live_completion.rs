#![cfg(target_os = "linux")]
#[allow(dead_code)]
#[path = "../src/live.rs"]
mod live;
type R = Result<(), Box<dyn std::error::Error>>;
fn usage_error(message: impl Into<String>) -> Box<dyn std::error::Error> {
    message.into().into()
}
#[path = "support/live_completion.rs"]
mod fixture_budget;
use std::time::Duration;
use unievent_backend_genx320::{
    fake::{FakeDevice, FakeFaults, Recorded},
    Genx320, Options, WITHHELD_BYTES,
};
use unievent_capture::{CaptureAccounting, FrameMeta, FrameTiming, SourceGuarantees};
use unievent_contract::{Record, Tail};
use unievent_core::count::{Count, Unit};
use unievent_evidence::{Cause, LossLedger, Stage};
use unievent_session::{Builder, Health, Item, Lane, Policy, Reason};
struct Run {
    health: Health,
    ledger: LossLedger,
    acct: CaptureAccounting,
    timing: FrameTiming,
    ended: Reason,
    source_end: Option<(u64, Tail)>,
    announced: Option<u64>,
    lost: u64,
    received_data: u64,
    uncertain: Option<u64>,
    decoder_marker_bytes: u64,
    cleared: bool,
}
impl Run {
    fn completion(&self) -> live::LiveCompletion<'_> {
        live::LiveCompletion {
            ended: Some(&self.ended),
            lane_lost: self.lost,
            received_data: self.received_data,
            lane_uncertain_after: self.uncertain,
            health: &self.health,
            source_end: self.source_end,
            announced: self.announced,
            cleared: self.cleared,
            ledger: &self.ledger,
            acct: &self.acct,
            timing: &self.timing,
        }
    }
}
fn run() -> Run {
    run_with_archive(false)
}

struct AcceptedArchive;
impl unievent_session::PacketRecorder for AcceptedArchive {
    fn packet(&mut self, _seq: u64, _wire: &[u8], _at: std::time::Instant) -> std::io::Result<()> { Ok(()) }
    fn lost(&mut self, _first: u64, _last: u64, _by: unievent_session::LostBy) -> std::io::Result<()> {
        Err(std::io::Error::other("archive lost a packet"))
    }
    fn uncertain(&mut self, _after: u64) -> std::io::Result<()> {
        Err(std::io::Error::other("archive did not receive End"))
    }
    fn close(&mut self, _reason: &Reason) -> std::io::Result<()> { Ok(()) }
}

#[derive(Clone, Copy, Default)]
enum FrameTail {
    #[default]
    SingleMarker,
    MixedMarkers,
    ManyMarkers,
    NonmarkerSuffix,
    MissingMarker,
    CdBeforeZero,
    TriggerBeforeZero,
    TimeBeforeZero,
    ZeroThenCd,
    SkipWords,
    ReservedBeforeZero,
    PartialSuffix,
    LongSkipThenCd,
}

#[derive(Clone, Copy, Default)]
struct FixtureOptions {
    tail: FrameTail,
    faults: FakeFaults,
    inject: unievent_capture::Injection,
    error_frame: Option<u32>,
    cutoff_fails: bool,
    uncleared: bool,
    padding_words: usize,
    defer_receiver: bool,
}

/// Only the calling test thread is pinned; the fake producer inherits its affinity.
struct CallingThreadAffinity(libc::cpu_set_t);
impl CallingThreadAffinity {
    fn pin_to_one_cpu() -> std::io::Result<Self> {
        let mut previous = std::mem::MaybeUninit::<libc::cpu_set_t>::zeroed();
        // pid 0 addresses the calling thread on Linux; success initializes the complete CPU mask.
        if unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), previous.as_mut_ptr()) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        let previous = unsafe { previous.assume_init() };
        let cpu = (0..libc::CPU_SETSIZE as usize).find(|&cpu| unsafe { libc::CPU_ISSET(cpu, &previous) })
            .ok_or_else(|| std::io::Error::other("the calling thread has no allowed CPU"))?;
        let mut one = unsafe { std::mem::zeroed::<libc::cpu_set_t>() };
        unsafe { libc::CPU_ZERO(&mut one); libc::CPU_SET(cpu, &mut one); }
        if unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &one) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self(previous))
    }
}
impl Drop for CallingThreadAffinity {
    fn drop(&mut self) {
        let restored = unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &self.0) };
        assert_eq!(restored, 0, "restore calling thread affinity: {}", std::io::Error::last_os_error());
    }
}

fn run_with_archive(archive: bool) -> Run {
    run_fixture(archive, FixtureOptions::default())
}

fn run_fixture(archive: bool, fixture: FixtureOptions) -> Run {
    let frames: std::sync::Arc<[Recorded]> = (0..32)
        .map(|i| {
            let mut words = vec![
                0x8000_0000_0000_0000u64 | ((i + 1) as u64) << 32,
                0x0000_0001_0000_0001,
            ];
            let markers = match fixture.tail {
                FrameTail::SingleMarker | FrameTail::NonmarkerSuffix | FrameTail::CdBeforeZero | FrameTail::TriggerBeforeZero | FrameTail::TimeBeforeZero | FrameTail::ZeroThenCd | FrameTail::SkipWords | FrameTail::ReservedBeforeZero | FrameTail::PartialSuffix | FrameTail::LongSkipThenCd => 1,
                FrameTail::MixedMarkers => 1 + i as usize % 2,
                FrameTail::ManyMarkers => 3 + i as usize % 3,
                FrameTail::MissingMarker => 0,
            };
            words.extend(std::iter::repeat_n(0xE7C0_0019_0000_0000, markers));
            if i == 31 {
                match fixture.tail {
                    FrameTail::CdBeforeZero => words.push(0x0000_0001_0000_0001),
                    FrameTail::TriggerBeforeZero => words.push(0xA000_0000_0000_0001),
                    FrameTail::TimeBeforeZero => words.push(0x8000_0002_0000_0000),
                    FrameTail::ZeroThenCd => words.extend([0, 0x0000_0001_0000_0001]),
                    FrameTail::SkipWords => words.extend([0xF000_0000_0000_0001; 3]),
                    FrameTail::ReservedBeforeZero => words.push(0x2000_0000_0000_0001),
                    FrameTail::PartialSuffix => words.push(0xF000_0000_0000_0001),
                    FrameTail::LongSkipThenCd => {
                        words.extend(std::iter::repeat_n(0xF000_0000_0000_0001, 16_384));
                        words.push(0x0000_0001_0000_0001);
                    }
                    _ => {}
                }
            }
            if matches!(fixture.tail, FrameTail::NonmarkerSuffix) && i == 31 {
                // No zero padding: the ambiguous event words extend to the allocation's end.
                words.extend(std::iter::repeat_n(0x0000_0001_0000_0001, 4));
            } else {
                words.push(0);
            }
            words.extend(std::iter::repeat_n(0, fixture.padding_words));
            let mut bytes: Vec<u8> = words.into_iter().flat_map(u64::to_le_bytes).collect();
            if matches!(fixture.tail, FrameTail::PartialSuffix) && i == 31 {
                bytes.truncate(bytes.len() - 8 - 5); // retain a three-byte, incomplete suffix word
            }
            let meta = FrameMeta {
                sequence: i,
                timestamp_us: 1000 + i as i64 * 240,
                bytesused: bytes.len() as u32,
                error: fixture.error_frame == Some(i),
            };
            (bytes, meta)
        })
        .collect();
    // Retain the finite burst even when every markerless frame becomes a control record.
    // Two records per frame plus startup/terminal headroom avoid a consumer-speed assumption.
    let control_credits = fixture_budget::control_credits(frames.len());
    let device = FakeDevice::new(frames, fixture.faults);
    let device = if fixture.uncleared { device } else { device.clearing() };
    let device = device.declaring(SourceGuarantees {
            startup_continuous: false,
            unwritten_zero: true,
        });
    let device = if fixture.cutoff_fails { device.failing_cutoff() } else { device };
    let backend = Genx320::new(
        device,
        Options { inject: fixture.inject, ..Options::default() },
    )
    .unwrap();
    let accounts = backend.accounts();
    let mut config = live::live_config(
        64,
        Options::default().max_packet as usize,
    );
    if archive { config.slots += 64 + 8; }
    let mut builder = Builder::new(config).unwrap();
    // The finite source and terminal acknowledgments drive completion. Host descheduling
    // must not turn a correct packet, recorder close, or worker join into a timeout verdict.
    let now = std::time::Instant::now();
    builder.clock(std::sync::Arc::new(move || now));
    let lane = builder
        .subscribe(
            "cli",
            Lane {
                credits: 64,
                control: control_credits,
                policy: Policy::Required { fail: true },
            },
        )
        .unwrap();
    if archive {
        builder.record("archive", Lane { credits: 64, control: control_credits, policy: Policy::Required { fail: true } }, Box::new(AcceptedArchive)).unwrap();
    }
    let session = builder.start(backend);
    if fixture.defer_receiver {
        // The finite backend stores its accounts after producing every frame, before publishing End.
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while accounts.lock().unwrap().is_none() {
            assert!(std::time::Instant::now() < deadline, "finite fixture producer did not finish");
            std::thread::yield_now();
        }
    }
    let (mut source_end, mut announced, mut lost, mut uncertain) = (None, Some(0), 0, None);
    let mut received_data = 0;
    let ended = loop {
        match lane.recv(Duration::from_secs(2)).unwrap() {
            Item::Packet(packet) => packet.with(|p| {
                if matches!(p.record, Record::RawPacket(_)) { received_data += 1; }
                for e in p.evidence.iter().filter(|e| e.counter == WITHHELD_BYTES) {
                    announced = e.value;
                }
                if let Record::End {
                    last_committed_seq,
                    tail,
                } = p.record
                {
                    source_end = Some((last_committed_seq, tail));
                }
            }),
            Item::Lost { first, last, .. } => lost += last - first + 1,
            Item::Skipped { lost: missed, .. } => lost += missed,
            Item::Uncertain { after } => uncertain = Some(after),
            Item::Ended(reason) => break reason,
        }
    };
    let health = session.finish(Duration::from_secs(5)).unwrap();
    let acc = accounts.lock().unwrap().take().unwrap();
    let (mut ledger, timing) = unievent_capture::build_ledger(&acc.decoder, &acc.acct);
    let decoder_marker_bytes = ledger.records().iter()
        .filter(|r| r.stage == Stage::Decode && r.cause == Cause::MarkerUnresolved)
        .map(|r| r.bytes).sum();
    live::account_withheld(&mut ledger, announced, &acc.acct, !fixture.uncleared);
    Run {
        health,
        ledger,
        acct: acc.acct,
        timing,
        ended,
        source_end,
        announced,
        lost,
        received_data,
        uncertain,
        decoder_marker_bytes,
        cleared: !fixture.uncleared,
    }
}
#[test]
fn today_live_accepts_only_proven_declared_bounded_end() {
    let r = run();
    assert!(
        matches!(r.source_end, Some((_, Tail::Uncertain(c))) if c.hi() == Some(256)),
        "fake must exercise the actual bounded backend ending: {:?}",
        r.source_end
    );
    assert!(
        !r.ledger.is_clean(),
        "the strict ledger must retain stopping/startup incidents"
    );
    let c = r.completion();
    assert!(live::declared_complete(&c), "declared stopping/startup bounds rejected: ledger={} health={:?} acct_frames={} gaps={} timing={:?}", r.ledger.to_json(), r.health, r.acct.frames, r.acct.coverage_gaps, r.timing);
    assert!(live::clean_except_declared(&c) && r.ledger.state() == unievent_evidence::LedgerState::CleanExceptDeclared && r.ledger.events_lost().hi() == Some(0), "A_DECLARED_STARTUP_BOUNDARY_IS_A_NOTE_AND_READS_CLEAN_EXCEPT_DECLARED: {}", r.ledger.to_json());
    assert!(!live::declared_complete(&live::LiveCompletion {
        source_end: None,
        ..c
    }));
    assert!(!live::declared_complete(&live::LiveCompletion {
        source_end: Some((0, Tail::Uncertain(Count::at_least(Unit::Bytes, 0)))),
        ..c
    }));
    assert!(!live::declared_complete(&live::LiveCompletion {
        cleared: false,
        ..c
    }));
    assert!(!live::declared_complete(&live::LiveCompletion {
        announced: None,
        ..c
    }));
    assert!(!live::declared_complete(&live::LiveCompletion {
        lane_uncertain_after: Some(0),
        ..c
    }));
    assert!(!live::declared_complete(&live::LiveCompletion {
        lane_lost: 1,
        ..c
    }));
    let mut dirty = r.ledger.clone();
    dirty.record_frames(
        Stage::Capture,
        Cause::CoverageGap,
        1,
        0,
        0,
        Count::at_least(Unit::Events, 0),
        None,
    );
    assert!(
        !live::declared_complete(&live::LiveCompletion {
            ledger: &dirty,
            ..c
        }),
        "arbitrary coverage gap was accepted"
    );
    let mut dirty = r.ledger.clone();
    dirty.record_frames(
        Stage::Io,
        Cause::WriteError,
        0,
        0,
        1,
        Count::at_least(Unit::Events, 0),
        None,
    );
    assert!(
        !live::declared_complete(&live::LiveCompletion {
            ledger: &dirty,
            ..c
        }),
        "write loss was accepted"
    );
    let mut dirty = r.ledger.clone();
    dirty.anomaly(Stage::Capture, "unexpected", 1);
    assert!(
        !live::declared_complete(&live::LiveCompletion {
            ledger: &dirty,
            ..c
        }),
        "anomaly was accepted"
    );
    let mut dirty = r.ledger.clone();
    dirty.record_frames(
        Stage::Decode,
        Cause::MarkerUnresolved,
        0,
        0,
        1,
        Count::at_least(Unit::Events, 0),
        None,
    );
    assert!(
        !live::declared_complete(&live::LiveCompletion {
            ledger: &dirty,
            ..c
        }),
        "stopping bytes exceeded the declared bound"
    );
    assert!(!live::declared_complete(&live::LiveCompletion {
        source_end: Some((
            r.source_end.unwrap().0,
            Tail::Uncertain(Count::between(Unit::Bytes, 0, 264).unwrap())
        )),
        announced: Some(264),
        ..c
    }));
    let mut missing_scope = LossLedger::for_acquisition(r.acct.acquisition);
    for witness in r.ledger.incidents().iter().flat_map(|i| &i.witnesses) {
        let spans = if witness.record.cause == Cause::DeclaredStartupGap {
            unievent_evidence::Spans::default()
        } else {
            witness.spans
        };
        let id = missing_scope.witness(witness.record, spans);
        if witness.record.cause == Cause::DeclaredStartupGap {
            assert!(!missing_scope.declare(id, unievent_evidence::Declaration::StartupBoundary),
                "startup declaration accepted a missing host interval");
        } else {
            assert!(missing_scope.declare(id, unievent_evidence::Declaration::StoppingBytes {
                max_bytes: r.acct.stopping_word_bound(true).unwrap(),
            }));
        }
    }
    assert!(
        !live::declared_complete(&live::LiveCompletion {
            ledger: &missing_scope,
            ..c
        }),
        "unplaced coverage gap was treated as declared startup"
    );
    for field in 0..7 {
        let mut h = r.health.clone();
        match field {
            0 => h.source_lost = 1,
            1 => h.refused = 1,
            2 => h.starved = 1,
            3 => h.oversize = 1,
            4 => h.bytes_missing = 1,
            5 => h.overlaps = 1,
            _ => h.restarts = 1,
        }
        assert!(
            !live::declared_complete(&live::LiveCompletion { health: &h, ..c }),
            "session admission error {field} was accepted"
        );
    }
    assert!(r.ledger.is_declared(), "live producer failed to attach canonical declarations");
    assert_eq!(r.health.lanes[0].delivered, r.received_data, "lane health counts data only");
    assert!(r.received_data < r.health.admitted, "fixture must include admitted control records");
    let undeclared = LossLedger::restore(r.ledger.acquisition(), r.ledger.branch_id(), r.ledger.next_number(),
        r.ledger.incidents().to_vec(), r.ledger.anomaly_records().to_vec(), r.ledger.partition_records().to_vec()).unwrap();
    assert!(!live::declared_complete(&live::LiveCompletion { ledger: &undeclared, ..c }),
        "matching witness shape cannot invent missing producer declarations");
    let mut excessive = LossLedger::for_acquisition(r.acct.acquisition);
    let above_bound = r.acct.stopping_word_bound(true).unwrap() + 8;
    live::account_withheld(&mut excessive, Some(above_bound), &r.acct, true);
    assert!(excessive.declaration_records().is_empty(), "observed loss must not define its own byte ceiling");
    assert!(!excessive.is_declared());
    for field in 0..9 {
        let mut acct = r.acct.clone();
        match field {
            0 => acct.error_frames = 1,
            1 => acct.length_mismatch_frames = 1,
            2 => acct.no_marker_frames = 1,
            3 => acct.injected_frames = 1,
            4 => acct.sequence_gap_frames = 1,
            5 => acct.sequence_resets = 1,
            6 => acct.source_error = Some("source failed".into()),
            7 => acct.write_error = Some("write failed".into()),
            _ => acct.frames = u64::MAX,
        }
        assert_eq!(acct.stopping_word_bound(true), None, "invalid frame accounting {field} gained a finite stopping bound");
        let mut ledger = LossLedger::for_acquisition(acct.acquisition);
        live::account_withheld(&mut ledger, r.announced, &acct, true);
        assert!(ledger.declaration_records().is_empty(), "invalid producer accounting {field} attached a declaration");
    }
    assert_eq!(r.acct.stopping_word_bound(false), None, "uncleared buffers cannot prove a stopping bound");
    let archived = run_with_archive(true);
    let ac = archived.completion();
    assert!(live::declared_complete(&ac), "successfully closed archive lane rejected: {:?}", archived.health);
    for field in 0..7 {
        let mut health = archived.health.clone();
        let archive = health.lanes.iter_mut().find(|lane| lane.name == "archive").unwrap();
        match field {
            0 => archive.delivered -= 1,
            1 => archive.lost = 1,
            2 => archive.cause = Some(Reason::BranchFailed("archive failed".into())),
            3 => archive.held = 1,
            4 => health.branches[0].written -= 1,
            5 => health.branches[0].unwritten = 1,
            _ => health.branches[0].failed = Some("close failed".into()),
        }
        assert!(!live::declared_complete(&live::LiveCompletion { health: &health, ..ac }),
            "archive delivery/close failure {field} was accepted");
    }
}
#[test]
fn today_withheld_mixed_marker_tails_are_declared_clean() {
    for archive in [false, true] {
        let r = run_fixture(archive, FixtureOptions { tail: FrameTail::MixedMarkers, ..FixtureOptions::default() });
        assert_eq!(r.acct.frames, 32);
        assert_eq!(r.received_data, 32, "every frame must publish its event prefix");
        assert_eq!(r.announced, Some(384), "one and two marker words must both reach WITHHELD_BYTES");
        assert!(matches!(r.source_end, Some((_, Tail::Uncertain(c))) if c.hi() == Some(384)),
            "backend must supply the observed finite end, got {:?}", r.source_end);
        assert_eq!(r.decoder_marker_bytes, 0, "marker-only tails must not hide decoder suffix loss");
        assert!(!r.ledger.is_clean(), "strict ledger must preserve declared uncertainty");
        assert!(live::declared_complete(&r.completion()),
            "lossless mixed marker tails rejected: archive={archive} ledger={} health={:?} frames={} gaps={} announced={:?} timing={:?}",
            r.ledger.to_json(), r.health, r.acct.frames, r.acct.sequence_gap_frames, r.announced, r.timing);
    }
}

#[test]
fn today_withheld_more_than_two_marker_words_are_declared_clean() {
    let r = run_fixture(false, FixtureOptions { tail: FrameTail::ManyMarkers, ..FixtureOptions::default() });
    let expected = (0..32u64).map(|i| 8 * (3 + i % 3)).sum::<u64>();
    assert_eq!(r.announced, Some(expected));
    assert_eq!(r.decoder_marker_bytes, 0);
    assert!(matches!(r.source_end, Some((_, Tail::Uncertain(c))) if c.hi() == Some(expected)));
    assert!(live::declared_complete(&r.completion()),
        "a fixed 16-byte cap cannot replace the measured stopping extent: ledger={} announced={:?}",
        r.ledger.to_json(), r.announced);
}

#[test]
fn today_withheld_real_sequence_gap_and_injected_drop_remain_loss() {
    let gap = run_fixture(false, FixtureOptions {
        tail: FrameTail::MixedMarkers,
        faults: FakeFaults { lose: Some(9), ..FakeFaults::default() },
        ..FixtureOptions::default()
    });
    assert_eq!(gap.acct.sequence_gap_frames, 1, "the fake must really omit a numbered frame");
    assert!(!live::declared_complete(&gap.completion()), "a real sequence gap was declared clean");
    let dropped = run_fixture(false, FixtureOptions {
        tail: FrameTail::MixedMarkers,
        inject: unievent_capture::Injection { drop_frame: Some(9), ..Default::default() },
        ..FixtureOptions::default()
    });
    assert_eq!(dropped.acct.injected_frames, 1, "the backend must really drop a frame before decoding");
    assert!(!live::declared_complete(&dropped.completion()), "a real injected drop was declared clean");
    let clean = run();
    assert!(live::declared_complete(&clean.completion()), "receiver-discard guard needs a clean baseline");
    let mut discarded = clean.ledger.clone();
    discarded.record_packets(Stage::Capture, Cause::ReceiverDiscard, 1, Count::at_least(Unit::Events, 0));
    assert!(!live::declared_complete(&live::LiveCompletion { ledger: &discarded, ..clean.completion() }),
        "a receiver-discard witness was declared clean");
}

#[test]
fn today_withheld_counter_above_independent_buffer_bound_is_refused() {
    let r = run_fixture(false, FixtureOptions { tail: FrameTail::MixedMarkers, padding_words: 1024, ..FixtureOptions::default() });
    // The measured rule includes the marker words, excludes the trailing zero fill, and never uses capacity.
    let independent_bound = (0..32u64).map(|i| 8 * (1 + i % 2)).sum::<u64>();
    assert_eq!(independent_bound, 384);
    assert_eq!(r.acct.stopping_word_bound(true), Some(independent_bound));
    let excessive = independent_bound + 8;
    let mut ledger = LossLedger::for_acquisition(r.acct.acquisition);
    live::account_withheld(&mut ledger, Some(excessive), &r.acct, true);
    assert!(ledger.declaration_records().is_empty(), "the observed counter invented a larger byte ceiling");
    assert!(!ledger.is_declared());
    assert!(!live::declared_complete(&live::LiveCompletion {
        announced: Some(excessive),
        source_end: Some((r.source_end.unwrap().0, Tail::Uncertain(Count::between(Unit::Bytes, 0, excessive).unwrap()))),
        ledger: &ledger,
        ..r.completion()
    }), "an End and counter above the independently known buffer suffix were accepted");
}

#[test]
fn today_withheld_real_decoder_suffix_loss_is_refused() {
    let r = run_fixture(false, FixtureOptions { tail: FrameTail::NonmarkerSuffix, ..FixtureOptions::default() });
    assert_eq!(r.decoder_marker_bytes, 4 * 8, "fixture must exercise actual undecided decoder data");
    assert_eq!(r.announced, Some(31 * 8 + 5 * 8));
    assert!(!live::declared_complete(&r.completion()), "a full-buffer nonmarker suffix was excused as stopping bytes");
    assert!(!r.ledger.is_declared(), "existing decoder loss must retain its own undeclared witness");
}

#[test]
fn today_withheld_missing_marker_error_and_cutoff_remain_uncertain() {
    let markerless = run_fixture(false, FixtureOptions { tail: FrameTail::MissingMarker, ..FixtureOptions::default() });
    assert_eq!(markerless.acct.no_marker_frames, 32);
    assert!(matches!(markerless.source_end, Some((_, Tail::Uncertain(c))) if c.hi().is_none()), "markerless end {:?} no_marker={} cleared={}", markerless.source_end, markerless.acct.no_marker_frames, markerless.cleared);
    assert!(!live::declared_complete(&markerless.completion()));
    let errored = run_fixture(false, FixtureOptions { error_frame: Some(9), ..FixtureOptions::default() });
    assert_eq!(errored.acct.error_frames, 1);
    assert!(matches!(errored.source_end, Some((_, Tail::Uncertain(c))) if c.hi().is_none()));
    assert!(!live::declared_complete(&errored.completion()));
    let cutoff = run_fixture(false, FixtureOptions { cutoff_fails: true, ..FixtureOptions::default() });
    assert!(matches!(cutoff.source_end, Some((_, Tail::Uncertain(c))) if c.hi().is_none()));
    assert!(!live::declared_complete(&cutoff.completion()));
    let vanished = run_fixture(false, FixtureOptions {
        faults: FakeFaults { vanish_after: Some(9), ..FakeFaults::default() },
        ..FixtureOptions::default()
    });
    assert_eq!(vanished.acct.frames, 9, "the device must disappear before the finite source ends");
    assert!(matches!(vanished.source_end, Some((_, Tail::Uncertain(c))) if c.hi().is_none()));
    assert!(!live::declared_complete(&vanished.completion()), "device loss was declared clean");
}

#[test]
fn single_cpu_missing_marker_error_and_cutoff_remain_uncertain() {
    let _affinity = CallingThreadAffinity::pin_to_one_cpu().unwrap();
    today_withheld_missing_marker_error_and_cutoff_remain_uncertain();
}

#[test]
fn today_complete_end_still_rejects_ledger_loss() {
    let mut r = run();
    r.acct.startup_continuous = true;
    r.acct.coverage_gaps = 0;
    let mut h = r.health.clone();
    let last = r.source_end.unwrap().0;
    h.tail = unievent_session::Tail::Complete { last };
    h.stored = unievent_session::Tail::Complete { last };
    h.lanes[0].tail = unievent_session::Tail::Complete { last };
    let mut ledger = LossLedger::new();
    ledger.record_frames(
        Stage::Io,
        Cause::WriteError,
        0,
        0,
        1,
        Count::at_least(Unit::Events, 0),
        None,
    );
    let c = live::LiveCompletion {
        health: &h,
        source_end: Some((last, Tail::Complete)),
        announced: Some(0),
        cleared: false,
        ledger: &ledger,
        ..r.completion()
    };
    assert!(
        !live::declared_complete(&c),
        "complete session tail hid a ledger loss"
    );
}

#[test]
fn withheld_counter_rejects_unknown_saturated_wrapped_and_decreasing_readings() {
    let good = unievent_contract::Evidence {
        counter: WITHHELD_BYTES,
        cause: unievent_contract::cause::WITHHELD,
        unit: Unit::Bytes,
        value: Some(8),
        saturated: false,
        wrapped: false,
    };
    for bad in [
        unievent_contract::Evidence {
            value: None,
            ..good
        },
        unievent_contract::Evidence {
            saturated: true,
            ..good
        },
        unievent_contract::Evidence {
            wrapped: true,
            ..good
        },
        unievent_contract::Evidence {
            value: Some(7),
            ..good
        },
        unievent_contract::Evidence {
            unit: Unit::Events,
            ..good
        },
    ] {
        let mut counter = live::WithheldCounter::default();
        counter.observe(good);
        counter.observe(bad);
        counter.observe(good);
        assert_eq!(
            counter.declared_value(),
            None,
            "bad counter recovered into a false declaration: {bad:?}"
        );
    }
}

#[test]
fn today_withheld_event_payload_after_marker_remains_loss() {
    for tail in [FrameTail::CdBeforeZero, FrameTail::TriggerBeforeZero, FrameTail::TimeBeforeZero, FrameTail::ZeroThenCd, FrameTail::ReservedBeforeZero, FrameTail::PartialSuffix, FrameTail::LongSkipThenCd] {
        let r = run_fixture(false, FixtureOptions { tail, ..FixtureOptions::default() });
        assert_eq!(r.acct.frames, 32);
        assert!(r.announced.unwrap() > 32 * 8, "fixture must withhold the event-bearing suffix");
        assert!(!live::declared_complete(&r.completion()),
            "event-bearing withheld suffix was declared clean: ledger={} announced={:?}", r.ledger.to_json(), r.announced);
        let verified = 32 * 8 + if matches!(tail, FrameTail::LongSkipThenCd) { 16_384 * 8 } else { 0 };
        assert_eq!(r.acct.verified_empty_bytes, Some(verified));
        let unproven = r.announced.unwrap() - verified;
        assert_eq!(r.acct.unproven_withheld_bytes, Some(unproven));
        assert!(r.ledger.records().iter().any(|w| w.stage == Stage::Capture && w.cause == Cause::MarkerUnresolved && w.bytes == unproven && w.events.hi().is_none()));
        assert!(r.ledger.records().iter().any(|w| w.stage == Stage::Capture && w.cause == Cause::VerifiedEmptyTail && w.bytes == verified && w.events == Count::exact(Unit::Events, 0)));
    }
}

#[test]
fn today_withheld_uncleared_marker_tail_remains_loss() {
    let r = run_fixture(false, FixtureOptions { uncleared: true, ..FixtureOptions::default() });
    assert!(r.announced.unwrap() > 0);
    assert_eq!(r.acct.verified_empty_bytes, Some(0), "uncleared backend certified empty bytes");
    assert_eq!(r.acct.unproven_withheld_bytes, r.announced);
    assert!(r.ledger.records().iter().any(|w| w.stage == Stage::Capture && w.cause == Cause::MarkerUnresolved && w.bytes == r.announced.unwrap()));
    assert!(!live::declared_complete(&r.completion()), "uncleared withheld bytes were certified");
    assert!(!r.ledger.is_declared(), "uncleared ledger acquired a declaration");
}

#[test]
fn today_withheld_decoder_skip_words_are_verified_empty() {
    let r = run_fixture(false, FixtureOptions { tail: FrameTail::SkipWords, ..FixtureOptions::default() });
    assert_eq!(r.announced, Some(32 * 8 + 3 * 8));
    assert!(live::declared_complete(&r.completion()), "decoder skip words rejected: {}", r.ledger.to_json());
}

#[test]
fn withheld_accounting_mismatch_and_overflow_stay_unproven() {
    let r = run();
    for (verified, unproven, announced) in [
        (Some(256), Some(0), Some(264)),
        (Some(264), Some(0), Some(256)),
        (None, Some(0), Some(256)),
        (Some(u64::MAX), Some(1), Some(256)),
        (Some(256), None, Some(256)),
        (Some(256), Some(0), None),
    ] {
        let mut acct = r.acct.clone();
        acct.verified_empty_bytes = verified;
        acct.unproven_withheld_bytes = unproven;
        let mut ledger = LossLedger::for_acquisition(acct.acquisition);
        live::account_withheld(&mut ledger, announced, &acct, true);
        assert!(ledger.declaration_records().is_empty(), "inconsistent population acquired a certificate");
        assert!(!live::declared_complete(&live::LiveCompletion { ledger: &ledger, acct: &acct, announced, ..r.completion() }));
        if announced == Some(264) || verified.is_none() {
            let uncovered = if verified.is_none() { 256 } else { 8 };
            assert!(ledger.records().iter().any(|w| w.stage == Stage::Capture && w.cause == Cause::MarkerUnresolved && w.bytes == uncovered), "uncovered announced bytes disappeared");
        }
    }
    let mut acct = r.acct.clone();
    acct.verified_empty_bytes = Some(u64::MAX);
    acct.unproven_withheld_bytes = Some(u64::MAX);
    acct.record_withheld_population(1, 1);
    assert_eq!(acct.verified_empty_bytes, None);
    assert_eq!(acct.unproven_withheld_bytes, None);
}

#[test]
fn no_clear_is_a_boolean_live_option() {
    // Missing duration is checked after parsing, before any hardware access.
    let err = live::run(&["bench".into(), "--no-clear".into()]).unwrap_err().to_string();
    assert!(err.contains("--secs needs"), "boolean --no-clear was not consumed: {err}");
}

#[test]
fn today_withheld_markerless_end_survives_deferred_receiver() {
    let markerless = run_fixture(false, FixtureOptions {
        tail: FrameTail::MissingMarker,
        defer_receiver: true,
        ..FixtureOptions::default()
    });
    assert_eq!(markerless.acct.no_marker_frames, 32);
    assert!(matches!(markerless.source_end, Some((_, Tail::Uncertain(c))) if c.hi().is_none()), "MARKERLESS_DEFERRED_END: end {:?}, reason {:?}", markerless.source_end, markerless.ended);
    assert!(matches!(markerless.ended, Reason::SourceEnded));
    assert_eq!(markerless.lost, 0);
    assert_eq!(live::declared_complete(&markerless.completion()), false);
}
