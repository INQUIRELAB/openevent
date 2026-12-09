//! Acceptance B2: the synthetic and replay sources pass the shared backend harness, checked against a
//! truth computed from each source's options and the harness's ledger, never from the run (synthetic: its seeded
//! generator stream and configuration model, pinned to a fixture here; replay: the recording's bytes read and their
//! decode). Every packet is validated, admitted as published and again through the wire, and carried within the
//! declared packet bound; payload, decoded events, configuration outcomes and counters match the truth; under each
//! injected fault (a frame lost, swapped or truncated at every position, a configuration change with each planted
//! outcome, also with a stop right after it, an orderly stop and its restart, a read failure at the counting hook
//! after every window or chunk and the restart) every packet is admitted or refused as the fault predicts. A source
//! that never ends is certified through stops, a paced source through Pending polls, and a recording the test owns
//! without leaking it. Admission refuses an invalid in-process packet itself; a failed replay is not resumed; the
//! encoder the truths share is checked against hand-built words, the committed decoder and the contract's raw.bin. The
//! meter refuses an overflowing report, a completion past the whole-run deadline fails, and a blocked declaration or
//! control call is named.
//! The checks themselves are `unievent_backend::harness`; the `plant_b2_*` tests are sources with a planted defect
//! the harness must refuse. The delayed-configuration diagnostic tests that oracle explicitly and is not counted as an SDK plant.

use std::io;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};
use unievent_backend::harness::{ConfigCase, Plan, Report, Truth};
use unievent_backend::{framed, Backend, ConfigError, Control, Meter, Poll, Tap};
use unievent_backend_replay::{FileTruth, Mode, OpenError, Options as ReplayOptions, Replay};
use unievent_backend_synthetic::{Faults, GroundTruth, Lie, Options, Synthetic, RATE};
use unievent_conformance::words::{cd, le, sensor, th, Ev, Events};
use unievent_contract::ConfigOutcome::{self, Committed, EffectiveUnknown, Failed, PartiallyApplied};
use unievent_contract::{Admission, BackendContract, Packet, Record, Verdict, Violation};
use unievent_core::{BootId, Geometry, StreamId};
use unievent_evt::encode::encode_evt21;
use unievent_evt::{Decoder, Evt21Decoder, TimeBase, WordOrder};
use unievent_stream::EventBatch;

/// Every packet published, every fault position taken.
fn complete(r: &Result<Report, String>) -> bool {
    matches!(r, Ok(n) if n.packets >= 50 && n.faults > 3 * n.packets)
}

fn synthetic(config: Option<ConfigOutcome>, lie: Option<Lie>) -> Options {
    Options { faults: Faults { config, drop_every: Some(7), lie }, ..Options::default() }
}

/// The packets before the last window's first: a request there starts in the last window.
fn last_window(o: Options) -> usize {
    let mut s = Synthetic::new(o).unwrap();
    let mut n = 0;
    while let Poll::Packet(p) = s.poll(Instant::now()).unwrap() {
        if p.record == (Record::Aux { channel: 1, data: &(o.windows - 1).to_le_bytes() }) {
            return n - 1;
        }
        n += 1;
    }
    n
}

fn rate(after: usize) -> ConfigCase {
    ConfigCase { after, facility: RATE, value: 25u32.to_le_bytes().to_vec() }
}

fn certify_synthetic(o: Options, plan: Plan) -> Result<Report, String> {
    synthetic_case(o, o, None, None, plan)
}

/// Runs `f` on its own thread; `None` when it has not returned within a minute.
fn within<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    within_for(Duration::from_secs(60), f)
}

fn within_for<T: Send + 'static>(limit: Duration, f: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || drop(tx.send(f())));
    rx.recv_timeout(limit).ok()
}

#[test]
fn within_gives_up_on_a_call_that_never_returns() {
    let (_keep, never) = mpsc::channel::<()>();
    let (done, returned) = mpsc::channel();
    std::thread::spawn(move || drop(done.send(within_for(Duration::from_millis(200), move || never.recv()))));
    assert!(matches!(returned.recv_timeout(Duration::from_secs(5)), Ok(None)), "WITHIN_MUST_BOUND_A_HUNG_CALL");
}

#[test]
fn today_b2_sources_pass_the_harness() {
    for outcome in [Committed, PartiallyApplied, Failed, EffectiveUnknown] {
        let o = synthetic(Some(outcome), None);
        let r = certify_synthetic(o, Plan { configs: vec![rate(20), rate(last_window(o))], ..Plan::default() });
        assert!(complete(&r), "synthetic, configuration {outcome:?}: {r:?}");
    }
    // A source that never ends, certified through stops.
    let endless = Options { windows: u64::MAX, ..synthetic(None, None) };
    let r = certify_synthetic(endless, Plan { stop_after: 120, ..Plan::default() });
    assert!(complete(&r), "synthetic, endless: {r:?}");

    let recordings = [
        ("across a wrap, ending in a partial word", [le(&sensor((1 << 34) - 64 * 40, 120, 4).0), vec![1, 2, 3]].concat()),
        ("time stepping back inside a packet", le(&[sensor(64 * 1000, 80, 4).0, sensor(64 * 990, 80, 4).0].concat())),
    ];
    for mode in [Mode::Freewheel, Mode::SensorTime] {
        let options = ReplayOptions { stream: StreamId(6), boot: BootId(60), sensor: "GenX320", window: 300, max_packet: 512, mode };
        // Exercise both modes here; exact pacing and Pending are checked with the virtual Pacer in replay.rs.
        let plan = Plan { poll: Duration::from_micros(200), ..Plan::default() };
        for (name, words) in &recordings {
            // An ordinary owned recording: the job owns it, and the replay and truth borrow it on the worker.
            let words = words.clone();
            let r = replay_case(&words, options, 0, plan.clone());
            assert!(complete(&r), "replay {mode:?}, {name}: {r:?}");
        }
    }
}

/// A stop before the first window ends that run only: the restart publishes every configured window, as a fresh
/// source of the next boot does.
#[test]
fn today_b2_restart_after_stop_runs_every_window() {
    let drain = |s: &mut Synthetic, opening| {
        let mut out = Vec::new();
        while let Ok(Poll::Packet(mut p)) = s.poll(Instant::now()) {
            if let Record::Clock { wrap_bits, reason } = p.record {
                if p.seq == 1 {
                    assert_eq!(reason, opening, "initial and restarted sources state different opening reasons");
                    // Compare all remaining fields and records with the fresh source after checking that difference.
                    p.record = Record::Clock { wrap_bits, reason: unievent_contract::ClockReason::Declared };
                }
            }
            out.push(format!("{p:?}"));
        }
        out
    };
    let o = Options::default();
    let mut s = Synthetic::new(o).unwrap();
    s.stop();
    let stopped = drain(&mut s, unievent_contract::ClockReason::Declared);
    s.restart().unwrap();
    let again = drain(&mut s, unievent_contract::ClockReason::Restart);
    let fresh = drain(&mut Synthetic::new(Options { boot: BootId(o.boot.0 + 1), ..o }).unwrap(), unievent_contract::ClockReason::Declared);
    assert!(stopped.len() < 5 && again == fresh, "stopped run {} packets; restarted {} packets, a fresh source {}", stopped.len(), again.len(), fresh.len());
}

/// The synthetic truth is pinned: its bytes (FNV-1a 64), decoded events and drop count for the default options with a
/// drop every 7th event, and a committed change to 25 events per window requested with 5 windows read.
#[test]
fn today_b2_ground_truth_fixture() {
    use unievent_backend::harness::Request;
    let o = synthetic(None, None);
    let requests = [Request { facility: RATE, value: 25u32.to_le_bytes().to_vec(), at: 5 }];
    let want = GroundTruth(o).expect(None, &requests).unwrap();
    let fnv = want.bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
    let got = (want.bytes.len(), fnv, want.decoded.len(), want.counters.clone(), want.configs.len());
    assert_eq!(got, (7208, 8_380_520_244_723_206_425, 592, vec![(1, 98)], 2), "the synthetic truth moved from its fixture");
}

#[test]
fn plant_b2_payload_altered() {
    // One bit of every payload flipped, lengths kept: only the truth's bytes show it.
    let r = certify_synthetic(synthetic(None, Some(Lie::Payload)), Plan::default());
    assert!(r.as_ref().is_err_and(|e| e.contains("payload bytes differ")), "{r:?}");
}

#[test]
fn plant_b2_configuration_ignored() {
    // Published as committed, never applied: the data stay at the old rate.
    let r = certify_synthetic(synthetic(None, Some(Lie::Config)), Plan { configs: vec![rate(20)], ..Plan::default() });
    assert!(r.as_ref().is_err_and(|e| e.contains("is not in the truth")), "{r:?}");
}

#[test]
fn plant_b2_restart_never_publishes() {
    let r = certify_synthetic(synthetic(None, Some(Lie::Restart)), Plan::default());
    assert!(r.as_ref().is_err_and(|e| e.contains("restarted: ended Ended, data false")), "{r:?}");
}

#[test]
fn plant_b2_terminal_window_omitted() {
    // A source one window short of the truth's configuration: its own records would shrink the expectation.
    let o = synthetic(None, None);
    let short = Options { windows: o.windows - 1, ..o };
    let r = synthetic_case(short, o, None, None, Plan::default());
    assert!(r.as_ref().is_err_and(|e| e.starts_with("uninterrupted run: decoded events")), "short: {r:?}");
}

#[test]
fn harness_detects_delayed_configuration() {
    // Every request applied one window late, labelled consistently: the request ledger places it, not the labels.
    let r = twisted(Twist::Delay, Plan { configs: vec![rate(20)], ..Plan::default() });
    assert!(r.as_ref().is_err_and(|e| e.contains("decoded event")), "delayed: {r:?}");
}

#[test]
fn plant_b2_stop_drops_acquired() {
    // On stop the source drops the RawPacket and Decoded records it had read, renumbering the rest.
    let r = twisted(Twist::StopDrops, Plan::default());
    assert!(r.as_ref().is_err_and(|e| e.starts_with("stop after") && e.contains("never published")), "stop drops: {r:?}");
}

#[test]
fn plant_b2_poll_blocks() {
    // The tenth poll never returns: the watchdog fails the run, the harness does not hang.
    let r = within(|| twisted(Twist::Block, Plan { budget: Duration::from_secs(2), ..Plan::default() }));
    assert!(r.as_ref().is_some_and(|r| r.as_ref().is_err_and(|e| e.contains("a poll is still running"))), "blocks: {r:?}");
}

#[test]
fn plant_b2_publishes_after_end() {
    // Ended when polled, until a stop after End makes it publish its End again.
    let r = twisted(Twist::Revive, Plan::default());
    assert!(r.as_ref().is_err_and(|e| e.contains("after End, stopped")), "revive: {r:?}");
}

#[test]
fn plant_b2_publishes_after_failure() {
    // A failed read is reported, then the source publishes on once the tap works again.
    let r = certify_synthetic(synthetic(None, Some(Lie::AfterFailure)), Plan::default());
    assert!(r.as_ref().is_err_and(|e| e.contains("after the failure published")), "after failure: {r:?}");
}

#[test]
fn plant_b2_case_never_reached() {
    let r = certify_synthetic(synthetic(None, None), Plan { configs: vec![rate(100_000)], ..Plan::default() });
    assert!(r.as_ref().is_err_and(|e| e.contains("never ran")), "unreached: {r:?}");
}

#[test]
fn plant_b2_stop_discards_read_ahead() {
    // A replay wrapper reads one packet ahead and on a stop discards a read-ahead RawPacket, renumbering through End.
    // The count it reported stands: the backend cannot set or lower it to the bytes it delivered.
    let words = [le(&sensor((1 << 34) - 64 * 40, 120, 4).0), vec![1, 2, 3]].concat();
    let o = ReplayOptions { stream: StreamId(6), boot: BootId(60), sensor: "GenX320", window: 300, max_packet: 512, mode: Mode::Freewheel };
    let r = replay_case(&words, o, 1, Plan::default());
    assert!(r.as_ref().is_err_and(|e| e.starts_with("stop after") && e.contains("carried of the truth's")), "read ahead: {r:?}");
}

#[test]
fn plant_b2_stop_blocks() {
    // The stop never returns: the whole-run deadline fails certification, the harness does not hang.
    let plan = Plan { budget: Duration::from_secs(20), ..Plan::default() };
    let r = within(|| twisted(Twist::StopBlocks, plan));
    assert!(r.as_ref().is_some_and(|r| r.as_ref().is_err_and(|e| e.contains(": stop after") && e.contains("whole-run deadline"))), "stop blocks: {r:?}");
}

/// The meter's count never falls: a report that would take it past `u64::MAX` is refused and counts nothing, in every
/// build profile (no overflow panic, no wrap), and an armed failure is judged on the same checked sum.
#[test]
fn today_b2_meter_overflow_refused() {
    let meter = Meter::default();
    let tap = meter.tap();
    meter.fail_at(10);
    let kind = |r: io::Result<()>| r.err().map(|e| e.kind());
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (kind(tap.read(8)), kind(tap.read(u64::MAX)), kind(tap.read(u64::MAX - 1)), kind(tap.read(3)), meter.units())
    }));
    let want = (None, Some(io::ErrorKind::InvalidInput), Some(io::ErrorKind::InvalidInput), Some(io::ErrorKind::BrokenPipe), 8);
    assert_eq!(r.ok(), Some(want), "the meter's count overflowed");
}

/// A job that completes after the whole-run deadline fails certification even when its result is waiting before the
/// harness looks again: the regression's zero budget with a job that returns at once.
#[test]
fn today_b2_late_completion_refused() {
    let late = process_probe(&[0, 255, 42], Plan { budget: Duration::ZERO, ..Plan::default() }, "certify_process_protocol_worker");
    let on_time = process_probe(&[0, 255, 42], Plan::default(), "certify_process_protocol_worker");
    assert!(late.as_ref().is_err_and(|e| e.contains("whole-run deadline")) && on_time.is_ok(), "late {late:?}, on time {on_time:?}");
}

#[test]
fn plant_b2_declaration_blocks() {
    // contract() never returns, or control() from its second call on: the whole-run deadline names the blocked call.
    let plan = Plan { budget: Duration::from_secs(2), ..Plan::default() };
    let r = within(move || [twisted(Twist::ContractBlocks, plan.clone()), twisted(Twist::ControlBlocks, plan)]);
    let named = |r: &Result<Report, String>, call: &str| r.as_ref().is_err_and(|e| e.starts_with(call) && e.contains("whole-run deadline"));
    assert!(r.as_ref().is_some_and(|[a, b]| named(a, "declaration: contract()") && named(b, "uninterrupted run: control()")), "declaration blocks: {r:?}");
}

/// A failure armed before acquisition: Clock is published, the first raw poll fails, and a declared origin is not
/// resumed in the failed boot, which publishes nothing more.
#[test]
fn today_b2_replay_resume_refused_after_failure() {
    let words = le(&sensor(64 * 1000, 80, 4).0);
    let o = ReplayOptions { stream: StreamId(6), boot: BootId(60), sensor: "GenX320", window: 300, max_packet: 512, mode: Mode::Freewheel };
    let meter = Meter::default();
    meter.fail_at(0);
    let mut r = Replay::open(&words, o).unwrap().tapped(meter.tap());
    let origin = r.origins()[0];
    let (clock, failed) = (matches!(r.poll(Instant::now()), Ok(Poll::Packet(_))), r.poll(Instant::now()).is_err());
    let resumed = r.resume(&origin);
    let published = matches!(r.poll(Instant::now()), Ok(Poll::Packet(_)));
    assert!(clock && failed && resumed == Err(OpenError::Failed) && !published, "resume after failure: {resumed:?}, published {published}");
}

/// Admission validates an in-process packet itself: one that breaks a single-packet rule is refused, never admitted,
/// and changes nothing: refused twice, then corrected at the same seq, it is admitted.
#[test]
fn today_b2_admission_refuses_invalid_packet() {
    let mut s = Synthetic::new(Options::default()).unwrap();
    let decl = s.contract();
    let Ok(Poll::Packet(p)) = s.poll(Instant::now()) else { panic!("no first packet") };
    let bad = Packet { ticks: Some((5, 1)), ..p };
    let (good, refused) = (Admission::new(&decl).admit(&p), Admission::new(&decl).admit(&bad));
    assert!(good == Verdict::Admitted { lost: None, bytes: None } && matches!(refused, Verdict::Refused(Violation::Invalid(_))), "admitted {good:?}, invalid {refused:?}");
    let mut a = Admission::new(&decl);
    let again = [a.admit(&bad), a.admit(&bad), a.admit(&p)];
    let invalid = |v: &Verdict| matches!(v, Verdict::Refused(Violation::Invalid(_)));
    assert!(invalid(&again[0]) && invalid(&again[1]) && again[2] == good, "invalid twice, then corrected: {again:?}");

    use unievent_contract::{Config, Coverage, Entries, Evidence, Extension, Extensions, Progress, Trigger, WireError};
    use unievent_core::{Certainty, ClockEpochId, ConfigEpochId, ConfigRef, EventCD, Unit};
    use WireError::BadField as Field;
    let evidence = |counter, cause, value, saturated, wrapped| Evidence { counter, cause, unit: Unit::Events, value, saturated, wrapped };
    let zero_id = [evidence(0, 1, Some(0), false, false)];
    let zero_cause = [evidence(1, 0, Some(0), false, false)];
    let duplicate = [evidence(1, 1, Some(0), false, false); 2];
    let absent_sat = [evidence(1, 1, None, true, false)];
    let absent_wrap = [evidence(1, 1, None, false, true)];
    let unknown = [Extension { kind: 77, critical: true, body: &[] }];
    let zero_ext = [Extension { kind: 0, critical: false, body: &[] }];
    let offset = 0u64.to_le_bytes();
    let overflow = u64::MAX.to_le_bytes();
    let off = Extension { kind: Extension::SOURCE_OFFSET, critical: false, body: &offset };
    let short_offset = [Extension { body: &[0], ..off }];
    let dup_offset = [off, off];
    let critical_offset = [Extension { critical: true, ..off }];
    let overflow_offset = [Extension { body: &overflow, ..off }];
    let aux_offset = [off];
    let event = [EventCD { x: 0, y: 0, p: 0, t: 10 }];
    let negative = [EventCD { t: -1, ..event[0] }];
    let trigger = [Trigger { t: 10, id: 0, value: true }];
    let cfg = Config { requested: &[], validated: &[], attempted: b"x", effective: b"y", outcome: Committed, confidence: Certainty::Exact };
    let tr = ConfigRef::Transition(ConfigEpochId(1));
    let conf = ConfigRef::Confirmed(ConfigEpochId(1));
    // Raw-only malformed tags, padding and reserved bytes cannot be represented by Packet's typed fields;
    // fixtures::mutations_with_valid_crc covers those wire rules. Every typed single-packet rule reaches admit here.
    let cases = [
        (Packet { seq: 0, ..p }, Field("seq")),
        (Packet { clock_epoch: ClockEpochId(0), ..p }, Field("clock_epoch")),
        (Packet { tick_hz: 0, ..p }, Field("clock_epoch")),
        (Packet { ticks: Some((5, 1)), ..p }, Field("ticks")),
        (Packet { clock_epoch: ClockEpochId(0), tick_hz: 0, ticks: Some((1, 5)), ..p }, Field("ticks")),
        (Packet { coverage: Coverage::Header, ..p }, Field("coverage")),
        (Packet { config: ConfigRef::Confirmed(ConfigEpochId(0)), ..p }, Field("config")),
        (Packet { evidence: Entries::from(&zero_id[..]), ..p }, Field("evidence")),
        (Packet { evidence: Entries::from(&zero_cause[..]), ..p }, Field("evidence")),
        (Packet { evidence: Entries::from(&duplicate[..]), ..p }, Field("evidence")),
        (Packet { evidence: Entries::from(&absent_sat[..]), ..p }, Field("evidence")),
        (Packet { evidence: Entries::from(&absent_wrap[..]), ..p }, Field("evidence")),
        (Packet { extensions: Extensions::from(&unknown[..]), ..p }, WireError::UnknownCritical(77)),
        (Packet { extensions: Extensions::from(&zero_ext[..]), ..p }, Field("extension")),
        (Packet { record: Record::RawPacket(b"x"), extensions: Extensions::from(&short_offset[..]), ..p }, Field("extension")),
        (Packet { record: Record::RawPacket(b"x"), extensions: Extensions::from(&dup_offset[..]), ..p }, Field("extension")),
        (Packet { record: Record::RawPacket(b"x"), extensions: Extensions::from(&critical_offset[..]), ..p }, Field("extension")),
        (Packet { record: Record::RawPacket(b"x"), extensions: Extensions::from(&overflow_offset[..]), ..p }, Field("extension")),
        (Packet { record: Record::Aux { channel: 1, data: &[] }, extensions: Extensions::from(&aux_offset[..]), ..p }, Field("extension")),
        (Packet { record: Record::Decoded((&negative[..]).into()), ..p }, Field("event")),
        (Packet { record: Record::Decoded((&event[..]).into()), ticks: Some((11, 12)), ..p }, Field("span")),
        (Packet { record: Record::Decoded((&event[..]).into()), clock_epoch: ClockEpochId(0), tick_hz: 0, ticks: None, ..p }, Field("clock")),
        (Packet { record: Record::Trigger((&trigger[..]).into()), ticks: Some((11, 12)), ..p }, Field("span")),
        (Packet { record: Record::Trigger((&trigger[..]).into()), clock_epoch: ClockEpochId(0), tick_hz: 0, ticks: None, ..p }, Field("clock")),
        (Packet { record: Record::Progress(Progress::Watermark { tick: 1, lateness: 0 }), clock_epoch: ClockEpochId(0), tick_hz: 0, ticks: None, ..p }, Field("clock")),
        (Packet { record: Record::Aux { channel: 0, data: &[] }, ..p }, Field("channel")),
        (Packet { record: Record::Config(cfg), config: tr, ..p }, Field("config")),
        (Packet { record: Record::Config(Config { outcome: PartiallyApplied, ..cfg }), config: conf, ..p }, Field("config")),
        (Packet { record: Record::Config(Config { outcome: EffectiveUnknown, ..cfg }), config: tr, ..p }, Field("confidence")),
        (Packet { record: Record::Config(Config { outcome: EffectiveUnknown, confidence: Certainty::Unknown, ..cfg }), config: tr, ..p }, Field("effective")),
        (Packet { record: Record::Config(Config { outcome: Failed, ..cfg }), config: tr, ..p }, Field("config")),
        (Packet { record: Record::Config(cfg), config: ConfigRef::Confirmed(ConfigEpochId(0)), ..p }, Field("config")),
        (Packet { record: Record::Clock { wrap_bits: 0, reason: unievent_contract::ClockReason::Declared }, ..p }, Field("wrap_bits")),
        (Packet { record: Record::Clock { wrap_bits: 65, reason: unievent_contract::ClockReason::Declared }, ..p }, Field("wrap_bits")),
        (Packet { record: Record::Clock { wrap_bits: 34, reason: unievent_contract::ClockReason::Declared }, clock_epoch: ClockEpochId(0), tick_hz: 0, ticks: None, ..p }, Field("clock_epoch")),
        (Packet { record: Record::End { last_committed_seq: p.seq, tail: unievent_contract::Tail::Complete }, ..p }, Field("last_committed_seq")),
    ];
    let mut wrong = Vec::new();
    for (index, (bad, expected)) in cases.iter().enumerate() {
        let mut a = Admission::new(&decl);
        let before = a.state();
        let want = Verdict::Refused(Violation::Invalid(*expected));
        let first = a.admit(bad);
        let second = a.admit(bad);
        let unchanged = a.state() == before;
        let corrected = a.admit(&p);
        if first != want || second != want || !unchanged || corrected != good {
            wrong.push((index, *expected, first, second, unchanged, corrected));
        }
    }
    assert!(wrong.is_empty(), "admission shape matrix: {wrong:?}");

}

/// The EVT 2.1 encoder both truths and the synthetic source share, checked outside the truth: against words built by
/// hand from the format's layout (a two-event vector, a TIME_HIGH step, a 2^34 us wrap), by the committed decoder's
/// round trip of the synthetic truth, and the frame encoder against the contract's raw.bin fixture.
#[test]
fn today_b2_encoder_vectors() {
    let wrap: u64 = 1 << 34;
    let ev = [(1, 2, 1, 100), (3, 2, 1, 100), (40, 5, 0, 200), (7, 9, 1, wrap + 5)];
    let batch = EventBatch::from_columns(
        ev.iter().map(|e| e.0).collect(),
        ev.iter().map(|e| e.1).collect(),
        ev.iter().map(|e| e.3 as i64).collect(),
        ev.iter().map(|e| e.2).collect(),
        Geometry::new(320, 320),
    )
    .unwrap();
    let hand = le(&[th(100), cd(0, 2, 1, 100, 0b1010), th(200), cd(32, 5, 0, 200, 1 << 8), th(wrap - 64), th(0), th(wrap), cd(0, 9, 1, wrap + 5, 1 << 7)]);
    assert_eq!(encode_evt21(&batch.as_slice(), WordOrder::Native).unwrap(), hand, "the encoder differs from the hand-built words");

    let want = GroundTruth(synthetic(None, None)).expect(None, &[]).unwrap();
    let mut got = Events::default();
    Evt21Decoder::new().with_time_base(TimeBase::Absolute).decode(&want.bytes, &mut got);
    let mut truth: Vec<Ev> = want.decoded.iter().map(|e| (e.x, e.y, e.p as u8, e.t)).collect();
    (got.0.sort(), truth.sort());
    assert!(got.0 == truth && !truth.is_empty(), "decoding the truth's bytes gives {} events, the truth {}", got.0.len(), truth.len());

    let raw: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../unievent-contract/fixtures/raw.bin"));
    let p = Packet::decode(raw).unwrap();
    let mut f = Vec::new();
    let same = framed(&mut f, &p).is_ok_and(|q| q == p);
    let mut current = raw.to_vec();
    current[15] = 1; // Explicit v1.0 -> v1.1 upgrade; all remaining source bytes and fields stay equal.
    let n = current.len() - 4;
    let crc = Packet::sealing_crc(&current[..n]).unwrap();
    current[n..].copy_from_slice(&crc.to_le_bytes());
    assert!(same && f == current, "framing raw.bin's packet gives {f:?}");
}

/// A defect a wrapper plants around a correct source.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Twist {
    /// A rate request reaches the source only at the next window's start.
    Delay,
    /// After a stop, RawPacket and Decoded records are dropped and the rest renumbered.
    StopDrops,
    /// The tenth poll blocks.
    Block,
    /// A stop after End publishes the last frame again.
    Revive,
    /// A stop never returns.
    StopBlocks,
    /// contract() never returns.
    ContractBlocks,
    /// control() never returns from its second call on.
    ControlBlocks,
}

/// The wrapper's control: a delayed rate request waits here until the next window.
struct Held {
    inner: Arc<dyn Control>,
    held: Mutex<Option<Vec<u8>>>,
    closed: Mutex<bool>,
    delay: bool,
}

impl Control for Held {
    fn configure(&self, facility: &str, value: &[u8]) -> Result<(), ConfigError> {
        if !self.delay || facility != RATE || *self.closed.lock().unwrap() {
            return self.inner.configure(facility, value);
        }
        *self.held.lock().unwrap() = Some(value.to_vec());
        Ok(())
    }
}

struct Twisted<B> {
    inner: B,
    twist: Twist,
    ctl: Arc<Held>,
    frame: Vec<u8>,
    seen: u64,
    skipped: u64,
    stopped: bool,
    ended: bool,
    revive: bool,
    controls: AtomicUsize,
    expire: Option<Arc<AtomicBool>>,
}

impl<'d, B: Backend<'d>> Twisted<B> {
    fn new(inner: B, twist: Twist) -> Self {
        let ctl = Arc::new(Held { inner: inner.control(), held: Mutex::new(None), closed: Mutex::new(false), delay: twist == Twist::Delay });
        Twisted { inner, twist, ctl, frame: Vec::new(), seen: 0, skipped: 0, stopped: false, ended: false, revive: false, controls: AtomicUsize::new(0), expire: None }
    }
}

impl<'d, B: Backend<'d>> Backend<'d> for Twisted<B> {
    fn contract(&self) -> BackendContract<'d> {
        if self.twist == Twist::ContractBlocks { self.expire.as_ref().unwrap().store(true, Ordering::SeqCst); }
        while self.twist == Twist::ContractBlocks {
            std::thread::sleep(Duration::from_secs(3600));
        }
        self.inner.contract()
    }
    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
        if self.twist == Twist::Block && self.seen >= 10 {
            self.expire.as_ref().unwrap().store(true, Ordering::SeqCst);
            loop {
                std::thread::sleep(Duration::from_secs(3600));
            }
        }
        if !std::mem::take(&mut self.revive) {
            let mut frame = Vec::new();
            loop {
                let p = match self.inner.poll(deadline)? {
                    Poll::Packet(p) => p,
                    Poll::Pending => return Ok(Poll::Pending),
                    Poll::Ended => return Ok(Poll::Ended),
                };
                if let Some(v) = matches!(p.record, Record::Aux { .. }).then(|| self.ctl.held.lock().unwrap().take()).flatten() {
                    self.ctl.inner.configure(RATE, &v).map_err(|e| io::Error::other(format!("{e:?}")))?;
                }
                if matches!(p.record, Record::End { .. }) {
                    (self.ended, *self.ctl.closed.lock().unwrap()) = (true, true);
                }
                if self.twist == Twist::StopDrops && self.stopped && matches!(p.record, Record::RawPacket(_) | Record::Decoded(_)) {
                    self.skipped += 1;
                    continue;
                }
                let record = match p.record {
                    Record::End { last_committed_seq, tail } => Record::End { last_committed_seq: last_committed_seq - self.skipped, tail },
                    r => r,
                };
                framed(&mut frame, &Packet { seq: p.seq - self.skipped, record, ..p })?;
                break;
            }
            self.frame = frame;
        }
        self.seen += 1;
        Packet::decode(&self.frame).map(Poll::Packet).map_err(|e| io::Error::other(format!("{e:?}")))
    }
    fn control(&self) -> Arc<dyn Control> {
        while self.twist == Twist::ControlBlocks && self.controls.fetch_add(1, Ordering::Relaxed) > 0 {
            self.expire.as_ref().unwrap().store(true, Ordering::SeqCst);
            std::thread::sleep(Duration::from_secs(3600));
        }
        self.ctl.clone()
    }
    fn stop(&mut self) {
        while self.twist == Twist::StopBlocks {
            self.expire.as_ref().unwrap().store(true, Ordering::SeqCst);
            std::thread::sleep(Duration::from_secs(3600));
        }
        *self.ctl.closed.lock().unwrap() = true;
        (self.stopped, self.revive) = (true, self.twist == Twist::Revive && self.ended);
        self.inner.stop()
    }
    fn restart(&mut self) -> io::Result<()> {
        (self.seen, self.skipped, self.stopped, self.ended, self.revive) = (0, 0, false, false, false);
        *self.ctl.closed.lock().unwrap() = false;
        self.inner.restart()
    }
}

fn twisted(twist: Twist, plan: Plan) -> Result<Report, String> {
    let o = synthetic(None, None);
    synthetic_case(o, o, Some(twist), None, plan)
}

/// Reads one packet ahead of the harness; on a stop it discards a read-ahead RawPacket and renumbers the rest.
struct Ahead<B> {
    inner: B,
    ahead: Option<Vec<u8>>,
    frame: Vec<u8>,
    skipped: u64,
}

impl<'d, B: Backend<'d>> Ahead<B> {
    fn new(inner: B) -> Self {
        Ahead { inner, ahead: None, frame: Vec::new(), skipped: 0 }
    }
    fn fetch(&mut self, deadline: Instant) -> io::Result<Option<Vec<u8>>> {
        let mut f = Vec::new();
        if let Poll::Packet(p) = self.inner.poll(deadline)? {
            framed(&mut f, &p)?;
            return Ok(Some(f));
        }
        Ok(None)
    }
}

impl<'d, B: Backend<'d>> Backend<'d> for Ahead<B> {
    fn contract(&self) -> BackendContract<'d> {
        self.inner.contract()
    }
    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
        if self.ahead.is_none() {
            self.ahead = self.fetch(deadline)?;
        }
        let Some(cur) = self.ahead.take() else { return Ok(Poll::Ended) };
        self.ahead = self.fetch(deadline)?;
        let p = Packet::decode(&cur).map_err(|e| io::Error::other(format!("{e:?}")))?;
        let record = match p.record {
            Record::End { last_committed_seq, tail } => Record::End { last_committed_seq: last_committed_seq - self.skipped, tail },
            r => r,
        };
        framed(&mut self.frame, &Packet { seq: p.seq - self.skipped, record, ..p })?;
        Packet::decode(&self.frame).map(Poll::Packet).map_err(|e| io::Error::other(format!("{e:?}")))
    }
    fn control(&self) -> Arc<dyn Control> {
        self.inner.control()
    }
    fn stop(&mut self) {
        if self.ahead.as_ref().is_some_and(|f| matches!(Packet::decode(f).map(|p| p.record), Ok(Record::RawPacket(_)))) {
            (self.ahead, self.skipped) = (None, self.skipped + 1);
        }
        self.inner.stop()
    }
    fn restart(&mut self) -> io::Result<()> {
        (self.ahead, self.skipped) = (None, 0);
        self.inner.restart()
    }
}

// ---- B5: the genx320 backend, offline: the fake device layer serving a real GenX320 recording ----
//
// `hand_wave2_slice.raw` is 96 KiB of the payload of a GenX320 recording made on the Pi 5 (hand_wave2.raw, sha256
// 0ad9e9b6...f638f5, payload bytes 16 MiB to 16 MiB + 96 KiB, its RAW header kept), read through the replay
// backend's `raw_payload` and cut into marker-closed frames as the receiver delivers them.

use unievent_backend::harness::{Counted, Delivered, Expected, Request, Stimulus};
use unievent_backend_genx320::fake::{cut, FakeDevice, FakeFaults, FrameTruth, Recorded};
use unievent_backend_genx320::{tx, Genx320, Options as GenxOptions};
use unievent_session::{Builder, Config as SessionConfig, Item, Lane, Policy, Reason, Tail as SessionTail};

const SLICE: &[u8] = include_bytes!("../../unievent-backend-genx320/fixtures/hand_wave2_slice.raw");

fn genx_frames(max_words: usize) -> Arc<[Recorded]> {
    let payload = unievent_backend_replay::raw_payload(SLICE).expect("the fixture is an EVT 2.1 RAW file");
    cut(payload, 5, max_words, |_| 4000).into()
}

/// The fake device's registers as a Config record carries them (the test's own encoding of the record layout).
fn regs_image(fields: &[(u16, u32)]) -> Vec<u8> {
    fields.iter().flat_map(|(r, v)| [r.to_le_bytes().to_vec(), v.to_le_bytes().to_vec()].concat()).collect()
}

/// What genx320 over the fake device must carry: the frames' bytes and ticks, and per request the outcome the fake
/// leaves (it applies every write): the STC block as OpenEB's sequence sets it, read back.
struct GenxTruth(FrameTruth);

impl Truth for GenxTruth {
    fn expect(&self, units: Option<u64>, requests: &[Request]) -> Result<Expected, String> {
        let mut e = self.0.frames(units)?;
        for r in requests {
            // A request is started before the next frame is taken, never once the source is stopping.
            if units.is_some_and(|u| u <= r.at) {
                e.configs.push((Failed, Vec::new()));
                continue;
            }
            let fields: Vec<(u16, u32)> = match (r.facility, &r.value[..]) {
                (tx::STC, b"stc_cut_trail") => vec![(0xD000, 1), (0xD008, 1 | 10_000 << 1), (0xD00C, 0), (0xD010, 12 | 5 << 5 | 1 << 16), (0xD0C0, 59 << 12)],
                (tx::STC_MS, v) if v == 20u32.to_le_bytes() => vec![(0xD000, 0b101)],
                other => return Err(format!("no prediction for {other:?}")),
            };
            e.configs.push((Committed, regs_image(&fields)));
        }
        Ok(e)
    }
}

#[test]
fn today_b5_genx320_harness_offline() {
    // genx320 over the fake device passes the B2 harness on real GenX320 frames: every packet validated and admitted
    // as published and through the wire, payload and tick spans against the frames, a filter change and a threshold
    // change each committed, also with a stop right after the request, every frame fault, stop and read failure.
    let frames = genx_frames(128);
    let plan = Plan {
        configs: vec![
            ConfigCase { after: 6, facility: tx::STC, value: b"stc_cut_trail".to_vec() },
            ConfigCase { after: 40, facility: tx::STC_MS, value: 20u32.to_le_bytes().to_vec() },
        ],
        ..Plan::default()
    };
    let job = frames.clone();
    if certify_worker_selected("today_b5_genx320_harness_offline") {
        certify_frozen_worker(move |c, _| {
            c.check(|tap: Tap| Genx320::new(Counted::new(FakeDevice::new(job.clone(), FakeFaults::default()), tap), GenxOptions::default()).unwrap(), &GenxTruth(FrameTruth(job.clone())))
        });
    }
    let r = process_probe(&[], plan, "today_b5_genx320_harness_offline");
    assert!(complete(&r) && r.as_ref().is_ok_and(|n| n.packets > frames.len()), "genx320 offline: {r:?}");
}

#[test]
fn today_b5_stimulus_counted_at_adapter() {
    // The harness's adapter counts every byte the device hands across, end-of-frame markers included, while the
    // backend publishes the frames' sensor words; a unit whose count fails is never handed to the backend.
    let frames = genx_frames(128);
    let handed: u64 = frames.iter().map(|f| f.0.len() as u64).sum();
    let words = FrameTruth(frames.clone()).frames(None).unwrap().bytes.len() as u64;
    let meter = Meter::default();
    let mut b = Genx320::new(Counted::new(FakeDevice::new(frames.clone(), FakeFaults::default()), meter.tap()), GenxOptions::default()).unwrap();
    let mut published = 0u64;
    while let Ok(Poll::Packet(p)) = b.poll(Instant::now() + Duration::from_secs(1)) {
        if let Record::RawPacket(r) = p.record {
            published += r.len() as u64;
        }
    }
    let refusing = Meter::default();
    refusing.fail_at(0);
    let mut c = Counted::new(FakeDevice::new(frames.clone(), FakeFaults::default()), refusing.tap());
    let refused = c.advance(Instant::now()).is_err() && c.held().is_none() && refusing.units() == 0;
    let then = matches!(c.advance(Instant::now()), Ok(Delivered::Unit)) && c.held().is_some();
    assert!(meter.units() == handed && published == words && words < handed && refused && then, "counted {} of {handed}, published {published} of {words}, refused {refused}, then {then}", meter.units());
}

/// Marks the actual fault boundary inside advance, before the device reports loss or starts its first silent wait.
struct SignaledLoss {
    inner: FakeDevice,
    delivered: usize,
    fault_at: usize,
    signal: Option<mpsc::Sender<Instant>>,
    time: Arc<Mutex<Instant>>,
    fault_calls: u8,
}

impl Stimulus for SignaledLoss {
    type Meta = unievent_capture::FrameMeta;
    fn advance(&mut self, deadline: Instant) -> io::Result<Delivered> {
        if self.delivered == self.fault_at {
            self.fault_calls += 1;
            // If the injected silence expiry was ignored, terminate the finite fixture through a real failure.
            // The verdict then reaches the registered source-ended assertion instead of relying on a runner timeout.
            if self.fault_calls > 1 { return Err(io::Error::other("silence expiry was ignored")); }
            if let Some(signal) = self.signal.take() {
                *self.time.lock().unwrap() += Duration::from_nanos(1);
                signal.send(Instant::now()).unwrap();
            }
        }
        let result = self.inner.advance(deadline)?;
        self.delivered += (result == Delivered::Unit) as usize;
        Ok(result)
    }
    fn held(&self) -> Option<(&[u8], Self::Meta)> { self.inner.held() }
}

impl unievent_backend_genx320::device::Ops for SignaledLoss {
    fn restart(&mut self) -> io::Result<()> { self.inner.restart() }
    fn halt(&mut self) { self.inner.halt() }
    fn now_us(&mut self) -> i64 { self.inner.now_us() }
    fn read(&mut self, register: u16) -> io::Result<u32> { self.inner.read(register) }
    fn write(&mut self, register: u16, value: u32) -> io::Result<()> { self.inner.write(register, value) }
    fn guarantees(&mut self) -> unievent_capture::SourceGuarantees { self.inner.guarantees() }
}

#[test]
fn today_b5_device_loss_uncertain_tail() {
    // Observe session health from the actual device fault; queued lane deliveries are not the starting clock.
    for faults in [FakeFaults { stall_after: Some(40), ..FakeFaults::default() }, FakeFaults { vanish_after: Some(40), ..FakeFaults::default() }] {
        let (signal, boundary) = mpsc::channel();
        let now = Instant::now();
        let time = Arc::new(Mutex::new(now));
        let device = SignaledLoss { inner: FakeDevice::new(genx_frames(128), faults), delivered: 0, fault_at: 40, signal: Some(signal), time: time.clone(), fault_calls: 0 };
        let observed = time.clone();
        let b = Genx320::new(device, GenxOptions { silence: Duration::ZERO, ..GenxOptions::default() }).unwrap().with_clock(Arc::new(move || *observed.lock().unwrap()));
        let mut builder = Builder::new(SessionConfig::default()).unwrap();
        builder.clock(Arc::new(move || now));
        let lane = builder.subscribe("viewer", Lane { credits: 64, control: 8, policy: Policy::Required { fail: false } }).unwrap();
        let s = builder.start(b);
        let mut ended = None;
        while let Ok(item) = lane.recv(Duration::from_secs(60)) {
            if let Item::Ended(reason) = item {
                ended = Some(reason);
                break;
            }
        }
        boundary.recv().expect("device reached the loss boundary");
        let health = loop {
            let health = s.health();
            if health.tail != SessionTail::Running { break health; }
            std::thread::yield_now();
        };
        let tail = s.finish(Duration::from_secs(5)).map(|h| (h.tail, h.source_lost)).map_err(|s| s.0.tail);
        // The source says why it ended early: the lane ends SourceFailed, never a quiet SourceEnded.
        let why = if faults.stall_after.is_some() { "the device went silent" } else { "the device was lost" };
        let early = matches!(&ended, Some(Reason::SourceFailed(e)) if e.starts_with(why));
        assert!(early && matches!(health.tail, SessionTail::Uncertain { .. }) && matches!(tail, Ok((SessionTail::Uncertain { .. }, 0))), "SESSION_EARLY_END_MUST_FAIL {faults:?}: health after fault publication {health:?}, ended {ended:?}, tail {tail:?}");
    }
}

/// The ticks of every event in `bytes` decoded from byte 0 in `parts`, the decoder's time base cleared before each
/// part flagged.
fn ticks_of(parts: &[(&[u8], bool)]) -> Vec<u64> {
    struct Ticks(Vec<u64>);
    impl unievent_core::Sink for Ticks {
        fn cd_vector(&mut self, _x0: u16, _y: u16, _p: u8, t: unievent_core::Timestamp, _mask: u32) {
            self.0.push(t as u64);
        }
        fn trigger(&mut self, t: unievent_core::Timestamp, _id: u8, _value: bool) {
            self.0.push(t as u64);
        }
        fn others(&mut self, t: unievent_core::Timestamp, _: u16, _: u32) {
            self.0.push(t as u64);
        }
        fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
        fn flush(&mut self) {}
    }
    let (mut d, mut s) = (Evt21Decoder::new().with_time_base(TimeBase::Absolute), Ticks(Vec::new()));
    for &(bytes, clear) in parts {
        if clear {
            d.gap();
        }
        d.decode(bytes, &mut s);
    }
    s.0
}

#[test]
fn today_b5_capture_gap_reaches_subscribers() {
    // Regression: a frame lost by the receiver (its sequence number skipped) or dropped by the host. The capture clears
    // its decoder's time base at the next frame; the packets announce it before that frame's bytes, so a subscriber
    // decoding the published bytes with `Follow` finds exactly the ticks of the frames decoded with the clear at that
    // boundary. Without the clear the post-gap words land at stale time (checked, so the fixture can tell).
    use unievent_backend_genx320::{Follow, COUNTERS, SEQUENCE_GAP};
    let frames = genx_frames(128);
    let own = |f: &Recorded| f.0[..f.0.len() - 8].to_vec();
    let (mut bad, mut telling) = (Vec::new(), 0);
    for (k, lose) in [(10, true), (25, true), (40, false), (55, false)] {
        let (faults, o) = if lose {
            (FakeFaults { lose: Some(k), ..FakeFaults::default() }, GenxOptions::default())
        } else {
            (FakeFaults::default(), GenxOptions { inject: unievent_capture::Injection { drop_frame: Some(k as u64), ..Default::default() }, ..GenxOptions::default() })
        };
        let mut b = Genx320::new(FakeDevice::new(frames.clone(), faults), o).unwrap();
        let declared = b.contract().observation.counters.len() == COUNTERS.len();
        let (mut d, mut follow, mut got, mut gaps) = (Evt21Decoder::new().with_time_base(TimeBase::Absolute), Follow::default(), Vec::new(), None);
        struct Ticks<'a>(&'a mut Vec<u64>);
        impl unievent_core::Sink for Ticks<'_> {
            fn cd_vector(&mut self, _x0: u16, _y: u16, _p: u8, t: unievent_core::Timestamp, _mask: u32) {
                self.0.push(t as u64);
            }
            fn trigger(&mut self, t: unievent_core::Timestamp, _id: u8, _value: bool) {
                self.0.push(t as u64);
            }
            fn others(&mut self, t: unievent_core::Timestamp, _: u16, _: u32) {
                self.0.push(t as u64);
            }
            fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
            fn flush(&mut self) {}
        }
        while let Ok(Poll::Packet(p)) = b.poll(Instant::now() + Duration::from_secs(1)) {
            follow.before(&p, &mut d);
            gaps = p.evidence.iter().filter(|e| e.counter == SEQUENCE_GAP).last().map_or(gaps, |e| e.value);
            if let Record::RawPacket(bytes) = p.record {
                d.decode(bytes, &mut Ticks(&mut got));
            }
        }
        let kept: Vec<Vec<u8>> = frames.iter().enumerate().filter(|(i, _)| *i != k).map(|(_, f)| own(f)).collect();
        let parts = |clear: bool| -> Vec<(&[u8], bool)> { kept.iter().enumerate().map(|(i, f)| (&f[..], clear && i == k)).collect() };
        let want = ticks_of(&parts(true));
        telling += (ticks_of(&parts(false)) != want) as usize;
        if !(declared && got == want && gaps == Some(lose as u64)) {
            bad.push((k, lose, declared, got.len(), want.len(), gaps));
        }
    }
    assert!(bad.is_empty() && telling > 0, "differ (frame, lost by the receiver, counters declared, ticks got, ticks want, gap reading): {bad:?}; telling cases {telling}");
}

/// What genx320 over `padded` frames must carry: the bytes of `own`, each frame's at its construction boundary, and
/// their ticks; counted in the padded frames' lengths. Everything after a frame's own bytes is withheld and announced:
/// no zero tail is declared unwritten, so all of it may be the sensor's.
struct Padded {
    padded: Arc<[Recorded]>,
    own: Vec<Vec<u8>>,
}

impl Truth for Padded {
    fn expect(&self, units: Option<u64>, requests: &[Request]) -> Result<Expected, String> {
        if let Some(r) = requests.first() {
            return Err(format!("no prediction for {:?}", r.facility));
        }
        let (mut counted, mut bytes, mut withheld) = (0u64, Vec::new(), 0u64);
        for (f, own) in self.padded.iter().zip(&self.own) {
            if units.is_some_and(|u| counted >= u) {
                break;
            }
            counted += f.0.len() as u64;
            bytes.extend_from_slice(own);
            withheld += (f.0.len() - own.len()) as u64;
        }
        if units.is_some_and(|u| u != counted) {
            return Err(format!("{units:?} bytes counted, not a whole number of frames"));
        }
        let counters = if withheld > 0 { vec![(unievent_backend_genx320::WITHHELD_BYTES, withheld)] } else { Vec::new() };
        Ok(Expected { ticks: unievent_backend_genx320::fake::word_ticks(&bytes), bytes, withheld, counters, ..Expected::default() })
    }
}

#[test]
fn today_b5_padded_buffers_extracted() {
    // Regression: real buffers hold stale bytes of their earlier use after the end-of-frame marker. Each frame from
    // the 41st on carries, after its marker, the whole buffer of a frame at least 40 back that holds a TIME_HIGH
    // (older sensor time, as a reused DMA buffer holds); the boundary is known by construction. genx320 passes the
    // harness against that boundary, announcing every byte after it, and FrameTruth, which the live checks use, finds
    // the same bytes.
    let frames = genx_frames(128);
    let own: Vec<Vec<u8>> = frames.iter().map(|f| f.0[..f.0.len() - 8].to_vec()).collect();
    // The stale buffer holds a TIME_HIGH older than the frame, which is what lets content tell stale from a cut frame.
    let timed = |f: &Recorded| f.0.chunks_exact(8).any(|w| u64::from_le_bytes(w.try_into().unwrap()) >> 60 == 0x8);
    let stale = |i: usize| (0..=i.checked_sub(40)?).rev().find(|&j| timed(&frames[j]));
    let padded: Arc<[Recorded]> = frames.iter().enumerate().map(|(i, f)| stale(i).map_or_else(|| f.clone(), |j| ([f.0.clone(), frames[j].0.clone()].concat(), f.1))).collect();
    let n_padded = padded.iter().zip(frames.iter()).filter(|(p, f)| p.0.len() > f.0.len()).count();
    let truth_bytes = FrameTruth(padded.clone()).frames(None).map(|e| e.bytes);
    let oracle = own.concat();
    let job = padded.clone();
    if certify_worker_selected("today_b5_padded_buffers_extracted") {
        certify_frozen_worker(move |c, _| {
            c.check(|tap: Tap| Genx320::new(Counted::new(FakeDevice::new(job.clone(), FakeFaults::default()), tap), GenxOptions::default()).unwrap(), &Padded { padded: job.clone(), own: own.clone() })
        });
    }
    let r = process_probe(&[], Plan::default(), "today_b5_padded_buffers_extracted");
    let same = truth_bytes.as_ref().is_ok_and(|b| *b == oracle);
    // A stale buffer without a TIME_HIGH cannot be told from the frame's own data either: genx320 publishes none of
    // it. Every tick a decoder finds in the published bytes from byte 0 lies in the span of its packet, where the packet
    // claims one.
    let untimed = frames.iter().position(|f| !timed(f)).expect("a frame without a TIME_HIGH");
    let blind: Arc<[Recorded]> = frames.iter().enumerate().map(|(i, f)| if i > untimed { ([f.0.clone(), frames[untimed].0.clone()].concat(), f.1) } else { f.clone() }).collect();
    let mut b = Genx320::new(FakeDevice::new(blind, FakeFaults::default()), GenxOptions::default()).unwrap();
    let (mut bytes, mut spans) = (Vec::new(), Vec::new());
    while let Ok(Poll::Packet(p)) = b.poll(Instant::now() + Duration::from_secs(1)) {
        if let Record::RawPacket(r) = p.record {
            spans.push((bytes.len() as u64..(bytes.len() + r.len()) as u64, p.ticks));
            bytes.extend_from_slice(r);
        }
    }
    let ticks = unievent_backend_genx320::fake::word_ticks(&bytes);
    let outside = ticks.iter().filter(|(at, t)| spans.iter().any(|(r, s)| r.contains(at) && s.map_or(true, |(lo, hi)| !(lo..=hi).contains(t)))).count();
    assert!(complete(&r) && same && n_padded > 40 && outside == 0, "padded run ({n_padded} frames padded): {r:?}; FrameTruth agrees with the construction: {same}; ticks outside their span after an undecidable suffix: {outside}");
}

#[test]
fn today_b5_stimulus_tap_attached_once() {
    // Regression: two adapters on one tap, one nested in the other, would count every byte twice. The second
    // attachment refuses every advance and counts nothing; the first counts each byte once.
    let frames = genx_frames(128);
    let meter = Meter::default();
    let mut outer = Counted::new(Counted::new(FakeDevice::new(frames.clone(), FakeFaults::default()), meter.tap()), meter.tap());
    let refused = outer.advance(Instant::now()).is_err() && outer.held().is_none() && meter.units() == 0;
    let other = Meter::default();
    let mut single = Counted::new(FakeDevice::new(frames.clone(), FakeFaults::default()), other.tap());
    let counted = matches!(single.advance(Instant::now()), Ok(Delivered::Unit)) && other.units() == frames[0].0.len() as u64;
    assert!(refused && counted, "nested refused {refused} ({} units), single counted once {counted} ({} units)", meter.units(), other.units());
}

#[test]
fn today_b5_live_boots_reach_read_failures() {
    // liveclean 2026-10-12: a live GenX320 boot's first frame is sometimes empty (two end-of-frame markers, no word to
    // publish; one of four stream starts dumped), so boots differ in the frames they count per packet. A read failure
    // is placed at a count the uninterrupted run passed; a later boot whose frames all publish must still reach it
    // although runs stop after a number of packets. Here the uninterrupted run's device starts with an empty frame and
    // every later device does not. The buffers are synthetic and of two sizes, zero after their marker (declared
    // unwritten, as the V4L2 device declares), so the adapter counts whole buffers: 4096 bytes each, and the empty
    // frame's eight times that. Its size is what makes the boots differ in bytes per packet: the empty frame withholds
    // its marker and so costs a heartbeat of its own, one packet like any frame, and the uninterrupted run passes eight
    // buffers' worth of bytes on that packet, which a later boot needs seven packets more to reach. Runs stop after 20
    // packets.
    use unievent_backend_genx320::fake::{KeptTruth, Recording};
    let frames = genx_frames(128);
    let empty: Recorded = (0xE800_0019_0000_0000u64.to_le_bytes().to_vec(), frames[0].1);
    let kept = Arc::new(Mutex::new(Vec::new()));
    let truth = KeptTruth(kept.clone());
    let made = AtomicUsize::new(0);
    if certify_worker_selected("today_b5_live_boots_reach_read_failures") {
        certify_frozen_worker(move |c, _| {
            c.check(
                |tap: Tap| {
                    let first = made.fetch_add(1, Ordering::SeqCst) == 0;
                    let boot: Arc<[Recorded]> = first
                        .then_some(&empty)
                        .into_iter()
                        .chain(frames.iter())
                        .enumerate()
                        .map(|(i, f)| {
                            let mut buf = f.0.clone();
                            buf.resize(if first && i == 0 { 8 * 4096 } else { 4096 }, 0);
                            let bytesused = buf.len() as u32;
                            (buf, unievent_capture::FrameMeta { sequence: i as u32, timestamp_us: 4000 * i as i64, bytesused, ..f.1 })
                        })
                        .collect();
                    let zero = unievent_capture::SourceGuarantees { startup_continuous: false, unwritten_zero: true };
                    Genx320::new(Counted::new(Recording::new(FakeDevice::new(boot, FakeFaults::default()).declaring(zero), kept.clone()), tap), GenxOptions::default()).unwrap()
                },
                &truth,
            )
        });
    }
    let r = process_probe(&[], Plan { stop_after: 20, ..Plan::default() }, "today_b5_live_boots_reach_read_failures");
    assert!(r.as_ref().is_ok_and(|n| n.packets >= 20 && n.faults > 20), "boots that differ in their first frame (empty, in a buffer eight times the others): {r:?}");
}

#[test]
fn today_b5_genx320_publishes_what_the_oracle_reads() {
    // The oracle (fake.rs `judge`, written from the rule genx320 publishes by) and the backend read the same frames
    // alike: random boots of buffers whose words come from the cases a reader of the words could tell apart (the
    // frame's TIME_HIGH, a step of a unit and a far one, an older one, data, a word that passes the end-of-frame test,
    // a real marker, a zero word, a partial last word), with the zero tail declared or not, and some frames flagged
    // with an error by the driver. Every boot's published bytes are the oracle's, the byte counter's last reading is
    // the oracle's withheld bytes, and End says complete exactly when none were withheld.
    use unievent_backend_genx320::WITHHELD_BYTES;
    use unievent_capture::{FrameMeta, SourceGuarantees};
    use unievent_conformance::gen::Rng;
    use unievent_conformance::words::{MARKER, MARKER_LIKE};
    let (mut bad, mut withheld_runs, mut stale_cut, mut flagged) = (Vec::new(), 0u32, 0u32, 0u32);
    for seed in 0..4000u64 {
        let mut r = Rng(0xB5_0000 + seed);
        let declared = SourceGuarantees { startup_continuous: false, unwritten_zero: r.chance(2, 3) };
        let mut now = 64 * r.below(1000);
        let mut frames: Vec<Recorded> = Vec::new();
        for i in 0..1 + r.below(6) as usize {
            let mut words = vec![th(now)];
            for _ in 0..r.below(8) {
                words.push(match r.below(12) {
                    0..=3 => cd((32 * r.below(9)) as u16, r.below(320) as u16, r.below(2) as u8, now + r.below(64), 1),
                    4 => {
                        now += 64 * r.below(2);
                        th(now)
                    }
                    5 => {
                        now += 64 * (2 + r.below(5));
                        th(now)
                    }
                    6 => th(now.saturating_sub(64 * (1 + r.below(30)))),
                    7..=8 => MARKER_LIKE,
                    9 => MARKER,
                    10 => 0,
                    _ => 0xE000_0000_0000_0000 | r.below(1 << 32), // an OTHERS word of another subtype
                });
            }
            let own_marker = r.chance(19, 20);
            let mut after = Vec::new();
            for _ in 0..r.below(8) {
                after.push(match r.below(8) {
                    0 => th(now.saturating_sub(64 * (1 + r.below(30)))),
                    1 => th(now),
                    2 => th(now + 64),
                    3 => MARKER,
                    4 => 0,
                    _ => cd((32 * r.below(9)) as u16, r.below(320) as u16, r.below(2) as u8, now + r.below(64), 1),
                });
            }
            let mut bytes = le(&words);
            if own_marker {
                bytes.extend_from_slice(&MARKER.to_le_bytes());
            }
            bytes.extend_from_slice(&le(&after));
            if r.chance(1, 2) {
                bytes.resize(bytes.len() + 8 * r.below(5) as usize, 0);
            }
            bytes.extend((0..r.below(8)).map(|_| 1 + r.below(255) as u8));
            let (len, error) = (bytes.len(), r.chance(1, 12));
            flagged += error as u32;
            frames.push((bytes, FrameMeta { sequence: i as u32, timestamp_us: 4000 * i as i64, error, bytesused: len as u32 }));
            now += 64 * r.below(3);
        }
        let frames: Arc<[Recorded]> = frames.into();
        let want = match FrameTruth(frames.clone()).declaring(declared).frames(None) {
            Ok(w) => w,
            Err(e) => {
                bad.push(format!("seed {seed}: oracle {e}"));
                continue;
            }
        };
        let mut b = Genx320::new(FakeDevice::new(frames.clone(), FakeFaults::default()).declaring(declared), GenxOptions::default()).unwrap();
        let (mut published, mut reading, mut tail) = (Vec::new(), None, None);
        while let Ok(Poll::Packet(p)) = b.poll(Instant::now() + Duration::from_secs(1)) {
            if let Some(e) = p.evidence.iter().find(|e| e.counter == WITHHELD_BYTES) {
                reading = e.value;
            }
            match p.record {
                Record::RawPacket(d) => published.extend_from_slice(d),
                Record::End { tail: t, .. } => tail = Some(t),
                _ => {}
            }
        }
        let tail_ok = match tail {
            Some(unievent_contract::Tail::Complete) => want.withheld == 0,
            Some(unievent_contract::Tail::Uncertain(c)) => want.withheld > 0 && c.contains(want.withheld),
            None => false,
        };
        let counter_ok = reading.unwrap_or(0) == want.withheld;
        if published != want.bytes || !tail_ok || !counter_ok {
            if bad.len() < 6 {
                bad.push(format!(
                    "seed {seed} (zero tails declared {}): published {} B, oracle {} B; withheld counter {reading:?}, oracle {}; End {tail:?}; {} frames",
                    declared.unwritten_zero,
                    published.len(),
                    want.bytes.len(),
                    want.withheld,
                    frames.len()
                ));
            }
        }
        withheld_runs += (want.withheld > 0) as u32;
        stale_cut += (published.len() as u64 + want.withheld < frames.iter().map(|f| f.0.len() as u64).sum::<u64>()) as u32;
    }
    assert!(bad.is_empty() && withheld_runs > 100 && stale_cut > 100 && flagged > 100, "backend and oracle disagree: {bad:#?}; boots with withheld bytes {withheld_runs}, boots with stale bytes cut {stale_cut}, frames flagged with an error {flagged}");
}

// This module stays in conformance, since the shared backend harness is outside the production crates.
#[path = "../src/harness.rs"]
mod strict_truth;

#[test]
fn today_b5_literal_spans_and_counters() {
    use unievent_capture::{FrameMeta, SourceGuarantees};
    // Two frames built from the EVT 2.1 bit layout, with literal event times. Marker and zero tail have no ticks.
    let words = [
        vec![0x8000_0001_0000_0000u64, 0x1180_0002_0000_0002, 0xE800_0019_0000_0000, 0],
        vec![0x8000_0002_0000_0000u64, 0x01C0_0003_0000_0004, 0xE800_0019_0000_0000, 0],
    ];
    let frames: Arc<[Recorded]> = words.iter().enumerate().map(|(i, w)| {
        let bytes = le(w);
        let meta = FrameMeta { sequence: i as u32, timestamp_us: 4000 * i as i64, bytesused: bytes.len() as u32, error: false };
        (bytes, meta)
    }).collect();
    let bytes = [le(&words[0][..2]), le(&words[1][..2])].concat();
    let ticks = [(8, 70), (24, 135)];
    let device = FakeDevice::new(frames, FakeFaults::default()).declaring(SourceGuarantees { startup_continuous: true, unwritten_zero: true });
    let mut backend = Genx320::new(device, GenxOptions::default()).unwrap();
    // counter 4: boundaries the capture doubted, none here
    let actual = strict_truth::check(&mut backend, &bytes, &ticks, &[(1, 0), (2, 0), (3, 16), (4, 0)]);
    assert_eq!(actual, Ok(vec![Some((70, 70)), Some((64, 135))]), "literal GenX320 span/counter truth");

    let mut replay = Replay::open(&bytes, ReplayOptions { mode: Mode::Freewheel, window: 64, max_packet: 512, stream: StreamId(6), boot: BootId(60), sensor: "GenX320" }).unwrap();
    let replayed = strict_truth::check(&mut replay, &bytes, &ticks, &[]);
    assert_eq!(replayed, Ok(vec![Some((64, 70)), Some((128, 135))]), "literal replay span/counter truth");
}


/// Keeps payload, configuration and counter evidence intact while lying only about End.
struct WrongEndTail<B> { source: B, tail: unievent_contract::Tail }
impl<'d, B: Backend<'d>> Backend<'d> for WrongEndTail<B> {
    fn contract(&self) -> BackendContract<'d> { self.source.contract() }
    fn control(&self) -> Arc<dyn Control> { self.source.control() }
    fn stop(&mut self) { self.source.stop(); }
    fn restart(&mut self) -> io::Result<()> { self.source.restart() }
    fn finished(&self) -> bool { self.source.finished() }
    fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
        let tail = self.tail;
        Ok(match self.source.poll(deadline)? {
            Poll::Packet(mut p) => {
                if let Record::End { last_committed_seq, .. } = p.record { p.record = Record::End { last_committed_seq, tail }; }
                Poll::Packet(p)
            }
            other => other,
        })
    }
}
#[test]
fn today_harness_rejects_incorrect_tail_claims() {
    use unievent_contract::Tail;
    use unievent_core::{Unit, count::Count};
    let clean = certify_synthetic(Options::default(), Plan::default());
    assert!(clean.is_ok(), "clean no-drop source no longer certifies: {clean:?}");
    for (drops, tail) in [(Some(3), Tail::Complete), (None, Tail::Uncertain(Count::exact(Unit::Events, 0))), (None, Tail::Uncertain(Count::at_least(Unit::Events, 0)))] {
        let o = Options { faults: Faults { drop_every: drops, ..Faults::default() }, ..Options::default() };
        let r = synthetic_case(o, o, None, Some(tail), Plan::default());
        assert!(r.as_ref().is_err_and(|e| e.contains("End's tail")), "wrong synthetic tail was certified: drops={drops:?}, tail={tail:?}, result={r:?}");
    }
    let words = le(&sensor(64 * 1000, 80, 4).0);
    let o = ReplayOptions { stream: StreamId(6), boot: BootId(60), sensor: "test", window: 300, max_packet: 512, mode: Mode::Freewheel };
    let r = replay_case(&words, o, 2, Plan::default());
    assert!(r.as_ref().is_err_and(|e| e.contains("End's tail")), "stopped replay's false Complete was certified: {r:?}");
}

fn certify_frozen_worker<J>(job: J) -> !
where J: FnOnce(&unievent_backend::harness::Checker, &[u8]) -> Result<Report, String> + Send + 'static,
{
    let base = Instant::now();
    unievent_backend::harness::certify_worker_with_clock(Arc::new(move || base), job)
}

// An exact libtest filter is also used by the host gate; only an explicit sentinel selects worker protocol mode.
const CERTIFY_WORKER_DISPATCH: &str = "__certify_worker_dispatch";
fn certify_worker_selected(worker: &str) -> bool {
    let args: Vec<_> = std::env::args().collect();
    args.iter().any(|arg| arg == worker)
        && args.windows(2).any(|pair| pair[0] == "--skip" && pair[1] == CERTIFY_WORKER_DISPATCH)
}

// A separate file makes work after the reported timeout observable across a process boundary.
#[cfg(target_os = "linux")]
fn certify_timeout_probe(marker: std::path::PathBuf, plan: Plan) -> Result<Report, String> {
    use unievent_backend::harness::{certify_process, ProcessJob};
    let mut command = std::process::Command::new(std::env::current_exe().map_err(|e| e.to_string())?);
    command.args(["--exact", "certify_process_timeout_worker", "--nocapture", "--skip", CERTIFY_WORKER_DISPATCH]);
    command.current_dir(marker.parent().ok_or("marker has no parent")?);
    let base = Instant::now();
    let budget = plan.budget;
    let ready = marker.with_extension("pid");
    let clock = Arc::new(move || if ready.exists() { base + budget } else { base });
    let release = marker.with_extension("release");
    certify_process(plan, ProcessJob::new(command, Vec::new()).with_clock(clock).after_kill(Arc::new(move || {
        std::fs::write(&release, b"kill attempted").unwrap();
    }))).map_err(|e| e.to_string())
}

// Deliberately stalls before protocol dispatch: the parent deadline must cover worker initialization as well.
#[test]
fn certify_process_timeout_worker() {
    if !certify_worker_selected("certify_process_timeout_worker") { return; }
    std::fs::write("marker.pid.next", std::process::id().to_string()).unwrap();
    std::fs::rename("marker.pid.next", "marker.pid").unwrap();
    while !std::path::Path::new("marker.release").exists() { std::thread::yield_now(); }
    std::fs::write("marker", b"backend remained alive after kill attempt").unwrap();
    certify_frozen_worker(|_, _| Ok(Report::default()));
}

#[test]
#[cfg(target_os = "linux")]
fn today_b2_certify_timeout_kills_and_reaps_worker() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-certify-probe-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let marker = dir.join("marker");
    let pid_file = marker.with_extension("pid");
    let _ = std::fs::remove_file(&marker);
    let _ = std::fs::remove_file(&pid_file);
    let result = certify_timeout_probe(marker.clone(), Plan { budget: Duration::from_millis(150), ..Plan::default() });
    let active = marker.exists();
    let pid = std::fs::read_to_string(&pid_file).ok();
    let reaped = pid.as_ref().is_some_and(|pid| !std::path::Path::new("/proc").join(pid).exists());
    println!("certify process probe: result={result:?}, marker={active}, pid={pid:?}, reaped={reaped}");
    // A termination plant abandons this direct child. Prove ownership before cleaning up this probe only.
    if !reaped {
        if let Some(pid) = pid.as_ref().and_then(|s| s.parse::<libc::pid_t>().ok()) {
            let mut status = 0;
            if unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) } == 0 {
                assert_eq!(unsafe { libc::kill(pid, libc::SIGKILL) }, 0);
                while unsafe { libc::waitpid(pid, &mut status, 0) } < 0 {
                    assert_eq!(io::Error::last_os_error().kind(), io::ErrorKind::Interrupted);
                }
            }
        }
    }
    let _ = std::fs::remove_file(&marker);
    let _ = std::fs::remove_file(&pid_file);
    let _ = std::fs::remove_file(marker.with_extension("release"));
    std::fs::remove_dir(&dir).unwrap();
    assert!(result.as_ref().is_err_and(|e| e.contains("timed out") && e.contains("whole-run deadline")) && !active && reaped,
        "certify must stop and reap timed-out work: result={result:?}, marker={active}, pid={pid:?}, reaped={reaped}");
}


fn process_probe(input: &[u8], plan: Plan, worker: &str) -> Result<Report, String> {
    let mut command = std::process::Command::new(std::env::current_exe().map_err(|e| e.to_string())?);
    command.args(["--exact", worker, "--nocapture", "--skip", CERTIFY_WORKER_DISPATCH]);
    // The panic case is deliberate; inherited child stderr would corrupt the host gate's libtest result line.
    command.stderr(std::process::Stdio::null());
    let base = Instant::now();
    unievent_backend::harness::certify_process(plan, unievent_backend::harness::ProcessJob::new(command, input.to_vec()).with_clock(Arc::new(move || base))).map_err(|e| e.to_string())
}

#[test]
fn certify_process_protocol_worker() {
    if !certify_worker_selected("certify_process_protocol_worker") { return; }
    certify_frozen_worker(|c, input| match input {
        [0, 255, 42] => Ok(Report { packets: 12, faults: 34, verdicts: 56, pending: 78 }),
        b"backend" => c.check(|tap| Synthetic::new(Options::default()).unwrap().tapped(tap), &GroundTruth(Options::default())),
        b"error" => Err("worker declined input".into()),
        b"panic" => panic!("controlled worker panic"),
        b"exit" => std::process::exit(7),
        _ => Err("unexpected worker input".into()),
    });
}

#[test]
fn certify_process_empty_worker() {}

#[test]
fn today_b2_certify_process_protocol() {
    let plan = Plan { budget: Duration::from_secs(5), ..Plan::default() };
    let worker = "certify_process_protocol_worker";
    let success = process_probe(&[0, 255, 42], plan.clone(), worker);
    assert_eq!(success, Ok(Report { packets: 12, faults: 34, verdicts: 56, pending: 78 }), "binary worker report round trip");
    let backend_plan = Plan { configs: vec![rate(20)], ..plan.clone() };
    // Pinned checker fixture, independent of transported-plan decoding.
    let expected = Ok(Report { packets: 173, faults: 548, verdicts: 103678, pending: 0 });
    let actual = process_probe(b"backend", backend_plan, worker);
    assert!(actual == expected && actual.is_ok(), "serialized plan runs the real checker: {actual:?}, expected {expected:?}");
    let error = process_probe(b"error", plan.clone(), worker);
    let panic = process_probe(b"panic", plan.clone(), worker);
    let exit = process_probe(b"exit", plan.clone(), worker);
    let missing = process_probe(b"", plan.clone(), "certify_process_empty_worker");
    let oversized = process_probe(&vec![0; 1 << 20], plan.clone(), worker);
    let zero = process_probe(b"backend", Plan { budget: Duration::ZERO, ..plan }, worker);
    assert!(error == Err("worker declined input".into()) && panic.as_ref().is_err_and(|e| e.contains("panicked"))
        && exit.as_ref().is_err_and(|e| e.contains("unsuccessfully"))
        && missing.as_ref().is_err_and(|e| e.contains("no protocol result"))
        && oversized.as_ref().is_err_and(|e| e.contains("exceeds 1 MiB"))
        && zero.as_ref().is_err_and(|e| e.contains("timed out")),
        "worker failures must fail certification: error={error:?}, panic={panic:?}, exit={exit:?}, missing={missing:?}, oversized={oversized:?}, zero={zero:?}");
}

// Explicit application input for the synthetic and replay worker cases. Values are reconstructed after exec;
// no borrowed recording, backend, control handle or closure is passed from the parent.
fn put_case(out: &mut Vec<u8>, n: u64) { out.extend_from_slice(&n.to_le_bytes()); }
fn take_case(input: &mut &[u8]) -> u64 {
    let (number, rest) = input.split_at(8); *input = rest;
    u64::from_le_bytes(number.try_into().unwrap())
}
fn option_case(out: &mut Vec<u8>, o: Options) {
    for n in [o.stream.0 as u64, o.boot.0, o.seed, o.windows, o.window, o.rate as u64, o.reset_at.unwrap_or(u64::MAX),
        o.progress_every, o.max_packet as u64, o.faults.drop_every.map_or(u64::MAX, u64::from),
        match o.faults.config { None => 0, Some(Committed) => 1, Some(PartiallyApplied) => 2, Some(Failed) => 3, Some(EffectiveUnknown) => 4 },
        match o.faults.lie { None => 0, Some(Lie::Payload) => 1, Some(Lie::Config) => 2, Some(Lie::Restart) => 3, Some(Lie::AfterFailure) => 4 }] { put_case(out, n); }
}
fn read_option(input: &mut &[u8]) -> Options {
    let stream = StreamId(take_case(input) as u32); let boot = BootId(take_case(input));
    let seed = take_case(input); let windows = take_case(input); let window = take_case(input); let rate = take_case(input) as u32;
    let reset_at = match take_case(input) { u64::MAX => None, n => Some(n) };
    let progress_every = take_case(input); let max_packet = take_case(input) as u32;
    let drop_every = match take_case(input) { u64::MAX => None, n => Some(n as u32) };
    let config = match take_case(input) { 0 => None, 1 => Some(Committed), 2 => Some(PartiallyApplied), 3 => Some(Failed), 4 => Some(EffectiveUnknown), _ => panic!("config input") };
    let lie = match take_case(input) { 0 => None, 1 => Some(Lie::Payload), 2 => Some(Lie::Config), 3 => Some(Lie::Restart), 4 => Some(Lie::AfterFailure), _ => panic!("lie input") };
    Options { stream, boot, seed, windows, window, rate, reset_at, progress_every, max_packet, faults: Faults { config, drop_every, lie } }
}
fn synthetic_case(source: Options, truth: Options, twist: Option<Twist>, tail: Option<unievent_contract::Tail>, plan: Plan) -> Result<Report, String> {
    let mut input = Vec::new(); option_case(&mut input, source); option_case(&mut input, truth);
    put_case(&mut input, twist.map_or(0, |t| 1 + t as u64));
    use unievent_contract::Tail;
    let tail = match tail { None => 0, Some(Tail::Complete) => 1, Some(Tail::Uncertain(c)) if c.hi().is_some() => 2, Some(Tail::Uncertain(_)) => 3 };
    put_case(&mut input, tail);
    process_probe(&input, plan, "synthetic_case_worker")
}
#[test]
fn synthetic_case_worker() {
    if !certify_worker_selected("synthetic_case_worker") { return; }
    let expire = Arc::new(AtomicBool::new(false));
    let observed = expire.clone();
    let base = Instant::now();
    unievent_backend::harness::certify_worker_with_clock(Arc::new(move || if observed.load(Ordering::SeqCst) { base + Duration::from_secs(10_000) } else { base }), move |c, mut input| {
        let source = read_option(&mut input); let truth = read_option(&mut input);
        let twist = match take_case(&mut input) { 0 => None, 1 => Some(Twist::Delay), 2 => Some(Twist::StopDrops), 3 => Some(Twist::Block), 4 => Some(Twist::Revive), 5 => Some(Twist::StopBlocks), 6 => Some(Twist::ContractBlocks), 7 => Some(Twist::ControlBlocks), _ => panic!("twist input") };
        use unievent_contract::Tail; use unievent_core::{Unit, count::Count};
        let tail = match take_case(&mut input) { 0 => None, 1 => Some(Tail::Complete), 2 => Some(Tail::Uncertain(Count::exact(Unit::Events, 0))), 3 => Some(Tail::Uncertain(Count::at_least(Unit::Events, 0))), _ => panic!("tail input") };
        assert!(input.is_empty());
        if let Some(twist) = twist { c.check(|tap| {
            let mut b = Twisted::new(Synthetic::new(source).unwrap().tapped(tap), twist);
            b.expire = Some(expire.clone());
            b
        }, &GroundTruth(truth)) }
        else if let Some(tail) = tail { c.check(|tap| WrongEndTail { source: Synthetic::new(source).unwrap().tapped(tap), tail }, &GroundTruth(truth)) }
        else { c.check(|tap| Synthetic::new(source).unwrap().tapped(tap), &GroundTruth(truth)) }
    });
}
fn replay_case(words: &[u8], o: ReplayOptions, wrapper: u64, plan: Plan) -> Result<Report, String> {
    let mut input = Vec::new();
    for n in [o.stream.0 as u64, o.boot.0, o.window as u64, o.max_packet as u64, u64::from(matches!(o.mode, Mode::SensorTime)), u64::from(o.sensor == "test"), wrapper] { put_case(&mut input, n); }
    input.extend_from_slice(words);
    process_probe(&input, plan, "replay_case_worker")
}
struct HarnessPacer(Arc<Mutex<Instant>>);
impl unievent_backend_replay::Pacer for HarnessPacer {
    fn now(&self) -> Instant { *self.0.lock().unwrap() }
    fn sleep_until(&mut self, at: Instant) {
        let mut now = self.0.lock().unwrap();
        *now = (*now).max(at);
    }
}

#[test]
fn replay_case_worker() {
    if !certify_worker_selected("replay_case_worker") { return; }
    let time = Arc::new(Mutex::new(Instant::now()));
    let observed = time.clone();
    unievent_backend::harness::certify_worker_with_clock(Arc::new(move || *observed.lock().unwrap()), move |c, mut input| {
        let stream = StreamId(take_case(&mut input) as u32); let boot = BootId(take_case(&mut input));
        let window = take_case(&mut input); let max_packet = take_case(&mut input) as u32;
        let mode = if take_case(&mut input) == 0 { Mode::Freewheel } else { Mode::SensorTime };
        let sensor = if take_case(&mut input) == 0 { "GenX320" } else { "test" }; let wrapper = take_case(&mut input);
        let o = ReplayOptions { stream, boot, window, max_packet, mode, sensor }; let words = input;
        match wrapper {
            0 => c.check(|tap| Replay::open(words, o).unwrap().with_pacer(Box::new(HarnessPacer(time.clone()))).tapped(tap), &FileTruth(words)),
            1 => c.check(|tap| Ahead::new(Replay::open(words, o).unwrap().with_pacer(Box::new(HarnessPacer(time.clone()))).tapped(tap)), &FileTruth(words)),
            2 => c.check(|tap| WrongEndTail { source: Replay::open(words, o).unwrap().with_pacer(Box::new(HarnessPacer(time.clone()))).tapped(tap), tail: unievent_contract::Tail::Complete }, &FileTruth(words)),
            _ => Err("invalid replay wrapper".into()),
        }
    });
}
