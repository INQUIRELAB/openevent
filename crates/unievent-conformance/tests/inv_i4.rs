//! I4, raw time is kept. Every event keeps its sensor ticks with counted wraps. A wrap is counted inside its clock
//! epoch (the contract's ticks carry wraps counted in); a discontinuity (reset, restart) opens a new epoch where it
//! happened, and a backend may open further epochs only where a condition it declares (`ClockContract::epochs`) held.
//! Each epoch keeps its own tick unit, and epoch ids are never reused. A host-time mapping states its offset, skew,
//! the samples it rests on and the ticks over which it holds; without bracket evidence it has no finite uncertainty.
//!
//! Decoded output carries its epoch: decoders announce epochs to the sink (`Sink::clock_epoch`) and the batch keeps
//! them as marks (`EventBatch::epoch_at`).

use unievent_clock::{ClockEpoch, Epochs, HostMapping, Opening, Sample};
use unievent_conformance::gen::{events, Rng};
use unievent_core::{Geometry, Sink};
use unievent_evt::encode::{encode_evt2, encode_evt21, encode_evt3};
use unievent_evt::{AnyDecoder, Decoder, EvtFormat, TimeBase, WordOrder};
use unievent_stream::{EventBatch, Mark, SoaSink};

/// The model, ticks: `truth[i]` is event i's (clock run, ticks with wraps counted in), `got[i]` what the SDK reports
/// as (clock epoch, ticks), `declared[i]` whether a declared epoch-opening condition held just before event i. Ticks
/// survive; every restart of the clock opens an epoch; any other new epoch has its declared condition.
fn kept(truth: &[(u32, u64)], got: &[(u32, u64)], declared: &[bool]) -> bool {
    truth.len() == got.len()
        && truth.iter().zip(got).all(|(t, g)| t.1 == g.1)
        && (1..truth.len()).all(|i| {
            let (restart, opened) = (truth[i].0 != truth[i - 1].0, got[i].0 != got[i - 1].0);
            (!restart || opened) && (!opened || restart || declared[i])
        })
}

/// The model, host mapping: a finite uncertainty needs at least one bracketing observation.
fn mapping_honest(brackets: usize, uncertainty_us: Option<u64>) -> bool {
    brackets > 0 || uncertainty_us.is_none()
}

/// The model, tick units: `truth_hz[i]` is the unit of event i's ticks, `got[i]` the (epoch id, unit) the SDK
/// reports for it. Every event keeps its unit, and one epoch has one unit.
fn units_kept(truth_hz: &[u32], got: &[(u64, u32)]) -> bool {
    truth_hz.len() == got.len()
        && truth_hz.iter().zip(got).all(|(t, g)| *t == g.1)
        && got.iter().all(|a| got.iter().all(|b| a.0 != b.0 || a.1 == b.1))
}

/// The model, epoch ids: the ids opened over one stream and boot, in order, across resets and restarts. None is 0
/// and none is opened twice.
fn ids_fresh(opened: &[u64]) -> bool {
    opened.iter().enumerate().all(|(i, &e)| e != 0 && !opened[..i].contains(&e))
}

/// What a mapping states about its basis: bracketed or not, how many samples, the ticks over which it holds.
#[derive(Debug)]
struct Stated {
    bracketed: bool,
    samples: u32,
    valid: (u64, u64),
}

/// The model, mapping provenance: against the samples it was fitted to, as (tick, bracketed), a mapping rests on the
/// bracketed ones when there are any, else on all, and states that basis, their number and exactly their tick range
/// as its validity (never wider).
fn provenance_true(samples: &[(u64, bool)], m: &Stated) -> bool {
    let any = samples.iter().any(|s| s.1);
    let used: Vec<u64> = samples.iter().filter(|s| !any || s.1).map(|s| s.0).collect();
    let range = used.iter().min().zip(used.iter().max()).map(|(a, b)| (*a, *b));
    m.bracketed == any && m.samples as usize == used.len() && range == Some(m.valid)
}

/// The model, mapping offset and skew: every bracket `(tick, before, after)` lies inside the mapped host time of its
/// tick, widened by the stated uncertainty (an unbounded one covers anything).
fn brackets_covered(brackets: &[(u64, i64, i64)], at: impl Fn(u64) -> Option<i64>, uncertainty: Option<u64>) -> bool {
    let Some(u) = uncertainty.map(|u| u as i64) else { return true };
    brackets.iter().all(|&(tick, before, after)| at(tick).is_some_and(|h| h - u <= before && after <= h + u))
}

// ---- planted defects ----

const NONE: [bool; 2] = [false; 2];

#[test]
fn plant_i4_wrap_dropped() {
    let truth = [(0, (1u64 << 34) - 10), (0, (1 << 34) + 5)];
    assert!(!kept(&truth, &[(0, (1 << 34) - 10), (0, 5)], &NONE));
    assert!(kept(&truth, &truth, &NONE));
}

#[test]
fn plant_i4_reset_without_epoch() {
    let truth = [(0, 1_000_010), (1, 5)];
    assert!(!kept(&truth, &[(0, 1_000_010), (0, 5)], &NONE));
    assert!(kept(&truth, &[(7, 1_000_010), (8, 5)], &NONE));
}

#[test]
fn plant_i4_undeclared_epoch() {
    // A driver restart the backend declares as epoch-opening may open an epoch where the clock in fact ran on.
    let (truth, got) = ([(0, 10), (0, 20)], [(0, 10), (1, 20)]);
    assert!(!kept(&truth, &got, &NONE));
    assert!(kept(&truth, &got, &[false, true]));
}

#[test]
fn plant_i4_unbracketed_mapping_bounded() {
    assert!(!mapping_honest(0, Some(50)));
    assert!(mapping_honest(0, None) && mapping_honest(3, Some(50)));
}

#[test]
fn plant_i4_unit_from_another_epoch() {
    // The unit of the first epoch kept for the second.
    assert!(!units_kept(&[1_000_000, 10_000_000], &[(1, 1_000_000), (2, 1_000_000)]));
    assert!(units_kept(&[1_000_000, 10_000_000], &[(1, 1_000_000), (2, 10_000_000)]));
}

#[test]
fn plant_i4_unit_change_inside_epoch() {
    assert!(!units_kept(&[1_000_000, 10_000_000], &[(1, 1_000_000), (1, 10_000_000)]));
    assert!(units_kept(&[1_000_000, 1_000_000], &[(1, 1_000_000), (1, 1_000_000)]));
}

#[test]
fn plant_i4_epoch_id_reused() {
    // A restarted decoder numbering from 1 again.
    assert!(!ids_fresh(&[1, 2, 1]));
    assert!(ids_fresh(&[1, 2, 3]));
}

#[test]
fn plant_i4_epoch_id_zero() {
    assert!(!ids_fresh(&[0, 1]));
    assert!(ids_fresh(&[1, 5]));
}

#[test]
fn plant_i4_arrivals_stated_as_brackets() {
    let samples = [(10, false), (20, false)];
    assert!(!provenance_true(&samples, &Stated { bracketed: true, samples: 2, valid: (10, 20) }));
    assert!(provenance_true(&samples, &Stated { bracketed: false, samples: 2, valid: (10, 20) }));
}

#[test]
fn plant_i4_unused_samples_counted() {
    // Arrival-only samples beside brackets are not what the mapping rests on.
    let samples = [(10, true), (20, false), (30, true)];
    assert!(!provenance_true(&samples, &Stated { bracketed: true, samples: 3, valid: (10, 30) }));
    assert!(provenance_true(&samples, &Stated { bracketed: true, samples: 2, valid: (10, 30) }));
}

#[test]
fn plant_i4_validity_widened() {
    let samples = [(10, true), (20, false), (30, true)];
    assert!(!provenance_true(&samples, &Stated { bracketed: true, samples: 2, valid: (0, u64::MAX) }));
    assert!(!provenance_true(&[(10, true), (40, false)], &Stated { bracketed: true, samples: 1, valid: (10, 40) }));
    assert!(provenance_true(&[(10, true), (40, false)], &Stated { bracketed: true, samples: 1, valid: (10, 10) }));
}

#[test]
fn plant_i4_skew_ignored() {
    // Host time runs 1000 ppm fast against ticks; a mapping without skew misses the last bracket.
    let brackets = [(0, -5, 5), (1_000_000, 1_000_995, 1_001_005)];
    assert!(!brackets_covered(&brackets, |t| Some(t as i64), Some(10)));
    assert!(brackets_covered(&brackets, |t| Some(t as i64 + t as i64 / 1000), Some(10)));
}

#[test]
fn plant_i4_offset_misses_brackets() {
    let brackets = [(0, 95, 105), (100, 195, 205)];
    assert!(!brackets_covered(&brackets, |t| Some(t as i64 + 50), Some(10)));
    assert!(!brackets_covered(&brackets, |_| None, Some(10)));
    assert!(brackets_covered(&brackets, |t| Some(t as i64 + 100), Some(10)) && brackets_covered(&brackets, |_| None, None));
}

// ---- today's code ----

#[test]
fn today_i4_wraps_kept() {
    // EVT 2.x across the 2^34 us wrap, EVT 3.0 across several 2^24 us wraps, absolute time, no restart: one clock
    // run. Read each event's actual epoch so an undeclared epoch at a wrap cannot hide behind correct ticks.
    let g = Geometry::new(320, 320);
    let mut r = Rng(4_000_004);
    let ev2 = events(&mut r, 20_000, g, (1i64 << 34) - 300_000, 2000);
    let ev3 = events(&mut r, 20_000, g, 1000, 1 << 23);
    for (fmt, ev, bytes) in [
        (EvtFormat::Evt2, &ev2, encode_evt2(&ev2.as_slice()).unwrap()),
        (EvtFormat::Evt21, &ev2, encode_evt21(&ev2.as_slice(), WordOrder::Native).unwrap()),
        (EvtFormat::Evt3, &ev3, encode_evt3(&ev3.as_slice()).unwrap()),
    ] {
        let mut d = AnyDecoder::new(fmt, Some(g), WordOrder::Native, TimeBase::Absolute);
        let mut got = EventBatch::new(g);
        d.decode(&bytes, &mut SoaSink::new(&mut got));
        d.finish(&mut SoaSink::new(&mut got));
        let truth: Vec<(u32, u64)> = ev.t().iter().map(|&t| (0, t as u64)).collect();
        let reported: Vec<(u32, u64)> = (0..got.len()).map(|i| (got.epoch_at(i).expect("every event has a clock epoch").id.0 as u32, got.t()[i] as u64)).collect();
        assert!(kept(&truth, &reported, &vec![false; truth.len()]), "{fmt:?}: {} events in, {} out", truth.len(), reported.len());
        assert_eq!(opened(&got), [1], "{fmt:?}: a wrap stays in its original epoch");
    }
}

/// Run `run` of the stream and its events: encoded alone, so concatenating runs makes the clock fall back between
/// them.
fn run(fmt: EvtFormat, r: &mut Rng, g: Geometry, t0: i64) -> (EventBatch, Vec<u8>) {
    let ev = events(r, 3000, g, t0, 2000);
    let bytes = match fmt {
        EvtFormat::Evt2 => encode_evt2(&ev.as_slice()),
        EvtFormat::Evt21 => encode_evt21(&ev.as_slice(), WordOrder::Native),
        EvtFormat::Evt3 => encode_evt3(&ev.as_slice()),
    };
    (ev, bytes.unwrap())
}

/// The epoch ids announced in `b`, in order.
fn opened(b: &EventBatch) -> Vec<u64> {
    b.marks().iter().filter_map(|m| if let Mark::Epoch { epoch, .. } = m.mark { Some(epoch.id.0) } else { None }).collect()
}

#[test]
fn today_i4_clock_reset_opens_epoch() {
    // Per format: a clock run from 1 000 000 us, a reset to 0 inside the stream, then a restart (a new decoder that
    // continues the epochs) at 200 000 us. Every event keeps its tick; the reset and the restart open epochs, and
    // nothing else does (no declared condition).
    let g = Geometry::new(320, 320);
    let mut r = Rng(4_000_044);
    for fmt in [EvtFormat::Evt2, EvtFormat::Evt21, EvtFormat::Evt3] {
        let runs: Vec<_> = [1_000_000, 0, 200_000].iter().map(|&t0| run(fmt, &mut r, g, t0)).collect();
        let mut got = EventBatch::new(g);
        let mut d = AnyDecoder::new(fmt, Some(g), WordOrder::Native, TimeBase::Absolute);
        d.decode(&[&runs[0].1[..], &runs[1].1[..]].concat(), &mut SoaSink::new(&mut got));
        d.finish(&mut SoaSink::new(&mut got));
        let mut d = AnyDecoder::new(fmt, Some(g), WordOrder::Native, TimeBase::Absolute).with_epochs(d.epochs().clone());
        d.decode(&runs[2].1, &mut SoaSink::new(&mut got));
        d.finish(&mut SoaSink::new(&mut got));
        let truth: Vec<(u32, u64)> = runs.iter().enumerate().flat_map(|(k, (ev, _))| ev.t().iter().map(move |&t| (k as u32, t as u64))).collect();
        let seen: Vec<(u32, u64)> = (0..got.len()).map(|i| (got.epoch_at(i).map_or(0, |e| e.id.0 as u32), got.t()[i] as u64)).collect();
        assert!(kept(&truth, &seen, &vec![false; truth.len()]), "{fmt:?}: epochs {:?} over {} events", opened(&got), seen.len());
    }
}

#[test]
fn today_i4_epoch_ids_never_reused() {
    // Over one stream and boot: a decoder sees two resets, then two restarts continue its epochs.
    let g = Geometry::new(320, 320);
    let mut r = Rng(4_000_045);
    let mut got = EventBatch::new(g);
    let mut epochs = Epochs::new();
    for part in [[3_000_000, 1_000_000, 0], [500_000, 0, 0], [700_000, 0, 0]] {
        let bytes: Vec<u8> = part.iter().flat_map(|&t0| run(EvtFormat::Evt21, &mut r, g, t0).1).collect();
        let mut d = AnyDecoder::new(EvtFormat::Evt21, Some(g), WordOrder::Native, TimeBase::Absolute).with_epochs(epochs);
        d.decode(&bytes, &mut SoaSink::new(&mut got));
        d.finish(&mut SoaSink::new(&mut got));
        epochs = d.epochs().clone();
    }
    assert!(ids_fresh(&opened(&got)) && opened(&got).len() == 9, "epochs {:?}", opened(&got));
}

#[test]
fn today_i4_tick_units_per_epoch() {
    // EVT 2.1 decoded in microseconds, then a declared rate change to 10 MHz ticks and back: each row's epoch states
    // the unit its tick was counted in.
    let g = Geometry::new(320, 320);
    let mut r = Rng(4_000_046);
    let mut got = EventBatch::new(g);
    let mut d = AnyDecoder::new(EvtFormat::Evt21, Some(g), WordOrder::Native, TimeBase::Absolute);
    let (ev, bytes) = run(EvtFormat::Evt21, &mut r, g, 0);
    d.decode(&bytes, &mut SoaSink::new(&mut got));
    d.finish(&mut SoaSink::new(&mut got));
    let mut epochs = d.epochs().clone();
    let mut truth_hz = vec![1_000_000; ev.len()];
    for hz in [10_000_000, 1_000_000] {
        let mut s = SoaSink::new(&mut got);
        s.clock_epoch(epochs.open(hz, Opening::Declared("tick rate changed")).unwrap(), 0);
        for t in 0..100 {
            s.cd(1, 2, 1, t);
        }
        truth_hz.extend([hz; 100]);
    }
    let reported: Vec<(u64, u32)> = (0..got.len()).map(|i| got.epoch_at(i).map_or((0, 0), |e| (e.id.0, e.tick_hz))).collect();
    assert!(units_kept(&truth_hz, &reported), "epochs {:?}", opened(&got));
}

/// Samples of a clock whose host time runs `ppm` fast from `offset_ns`, ticks in microseconds, one every 10 ms;
/// bracketed ones carry a 2 us request before and a 3 us response after, arrival-only ones a delay of 40 us or more.
fn samples(offset_ns: i64, ppm: i64, bracketed: impl Fn(u64) -> bool) -> Vec<Sample> {
    (0..50u64)
        .map(|k| {
            let tick = 5_000 + 10_000 * k;
            let host = offset_ns + tick as i64 * 1000 + tick as i64 * ppm / 1000;
            match bracketed(k) {
                true => Sample { tick, after_ns: host + 3_000, before_ns: Some(host - 2_000) },
                false => Sample { tick, after_ns: host + 40_000 + (k as i64 * 7919) % 30_000, before_ns: None },
            }
        })
        .collect()
}

const US: ClockEpoch = ClockEpoch { id: unievent_core::ClockEpochId(1), tick_hz: 1_000_000, opening: Opening::Start };

#[test]
fn today_i4_mapping_provenance() {
    // Brackets every third sample, arrivals between them (and a run of arrivals after the last bracket); then the
    // arrivals alone. Each mapping states its basis, count and validity, and covers every bracket.
    for s in [samples(1_700_000_000_000_000_000, 120, |k| k % 3 == 0 && k < 40), samples(5_000, -80, |_| false)] {
        let m = HostMapping::fit(&US, &s).unwrap();
        let stated = Stated { bracketed: m.provenance.basis == unievent_clock::Basis::Bracketed, samples: m.provenance.samples, valid: m.valid };
        let plain: Vec<(u64, bool)> = s.iter().map(|x| (x.tick, x.before_ns.is_some())).collect();
        let brackets: Vec<(u64, i64, i64)> = s.iter().filter_map(|x| x.before_ns.map(|b| (x.tick, b, x.after_ns))).collect();
        assert!(provenance_true(&plain, &stated) && brackets_covered(&brackets, |t| m.host_ns(t), m.uncertainty_ns), "{stated:?} {m:?}");
    }
}

#[test]
fn today_i4_mapping_literals() {
    // Hand-computed affine mappings, including an arrival-only lower envelope. No expected value comes from fit().
    let bracketed = [Sample { tick: 0, before_ns: Some(80), after_ns: 120 }, Sample { tick: 1_000, before_ns: Some(1_001_080), after_ns: 1_001_120 }];
    let m = HostMapping::fit(&US, &bracketed).unwrap();
    assert_eq!((m.offset_ns, m.skew_ppb, m.uncertainty_ns, m.valid, m.host_ns(500)), (100, 1_000_000, Some(20), (0, 1_000), Some(500_600)), "literal bracketed offset and skew");
    let arrivals = [Sample { tick: 10, before_ns: None, after_ns: 11_100 }, Sample { tick: 20, before_ns: None, after_ns: 20_600 }];
    let m = HostMapping::fit(&US, &arrivals).unwrap();
    assert_eq!((m.offset_ns, m.skew_ppb, m.uncertainty_ns, m.valid, m.host_ns(15)), (600, 0, None, (10, 20), Some(15_600)), "literal arrival-only offset");
    assert_eq!((m.host_ns(9), m.host_ns(21)), (None, None), "mapping validity is inclusive");
}

#[test]
fn today_i4_unbracketed_mapping_unbounded() {
    for (s, n) in [(samples(0, 50, |_| false), 0), (samples(0, 50, |k| k % 2 == 0), 25)] {
        let m = HostMapping::fit(&US, &s).unwrap();
        assert!(mapping_honest(n, m.uncertainty_ns) && (n == 0 || m.uncertainty_ns.is_some()), "{n} brackets: {m:?}");
    }
}

// ---- arrival stamps (not modeled in phase A) ----

/// A record as admission handed it to the recorder, or as the archive returns it: `(ord, arrival stamp, boot, seq)`
/// (a refused frame: boot and seq 0).
type Stamped = (u64, u64, u64, u64);

/// Recorded delivery: the archive's records merged back into one stream. Merged by `ord`, the one order every lane
/// shares; neither `(boot, seq)` (a bare heartbeat repeats a seq, a later boot may have a smaller id) nor the
/// stamps (equal stamps tie) restore it.
fn merge(mut archive: Vec<Stamped>) -> Vec<Stamped> {
    archive.sort_by_key(|r| r.0);
    archive
}

/// The model, arrival stamps: recorded delivery equals the admission log, record for record, with the stamps
/// admission took.
fn delivered_again(log: &[Stamped], archive: Vec<Stamped>) -> bool {
    merge(archive) == log
}

#[test]
fn plant_i4_merge_by_boot_seq() {
    // a second boot with a smaller id, interleaved; a bare heartbeat repeating seq 1
    let log = [(1, 10, 9, 1), (2, 20, 2, 1), (3, 30, 9, 1), (4, 40, 9, 2)];
    assert!(delivered_again(&log, vec![log[3], log[1], log[0], log[2]]));
}

#[test]
fn plant_i4_stamp_recomputed() {
    let log = [(1, 10, 9, 1), (2, 20, 2, 1)];
    assert!(!delivered_again(&log, vec![(1, 0, 9, 1), (2, 20, 2, 1)]));
    assert!(!delivered_again(&log, vec![(1, 15, 9, 1), (2, 20, 2, 1)]));
}

#[test]
fn today_i4_arrival_stamps_stored() {
    use unievent_conformance::archive::{declaration, heartbeat, raw_at, small, Session};
    use unievent_record::{recover, Body, Mode};
    let decls = [declaration(1, 9, true), declaration(1, 2, false), declaration(3, 5, true)];
    let mut s = Session::open(small(400), &decls);
    for i in 0..30u64 {
        let k = (i % 3) as usize;
        let seq = i / 3 + 1;
        let _ = s.deliver(decls[k].identity.stream.0, &raw_at(&decls[k], seq, &[i as u8; 33], 33 * seq));
        let _ = s.deliver(decls[k].identity.stream.0, &heartbeat(&decls[k], seq));
        let _ = s.deliver(decls[k].identity.stream.0, &heartbeat(&decls[k], seq));
    }
    let _ = s.deliver(3, b"refused");
    let id = |b: &[u8]| (u64::from_le_bytes(b[24..32].try_into().unwrap()), u64::from_le_bytes(b[32..40].try_into().unwrap()));
    let log: Vec<Stamped> = s.log.iter().map(|l| (l.ord, l.arrival_ns, if l.refused.is_some() { (0, 0) } else { id(&l.bytes) })).map(|(o, t, (b, q))| (o, t, b, q)).collect();
    let file = s.close();
    let archive: Vec<Stamped> = recover(&file, Mode::PointInTime, &decls, &[])
        .map(|r| {
            r.records
                .iter()
                .filter_map(|r| match &r.body {
                    Body::Packet { boot, seq, .. } => Some((r.ord, r.arrival_ns, *boot, *seq)),
                    Body::Refused { .. } => Some((r.ord, r.arrival_ns, 0, 0)),
                    _ => None,
                })
                .rev()
                .collect()
        })
        .unwrap_or_default();
    assert!(delivered_again(&log, archive), "recorded delivery differs from the admission log of {} records", log.len());
}

#[test]
fn today_i4_json_time_written() {
    // A source declared mid-recording closes the open chunk, and the acknowledgment it owes is written then: every
    // JSON record carries the time it was written, never one before the record ahead of it.
    use unievent_conformance::archive::{declaration, raw_at, small, Session};
    use unievent_record::{recover, Body, Mode};
    let d = [declaration(1, 1, true), declaration(2, 1, true)];
    let mut s = Session::open(small(4096), &d[..1]);
    for seq in 1..=3u64 {
        let _ = s.deliver(1, &raw_at(&d[0], seq, &[7; 64], 0));
    }
    s.rec.source(&d[1], 1111).unwrap();
    let f = s.close();
    let r = recover(&f, Mode::PointInTime, &d, &[]).unwrap();
    let stamps: Vec<(u64, bool)> = r.records.iter().filter(|r| !matches!(r.body, Body::Meta { .. })).map(|r| (r.arrival_ns, matches!(r.body, Body::Json { .. }))).collect();
    let back = stamps.windows(2).find(|w| w[1].1 && w[1].0 < w[0].0);
    assert!(back.is_none() && stamps.iter().any(|s| s.1), "a JSON record stamped before the record ahead of it: {back:?} in {stamps:?}");
}

#[test]
fn today_i4_capture_decoder_replacement_keeps_epoch_allocator() {
    use unievent_capture::{Capture, replay::ReplaySource};
    use unievent_conformance::words::{cd, le, th};
    // Each frame starts at TIME_HIGH and is otherwise clean: the only discontinuity is replace_decoder.
    let words: Vec<u64> = (0..3).flat_map(|k| [th(k * 64), cd(0, 1, 1, k * 64 + 1, 1), cd(32, 1, 1, k * 64 + 2, 1), cd(64, 1, 1, k * 64 + 3, 1)]).collect();
    let payload = le(&words); let mut source = ReplaySource::new(&payload, 7, 4); source.min_words = 4;
    let mut capture = Capture::with_decoder(source, unievent_evt::Evt21Decoder::new());
    let mut got = EventBatch::new(Geometry::new(320, 320));
    capture.step(&mut SoaSink::new(&mut got), &mut |_: &[u8]| {}).unwrap();
    capture.replace_decoder(unievent_evt::Evt21Decoder::new());
    while capture.step(&mut SoaSink::new(&mut got), &mut |_: &[u8]| {}).unwrap().is_some() {}
    assert_eq!(opened(&got), [1, 2], "a capture decoder restart continues the clock epoch allocator");
}


#[test]
fn today_i4_wrap_reset_boundaries() {
    let g = Geometry::new(320, 320);
    // EVT2 TIME_HIGH has 64 us granularity. At max high, next high 156 is inside the 10000 us allowance;
    // 157 is outside. Test adjacent representable high units, not unencodable one-us differences.
    for (next, wraps) in [(155u32, true), (156, true), (157, false)] {
        let bytes: Vec<u8> = [0x8FFF_FFFFu32, 0x1040_0000, 0x8000_0000 | next, 0x1040_0000].iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut d = AnyDecoder::new(EvtFormat::Evt2, Some(g), WordOrder::Native, TimeBase::Absolute);
        let mut got = EventBatch::new(g); d.decode(&bytes, &mut SoaSink::new(&mut got));
        let expected = [17_179_869_121, u64::from(next) * 64 + 1 + if wraps { 17_179_869_184 } else { 0 }];
        assert_eq!((got.t(), d.counters().time_loops, opened(&got)), (&expected.map(|t| t as i64)[..], u64::from(wraps), if wraps { vec![1] } else { vec![1, 2] }), "EVT2 boundary high={next}");
    }
    for (tolerant, previous, next, wraps) in [(false, 268_435_455u64, 0u64, true), (false, 268_435_455, 1, false), (true, 134_217_728, 1, false), (true, 134_217_728, 0, true), (true, 134_217_729, 0, true)] {
        let bytes: Vec<u8> = [0x8000_0000_0000_0000 | previous << 32, 0x1040_0000_0000_0001, 0x8000_0000_0000_0000 | next << 32, 0x1040_0000_0000_0001].iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut d = unievent_evt::Evt21Decoder::new().with_time_base(TimeBase::Absolute).with_tolerant_wrap(tolerant);
        let mut got = EventBatch::new(g); d.decode(&bytes, &mut SoaSink::new(&mut got));
        let expected = [previous * 64 + 1, next * 64 + 1 + if wraps { 17_179_869_184 } else { 0 }];
        assert_eq!((got.t(), d.counters().time_loops, opened(&got)), (&expected.map(|t| t as i64)[..], u64::from(wraps), if wraps { vec![1] } else { vec![1, 2] }), "EVT21 boundary tolerant={tolerant}, high={previous}->{next}");
    }
    for (next, wraps) in [(951u16, true), (952, true), (953, false)] {
        let bytes: Vec<u8> = [0x8BB8u16, 0x0001, 0x6001, 0x2801, 0x8000 | next, 0x6001, 0x2801].iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut d = AnyDecoder::new(EvtFormat::Evt3, Some(g), WordOrder::Native, TimeBase::Absolute);
        let mut got = EventBatch::new(g); d.decode(&bytes, &mut SoaSink::new(&mut got));
        let expected = [12_288_001, u64::from(next) * 4096 + 1 + if wraps { 16_777_216 } else { 0 }];
        assert_eq!((got.t(), d.counters().time_loops, opened(&got)), (&expected.map(|t| t as i64)[..], u64::from(wraps), if wraps { vec![1] } else { vec![1, 2] }), "EVT3 boundary high=3000->{next}");
    }
}

// Session and backends: the GenX320's clock epochs and wraps.
mod session_backend_util;

#[test]
fn today_i4_genx320_clock_reset_opens_epoch() {
    // A sensor clock reset inside a boot (TIME_HIGH falling back by about 10 s) stamped every packet
    // epoch 1. The words from the reset's TIME_HIGH on now go out in epoch 2, which a Clock record opens before them,
    // and a session admits the stream.
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults};
    use unievent_backend_genx320::{Genx320, Options};
    use unievent_conformance::words::{cd, th};
    let t = 10_000_064u64;
    let frames = session_backend_util::genx_frames(&[
        vec![th(t), cd(0, 1, 1, t + 3, 1)],
        vec![th(t + 64), cd(0, 2, 1, t + 70, 1), th(128), cd(0, 3, 1, 130, 1), th(192), cd(0, 4, 1, 200, 1)],
        vec![th(256), cd(0, 5, 1, 260, 1)],
    ]);
    let mut b = Genx320::new(FakeDevice::new(frames.clone(), FakeFaults::default()), Options::default()).unwrap();
    let (polled, err) = session_backend_util::poll_all(&mut b);
    let shape: Vec<(&str, u64)> = polled.iter().map(|p| (p.kind, p.epoch)).collect();
    let after: Vec<(u64, u64)> = polled.iter().filter(|p| p.kind == "raw" && p.epoch == 2).filter_map(|p| p.ticks).collect();
    let mut s = unievent_session::Builder::new(unievent_session::Config::default()).unwrap();
    let now = std::time::Instant::now();
    s.clock(std::sync::Arc::new(move || now));
    let sub = s.subscribe("all", unievent_session::Lane { credits: 64, control: 16, policy: unievent_session::Policy::Required { fail: false } }).unwrap();
    let h = s.start(Genx320::new(FakeDevice::new(frames, FakeFaults::default()), Options::default()).unwrap()).finish(std::time::Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    drop(sub);
    let clocks = shape.iter().filter(|s| s.0 == "clock").count();
    assert!(
        err.is_none() && clocks == 2 && shape.iter().position(|s| *s == ("clock", 2)) < shape.iter().position(|s| *s == ("raw", 2)) && after.iter().all(|&(lo, _)| lo < 1 << 20) && h.refused == 0,
        "packets (kind, epoch) {shape:?}; epoch 2 spans {after:?}; session refused {}",
        h.refused
    );
}

#[test]
fn today_i4_genx320_wrap_survives_loss() {
    // The live decoder counted a wrap only when TIME_HIGH fell from the very top of its range to 0, so
    // a frame lost across the 2^34 us wrap made every later tick lose a whole wrap (4 h 46 min). The tolerant rule
    // counts the wrap: the frame after the loss carries ticks past 2^34.
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults};
    use unievent_backend_genx320::{Genx320, Options};
    use unievent_conformance::words::{cd, th};
    let top = (1u64 << 34) - 6400;
    let frames = session_backend_util::genx_frames(&[
        vec![th(top), cd(0, 1, 1, top + 1, 1)],
        vec![th(top + 3200), cd(0, 1, 1, top + 3201, 1)],
        vec![th(3200), cd(0, 2, 1, 3201, 1)],
        vec![th(6400), cd(0, 3, 1, 6401, 1)],
    ]);
    let mut b = Genx320::new(FakeDevice::new(frames, FakeFaults { lose: Some(1), ..FakeFaults::default() }), Options::default()).unwrap();
    let (polled, _) = session_backend_util::poll_all(&mut b);
    let raw: Vec<(u64, Option<(u64, u64)>)> = polled.iter().filter(|p| p.kind == "raw").map(|p| (p.epoch, p.ticks)).collect();
    assert!(
        raw.len() == 3 && raw[1..].iter().all(|&(e, t)| e == 1 && t.is_some_and(|(_, hi)| hi > 1 << 34)),
        "(epoch, ticks) of the raw packets around a lost frame at the wrap: {raw:?}"
    );
}

#[test]
fn today_i4_genx320_resets_past_the_limit_or_unpublished_open_epochs() {
    // Regression: a frame with more sensor clock resets than the backend splits (4) published the later ones in the
    // last epoch, and a reset seen only in bytes not published (a cleared frame without its marker) opened no epoch, so
    // the next frame's ticks ran back inside one epoch. The first frame here holds six resets: it is published up to
    // the fifth, the rest withheld, and the next frame opens its own epoch; then a markerless frame holding a reset
    // is withheld whole and the frame after it opens one too.
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults, Recorded};
    use unievent_backend_genx320::{Genx320, Options};
    use unievent_capture::FrameMeta;
    use unievent_conformance::words::{cd, le, th, MARKER};
    let t = 10_000_064u64;
    let mut many = Vec::new();
    for k in 0..6u64 {
        many.extend([th(t + 64 * k), cd(0, 1, 1, t + 64 * k + 1, 1), th(128 + 64 * k), cd(0, 2, 1, 129 + 64 * k, 1)]);
    }
    let words: Vec<Vec<u64>> = vec![
        [vec![th(t - 64), cd(0, 1, 1, t - 60, 1)], vec![MARKER]].concat(),
        [many, vec![MARKER]].concat(),
        vec![th(t + 1024), cd(0, 3, 1, t + 1030, 1), MARKER],
        // no marker, and a reset inside
        vec![th(t + 2048), cd(0, 4, 1, t + 2050, 1), th(4096), cd(0, 5, 1, 4100, 1)],
        vec![th(4160), cd(0, 6, 1, 4170, 1), MARKER],
    ];
    let frames: std::sync::Arc<[Recorded]> = words
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let data = le(w);
            (data.clone(), FrameMeta { sequence: i as u32, timestamp_us: 1_000_000 + 4000 * i as i64, error: false, bytesused: data.len() as u32 })
        })
        .collect();
    let mut b = Genx320::new(FakeDevice::new(frames, FakeFaults::default()).clearing(), Options::default()).unwrap();
    let (polled, err) = session_backend_util::poll_all(&mut b);
    // epoch of each frame's first RawPacket: frames 0, 2 and 4 publish; frame 1 opens four epochs inside it
    // the prefix of frame 1 stays in frame 0's epoch (the reset in its withheld suffix once opened an epoch
    // before it); every epoch is opened by a Clock before its first RawPacket
    let raws: Vec<u64> = polled.iter().filter(|p| p.kind == "raw").map(|p| p.epoch).collect();
    let clocks = polled.iter().filter(|p| p.kind == "clock").count();
    let mut epochs = raws.clone();
    epochs.dedup();
    let opened = polled.windows(2).all(|w| w[1].kind != "raw" || w[1].epoch == w[0].epoch || w[0].kind == "clock");
    assert!(err.is_none() && clocks == 7 && raws.get(1) == Some(&1) && epochs == [1, 2, 3, 4, 5, 6, 7] && opened, "clock records {clocks}; RawPacket epochs {raws:?}");
}

#[test]
fn today_i4_genx320_withheld_resets_clear_the_time_base() {
    // Regression: past RESETS sensor clock resets in a frame, the frame is published up to the first it cannot
    // represent; the capture's decoder read the withheld rest, a subscriber's did not, so the next frame's words before
    // its first TIME_HIGH were placed at the capture's time base by one and at the published prefix's by the other,
    // 10 s apart, and only the epoch labels were tested. A withheld suffix now clears the time base on both sides:
    // a subscriber following the counters (the generic Follow) sets the next frame's leading word aside, as the
    // capture's ledger counts it, and places the words after its TIME_HIGH where the capture does.
    use unievent_backend::{Backend, Discontinuity, Follow, Poll};
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults};
    use unievent_backend_genx320::{Genx320, Options};
    use unievent_conformance::words::{cd, th};
    use unievent_contract::Record;
    let t = 10_000_064u64;
    let mut many = Vec::new();
    for k in 0..6u64 {
        many.extend([th(t + 64 * k), cd(0, 1, 1, t + 64 * k + 1, 1), th(128 + 64 * k), cd(0, 2, 1, 129 + 64 * k, 1)]);
    }
    // the frame after: one word before its TIME_HIGH (y 7), one after it (y 8)
    let frames = session_backend_util::genx_frames(&[vec![th(t - 64), cd(0, 1, 1, t - 60, 1)], many, vec![cd(0, 7, 1, 515, 1), th(512), cd(0, 8, 1, 513, 1)]]);
    let mut b = Genx320::new(FakeDevice::new(frames, FakeFaults::default()), Options::default()).unwrap();
    let accounts = b.accounts();
    let mut follow = Follow::default();
    let mut d = unievent_evt::Evt21Decoder::new().with_geometry(320, 320).with_time_base(TimeBase::Absolute).with_tolerant_wrap(true);
    let mut got = EventBatch::new(Geometry { width: 320, height: 320 });
    loop {
        match b.poll(std::time::Instant::now() + std::time::Duration::from_millis(20)) {
            Ok(Poll::Packet(p)) => {
                match follow.before(&p) {
                    Discontinuity::None => {}
                    Discontinuity::Gap => d.gap(),
                    Discontinuity::Possible => d.possible_gap(),
                    Discontinuity::Boot => {}
                }
                if let Record::RawPacket(bytes) = p.record {
                    d.decode_frame(bytes, &mut SoaSink::new(&mut got));
                }
            }
            Ok(Poll::Ended) | Err(_) => break,
            Ok(Poll::Pending) => {}
        }
    }
    let at = |y: u16| got.y().iter().zip(got.t()).filter(|(&e, _)| e == y).map(|(_, &t)| t).collect::<Vec<_>>();
    let set_aside = accounts.lock().unwrap().as_ref().map(|a| a.decoder.counters().events_before_base);
    assert!(
        at(7).is_empty() && at(8) == [513] && set_aside == Some(1) && d.counters().events_before_base == 1,
        "the word before the next frame's TIME_HIGH placed at {:?}, the one after at {:?}; set aside by the capture {set_aside:?}, by the subscriber {}",
        at(7),
        at(8),
        d.counters().events_before_base
    );
}

#[test]
fn today_i4_reset_first_time_high_nonnegative() {
    let g = Geometry::new(320, 320);
    let cases = [
        (EvtFormat::Evt2, [0x8000_1000u32, 0x1040_0000, 0x8000_0002, 0x1040_0000].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>()),
        (EvtFormat::Evt21, [0x8000_1000_0000_0000u64, 0x1040_0000_0000_0001, 0x8000_0002_0000_0000, 0x1040_0000_0000_0001].iter().flat_map(|w| w.to_le_bytes()).collect()),
        (EvtFormat::Evt3, [0x8400u16, 0x0001, 0x6001, 0x2801, 0x8002, 0x6001, 0x2801].iter().flat_map(|w| w.to_le_bytes()).collect()),
    ];
    let mut failures = Vec::new();
    for (format, bytes) in cases {
        for split in 0..=bytes.len() {
            let mut d = AnyDecoder::new(format, Some(g), WordOrder::Native, TimeBase::FirstTimeHigh);
            let mut got = EventBatch::new(g);
            d.decode(&bytes[..split], &mut SoaSink::new(&mut got));
            d.decode(&bytes[split..], &mut SoaSink::new(&mut got));
            if !(got.t().len() == 2 && got.t().iter().all(|&t| t >= 0) && opened(&got) == [1, 2]) { failures.push(format!("{format:?} split {split}: {:?}", got.t())); }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

#[test]
fn today_i4_file_live_same_time_high_fall() {
    use unievent_conformance::words::{cd, le, th, MARKER};
    let bytes = le(&[th(3u64 << 32), cd(0, 1, 1, (3u64 << 32) + 1, 1), th(0), cd(0, 1, 1, 1, 1), MARKER]);
    let g = Geometry::new(320, 320);
    let mut file = unievent_evt::Evt21Decoder::new().with_time_base(TimeBase::Absolute);
    let mut live = unievent_evt::Evt21Decoder::new().with_time_base(TimeBase::Absolute).with_tolerant_wrap(true);
    let (mut a, mut b) = (EventBatch::new(g), EventBatch::new(g));
    file.decode(&bytes, &mut SoaSink::new(&mut a));
    live.decode_frame(&bytes, &mut SoaSink::new(&mut b));
    assert_eq!((a.t(), file.counters().time_loops, opened(&a)), (b.t(), live.counters().time_loops, opened(&b)), "file/live TIME_HIGH classification");
}

#[test]
fn today_i4_uneven_brackets_prefer_nominal_rate() {
    let s = [Sample { tick: 0, before_ns: Some(0), after_ns: 1_000 }, Sample { tick: 1_000, before_ns: Some(1_000_000), after_ns: 1_001_500 }];
    let m = HostMapping::fit(&US, &s).unwrap();
    assert_eq!(m.skew_ppb, 0, "zero skew fits every bracket: {m:?}");
    assert!(m.offset_ns >= 0 && m.offset_ns <= 1_000 && m.uncertainty_ns.unwrap() >= 750);
}

#[test]
fn today_i4_wire_clock_opening_reason() {
    use unievent_contract::{Coverage, Entries, Extensions, Packet, Record};
    use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, StreamId};
    let p = Packet { stream: StreamId(1), boot: BootId(1), contract: 1, seq: 1, clock_epoch: ClockEpochId(1), tick_hz: 1_000_000, ticks: None, config: ConfigRef::Transition(ConfigEpochId(0)), coverage: Coverage::Packet, evidence: Entries::from(&[][..]), extensions: Extensions::NONE, record: Record::Clock { wrap_bits: 34, reason: unievent_contract::ClockReason::Declared } };
    let mut b = [0; 92];
    p.encode(&mut b).unwrap();
    assert_ne!(b[81], 0, "Clock opening reason must survive the wire");
    assert_eq!(b[15], 1, "new encoders identify wire minor 1");
    for reason in [unievent_contract::ClockReason::Declared, unievent_contract::ClockReason::Reset, unievent_contract::ClockReason::Restart] {
        let p = Packet { record: Record::Clock { wrap_bits: 34, reason }, ..p };
        p.encode(&mut b).unwrap();
        assert_eq!(Packet::decode(&b).unwrap().record, p.record, "clock reason round trip");
    }
    b[15] = 0;
    b[81] = 0;
    let n = b.len() - 4;
    let crc = Packet::sealing_crc(&b[..n]).unwrap();
    b[n..].copy_from_slice(&crc.to_le_bytes());
    assert!(matches!(Packet::decode(&b).unwrap().record, Record::Clock { reason: unievent_contract::ClockReason::Unknown, .. }), "legacy clock reason stays unknown");
}

#[test]
fn today_i4_bracket_fit_uses_every_constraint() {
    let s = [Sample { tick: 0, before_ns: Some(0), after_ns: 0 }, Sample { tick: 1_000, before_ns: Some(1_000_900), after_ns: 1_001_100 }, Sample { tick: 2_000, before_ns: Some(1_999_000), after_ns: 2_003_000 }];
    let m = HostMapping::fit(&US, &s).unwrap();
    assert!(s.iter().all(|s| { let at = m.host_ns(s.tick).unwrap(); s.before_ns.unwrap() <= at && at <= s.after_ns }), "feasible bracket constraints must constrain the fit: {m:?}");
}

fn cw_clock_reasons<'a>(source: &mut impl unievent_backend::Backend<'a>) -> Vec<unievent_contract::ClockReason> {
    let mut reasons = Vec::new();
    for _ in 0..1024 {
        match source.poll(std::time::Instant::now() + std::time::Duration::from_millis(10)).unwrap() {
            unievent_backend::Poll::Packet(p) => if let unievent_contract::Record::Clock { reason, .. } = p.record { reasons.push(reason); },
            unievent_backend::Poll::Ended => return reasons,
            unievent_backend::Poll::Pending => {},
        }
    }
    panic!("finite clock test source did not finish");
}

#[test]
fn today_i4_sources_report_clock_reasons() {
    use unievent_backend::Backend;
    use unievent_contract::ClockReason::{Declared, Reset, Restart};
    use unievent_conformance::words::{cd, le, th};
    let mut synthetic = unievent_backend_synthetic::Synthetic::new(unievent_backend_synthetic::Options { windows: 3, reset_at: Some(1), ..Default::default() }).unwrap();
    let initial = cw_clock_reasons(&mut synthetic);
    synthetic.restart().unwrap();
    let restarted = cw_clock_reasons(&mut synthetic);
    assert_eq!((initial, restarted), (vec![Declared, Reset], vec![Restart, Reset]), "synthetic clock reasons");
    let frames = session_backend_util::genx_frames(&[vec![th(10_000_064), cd(0, 1, 1, 10_000_065, 1)], vec![th(128), cd(0, 1, 1, 129, 1)]]);
    let mut genx = unievent_backend_genx320::Genx320::new(unievent_backend_genx320::fake::FakeDevice::new(frames, Default::default()), Default::default()).unwrap();
    let initial = cw_clock_reasons(&mut genx);
    genx.restart().unwrap();
    let restarted = cw_clock_reasons(&mut genx);
    assert_eq!((initial, restarted), (vec![Declared, Reset], vec![Restart, Reset]), "GenX320 clock reasons");
    let bytes = le(&[th(0), cd(0, 1, 1, 1, 1)]);
    let mut replay = unievent_backend_replay::Replay::open(&bytes, unievent_backend_replay::Options { stream: unievent_core::StreamId(1), boot: unievent_core::BootId(1), sensor: "test", window: 64, max_packet: 512, mode: unievent_backend_replay::Mode::Freewheel }).unwrap();
    let initial = cw_clock_reasons(&mut replay);
    replay.restart().unwrap();
    let restarted = cw_clock_reasons(&mut replay);
    assert_eq!((initial, restarted), (vec![Declared], vec![Restart]), "replay clock reasons");
}
