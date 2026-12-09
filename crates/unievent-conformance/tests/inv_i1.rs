//! I1, accounting with units, intervals and coverage. Over a closed interval of one count-preserving stage, in one
//! unit, `admitted = delivered + lost + pending`, intentional exclusions being incidents with their own cause. Every
//! incident is an interval `[lo, hi]` holding its true count in its own unit, so the true `lost` must lie in
//! `[Σlo, Σhi]`. Pending is 0 at completion. "Unknown" is `[0, ∞)`, never 0. A loss the stage can count is reported
//! exact; one it cannot count is reported uncertain, never exact, even when it was 0. An uncertain incident must not
//! hide an exact one: every cause whose truth is known holds it on its own.

use unievent_capture::replay::{ReplayFaults, ReplaySource};
use unievent_capture::{Capture, Injection};
use unievent_conformance::gen::{chunks, events, splits, Rng};
use unievent_conformance::words::{cd, le, sensor, th, Events};
use unievent_core::count::{Certainty, Count, Unit};
use unievent_core::Geometry;
use unievent_stream::{EventBatch, SoaSink};
use unievent_evidence::{Cause, LossLedger, Stage};
use unievent_evt::encode::{encode_evt2, encode_evt21, encode_evt3};
use unievent_evt::evt21::MARKER_SCAN_WORDS;
use unievent_evt::{AnyDecoder, Decoder, Evt21Decoder, EvtFormat, TimeBase, WordOrder};

/// The model, balance: I1 for one stage over a closed interval, in one unit.
fn closes(unit: Unit, admitted: u64, delivered: u64, pending: u64, incidents: &[Count], complete: bool) -> bool {
    if (complete && pending != 0) || incidents.iter().any(|c| c.unit() != unit) {
        return false;
    }
    let Some(lost) = admitted.checked_sub(delivered + pending) else { return false };
    let lo: u64 = incidents.iter().map(|c| c.lo()).sum();
    let hi: Option<u64> = incidents.iter().try_fold(0u64, |s, c| c.hi().map(|h| s + h));
    lo <= lost && hi.map_or(true, |h| lost <= h)
}

/// The model, per cause. Repeated incidents of one cause in one unit are summed into the cause's total. A truth row
/// `(cause, unit, true count, precision owed)` separates what the fixture knows from what the stage can know: each
/// total with a row holds the count at exactly the precision owed, never wider than the stage can count nor more
/// exact than it can know. A row has its incident unless it owes an exact 0, which absence reports: one owed
/// `Bounded` or `Unknown` has it even when nothing was lost. Returns the totals in `unit` for the balance, each known
/// one as its exact truth, so the width of one cause cannot hide an undercount by another; `None` when a check fails.
fn by_cause(incidents: &[(Cause, Count)], truth: &[(Cause, Unit, u64, Certainty)], unit: Unit) -> Option<Vec<Count>> {
    let mut totals: Vec<(Cause, Count)> = Vec::new();
    for &(c, n) in incidents {
        match totals.iter_mut().find(|t| t.0 == c && t.1.unit() == n.unit()) {
            Some(t) => t.1 = sum(t.1, n),
            None => totals.push((c, n)),
        }
    }
    let known = |c: Cause, u: Unit| truth.iter().find(|t| t.0 == c && t.1 == u);
    if totals.iter().any(|&(c, n)| known(c, n.unit()).is_some_and(|t| !n.contains(t.2) || n.certainty() != t.3))
        || truth.iter().any(|t| (t.2 > 0 || t.3 != Certainty::Exact) && !totals.iter().any(|&(c, n)| c == t.0 && n.unit() == t.1))
    {
        return None;
    }
    Some(totals.iter().filter(|(_, n)| n.unit() == unit).map(|&(c, n)| known(c, unit).map_or(n, |t| Count::exact(unit, t.2))).collect())
}

fn sum(a: Count, b: Count) -> Count {
    match (a.hi(), b.hi()) {
        (Some(x), Some(y)) => Count::between(a.unit(), a.lo() + b.lo(), x + y).unwrap(),
        _ => Count::at_least(a.unit(), a.lo() + b.lo()),
    }
}

// ---- planted defects: the model must reject each ----

#[test]
fn plant_i1_unknown_recorded_as_zero() {
    let e = |n| Count::exact(Unit::Events, n);
    assert!(!closes(Unit::Events, 10, 7, 0, &[e(0)], true));
    assert!(closes(Unit::Events, 10, 7, 0, &[Count::at_least(Unit::Events, 0)], true));
}

#[test]
fn plant_i1_incident_in_another_unit() {
    assert!(!closes(Unit::Events, 10, 7, 0, &[Count::exact(Unit::Bytes, 3)], true));
    assert!(closes(Unit::Events, 10, 7, 0, &[Count::exact(Unit::Events, 3)], true));
}

#[test]
fn plant_i1_double_counted_incident() {
    let e = |n| Count::exact(Unit::Events, n);
    assert!(!closes(Unit::Events, 10, 7, 0, &[e(3), e(3)], true));
    assert!(closes(Unit::Events, 10, 7, 0, &[e(3)], true));
}

#[test]
fn plant_i1_pending_left_at_completion() {
    assert!(!closes(Unit::Bytes, 10, 7, 3, &[], true));
    assert!(closes(Unit::Bytes, 10, 7, 3, &[], false));
}

/// 5 of 10 events lost out of geometry, 2 counted; a ragged tail recorded as "unknown events" that truly held none.
const MASKED: [(Cause, Count); 2] = [(Cause::OutOfGeometry, Count::exact(Unit::Events, 2)), (Cause::TruncatedStream, Count::at_least(Unit::Events, 0))];

#[test]
fn plant_i1_uncertain_incident_hides_undercount() {
    let balance = by_cause(&MASKED, &[(Cause::TruncatedStream, Unit::Events, 0, Certainty::Unknown)], Unit::Events).unwrap();
    assert!(!closes(Unit::Events, 10, 5, 0, &balance, true));
    let counted = [(Cause::OutOfGeometry, Count::exact(Unit::Events, 5)), MASKED[1]];
    assert!(closes(Unit::Events, 10, 5, 0, &by_cause(&counted, &[(Cause::TruncatedStream, Unit::Events, 0, Certainty::Unknown)], Unit::Events).unwrap(), true));
}

#[test]
fn plant_i1_incident_misses_its_truth() {
    assert!(by_cause(&MASKED, &[(Cause::OutOfGeometry, Unit::Events, 5, Certainty::Exact)], Unit::Events).is_none());
    assert!(by_cause(&MASKED, &[(Cause::OutOfGeometry, Unit::Events, 2, Certainty::Exact)], Unit::Events).is_some());
}

#[test]
fn plant_i1_known_loss_without_incident() {
    assert!(by_cause(&MASKED, &[(Cause::TruncatedStream, Unit::Bytes, 3, Certainty::Exact)], Unit::Events).is_none());
    let tail = [MASKED[0], (Cause::TruncatedStream, Count::exact(Unit::Bytes, 3))];
    assert!(by_cause(&tail, &[(Cause::TruncatedStream, Unit::Bytes, 3, Certainty::Exact)], Unit::Events).is_some());
}

#[test]
fn plant_i1_exact_count_widened() {
    // A decoder counts the events before its time base exactly; reported as unknown, that count would be lost.
    let before = |n| [(Cause::BeforeTimeBase, n)];
    let truth = |owed| [(Cause::BeforeTimeBase, Unit::Events, 3, owed)];
    assert!(by_cause(&before(Count::at_least(Unit::Events, 0)), &truth(Certainty::Exact), Unit::Events).is_none());
    assert!(by_cause(&before(Count::exact(Unit::Events, 3)), &truth(Certainty::Exact), Unit::Events).is_some());
    assert!(by_cause(&before(Count::at_least(Unit::Events, 0)), &truth(Certainty::Unknown), Unit::Events).is_some());
}

/// The errored-frame row of `today_i1_capture_faults_close`: the frame truly lost nothing, but the host cannot know it.
const ERRORED: (Cause, Unit, u64, Certainty) = (Cause::BufferError, Unit::Events, 0, Certainty::Unknown);

#[test]
fn plant_i1_unknown_loss_reported_exact() {
    assert!(by_cause(&[(Cause::BufferError, Count::exact(Unit::Events, 0))], &[ERRORED], Unit::Events).is_none());
    assert!(by_cause(&[(Cause::BufferError, Count::at_least(Unit::Events, 0))], &[ERRORED], Unit::Events).is_some());
}

#[test]
fn plant_i1_unknown_loss_without_incident() {
    assert!(by_cause(&[], &[ERRORED], Unit::Events).is_none());
}

#[test]
fn plant_i1_repeated_incident() {
    // Two frames dropped for one cause, 3 and 4 events: each is part of the cause's 7, not each the whole 7.
    let e = |n| Count::exact(Unit::Events, n);
    let two = [(Cause::QueueOverflow, e(3)), (Cause::QueueOverflow, e(4))];
    assert_eq!(by_cause(&two, &[(Cause::QueueOverflow, Unit::Events, 7, Certainty::Exact)], Unit::Events), Some(vec![e(7)]));
}

// ---- today's code ----

/// Today's ledger as incidents, each record in events and, for the capture and decode stages, in bytes. A record's
/// `bytes` is the lost bytes exactly only for a cut tail or a dropped buffer; for the other causes the bytes they
/// lost are unknown.
fn incidents(l: &LossLedger) -> Vec<(Cause, Count)> {
    let mut v = Vec::new();
    for r in &l.records() {
        v.push((r.cause, r.events));
        if r.stage != Stage::Io {
            let exact = matches!(r.cause, Cause::TruncatedStream | Cause::MissingFrameMarker | Cause::QueueOverflow);
            v.push((r.cause, if exact { Count::exact(Unit::Bytes, r.bytes) } else { Count::at_least(Unit::Bytes, 0) }));
        }
    }
    v
}

fn in_unit(l: &LossLedger, unit: Unit) -> Vec<Count> {
    incidents(l).into_iter().map(|i| i.1).filter(|c| c.unit() == unit).collect()
}

#[test]
fn today_i1_decoder_events_close() {
    // Valid streams of every format with events before the first TIME_HIGH, pixels outside a smaller declared
    // geometry and a ragged tail of junk (it held no event), fed in random chunks. The width is a multiple of 32, so an
    // EVT 2.1 vector word lies wholly inside or outside it.
    for seed in 0..500 {
        let mut r = Rng(1_000_000 + seed);
        let small = Geometry::new(32 * (1 + r.below(40)) as u16, 1 + r.below(720) as u16);
        let (n, t0) = (1 + r.below(2000) as usize, r.below(1 << 20) as i64);
        let ev = events(&mut r, n, Geometry::new(1280, 720), t0, 1 << 20);
        let pre = r.below(20);
        for fmt in [EvtFormat::Evt2, EvtFormat::Evt21, EvtFormat::Evt3] {
            let pre_word: Vec<u8> = match fmt {
                EvtFormat::Evt2 => (1u32 << 28 | 5).to_le_bytes().to_vec(),
                EvtFormat::Evt21 => (1u64 << 60 | 1).to_le_bytes().to_vec(),
                EvtFormat::Evt3 => (0x2u16 << 12 | 7).to_le_bytes().to_vec(),
            };
            let mut bytes: Vec<u8> = (0..pre).flat_map(|_| pre_word.clone()).collect();
            bytes.extend(match fmt {
                EvtFormat::Evt2 => encode_evt2(&ev.as_slice()).unwrap(),
                EvtFormat::Evt21 => encode_evt21(&ev.as_slice(), WordOrder::Native).unwrap(),
                EvtFormat::Evt3 => encode_evt3(&ev.as_slice()).unwrap(),
            });
            let tail = r.below(fmt.word_bytes() as u64);
            bytes.extend(std::iter::repeat(0xAB).take(tail as usize));
            let mut d = AnyDecoder::new(fmt, Some(small), WordOrder::Native, TimeBase::Absolute);
            let mut got = EventBatch::new(small);
            let mut s = SoaSink::new(&mut got);
            for ch in chunks(&bytes, &splits(&mut r, bytes.len())) {
                d.decode(ch, &mut s);
            }
            d.finish(&mut s);
            let mut l = LossLedger::new();
            l.add_decoder(d.counters(), fmt == EvtFormat::Evt3);
            // Truth, and the precision each cause owes. EVT 3 cannot count the events before its time base exactly,
            // and no decoder knows what a ragged tail held; with no such words, each knows it lost none. Out of geometry: events past the height, and past the width
            // for EVT 2 and 2.1; EVT 3 delivers single events past the width (OpenEB parity, an anomaly) and drops
            // vectors past it as `InvalidVectorBase`.
            let evt3 = fmt == EvtFormat::Evt3;
            let out = (0..n).filter(|&i| ev.y()[i] >= small.height || (!evt3 && ev.x()[i] >= small.width)).count() as u64;
            let truth = [
                (Cause::BeforeTimeBase, Unit::Events, pre, if evt3 && pre > 0 { Certainty::Unknown } else { Certainty::Exact }),
                (Cause::OutOfGeometry, Unit::Events, out, Certainty::Exact),
                (Cause::TruncatedStream, Unit::Events, 0, if tail > 0 { Certainty::Bounded } else { Certainty::Exact }),
                (Cause::TruncatedStream, Unit::Bytes, tail, Certainty::Exact),
            ];
            let admitted = ev.len() as u64 + pre;
            let balance = by_cause(&incidents(&l), &truth, Unit::Events);
            assert!(
                balance.is_some_and(|b| closes(Unit::Events, admitted, got.len() as u64, 0, &b, true)),
                "seed {seed} {fmt:?}: admitted {admitted}, delivered {}, {pre} before the time base, {tail} B tail, ledger {:?}",
                got.len(),
                l.records()
            );
        }
    }
}

/// 2000 steps of 64 us, three events each, cut into frames of exactly 256 words (31 full frames and a short one).
fn capture(payload: &[u8], faults: ReplayFaults, inject: Injection) -> (u64, LossLedger) {
    let mut src = ReplaySource::new(payload, 7, 256);
    src.min_words = 256;
    src.faults = faults;
    let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320));
    cap.inject = inject;
    let mut got = Events::default();
    while cap.step(&mut got, &mut |_: &[u8]| {}).unwrap().is_some() {}
    (got.0.len() as u64, cap.ledger().0)
}

#[test]
fn today_i1_capture_faults_close() {
    let (words, evs) = sensor(0, 2000, 3);
    let (payload, total) = (le(&words), evs.iter().flatten().count() as u64);
    let in_frame = |k: usize| evs[256 * k..256 * (k + 1)].iter().flatten().count() as u64;
    let (f, i) = (ReplayFaults::default(), Injection::default());
    // A lost or errored frame's events are unknowable to the host (an errored frame is withheld whole, never decoded);
    // a host drop decodes what it drops, so counts it.
    let (exact, unknown) = (Certainty::Exact, Certainty::Unknown);
    let cases = [
        ("clean", f, i, vec![]),
        ("frame lost, sequence advanced", ReplayFaults { lose_counted: Some(5), ..f }, i, vec![(Cause::SequenceGap, Unit::Events, in_frame(5), unknown)]),
        ("frame lost silently", ReplayFaults { lose_silent: Some(9), ..f }, i, vec![(Cause::FrameGap, Unit::Events, in_frame(9), unknown)]),
        ("errored frame, withheld whole", ReplayFaults { error_at: Some(3), ..f }, i, vec![(Cause::BufferError, Unit::Events, in_frame(3), unknown)]),
        ("frame without marker", ReplayFaults { no_marker_at: Some(4), ..f }, i, vec![(Cause::MissingFrameMarker, Unit::Events, 0, unknown)]),
        ("host queue drop", f, Injection { drop_frame: Some(12), ..i }, vec![(Cause::QueueOverflow, Unit::Events, in_frame(12), exact)]),
    ];
    for (name, faults, inject, truth) in cases {
        let (delivered, l) = capture(&payload, faults, inject);
        let balance = by_cause(&incidents(&l), &truth, Unit::Events);
        assert!(
            balance.is_some_and(|b| closes(Unit::Events, total, delivered, 0, &b, true)), // mutation anchor: today_i1_capture_faults_close
            "{name}: admitted {total}, delivered {delivered}, truth {truth:?}, ledger {:?}",
            l.records()
        );
    }
}

#[test]
fn today_i1_mid_frame_marker_cut_counted() {
    // An OTHERS word matching the marker mask inside the first 256-word frame; real data follows it. At word 10 the
    // cut spans TIME_HIGH steps (a hole in sensor time) and the next TIME_HIGH proves it; at word 254 it cuts one CD
    // word (8 bytes) and no TIME_HIGH, so the decoder cannot tell the frame's rest from stale data. Each cut is
    // counted under its own cause, whatever else the capture records.
    for (at, cause, bytes) in [(10, Cause::MarkerMidFrame, 0), (254, Cause::MarkerUnresolved, 8)] {
        let (mut words, evs) = sensor(0, 2000, 3);
        words.insert(at, 0xE000_0019_0000_0000);
        let total = evs.iter().flatten().count() as u64;
        let (delivered, l) = capture(&le(&words), ReplayFaults::default(), Injection::default());
        let before_base = cd_events(&words[256..words.iter().enumerate().skip(256).find(|(_, w)| **w >> 60 == 8).unwrap().0]);
        let truth = [(cause, Unit::Events, cd_events(&words[at + 1..256]), Certainty::Unknown), (Cause::BeforeTimeBase, Unit::Events, before_base, Certainty::Exact)];
        let balance = by_cause(&incidents(&l), &truth, Unit::Events);
        assert!(
            balance.is_some_and(|b| closes(Unit::Events, total, delivered, 0, &b, true)), // mutation anchor: today_i1_mid_frame_marker_cut_counted
            "marker at word {at}: admitted {total}, delivered {delivered}, ledger records {:?}, anomalies {:?}",
            l.records(),
            l.anomalies()
        );
        let cuts: Vec<_> = l.records().iter().filter(|r| matches!(r.cause, Cause::MarkerMidFrame | Cause::MarkerUnresolved)).map(|r| (r.stage, r.cause, r.bytes)).collect();
        assert_eq!(cuts, [(Stage::Decode, cause, bytes)], "marker at word {at}: decoder cut records, ledger {:?}", l.records());
    }
}

/// Events in the CD words of `words`.
fn cd_events(words: &[u64]) -> u64 {
    words.iter().filter(|&&w| w >> 61 == 0).map(|&w| (w as u32).count_ones() as u64).sum()
}

#[test]
fn today_i1_unvouched_boundary_loss_recorded() {
    // Regression: frames of 4 words, the fourth lost silently behind a host step of two periods, with no sequence
    // gap and (first stream) no hole in sensor time. Every admitted event is delivered or held by a record: the lost
    // frame's 3 by the boundary nobody vouched for (events unknown), the survivor's words before its first TIME_HIGH
    // exactly.
    let unit = |t: u64| vec![th(t), cd(0, 1, 1, t + 1, 1), cd(32, 2, 0, t + 2, 1), cd(64, 3, 1, t + 3, 1)];
    let c = |x0: u16, t: u64| cd(x0, 9, 1, t, 1);
    let cases = [
        ("one-unit step", [unit(0), unit(64), unit(128), vec![c(0, 140), th(192), c(32, 193), c(64, 194)], vec![c(96, 200), c(128, 201), th(192), c(160, 202)], unit(256)].concat(), 2),
        ("no TIME_HIGH", [unit(0), unit(64), unit(128), unit(192), vec![c(0, 196), c(32, 197), c(64, 198), c(96, 199)], unit(256)].concat(), 4),
    ];
    for (name, words, unplaced) in cases {
        let payload = le(&words);
        let mut src = ReplaySource::new(&payload, 7, 4);
        (src.min_words, src.faults) = (4, ReplayFaults { lose_silent: Some(3), ..ReplayFaults::default() });
        let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320));
        let mut got = Events::default();
        while cap.step(&mut got, &mut |_: &[u8]| {}).unwrap().is_some() {}
        let l = cap.ledger().0;
        let truth = [(Cause::BeforeTimeBase, Unit::Events, unplaced, Certainty::Exact), (Cause::CoverageGap, Unit::Events, 3, Certainty::Unknown)];
        let balance = by_cause(&incidents(&l), &truth, Unit::Events);
        let total = cd_events(&words);
        assert!(
            balance.is_some_and(|b| closes(Unit::Events, total, got.0.len() as u64, 0, &b, true)), // mutation anchor: today_i1_unvouched_boundary_loss_recorded
            "{name}: admitted {total}, delivered {}, ledger {}",
            got.0.len(),
            l.to_json()
        );
    }
}

#[test]
fn today_i1_unread_marker_suffix_uncertain() {
    // Regression: past a marker matched inside the frame, the decoder leaves no byte unjudged without a record: a
    // suffix past its scan budget (a run of markers longer than the budget, then data), and, with no zero-padding
    // guarantee declared, data behind a zero word, which to the decoder is an empty CD word.
    let m = 0xE000_0019_0000_0000;
    for (name, after) in [
        ("scan budget exhausted on markers", [vec![m; MARKER_SCAN_WORDS], vec![cd(0, 2, 1, 6470, 1), m]].concat()),
        ("data behind a zero word", vec![cd(0, 2, 1, 6470, 1), 0, cd(32, 3, 1, 6471, 1), m]),
    ] {
        let words = [vec![th(6400), cd(0, 1, 1, 6401, 1), th(6464), m], after].concat();
        let mut d = Evt21Decoder::new();
        let mut got = Events::default();
        d.decode_frame(&le(&words), &mut got);
        let mut l = LossLedger::new();
        l.add_decoder(d.counters(), false);
        let total = cd_events(&words);
        let truth = [(Cause::MarkerUnresolved, Unit::Events, total - 1, Certainty::Unknown)];
        let balance = by_cause(&incidents(&l), &truth, Unit::Events);
        assert!(
            balance.is_some_and(|b| closes(Unit::Events, total, got.0.len() as u64, 0, &b, true)), // mutation anchor: today_i1_unread_marker_suffix_uncertain
            "{name}: admitted {total}, delivered {}, ledger {}",
            got.0.len(),
            l.to_json()
        );
    }
}

#[test]
fn today_i1_injected_drop_keeps_marker_uncertainty() {
    // Regression: a host drop of a frame holding a false marker two words before its end. The drop decodes what it
    // drops on a copy of the decoder, which cannot tell the CD word after the false marker from stale data: the drop
    // holds the events it decoded and an unknown number more, never an exact count of the decoded prefix.
    let (mut words, evs) = sensor(0, 2000, 3);
    words.insert(256 + 254, 0xE000_0019_0000_0000);
    let admitted = evs.iter().flatten().count() as u64;
    let (delivered, l) = capture(&le(&words), ReplayFaults::default(), Injection { drop_frame: Some(1), ..Injection::default() });
    let truth = [(Cause::QueueOverflow, Unit::Events, cd_events(&words[256..512]), Certainty::Unknown)];
    let balance = by_cause(&incidents(&l), &truth, Unit::Events);
    assert!(
        balance.is_some_and(|b| closes(Unit::Events, admitted, delivered, 0, &b, true)),
        "admitted {admitted}, delivered {delivered}, truth {truth:?}, ledger {}",
        l.to_json()
    );
}

#[test]
fn today_i1_subword_replay_tail_counted() {
    let (words, _) = sensor(0, 4, 2);
    let all = le(&words);
    for len in 1..=17 {
        let payload = &all[..len];
        let mut cap = Capture::new(ReplaySource::new(payload, 1, 4));
        while cap.step(&mut Events::default(), &mut |_: &[u8]| {}).unwrap().is_some() {}
        let l = cap.ledger().0;
        let delivered = cap.acct.bytes_valid;
        let tail = len as u64 % 8;
        let truth = [(Cause::MissingFrameMarker, Unit::Bytes, tail, Certainty::Exact), (Cause::MissingFrameMarker, Unit::Events, 0, if tail == 0 { Certainty::Exact } else { Certainty::Unknown })];
        let balance = by_cause(&incidents(&l), &truth, Unit::Bytes);
        assert!(
            balance.is_some_and(|b| closes(Unit::Bytes, len as u64, delivered, 0, &b, true)),
            "{len}-byte recording: admitted {len} B, delivered {delivered} B, ledger {:?}",
            l.records()
        );
    }
}

#[test]
fn today_i1_frame_decode_counts_dropped_carry() {
    let mut d = Evt21Decoder::new();
    let mut s = Events::default();
    d.decode(&[0xAB], &mut s);
    d.decode_frame(&[], &mut s);
    d.finish(&mut s);
    let mut l = LossLedger::new();
    l.add_decoder(d.counters(), false);
    // One byte admitted, no whole word to deliver.
    assert!(
        closes(Unit::Bytes, d.counters().bytes_in, 0, d.pending_bytes() as u64, &in_unit(&l, Unit::Bytes), true),
        "admitted {} B, delivered 0 B, pending {} B, ledger {:?}",
        d.counters().bytes_in,
        d.pending_bytes(),
        l.records()
    );
}

// ---- input coverage and lineage ----

/// A place: `(scope, first, end)` half open per domain, in the order the domains are tried (source sequence, ticks of
/// one clock epoch, poll interval of one poller).
type Place = [Option<(u64, u64, u64)>; 3];

/// Whether places `a` and `b` share a domain in one scope and are disjoint there: their events are then apart.
fn apart(a: &Place, b: &Place) -> bool {
    a.iter().zip(b).any(|(x, y)| matches!((*x, *y), (Some((s, a0, a1)), Some((t, b0, b1))) if s == t && (a1 <= b0 || b1 <= a0)))
}

/// Whether place `a` lies wholly within `outer`: every domain `outer` carries (at least one), `a` carries in its scope
/// inside its window.
fn within(a: &Place, outer: &Place) -> bool {
    outer.iter().any(Option::is_some)
        && a.iter().zip(outer).all(|(x, o)| match (*x, *o) {
            (_, None) => true,
            (Some((s, a0, a1)), Some((t, b0, b1))) => s == t && b0 <= a0 && a1 <= b1,
            (None, Some(_)) => false,
        })
}

/// The model, coverage: an output computed from the input at `lineage` is short of every incident that may lie in
/// that input. An incident is its witnesses, each a place and a count `(lo, hi)`; equal places are not one
/// population. It lies outside only when every witness that may hold an event (`hi` not 0) is apart from the input,
/// inside when a witness holding at least one event lies wholly within the input, and is unplaced otherwise. Returns
/// the incidents inside and those unplaced; the output is complete when both are empty.
fn coverage(lineage: &Place, incidents: &[Vec<(Place, (u64, Option<u64>))>]) -> (Vec<usize>, Vec<usize>) {
    let (mut inside, mut unplaced) = (Vec::new(), Vec::new());
    for (k, ws) in incidents.iter().enumerate() {
        let live = || ws.iter().filter(|w| w.1 .1 != Some(0));
        if live().any(|w| w.1 .0 > 0 && within(&w.0, lineage)) {
            inside.push(k);
        } else if live().any(|w| !apart(&w.0, lineage)) {
            unplaced.push(k);
        }
    }
    (inside, unplaced)
}

const UNKNOWN: (u64, Option<u64>) = (0, None);

/// Connected witness groups from fixture places alone, before consulting any SDK incident.
fn groups_of(places: &[Place]) -> Vec<Vec<usize>> {
    let mut component: Vec<_> = (0..places.len()).collect();
    for a in 0..places.len() {
        for b in 0..a {
            let joined = places[a].iter().zip(&places[b]).find_map(|(x, y)| match (*x, *y) {
                (Some((s, a0, a1)), Some((t, b0, b1))) if s == t => Some(a0 < b1 && b0 < a1),
                _ => None,
            });
            if joined == Some(true) {
                let (from, to) = (component[a], component[b]);
                component.iter_mut().filter(|g| **g == from).for_each(|g| *g = to);
            }
        }
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for k in 0..places.len() {
        if let Some(g) = groups.iter_mut().find(|g| component[g[0]] == component[k]) { g.push(k); }
        else { groups.push(vec![k]); }
    }
    groups
}

#[test]
fn plant_i1_unplaced_incident_covered() {
    // A window over ticks 100..200; a receiver counter placed only by poll interval may lie in it.
    let window = [None, Some((0, 100, 200)), None];
    assert_eq!(coverage(&window, &[vec![([None, None, Some((0, 0, 50))], UNKNOWN)]]), (vec![], vec![0]));
}

#[test]
fn plant_i1_partly_placed_incident_covered() {
    // Regression: an incident of two witnesses placed outside the window and one placed by nothing it carries.
    let window = [None, Some((0, 150, 160)), None];
    let incident = vec![([Some((0, 10, 12)), Some((0, 100, 120)), None], UNKNOWN), ([Some((0, 20, 22)), Some((0, 200, 220)), None], UNKNOWN), ([Some((0, 10, 22)), None, None], UNKNOWN)];
    assert_eq!(coverage(&window, &[incident]), (vec![], vec![0]));
}

#[test]
fn plant_i1_coverage_by_a_later_domain() {
    // An incident disjoint from the window in sequence numbers lies outside it, whatever its ticks say.
    let window = [Some((0, 10, 20)), Some((0, 100, 200)), None];
    assert_eq!(coverage(&window, &[vec![([Some((0, 30, 31)), Some((0, 150, 160)), None], UNKNOWN)]]), (vec![], vec![]));
}

#[test]
fn plant_i1_inside_needs_a_held_event() {
    // A witness wholly within a window over ticks 100..200 places its incident inside only when it holds an event; one
    // that may hold none, or overlaps the window without lying in it, leaves the incident unplaced.
    let window = [None, Some((0, 100, 200)), None];
    let w = |p: Place, c| vec![(p, c)];
    assert_eq!(coverage(&window, &[w([None, Some((0, 120, 130)), None], UNKNOWN)]), (vec![], vec![0]));
    assert_eq!(coverage(&window, &[w([None, Some((0, 120, 230)), None], (1, Some(1)))]), (vec![], vec![0]));
    assert_eq!(coverage(&window, &[w([None, Some((0, 120, 130)), None], (1, Some(1)))]), (vec![0], vec![]));
}

#[test]
fn today_i1_coverage_lineage() {
    use unievent_core::ids::{BootId, ClockEpochId, StreamId};
    use unievent_evidence::{LossRecord, PollerId, Scoped, Spans};
    let to = |p: &Place| Spans {
        seq: p[0].map(|(k, a, b)| Scoped { scope: (StreamId(k as u32), BootId(0)), start: a, end: b }),
        ticks: p[1].map(|(k, a, b)| Scoped { scope: ClockEpochId(k), start: a, end: b }),
        poll: p[2].map(|(k, a, b)| Scoped { scope: PollerId(k as u32), start: a, end: b }),
    };
    // Truth, independent of how the ledger groups witnesses: 16 frames of one event each are lost, frame k at
    // sequence k % 8 of stream k / 8, ticks [10k, 10k + 10) and poll [3k, 3k + 3) of poller 0. A witness sees frames
    // [i, j) through the domains it carries and counts them exactly or as a lower bound of 0; a record set aside
    // without spans may hold any frame. An input covers frames [a, b) through the domains it names, poll possibly of
    // a poller no witness uses. Every incident holding a frame inside the input is listed; the ledger lists and places
    // inside exactly as the model does.
    let place = |r: &mut Rng, (i, j): (u64, u64), poller: u64| -> Place {
        let mut p: Place = [None; 3];
        if r.below(3) > 0 && i / 8 == (j - 1) / 8 {
            p[0] = Some((i / 8, i % 8, (j - 1) % 8 + 1));
        }
        if r.below(3) > 0 {
            p[1] = Some((0, 10 * i, 10 * j));
        }
        if r.below(3) > 0 {
            p[2] = Some((poller, 3 * i, 3 * j));
        }
        p
    };
    let frames = |r: &mut Rng| {
        let i = r.below(15);
        (i, (i + 1 + r.below(6)).min(16))
    };
    let mut r = Rng(1_100_000);
    for case in 0..2000 {
        let mut l = LossLedger::new();
        let mut seen: Vec<(Place, (u64, u64), (u64, Option<u64>))> = Vec::new();
        for k in 0..r.below(6) {
            let f = frames(&mut r);
            let mut p = place(&mut r, f, 0);
            if p.iter().all(Option::is_none) { p[2] = Some((0, 3 * f.0, 3 * f.1)); }
            let c = if r.below(2) == 0 { (f.1 - f.0, Some(f.1 - f.0)) } else { UNKNOWN };
            seen.push((p, f, c));
            let events = c.1.map_or(Count::at_least(Unit::Events, 0), |n| Count::exact(Unit::Events, n));
            l.witness(LossRecord { stage: Stage::Capture, cause: Cause::SequenceGap, frames: 1, packets: 0, words: k, bytes: 0, events, first_offset: None }, to(&p));
        }
        if r.below(2) == 0 {
            let k = seen.len();
            seen.push(([None; 3], (0, 16), (1, Some(1))));
            l.record(Stage::Decode, Cause::OutOfGeometry, k as u64, 0, Count::exact(Unit::Events, 1), None);
        }
        let (a, b) = frames(&mut r);
        let poller = r.below(2);
        let input = place(&mut r, (a, b), poller);
        let c = l.coverage(to(&input));
        let groups = groups_of(&seen.iter().map(|w| w.0).collect::<Vec<_>>());
        let mut actual_groups: Vec<Vec<usize>> = l.incidents().iter().map(|i| i.witnesses.iter().map(|w| w.record.words as usize).collect()).collect();
        actual_groups.iter_mut().for_each(|g| g.sort()); actual_groups.sort();
        let mut expected_groups = groups.clone(); expected_groups.sort();
        assert_eq!(actual_groups, expected_groups, "case {case}: coverage grouping comes from fixture witnesses");
        let ids: Vec<_> = groups.iter().map(|g| l.incidents().iter().find(|i| i.witnesses.iter().any(|w| w.record.words as usize == g[0])).unwrap().id).collect();
        let model: Vec<Vec<(Place, (u64, Option<u64>))>> = groups.iter().map(|g| g.iter().map(|&k| (seen[k].0, seen[k].2)).collect()).collect();
        let (inside, unplaced) = coverage(&input, &model);
        let named = |v: Vec<usize>| v.into_iter().map(|k| ids[k]).collect::<Vec<_>>();
        for i in l.incidents() {
            let holds = i.witnesses.iter().any(|w| w.spans.is_empty() || { let (i0, j0) = seen[w.record.words as usize].1; i0 < b && a < j0 });
            let listed = c.inside.contains(&i.id) || c.unplaced.contains(&i.id);
            assert!(!holds || listed, "case {case}: input {input:?} over frames [{a}, {b}), incident {:?} holds a frame inside, coverage {c:?}", i.id);
        }
        assert_eq!((c.lineage == to(&input), &c.inside, &c.unplaced), (true, &named(inside), &named(unplaced)), "case {case}: input {input:?}, incidents {model:?}");
    }
}

#[test]
fn today_i1_partly_placed_incident_uncovered() {
    // Regression: two sequence gaps placed in ticks [100, 120) and [200, 220), joined by a third over the sequence
    // numbers of both with no ticks. An input over ticks [150, 160) lies outside the first two, but the third cannot
    // be placed against it: its loss may lie inside, so the coverage is not complete.
    use unievent_core::ids::{BootId, ClockEpochId, StreamId};
    use unievent_evidence::{LossRecord, Scoped, Spans};
    let seq = |a, b| Some(Scoped { scope: (StreamId(0), BootId(0)), start: a, end: b });
    let ticks = |a, b| Some(Scoped { scope: ClockEpochId(0), start: a, end: b });
    let r = LossRecord { stage: Stage::Transport, cause: Cause::SequenceGap, frames: 1, packets: 0, words: 0, bytes: 0, events: Count::at_least(Unit::Events, 0), first_offset: None };
    let mut l = LossLedger::new();
    l.witness(r, Spans { seq: seq(10, 12), ticks: ticks(100, 120), ..Spans::default() });
    l.witness(r, Spans { seq: seq(20, 22), ticks: ticks(200, 220), ..Spans::default() });
    let id = l.witness(r, Spans { seq: seq(10, 22), ..Spans::default() });
    let c = l.coverage(Spans { ticks: ticks(150, 160), ..Spans::default() });
    assert!(!c.complete() && c.unplaced == [id], "coverage {c:?} of {}", l.to_json());
}

#[test]
fn today_i1_injected_drop_keeps_every_uncertainty() {
    // Regression: a host drop of a frame holding a reserved word. Decoded, the word is a record of unknown events;
    // dropped, the frame holds the events the probe decoded and an unknown number more, never an exact count.
    let (mut words, evs) = sensor(0, 2000, 3);
    words.insert(12 * 256 + 10, 0x2 << 60);
    let sent = evs.iter().flatten().count() as u64;
    let (delivered, l) = capture(&le(&words), ReplayFaults::default(), Injection { drop_frame: Some(12), ..Injection::default() });
    let truth = [(Cause::QueueOverflow, Unit::Events, cd_events(&words[12 * 256..13 * 256]), Certainty::Unknown)];
    let balance = by_cause(&incidents(&l), &truth, Unit::Events);
    assert!(
        balance.is_some_and(|b| closes(Unit::Events, sent, delivered, 0, &b, true)),
        "reserved word dropped: admitted {sent}, delivered {delivered}, truth {truth:?}, ledger {}",
        l.to_json()
    );
}

#[test]
fn today_i1_equal_windows_not_complete() {
    // Regression: A counts exactly 10 events over poll [0, 100); B, of unknown count, has the same poll window and
    // ticks [20, 30). An input over ticks [1, 9) is disjoint from B, but nothing places A's events against it: equal
    // windows supply no identity, so the coverage is not complete.
    use unievent_core::ids::ClockEpochId;
    use unievent_evidence::{LossRecord, PollerId, Scoped, Spans};
    let r = |events| LossRecord { stage: Stage::Transport, cause: Cause::SequenceGap, frames: 1, packets: 0, words: 0, bytes: 0, events, first_offset: None };
    let poll = Some(Scoped { scope: PollerId(0), start: 0, end: 100 });
    let ticks = |a, b| Some(Scoped { scope: ClockEpochId(0), start: a, end: b });
    let mut l = LossLedger::new();
    l.witness(r(Count::exact(Unit::Events, 10)), Spans { poll, ..Spans::default() });
    l.witness(r(Count::at_least(Unit::Events, 0)), Spans { ticks: ticks(20, 30), poll, ..Spans::default() });
    let c = l.coverage(Spans { ticks: ticks(1, 9), ..Spans::default() });
    assert!(!c.complete(), "equal windows: coverage {c:?} of {}", l.to_json());
}

#[test]
fn today_i1_coverage_holds_truth() {
    // The coverage against ground truth (`gen::witnessed`): no incident is left out while an event its witnesses saw
    // lies in the input, and one placed inside holds such an event.
    use unievent_conformance::gen;
    let mut r = Rng(1_200_000);
    for case in 0..5000 {
        let w = gen::witnessed(&mut r);
        let l = gen::ledger(&w);
        let c = l.coverage(gen::spans(&w.lineage));
        for i in l.incidents() {
            let holds = i.witnesses.iter().flat_map(|x| &w.witnesses[x.record.words as usize].1).any(|&e| gen::holds(&w.lineage, &w.events[e]));
            let (inside, listed) = (c.inside.contains(&i.id), c.inside.contains(&i.id) || c.unplaced.contains(&i.id));
            assert!((!holds || listed) && (!inside || holds), "case {case}: {w:?}, incident {:?} (holds {holds}), coverage {c:?}", i.id);
        }
    }
}

#[test]
fn today_i1_hole_overflow_keeps_extent() {
    // Regression: one frame whose TIME_HIGH runs 0, 256, 512, 768, 1024, then resets to 0 and jumps to 896: a fifth
    // hole, after a reset, with the hole buffer full. The fourth hole, [832, 1024), may hold missing events at 960: it
    // keeps its extent, the fifth is counted unplaced, and an input over ticks [960, 961) is never complete.
    use unievent_core::ids::ClockEpochId;
    use unievent_evidence::{Scoped, Spans};
    let words: Vec<u64> = [0, 256, 512, 768, 1024, 0, 896].iter().flat_map(|&t| [th(t), cd(0, 1, 1, t + 1, 1)]).collect();
    let (_, l) = capture(&le(&words), ReplayFaults::default(), Injection::default());
    let holes: Vec<(u64, u64)> = l.incidents().iter().flat_map(|i| &i.witnesses).filter_map(|w| w.spans.ticks).map(|s| (s.start, s.end)).collect();
    let unplaced = l.incidents().iter().flat_map(|i| &i.witnesses).any(|w| w.record.cause == Cause::SensorTimeHole && w.spans.is_empty());
    let c = l.coverage(Spans { ticks: Some(Scoped { scope: ClockEpochId(0), start: 960, end: 961 }), ..Spans::default() });
    assert!(!c.complete() && holes.contains(&(832, 1024)) && unplaced, "holes {holes:?}, coverage {c:?} of {}", l.to_json());
}

// ---- the RAW file reader's report ----

/// The sensor time (us) of a TIME_HIGH word.
fn th_us(w: u64) -> Option<u64> {
    (w >> 60 == 0x8).then_some(((w >> 32) & 0x0FFF_FFFF) << 6)
}

/// The bench's planter (`event-vision-sdk-bench plant`): the words `[a, b)` from the first TIME_HIGH at or past word `from` to
/// the first TIME_HIGH at least `span_us` later, and the sensor time `[ta, tb)` they held.
fn time_span(words: &[u64], from: usize, span_us: u64) -> (usize, usize, u64, u64) {
    let a = from + words[from..].iter().position(|&w| th_us(w).is_some()).unwrap();
    let ta = th_us(words[a]).unwrap();
    let b = a + words[a..].iter().position(|&w| th_us(w).is_some_and(|t| t >= ta + span_us)).unwrap();
    (a, b, ta, th_us(words[b]).unwrap())
}

/// One planted RAW payload: the events it lost, the sensor time `[start, end)` each removal held, and whether it ends
/// in a partial word.
struct Planted {
    name: &'static str,
    payload: Vec<u8>,
    lost: u64,
    removed: Vec<(u64, u64)>,
    ragged: bool,
}

/// The scoreboard's file faults in `words`: none, a 50 ms hole at 40 % of the words, a 4 ms drop at 60 %, both, 70
/// one-unit drops 40 units apart, a cut on a word boundary inside a 64 us unit at 90 %, and five bytes off the end.
fn planted(words: &[u64], evs: &[Option<unievent_conformance::words::Ev>]) -> Vec<Planted> {
    let held = |a: usize, b: usize| evs[a..b].iter().flatten().count() as u64;
    let without = |name, spans: Vec<(usize, usize, u64, u64)>| {
        let keep: Vec<u64> = (0..words.len()).filter(|&i| !spans.iter().any(|s| s.0 <= i && i < s.1)).map(|i| words[i]).collect();
        let lost = spans.iter().map(|s| held(s.0, s.1)).sum();
        Planted { name, payload: le(&keep), lost, removed: spans.iter().map(|s| (s.2, s.3)).collect(), ragged: false }
    };
    let n = words.len();
    let (hole, drop) = (time_span(words, n * 4 / 10, 50_000), time_span(words, n * 6 / 10, 4_000));
    let cut = n * 9 / 10 + 2;
    let first_cut = evs[cut..].iter().flatten().next().unwrap().3 as u64;
    let last = evs[n - 1].unwrap().3 as u64;
    let mut tail = le(words);
    tail.truncate(tail.len() - 3);
    vec![
        without("clean", vec![]),
        without("hole50ms", vec![hole]),
        without("drop4ms", vec![drop]),
        without("both", vec![hole, drop]),
        without("drops70", (0..70).map(|k| time_span(words, 3 * (20 + 40 * k), 64)).collect()),
        Planted { name: "trunc90", payload: le(&words[..cut]), lost: held(cut, n), removed: vec![(first_cut, first_cut + 1)], ragged: false },
        Planted { name: "tail5", payload: tail, lost: held(n - 1, n), removed: vec![(last, last + 1)], ragged: true },
    ]
}

#[test]
fn today_i1_raw_file_reports_holes() {
    // Phase B scoreboard: reading a RAW file, the reader told "exactly 0 lost" for a planted 50 ms hole and a 4 ms
    // drop its decoder had measured. A file cannot know how many events a hole in sensor time held, nor see a cut on a
    // word boundary: each removal stands in the report as a loss of unknown count holding its truth, and an input over
    // the sensor time a removal held is not complete. Sensor time away from every removal stays complete, unless a
    // ragged tail no window places is reported. 6000 TIME_HIGH 64 us apart, two events each; whole and 1 KiB chunks.
    use unievent_core::ids::ClockEpochId;
    use unievent_evidence::{Scoped, Spans};
    let (words, evs) = sensor(0, 6000, 2);
    let total = evs.iter().flatten().count() as u64;
    // a file's sensor time is scoped by its clock epoch: this stream has one, the first
    let ticks = |(a, b): (u64, u64)| Spans { ticks: Some(Scoped { scope: ClockEpochId(1), start: a, end: b }), ..Spans::default() };
    for p in planted(&words, &evs) {
        for chunk in [1 << 20, 1024] {
            let mut file = b"% format EVT21;height=320;width=320\n% end\n".to_vec();
            file.extend_from_slice(&p.payload);
            let mut rd = unievent_raw::RawReader::new(&file[..], TimeBase::FirstTimeHigh).unwrap().with_chunk_size(chunk);
            let mut got = Events::default();
            rd.decode_all(&mut got).unwrap();
            let (l, delivered) = (rd.ledger(), got.0.len() as u64);
            let lost = l.events_lost();
            // EOF cannot conceal a finite or exact sensor-hole count. Check each cause independently of the total.
            let sensor_lost = if matches!(p.name, "trunc90" | "tail5") { 0 } else { p.lost };
            let truth = [(Cause::SensorTimeHole, Unit::Events, sensor_lost, if sensor_lost == 0 { Certainty::Exact } else { Certainty::Unknown }), (Cause::Unknown, Unit::Events, if p.name == "trunc90" { p.lost } else { 0 }, Certainty::Unknown), (Cause::TruncatedStream, Unit::Bytes, if p.ragged { 5 } else { 0 }, Certainty::Exact)];
            assert!(by_cause(&incidents(&l), &truth, Unit::Events).is_some(), "{}: raw per-cause count truth, ledger {}", p.name, l.to_json());
            let complete: Vec<&(u64, u64)> = p.removed.iter().filter(|&&w| l.coverage(ticks(w)).complete()).collect();
            let clear = l.coverage(ticks((64, 128))).complete();
            assert!(
                delivered + p.lost == total && lost.contains(p.lost) && (p.lost == 0 || lost.certainty() != Certainty::Exact) && complete.is_empty() && clear != p.ragged,
                "{} in {chunk} B chunks: {} of {total} events delivered, {} lost, told {lost:?}; complete over removed sensor time {complete:?}, over [64, 128) {clear}; ledger {}",
                p.name,
                delivered,
                p.lost,
                l.to_json()
            );
        }
    }
}

#[test]
fn today_i1_interior_hole_kept() {
    // Regression: frames of 4 words. Frame 0 holds TIME_HIGH 0; frame 1 is lost with the sequence advanced; frame 2
    // holds TIME_HIGH 0, then 256: a hole in [64, 256) inside delivered frame 2, after its first TIME_HIGH, which no
    // sequence gap explains. Regular frames follow. An input over frame 2 and ticks [128, 129) may miss data there:
    // never complete. Then `gen::holed`: every hole a delivered frame shows, inside it or where it resumes after the
    // lost frame, keeps an input over that frame and the hole's ticks incomplete.
    use unievent_conformance::gen;
    use unievent_core::ids::{BootId, StreamId};
    use unievent_evidence::{Scoped, Spans};
    let unit = |t: u64| vec![th(t), cd(0, 1, 1, t + 1, 1), cd(32, 2, 0, t + 2, 1), cd(64, 3, 1, t + 3, 1)];
    let regression_case = [unit(0), unit(0), vec![th(0), cd(0, 4, 1, 4, 1), th(256), cd(32, 4, 1, 257, 1)]].concat();
    let regression_case = (regression_case.into_iter().chain((5..17).flat_map(|k| unit(64 * k))).collect::<Vec<u64>>(), 1, vec![(2, 128, 129)]);
    let mut r = Rng(1_400_000);
    let cases = std::iter::once(regression_case).chain((0..300).map(|_| {
        let h = gen::holed(&mut r);
        (h.words, h.lost, h.holes.iter().flat_map(|&(k, a, b)| [(k, a, a + 1), (k, b - 1, b)]).collect())
    }));
    for (case, (mut words, lost, probes)) in cases.enumerate() {
        // This fixture isolates hole coverage. Equal CD LOWs keep repeated TIME_HIGH units ordered;
        // a separate CD descent must not make every input incomplete and conceal a missing hole witness.
        // TIME_HIGH words, frame boundaries, the lost frame and every probed hole stay unchanged.
        for w in &mut words {
            if *w >> 61 == 0 { *w &= !(63u64 << 54); }
        }
        // Independent wire oracle over delivered frames, without the SDK decoder or its loss counters.
        let mut high = 0;
        let times: Vec<_> = words.chunks_exact(4).enumerate()
            .filter(|(k, _)| *k as u64 != lost).flat_map(|(_, frame)| frame)
            .filter_map(|&w| match w >> 60 {
                0x8 => { high = ((w >> 32) & 0x0FFF_FFFF) << 6; None }
                0 | 1 if w as u32 != 0 => Some(high + ((w >> 54) & 63)),
                _ => None,
            }).collect();
        assert!(times.windows(2).all(|t| t[0] <= t[1]), "INTERIOR_HOLE_FIXTURE_CD_TIME_ORDER case {case}");
        let payload = le(&words);
        let mut src = ReplaySource::new(&payload, 7, 4);
        (src.min_words, src.faults.lose_counted, src.end_proven) = (4, Some(lost), true);
        let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320));
        while cap.step(&mut Events::default(), &mut |_: &[u8]| {}).unwrap().is_some() {}
        let l = cap.ledger().0;
        let at = |k: u64, a: u64, b: u64| Spans {
            seq: Some(Scoped { scope: (StreamId(0), BootId(0)), start: k, end: k + 1 }),
            ticks: Some(Scoped { scope: unievent_core::ids::ClockEpochId(1), start: a, end: b }),
            ..Spans::default()
        };
        let complete: Vec<&(u64, u64, u64)> = probes.iter().filter(|&&(k, a, b)| l.coverage(at(k, a, b)).complete()).collect();
        assert!(complete.is_empty(), "case {case}: frame {lost} lost, complete over {complete:?}; ledger {}", l.to_json());
    }
}

#[cfg(target_os = "linux")]
#[test]
fn today_i1_genx320_zero_tail_unwritten() {
    // The V4L2 GenX320 declares its never-written zero tails. A first-use buffer
    // holds the frame, its marker, then zeros to the buffer's end: the backend publishes the same bytes and the ledger
    // the same records as for the frames without the zero tail (the start's own records, no MarkerUnresolved).
    use std::time::{Duration, Instant};
    use unievent_backend::harness::{Delivered, Stimulus};
    use unievent_backend::{Backend, Poll};
    use unievent_backend_genx320::device::Ops;
    use unievent_backend_genx320::fake::{cut, FakeDevice, FakeFaults, Recorded};
    use unievent_backend_genx320::{v4l2, Genx320, Options};
    use unievent_capture::{build_ledger, FrameMeta, SourceGuarantees};
    use unievent_contract::Record;

    /// Recorded frames, with what the V4L2 device declares.
    struct FirstUse(FakeDevice);
    impl Stimulus for FirstUse {
        type Meta = FrameMeta;
        fn advance(&mut self, deadline: Instant) -> std::io::Result<Delivered> {
            self.0.advance(deadline)
        }
        fn held(&self) -> Option<(&[u8], FrameMeta)> {
            self.0.held()
        }
    }
    impl Ops for FirstUse {
        fn restart(&mut self) -> std::io::Result<()> {
            self.0.restart()
        }
        fn halt(&mut self) {
            self.0.halt()
        }
        fn now_us(&mut self) -> i64 {
            self.0.now_us()
        }
        fn read(&mut self, reg: u16) -> std::io::Result<u32> {
            self.0.read(reg)
        }
        fn write(&mut self, reg: u16, value: u32) -> std::io::Result<()> {
            self.0.write(reg, value)
        }
        fn guarantees(&mut self) -> SourceGuarantees {
            v4l2::VERIFIED
        }
    }

    let run = |frames: Vec<Recorded>| {
        let mut b = Genx320::new(FirstUse(FakeDevice::new(frames.into(), FakeFaults::default())), Options::default()).expect("options");
        let accounts = b.accounts();
        let mut published = Vec::new();
        while let Ok(Poll::Packet(p)) = b.poll(Instant::now() + Duration::from_secs(1)) {
            if let Record::RawPacket(d) = p.record {
                published.extend_from_slice(d);
            }
        }
        let a = accounts.lock().unwrap().clone().expect("the source ended");
        (published, build_ledger(&a.decoder, &a.acct).0)
    };
    let slice = include_bytes!("../../unievent-backend-genx320/fixtures/hand_wave2_slice.raw");
    let frames = cut(unievent_backend_replay::raw_payload(slice).expect("an EVT 2.1 RAW file"), 5, 128, |_| 4000);
    let first_use: Vec<Recorded> = frames
        .iter()
        .map(|(data, meta)| {
            let mut buf = data.clone();
            buf.resize(4096, 0);
            (buf, FrameMeta { bytesused: 4096, ..*meta })
        })
        .collect();
    let (own, clean) = run(frames);
    let (published, ledger) = run(first_use);
    assert!(
        published == own && ledger.records() == clean.records(),
        "published {} bytes, the frames' own {}; ledger {}, without zero tails {}",
        published.len(),
        own.len(),
        ledger.to_json(),
        clean.to_json()
    );
}

#[cfg(target_os = "linux")]
#[test]
fn today_i1_genx320_stale_tail_withheld() {
    // Live GenX320 frames, as the receiver handed them across (liveclean dump of 2026-10-12, a failing live_harness
    // boot, frames 58 and 59, 1,601,536-byte buffers trimmed of their zero tail): frame 59 reuses the buffer of frame
    // 27, and after its marker lie 48 bytes identical to frame 27's at those offsets, then frame 27's marker, then
    // never-written zeros. No TIME_HIGH among them, so content cannot show them stale: they stay undecided in the
    // ledger with their bytes, and the stream carries only the words the capture decoded, so none reaches a subscriber
    // as an event. The harness passes against the frames cut at their first marker.
    use std::sync::Arc;
    use std::time::{Duration, Instant};
    use unievent_backend::harness::{Counted, Plan};
    use unievent_backend::{Backend, Poll, Tap};
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults, FrameTruth, Recorded};
    use unievent_backend_genx320::{v4l2, Genx320, Options};
    use unievent_capture::FrameMeta;
    use unievent_contract::Record;

    let dump = include_bytes!("../../unievent-backend-genx320/fixtures/live_stale_tail.dump");
    let (mut at, mut frames) = (0, Vec::<Recorded>::new());
    let u32_at = |i: usize| u32::from_le_bytes(dump[i..i + 4].try_into().unwrap());
    while at < dump.len() {
        let (timestamp_us, bytesused, stored) = (i64::from_le_bytes(dump[at + 16..at + 24].try_into().unwrap()), u32_at(at + 28), u32_at(at + 32) as usize);
        let mut data = dump[at + 36..at + 36 + stored].to_vec();
        data.resize(bytesused as usize, 0);
        frames.push((data, FrameMeta { sequence: frames.len() as u32, timestamp_us, error: false, bytesused }));
        at += 36 + stored;
    }
    let job: Arc<[Recorded]> = frames.into();
    let device = |j: &Arc<[Recorded]>| FakeDevice::new(j.clone(), FakeFaults::default()).declaring(v4l2::VERIFIED);
    let j = job.clone();
    if certify_selected("today_i1_genx320_stale_tail_withheld") {
        let now = Instant::now();
        unievent_backend::harness::certify_worker_with_clock(Arc::new(move || now), move |c, _| c.check(|tap: Tap| Genx320::new(Counted::new(device(&j), tap), Options::default()).unwrap(), &FrameTruth(j.clone()).declaring(v4l2::VERIFIED)));
    }
    let r = certify_case(Plan::default(), "today_i1_genx320_stale_tail_withheld");
    let mut b = Genx320::new(device(&job), Options::default()).unwrap();
    let accounts = b.accounts();
    let mut published = Vec::new();
    while let Ok(Poll::Packet(p)) = b.poll(Instant::now() + Duration::from_secs(1)) {
        if let Record::RawPacket(d) = p.record {
            published.extend_from_slice(d);
        }
    }
    let a = accounts.lock().unwrap().clone().expect("the source ended");
    let undecided = unievent_evt::Decoder::counters(&a.decoder).marker_unresolved_bytes;
    let truth = FrameTruth(job.clone()).declaring(v4l2::VERIFIED).frames(None).map(|e| e.bytes.len());
    assert!(
        r.is_ok() && undecided == 48 && truth == Ok(published.len()),
        "harness {r:?}; undecided {undecided} B (48 after frame 59's marker); published {} B, frames cut at their first marker {truth:?}",
        published.len()
    );
}

#[test]
fn today_i1_genx320_marker_like_word_ends_publication() {
    // GenX320 frames whose sensor data holds OTHERS words that pass the end-of-frame test, with the frame's own data
    // going on after them (the next TIME_HIGH a unit later): one alone, then three side by side and between data.
    // Frame 1 also has stale data after its real marker. No content proves which bytes after such a word are the
    // frame's own, so the backend publishes each frame up to its first one and nothing after it, and announces every
    // own byte it left out: the byte counter covers them, End is uncertain from 0 to its reading, and the capture's
    // decoder counts both frames cut. The frames are built from their own words, so the truth is the construction;
    // the harness, against the oracle FrameTruth, passes on the same frames.
    use std::sync::Arc;
    use std::time::{Duration, Instant};
    use unievent_backend::harness::{Counted, Plan};
    use unievent_backend::{Backend, Poll, Tap};
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults, FrameTruth, Recorded};
    use unievent_backend_genx320::{Genx320, Options, WITHHELD_BYTES};
    use unievent_capture::{FrameMeta, SourceGuarantees};
    use unievent_contract::{Record, Tail};
    use unievent_conformance::words::{buffer, cd, le, th, MARKER_LIKE as INSIDE};

    let own: [Vec<u64>; 4] = [
        vec![th(0), cd(0, 0, 1, 1, 1), cd(1, 0, 1, 2, 1)],
        vec![th(64), cd(2, 1, 1, 70, 1), INSIDE, th(128), cd(3, 1, 0, 130, 1), cd(4, 1, 0, 131, 1)],
        vec![th(192), cd(5, 2, 1, 200, 1)],
        vec![th(256), cd(6, 2, 1, 257, 1), INSIDE, INSIDE, cd(7, 3, 1, 262, 1), INSIDE, th(320), cd(8, 3, 1, 330, 1)],
    ];
    // frame 1's buffer held an older frame before: a TIME_HIGH older than the frame, then its data
    let stale: [Vec<u64>; 4] = [vec![], vec![th(32), cd(9, 9, 1, 40, 1)], vec![], vec![]];
    let frames: Arc<[Recorded]> = own
        .iter()
        .zip(&stale)
        .enumerate()
        .map(|(i, (o, s))| (buffer(o, s, 4096), FrameMeta { sequence: i as u32, timestamp_us: 4000 * i as i64, error: false, bytesused: 4096 }))
        .collect();
    let declared = SourceGuarantees { startup_continuous: false, unwritten_zero: true };
    let device = move |j: &Arc<[Recorded]>| FakeDevice::new(j.clone(), FakeFaults::default()).declaring(declared);
    let first = |o: &Vec<u64>| o.iter().position(|&w| w == INSIDE).unwrap_or(o.len());
    let want: Vec<u8> = own.iter().flat_map(|o| le(&o[..first(o)])).collect();
    let owed: u64 = own.iter().map(|o| 8 * (o.len() - first(o)) as u64).sum();

    let j = frames.clone();
    if certify_selected("today_i1_genx320_marker_like_word_ends_publication") {
        let now = Instant::now();
        unievent_backend::harness::certify_worker_with_clock(Arc::new(move || now), move |c, _| c.check(|tap: Tap| Genx320::new(Counted::new(device(&j), tap), Options::default()).unwrap(), &FrameTruth(j.clone()).declaring(declared)));
    }
    let r = certify_case(Plan::default(), "today_i1_genx320_marker_like_word_ends_publication");
    let mut b = Genx320::new(device(&frames), Options::default()).unwrap();
    let accounts = b.accounts();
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
    let a = accounts.lock().unwrap().clone().expect("the source ended");
    let c = *unievent_evt::Decoder::counters(&a.decoder);
    let announced = reading.unwrap_or(0);
    let told = matches!(tail, Some(Tail::Uncertain(n)) if n.lo() == 0 && n.hi() == Some(announced));
    assert!(
        published == want && r.is_ok() && announced >= owed && told && c.marker_mid_frame == 2,
        "published {} B (the frames' own words before their first marker-like word: {} B); harness {r:?}; own bytes left out {owed}, counter {reading:?}, End {tail:?}; frames counted cut {}",
        published.len(),
        want.len(),
        c.marker_mid_frame
    );
}

#[test]
fn today_i1_genx320_reused_buffer_equal_time_high() {
    // Two frames inside one 64 us unit, the second in the first one's buffer (the receiver wrote its TIME_HIGH and its
    // marker over the first frame's first two words). After the marker lie the first frame's TIME_HIGH, event and
    // marker: a TIME_HIGH of the unit the frame began in, which the words of the buffer's earlier use can be, so it
    // shows nothing. The stream carries the second frame's TIME_HIGH only; the earlier frame's event is not delivered
    // twice. Every byte from each frame's marker to its buffer's first zero word is announced (the first frame's marker,
    // 8 B; the second's marker and the 24 B after it, 32 B), and End says so; the capture's decoder counts the second
    // frame's 16 B undecided, no cut. The truth is the construction (the frames are built from their words): nothing
    // here reads the oracle.
    use std::time::{Duration, Instant};
    use unievent_backend::{Backend, Poll};
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults, Recorded};
    use unievent_backend_genx320::{Genx320, Options, WITHHELD_BYTES};
    use unievent_capture::{FrameMeta, SourceGuarantees};
    use unievent_contract::{Record, Tail};
    use unievent_conformance::words::{buffer, MARKER};

    let first_own = [th(64), cd(0, 0, 1, 65, 1), th(64), cd(1, 0, 1, 66, 1)];
    let first = buffer(&first_own, &[], 4096);
    let mut second = first.clone();
    second[..16].copy_from_slice(&le(&[th(64), MARKER]));
    let frames: std::sync::Arc<[Recorded]> = [first, second]
        .into_iter()
        .enumerate()
        .map(|(i, b)| (b, FrameMeta { sequence: i as u32, timestamp_us: 4000 * i as i64, error: false, bytesused: 4096 }))
        .collect();
    let declared = SourceGuarantees { startup_continuous: false, unwritten_zero: true };
    let mut b = Genx320::new(FakeDevice::new(frames, FakeFaults::default()).declaring(declared), Options::default()).unwrap();
    let accounts = b.accounts();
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
    let c = *unievent_evt::Decoder::counters(&accounts.lock().unwrap().clone().expect("the source ended").decoder);
    let mut seen = Events::default();
    Evt21Decoder::new().with_time_base(TimeBase::Absolute).decode(&published, &mut seen);
    let told = matches!(tail, Some(Tail::Uncertain(n)) if n.lo() == 0 && n.hi() == Some(40));
    let judged = (c.marker_mid_frame, c.marker_unresolved_bytes);
    assert!(
        published == le(&[&first_own[..], &[th(64)]].concat()) && seen.0.len() == 2 && reading == Some(40) && told && judged == (0, 16),
        "published {} B (the construction: the first frame's 32 B and the second's 8 B); {} events delivered (2 are the sensor's); \
         withheld counter {reading:?} (each marker to its buffer's first zero word: 8 B and 32 B); End {tail:?}; decoder (cuts, undecided bytes) {judged:?}, (0, 16) owed",
        published.len(),
        seen.0.len()
    );
}

#[test]
fn today_i1_genx320_stale_suffix_after_wrap_not_published() {
    // Regression: sensor time wraps at 2^34 us, and a reused buffer keeps whatever an earlier, longer frame wrote past
    // the frames since (requeueing clears nothing). That frame, a wrap ago, wrote TIME_HIGH 64, an event a, TIME_HIGH
    // 64, an event b and its marker; after the wrap a frame writes TIME_HIGH 0 and its marker over the first two words.
    // The buffer then reads TIME_HIGH 0, marker, the old TIME_HIGH 64, event b and marker, then never-written zeros: the
    // old TIME_HIGH lies one unit after the frame's, as it would if the frame went on. The truth is the construction:
    // each frame's own words are the ones it wrote before its marker. The stream carries those and nothing else, so
    // event b is not delivered a second time.
    use std::time::{Duration, Instant};
    use unievent_backend::{Backend, Poll};
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults, Recorded};
    use unievent_backend_genx320::{Genx320, Options};
    use unievent_capture::{FrameMeta, SourceGuarantees};
    use unievent_conformance::words::{buffer, MARKER};
    use unievent_contract::Record;

    let wrap = 1u64 << 34;
    let own: [Vec<u64>; 3] = [vec![th(wrap - 128), cd(2, 1, 1, wrap - 127, 1)], vec![th(wrap - 64), cd(3, 1, 1, wrap - 63, 1)], vec![th(0)]];
    let mut reused = buffer(&[th(64), cd(0, 0, 1, 65, 1), th(64), cd(1, 0, 1, 66, 1)], &[], 4096);
    reused[..16].copy_from_slice(&le(&[th(0), MARKER]));
    let frames: std::sync::Arc<[Recorded]> = [buffer(&own[0], &[], 4096), buffer(&own[1], &[], 4096), reused]
        .into_iter()
        .enumerate()
        .map(|(i, b)| (b, FrameMeta { sequence: i as u32, timestamp_us: 4000 * i as i64, error: false, bytesused: 4096 }))
        .collect();
    let declared = SourceGuarantees { startup_continuous: false, unwritten_zero: true };
    let mut b = Genx320::new(FakeDevice::new(frames, FakeFaults::default()).declaring(declared), Options::default()).unwrap();
    let mut published = Vec::new();
    while let Ok(Poll::Packet(p)) = b.poll(Instant::now() + Duration::from_secs(1)) {
        if let Record::RawPacket(d) = p.record {
            published.extend_from_slice(d);
        }
    }
    let want: Vec<u8> = own.iter().flat_map(|o| le(o)).collect();
    let mut seen = Events::default();
    Evt21Decoder::new().with_time_base(TimeBase::Absolute).decode(&published, &mut seen);
    assert!(
        published == want && seen.0.len() == 2,
        "published {} B (the construction: the frames' own {} B); {} events delivered (2 are the frames' own: event b is a word of the buffer's use a wrap ago)",
        published.len(),
        want.len(),
        seen.0.len()
    );
}

#[test]
fn today_i1_genx320_reused_buffers_publish_only_own_words() {
    // Frames written over reused buffers, as the receiver does: each frame's words and its marker over the first bytes of a
    // ring of one to three buffers, whose rest keeps the words of the buffer's earlier uses and zeros. A buffer may start
    // with a frame written a wrap ago (2^34 us), whose TIME_HIGH lie just after the time of the frames written over it, as
    // a frame that goes on would show. Times start near the wrap and cross it; frames may lie in one 64 us unit, and carry
    // the sensor's own OTHERS words that pass the end-of-frame test, alone, in runs, and as the frame's last own words.
    // The truth is the construction, read nowhere else, and each frame is the last of a run once: what the backend
    // publishes of a frame is a prefix of the frame's own words (so no published event comes from a stale word, nor from
    // another frame), it stops at the frame's first marker-like word, and the byte counter's reading is at least every
    // own byte it left out; End is uncertain from 0 to that reading whenever it is not 0.
    use std::time::{Duration, Instant};
    use unievent_backend::{Backend, Poll};
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults, Recorded};
    use unievent_backend_genx320::{Genx320, Options, WITHHELD_BYTES};
    use unievent_capture::{FrameMeta, SourceGuarantees};
    use unievent_conformance::words::{MARKER, MARKER_LIKE};
    use unievent_contract::{Record, Tail};

    const LEN: usize = 1024;
    const WRAP: u64 = 1 << 34;
    let event = |r: &mut Rng, t: u64| cd((32 * r.below(9)) as u16, r.below(320) as u16, r.below(2) as u8, (t + r.below(64)) % WRAP, 1);
    let time_high = |w: u64| (w >> 60 == 0x8).then_some(((w >> 32) & 0x0FFF_FFFF) << 6);
    let (mut own_total, mut published_total, mut cut_frames, mut runs, mut later_stale, mut wraps) = (0usize, 0usize, 0u32, 0u32, 0u32, 0u32);
    let mut bad = Vec::new();
    for seed in 0..2000u64 {
        let mut r = Rng(0xC1_0000 + seed);
        let declared = SourceGuarantees { startup_continuous: false, unwritten_zero: r.chance(2, 3) };
        let nbuf = 1 + r.below(3) as usize;
        let mut now = if r.chance(1, 2) { WRAP - 64 * (1 + r.below(6)) } else { 64 * r.below(1000) };
        // a buffer's use a wrap ago: TIME_HIGH a few units after the frames that will be written over it
        let mut bufs: Vec<Vec<u8>> = (0..nbuf)
            .map(|_| {
                let mut b = vec![0; LEN];
                if r.chance(1, 2) {
                    let mut t = (now + 64 * r.below(3)) % WRAP;
                    let mut old = Vec::new();
                    for _ in 0..4 + r.below(24) {
                        old.push(match r.below(4) {
                            0 => {
                                t = (t + 64 * r.below(2)) % WRAP;
                                th(t)
                            }
                            _ => event(&mut r, t),
                        });
                    }
                    old.push(MARKER);
                    b[..8 * old.len()].copy_from_slice(&le(&old));
                }
                b
            })
            .collect();
        let (mut frames, mut owns): (Vec<Recorded>, Vec<Vec<u64>>) = (Vec::new(), Vec::new());
        for i in 0..2 + r.below(9) as usize {
            let mut words = vec![th(now)];
            for _ in 0..r.below(9) {
                match r.below(12) {
                    0..=3 => words.push(event(&mut r, now)),
                    4 => words.push(th(now)),
                    5 => {
                        let next = (now + 64 * (1 + r.below(2))) % WRAP;
                        wraps += (next < now) as u32;
                        now = next;
                        words.push(th(now));
                    }
                    6..=7 => words.push(MARKER_LIKE),
                    8 => {
                        words.extend(std::iter::repeat(MARKER_LIKE).take(2 + r.below(3) as usize));
                        runs += 1;
                    }
                    _ => words.push(event(&mut r, now)),
                }
            }
            if r.chance(1, 4) {
                // the frame's last own words pass the end-of-frame test: the real marker follows them
                words.extend(std::iter::repeat(MARKER_LIKE).take(1 + r.below(2) as usize));
            }
            let b = i % nbuf;
            let mut buf = bufs[b].clone();
            let written = le(&[&words[..], &[MARKER]].concat());
            buf[..written.len()].copy_from_slice(&written);
            // after the marker, a stale TIME_HIGH within a unit after the frame's last: what a frame that goes on shows
            let last = words.iter().rev().find_map(|&w| time_high(w)).unwrap_or(now);
            let stale = buf[written.len()..].chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).take_while(|&w| w != 0);
            later_stale += stale.filter_map(time_high).any(|t| (1..=64).contains(&(t.wrapping_sub(last) % WRAP))) as u32;
            frames.push((buf.clone(), FrameMeta { sequence: i as u32, timestamp_us: 4000 * i as i64, error: false, bytesused: LEN as u32 }));
            bufs[b] = buf;
            owns.push(words);
            let next = (now + 64 * r.below(3)) % WRAP;
            wraps += (next < now) as u32;
            now = next;
        }
        let mut prev = Vec::new();
        let mut owed = 0u64;
        for k in 1..=frames.len() {
            let job: std::sync::Arc<[Recorded]> = frames[..k].to_vec().into();
            let mut b = Genx320::new(FakeDevice::new(job, FakeFaults::default()).declaring(declared), Options::default()).unwrap();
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
            let own = le(&owns[k - 1]);
            let got = published.get(prev.len()..).unwrap_or(&[]).to_vec();
            let prefix = published.starts_with(&prev) && own.starts_with(&got);
            let first_marker_like = owns[k - 1].iter().position(|&w| w == MARKER_LIKE).map_or(own.len(), |at| 8 * at);
            owed += (own.len() - got.len().min(own.len())) as u64;
            let announced = reading.unwrap_or(0);
            let told = announced >= owed
                && match tail {
                    Some(Tail::Uncertain(c)) => announced > 0 && c.lo() == 0 && c.hi() == Some(announced),
                    Some(Tail::Complete) => announced == 0,
                    None => false,
                };
            own_total += own.len();
            published_total += got.len();
            cut_frames += (got.len() < own.len()) as u32;
            if !(prefix && got.len() == first_marker_like && told) && bad.len() < 6 {
                bad.push(format!(
                    "seed {seed} frame {} of {} (zero tails declared {}): published {} B of the frame's own {} B (a prefix of them {prefix}; its first marker-like word at {first_marker_like}); owed {owed} B, counter {reading:?}, End {tail:?}",
                    k - 1,
                    frames.len(),
                    declared.unwritten_zero,
                    got.len(),
                    own.len()
                ));
            }
            prev = published;
        }
    }
    println!("2000 seeds: published {published_total} B of {own_total} B own, {cut_frames} frames cut short, {runs} runs of marker-like words, {later_stale} frames over a stale TIME_HIGH a unit after theirs, {wraps} wraps");
    assert!(
        bad.is_empty() && published_total * 10 >= own_total * 4 && cut_frames > 100 && runs > 100 && later_stale > 100 && wraps > 100,
        "stale words published or bytes left out unannounced: {bad:#?}; published {published_total} B of {own_total} B own, {cut_frames} frames cut short, {runs} runs of marker-like words, {later_stale} frames over a stale TIME_HIGH a unit after theirs, {wraps} wraps"
    );
}

#[test]
fn today_i1_genx320_error_frame_withheld() {
    // Regression: the driver flags a reused buffer with an error after writing only its first word. Frame 0 holds
    // TIME_HIGH 64, event a, the marker; frame 1, flagged, is that buffer with TIME_HIGH 128 written over its first
    // word: event a (the earlier use's), a zero word, event b, the marker remain. Frame 2 starts with an event before
    // its TIME_HIGH 192. Zeros follow, declared never written, and every boundary is vouched for (the frames come a
    // period apart from a start the source guarantees), so only the flagged frame can break the time base. Nothing of
    // it is published, so no event of an earlier use reaches the stream under the new time; the byte counter covers
    // every non-zero byte the flagged frame holds (its zero word is no boundary in a frame the driver could not write
    // whole), and the time base is cleared after it: the capture counts frame 2's first event before a time base, and
    // frame 2's first packet announces the break (TIME_BASE_BREAKS rises past every reading before it), so a
    // subscriber clears its own. The truth is the construction.
    use std::sync::Arc;
    use std::time::{Duration, Instant};
    use unievent_backend::{Backend, Poll};
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults, Recorded};
    use unievent_backend_genx320::{Genx320, Options, TIME_BASE_BREAKS, WITHHELD_BYTES};
    use unievent_capture::{FrameMeta, SourceGuarantees};
    use unievent_contract::{Record, Tail};
    use unievent_conformance::words::{buffer, le};

    let a = cd(0, 0, 1, 70, 1);
    let own: [Vec<u64>; 3] = [vec![th(64), a], vec![th(128), a, 0, cd(5, 0, 1, 71, 1)], vec![cd(9, 1, 1, 200, 1), th(192), cd(10, 1, 1, 193, 1)]];
    let frames: Arc<[Recorded]> = own
        .iter()
        .enumerate()
        .map(|(i, o)| (buffer(o, &[], 4096), FrameMeta { sequence: i as u32, timestamp_us: 4000 * i as i64, error: i == 1, bytesused: 4096 }))
        .collect();
    let declared = SourceGuarantees { startup_continuous: true, unwritten_zero: true };
    let mut b = Genx320::new(FakeDevice::new(frames, FakeFaults::default()).declaring(declared), Options::default()).unwrap();
    let accounts = b.accounts();
    // per packet with the time-base break counter: the bytes published before it, the reading, whether it is a RawPacket
    let (mut published, mut breaks, mut reading, mut tail) = (Vec::new(), Vec::new(), None, None);
    while let Ok(Poll::Packet(p)) = b.poll(Instant::now() + Duration::from_secs(1)) {
        if let Some(e) = p.evidence.iter().find(|e| e.counter == WITHHELD_BYTES) {
            reading = e.value;
        }
        if let Some(e) = p.evidence.iter().find(|e| e.counter == TIME_BASE_BREAKS) {
            breaks.push((published.len(), e.value.unwrap_or(u64::MAX), matches!(p.record, Record::RawPacket(_))));
        }
        match p.record {
            Record::RawPacket(d) => published.extend_from_slice(d),
            Record::End { tail: t, .. } => tail = Some(t),
            _ => {}
        }
    }
    let before_base = accounts.lock().unwrap().as_ref().map(|a| a.decoder.counters().words_before_base);
    let want: Vec<u8> = [le(&own[0]), le(&own[2])].concat();
    // every non-zero byte of the flagged frame (its own words and its marker), and the other frames' markers
    let owed = 8 * (own[1].len() + 1) as u64 + 16;
    let f2 = breaks.iter().position(|b| b.0 == want.len() - 8 * own[2].len() && b.2);
    let rose = f2.is_some_and(|k| breaks[..k].iter().all(|b| b.1 < breaks[k].1));
    let told = matches!(tail, Some(Tail::Uncertain(c)) if c.lo() == 0 && reading.is_some_and(|r| c.hi() == Some(r)));
    assert!(
        published == want && reading.is_some_and(|r| r >= owed) && told && rose && before_base.is_some_and(|n| n >= 1),
        "an error-flagged buffer published {} B (the construction: the other frames' {} B); owed {owed}, byte counter {reading:?}, End {tail:?}; time-base breaks (bytes published before the packet, reading, a RawPacket) {breaks:?}, risen at frame 2 {rose}; words before a time base {before_base:?}",
        published.len(),
        want.len()
    );
}

#[test]
fn today_i1_silent_loss_before_error_frame_counted() {
    // Regression: a frame lost silently (its sequence number not skipped, a host step of two periods) right before
    // a frame the driver flags with an error, once the frame period is learned. The flagged frame is withheld, and
    // nothing confined to it shows the sensor time it covered, so it explains no part of the hole the decoder finds at
    // the next frame: the lost frame stands as a FrameGap record of one frame, as it does with no flagged frame after
    // it.
    let (words, _) = sensor(0, 2000, 3);
    let payload = le(&words);
    let gaps = |faults: ReplayFaults| capture(&payload, faults, Injection::default()).1.records().iter().filter(|r| r.cause == Cause::FrameGap).map(|r| r.frames).sum::<u64>();
    let f = ReplayFaults::default();
    let (alone, before_error) = (gaps(ReplayFaults { lose_silent: Some(9), ..f }), gaps(ReplayFaults { lose_silent: Some(9), error_at: Some(10), ..f }));
    assert!(alone == 1 && before_error == 1, "frames lost silently, by their FrameGap records: alone {alone}; right before an error-flagged frame {before_error}");
}


#[test]
fn today_i1_placed_witness_overflow_counted() {
    use unievent_capture::{CaptureAccounting, FrameMeta, PLACED};
    let gaps = PLACED as u64 + 2;
    let mut accounting = CaptureAccounting::default();
    for k in 0..=gaps {
        accounting.on_frame(&FrameMeta { sequence: (2 * k) as u32, timestamp_us: (1_000 * k) as i64, error: false, bytesused: 0 }, 0);
    }
    let mut l = LossLedger::new(); accounting.finish(&mut l);
    let witnesses: Vec<_> = l.incidents().iter().flat_map(|i| &i.witnesses).filter(|w| w.record.cause == Cause::SequenceGap).collect();
    let mut placed: Vec<_> = witnesses.iter().filter_map(|w| w.spans.seq.map(|s| (s.start, s.end))).collect(); placed.sort();
    let expected: Vec<_> = (1..=PLACED as u64).map(|k| (2 * k - 1, 2 * k)).collect();
    assert_eq!(placed, expected, "first placed sequence gaps keep their extents");
    let overflow: Vec<_> = witnesses.iter().filter(|w| w.spans.is_empty()).map(|w| (w.record.stage, w.record.frames, w.record.events)).collect();
    assert_eq!(overflow, [(Stage::Transport, 2, Count::at_least(Unit::Events, 0))], "gaps past PLACED remain counted without invented placement");
    assert_eq!(witnesses.iter().map(|w| w.record.frames).sum::<u64>(), gaps, "all placed and overflow gaps count");
}

// Session and backends.
mod session_backend_util;

#[test]
fn today_i1_genx320_failure_keeps_ledger() {
    // A read that fails (not a device loss) after three frames fails the boot. The accounting of the
    // three frames is kept, with the failure as its source error, so the loss ledger still reports them.
    use unievent_backend::harness::Counted;
    use unievent_backend::Meter;
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults};
    use unievent_backend_genx320::{Genx320, Options};
    let (w, _) = sensor(64 * 100, 40, 4);
    let frames = session_backend_util::genx_frames(&w.chunks(50).map(|c| c.to_vec()).collect::<Vec<_>>());
    let meter = Meter::default();
    meter.fail_at(frames[..3].iter().map(|f| f.0.len() as u64).sum());
    let mut b = Genx320::new(Counted::new(FakeDevice::new(frames, FakeFaults::default()), meter.tap()), Options::default()).unwrap();
    let accounts = b.accounts();
    let (polled, err) = session_backend_util::poll_all(&mut b);
    let acc = accounts.lock().unwrap().take();
    let kept = acc.as_ref().map(|a| (a.acct.frames, a.acct.source_error.clone()));
    let ledger = acc.as_ref().map(|a| unievent_capture::build_ledger(&a.decoder, &a.acct).0);
    let source_error = ledger.as_ref().is_some_and(|l| l.records().iter().any(|r| r.cause == Cause::SourceError));
    assert!(
        err.is_some() && polled.iter().any(|p| p.kind == "raw") && kept.as_ref().is_some_and(|k| k.0 == 3 && k.1.is_some()) && source_error,
        "the boot failed ({err:?}) after {} packets; accounting kept: {kept:?}; ledger holds the source error: {source_error}",
        polled.len()
    );
}

#[test]
fn today_i1_genx320_receiver_discards_published() {
    // The CSI-2 receiver's discard counters were read beside the stream by the CLI only, so a consumer
    // of the stream never saw a receiver loss. With the counters attached, the declaration names them and the
    // readings ride with the other counters: here 3 + 2 new discards across two counters reach the stream as 5.
    use unievent_backend::{Backend, Poll};
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults};
    use unievent_backend_genx320::{Genx320, Options, RECEIVER_DISCARDS};
    use unievent_capture::csi2;
    use std::time::{Duration, Instant};
    use unievent_conformance::words::{cd, th};
    let file = std::env::temp_dir().join(format!("csi2_regs_{}", std::process::id()));
    let regs = |o: u32, u: u32| {
        // written in place: the reader keeps the file open (a transient short read is unknown, then known again)
        std::fs::write(&file, format!("CSI2_DISCARDS_OVERFLOW 0x{o:08x}\nCSI2_DISCARDS_INACTIVE 0x0\nCSI2_DISCARDS_UNMATCHED 0x{u:08x}\nCSI2_DISCARDS_LEN_LIMIT 0x0\n")).unwrap();
    };
    regs(7, 1);
    let frames = session_backend_util::genx_frames(&(0..400u64).map(|i| vec![th(6400 + 64 * i), cd(0, 1, 1, 6401 + 64 * i, 1)]).collect::<Vec<_>>());
    let mut b = Genx320::new(FakeDevice::new(frames, FakeFaults::default()), Options::default()).unwrap().with_receiver(csi2::Reader::open(&file)).with_clock({ let now = Instant::now(); std::sync::Arc::new(move || now) });
    let declared = b.contract().observation.counters.iter().any(|c| c.id == RECEIVER_DISCARDS && c.cause == unievent_contract::cause::RECEIVER_DISCARD);
    b.synchronize_receiver();
    regs(10, 3);
    b.synchronize_receiver();
    let mut last = None;
    while last != Some(Some(5)) {
        match b.poll(Instant::now() + Duration::from_millis(5)) {
            Ok(Poll::Packet(p)) => {
                if let Some(e) = p.evidence.iter().find(|e| e.counter == RECEIVER_DISCARDS) {
                    last = Some(e.value);
                }
            }
            Ok(Poll::Ended) | Err(_) => break,
            Ok(Poll::Pending) => {}
        }
    }
    let _ = std::fs::remove_file(&file);
    assert!(declared && last == Some(Some(5)), "declared {declared}; last reading {last:?}");
}

#[test]
fn today_i1_genx320_each_boot_keeps_its_ledger() {
    // Regression: the failed boot's ledger was one shared slot, so the next boot's End overwrote it. Each boot's
    // accounting now stays, the latest BOOT_ACCOUNTS of them: two boots of three frames each, both kept.
    use unievent_backend::Backend;
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults};
    use unievent_backend_genx320::{Genx320, Options};
    let (w, _) = sensor(64 * 100, 40, 4);
    let frames = session_backend_util::genx_frames(&w.chunks(50).map(|c| c.to_vec()).collect::<Vec<_>>());
    let faults = FakeFaults { vanish_after: Some(3), ..FakeFaults::default() };
    let mut b = Genx320::new(FakeDevice::new(frames, faults), Options::default()).unwrap();
    let boots = b.boot_accounts();
    // Observe actual producer completion or an actual blocking lock call while the consumer keeps its guard.
    // A forbidden call is released and reaped before the original ledger assertion reports it.
    let held = boots.lock().unwrap();
    let (done, completed) = std::sync::mpsc::channel();
    let blocked = done.clone();
    boots.observe_lock(Some(std::sync::Arc::new(move || { let _ = blocked.send(Err(())); })));
    let worker = std::thread::spawn(move || {
        let _ = session_backend_util::poll_all(&mut b);
        done.send(Ok(b)).unwrap_or_else(|_| panic!("capture result receiver disappeared"));
    });
    let observed = completed.recv().unwrap();
    let did_not_wait = observed.is_ok();
    boots.observe_lock(None);
    drop(held);
    let mut b = match observed { Ok(b) => b, Err(()) => completed.recv().unwrap().unwrap() };
    worker.join().unwrap();
    b.restart().unwrap();
    let _ = session_backend_util::poll_all(&mut b);
    b.ledger_barrier()();
    let kept: Vec<(u64, u64)> = boots.lock().unwrap().boots.iter().map(|(id, a)| (id.0, a.acct.frames)).collect();
    assert!(did_not_wait && kept.len() == 2 && kept[0].0 != kept[1].0 && kept.iter().all(|k| k.1 >= 3), "boots kept (boot, frames): {kept:?}");
}

#[test]
fn today_i1_genx320_receiver_discards_reach_end_and_the_next_boot() {
    // Regression: discards counted after the last published reading never reached the stream: End carried no reading,
    // and a restart moved the boot's base past them. End now waits (bounded) for one more reading and publishes it
    // first; a new boot's first reading starts from the last one published. 3 + 2 discards land just before End,
    // 2 + 1 more before the restart.
    use unievent_backend::{Backend, Poll};
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults};
    use unievent_backend_genx320::{Genx320, Options, RECEIVER_DISCARDS};
    use unievent_capture::csi2;
    use std::time::{Duration, Instant};
    use unievent_conformance::words::{cd, th};
    let file = std::env::temp_dir().join(format!("csi2_final_{}", std::process::id()));
    let regs = |o: u32, u: u32| {
        // written in place: the reader keeps the file open (a transient short read is unknown, then known again)
        std::fs::write(&file, format!("CSI2_DISCARDS_OVERFLOW 0x{o:08x}\nCSI2_DISCARDS_INACTIVE 0x0\nCSI2_DISCARDS_UNMATCHED 0x{u:08x}\nCSI2_DISCARDS_LEN_LIMIT 0x0\n")).unwrap();
    };
    regs(7, 1);
    let frames = session_backend_util::genx_frames(&(0..20u64).map(|i| vec![th(6400 + 64 * i), cd(0, 1, 1, 6401 + 64 * i, 1)]).collect::<Vec<_>>());
    let mut b = Genx320::new(FakeDevice::new(frames, FakeFaults::default()), Options::default()).unwrap().with_receiver(csi2::Reader::open(&file)).with_clock({ let now = Instant::now(); std::sync::Arc::new(move || now) });
    b.synchronize_receiver();
    regs(10, 3);
    let read = |b: &mut Genx320<FakeDevice>| {
        let (mut last, mut end) = (None, false);
        while !end {
            match b.poll(Instant::now() + Duration::from_millis(5)) {
                Ok(Poll::Packet(p)) => {
                    if let Some(e) = p.evidence.iter().find(|e| e.counter == RECEIVER_DISCARDS) {
                        last = Some(e.value);
                    }
                    end = matches!(p.record, unievent_contract::Record::End { .. });
                }
                Ok(Poll::Ended) | Err(_) => break,
                Ok(Poll::Pending) => {}
            }
        }
        last
    };
    let first = read(&mut b);
    regs(12, 4);
    b.synchronize_receiver();
    b.restart().unwrap();
    let second = read(&mut b);
    let _ = std::fs::remove_file(&file);
    assert!(first == Some(Some(5)) && second == Some(Some(3)), "reading before the first End {first:?}; the next boot's {second:?}");
}

/// A backend whose RawPackets from the second on claim source offsets 8 bytes on: a byte gap no seq gap shows.
struct Skips<B> {
    inner: B,
    ext: [u8; 16],
    raw: u64,
    skip: bool,
}

impl<B: unievent_backend::Backend<'static>> unievent_backend::Backend<'static> for Skips<B> {
    fn contract(&self) -> unievent_contract::BackendContract<'static> {
        self.inner.contract()
    }
    fn poll(&mut self, deadline: std::time::Instant) -> std::io::Result<unievent_backend::Poll<'_>> {
        match self.inner.poll(deadline)? {
            unievent_backend::Poll::Packet(p) if self.skip && matches!(p.record, unievent_contract::Record::RawPacket(_)) => {
                self.raw += 1;
                match p.source_bytes() {
                    Some(r) if self.raw >= 2 => {
                        self.ext = unievent_contract::Extensions::source_offset(r.start + 8);
                        let extensions = unievent_contract::Extensions::wire(&self.ext).expect("one extension");
                        Ok(unievent_backend::Poll::Packet(unievent_contract::Packet { extensions, ..p }))
                    }
                    _ => Ok(unievent_backend::Poll::Packet(p)),
                }
            }
            other => Ok(other),
        }
    }
    fn control(&self) -> std::sync::Arc<dyn unievent_backend::Control> {
        self.inner.control()
    }
    fn stop(&mut self) {
        self.inner.stop()
    }
    fn restart(&mut self) -> std::io::Result<()> {
        self.inner.restart()
    }
}

#[test]
fn today_i1_byte_gap_keeps_completion_uncertain() {
    // Regression: admission's byte witness (source bytes in no admitted packet, with no
    // seq missing) was dropped by the session, so a source that skipped 8 bytes still ended Complete. The bytes are
    // now counted, and completion stays uncertain. (The source is the synthetic one, whose clean stream ends
    // Complete; a cleared GenX320 stream no longer does.)
    let run = |skip: bool| {
        let mut s = unievent_session::Builder::new(unievent_session::Config::default()).unwrap();
        let now = std::time::Instant::now();
        s.clock(std::sync::Arc::new(move || now));
        let sub = s.subscribe("all", unievent_session::Lane { credits: 64, control: 16, policy: unievent_session::Policy::Required { fail: false } }).unwrap();
        let b = unievent_backend_synthetic::Synthetic::new(unievent_backend_synthetic::Options { windows: 6, ..Default::default() }).unwrap();
        let h = s.start(Skips { inner: b, ext: [0; 16], raw: 0, skip }).finish(std::time::Duration::from_secs(10)).unwrap_or_else(|e| e.0);
        drop(sub);
        h
    };
    let (clean, gap) = (run(false), run(true));
    assert!(
        matches!(clean.tail, unievent_session::Tail::Complete { .. }) && clean.bytes_missing == 0 && matches!(gap.tail, unievent_session::Tail::Uncertain { .. }) && gap.bytes_missing == 8,
        "clean: {:?}, {} bytes missing; skipping: {:?}, {} bytes missing",
        clean.tail,
        clean.bytes_missing,
        gap.tail,
        gap.bytes_missing
    );
}

#[test]
fn today_i1_genx320_final_ledger_survives_a_held_lock() {
    // Regression: a consumer holding the ledger history's lock while the backend reached End left the final ledger in
    // the backend, which then ended and was dropped, the ledger with it; and holding only the latest ledger's lock
    // while the history was free lost the latest one for good (its pending state was the history's). Each accessor
    // now has its own publication state, and a ledger a held lock kept out goes to the backend's keeper, which outlives
    // the backend and publishes it once the lock is free. Each lock stays held across actual producer completion,
    // or until a forbidden blocking call is observed and released for cleanup.
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults};
    use unievent_backend_genx320::{Genx320, Options};
    let frames = session_backend_util::genx_frames(&(0..8u64).map(|i| vec![th(6400 + 64 * i), cd(0, 1, 1, 6401 + 64 * i, 1)]).collect::<Vec<_>>());
    // (history held, latest held): completion while held, and the frames after the holder releases.
    let run = |hold_history: bool| {
        let mut b = Genx320::new(FakeDevice::new(frames.clone(), FakeFaults::default()), Options::default()).unwrap();
        let (boots, latest) = (b.boot_accounts(), b.accounts());
        let (tx, rx) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel();
        let h = {
            let (boots, latest) = (boots.clone(), latest.clone());
            std::thread::spawn(move || {
                if hold_history {
                    let _g = boots.lock().unwrap(); tx.send(()).unwrap(); released.recv().unwrap();
                } else {
                    let _g = latest.lock().unwrap(); tx.send(()).unwrap(); released.recv().unwrap();
                }
            })
        };
        rx.recv().unwrap();
        let barrier = b.ledger_barrier();
        let (done, completed) = std::sync::mpsc::channel();
        let blocked = done.clone();
        let observe: std::sync::Arc<dyn Fn() + Send + Sync> = std::sync::Arc::new(move || { let _ = blocked.send(Err(())); });
        if hold_history { boots.observe_lock(Some(observe)); } else { latest.observe_lock(Some(observe)); }
        let worker = std::thread::spawn(move || {
            let (polled, _) = session_backend_util::poll_all(&mut b);
            drop(b);
            done.send(Ok(polled.last().is_some_and(|p| p.kind == "end"))).unwrap();
        });
        let observed = completed.recv().unwrap();
        let did_not_wait = observed.is_ok();
        if hold_history { boots.observe_lock(None); } else { latest.observe_lock(None); }
        release.send(()).unwrap();
        h.join().unwrap();
        let ended = match observed { Ok(ended) => ended, Err(()) => completed.recv().unwrap().unwrap() };
        worker.join().unwrap();
        barrier();
        let actual = (boots.lock().unwrap().boots.back().map(|(_, a)| a.acct.frames), latest.lock().unwrap().as_ref().map(|a| a.acct.frames));
        (ended && did_not_wait, actual)
    };
    let (a, b) = (run(true), run(false));
    assert!(a.0 && b.0 && a.1 == (Some(8), Some(8)) && b.1 == (Some(8), Some(8)), "(ended, (history frames, latest frames)): history held {a:?}; latest held {b:?}");
}

#[test]
fn today_i1_genx320_folded_ledgers_keep_their_totals() {
    // Regression: past BOOT_ACCOUNTS boots the oldest ledger was let go with only a count, its frames and losses gone.
    // It is now folded into bounded totals: here 70 boots of 2 frames each, every one losing its device (one frame of
    // three lost on the receiver too); the 6 folded keep their frames, their losses by cause and their count.
    use unievent_backend::Backend;
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults};
    use unievent_backend_genx320::{Genx320, Options, BOOT_ACCOUNTS};
    let frames = session_backend_util::genx_frames(&(0..3u64).map(|i| vec![th(6400 + 64 * i), cd(0, 1, 1, 6401 + 64 * i, 1)]).collect::<Vec<_>>());
    let faults = FakeFaults { lose: Some(1), vanish_after: Some(2), ..FakeFaults::default() };
    let mut b = Genx320::new(FakeDevice::new(frames, faults), Options::default()).unwrap();
    let boots = b.boot_accounts();
    for i in 0..70 {
        if i > 0 {
            b.restart().unwrap();
        }
        let _ = session_backend_util::poll_all(&mut b);
    }
    let h = boots.lock().unwrap();
    let kept: u64 = h.boots.iter().map(|(_, a)| a.acct.frames).sum();
    let lost = |c: Cause| h.folded.losses.iter().filter(|r| r.cause == c).map(|r| r.frames).sum::<u64>();
    let gaps = lost(Cause::SequenceGap);
    assert!(
        h.boots.len() == BOOT_ACCOUNTS && h.dropped == 6 && h.folded.boots == 6 && h.folded.frames == 12 && kept == 128 && gaps == 6 && h.folded.unclean == 6,
        "{} boots kept ({kept} frames), {} dropped; folded: {} boots, {} frames, {gaps} frames lost to sequence gaps, {} unclean; losses {:?}",
        h.boots.len(),
        h.dropped,
        h.folded.boots,
        h.folded.frames,
        h.folded.unclean,
        h.folded.losses
    );
}

#[test]
fn today_i1_genx320_receiver_startup_stays_uncertain() {
    // Regression: the device streams before the receiver's counters are attached, so discards before the reader's first
    // reading became its baseline, never counted, and End said nothing of them. A boot whose counters were attached
    // with no reading from before the device streamed now ends uncertain without a bound, whatever its readings
    // after; given a reading from before streaming (here 0 against 4 when attached), every discard since is counted.
    use unievent_backend::{Backend, Poll};
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults};
    use unievent_backend_genx320::{Genx320, Options, RECEIVER_DISCARDS};
    use unievent_capture::csi2;
    use std::time::{Duration, Instant};
    let file = std::env::temp_dir().join(format!("csi2_startup_{}", std::process::id()));
    std::fs::write(&file, "CSI2_DISCARDS_OVERFLOW 0x00000004\nCSI2_DISCARDS_INACTIVE 0x0\nCSI2_DISCARDS_UNMATCHED 0x0\nCSI2_DISCARDS_LEN_LIMIT 0x0\n").unwrap();
    let frames = session_backend_util::genx_frames(&(0..20u64).map(|i| vec![th(6400 + 64 * i), cd(0, 1, 1, 6401 + 64 * i, 1)]).collect::<Vec<_>>());
    let run = |before: Option<csi2::Snapshot>| {
        let b = Genx320::new(FakeDevice::new(frames.clone(), FakeFaults::default()), Options::default()).unwrap();
        let mut b = match before {
            Some(s) => b.with_receiver_from(csi2::Reader::open(&file), s),
            None => b.with_receiver(csi2::Reader::open(&file)),
        }.with_clock({ let now = Instant::now(); std::sync::Arc::new(move || now) });
        b.synchronize_receiver();
        let (mut last, mut tail) = (None, None);
        while tail.is_none() {
            match b.poll(Instant::now() + Duration::from_millis(5)) {
                Ok(Poll::Packet(p)) => {
                    if let Some(e) = p.evidence.iter().find(|e| e.counter == RECEIVER_DISCARDS) {
                        last = Some(e.value);
                    }
                    if let unievent_contract::Record::End { tail: t, .. } = p.record {
                        tail = Some(t);
                    }
                }
                Ok(Poll::Ended) | Err(_) => break,
                Ok(Poll::Pending) => {}
            }
        }
        (last, tail.map(|t| matches!(t, unievent_contract::Tail::Uncertain(c) if c.hi().is_none())))
    };
    let (attached, from) = (run(None), run(Some(csi2::Snapshot([0; 4]))));
    let _ = std::fs::remove_file(&file);
    assert!(attached == (Some(Some(0)), Some(true)) && from == (Some(Some(4)), Some(false)), "(last reading, End unbounded): attached while streaming {attached:?}; from a reading before {from:?}");
}

#[test]
fn today_i1_genx320_final_reading_follows_the_cutoff() {
    // Regression: the final-reading test moved the counters before the frames were drained, so a periodic
    // read could publish them on an ordinary frame and a backend without the final reading passed it. Here the
    // counters move only inside the device's cutoff, after the last frame: only a reading begun after the cutoff
    // sees them, and End's reading carries them.
    use unievent_backend::{Backend, Poll};
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults};
    use unievent_backend_genx320::{Genx320, Options, RECEIVER_DISCARDS};
    use unievent_capture::csi2;
    use std::time::{Duration, Instant};
    let file = std::env::temp_dir().join(format!("csi2_cutoff_{}", std::process::id()));
    let regs = |o: u32| format!("CSI2_DISCARDS_OVERFLOW 0x{o:08x}\nCSI2_DISCARDS_INACTIVE 0x0\nCSI2_DISCARDS_UNMATCHED 0x0\nCSI2_DISCARDS_LEN_LIMIT 0x0\n");
    std::fs::write(&file, regs(7)).unwrap();
    let frames = session_backend_util::genx_frames(&(0..20u64).map(|i| vec![th(6400 + 64 * i), cd(0, 1, 1, 6401 + 64 * i, 1)]).collect::<Vec<_>>());
    let (at_cut, moved) = (file.clone(), regs(10));
    let device = FakeDevice::new(frames, FakeFaults::default()).on_cutoff(move || std::fs::write(&at_cut, &moved).unwrap());
    let mut b = Genx320::new(device, Options::default()).unwrap().with_receiver_from(csi2::Reader::open(&file), csi2::Snapshot([7, 0, 0, 0])).with_clock({ let now = Instant::now(); std::sync::Arc::new(move || now) });
    b.synchronize_receiver();
    // Install on the actual worker after all prior reads; no periodic/final read can race the cutoff observation.
    let gate = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let (entered, held) = std::sync::mpsc::channel();
    let blocked = gate.clone();
    b.observe_receiver_reads(Some(std::sync::Arc::new(move || {
        let _ = entered.send(());
        let mut released = blocked.0.lock().unwrap();
        while !*released { released = blocked.1.wait(released).unwrap(); }
    })));
    let resume = gate.clone(); let mut held = Some(held);
    unievent_backend_genx320::seam::set(Some(Box::new(move |at| {
        if at == unievent_backend_genx320::seam::At::FinalReadWait {
            if let Some(held) = held.take() {
                held.recv().unwrap();
                *resume.0.lock().unwrap() = true; resume.1.notify_all();
            }
        }
    })));
    let (mut readings, mut end) = (Vec::new(), None);
    while end.is_none() {
        match b.poll(Instant::now() + Duration::from_millis(5)) {
            Ok(Poll::Packet(p)) => {
                if let Some(e) = p.evidence.iter().find(|e| e.counter == RECEIVER_DISCARDS) {
                    readings.push(e.value);
                }
                if let unievent_contract::Record::End { tail, .. } = p.record {
                    end = Some(tail);
                }
            }
            Ok(Poll::Ended) | Err(_) => break,
            Ok(Poll::Pending) => {}
        }
    }
    unievent_backend_genx320::seam::set(None);
    *gate.0.lock().unwrap() = true; gate.1.notify_all();
    b.observe_receiver_reads(None);
    b.synchronize_control();
    let _ = std::fs::remove_file(&file);
    assert!(readings.first() == Some(&Some(0)) && readings.last() == Some(&Some(3)) && end.is_some(), "readings {readings:?}; End {end:?}");
}


/// Synthetic losses are deliberately planted, so their declaration and every
/// counter reading must distinguish them from a real queue overflow.
#[test]
fn today_i1_synthetic_drops_use_planted_cause() {
    use std::time::Instant;
    use unievent_backend::{Backend, Poll};
    use unievent_backend_synthetic::{Faults, Options, Synthetic};

    let mut source = Synthetic::new(Options {
        windows: 4,
        faults: Faults { drop_every: Some(3), ..Faults::default() },
        ..Options::default()
    }).unwrap();
    let counter_causes: Vec<_> = source.contract().observation.counters.iter().map(|c| c.cause).collect();
    let mut readings = Vec::new();
    while let Poll::Packet(packet) = source.poll(Instant::now()).unwrap() {
        readings.extend(packet.evidence.iter().map(|e| (e.cause, e.value)));
    }
    let (dropped, _) = source.dropped();
    assert!(dropped > 0 && readings.iter().any(|(_, n)| *n == Some(dropped)), "the fixture must emit its planted loss count");
    assert_eq!((counter_causes, readings.iter().map(|(cause, _)| *cause).collect::<Vec<_>>()), (vec![11], vec![11; readings.len()]), "declaration and evidence must identify planted drops");
}


#[path = "../../unievent-cli/src/live_report.rs"]
mod live_report_format;

/// The real live-report formatter exposes values without Rust Debug syntax,
/// keeps vectors as compact JSON, and quotes text even when it contains spaces.
#[test]
fn today_i1_live_report_is_machine_readable() {
    use unievent_capture::{CaptureAccounting, FrameTiming};
    use unievent_session::{Health, Reason, Tail};
    let mut a = CaptureAccounting::default();
    a.frames = 4;
    a.first_sequence = Some(17);
    a.bytes_valid = 128;
    a.valid_min = Some(24);
    a.valid_max = 40;
    let timing = FrameTiming {
        period_us: Some(4000), frame_gap_frames: 2,
        gaps: vec![(3, 12000, 1, 2)], jitter_steps: 1,
        jitter: vec![(2, 8000, 1, 1)], sensor_only: vec![(1, 500)],
        ..FrameTiming::default()
    };
    let mut health = Health::default();
    health.admitted = 9;
    health.source_lost = 2;
    health.last_seq = 9;
    health.tail = Tail::Uncertain { last_committed: 8 };
    health.stored = Tail::Complete { last: 8 };
    let reason = Reason::SourceFailed("read failed\nnext".into());
    let actual = [
        live_report_format::frames(&a, &timing, 2.0, 3, 4096, "/dev/heap with space", "/dev/video0"),
        live_report_format::output("my recording.raw", 128, Some("disk full")),
        live_report_format::gaps(&timing),
        live_report_format::session(&health, 2, Some(7), Some(&reason), "unavailable (permission denied)"),
    ].join("\n");
    let expected = concat!(
        "frames=4 frames_per_s=2.00 period_us=4000 first_sequence=17 buffers=3 buffer_bytes=4096 bytes_valid=128 valid_min=24 valid_max=40 heap=\"/dev/heap with space\" dev=\"/dev/video0\"\n",
        "out=\"my recording.raw\" payload_bytes=128 write_error=\"disk full\"\n",
        "frame_gap_frames=2 confirmed_host_gaps=[[3,12000,1,2]] sensor_only_holes=[[1,500]] host_timestamp_jitter=1 host_timestamp_jitter_samples=[[2,8000,1,1]]\n",
        "scope=\"session\" tail=\"uncertain\" tail_last=8 stored=\"complete\" stored_last=8 lane_lost=2 lane_uncertain_after=7 lane_ended=\"source_failed\" lane_error=\"read failed\\nnext\" source_lost=2 i2c=\"unavailable (permission denied)\"",
    );
    assert_eq!(actual, expected, "live report must expose JSON values after every key=");
    assert_eq!(live_report_format::number(f64::NAN, 2), "null");
    assert_eq!(live_report_format::number(f64::INFINITY, 2), "null");
    assert_eq!(live_report_format::text("quote\" tab\t slash\\ control\u{0001}"), "\"quote\\\" tab\\t slash\\\\ control\\u0001\"");
    let empty = live_report_format::session(&{ let mut h = health.clone(); h.tail = Tail::Running; h.stored = Tail::Running; h }, 0, None, None, "disabled");
    assert!(empty.contains("tail_last=null") && empty.contains("lane_ended=null") && empty.contains("lane_error=null"));
}


#[path = "../../unievent-cli/src/live_archive.rs"]
mod live_archive_capture;

/// The real CLI archive helper must attach, close, and publish an exact session archive.
#[test]
fn today_i1_live_capture_attaches_session_recorder() {
    let _runtime = unievent_record::seam::deterministic();
    use std::time::Duration;
    use unievent_backend::Backend;
    use unievent_backend_synthetic::{Options, Synthetic};
    use unievent_session::Config;
    let root = std::env::temp_dir().join(format!("event-vision-sdk-cli-archive-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let output = root.join("capture.mcap");
    std::fs::write(&output, b"old recording").unwrap();
    let source = Synthetic::new(Options { windows: 1, ..Options::default() }).unwrap();
    let args = vec!["capture".into(), "--archive".into(), output.to_string_lossy().into_owned(), "--archive-byte-ceiling".into(), "1024".into(), "--archive-frame-ceiling".into(), "1".into()];
    let (remaining, options) = live_archive_capture::parse(&args).unwrap();
    assert_eq!(remaining, ["capture"]);
    let options = options.unwrap();
    assert!(options.require_distinct(&root.join(".").join("capture.mcap")).is_err(), "aliased RAW and archive destinations must be refused");
    let mut builder = live_archive_capture::builder(Config::default()).unwrap();
    let now = std::time::Instant::now();
    builder.clock(std::sync::Arc::new(move || now));
    let archive = live_archive_capture::Pending::attach(&mut builder, &source.contract(), &options).unwrap();
    assert_eq!(std::fs::read(&output).unwrap(), b"old recording", "startup must preserve existing output");
    let health = builder.start(source).finish(Duration::from_secs(5)).unwrap();
    assert!(health.branches.iter().any(|b| b.name == "archive" && b.failed.is_none() && b.written > 0), "live capture must wire its optional archive into a SessionRecorder branch");
    archive.publish(&health).unwrap();
    let recovered = unievent_record::recover(&std::fs::read(&output).unwrap(), unievent_record::Mode::Strict, &[], &[]).unwrap();
    assert!(recovered.closed && recovered.records.iter().any(|r| matches!(r.body, unievent_record::Body::Packet { .. })), "published archive must close and recover real packets");
    for bad in [vec!["--archive", "x"], vec!["--archive-byte-ceiling", "0"], vec!["--archive-frame-ceiling", "1"], vec!["--archive", "--secs"]] {
        assert!(live_archive_capture::parse(&bad.iter().map(|s| s.to_string()).collect::<Vec<_>>()).is_err());
    }
    let source = Synthetic::new(Options::default()).unwrap();
    let mut builder = live_archive_capture::builder(Config::default()).unwrap();
    let now = std::time::Instant::now();
    builder.clock(std::sync::Arc::new(move || now));
    let impossible = live_archive_capture::Options { path: output.clone(), byte_ceiling: u64::MAX / 4, frame_ceiling: 1 };
    let before = std::fs::read(&output).unwrap();
    assert!(live_archive_capture::Pending::attach(&mut builder, &source.contract(), &impossible).is_err(), "storage admission must reject an impossible declared rate");
    assert_eq!(std::fs::read(&output).unwrap(), before, "failed startup must preserve published output");
    let source = Synthetic::new(Options { windows: 1, ..Options::default() }).unwrap();
    let mut builder = live_archive_capture::builder(Config::default()).unwrap();
    let now = std::time::Instant::now();
    builder.clock(std::sync::Arc::new(move || now));
    let archive = live_archive_capture::Pending::attach(&mut builder, &source.contract(), &options).unwrap();
    let mut failed = builder.start(source).finish(Duration::from_secs(5)).unwrap();
    failed.branches[0].failed = Some("simulated close failure".into());
    assert!(archive.publish(&failed).is_err(), "failed recorder close must refuse publication");
    assert_eq!(std::fs::read(&output).unwrap(), before, "failed close must preserve published output");
    std::fs::remove_dir_all(root).unwrap();
}


/// A recorder closed by source failure must retain a failure category in its archive.
#[test]
fn today_i1_session_recorder_preserves_failed_close() {
    let _runtime = unievent_record::seam::deterministic();
    use std::time::Instant;
    use unievent_backend::Backend;
    use unievent_backend_synthetic::{Options, Synthetic};
    use unievent_record::{Body, Mode, Probe, Recorder, SessionRecorder, Settings, StorageDecl};
    use unievent_session::{PacketRecorder, Reason};
    struct FastProbe;
    impl Probe for FastProbe {
        fn write_all(&mut self, _: &[u8]) -> std::io::Result<()> { Ok(()) }
        fn sync_data(&mut self) -> std::io::Result<()> { Ok(()) }
        fn elapsed(&self, _: std::time::Instant) -> std::time::Duration { std::time::Duration::from_nanos(1) }
    }
    let path = std::env::temp_dir().join(format!("event-vision-sdk-failed-close-{}.mcap", std::process::id()));
    struct VirtualStorage(std::fs::File);
    impl unievent_record::Storage for VirtualStorage {
        fn write_all(&mut self, bytes: &[u8]) -> std::io::Result<()> { std::io::Write::write_all(&mut self.0, bytes) }
        fn sync_data(&mut self) -> std::io::Result<()> { self.0.sync_data() }
        fn write_elapsed(&self, _: Instant) -> std::time::Duration { std::time::Duration::ZERO }
        fn sync_elapsed(&self, _: Instant) -> std::time::Duration { std::time::Duration::ZERO }
    }
    let file = VirtualStorage(std::fs::File::create(&path).unwrap());
    let source = Synthetic::new(Options::default()).unwrap();
    let settings = Settings { storage: StorageDecl { probe_bytes: 4096, byte_ceiling: 1, frame_ceiling: 1, evidence_ceiling: 1, ..StorageDecl::default() }, ..Settings::default() };
    let mut recorder = Recorder::open(file, settings, &mut FastProbe, [5;16], 0, 0).unwrap();
    recorder.source(&source.contract(), 0).unwrap();
    let mut adapter = SessionRecorder::with_clock(recorder, Instant::now(), 0).unwrap();
    adapter.close(&Reason::SourceFailed("camera read failed".into())).unwrap();
    let archive = unievent_record::recover(&std::fs::read(&path).unwrap(), Mode::Strict, &[], &[]).unwrap();
    std::fs::remove_file(path).unwrap();
    let reason = archive.records.iter().find_map(|r| match &r.body {
        Body::Json { t, value } if t == "closed" => value.get("reason").and_then(|v| v.as_str()),
        _ => None,
    });
    assert_eq!(reason, Some("failed"), "source failure must not be relabeled as a requested stop");
}

const CERTIFY_DISPATCH: &str = "__certify_dispatch";
fn certify_selected(worker: &str) -> bool {
    let args: Vec<_> = std::env::args().collect();
    args.iter().any(|a| a == worker) && args.windows(2).any(|a| a[0] == "--skip" && a[1] == CERTIFY_DISPATCH)
}
fn certify_case(plan: unievent_backend::harness::Plan, worker: &str) -> Result<unievent_backend::harness::Report, String> {
    let mut command = std::process::Command::new(std::env::current_exe().map_err(|e| e.to_string())?);
    command.args(["--exact", worker, "--nocapture", "--include-ignored", "--skip", CERTIFY_DISPATCH]);
    let now = std::time::Instant::now();
    unievent_backend::harness::certify_process(plan, unievent_backend::harness::ProcessJob::new(command, Vec::new()).with_clock(std::sync::Arc::new(move || now))).map_err(|e| e.to_string())
}
