//! I3, one incident, many witnesses, no double count. Two witnesses are one incident only when their spans overlap
//! in the first correlation domain both carry in the same scope (source sequence of one source, then ticks of one
//! clock epoch, then poll interval of one poller); sharing none, each stays its own incident, flagged uncorrelated.
//! Branch views reference incidents by identity, so a total over branches counts each incident once, and one
//! incident never carries two counts. Unresolved overlap is shown, never summed: incidents that may be one loss give
//! the interval from the largest count to the sum, never an exact total. A loss is blamed on the receiver only when a
//! receiver witness shows it.
//!
//! Witnesses whose windows overlap are one incident, but not one population, and equal windows are not one either: each
//! witness bounds the events in its own windows. Two witnesses hold no event in common only when they share a domain
//! in one scope and are disjoint there; an incident holds at least the sum over witnesses pairwise so apart and at
//! most the sum over all, so joining never undercounts and repetition never overcounts. A total over branch views
//! counts unique source events. Identities are namespaced by acquisition, so independent histories never collide.

mod accounting_util;

use std::collections::BTreeMap;
use unievent_capture::replay::{ReplayFaults, ReplaySource};
use unievent_capture::Capture;
use unievent_conformance::gen::Rng;
use unievent_conformance::words::{cd, le, sensor, th, Events};
use unievent_core::count::{Count, Unit};
use unievent_core::ids::{BootId, ClockEpochId, StreamId};
use unievent_evidence::{AcquisitionId, BranchId, Cause, LossLedger, LossRecord, PollerId, Scoped, Stage};
use unievent_evt::Evt21Decoder;

/// A witness's half-open span in one domain: `(scope, first, end)`.
type Span = Option<(u64, u64, u64)>;
/// Spans in the order the domains are tried: source sequence, ticks, poll interval.
type Spans = [Span; 3];

/// The model, witness rule: `Some(joined)` from the first domain both carry in one scope, `None` (uncorrelated) when
/// there is none.
fn joins(a: &Spans, b: &Spans) -> Option<bool> {
    a.iter().zip(b).find_map(|(x, y)| match (*x, *y) {
        (Some((s, a0, a1)), Some((t, b0, b1))) if s == t => Some(a0 < b1 && b0 < a1),
        _ => None,
    })
}

/// The model, branch rule, over counts in one unit (incomparable units stay separate totals). The total over branch
/// views of `(incident, count)` counts each incident once; an incident seen with two different counts is a conflict
/// (`None`), never resolved by picking one. `unresolved` pairs incidents whose witnesses share no domain, so they may
/// be one loss: each group they join (transitively) lies between its largest count and its sum. Returns the total as
/// `(lo, hi)`, exact only when no overlap is unresolved; `None` also for a pair naming no incident.
fn total(views: &[&[(u64, u64)]], unresolved: &[(u64, u64)]) -> Option<(u64, u64)> {
    let mut seen = BTreeMap::new();
    for &(id, n) in views.iter().flat_map(|v| v.iter()) {
        if *seen.entry(id).or_insert(n) != n {
            return None;
        }
    }
    let mut group: BTreeMap<u64, u64> = seen.keys().map(|&id| (id, id)).collect();
    for &(a, b) in unresolved {
        let (ga, gb) = (*group.get(&a)?, *group.get(&b)?);
        group.values_mut().filter(|g| **g == gb).for_each(|g| *g = ga);
    }
    let mut spans = BTreeMap::<u64, (u64, u64)>::new();
    for (id, &n) in &seen {
        let s = spans.entry(group[id]).or_default();
        *s = (s.0.max(n), s.1 + n);
    }
    Some(spans.values().fold((0, 0), |t, s| (t.0 + s.0, t.1 + s.1)))
}

/// The model, apart: two witnesses hold no event in common when they share a domain in one scope and are disjoint there.
fn apart(a: &Spans, b: &Spans) -> bool {
    a.iter().zip(b).any(|(x, y)| matches!((*x, *y), (Some((s, a0, a1)), Some((t, b0, b1))) if s == t && (a1 <= b0 || b1 <= a0)))
}

/// The model, one incident's count `(lo, hi)` from its witnesses' counts: at least the sum over witnesses pairwise
/// apart, largest first; at most the sum over all.
fn incident_count(ws: &[Spans], counts: &[(u64, Option<u64>)]) -> (u64, Option<u64>) {
    let mut order: Vec<usize> = (0..ws.len()).collect();
    order.sort_by_key(|&k| std::cmp::Reverse(counts[k].0));
    let (mut chosen, mut lo) = (Vec::<usize>::new(), 0);
    for k in order {
        if chosen.iter().all(|&j| apart(&ws[j], &ws[k])) {
            chosen.push(k);
            lo += counts[k].0;
        }
    }
    (lo, counts.iter().try_fold(0, |s, c| c.1.map(|h| s + h)))
}

/// The model, incidents of one branch from its witnesses' spans: witnesses joined by the witness rule, directly or
/// through others, are one incident (groups of witness indices, each in order, in order of their first witness). Two
/// incidents may share events when a pair of their witnesses is not apart.
fn incidents_of(ws: &[Spans]) -> (Vec<Vec<usize>>, Vec<(usize, usize)>) {
    let mut group: Vec<usize> = (0..ws.len()).collect();
    for a in 0..ws.len() {
        for b in 0..a {
            if joins(&ws[a], &ws[b]) == Some(true) {
                let (ga, gb) = (group[a], group[b]);
                group.iter_mut().filter(|g| **g == ga).for_each(|g| *g = gb);
            }
        }
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for w in 0..ws.len() {
        match groups.iter_mut().find(|g| group[g[0]] == group[w]) {
            Some(g) => g.push(w),
            None => groups.push(vec![w]),
        }
    }
    let mut pairs = Vec::new();
    for a in 0..groups.len() {
        for b in a + 1..groups.len() {
            if groups[a].iter().any(|&x| groups[b].iter().any(|&y| !apart(&ws[x], &ws[y]))) {
                pairs.push((a, b));
            }
        }
    }
    (groups, pairs)
}

/// The model, attribution: a loss is blamed on the receiver only when a receiver witness (its sequence numbers, host
/// timestamps or discard counters) shows it; a hole in sensor time alone does not.
fn attributed(blames_receiver: bool, receiver_witness: bool) -> bool {
    !blames_receiver || receiver_witness
}

// ---- planted defects ----

#[test]
fn plant_i3_cumulative_merge() {
    let (a, b): (&[(u64, u64)], &[(u64, u64)]) = (&[(1, 5)], &[(1, 5), (2, 3)]);
    assert_eq!(total(&[a, b], &[]), Some((8, 8)));
}

#[test]
fn plant_i3_conflicting_counts_resolved() {
    let (a, b): (&[(u64, u64)], &[(u64, u64)]) = (&[(1, 5)], &[(1, 4)]);
    assert_eq!(total(&[a, b], &[]), None);
}

#[test]
fn plant_i3_unresolved_overlap_summed() {
    // A receiver counter of 5 and a sequence gap of 3 with no shared domain may be one loss: between 5 and 8, never an
    // exact 8 or 5. A third incident joined to either widens the same group.
    let (a, b, c): (&[(u64, u64)], &[(u64, u64)], &[(u64, u64)]) = (&[(1, 5)], &[(2, 3)], &[(3, 2)]);
    assert_eq!(total(&[a, b], &[(1, 2)]), Some((5, 8)));
    assert_eq!(total(&[a, b, c], &[(1, 2), (3, 2)]), Some((5, 10)));
    assert_eq!(total(&[a, b, c], &[(1, 2)]), Some((7, 10)));
}

#[test]
fn plant_i3_join_through_a_later_domain() {
    // Sequence spans are disjoint, tick spans overlap: the sequence domain decides, so these are two incidents.
    let (a, b) = ([Some((0, 10, 12)), Some((0, 100, 200)), None], [Some((0, 20, 22)), Some((0, 150, 250)), None]);
    assert_eq!(joins(&a, &b), Some(false));
}

#[test]
fn plant_i3_no_shared_domain_joined() {
    // A receiver counter placed only by poll interval, a sequence gap only by sequence: no shared domain.
    let (a, b) = ([None, None, Some((0, 0, 50))], [Some((0, 7, 8)), None, None]);
    assert_eq!(joins(&a, &b), None);
}

#[test]
fn plant_i3_join_across_scopes() {
    // Equal numbers from two sources' sequences, and from two clock epochs, are not one domain.
    let (p, q) = ([Some((1, 10, 12)), Some((0, 100, 200)), None], [Some((2, 10, 12)), Some((1, 100, 200)), None]);
    assert_eq!(joins(&p, &q), None);
    let r = [Some((1, 20, 22)), None, None];
    assert_eq!(joins(&p, &r), Some(false));
}

#[test]
fn plant_i3_hole_blamed_on_receiver() {
    assert!(!attributed(true, false));
    assert!(attributed(true, true) && attributed(false, false));
}

#[test]
fn plant_i3_join_not_transitive() {
    // Witnesses 0 and 1 are disjoint in sequence; witness 2, last, overlaps both: one loss, one incident.
    let ws = [[Some((0, 10, 12)), None, None], [Some((0, 20, 22)), None, None], [Some((0, 11, 21)), None, None]];
    assert_eq!(incidents_of(&ws), (vec![vec![0, 1, 2]], vec![]));
}

#[test]
fn plant_i3_joined_witnesses_bounded() {
    // Regression: exact losses of 2 at sequence [10, 12) and [20, 22) and a witness of at least 1 over [10, 22) are
    // one incident of at least 4, never 2. A (exactly 10, poll [0, 100)), B (unknown, the same poll and
    // ticks [20, 30)), C (exactly 10, ticks [1, 9)), D (unknown, ticks [0, 30)): B's ticks prove nothing about A's
    // events, so at least 10, never 20. Two exact counts of 3 over one window are not one population: 3 to 6.
    let ws = [[Some((0, 10, 12)), None, None], [Some((0, 20, 22)), None, None], [Some((0, 10, 22)), None, None]];
    assert_eq!(incident_count(&ws, &[(2, Some(2)), (2, Some(2)), (1, None)]), (4, None));
    let abcd = [[None, None, Some((0, 0, 100))], [None, Some((0, 20, 30)), Some((0, 0, 100))], [None, Some((0, 1, 9)), None], [None, Some((0, 0, 30)), None]];
    assert_eq!(incident_count(&abcd, &[(10, Some(10)), (0, None), (10, Some(10)), (0, None)]), (10, None));
    let one = [[Some((0, 5, 6)), None, None], [Some((0, 5, 6)), None, Some((0, 1, 2))]];
    assert_eq!(incident_count(&one, &[(3, Some(3)), (3, Some(3))]), (3, Some(6)));
}

#[test]
fn plant_i3_proven_disjoint_flagged() {
    // A receiver counter placed by poll interval, and an incident of two sequence gaps placed in poll interval away from
    // it: proven apart, never flagged. Without the second gap's poll window, nothing places it against the counter.
    let ws = [[None, None, Some((0, 0, 50))], [Some((0, 7, 8)), None, Some((0, 60, 70))], [Some((0, 7, 8)), None, Some((0, 65, 70))]];
    assert_eq!(incidents_of(&ws), (vec![vec![0], vec![1, 2]], vec![]));
    let ws = [ws[0], ws[1], [Some((0, 7, 8)), None, None]];
    assert_eq!(incidents_of(&ws), (vec![vec![0], vec![1, 2]], vec![(0, 1)]));
}

// ---- today's code ----

#[test]
fn today_i3_shared_history_merge() {
    let ev = |n| Count::exact(Unit::Events, n);
    let mut base = LossLedger::new();
    base.record(Stage::Decode, Cause::OutOfGeometry, 1, 0, ev(1), None); // incident 0, shared
    let (mut a, mut b) = (base.branch(BranchId(1)), base.branch(BranchId(2)));
    a.record(Stage::Filter, Cause::IntentionalFilter, 0, 0, ev(4), None); // incident 1, branch a
    b.record(Stage::Represent, Cause::OutsideTimeWindow, 0, 0, ev(2), None); // incident 2, branch b
    let a = LossLedger::union(&[&a, &b]).expect("branch views agree on their shared incidents");
    // Without spans no pair is proven apart: the unique events lie between the largest count and the sum.
    let (lo, hi) = total(&[&[(0, 1), (1, 4)], &[(0, 1), (2, 2)]], &[(0, 1), (0, 2), (1, 2)]).unwrap();
    assert_eq!(a.events_lost(), Count::between(Unit::Events, lo, hi).unwrap(), "merged ledger {:?}", a.records());
}

/// The ledger of 2000 steps of 64 us (three events each) replayed in frames of 256 words, one period apart.
fn ledger(words: &[u64], faults: ReplayFaults, period_us: i64) -> LossLedger {
    ledger_in(words, faults, period_us, None)
}

/// As [`ledger`], with the recording's id `acq` when given, else in a minted acquisition.
fn ledger_in(words: &[u64], faults: ReplayFaults, period_us: i64, acq: Option<AcquisitionId>) -> LossLedger {
    let payload = le(words);
    let mut src = ReplaySource::new(&payload, 7, 256);
    src.end_proven = true;
    if let Some(a) = acq {
        src = src.with_acquisition(a).unwrap();
    }
    (src.min_words, src.period_us, src.faults) = (256, period_us, faults);
    let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320));
    while cap.step(&mut Events::default(), &mut |_: &[u8]| {}).unwrap().is_some() {}
    cap.ledger().0
}

#[test]
fn today_i3_frame_loss_counted_once() {
    // A lost frame is witnessed by the sequence number (when it advanced), the host timestamp step and the hole in
    // sensor time: the frame records total one frame per lost frame.
    let (words, _) = sensor(0, 2000, 3);
    let f = ReplayFaults::default();
    for (name, faults, lost) in [
        ("sequence advanced", ReplayFaults { lose_counted: Some(10), ..f }, 1),
        ("silent", ReplayFaults { lose_silent: Some(10), ..f }, 1),
        ("both", ReplayFaults { lose_counted: Some(10), lose_silent: Some(20), ..f }, 2),
    ] {
        let l = ledger(&words, faults, 4096);
        let frames: u64 = l.records().iter().filter(|r| matches!(r.cause, Cause::SequenceGap | Cause::FrameGap)).map(|r| r.frames).sum();
        assert_eq!(frames, lost, "{name}: ledger {:?}", l.records());
    }
}

#[test]
fn today_i3_sensor_hole_not_blamed_on_receiver() {
    // An OTHERS word matching the end-of-frame marker at word 10 cuts the first frame across TIME_HIGH steps. The
    // receiver delivered every frame, in sequence, one period apart: no receiver witness of any loss exists.
    let (mut words, _) = sensor(0, 2000, 3);
    words.insert(10, 0xE000_0019_0000_0000);
    let l = ledger(&words, ReplayFaults::default(), 4096);
    let blamed: Vec<_> = l.records().into_iter().filter(|r| matches!(r.cause, Cause::SequenceGap | Cause::FrameGap | Cause::ReceiverDiscard)).collect();
    assert!(attributed(!blamed.is_empty(), false), "no receiver witness, ledger blames the receiver: {blamed:?}");
    let sensor: Vec<_> = l.incidents().iter().flat_map(|i| &i.witnesses).filter(|w| w.record.cause == Cause::SensorTimeHole).collect();
    assert_eq!(sensor.len(), 1, "the fixture's sensor hole has its own witness: {}", l.to_json());
    let hole = sensor[0];
    assert_eq!((hole.record.stage, hole.record.frames, hole.record.packets, hole.record.events), (Stage::Capture, 0, 0, Count::at_least(Unit::Events, 0)), "sensor hole attribution and count");
    assert!(hole.spans.ticks.is_some() && hole.spans.seq.is_none() && hole.spans.poll.is_none(), "sensor hole has sensor-time evidence only: {hole:?}");
}

#[test]
fn today_i3_cut_overlap_closes_at_resync() {
    // Regression: a frame cut at a false marker with its rest undecided. In the first stream the next frame's first
    // TIME_HIGH repeats the cut frame's unit, so continuity is proven there, and its later TIME_HIGH skips a unit: a
    // later loss, not the cut's. In the second, the next frame's first TIME_HIGH itself skips: that hole may be the
    // cut's. Frames of 4 words.
    let m = 0xE000_0019_0000_0000;
    let unit = |t: u64| vec![th(t), cd(0, 1, 1, t + 1, 1), cd(32, 2, 0, t + 2, 1), cd(64, 3, 1, t + 3, 1)];
    for (name, second, overlaps) in [
        ("continuity proven, then a hole", vec![th(0), cd(0, 4, 1, 4, 1), th(128), cd(32, 4, 1, 129, 1)], 0),
        ("a hole at the first TIME_HIGH", vec![th(128), cd(0, 4, 1, 129, 1), th(192), cd(32, 4, 1, 193, 1)], 1),
    ] {
        let words = [vec![th(0), cd(0, 1, 1, 1, 1), m, cd(32, 2, 1, 2, 1)], second, unit(256), unit(320)].concat();
        let payload = le(&words);
        let mut src = ReplaySource::new(&payload, 7, 4);
        src.end_proven = true;
        src.min_words = 4;
        let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320));
        while cap.step(&mut Events::default(), &mut |_: &[u8]| {}).unwrap().is_some() {}
        let l = cap.ledger().0;
        let has = |c| l.records().iter().any(|r| r.cause == c);
        let marked = l.anomalies().iter().find(|a| a.1 == "marker_cut_overlaps_hole").map_or(0, |a| a.2);
        assert!(has(Cause::MarkerUnresolved) && has(Cause::SensorTimeHole) && marked == overlaps, "{name}: ledger {}", l.to_json());
        // Regression: the cut and the hole are one incident, or a pair that may be one loss, exactly when the hole may
        // be the cut's; an input over later sensor time holds neither.
        let of = |id, c| l.incidents().iter().any(|i| i.id == id && i.witnesses.iter().any(|w| w.record.cause == c));
        let both = |a, b| of(a, Cause::MarkerUnresolved) && of(b, Cause::SensorTimeHole);
        let together = l.incidents().iter().filter(|i| both(i.id, i.id)).count() + l.overlaps().iter().filter(|&&(a, b)| both(a, b) || both(b, a)).count();
        let later = unievent_evidence::Spans { ticks: Some(Scoped { scope: ClockEpochId(1), start: 256, end: 384 }), ..Default::default() };
        assert_eq!((together, l.coverage(later).complete()), (overlaps as usize, true), "{name}: ledger {:?}", l.incidents());
    }
}

#[test]
fn today_i3_scoped_join() {
    let to = |s: &Spans| unievent_evidence::Spans {
        seq: s[0].map(|(k, a, b)| Scoped { scope: (StreamId(k as u32), BootId(0)), start: a, end: b }),
        ticks: s[1].map(|(k, a, b)| Scoped { scope: ClockEpochId(k), start: a, end: b }),
        poll: s[2].map(|(k, a, b)| Scoped { scope: PollerId(k as u32), start: a, end: b }),
    };
    // The ledger against a truth independent of its grouping, on random witnesses of one branch. 16 frames are lost,
    // frame k holding 1 + k % 3 events, at sequence k % 8 of stream k / 8 (equal numbers of two streams are not one
    // place), ticks [10k, 10k + 10) and poll [3k, 3k + 3). A witness of missing data sees frames [i, j) through the
    // domains it carries and reports their events exactly or as a lower bound; a witness of data set aside sees its
    // own. The ledger's incidents and the pairs that may share events follow the model, and its total holds the truth.
    // A witness's `words` is its index.
    let n = |k: u64| 1 + k % 3;
    let mut r = Rng(3_300_000);
    for case in 0..400 {
        let (mut ws, mut counts, mut lost, mut aside) = (Vec::<(Spans, bool)>::new(), Vec::new(), std::collections::BTreeSet::new(), 0);
        for _ in 0..1 + r.below(7) {
            let i = r.below(15);
            let j = (i + 1 + r.below(3)).min(16);
            let mut s: Spans = [None; 3];
            if r.below(3) > 0 && i / 8 == (j - 1) / 8 {
                s[0] = Some((i / 8, i % 8, (j - 1) % 8 + 1));
            }
            if r.below(3) > 0 {
                s[1] = Some((0, 10 * i, 10 * j));
            }
            if r.below(3) > 0 || s.iter().all(Option::is_none) {
                s[2] = Some((0, 3 * i, 3 * j));
            }
            let missing = r.below(3) > 0;
            let seen = if missing { (i..j).map(n).sum() } else { 1 + r.below(4) };
            if missing {
                lost.extend(i..j);
            } else {
                aside += seen;
            }
            ws.push((s, missing));
            counts.push(if r.below(2) == 0 { Count::exact(Unit::Events, seen) } else { Count::at_least(Unit::Events, r.below(seen + 1)) });
        }
        let truth: u64 = lost.iter().map(|&k| n(k)).sum::<u64>() + aside;
        let (groups, pairs) = incidents_of(&ws.iter().map(|w| w.0).collect::<Vec<_>>());
        let mut l = LossLedger::new();
        for (k, (s, missing)) in ws.iter().enumerate() {
            let cause = if *missing { Cause::SequenceGap } else { Cause::OutOfGeometry };
            l.witness(LossRecord { stage: Stage::Capture, cause, frames: 0, packets: 0, words: k as u64, bytes: 0, events: counts[k], first_offset: None }, to(s));
        }
        let mut got: Vec<Vec<usize>> = l.incidents().iter().map(|i| i.witnesses.iter().map(|w| w.record.words as usize).collect::<Vec<_>>()).collect();
        got.iter_mut().for_each(|g| g.sort());
        got.sort();
        let first = |id| l.incidents().iter().find(|i| i.id == id).map_or(usize::MAX, |i| i.witnesses.iter().map(|w| w.record.words as usize).min().unwrap_or(0));
        let mut flagged: Vec<(usize, usize)> = l.overlaps().iter().map(|&(a, b)| (first(a).min(first(b)), first(a).max(first(b)))).collect();
        flagged.sort();
        let mut want_pairs: Vec<(usize, usize)> = pairs.iter().map(|&(a, b)| (groups[a][0], groups[b][0])).collect();
        want_pairs.sort();
        let mut want = groups.clone();
        want.sort();
        let e = l.events_lost();
        assert!((&got, &flagged) == (&want, &want_pairs) && e.contains(truth), "case {case}: witnesses {ws:?}, counts {counts:?}, truth {truth}, ledger {}", l.to_json());
    }

    // Through capture: frames of 256 words; frame 10 lost with the sequence advanced, frame 20 silently, and sensor data
    // missing inside frame 28 with no receiver witness. A receiver counter placed by nothing joins the ledger after. The
    // hole where frame 11 resumes is no sequence-gap window: it stays a sensor hole of its own, apart from frame 28's
    // in sensor time.
    let (mut words, _) = sensor(0, 2000, 3);
    words.drain(28 * 256 + 100..28 * 256 + 104);
    let mut l = ledger(&words, ReplayFaults { lose_counted: Some(10), lose_silent: Some(20), ..ReplayFaults::default() }, 4096);
    l.record_packets(Stage::Capture, Cause::ReceiverDiscard, 5, Count::at_least(Unit::Events, 0));
    let causes = |id| l.incidents().iter().find(|i| i.id == id).map(|i| i.witnesses.iter().map(|w| w.record.cause).collect::<Vec<_>>()).unwrap_or_default();
    let frame_level = |id| l.incidents().iter().any(|i| i.id == id && i.witnesses.iter().any(|w| w.record.stage != Stage::Decode));
    let missing: Vec<Vec<Cause>> = l.incidents().iter().filter(|i| frame_level(i.id)).map(|i| causes(i.id)).collect();
    let flagged: Vec<(Vec<Cause>, Vec<Cause>)> = l.overlaps().iter().filter(|&&(a, b)| frame_level(a) && frame_level(b)).map(|&(a, b)| (causes(a), causes(b))).collect();
    let (sg, gap, hole, rx) = (vec![Cause::SequenceGap], vec![Cause::CoverageGap, Cause::FrameGap], vec![Cause::SensorTimeHole], vec![Cause::ReceiverDiscard]);
    assert_eq!(missing, [sg.clone(), gap.clone(), hole.clone(), hole.clone(), rx.clone()], "{}", l.to_json());
    // the coverage gap and the frame gap share a host window, which is no identity: the coverage gap's frames may hold
    // the sensor holes' data
    let (sh, gh, hr) = ((sg.clone(), hole.clone()), (gap.clone(), hole.clone()), (hole, rx.clone()));
    assert_eq!(flagged, [sh.clone(), sh, (sg, rx.clone()), gh.clone(), gh, (gap, rx), hr.clone(), hr], "{}", l.to_json());
    // the frame gap places its loss in the sensor time of its hole
    let frame_gap = l.incidents().iter().flat_map(|i| &i.witnesses).find(|w| w.record.cause == Cause::FrameGap).map(|w| w.spans);
    assert!(frame_gap.is_some_and(|s| s.ticks.is_some() && s.poll.is_some()), "frame gap spans {frame_gap:?}");
}

/// A sequence gap's record carrying `events`.
fn gap(events: Count) -> LossRecord {
    LossRecord { stage: Stage::Transport, cause: Cause::SequenceGap, frames: 0, packets: 0, words: 0, bytes: 0, events, first_offset: None }
}

/// Spans over source sequence `[a, b)` of stream 0, boot 0.
fn seq(a: u64, b: u64) -> unievent_evidence::Spans {
    unievent_evidence::Spans { seq: Some(Scoped { scope: (StreamId(0), BootId(0)), start: a, end: b }), ..Default::default() }
}

#[test]
fn today_i3_joined_sub_populations_kept() {
    // Regression: exact losses of 2 events at sequence [10, 12) and [20, 22), then a witness of unknown count over
    // [10, 22) that joins both into one incident. Overlapping windows are not one population: the incident holds the
    // two disjoint losses, at least 4 events, never the 2 the narrow witnesses intersect to. A second witness of one
    // narrow loss (the same window) adds nothing to the low bound; two of one window may be one loss or two.
    let ev = |n| Count::exact(Unit::Events, n);
    let mut l = LossLedger::new();
    l.witness(gap(ev(2)), seq(10, 12));
    l.witness(gap(ev(2)), seq(20, 22));
    l.witness(gap(Count::at_least(Unit::Events, 0)), seq(10, 22));
    assert_eq!((l.incidents().len(), l.events_lost()), (1, Count::at_least(Unit::Events, 4)), "joined: {}", l.to_json());
    l.witness(gap(ev(2)), seq(20, 22));
    assert_eq!((l.incidents().len(), l.events_lost()), (1, Count::at_least(Unit::Events, 4)), "joined, a loss seen twice: {}", l.to_json());
    let mut one = LossLedger::new();
    one.witness(gap(ev(3)), seq(5, 6));
    one.witness(gap(ev(3)), seq(5, 6));
    assert_eq!(one.events_lost(), Count::between(Unit::Events, 3, 6).unwrap(), "one loss, two witnesses: {}", one.to_json());
}

#[test]
fn today_i3_independent_acquisitions_kept() {
    // Regression: two independent captures (acquisitions 1 and 2) of one scene, each losing frame 5 with the sequence
    // advanced, open equal first incidents in their own histories. Combined, directly or through branch views, both
    // losses count.
    let (words, _) = sensor(0, 2000, 3);
    let faults = ReplayFaults { lose_counted: Some(5), ..ReplayFaults::default() };
    let (a, b) = (ledger_in(&words, faults, 4096, AcquisitionId::durable(1).ok()), ledger_in(&words, faults, 4096, AcquisitionId::durable(2).ok()));
    let frames = |l: &LossLedger| l.records().iter().filter(|r| r.cause == Cause::SequenceGap).map(|r| r.frames).sum::<u64>();
    for (name, u) in [("direct", LossLedger::union(&[&a, &b])), ("branch views", LossLedger::union(&[&a.branch(BranchId(1)), &b.branch(BranchId(2))]))] {
        let u = u.expect("independent histories never conflict");
        let across = u.overlaps().iter().filter(|(x, y)| x.acq != y.acq).count();
        assert_eq!((frames(&u), across), (2, 0), "{name}: {}", u.to_json());
    }
}

#[test]
fn today_i3_equal_windows_no_identity() {
    // Regression: ten events lost at tick 5. A counts exactly 10 over poll [0, 100); B, of unknown count, has the
    // same poll window and ticks [20, 30); C counts exactly 10 over ticks [1, 9); D, unknown, spans ticks [0, 30) and
    // joins them all. Equal windows supply no identity: B's ticks prove nothing about A's events, so the incident and
    // the total hold 10, never at least 20.
    let (ev, unknown) = (|n| Count::exact(Unit::Events, n), Count::at_least(Unit::Events, 0));
    let poll = |a, b| Some(Scoped { scope: PollerId(0), start: a, end: b });
    let ticks = |a, b| Some(Scoped { scope: ClockEpochId(0), start: a, end: b });
    let mut l = LossLedger::new();
    l.witness(gap(ev(10)), unievent_evidence::Spans { poll: poll(0, 100), ..Default::default() });
    l.witness(gap(unknown), unievent_evidence::Spans { ticks: ticks(20, 30), poll: poll(0, 100), ..Default::default() });
    l.witness(gap(ev(10)), unievent_evidence::Spans { ticks: ticks(1, 9), ..Default::default() });
    l.witness(gap(unknown), unievent_evidence::Spans { ticks: ticks(0, 30), ..Default::default() });
    assert!(l.events_lost().contains(10) && l.incidents().iter().all(|i| i.events().contains(10)), "ten lost: {}", l.to_json());
}

#[test]
fn today_i3_branch_exclusions_count_unique_events() {
    // Regression: two branches each set aside one event before their time base, without spans. Both may be the
    // same source event: the union counts unique source events, so 1 stays possible.
    let ev = |n| Count::exact(Unit::Events, n);
    let base = LossLedger::new();
    let (mut a, mut b) = (base.branch(BranchId(1)), base.branch(BranchId(2)));
    a.record(Stage::Decode, Cause::BeforeTimeBase, 1, 8, ev(1), None);
    b.record(Stage::Decode, Cause::BeforeTimeBase, 1, 8, ev(1), None);
    let u = LossLedger::union(&[&a, &b]).expect("independent branch records never conflict");
    assert!(u.events_lost().contains(1) && u.events_lost().contains(2), "one source event or two: {}", u.to_json());
}

#[test]
fn today_i3_bounds_hold_truth() {
    // The ledger against ground truth (`gen::witnessed`): events lost in three domains, witnesses reporting honestly
    // over windows that hold the events they saw, in a trunk and two branch views. Each incident's count holds the
    // number of distinct events its witnesses saw, and the union's total holds every lost event, never below it.
    use unievent_conformance::gen;
    let mut r = Rng(3_500_000);
    for case in 0..5000 {
        let w = gen::witnessed(&mut r);
        let l = gen::ledger(&w);
        let per: Vec<(Count, usize)> = l
            .incidents()
            .iter()
            .map(|i| (i.events(), i.witnesses.iter().flat_map(|x| w.witnesses[x.record.words as usize].1.iter()).collect::<std::collections::BTreeSet<_>>().len()))
            .collect();
        assert!(
            l.events_lost().contains(w.events.len() as u64) && per.iter().all(|&(c, n)| c.contains(n as u64)),
            "case {case}: {w:?}, incidents (count, truth) {per:?}, ledger {}",
            l.to_json()
        );
    }
}

#[test]
fn today_i3_later_hole_own_extent() {
    // Regression: a frame cut at a false marker after TIME_HIGH 0; the next frame regains time at TIME_HIGH 64
    // (closing the cut's window at 128), then jumps to 256. The hole lies in [128, 256), after the cut's window: the
    // cut and the hole are neither one incident nor a pair that may be one loss.
    let m = 0xE000_0019_0000_0000;
    let unit = |t: u64| vec![th(t), cd(0, 1, 1, t + 1, 1), cd(32, 2, 0, t + 2, 1), cd(64, 3, 1, t + 3, 1)];
    let words = [vec![th(0), cd(0, 1, 1, 1, 1), m, cd(32, 2, 1, 2, 1)], vec![th(64), cd(0, 4, 1, 65, 1), th(256), cd(32, 4, 1, 257, 1)], unit(320), unit(384)].concat();
    let payload = le(&words);
    let mut src = ReplaySource::new(&payload, 7, 4);
    src.end_proven = true;
    src.min_words = 4;
    let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320));
    while cap.step(&mut Events::default(), &mut |_: &[u8]| {}).unwrap().is_some() {}
    let l = cap.ledger().0;
    let of = |id, c| l.incidents().iter().any(|i| i.id == id && i.witnesses.iter().any(|w| w.record.cause == c));
    let both = |a, b| of(a, Cause::MarkerUnresolved) && of(b, Cause::SensorTimeHole);
    let together = l.incidents().iter().filter(|i| both(i.id, i.id)).count() + l.overlaps().iter().filter(|&&(a, b)| both(a, b) || both(b, a)).count();
    let hole = l.incidents().iter().flat_map(|i| &i.witnesses).find(|w| w.record.cause == Cause::SensorTimeHole).and_then(|w| w.spans.ticks).map(|s| (s.start, s.end));
    assert_eq!((hole, together), (Some((128, 256)), 0), "ledger {:?}", l.incidents());
}

/// Frames of 256 words; frame 10 lost with the sequence advanced, frame 20 silently, and sensor data missing inside
/// frame 28: incidents that may be one loss.
fn overlapping() -> Vec<u64> {
    let (mut words, _) = sensor(0, 2000, 3);
    words.drain(28 * 256 + 100..28 * 256 + 104);
    words
}

#[test]
fn today_i3_replay_identity_stable() {
    // Regression: a replay given its recording's id is that acquisition, so two runs of one replay serialise the
    // same ledger, overlap pairs included, whatever ran before in the process.
    let faults = ReplayFaults { lose_counted: Some(10), lose_silent: Some(20), ..ReplayFaults::default() };
    let run = || ledger_in(&overlapping(), faults, 4096, AcquisitionId::durable(9).ok());
    let (a, b) = (run(), run());
    assert!(!a.overlaps().is_empty() && a.to_json() == b.to_json(), "two runs of one replay:\n{}\n{}", a.to_json(), b.to_json());
}

#[test]
fn today_i3_recordings_never_share_identity() {
    // Regression: two recordings of two words, each holding twelve events before any TIME_HIGH, whose contents hash
    // alike under FNV-1a. Replayed with one setting and no recording id, each is its own acquisition: the union of
    // their ledgers holds all twenty-four events.
    let ledger_of = |words: &[u64]| {
        let payload = le(words);
        let mut src = ReplaySource::new(&payload, 7, 2);
        src.end_proven = true;
        src.min_words = 2;
        let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320));
        while cap.step(&mut Events::default(), &mut |_: &[u8]| {}).unwrap().is_some() {}
        cap.ledger().0
    };
    let (a, b) = (ledger_of(&[0x1, 0x67f3]), ledger_of(&[0x200, 0x2_0100_03ff_8000]));
    let u = LossLedger::union(&[&a, &b]).expect("two recordings never conflict");
    assert_eq!(u.events_lost(), Count::exact(Unit::Events, 24), "two recordings: {}", u.to_json());
}

#[test]
fn today_i3_overflowing_bounds_unbounded() {
    // Regression: two witnesses of one lost event over overlapping sequence numbers, each counting between 0 and
    // 2^63. Their high bounds sum past u64: the incident, the per-cause record and the total are unbounded, never
    // wrapped below the truth.
    let half = Count::between(Unit::Events, 0, 1 << 63).unwrap();
    let mut l = LossLedger::new();
    l.witness(gap(half), seq(5, 7));
    l.witness(gap(half), seq(6, 8));
    let all = Count::at_least(Unit::Events, 0);
    assert_eq!((l.events_lost(), l.incidents()[0].events(), l.records()[0].events), (all, all, all), "overflowing bounds: {}", l.to_json());
}

#[test]
fn today_i3_dropped_frame_apart_from_resync() {
    // Regression: frames of 256 words starting two words into a 64 us unit; frame 12 dropped on the host,
    // so frame 13's two words before its first TIME_HIGH are counted, not placed. The drop and those words lie in two
    // source frames (their sequence numbers): their events add exactly, in the trunk and across branch views.
    let (mut words, _) = sensor(0, 2000, 3);
    words.splice(1..1, [cd(0, 5, 1, 0, 1), cd(32, 5, 1, 0, 1)]);
    // Independent EVT2.1 wire oracle: this fixture tests loss accounting, so every kept CD must be in time order.
    // Read TIME_HIGH and CD LOW directly, without the SDK decoder or its anomaly counters.
    let mut high = 0;
    let times: Vec<_> = words.iter().filter_map(|&w| match w >> 60 {
        0x8 => { high = ((w >> 32) & 0x0FFF_FFFF) << 6; None }
        0 | 1 if w as u32 != 0 => Some(high + ((w >> 54) & 63)),
        _ => None,
    }).collect();
    let descent = times.windows(2).enumerate().find(|(_, t)| t[1] < t[0]);
    assert!(descent.is_none(), "DROPPED_FRAME_FIXTURE_CD_TIME_ORDER: {descent:?}");
    let payload = le(&words);
    let mut src = ReplaySource::new(&payload, 7, 256);
    src.end_proven = true;
    src.min_words = 256;
    let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320));
    cap.inject.drop_frame = Some(12);
    while cap.step(&mut Events::default(), &mut |_: &[u8]| {}).unwrap().is_some() {}
    let l = cap.ledger().0;
    let dropped = words[12 * 256..13 * 256].iter().filter(|w| *w >> 61 == 0).count() as u64;
    let views = LossLedger::union(&[&l.branch(BranchId(1)), &l.branch(BranchId(2))]).expect("views of one trunk agree");
    let exact = Count::exact(Unit::Events, dropped + 2);
    assert_eq!((l.events_lost(), views.events_lost()), (exact, exact), "drop and resync: {}", l.to_json());
}

/// Frames of 4 words: one sensor unit at `t` us.
fn unit4(t: u64) -> Vec<u64> {
    vec![th(t), cd(0, 1, 1, t + 1, 1), cd(32, 2, 0, t + 2, 1), cd(64, 3, 1, t + 3, 1)]
}

/// The decode-stage record of `cause`: (words, bytes, events).
fn decode_record(l: &LossLedger, cause: Cause) -> Option<(u64, u64, Count)> {
    l.records().into_iter().find(|r| r.stage == Stage::Decode && r.cause == cause).map(|r| (r.words, r.bytes, r.events))
}

#[test]
fn today_i3_losses_survive_decoder_replacement() {
    // Regression: a capture whose first frame of 4 words holds TIME_HIGH 0 and a loss the decoder counts, then a
    // restart (the decoder replaced by a fresh one), then clean frames. The ledger holds the counters of every decoder
    // lifetime: exactly the loss, never 0. Losses: an out-of-geometry event, a reserved word, 3 carried bytes the first
    // frame discards, and 3 bytes the replaced decoder still carried.
    use unievent_evt::Decoder;
    let fresh = || Evt21Decoder::new().with_geometry(320, 320);
    let carrying = || {
        let mut d = fresh();
        d.decode(&[1, 2, 3], &mut Events::default());
        d
    };
    let ev = |n| Count::exact(Unit::Events, n);
    let cases = [
        ("out of geometry", vec![th(0), cd(320, 1, 1, 1, 1), cd(0, 1, 1, 2, 1), cd(32, 1, 1, 3, 1)], fresh(), true, Cause::OutOfGeometry, (1, 0, ev(1))),
        ("reserved word", vec![th(0), 0x2 << 60, cd(0, 1, 1, 2, 1), cd(32, 1, 1, 3, 1)], fresh(), true, Cause::ReservedWord, (1, 0, Count::at_least(Unit::Events, 0))),
        ("carried bytes discarded", unit4(0), carrying(), true, Cause::TruncatedStream, (0, 3, Count::between(Unit::Events, 0, 32).unwrap())),
        ("carried bytes at the restart", unit4(0), carrying(), false, Cause::TruncatedStream, (0, 3, Count::between(Unit::Events, 0, 32).unwrap())),
    ];
    let (mut got, mut want) = (Vec::new(), Vec::new());
    for (name, first, decoder, step_first, cause, w) in cases {
        let words = [first, unit4(64), unit4(128), unit4(192)].concat();
        let payload = le(&words);
        let mut src = ReplaySource::new(&payload, 7, 4);
        src.end_proven = true;
        src.min_words = 4;
        let mut cap = Capture::with_decoder(src, decoder);
        if step_first {
            cap.step(&mut Events::default(), &mut |_: &[u8]| {}).unwrap();
        }
        cap.replace_decoder(fresh());
        while cap.step(&mut Events::default(), &mut |_: &[u8]| {}).unwrap().is_some() {}
        got.push((name, decode_record(&cap.ledger().0, cause)));
        want.push((name, Some(w)));
    }
    assert_eq!(got, want, "losses across a decoder replacement");
}

#[test]
fn today_i3_before_base_kept_by_ledger() {
    // Regression: a decoder that set aside one CD word before any TIME_HIGH outside the capture's frames keeps it in
    // the ledger: built directly from the decoder, through a capture given the used decoder, and through a capture
    // whose decoder is replaced by the used one after a frame that set aside a word of its own.
    use unievent_capture::{build_ledger, CaptureAccounting};
    use unievent_evt::Decoder;
    let used = || {
        let mut d = Evt21Decoder::new().with_geometry(320, 320);
        d.decode(&le(&[cd(0, 1, 1, 1, 1)]), &mut Events::default());
        d
    };
    let run = |first: Vec<u64>, replace: bool| {
        let words = [first, unit4(64), unit4(128)].concat();
        let payload = le(&words);
        let mut src = ReplaySource::new(&payload, 7, 4);
        src.end_proven = true;
        src.min_words = 4;
        let mut cap = Capture::with_decoder(src, if replace { Evt21Decoder::new().with_geometry(320, 320) } else { used() });
        if replace {
            cap.step(&mut Events::default(), &mut |_: &[u8]| {}).unwrap();
            cap.replace_decoder(used());
        }
        while cap.step(&mut Events::default(), &mut |_: &[u8]| {}).unwrap().is_some() {}
        cap.ledger().0
    };
    let total = |l: &LossLedger| decode_record(l, Cause::BeforeTimeBase).map(|r| (r.0, r.2));
    let ev = |n| Count::exact(Unit::Events, n);
    let got = [
        ("build_ledger", total(&build_ledger(&used(), &CaptureAccounting::default()).0)),
        ("with_decoder", total(&run(unit4(0), false))),
        ("replace_decoder", total(&run(vec![cd(0, 2, 1, 1, 1), th(0), cd(32, 2, 1, 2, 1), cd(64, 2, 1, 3, 1)], true))),
    ];
    assert_eq!(got, [("build_ledger", Some((1, ev(1)))), ("with_decoder", Some((1, ev(1)))), ("replace_decoder", Some((2, ev(2))))]);
}

#[test]
fn today_i3_reserved_ids_refused() {
    // Regression: no caller names an id in the minted range [2^63, 2^64), so a caller's id never meets a
    // minted one. Every entry refuses it with an error that names the range; the largest durable id is taken.
    let minted = AcquisitionId::mint();
    let errors = [
        AcquisitionId::durable(1 << 63).err(),
        AcquisitionId::durable(u64::MAX).err(),
        ReplaySource::new(&[], 7, 4).with_acquisition(minted).err(),
        unievent_raw::RawReader::new(&b"% format EVT21;height=320;width=320\n% end\n"[..], unievent_evt::TimeBase::FirstTimeHigh).unwrap().with_acquisition(minted).err(),
    ];
    let named = errors.iter().all(|e| e.is_some_and(|e| e.to_string().contains("[2^63, 2^64)")));
    assert!(named && AcquisitionId::durable((1 << 63) - 1).is_ok(), "refusals {errors:?}");
}

#[test]
fn today_i3_reused_id_merges_equal_incidents() {
    // Regression: the two recordings of `today_i3_recordings_never_share_identity`,
    // each holding twelve events before any TIME_HIGH, replayed under one caller id are one acquisition. Their equal
    // incidents merge: the union holds twelve events, not twenty-four.
    let id = AcquisitionId::durable(3).unwrap();
    let ledger_of = |words: &[u64]| {
        let payload = le(words);
        let mut src = ReplaySource::new(&payload, 7, 2).with_acquisition(id).unwrap();
        src.end_proven = true;
        src.min_words = 2;
        let mut cap = Capture::with_decoder(src, Evt21Decoder::new().with_geometry(320, 320));
        while cap.step(&mut Events::default(), &mut |_: &[u8]| {}).unwrap().is_some() {}
        cap.ledger().0
    };
    let (a, b) = (ledger_of(&[0x1, 0x67f3]), ledger_of(&[0x200, 0x2_0100_03ff_8000]));
    let u = LossLedger::union(&[&a, &b]).expect("equal incidents never conflict");
    assert_eq!(u.events_lost(), Count::exact(Unit::Events, 12), "one id, two recordings: {}", u.to_json());
}


#[test]
fn today_i3_clock_and_poller_scopes() {
    use unievent_evidence::Spans as S;
    let tick = |scope| Some(Scoped { scope: ClockEpochId(scope), start: 10, end: 20 });
    let poll = |scope| Some(Scoped { scope: PollerId(scope), start: 100, end: 200 });
    let seq = |boot| Some(Scoped { scope: (StreamId(4), BootId(boot)), start: 5, end: 6 });
    for (name, a, b, joined) in [
        ("same epoch", S { ticks:tick(1), ..S::default() }, S { ticks:tick(1), ..S::default() }, true),
        ("different epoch", S { ticks:tick(1), ..S::default() }, S { ticks:tick(2), ..S::default() }, false),
        ("different epoch falls through to poll", S { ticks:tick(1), poll:poll(0), ..S::default() }, S { ticks:tick(2), poll:poll(0), ..S::default() }, true),
        ("same poller", S { poll:poll(1), ..S::default() }, S { poll:poll(1), ..S::default() }, true),
        ("different poller", S { poll:poll(1), ..S::default() }, S { poll:poll(2), ..S::default() }, false),
        ("same boot", S { seq:seq(1), ..S::default() }, S { seq:seq(1), ..S::default() }, true),
        ("different boot", S { seq:seq(1), ..S::default() }, S { seq:seq(2), ..S::default() }, false),
    ] {
        let mut l = LossLedger::new(); l.witness(gap(Count::at_least(Unit::Events, 0)), a); l.witness(gap(Count::at_least(Unit::Events, 0)), b);
        assert_eq!(l.incidents().len(), if joined { 1 } else { 2 }, "literal scope row {name}");
    }
}

#[test]
fn today_i3_sequence_wrap_stays_in_boot() {
    use unievent_capture::{CaptureAccounting, FrameMeta};
    let mut accounting = CaptureAccounting::default(); accounting.expect_first_sequence = None;
    for (k, sequence) in [u32::MAX - 1, u32::MAX, 0, 2].into_iter().enumerate() {
        accounting.on_frame(&FrameMeta { sequence, timestamp_us:k as i64 * 1_000, error:false, bytesused:0 }, 0);
    }
    let mut l = LossLedger::new(); accounting.finish(&mut l);
    let spans: Vec<_> = l.incidents().iter().flat_map(|i| &i.witnesses).filter(|w| w.record.cause == Cause::SequenceGap).map(|w| (w.record.frames, w.spans.seq.map(|s| (s.scope, s.start, s.end)))).collect();
    assert_eq!((accounting.sequence_resets, spans), (0, vec![(1, Some(((StreamId(0), BootId(0)), 4_294_967_297, 4_294_967_298)))]), "u32 sequence wrap keeps extended sequence and boot");
}

#[test]
fn today_i3_declared_boundaries_remain_conservative() {
    use unievent_evidence::{Declaration, Spans};
    let record = |stage, cause, frames, bytes, first_offset| LossRecord { stage, cause, frames, packets: 0,
        words: 0, bytes, events: Count::at_least(Unit::Events, 0), first_offset };
    let mut l = LossLedger::new();
    let host = Spans { poll: Some(Scoped { scope: unievent_capture::HOST, start: 1000, end: 1240 }), ..Spans::default() };
    let startup = l.witness(record(Stage::Capture, Cause::DeclaredStartupGap, 1, 0, None), host);
    assert!(!l.is_declared(), "undeclared startup remains uncertain");
    assert!(l.declare(startup, Declaration::StartupBoundary));
    let stopping_record = LossRecord { events: Count::exact(Unit::Events, 0),
        ..record(Stage::Capture, Cause::VerifiedEmptyTail, 0, 8, None) };
    let stopping = l.witness(stopping_record, Spans::default());
    assert!(!l.declare(stopping, Declaration::StoppingBytes { max_bytes: 7 }), "withheld bytes exceed declaration");
    assert!(l.declare(stopping, Declaration::StoppingBytes { max_bytes: 8 }));
    let eof = l.witness(record(Stage::Io, Cause::Unknown, 0, 0, Some(120)), Spans::default());
    assert!(!l.declare(eof, Declaration::RawEof { payload_bytes: 119 }));
    assert!(l.declare(eof, Declaration::RawEof { payload_bytes: 120 }));
    assert!(l.is_declared(), "all three explicit bounded declarations are accepted");
    assert!(!l.is_clean(), "declared uncertainties are still losses under the strict predicate");
    let branch = l.branch(BranchId(1));
    let joined = LossLedger::union(&[&l, &branch]).unwrap();
    assert!(joined.is_declared());
    assert_eq!(joined.declaration_records(), l.declaration_records(), "branch declarations deduplicate by incident identity");
    let restored = LossLedger::restore_with_declarations(l.acquisition(), l.branch_id(), l.next_number(),
        l.incidents().to_vec(), l.anomaly_records().to_vec(), l.partition_records().to_vec(), l.declaration_records().to_vec()).unwrap();
    assert_eq!(restored, l, "declarations survive full persistence");
    let legacy = LossLedger::restore(l.acquisition(), l.branch_id(), l.next_number(), l.incidents().to_vec(), l.anomaly_records().to_vec(), l.partition_records().to_vec()).unwrap();
    assert!(!LossLedger::union(&[&l, &legacy]).unwrap().is_declared(), "union cannot invent a missing declaration");
    assert_eq!(l.witness(stopping_record, Spans::default()), stopping, "later bytes extend the same verified stopping incident");
    assert!(!l.is_declared(), "later aggregate growth rechecks the byte ceiling");
    assert!(LossLedger::restore_with_declarations(l.acquisition(), l.branch_id(), l.next_number(), l.incidents().to_vec(),
        l.anomaly_records().to_vec(), l.partition_records().to_vec(), l.declaration_records().to_vec()).is_ok(), "invalidated declarations do not break persistence");
    let mut anomaly = restored.clone(); anomaly.anomaly(Stage::Capture, "sequence_reset", 1);
    assert!(!anomaly.is_declared(), "an anomaly is never forgiven by declarations");
    let mut unknown = LossLedger::new();
    let bad = unknown.witness(record(Stage::Io, Cause::Unknown, 0, 0, None), Spans::default());
    assert!(!unknown.declare(bad, Declaration::RawEof { payload_bytes: 120 }), "an arbitrary unknown is not RAW EOF");
    assert!(!unknown.is_declared());
    for (cause, spans) in [
        (Cause::CoverageGap, host),
        (Cause::DeclaredStartupGap, Spans::default()),
        (Cause::DeclaredStartupGap, Spans { poll: Some(Scoped { scope: unievent_capture::HOST, start: 1240, end: 1000 }), ..Spans::default() }),
        (Cause::DeclaredStartupGap, Spans { poll: Some(Scoped { scope: PollerId(1), start: 1000, end: 1240 }), ..Spans::default() }),
        (Cause::DeclaredStartupGap, Spans { poll: Some(Scoped { scope: unievent_capture::HOST, start: 0, end: u64::MAX }), ..Spans::default() }),
    ] {
        let mut bad = LossLedger::new();
        let id = bad.witness(record(Stage::Capture, cause, 1, 0, None), spans);
        assert!(!bad.declare(id, Declaration::StartupBoundary), "generic or unbounded startup witness is not a declaration: {cause:?} {spans:?}");
        assert!(!bad.is_declared());
    }
}

#[test]
fn today_i3_legacy_stopping_bytes_require_empty_proof() {
    use unievent_evidence::{Declaration, Spans};
    let mut ledger = LossLedger::new();
    let id = ledger.witness(LossRecord { stage: Stage::Decode, cause: Cause::MarkerUnresolved,
        frames: 0, packets: 0, words: 0, bytes: 8,
        events: Count::at_least(Unit::Events, 0), first_offset: None }, Spans::default());
    let declaration = Declaration::StoppingBytes { max_bytes: 8 };
    let restored = LossLedger::restore_with_declarations(ledger.acquisition(), ledger.branch_id(), ledger.next_number(),
        ledger.incidents().to_vec(), ledger.anomaly_records().to_vec(), ledger.partition_records().to_vec(), vec![(id, declaration.clone())]);
    assert_eq!((ledger.declare(id, declaration), restored.err()), (false, Some("invalid or duplicate incident declaration")), "unproven legacy stopping bytes were declared or restored clean");
    assert!(ledger.declaration_records().is_empty(), "refused declaration was retained");
    assert!(!ledger.is_declared(), "unknown-event stopping bytes remain an uncertainty");
    let undeclared = LossLedger::restore(ledger.acquisition(), ledger.branch_id(), ledger.next_number(),
        ledger.incidents().to_vec(), ledger.anomaly_records().to_vec(), ledger.partition_records().to_vec()).unwrap();
    assert!(!undeclared.is_declared(), "restoration without a declaration invented empty-tail proof");
}

#[test]
fn today_i3_raw_eof_declared_only_after_full_read() {
    use unievent_raw::RawReader;
    use unievent_evt::TimeBase;
    let mut raw = b"% format EVT21;height=32;width=32\n% end\n".to_vec();
    raw.extend(le(&[th(64), cd(1, 0, 1, 65, 1)]));
    let mut r = RawReader::new(&raw[..], TimeBase::FirstTimeHigh).unwrap().with_chunk_size(8);
    assert!(r.ledger().declaration_records().is_empty(), "partial reader has no EOF declaration");
    let (_, ledger) = r.read_all().unwrap();
    assert!(!ledger.is_clean());
    assert!(ledger.is_declared(), "fully read RAW declares only its physical EOF");
    assert!(!ledger.is_clean_except_declared() && ledger.state() == unievent_evidence::LedgerState::Unproven, "FAULT_7_A_DECLARED_RAW_EOF_IS_UNPROVEN: {}", ledger.to_json());
    raw.push(1);
    let mut cut = RawReader::new(&raw[..], TimeBase::FirstTimeHigh).unwrap();
    assert!(!cut.read_all().unwrap().1.is_declared(), "subword truncation remains unclean");
}


#[test]
fn today_i3_raw_file_identity_stable_without_merging_sources() {
    use unievent_raw::RawReader;
    let path = std::env::temp_dir().join(format!("event-vision-sdk-api-id-{}.raw", std::process::id()));
    let other = path.with_extension("other.raw");
    let bytes = b"% format EVT21;height=32;width=32\n% end\n";
    std::fs::write(&path, bytes).unwrap(); std::fs::write(&other, bytes).unwrap();
    let a = RawReader::open(&path).unwrap().read_all().unwrap().1;
    let b = RawReader::open(&path).unwrap().read_all().unwrap().1;
    let c = RawReader::open(&other).unwrap().read_all().unwrap().1;
    std::fs::remove_file(&path).unwrap(); std::fs::remove_file(other).unwrap();
    assert_eq!(a.acquisition(), b.acquisition(), "unchanged file source identity is stable");
    assert_eq!(a.incidents(), b.incidents(), "repeated reads keep their record ids");
    assert_eq!(a.to_json(), b.to_json(), "repeated file summary is stable");
    assert_ne!(a.acquisition(), c.acquisition(), "equal content in independent files is not an acquisition identity");
}

#[test]
fn today_i3_raw_startup_apart_from_eof_and_ids_readable() {
    use unievent_raw::RawReader;
    use unievent_evt::TimeBase;
    let mut raw = b"% format EVT21;height=32;width=32\n% end\n".to_vec();
    raw.extend(le(&[cd(1, 0, 1, 1, 1), th(64), cd(2, 0, 1, 65, 1)]));
    let ledger = RawReader::new(&raw[..], TimeBase::FirstTimeHigh).unwrap().read_all().unwrap().1;
    assert_eq!(ledger.records().iter().map(|r| r.cause).collect::<Vec<_>>(), vec![Cause::Unknown], "the EOF is the only loss record");
    assert_eq!(ledger.notes(), [unievent_evidence::Note::BeforeFirstTimeBase { words: 1, events: Count::exact(Unit::Events, 1) }],
        "startup words are a note apart from the EOF, with their exact count");
    assert!(ledger.overlaps().is_empty(), "startup words and EOF are separate source populations");
    let id = unievent_evidence::IncidentId { acq: AcquisitionId::durable(7).unwrap(), branch: BranchId(2), n: 3 };
    assert_eq!(id.to_string(), "source:0000000000000007/branch:2/incident:3", "readable incident ids");
    assert_eq!(format!("{id:?}"), id.to_string(), "debug records use readable ids too");
    assert!(format!("{:?}", AcquisitionId::mint()).starts_with("process:"));
}

fn cw_packet<'a>(record: unievent_contract::Record<'a>) -> unievent_contract::Packet<'a> {
    use unievent_contract::{Coverage, Entries, Extensions, Packet};
    use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, StreamId};
    Packet { stream: StreamId(1), boot: BootId(1), contract: 1, seq: 1, clock_epoch: ClockEpochId(1), tick_hz: 1_000_000, ticks: None, config: ConfigRef::Transition(ConfigEpochId(0)), coverage: Coverage::Packet, evidence: Entries::from(&[][..]), extensions: Extensions::NONE, record }
}

fn cw_wire(p: &unievent_contract::Packet) -> Vec<u8> {
    let mut b = vec![0; p.wire_len().unwrap()];
    p.encode(&mut b).unwrap();
    b
}

fn cw_reseal(b: &mut [u8]) {
    let n = b.len() - 4;
    let crc = unievent_contract::Packet::sealing_crc(&b[..n]).unwrap();
    b[n..].copy_from_slice(&crc.to_le_bytes());
}

#[test]
fn today_i3_wire_payload_crc_required() {
    use unievent_contract::{Coverage, Packet, Record};
    let payload = [7u8; 4];
    let p = cw_packet(Record::RawPacket(&payload));
    let header = Packet { coverage: Coverage::Header, ..p };
    assert!(header.encode(&mut [0; 256]).is_err(), "new RawPacket encoder must cover payload");
    assert!(header.encode_unsealed(&mut [0; 256]).is_err(), "new unsealed encoder requires payload coverage");
    let events = [unievent_core::EventCD { x: 1, y: 2, p: 1, t: 3 }];
    let decoded = Packet { coverage: Coverage::Header, ..cw_packet(Record::Decoded(events[..].into())) };
    assert!(decoded.encode(&mut [0; 256]).is_err(), "new Decoded encoder must cover payload");
    for p in [p, cw_packet(Record::Decoded(events[..].into()))] {
        let mut b = cw_wire(&p);
        assert!(Packet::decode(&b).is_ok(), "uncorrupted current packet decodes");
        b[80] ^= 1;
        assert!(Packet::decode(&b).is_err(), "payload corruption must be detected");
    }
}

#[test]
fn today_i3_wire_registry_rejects_unregistered_cause() {
    use unievent_contract::{Evidence, Packet, Record};
    let evidence = [Evidence { counter: 1, cause: unievent_contract::cause::RECEIVER_DISCARD, unit: unievent_core::Unit::Bytes, value: Some(1), saturated: false, wrapped: false }];
    let p = Packet { evidence: evidence[..].into(), ..cw_packet(Record::RawPacket(&[1])) };
    let mut b = cw_wire(&p);
    b[90..92].copy_from_slice(&100u16.to_le_bytes());
    cw_reseal(&mut b);
    assert!(Packet::decode(&b).is_err(), "unregistered shared cause must be refused before admission");
    let evidence = [Evidence { cause: 100, ..evidence[0] }];
    assert!(Packet { evidence: evidence[..].into(), ..p }.validate().is_err(), "unregistered in-memory cause is refused");
    use unievent_backend::Backend;
    let mut declaration = unievent_backend_synthetic::Synthetic::new(Default::default()).unwrap().contract();
    let counters = [unievent_contract::Counter { id: 1, cause: 100, name: "unregistered", unit: unievent_core::Unit::Bytes, bits: 64, saturates: false }];
    declaration.observation.counters = &counters;
    assert!(unievent_backend::harness::declaration(&declaration).is_err(), "unregistered declaration cause is refused");
}

#[test]
fn today_i3_wire_minor_crc_compatibility() {
    use unievent_contract::{Coverage, Packet, Record};
    let mut b = cw_wire(&cw_packet(Record::RawPacket(&[1, 2, 3])));
    assert_eq!(b[15], 1);
    b[15] = 0;
    b[12] &= !4;
    cw_reseal(&mut b);
    let legacy = Packet::decode(&b).unwrap();
    assert_eq!(legacy.coverage, Coverage::Header);
    assert!(legacy.validate().is_ok(), "legacy records remain admissible");
    b[80] ^= 1;
    assert!(Packet::decode(&b).is_ok(), "legacy header-only rule is preserved");
    b[15] = 1;
    cw_reseal(&mut b);
    assert!(Packet::decode(&b).is_err(), "current minor refuses header-only coverage even with valid legacy CRC");
}


#[test]
fn today_i3_all_file_reader_identities_stable() {
    use std::io::Cursor;
    use accounting_util::{aedat4, body, cd as h5cd, dat, ev, hdf5, info, Pkt};
    use unievent_aedat::Aedat4Reader;
    use unievent_hdf5::Hdf5Reader;
    use unievent_raw::{dat::DatReader, RawReader};
    let mut raw = b"% format EVT21;height=32;width=32\n% end\n".to_vec(); raw.extend(le(&[th(64), cd(1, 0, 1, 65, 1)]));
    let mut dat_file = dat(&[(1, 2, 3, 1)]); dat_file.push(0xA5);
    let aedat_file = aedat4(&info(&[(0, "events", "EVTS")]), &[Pkt { stream: 0,
        body: body(b"EVTS", &[ev(1, 2, 3, 1), ev(2, -1, 3, 1)]), elements: 2, ts_start: 1 }], false);
    let hdf_file = hdf5(2, 1, &[(1, vec![h5cd(1, 2, 3, 1)]), (2, vec![h5cd(2, 2, 3, 1)])]);
    let files = [("raw", raw), ("dat", dat_file), ("aedat4", aedat_file), ("hdf5", hdf_file)];
    let read = |kind: &str, path: &std::path::Path| -> LossLedger { match kind {
        "raw" => RawReader::open(path).unwrap().read_all().unwrap().1,
        "dat" => DatReader::open(path).unwrap().read_all().unwrap().1,
        "aedat4" => { let mut r = Aedat4Reader::open(path).unwrap(); r.decode_all(None, &mut unievent_core::CountSink::default()).unwrap(); r.ledger() },
        "hdf5" => { let mut r = Hdf5Reader::open(path).unwrap(); r.decode_all(&mut unievent_core::CountSink::default()).unwrap(); r.ledger() },
        _ => unreachable!(),
    }};
    let mut failures = Vec::new();
    for (kind, bytes) in files {
        let path = std::env::temp_dir().join(format!("event-vision-sdk-api-all-{}-{kind}", std::process::id()));
        let other = path.with_extension("copy");
        std::fs::write(&path, &bytes).unwrap(); std::fs::write(&other, &bytes).unwrap();
        let (a, b, c) = (read(kind, &path), read(kind, &path), read(kind, &other));
        if a.acquisition() != b.acquisition() || a.incidents() != b.incidents() || a.to_json() != b.to_json() {
            failures.push(format!("{kind}: unchanged file differs: {:?} vs {:?}; {} vs {}", a.acquisition(), b.acquisition(), a.to_json(), b.to_json()));
        }
        if a.acquisition() == c.acquisition() { failures.push(format!("{kind}: equal-content independent files merged")); }
        let (minted_a, minted_b) = match kind {
            "raw" => (RawReader::new(Cursor::new(&bytes), unievent_evt::TimeBase::FirstTimeHigh).unwrap().ledger().acquisition(), RawReader::new(Cursor::new(&bytes), unievent_evt::TimeBase::FirstTimeHigh).unwrap().ledger().acquisition()),
            "dat" => (DatReader::new(Cursor::new(&bytes)).unwrap().ledger().acquisition(), DatReader::new(Cursor::new(&bytes)).unwrap().ledger().acquisition()),
            "aedat4" => (Aedat4Reader::new(Cursor::new(&bytes)).unwrap().ledger().acquisition(), Aedat4Reader::new(Cursor::new(&bytes)).unwrap().ledger().acquisition()),
            "hdf5" => (Hdf5Reader::new(Cursor::new(&bytes)).unwrap().ledger().acquisition(), Hdf5Reader::new(Cursor::new(&bytes)).unwrap().ledger().acquisition()),
            _ => unreachable!(),
        };
        assert_ne!(minted_a, minted_b, "generic {kind} streams retain independent process-local identity");
        let named = AcquisitionId::durable(17).unwrap();
        let overridden = match kind {
            "raw" => RawReader::open(&path).unwrap().with_acquisition(named).unwrap().ledger().acquisition(),
            "dat" => DatReader::open(&path).unwrap().with_acquisition(named).unwrap().ledger().acquisition(),
            "aedat4" => Aedat4Reader::open(&path).unwrap().with_acquisition(named).unwrap().ledger().acquisition(),
            "hdf5" => Hdf5Reader::open(&path).unwrap().with_acquisition(named).unwrap().ledger().acquisition(),
            _ => unreachable!(),
        };
        assert_eq!(overridden, named, "explicit {kind} durable acquisition remains authoritative");
        std::fs::remove_file(path).unwrap(); std::fs::remove_file(other).unwrap();
    }
    assert!(failures.is_empty(), "every file format preserves acquisition and summary identities: {failures:?}");
}
