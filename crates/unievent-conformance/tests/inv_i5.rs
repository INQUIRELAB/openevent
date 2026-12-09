//! I5, ordered transitions, as CONTRACT.md defines them.
//!
//! Outcome. A label never claims more than was observed in effect (read back, or a declared effect probe); a write
//! returning proves nothing. `Committed`: every written register seen at its new value. `PartiallyApplied`: some seen
//! new and some at the previous value, or any at a value neither asked nor previous. `Failed`: the change is not in
//! effect, each written register seen at its previous value or its refusal or rollback recorded (nothing written is a
//! refusal). `EffectiveUnknown`: some not seen and no partial application seen; a write not read back, with no refusal
//! or rollback recorded, can carry no other label.
//!
//! Transactions are four separate things. The start: a transaction starts at its first reference, `Transition(t)` on
//! data acquired during the attempt, or at its conclusion when no data came between; the next starts only after the
//! current one concluded. The transition interval: that data precedes the conclusion and carries `Transition(t)`. The
//! conclusion: one Config record, whose header names `t` and the state `t` leaves, confirmed after `Committed`, or after
//! `Failed` read back exactly or with nothing written over a confirmed state, otherwise unconfirmed; a confirming
//! transaction, `Failed` included, opens the epoch of its own number. The effective configuration: the values in
//! effect, those the record observed, or for a `Failed` that wrote nothing the values before it. A boot starts at
//! `Transition(0)`, nothing confirmed.
//!
//! Every packet carries one sequence number, a control record's being its barrier. A consumer takes items in contiguous
//! sequence, each delivered or accounted lost. A lost number may hide a start or a conclusion: a transaction referenced
//! as under way after a gap may have concluded unconfirmed in it, and the state before a transaction is not known when
//! a gap could hold an earlier conclusion. Each lost number hides at most one record, as admission counts them
//! (CONTRACT.md, Admission); the items here hold no Clock records, so every lost number may hide a conclusion.
//!
//! The outcome label is model only: no library code labels genx320 transactions before phase B5. The
//! ordering model is checked against contract admission and, through `unievent-session`, against what a lane
//! receives and the configuration values it attributes (phase B4).

use unievent_contract::ConfigOutcome::{self, Committed, EffectiveUnknown, Failed, PartiallyApplied};
use unievent_contract::{
    Acquisition, Admission, Apply, BackendContract, Boundary, ClockContract, Coverage, Extensions, Facility, Identity,
    Integrity, Observation, Packet, Preservation, Record, Resources, Verdict,
};
use unievent_core::ConfigRef::{self, Confirmed, Transition};
use unievent_core::{BootId, Certainty, ClockEpochId, ConfigEpochId, StreamId};

/// A written register after the transaction, as observed.
#[derive(Clone, Copy, PartialEq)]
enum Seen {
    New,
    Old,
    Other,
    /// Not read back, with its refusal or a rollback of it recorded: not in effect, restoration unverified.
    Reverted,
    Unseen,
}
use Seen::*;

/// The model, outcome: whether the label `o` claims no more than `seen`, the written registers as observed.
fn labelled(seen: &[Seen], o: ConfigOutcome) -> bool {
    let has = |s| seen.contains(&s);
    let partial = has(Other) || (has(New) && has(Old));
    match o {
        Committed => !seen.is_empty() && seen.iter().all(|s| *s == New),
        PartiallyApplied => partial,
        Failed => seen.iter().all(|s| matches!(s, Old | Reverted)),
        EffectiveUnknown => (has(Unseen) || has(Reverted)) && !partial,
    }
}

#[derive(Clone, Copy)]
enum Item {
    /// A data packet acquired under `cfg`.
    Data { seq: u64, cfg: ConfigRef },
    /// A sequence number accounted as lost.
    Lost { seq: u64 },
    /// A conclusion. Its header `cfg` names the transaction and the state it leaves; `exact`: the effective values
    /// were read back (`Certainty::Exact`); `wrote`: anything was written (`attempted` not empty); `effective`: the
    /// values observed in effect (opaque), `None` when unknown.
    Config { seq: u64, cfg: ConfigRef, outcome: ConfigOutcome, exact: bool, wrote: bool, effective: Option<u32> },
}
use Item::{Config, Data, Lost};

/// How far the latest transaction is known to have got.
#[derive(Clone, Copy, PartialEq)]
enum Tx {
    Open,
    /// Under way, or concluded unconfirmed in a gap: its references read the same either way.
    OpenOrFaulted,
    Concluded,
}

/// The model, ordering, over the items a consumer receives from the start of a boot. Returns the values in effect
/// each data item was acquired under (`None`: unconfirmed, or not known), or `None` when an item breaks a rule.
fn ordered(items: &[Item]) -> Option<Vec<Option<u32>>> {
    // `t`: the latest transaction and how far it got. `confirmed`, `values`: the state `t` left once concluded,
    // otherwise the state before it; `confirmed` is `None` when a gap may have hidden that state. `lost`: numbers
    // lost since the last item received.
    let (mut next, mut t, mut tx, mut confirmed, mut values, mut lost) = (1, 0, Tx::Concluded, Some(false), None, 0u64);
    let mut acquired = Vec::new();
    for it in items {
        let (Data { seq, .. } | Lost { seq } | Config { seq, .. }) = *it;
        if seq != next {
            return None;
        }
        next += 1;
        let (x, conf) = match *it {
            Data { cfg, .. } | Config { cfg, .. } => match cfg {
                Confirmed(e) => (e.0, true),
                Transition(e) => (e.0, false),
            },
            Lost { .. } => {
                lost += 1;
                continue;
            }
        };
        // The lost numbers before this item, each holding at most one conclusion.
        let mut spare = std::mem::take(&mut lost);
        if x < t {
            return None;
        }
        if x > t {
            // `x` starts once `t` and each transaction skipped concluded: in the gap, unless `t` may have already.
            spare = spare.checked_sub((tx == Tx::Open) as u64 + (x - t - 1))?;
            // The state before `x` is the one `t` left, unless the gap may hold a conclusion after that.
            (confirmed, values) = match tx {
                Tx::Concluded if x == t + 1 => (confirmed, values),
                // `t` concluded unconfirmed in an earlier gap, since no number is left here to hold its conclusion.
                Tx::OpenOrFaulted if x == t + 1 && spare == 0 => (Some(false), None),
                _ => (None, None),
            };
            (t, tx) = (x, Tx::Open);
        }
        match *it {
            Data { .. } => {
                match tx {
                    Tx::Concluded if Some(conf) != confirmed => return None,
                    Tx::Concluded => {}
                    // A confirmed reference while `t` may be under way: only its conclusion, in a lost number.
                    _ if conf => {
                        if spare == 0 {
                            return None;
                        }
                        (tx, confirmed, values) = (Tx::Concluded, Some(true), None);
                    }
                    // A number left over may hold `t`'s unconfirmed conclusion, which leaves the reference unchanged.
                    _ if spare > 0 => tx = Tx::OpenOrFaulted,
                    _ => {}
                }
                acquired.push(if tx == Tx::Concluded { values } else { None });
            }
            Config { outcome, exact, wrote, effective, .. } => {
                // Concludes the transaction under way, or the next one at once; never one already concluded.
                if tx == Tx::Concluded {
                    return None;
                }
                let leaves = match outcome {
                    Committed => Some(true),
                    Failed if exact => Some(true),
                    Failed if !wrote => confirmed,
                    _ => Some(false),
                };
                if leaves.is_some_and(|l| l != conf) {
                    return None;
                }
                values = if !conf {
                    None
                } else if outcome == Failed && !exact {
                    values
                } else {
                    effective
                };
                (tx, confirmed) = (Tx::Concluded, Some(conf));
            }
            Lost { .. } => unreachable!(),
        }
    }
    Some(acquired)
}

fn c(t: u64) -> ConfigRef {
    Confirmed(ConfigEpochId(t))
}

fn tr(t: u64) -> ConfigRef {
    Transition(ConfigEpochId(t))
}

fn data(seq: u64, cfg: ConfigRef) -> Item {
    Data { seq, cfg }
}

fn tx(seq: u64, cfg: ConfigRef, outcome: ConfigOutcome, exact: bool, wrote: bool, effective: Option<u32>) -> Item {
    Config { seq, cfg, outcome, exact, wrote, effective }
}

/// Transaction 1 confirms the values 10 and data follow under it; `rest` continues from sequence 3. Returns what
/// `ordered` attributes to the data of `rest`.
fn after_boot(rest: &[Item]) -> Option<Vec<Option<u32>>> {
    let boot = [tx(1, c(1), Committed, true, true, Some(10)), data(2, c(1))];
    ordered(&[&boot[..], rest].concat()).map(|v| v[1..].to_vec())
}

// ---- planted defects ----

#[test]
fn plant_i5_half_written_sequence_committed() {
    assert!(!labelled(&[New, Old], Committed));
    assert!(!labelled(&[New, Old, Unseen], EffectiveUnknown));
    assert!(labelled(&[New, Old, Unseen], PartiallyApplied) && labelled(&[New, New], Committed));
}

#[test]
fn plant_i5_unread_write_committed() {
    assert!(!labelled(&[New, Unseen], Committed));
    assert!(labelled(&[New, Unseen], EffectiveUnknown));
}

#[test]
fn plant_i5_mismatch_reads_failed() {
    // A readback matching neither value is a change not as asked, never a refusal.
    assert!(!labelled(&[Other], Failed));
    assert!(labelled(&[Other], PartiallyApplied) && labelled(&[Old, Reverted], Failed));
}

#[test]
fn plant_i5_unevidenced_failure() {
    // A write never read back, with no refusal or rollback recorded, is effect unknown, never a failure.
    assert!(!labelled(&[Unseen], Failed));
    assert!(labelled(&[Unseen], EffectiveUnknown) && labelled(&[Reverted], Failed));
}

#[test]
fn plant_i5_nothing_written_committed() {
    assert!(!labelled(&[], Committed));
    assert!(labelled(&[], Failed));
}

#[test]
fn plant_i5_barrier_out_of_order() {
    let c1 = |seq| tx(seq, c(1), Committed, true, true, Some(10));
    // Control ahead of data before its barrier (none delivered at all, or some), and data past it ahead of control.
    assert!(ordered(&[c1(3)]).is_none());
    assert!(ordered(&[data(1, tr(0)), c1(3), data(2, c(1))]).is_none());
    assert!(ordered(&[data(1, tr(0)), data(3, tr(0)), c1(2)]).is_none());
    assert_eq!(ordered(&[data(1, tr(0)), Lost { seq: 2 }, c1(3), data(4, c(1))]), Some(vec![None, Some(10)]));
}

#[test]
fn plant_i5_transition_interval() {
    // Data acquired during transaction 2's attempt carry Transition(2) and precede its conclusion, which it has once.
    let run = |during, after| after_boot(&[data(3, during), tx(4, c(2), Committed, true, true, Some(20)), data(5, after)]);
    assert_eq!(run(tr(2), c(2)), Some(vec![None, Some(20)]));
    assert!(run(tr(2), tr(2)).is_none());
    assert!(after_boot(&[tx(3, c(1), Committed, true, true, Some(10))]).is_none());
}

#[test]
fn plant_i5_lost_conclusion() {
    // A confirmed reference to a transaction under way assumes its conclusion, which only a lost number can hold; its
    // values are then not known.
    assert!(after_boot(&[data(3, tr(2)), data(4, c(2))]).is_none());
    assert_eq!(after_boot(&[data(3, tr(2)), Lost { seq: 4 }, data(5, c(2))]), Some(vec![None, None]));
    assert_eq!(after_boot(&[Lost { seq: 3 }, data(4, c(2))]), Some(vec![None]));
}

#[test]
fn plant_i5_verified_rollback() {
    // Transaction 2 rolled back and read back at the values before it: it confirms, opening epoch 2, its own number,
    // with the values of epoch 1.
    let read = |left, after| after_boot(&[data(3, tr(2)), tx(4, left, Failed, true, true, Some(10)), data(5, after)]);
    assert_eq!(read(c(2), c(2)), Some(vec![None, Some(10)]));
}

#[test]
fn plant_i5_unverified_failure_confirms() {
    // A rollback not read back (cli latency.rs discards its result) leaves the device unconfirmed.
    let unread = |left, after| after_boot(&[data(3, tr(2)), tx(4, left, Failed, false, true, None), data(5, after)]);
    assert!(unread(c(2), c(2)).is_none());
    assert_eq!(unread(tr(2), tr(2)), Some(vec![None, None]));
}

#[test]
fn plant_i5_failed_forgets_confirmed_state() {
    // A refusal that wrote nothing over a confirmed state confirms its own epoch with the values before it; over an
    // unconfirmed state it leaves the device unconfirmed.
    let refused = |left| tx(4, left, Failed, false, false, None);
    assert_eq!(after_boot(&[data(3, tr(2)), refused(c(2)), data(5, c(2))]), Some(vec![None, Some(10)]));
    let faulted = |left| ordered(&[tx(1, tr(1), PartiallyApplied, true, true, Some(15)), data(2, tr(1)), data(3, tr(2)), refused(left)]);
    assert!(faulted(c(2)).is_none());
    assert!(faulted(tr(2)).is_some());
}

#[test]
fn plant_i5_unconfirmed_data_labelled_confirmed() {
    let partial = |left, after| after_boot(&[data(3, tr(2)), tx(4, left, PartiallyApplied, true, true, Some(15)), data(5, after)]);
    assert!(partial(c(2), c(2)).is_none());
    assert!(partial(tr(2), c(2)).is_none());
    assert_eq!(partial(tr(2), tr(2)), Some(vec![None, None]));
}

#[test]
fn plant_i5_gap_forgets_known_state() {
    // Transaction 1 left the device faulted; a gap before 2's conclusion holds no conclusion, so a refusal that wrote
    // nothing cannot confirm. Past a transaction the gap may have concluded, the state before is not known.
    let refused = |rest: &[Item]| ordered(&[&[tx(1, tr(1), PartiallyApplied, true, true, Some(15)), Lost { seq: 2 }][..], rest].concat());
    assert!(refused(&[tx(3, c(2), Failed, false, false, None)]).is_none());
    assert!(refused(&[tx(3, tr(2), Failed, false, false, None)]).is_some());
    assert!(refused(&[tx(3, c(3), Failed, false, false, None)]).is_some());
}

#[test]
fn plant_i5_gap_hides_unconfirmed_conclusion() {
    // Sequence 4 may hold transaction 2's unconfirmed conclusion: 2 is under way or faulted, and either reading goes on.
    let run = |rest: &[Item]| after_boot(&[&[data(3, tr(2)), Lost { seq: 4 }, data(5, tr(2))][..], rest].concat());
    assert!(run(&[data(6, tr(3))]).is_some());
    assert!(run(&[tx(6, c(2), Committed, true, true, Some(20))]).is_some());
    // Neither reading confirms 2 without a conclusion the stream could hold, or lets a refusal confirm what 2 left.
    assert!(run(&[data(6, c(2))]).is_none());
    assert!(run(&[tx(6, c(3), Failed, false, false, None)]).is_none());
}

#[test]
fn plant_i5_one_lost_number_two_conclusions() {
    // Sequence 4 holds transaction 2's conclusion or 3's, never both: 3 is surely under way at 5, so 4 cannot start.
    // With a second number lost, 3 may have concluded unconfirmed and 4 may start.
    let run = |rest: &[Item]| after_boot(&[&[data(3, tr(2)), Lost { seq: 4 }][..], rest].concat());
    assert!(run(&[data(5, tr(3)), data(6, tr(4))]).is_none());
    assert!(run(&[Lost { seq: 5 }, data(6, tr(3)), data(7, tr(4))]).is_some());
}

// ---- today's code ----

/// One source declaring no clock bound: its packets stay in clock epoch 0, so only transaction rules refuse one.
static DECL: BackendContract<'static> = BackendContract {
    identity: Identity { stream: StreamId(5), boot: BootId(1), sensor: "IMX636", serial: None, versions: &[] },
    acquisition: Acquisition { boundary: Boundary::SensorWords, format: "EVT21", preservation: Preservation::ByteExact, aux: &[] },
    observation: Observation { counters: &[], blind_spots: &[] },
    clock: ClockContract { tick_hz: 1_000_000, epochs: &["reset"], lateness: None, host_stamps: None },
    configuration: &[Facility { name: "bias", confirm: Certainty::Exact, apply: Apply::Interval }],
    resources: Resources { max_rate: None, scratch: &[], bus: "USB", memory: "", max_packet: 4096 },
    integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
};

/// The packet a source sends for `it`: raw words, or a Config record; none for a lost number.
fn packet(it: Item) -> Option<Packet<'static>> {
    let (seq, config, record) = match it {
        Lost { .. } => return None,
        Data { seq, cfg } => (seq, cfg, Record::RawPacket(b"words")),
        Config { seq, cfg, outcome, exact, wrote, effective } => {
            let confidence = match outcome {
                _ if exact => Certainty::Exact,
                EffectiveUnknown => Certainty::Unknown,
                _ => Certainty::Bounded,
            };
            let attempted: &'static [u8] = if wrote { b"bias=2" } else { b"" };
            let effective: &'static [u8] = if effective.is_some() { b"bias=1" } else { b"" };
            let c = unievent_contract::Config { requested: b"bias=2", validated: attempted, attempted, effective, outcome, confidence };
            (seq, cfg, Record::Config(c))
        }
    };
    Some(Packet {
        stream: StreamId(5),
        boot: BootId(1),
        contract: DECL.digest(),
        seq,
        clock_epoch: ClockEpochId(0),
        tick_hz: 0,
        ticks: None,
        config,
        coverage: Coverage::Packet,
        evidence: (&[][..]).into(),
        extensions: Extensions::NONE,
        record,
    })
}

#[test]
fn today_i5_admission_agrees_with_model() {
    // Admission and the model accept and refuse the same packets up to the first refusal, after which admission
    // counts the refused number as lost and the model stops.
    let boot = [tx(1, c(1), Committed, true, true, Some(10)), data(2, c(1))];
    let traces = [
        // One lost number cannot hold two conclusions.
        [&boot[..], &[data(3, tr(2)), Lost { seq: 4 }, data(5, tr(3)), data(6, tr(4))]].concat(),
        // Case A: a gap after a known unconfirmed state holds no conclusion, so a refusal cannot confirm.
        vec![tx(1, tr(1), PartiallyApplied, true, true, Some(15)), Lost { seq: 2 }, tx(3, c(2), Failed, false, false, None)],
        // Case B: the gap may hold 2's unconfirmed conclusion, so 3 may start.
        [&boot[..], &[data(3, tr(2)), Lost { seq: 4 }, data(5, tr(2)), data(6, tr(3))]].concat(),
    ];
    for items in &traces {
        let mut a = Admission::new(&DECL);
        for (i, it) in items.iter().enumerate() {
            let Some(p) = packet(*it) else { continue };
            p.encode(&mut [0u8; 256]).unwrap_or_else(|e| panic!("item {i} is not a valid packet ({e:?}): {p:?}"));
            let admitted = matches!(a.admit(&p), Verdict::Admitted { .. });
            assert_eq!(admitted, ordered(&items[..=i]).is_some(), "item {i}: {p:?}");
            if !admitted {
                break;
            }
        }
    }
}

// ---- I5, watermarks (phase B2) ----
//
// A watermark advances only from backend progress under the declared lateness bound. Within a clock epoch: a source
// with no bound sends none; each watermark carries the bound and never moves back; each is at most the highest tick
// the backend has published in the epoch less the bound, the backend's own evidence of progress (never a host clock);
// and every data item lies at most the bound below the highest tick published before it, which makes the watermark
// a promise. A new epoch starts with no progress and no watermark.

/// One published item, in order: data with the ticks it covers (events and triggers by their own ticks, RawPacket
/// and Aux by their span), or a watermark.
#[derive(Clone, Copy, Debug)]
enum Progressed {
    Data { epoch: u64, lo: u64, hi: u64 },
    Mark { epoch: u64, tick: u64, lateness: u64 },
}

/// The model: whether every watermark of `items` advances only from the progress published before it, on `bound`.
fn watermarks_supported(bound: Option<u64>, items: &[Progressed]) -> bool {
    let (mut epoch, mut top, mut mark) = (0, None::<u64>, 0);
    for it in items {
        let (Progressed::Data { epoch: e, .. } | Progressed::Mark { epoch: e, .. }) = *it;
        if e != epoch {
            (epoch, top, mark) = (e, None, 0);
        }
        match *it {
            Progressed::Data { lo, hi, .. } => {
                if bound.is_some_and(|l| top.is_some_and(|t| lo < t.saturating_sub(l))) {
                    return false;
                }
                top = Some(top.map_or(hi, |t| t.max(hi)));
            }
            Progressed::Mark { tick, lateness, .. } => {
                let Some(l) = bound.filter(|&l| l == lateness) else { return false };
                if tick < mark || tick > top.map_or(0, |t| t.saturating_sub(l)) {
                    return false;
                }
                mark = tick;
            }
        }
    }
    true
}

fn wm_data(epoch: u64, lo: u64, hi: u64) -> Progressed {
    Progressed::Data { epoch, lo, hi }
}

fn wm_mark(epoch: u64, tick: u64, lateness: u64) -> Progressed {
    Progressed::Mark { epoch, tick, lateness }
}

#[test]
fn plant_i5_watermark_ahead_of_progress() {
    // A watermark from a host clock or a guess: past what the published ticks support.
    assert!(!watermarks_supported(Some(16), &[wm_data(1, 100, 200), wm_mark(1, 190, 16)]));
    assert!(!watermarks_supported(Some(16), &[wm_mark(1, 5, 16)]));
    assert!(!watermarks_supported(Some(16), &[wm_data(1, 100, 200), wm_mark(1, 185, 16)]));
    assert!(watermarks_supported(Some(16), &[wm_data(1, 100, 200), wm_mark(1, 184, 16)]));
}

#[test]
fn plant_i5_watermark_off_the_bound() {
    assert!(!watermarks_supported(Some(16), &[wm_data(1, 100, 200), wm_mark(1, 100, 8)]));
    assert!(!watermarks_supported(None, &[wm_data(1, 100, 200), wm_mark(1, 100, 16)]));
    assert!(!watermarks_supported(Some(16), &[wm_data(1, 100, 200), wm_mark(1, 100, 15)]));
    assert!(watermarks_supported(Some(16), &[wm_data(1, 100, 200), wm_mark(1, 100, 16)]));
}

#[test]
fn plant_i5_watermark_moves_back() {
    assert!(!watermarks_supported(Some(0), &[wm_data(1, 100, 300), wm_mark(1, 200, 0), wm_mark(1, 150, 0)]));
    assert!(watermarks_supported(Some(0), &[wm_data(1, 100, 300), wm_mark(1, 200, 0), wm_mark(1, 200, 0)]));
}

#[test]
fn plant_i5_data_beyond_the_bound() {
    // Data published later than the bound allows: no watermark built on that bound can be kept.
    assert!(!watermarks_supported(Some(16), &[wm_data(1, 0, 300), wm_data(1, 200, 250)]));
    assert!(watermarks_supported(Some(100), &[wm_data(1, 0, 300), wm_data(1, 200, 250)]));
    assert!(!watermarks_supported(Some(16), &[wm_data(1, 0, 300), wm_data(1, 283, 300)]));
}

#[test]
fn plant_i5_epoch_keeps_progress() {
    // A reset restarts ticks: progress and watermark start over in the new epoch.
    assert!(watermarks_supported(Some(16), &[wm_data(1, 0, 1000), wm_mark(1, 984, 16), wm_data(2, 5, 9), wm_mark(2, 0, 16)]));
    assert!(!watermarks_supported(Some(16), &[wm_data(1, 0, 1000), wm_data(2, 5, 9), wm_mark(2, 900, 16)]));
}

/// The items of a published packet the model reads. A RawPacket is read by the ticks the source's truth finds in the
/// words of its extent (`ticks`, by byte offset), never by the span it declares; an Aux by its span.
fn progressed(p: &unievent_contract::Packet, ticks: &[(u64, u64)]) -> Option<Progressed> {
    use unievent_contract::Record as R;
    let epoch = p.clock_epoch.0;
    let span = |t: &mut dyn Iterator<Item = u64>| t.fold(None, |s: Option<(u64, u64)>, x| Some(s.map_or((x, x), |(a, b)| (a.min(x), b.max(x)))));
    let (lo, hi) = match p.record {
        R::Progress(unievent_contract::Progress::Watermark { tick, lateness }) => return Some(wm_mark(epoch, tick, lateness)),
        R::Decoded(e) => span(&mut e.iter().map(|e| e.t as u64))?,
        R::Trigger(e) => span(&mut e.iter().map(|e| e.t))?,
        R::RawPacket(_) => {
            let r = p.source_bytes()?;
            span(&mut ticks.iter().filter(|(at, _)| r.contains(at)).map(|&(_, t)| t))?
        }
        R::Aux { .. } => p.ticks?,
        _ => return None,
    };
    Some(wm_data(epoch, lo, hi))
}

/// Every packet `source` publishes, as the model's items read against `truth`, with its declared bound.
fn published<'d>(source: &mut dyn unievent_backend::Backend<'d>, truth: &dyn unievent_backend::harness::Truth) -> (Option<u64>, Vec<Progressed>) {
    let bound = source.contract().clock.lateness;
    let mut frames = Vec::new();
    while let Ok(unievent_backend::Poll::Packet(p)) = source.poll(std::time::Instant::now()) {
        let mut f = Vec::new();
        if unievent_backend::framed(&mut f, &p).is_ok() {
            frames.push(f);
        }
    }
    let packets: Vec<_> = frames.iter().filter_map(|f| unievent_contract::Packet::decode(f).ok()).collect();
    let ticks = truth.expect(None, &[]).map(|e| e.ticks).unwrap_or_default();
    (bound, packets.iter().filter_map(|p| progressed(p, &ticks)).collect())
}

#[test]
fn today_i5_watermarks_from_backend_progress() {
    use unievent_backend_replay as replay;
    use unievent_backend_synthetic as synthetic;
    use unievent_conformance::words::{le, sensor};
    let recordings = [
        ("replay across a wrap", le(&sensor((1 << 34) - 64 * 40, 120, 4).0)),
        ("replay with time stepping back", le(&[sensor(64 * 1000, 40, 4).0, sensor(64 * 990, 40, 4).0].concat())),
    ];
    let options = replay::Options {
        stream: unievent_core::StreamId(5),
        boot: unievent_core::BootId(50),
        sensor: "GenX320",
        window: 300,
        max_packet: 512,
        mode: replay::Mode::Freewheel,
    };
    let mut runs = Vec::new();
    let opts = synthetic::Options { window: 700, ..synthetic::Options::default() };
    let truth = synthetic::GroundTruth(opts);
    runs.push(("synthetic, shuffled within its bound, with a reset", published(&mut synthetic::Synthetic::new(opts).unwrap(), &truth)));
    for (name, words) in &recordings {
        runs.push((*name, published(&mut replay::Replay::open(words, options).unwrap(), &replay::FileTruth(words))));
    }
    for (name, (bound, items)) in &runs {
        let marks = items.iter().filter(|i| matches!(i, Progressed::Mark { tick, .. } if *tick > 0)).count();
        assert!(watermarks_supported(*bound, items) && marks > 2, "{name}: bound {bound:?}, {marks} watermarks above 0, items {items:?}");
    }
}

// ---- I5, session barriers and batches (phase B4) ----
//
// Every record that is not data (configuration, clock, gap, watermark, End) is a barrier: a lane receives every seq
// from 1 in order, each delivered or accounted lost, so a barrier arrives only after all data before it was delivered
// or accounted for. A lane whose capture stopped answering ends with an uncertain suffix: every seq after its cutoff,
// which is the last seq it received. No delivered batch spans a transition: a batch holds packets of consecutive seqs under one
// configuration reference and one clock epoch, so no control record, loss, transaction start or clock epoch change
// falls inside it.

/// What one lane received, in order.
#[derive(Clone, Copy, Debug)]
enum Got {
    Data(u64),
    Control(u64),
    Lost(u64, u64),
    /// Every seq after this one, accounted as uncertain.
    Suffix(u64),
}

/// The model, barriers.
fn barriers_hold(got: &[Got]) -> bool {
    let mut next = 1;
    for (i, g) in got.iter().enumerate() {
        let (a, b) = match *g {
            Got::Data(s) | Got::Control(s) => (s, s),
            Got::Lost(a, b) => (a, b),
            // A suffix starts just after the last seq received, and nothing follows it.
            Got::Suffix(c) if i + 1 == got.len() => (c + 1, u64::MAX),
            Got::Suffix(_) => return false,
        };
        if a != next || b < a {
            return false;
        }
        next = b.saturating_add(1);
    }
    true
}

/// The model, terminal coverage: the barriers hold, and the lane accounts for every seq up to the source's last,
/// delivered, lost, or inside its uncertain suffix.
fn covered(got: &[Got], last: u64) -> bool {
    let end = |g: &Got| match *g {
        Got::Data(s) | Got::Control(s) => Some(s),
        Got::Lost(_, b) => Some(b),
        Got::Suffix(_) => None,
    };
    barriers_hold(got) && got.last().is_some_and(|g| end(g).map_or(true, |e| e == last))
}

/// The model, batches: each batch as its packets' seq, configuration reference and clock epoch.
fn no_batch_spans(batches: &[Vec<(u64, ConfigRef, u64)>]) -> bool {
    batches.iter().all(|b| b.windows(2).all(|w| w[1].0 == w[0].0 + 1 && w[1].1 == w[0].1 && w[1].2 == w[0].2))
}

#[test]
fn plant_i5_control_overtakes_data() {
    assert!(!barriers_hold(&[Got::Data(1), Got::Control(3), Got::Data(2)]));
    assert!(barriers_hold(&[Got::Data(1), Got::Data(2), Got::Control(3)]));
}

#[test]
fn plant_i5_unaccounted_drop_before_barrier() {
    assert!(!barriers_hold(&[Got::Data(1), Got::Control(3)]));
    assert!(barriers_hold(&[Got::Data(1), Got::Lost(2, 2), Got::Control(3)]));
}

#[test]
fn plant_i5_prefix_certified() {
    assert!(!covered(&[Got::Data(1), Got::Data(2)], 3));
    assert!(covered(&[Got::Data(1), Got::Data(2), Got::Control(3)], 3));
}

#[test]
fn plant_i5_suffix_skips_seqs() {
    assert!(!covered(&[Got::Data(1), Got::Suffix(2)], 9));
    assert!(!covered(&[Got::Data(1), Got::Suffix(1), Got::Data(2)], 9));
    assert!(covered(&[Got::Data(1), Got::Lost(2, 2), Got::Suffix(2)], 9));
}

#[test]
fn plant_i5_batch_spans_transaction_start() {
    assert!(!no_batch_spans(&[vec![(3, c(1), 1), (4, tr(2), 1)]]));
    assert!(no_batch_spans(&[vec![(3, c(1), 1)], vec![(4, tr(2), 1)]]));
}

#[test]
fn plant_i5_batch_spans_clock_epoch() {
    assert!(!no_batch_spans(&[vec![(3, c(1), 1), (4, c(1), 2)]]));
}

#[test]
fn plant_i5_batch_spans_barrier() {
    assert!(!no_batch_spans(&[vec![(3, c(1), 1), (5, c(1), 1)]]));
}

mod session_util;
use session_util::{drain_ready, drain_until, hold_queue_until};
use session_util::{drain, hold_queue, lane, until, AdvancePending, DecodedOnly, Gate, Held, ManualClock, Point, Published, ReleaseOnDrop, LIMIT};
use std::time::{Duration, Instant};
use unievent_backend_synthetic::{Faults, Options, Synthetic};
use unievent_session::seam::{self, At};
use unievent_session::{Batched, Batcher, Builder, Config as Budget, Item as Received, Limits, LostBy, Policy, Reason};

const ALL: Policy = Policy::Required { fail: false };

fn le32(b: &[u8]) -> Option<u32> {
    b.try_into().ok().map(u32::from_le_bytes)
}

#[test]
fn today_i5_transaction_order_through_session() {
    // A rate change requested in window 3 starts at window 4 between two Decoded packets; each outcome as planted.
    for outcome in [None, Some(Failed), Some(PartiallyApplied), Some(EffectiveUnknown)] {
        let o = Options { windows: 9, faults: Faults { config: outcome, ..Faults::default() }, ..Options::default() };
        let mut b = Builder::new(Budget::default()).unwrap();
        let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
        let sub = b.subscribe("all", lane(400, 200, ALL)).unwrap();
        let s = b.start(DecodedOnly::new(o, 3, 80));
        let got = drain(&sub);
        drop(s);
        let (mut items, mut values) = (Vec::new(), Vec::new());
        for it in &got {
            match it {
                Received::Packet(d) => {
                    let item = d.with(|p| match p.record {
                        Record::Config(c) => tx(p.seq, p.config, c.outcome, c.confidence == Certainty::Exact, !c.attempted.is_empty(), le32(c.effective)),
                        _ => data(p.seq, p.config),
                    });
                    if let Data { .. } = item {
                        values.push(d.values.as_deref().and_then(le32));
                    }
                    items.push(item);
                }
                Received::Lost { first, last, .. } | Received::Skipped { first, last, .. } => items.extend((*first..=*last).map(|seq| Lost { seq })),
                Received::Uncertain { .. } | Received::Ended(_) => {}
            }
        }
        let transitions = items.iter().filter(|i| matches!(i, Data { cfg: Transition(ConfigEpochId(2)), .. })).count();
        assert_eq!((ordered(&items), transitions > 0), (Some(values), true), "outcome {outcome:?}, {} items", items.len());
    }
}

#[test]
fn today_i5_barriers_through_session() {
    let mut b = Builder::new(Budget::default()).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let lanes = [
        b.subscribe("lossless", lane(400, 200, ALL)).unwrap(),
        b.subscribe("drop newest", lane(2, 200, Policy::DropNewest)).unwrap(),
        b.subscribe("drop oldest", lane(2, 200, Policy::DropOldest)).unwrap(),
    ];
    // Every lane reads only after capture has finished, so the lossy ones lose. Each must account up to the last seq.
    let last = Published::synthetic(Options::default()).packets.iter().filter(|p| !p.1).map(|p| p.0).max().unwrap_or(0);
    drop(b.start(Synthetic::new(Options::default()).unwrap()).finish(Duration::from_secs(10)));
    for l in &lanes {
        let got = got(&drain(l));
        let lost_then_barrier = got.windows(2).any(|w| matches!(w, [Got::Lost(..), Got::Control(_)]));
        let lossy = l.name() != "lossless";
        assert!(covered(&got, last) && (!lossy || lost_then_barrier), "{} (last seq {last}): {got:?}", l.name());
    }
}

#[test]
fn today_i5_no_batch_spans_transition() {
    let o = Options::default();
    let events: usize = Published::of(&mut DecodedOnly::new(o, 3, 80)).packets.iter().map(|p| p.3).sum();
    let clock = ManualClock::default();
    let mut b = Builder::new(Budget::default()).unwrap();
    clock.install(&mut b);
    let sub = b.subscribe("batches", lane(400, 200, ALL)).unwrap();
    let s = b.start(DecodedOnly::new(o, 3, 80));
    let mut batcher = Batcher::new(sub, unievent_core::Geometry::new(320, 320), Limits { events: 100_000, ..Limits::default() }, s.copies());
    let (mut batches, mut got) = (Vec::new(), 0);
    while let Ok(next) = batcher.next(Duration::from_secs(10)) {
        match next {
            Batched::Events(b) => {
                got += b.events.len();
                batches.push(b.parts.iter().map(|&(seq, cfg, e)| (seq, cfg, e.0)).collect::<Vec<_>>());
            }
            Batched::Item(Received::Ended(_)) => break,
            Batched::Item(_) => {}
        }
    }
    drop(s);
    let joined = batches.iter().filter(|b| b.len() > 1).count();
    assert!(no_batch_spans(&batches) && joined > 0 && got == events, "{} batches, {joined} of several packets, {got} of {events} events: {batches:?}", batches.len());
}

#[test]
fn today_i5_batch_bounded() {
    let o = Options { windows: 300, progress_every: 1_000_000, reset_at: None, ..Options::default() };
    let expected = Published::of(&mut DecodedOnly::new(o, u64::MAX, 40).events(|_| 0)).packets.iter().filter(|p| !p.1 && !p.2).count();
    let run = |by_age: bool, limits: Limits| {
        let clock = ManualClock::default();
        let mut b = Builder::new(Budget::default()).unwrap();
        clock.install(&mut b);
        let sub = b.subscribe("empty", lane(expected + 8, 200, ALL)).unwrap();
        let s = b.start(DecodedOnly::new(o, u64::MAX, 40).events(|_| 0));
        let copies = s.copies();
        // Queue the finite source completely, so an empty receive cannot close a batch in place of its age limit.
        let h = s.finish(Duration::from_secs(10)).unwrap();
        let advance = clock.clone();
        seam::set(Some(Box::new(move |at| {
            if by_age && at == At::BatchPart { advance.advance(Duration::from_millis(2)); }
        })));
        let mut batcher = Batcher::new(sub, unievent_core::Geometry::new(320, 320), limits, copies);
        let (mut batches, mut most, mut parts, mut ended) = (0, 0, 0, false);
        while let Ok(next) = batcher.next(Duration::from_secs(10)) {
            match next {
                Batched::Events(b) => { batches += 1; most = most.max(b.parts.len()); parts += b.parts.len(); }
                Batched::Item(Received::Ended(_)) => { ended = true; break; },
                Batched::Item(_) => {}
            }
        }
        seam::set(None);
        assert!(ended && parts == expected && h.lanes[0].lost == 0,
            "ended {ended}, {parts} parts of {expected}, health {:?}", h.lanes[0]);
        (batches, most)
    };
    let by_parts = run(false, Limits { events: 4096, parts: 16, age: Duration::from_secs(60) });
    let by_age = run(true, Limits { events: 4096, parts: 1 << 20, age: Duration::from_millis(20) });
    assert!(by_parts.0 > 1 && by_parts.1 == 16 && by_age.0 > 1 && by_age.1 == 10,
        "(batches, most parts in one): {by_parts:?} with 16 parts at most, {by_age:?} with a 20 ms age and 2 ms injected per part");
}

/// What a lane received, as the model reads it.
fn got(items: &[Received]) -> Vec<Got> {
    items
        .iter()
        .filter_map(|i| match i {
            Received::Packet(d) if d.control => Some(Got::Control(d.seq)),
            Received::Packet(d) => Some(Got::Data(d.seq)),
            // This model checks positional coverage; Skipped separately carries actual losses.
            Received::Lost { first, last, .. } | Received::Skipped { first, last, .. } => Some(Got::Lost(*first, *last)),
            Received::Uncertain { after } => Some(Got::Suffix(*after)),
            Received::Ended(_) => None,
        })
        .collect()
}

fn reason(items: &[Received]) -> Option<&Reason> {
    items.iter().find_map(|i| if let Received::Ended(r) = i { Some(r) } else { None })
}

/// What a lane received, exactly: each seq delivered, each loss with who lost it, the cutoff of its uncertain suffix,
/// and its end.
#[derive(Debug, PartialEq)]
enum Exact {
    Got(u64),
    Lost(u64, u64, LostBy),
    Skipped(u64, u64, u64),
    After(u64),
    End(Reason),
}

fn exact(items: &[Received]) -> Vec<Exact> {
    items
        .iter()
        .map(|i| match i {
            Received::Packet(d) => Exact::Got(d.seq),
            Received::Lost { first, last, by } => Exact::Lost(*first, *last, *by),
            Received::Skipped { first, last, lost } => Exact::Skipped(*first, *last, *lost),
            Received::Uncertain { after } => Exact::After(*after),
            Received::Ended(r) => Exact::End(r.clone()),
        })
        .collect()
}

/// Ascending seqs as the lane's losses, one per run of consecutive seqs.
fn runs(seqs: impl IntoIterator<Item = u64>) -> Vec<Exact> {
    let mut out: Vec<Exact> = Vec::new();
    for s in seqs {
        match out.last_mut() {
            Some(Exact::Lost(_, l, _)) if *l + 1 == s => *l = s,
            _ => out.push(Exact::Lost(s, s, LostBy::Lane)),
        }
    }
    out
}

#[test]
fn today_i5_terminal_coverage_consumer_holds_lock() {
    // The consumer holds its queue from capture's first poll until capture publishes the lane's terminal record:
    // capture closes the lane through it, and the lane still accounts for every seq.
    let o = Options::default();
    let last = Published::synthetic(o).packets.iter().filter(|p| !p.1).map(|p| p.0).max().unwrap_or(0);
    let (start, published) = (Gate::default(), Gate::open());
    let clock = ManualClock::default();
    let mut b = Builder::new(Budget { drain: Duration::ZERO, ..Budget::default() }).unwrap();
    clock.install(&mut b);
    let sub = b.subscribe("holder", lane(400, 200, ALL)).unwrap();
    let completed = Gate::default();
    let s = b.start(ReleaseOnDrop(Held(Synthetic::new(o).unwrap(), vec![(Point::Poll(1), start.clone()), (Point::Seam(At::Publish), published.clone())], 0), completed.clone()));
    hold_queue_until(&start, &published, &completed);
    let first = sub.recv(Duration::ZERO);
    seam::set(None);
    let mut items: Vec<Received> = first.into_iter().collect();
    if !matches!(items.last(), Some(Received::Ended(_))) {
        items.extend(drain_until(&sub, &completed));
    }
    let h = s.finish(Duration::ZERO).unwrap_or_else(|e| e.0);
    let got = got(&items);
    assert!(
        covered(&got, last) && reason(&items) == Some(&Reason::SourceEnded) && h.lanes[0].handoff_misses > 0,
        "last seq {last}, {} hand-overs refused, ended {:?}: {got:?}",
        h.lanes[0].handoff_misses,
        reason(&items)
    );
}

#[test]
fn today_i5_terminal_coverage_capture_stuck() {
    // Capture holds past `dead` in a poll (the consumer reading meanwhile, or only after capture went on), then (its
    // verdict set) while closing the lane, each time until the test lets it go. Each time the watchdog ends the lane
    // with an uncertain suffix after the last seq received, and nothing past that cutoff is delivered; an End already
    // received concludes the lane instead.
    let o = Options::default();
    let last = Published::synthetic(o).packets.iter().filter(|p| !p.1).map(|p| p.0).max().unwrap_or(0);
    let mut bad = Vec::new();
    let cases = [("stuck in a poll", Point::Poll(20), false), ("read after capture went on", Point::Poll(20), true), ("stuck closing", Point::Seam(At::Close), false)];
    for (name, point, late) in cases {
        let gate = Gate::default();
        let clock = ManualClock::default();
    let mut b = Builder::new(Budget { dead: Duration::from_millis(200), ..Budget::default() }).unwrap();
        clock.install(&mut b);
    let sub = b.subscribe("all", lane(400, 200, ALL)).unwrap();
        let mut s = Some(b.start(Held(Synthetic::new(o).unwrap(), vec![(point, gate.clone())], 0)));
        clock.expire(s.as_ref().unwrap(), &gate);
        if late {
            // Capture goes on once the watchdog ended the lane; the consumer reads once capture finished.
            gate.release();
            drop(s.take().map(|s| s.finish(LIMIT)));
        }
        let items = drain_ready(&sub);
        gate.release();
        let got = got(&items);
        if !(covered(&got, last) && reason(&items) == Some(&Reason::CaptureSilent)) {
            bad.push(format!("{name}: ended {:?}: {got:?}", reason(&items)));
        }
        drop(s);
    }
    assert!(bad.is_empty(), "last seq {last}: {bad:#?}");
}

#[test]
fn today_i5_terminal_coverage_self_ended() {
    // Lanes that end on their own each receive exactly what they queued, the seqs they missed with who missed them,
    // then an uncertain suffix after the seq they ended at. Read after capture finished: one whose control bound
    // overflows at its fifth control record, one full at its fifth data packet under `Required { fail: true }`, one
    // whose bound a source loss overflows. Then the full lane with its queue held from capture's first poll until
    // capture publishes its terminal record: every seq is pending when it ends, each run of them missed.
    let o = Options::default();
    let p = Published::synthetic(o).packets;
    let last = p.iter().filter(|p| !p.1).map(|p| p.0).max().unwrap_or(0);
    let before = |s: u64| p.iter().filter(move |x| !x.1 && x.0 < s).map(|x| x.0);
    let fifth = |control: bool| p.iter().filter(|x| !x.1 && x.2 == control).nth(4).map_or(0, |x| x.0);
    let (c5, d5) = (fifth(true), fifth(false));
    let want = |s: u64, r: Reason| before(s).map(Exact::Got).chain([Exact::Lost(s, s, LostBy::Lane), Exact::After(s), Exact::End(r)]).collect::<Vec<_>>();
    let mut bad = Vec::new();
    let mut check = |name: &str, items: &[Received], want: Vec<Exact>| {
        let got = exact(items);
        if got != want {
            bad.push(format!("{name}: {got:?}, want {want:?}"));
        }
    };

    let mut b = Builder::new(Budget::default()).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let control = b.subscribe("control overflow", lane(400, 4, ALL)).unwrap();
    let full = b.subscribe("full", lane(4, 200, Policy::Required { fail: true })).unwrap();
    drop(b.start(Synthetic::new(o).unwrap()).finish(Duration::from_secs(10)));
    check("control overflow", &drain(&control), want(c5, Reason::ControlOverflow));
    check("full", &drain(&full), want(d5, Reason::Full));

    // A source gap reaches a lane whose control bound its control records before the gap fill.
    let src = || DecodedOnly::new(o, u64::MAX, 40).skip(8);
    let q = Published::of(&mut src()).packets;
    let gap = q.windows(2).find(|w| w[1].0 > w[0].0 + 1).map(|w| (w[0].0 + 1, w[1].0 - 1)).unwrap_or((0, 0));
    let k = q.iter().filter(|x| !x.1 && x.2 && x.0 < gap.0).count();
    let mut b = Builder::new(Budget::default()).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    let source = b.subscribe("source loss overflow", lane(400, k.max(2), ALL)).unwrap();
    drop(b.start(src()).finish(Duration::from_secs(10)));
    let w = q.iter().filter(|x| !x.1 && x.0 < gap.0).map(|x| Exact::Got(x.0));
    check(&format!("source loss overflow ({k} control records before the gap)"), &drain(&source), w.chain([Exact::Lost(gap.0, gap.1, LostBy::Source), Exact::After(gap.1), Exact::End(Reason::ControlOverflow)]).collect());

    let (start, published) = (Gate::default(), Gate::open());
    let clock = ManualClock::default();
    let mut b = Builder::new(Budget { drain: Duration::ZERO, ..Budget::default() }).unwrap();
    clock.install(&mut b);
    let held = b.subscribe("full, queue held", lane(4, 200, Policy::Required { fail: true })).unwrap();
    let s = b.start(Held(Synthetic::new(o).unwrap(), vec![(Point::Poll(1), start.clone()), (Point::Seam(At::Publish), published.clone())], 0));
    hold_queue(&start, &published);
    let items = drain(&held);
    seam::set(None);
    drop(s.finish(Duration::from_secs(10)));
    check("full, queue held", &items, runs(before(d5).chain([d5])).into_iter().chain([Exact::After(d5), Exact::End(Reason::Full)]).collect());
    assert!(bad.is_empty(), "lanes ended on their own, last seq {last}: {bad:#?}");
}

#[test]
fn today_i5_terminal_coverage_after_publish_stall() {
    // The consumer holds its queue from capture's first poll, so capture closes the lane through its terminal record;
    // capture then holds just before publishing that record, the consumer letting go of its queue. The watchdog
    // publishes in its place: the lane ends uncertain at the injected deadline, accounting for every seq.
    let o = Options::default();
    let last = Published::synthetic(o).packets.iter().filter(|p| !p.1).map(|p| p.0).max().unwrap_or(0);
    let (start, publish) = (Gate::default(), Gate::default());
    let clock = ManualClock::default();
    let mut b = Builder::new(Budget { drain: Duration::ZERO, dead: Duration::from_millis(200), ..Budget::default() }).unwrap();
    clock.install(&mut b);
    let sub = b.subscribe("holder", lane(400, 200, ALL)).unwrap();
    let s = b.start(Held(Synthetic::new(o).unwrap(), vec![(Point::Poll(1), start.clone()), (Point::Seam(At::Publish), publish.clone())], 0));
    hold_queue(&start, &publish);
    let first = std::thread::scope(|scope| {
        scope.spawn(|| clock.expire(&s, &publish));
        sub.recv(Duration::from_secs(10))
    });
    seam::set(None);
    let mut items: Vec<Received> = first.into_iter().collect();
    if !matches!(items.last(), Some(Received::Ended(_))) {
        items.extend(drain_ready(&sub));
    }
    publish.release();
    drop(s);
    let got = got(&items);
    assert!(
        covered(&got, last) && matches!(got.last(), Some(Got::Suffix(_))) && reason(&items) == Some(&Reason::CaptureSilent),
        "last seq {last}: ended {:?} after the injected watchdog deadline: {got:?}",
        reason(&items)
    );
}

#[test]
fn today_i5_watchdog_publishes_past_held_capture() {
    // Capture holds inside its first terminal record's publication, the record prepared. The watchdog publishes every
    // lane's record past it without waiting on capture: each consumer ends uncertain at the injected deadline, and
    // capture, let go, loses its exchange and finishes.
    let gate = Gate::default();
    let clock = ManualClock::default();
    let mut b = Builder::new(Budget { dead: Duration::from_millis(200), ..Budget::default() }).unwrap();
    clock.install(&mut b);
    let subs = [b.subscribe("first", lane(300, 100, ALL)).unwrap(), b.subscribe("second", lane(300, 100, ALL)).unwrap()];
    let s = b.start(Held(Synthetic::new(Options::default()).unwrap(), vec![(Point::Seam(At::Publish), gate.clone())], 0));
    let held = gate.arrived();
    enum Tick { LockAttempt, Completed }
    clock.advance(Duration::from_secs(10));
    let (ends, completed_before_release) = std::thread::scope(|scope| {
        let (report, reports) = std::sync::mpsc::channel();
        let session = &s;
        let tick = scope.spawn(move || {
            let lock = report.clone();
            let _observer = seam::observe_lock_attempts(move || { let _ = lock.send(Tick::LockAttempt); });
            session.watchdog_tick();
            let _ = report.send(Tick::Completed);
        });
        let completed = matches!(reports.recv(), Ok(Tick::Completed));
        let ends: Vec<Option<Reason>> = subs.iter().map(|l| reason(&drain_ready(l)).cloned()).collect();
        gate.release();
        tick.join().unwrap();
        (ends, completed)
    });
    let finished = s.finish(LIMIT).is_ok();
    assert!(
        held && completed_before_release && ends.iter().all(|e| *e == Some(Reason::CaptureSilent)) && finished,
        "capture held in its publication {held}; lanes ended {ends:?} after the injected deadline; finished after {finished}"
    );
}

#[test]
fn today_i5_one_final_reason() {
    // A lane ends full while capture holds just before publishing its terminal record, so the watchdog's record is
    // published first. Its consumer and health report one final reason, that record's, before and after capture went
    // on, and both name the lane's own end as its cause.
    let gate = Gate::default();
    let clock = ManualClock::default();
    let mut b = Builder::new(Budget { dead: Duration::from_millis(200), ..Budget::default() }).unwrap();
    clock.install(&mut b);
    let sub = b.subscribe("full", lane(4, 200, Policy::Required { fail: true })).unwrap();
    let s = b.start(Held(Synthetic::new(Options::default()).unwrap(), vec![(Point::Seam(At::Publish), gate.clone())], 0));
    clock.expire(&s, &gate);
    let items = drain_ready(&sub);
    let held = s.health().lanes[0].clone();
    gate.release();
    let after = s.finish(LIMIT).unwrap_or_else(|e| e.0).lanes[0].clone();
    let got = (reason(&items).cloned(), sub.cause());
    let want = (Some(Reason::CaptureSilent), Some(Reason::Full));
    assert!(
        got == want && (held.ended.clone(), held.cause.clone()) == want && (after.ended.clone(), after.cause.clone()) == want,
        "consumer (Ended, cause) {got:?}; health while capture held {:?}, after {:?}; want {want:?}",
        (held.ended, held.cause),
        (after.ended, after.cause)
    );
}

#[test]
fn today_i5_terminal_cutoff_holds() {
    // The consumer holds its queue from capture's first poll until capture holds before its 20th, so capture keeps
    // every packet pending; the watchdog ends the lane, and the consumer reads the uncertain suffix. Capture then goes
    // on and finds the cutoff drawn: what it kept is missed, nothing arrives after the suffix, and the consumer
    // receives `Ended` immediately while capture holds inside dropping what it kept.
    let (start, stuck, dropping) = (Gate::default(), Gate::default(), Gate::default());
    let clock = ManualClock::default();
    let mut b = Builder::new(Budget { dead: Duration::from_millis(200), ..Budget::default() }).unwrap();
    clock.install(&mut b);
    let sub = b.subscribe("holder", lane(400, 200, ALL)).unwrap();
    let points = vec![(Point::Poll(1), start.clone()), (Point::Poll(20), stuck.clone()), (Point::Seam(At::CreditReturn), dropping.clone())];
    let s = std::sync::Arc::new(b.start(ReleaseOnDrop(Held(Synthetic::new(Options::default()).unwrap(), points, 0), dropping.clone())));
    let (begin, held, expiry, session, mut once) = (start.clone(), stuck.clone(), clock.clone(), s.clone(), true);
    seam::set(Some(Box::new(move |at| {
        if at == At::Recv && std::mem::take(&mut once) {
            begin.release();
            expiry.expire(&session, &held);
        }
    })));
    let mut items: Vec<Received> = Vec::new();
    while !matches!(items.last(), Some(Received::Ended(_) | Received::Uncertain { .. })) {
        match sub.recv(Duration::from_secs(10)) {
            Ok(it) => items.push(it),
            Err(_) => break,
        }
        seam::set(None);
    }
    seam::set(None);
    stuck.release();
    let in_drop = dropping.arrived_or_released();
    let next = sub.recv(Duration::ZERO);
    let prompt = matches!(next, Ok(Received::Ended(_)));
    items.extend(next);
    dropping.release();
    while !matches!(items.last(), Some(Received::Ended(_))) {
        match sub.recv(Duration::from_secs(10)) {
            Ok(it) => items.push(it),
            Err(_) => break,
        }
    }
    let h = std::sync::Arc::try_unwrap(s).ok().expect("receive hook released the session").finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    let got = got(&items);
    let after = got.iter().skip_while(|g| !matches!(g, Got::Suffix(_))).count();
    assert!(
        after == 1 && barriers_hold(&got) && reason(&items) == Some(&Reason::CaptureSilent) && h.lanes[0].handoff_misses > 0 && in_drop && prompt,
        "{} hand-overs refused, ended {:?}; capture in a drop {in_drop}, Ended immediately while capture is held {prompt}: {got:?}",
        h.lanes[0].handoff_misses,
        reason(&items)
    );
}

#[test]
fn today_i5_high_sequence_kept() {
    // Seqs jump past 2^63 at the 10th packet (seqs are u64, CONTRACT.md). The lane receives the jump as a source loss
    // and every packet after it, then ends in order; with capture held after the jump until the lane ended, it ends
    // with its uncertain suffix after the last seq received, past 2^63.
    const AT: u64 = 10;
    let o = Options::default();
    let last = Published::of(&mut DecodedOnly::new(o, 3, 80).shift(AT)).packets.iter().filter(|p| !p.1).map(|p| p.0).max().unwrap_or(0);
    let mut bad = Vec::new();
    for stuck in [false, true] {
        let gate = Gate::default();
        let clock = ManualClock::default();
    let mut b = Builder::new(Budget { dead: Duration::from_millis(200), ..Budget::default() }).unwrap();
        clock.install(&mut b);
    let sub = b.subscribe("all", lane(400, 200, ALL)).unwrap();
        let points = if stuck { vec![(Point::Poll(40), gate.clone())] } else { Vec::new() };
        let s = b.start(Held(DecodedOnly::new(o, 3, 80).shift(AT), points, 0));
        if stuck { clock.expire(&s, &gate); }
        let items = drain(&sub);
        gate.release();
        let got = got(&items);
        let high = matches!(got.last(), Some(Got::Suffix(c)) if *c >= 1 << 63);
        let want = if stuck { Reason::CaptureSilent } else { Reason::SourceEnded };
        if !(covered(&got, last) && high == stuck && last >= 1 << 63 && reason(&items) == Some(&want)) {
            bad.push(format!("stuck {stuck}: ended {:?}, {} items, last {:?}", reason(&items), got.len(), got.iter().rev().take(3).collect::<Vec<_>>()));
        }
        drop(s);
    }
    assert!(bad.is_empty(), "seqs past 2^63, last seq {last}: {bad:#?}");
}

// ---- B5: genx320 configuration transactions, labelled over the fake device ----

use unievent_backend::{Backend, Poll};
use unievent_backend_genx320::fake::{cut, FakeDevice, FakeFaults};
use unievent_backend_genx320::{tx, Genx320, Options as GenxOptions};

/// The STC block `stc_cut_trail` at 10 ms leaves, `(register, mask, value)`, from genx_hw.py `stc_enable` and its
/// threshold table (10 ms: prescaler 12, multiplier 5, dt_fifo_timeout 59); the fake's registers start at 0.
const STC_CUT_10MS: [(u16, u32, u32); 5] = [
    (0xD000, u32::MAX, 0b001),
    (0xD008, 1 | 0x7FFFF << 1 | 1 << 24, 1 | 10_000 << 1),
    (0xD00C, 1, 0),
    (0xD010, 0x1F | 0xF << 5 | 1 << 16, 12 | 5 << 5 | 1 << 16),
    (0xD0C0, 0xFFF << 12, 59 << 12),
];

/// Runs genx320 over the fake device with `faults`, asks for `stc_cut_trail` after three frames, and returns the
/// Config record's outcome, whether admission admitted every packet, and the registers as the fake device holds them,
/// judged against the request: a register that cannot be read is `Unseen`, nothing written is no register at all.
fn genx_transaction(faults: FakeFaults) -> (Option<ConfigOutcome>, bool, Vec<Seen>) {
    let slice = include_bytes!("../../unievent-backend-genx320/fixtures/hand_wave2_slice.raw");
    let frames = cut(unievent_backend_replay::raw_payload(slice).expect("an EVT 2.1 RAW file"), 5, 128, |_| 4000);
    let dev = FakeDevice::new(frames.into(), faults);
    let regs = dev.registers();
    let mut b = Genx320::new(dev, GenxOptions::default()).expect("options");
    let decl = b.contract();
    let (mut a, control) = (Admission::new(&decl), b.control());
    let (mut raw, mut outcome, mut admitted) = (0, None, true);
    while let Ok(Poll::Packet(p)) = b.poll(std::time::Instant::now() + std::time::Duration::from_secs(1)) {
        admitted &= p.validate().is_ok() && matches!(a.admit(&p), Verdict::Admitted { lost: None, .. });
        match p.record {
            Record::RawPacket(_) => raw += 1,
            Record::Config(c) => outcome = Some(c.outcome),
            _ => {}
        }
        if raw == 3 && outcome.is_none() {
            admitted &= control.configure(tx::STC, b"stc_cut_trail").is_ok();
            raw += 1;
        }
    }
    let r = regs.lock().unwrap().clone();
    let readable = |reg| faults.unreadable != Some(reg) && faults.goes_unreadable != Some(reg);
    let seen = if r.is_empty() {
        Vec::new()
    } else {
        STC_CUT_10MS
            .iter()
            .filter(|t| t.2 != 0)
            .map(|&(reg, m, v)| match r.get(&reg).copied().unwrap_or(0) & m {
                _ if !readable(reg) => Unseen,
                x if x == v => New,
                0 => Old,
                _ => Other,
            })
            .collect()
    };
    (outcome, admitted, seen)
}

#[test]
fn today_i5_genx320_outcome_labels() {
    let _one = ctl_serial();
    // Each planted device fault against the label the backend publishes: the label holds what the registers show,
    // and it is the strongest they support.
    let none = FakeFaults::default();
    let cases = [
        (none, Committed),
        (FakeFaults { ignore_writes: Some(0xD010), ..none }, PartiallyApplied),
        (FakeFaults { refuse_writes: Some(0xD008), ..none }, PartiallyApplied),
        (FakeFaults { stuck_init: true, ..none }, PartiallyApplied),
        (FakeFaults { refuse_writes: Some(0xD000), ..none }, Failed),
        // 0xD000 is only written in the sequence, so the sequence completes and only its readback fails.
        (FakeFaults { goes_unreadable: Some(0xD000), ..none }, EffectiveUnknown),
        (FakeFaults { unreadable: Some(0xD0C0), ..none }, Failed),
    ];
    for (faults, want) in cases {
        let (got, admitted, seen) = genx_transaction(faults);
        assert!(got == Some(want) && labelled(&seen, want) && admitted, "{faults:?}: published {got:?}, want {want:?}, admitted {admitted}");
    }
}

/// A Config record as genx320 published it: outcome, effective values and their confidence.
type GenxConfig = (ConfigOutcome, Vec<u8>, Certainty);

/// Runs genx320 over the fake device with `faults`, makes each request of `asks` once that many RawPackets came, and
/// returns every Config record, the End tail and the registers as the fake device holds them.
fn genx_run(faults: FakeFaults, asks: &[(usize, &'static str, Vec<u8>)]) -> (Vec<GenxConfig>, Option<unievent_contract::Tail>, std::collections::BTreeMap<u16, u32>) {
    let slice = include_bytes!("../../unievent-backend-genx320/fixtures/hand_wave2_slice.raw");
    let frames = cut(unievent_backend_replay::raw_payload(slice).expect("an EVT 2.1 RAW file"), 5, 128, |_| 4000);
    let dev = FakeDevice::new(frames.into(), faults);
    let regs = dev.registers();
    let mut b = Genx320::new(dev, GenxOptions::default()).expect("options");
    let control = b.control();
    let (mut raw, mut next, mut out, mut end) = (0, 0, Vec::new(), None);
    while let Ok(Poll::Packet(p)) = b.poll(std::time::Instant::now() + std::time::Duration::from_secs(1)) {
        match p.record {
            Record::RawPacket(_) => raw += 1,
            Record::Config(c) => out.push((c.outcome, c.effective.to_vec(), c.confidence)),
            Record::End { tail, .. } => end = Some(tail),
            _ => {}
        }
        if let Some((at, facility, value)) = asks.get(next).filter(|a| raw >= a.0) {
            let _ = (at, control.configure(facility, value));
            next += 1;
        }
    }
    let r = regs.lock().unwrap().clone();
    (out, end, r)
}

#[test]
fn today_i5_genx320_every_target_classified() {
    let _one = ctl_serial();
    // Regression: a threshold change on the running filter, its parameter write refused. The sequence bypassed the
    // pipeline first and stopped there, so the pipeline register reads neither asked nor previous, though its value
    // before already was its target: the label is PartiallyApplied, never a Failed that confirms the old state.
    let faults = FakeFaults { refuse_writes: Some(0xD008), after_writes: 10, ..FakeFaults::default() };
    let asks = [(3, tx::STC, b"stc_cut_trail".to_vec()), (30, tx::STC_MS, 20u32.to_le_bytes().to_vec())];
    let (configs, _, regs) = genx_run(faults, &asks);
    let outcomes: Vec<ConfigOutcome> = configs.iter().map(|c| c.0).collect();
    assert!(outcomes == [Committed, PartiallyApplied] && regs.get(&0xD000) == Some(&0b101), "{outcomes:?}, pipeline {:?}", regs.get(&0xD000));
}

#[test]
fn today_i5_genx320_unread_register_unknown() {
    let _one = ctl_serial();
    // Regression: the invalidation register becomes unreadable mid-sequence, so the change is partial and that
    // register's value unknown: the effective values leave it out and are not called exact.
    let faults = FakeFaults { goes_unreadable: Some(0xD0C0), ..FakeFaults::default() };
    let (configs, _, _) = genx_run(faults, &[(3, tx::STC, b"stc_cut_trail".to_vec())]);
    let (outcome, effective, confidence) = configs.first().cloned().expect("one Config record");
    let registers: Vec<u16> = effective.chunks_exact(6).map(|f| u16::from_le_bytes([f[0], f[1]])).collect();
    assert!(
        outcome == PartiallyApplied && !registers.contains(&0xD0C0) && registers.contains(&0xD000) && confidence != Certainty::Exact,
        "{outcome:?}, effective registers {registers:04X?}, {confidence:?}"
    );
}

#[test]
fn today_i5_genx320_read_loss_ends_uncertain() {
    let _one = ctl_serial();
    // Regression: the device leaves while a register is read, before the change or at its readback. The read's ENODEV
    // ends the source, End uncertain with no upper bound, though frames stay queued and the source would end in order
    // (End is then uncertain only up to the bytes withheld).
    for after_writes in [0, 1] {
        let faults = FakeFaults { lost_reads: Some(0xD000), after_writes, ..FakeFaults::default() };
        let (configs, end, _) = genx_run(faults, &[(3, tx::STC, b"stc_cut_trail".to_vec())]);
        assert!(configs.len() == 1 && matches!(end, Some(unievent_contract::Tail::Uncertain(c)) if c.hi().is_none()), "lost after {after_writes} writes: {configs:?}, end {end:?}");
    }
}

#[test]
fn today_i5_genx320_concurrent_request_refused() {
    let _one = ctl_serial();
    // Regression: a second request made just as the poll takes the first is refused Busy, so it cannot replace the
    // first, unconcluded transaction; the first's Config record is published.
    use std::cell::RefCell;
    use std::rc::Rc;
    use unievent_backend::ConfigError;
    use unievent_backend_genx320::seam::{self, At};
    let slice = include_bytes!("../../unievent-backend-genx320/fixtures/hand_wave2_slice.raw");
    let frames = cut(unievent_backend_replay::raw_payload(slice).expect("an EVT 2.1 RAW file"), 5, 128, |_| 4000);
    let mut b = Genx320::new(FakeDevice::new(frames.into(), FakeFaults::default()), GenxOptions::default()).expect("options");
    let control = b.control();
    let (asked, second) = (Rc::new(RefCell::new(false)), Rc::new(RefCell::new(None::<Result<(), ConfigError>>)));
    let (a, s, c) = (asked.clone(), second.clone(), control.clone());
    seam::set(Some(Box::new(move |at: At| {
        if at == At::Taken && *a.borrow() && s.borrow().is_none() {
            *s.borrow_mut() = Some(c.configure(tx::STC_MS, &20u32.to_le_bytes()));
        }
    })));
    let (mut raw, mut outcomes) = (0, Vec::new());
    while let Ok(Poll::Packet(p)) = b.poll(std::time::Instant::now() + std::time::Duration::from_secs(1)) {
        match p.record {
            Record::RawPacket(_) => raw += 1,
            Record::Config(c) => outcomes.push(c.outcome),
            _ => {}
        }
        if raw == 3 && !*asked.borrow() {
            *asked.borrow_mut() = control.configure(tx::STC, b"stc_cut_trail").is_ok();
        }
    }
    seam::set(None);
    let second = *second.borrow();
    assert!(second == Some(Err(ConfigError::Busy)) && outcomes == [Committed], "second request {second:?}, published {outcomes:?}");
}

#[cfg(target_os = "linux")]
#[test]
fn today_i5_genx320_i2c_counts_messages() {
    // Regression: I2C_RDWR returns the number of messages it transferred. A read's 2 of 2 is success after one call,
    // even with a stale EINTR in errno; fewer than all, or 0, is a failure; ENODEV stays the device's loss.
    use unievent_backend_genx320::v4l2::{retry, transferred};
    let errno = |e: i32| unsafe { *libc::__errno_location() = e };
    let mut calls = 0;
    let read = transferred(
        retry(|| {
            calls += 1;
            errno(if calls == 1 { libc::EINTR } else { 0 });
            2
        }),
        2,
    );
    let mut tries = 0;
    let interrupted = retry(|| {
        tries += 1;
        errno(if tries == 1 { libc::EINTR } else { 0 });
        if tries == 1 { -1 } else { 1 }
    });
    let short = transferred(Ok(1), 2).is_err() && transferred(Ok(0), 2).is_err();
    let gone = retry(|| {
        errno(libc::ENODEV);
        -1
    });
    let lost = gone.as_ref().is_err_and(unievent_backend_genx320::device::lost);
    assert!(read.is_ok() && calls == 1 && interrupted.as_ref().ok() == Some(&1) && tries == 2 && short && lost, "read {read:?} in {calls} calls, interrupted {interrupted:?} in {tries}, short refused {short}, gone {gone:?}");
}

// Session and backends: a supervised source restarts under open lanes.
mod session_backend_util;

#[test]
fn today_i5_supervised_restart_keeps_lanes_open() {
    // A source failure ended every lane, so an unattended session died with its first device error.
    // A supervised session restarts the source (here after one refused restart): the lane stays open, receives one
    // source loss for the gap between the boots, then the new boot in order, then the End that completes it.
    use unievent_session::{Builder, Config, Item, Lane, LostBy, Policy, Reason, Supervise};
    let mut b = Builder::new(Config::default()).unwrap();
    let now = std::time::Instant::now(); b.clock(std::sync::Arc::new(move || now));
    b.supervise(Supervise { attempts: 3, backoff: Duration::ZERO, max_backoff: Duration::ZERO, silent: None });
    let sub = b.subscribe("all", Lane { credits: 600, control: 200, policy: Policy::Required { fail: false } }).unwrap();
    let o = unievent_backend_synthetic::Options { windows: 6, ..Default::default() };
    let h = b.start(session_backend_util::Flaky::new(o, Some(20), 1, Duration::ZERO)).finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    let (mut seqs, mut boots, mut gaps, mut ended) = (Vec::new(), Vec::new(), Vec::new(), None);
    while let Ok(it) = sub.recv(Duration::from_millis(100)) {
        match it {
            Item::Packet(d) => {
                seqs.push(d.seq);
                if boots.last() != Some(&d.boot) {
                    boots.push(d.boot);
                }
            }
            Item::Lost { first, last, by } => {
                seqs.push(last);
                if by == LostBy::Source {
                    gaps.push((first, last));
                }
            }
            Item::Skipped { last, .. } => seqs.push(last),
            Item::Uncertain { .. } => {}
            Item::Ended(r) => ended = Some(r),
        }
    }
    let ordered = seqs.windows(2).all(|w| w[0] < w[1]);
    assert!(
        h.restarts == 1 && boots.len() == 2 && gaps.len() == 1 && gaps[0].0 == gaps[0].1 && ordered && ended == Some(Reason::SourceEnded),
        "restarts {}, boots {boots:?}, source gaps {gaps:?}, in order {ordered}, ended {ended:?}",
        h.restarts
    );
}

#[test]
fn today_i5_supervised_silent_source_restarts() {
    // Every state times out: a source that stops sending without failing (each poll pending) is restarted once it
    // was silent for the supervisor's bound, and the session then ends with the new boot's End.
    use unievent_session::{Builder, Config, Lane, Policy, Reason, Supervise};
    let clock = ManualClock::default();
    let mut b = Builder::new(Config::default()).unwrap();
    clock.install(&mut b);
    b.supervise(Supervise { attempts: 3, backoff: Duration::ZERO, max_backoff: Duration::ZERO, silent: Some(Duration::from_millis(100)) });
    let sub = b.subscribe("all", Lane { credits: 600, control: 200, policy: Policy::Required { fail: false } }).unwrap();
    let mut src = session_backend_util::Flaky::new(unievent_backend_synthetic::Options { windows: 4, ..Default::default() }, None, 0, Duration::ZERO);
    src.quiet_after = Some(10);
    let h = b.start(AdvancePending(src, clock, Duration::from_millis(101))).finish(Duration::from_secs(10)).unwrap_or_else(|e| e.0);
    drop(sub);
    assert!(h.restarts == 1 && h.lanes[0].ended == Some(Reason::SourceEnded), "restarts {}, lane ended {:?}", h.restarts, h.lanes[0].ended);
}

#[test]
fn today_i5_transaction_never_blocks_capture() {
    let _one = ctl_serial();
    use unievent_conformance::words::{cd, th};
    use unievent_contract::{ConfigOutcome, Record};
    let frames = session_backend_util::genx_frames(&(0..400u64).map(|i| vec![th(6400 + 64 * i), cd(0, 1, 1, 6401 + 64 * i, 1)]).collect::<Vec<_>>());
    let (device, gate) = gated_genx(frames);
    let mut b = Genx320::new(device, GenxOptions::default()).unwrap().with_clock(ManualClock::default().reader());
    b.control().configure(tx::STC, b"stc_cut_trail").unwrap();
    let mut during = 0;
    for _ in 0..1000 {
        if let Ok(Poll::Packet(p)) = b.poll(Instant::now()) {
            if matches!((p.record, p.config), (Record::RawPacket(_), unievent_core::ConfigRef::Transition(e)) if e.0 == 1) { during += 1; }
        }
        if during == 10 { break; }
    }
    gate.entered();
    gate.release();
    if !gate.wrong_thread() { b.synchronize_control(); }
    let mut outcome = None;
    while let Ok(Poll::Packet(p)) = b.poll(Instant::now()) {
        if let Record::Config(c) = p.record { outcome = Some(c.outcome); break; }
    }
    assert!(!gate.wrong_thread() && during == 10 && gate.calls() > 0 && outcome == Some(ConfigOutcome::Committed), "transition frames {during}, accesses {}, outcome {outcome:?}", gate.calls());
}

#[test]
fn today_i5_genx320_restart_waits_for_the_bus() {
    let _one = ctl_serial();
    use unievent_conformance::words::{cd, th};
    use unievent_backend_genx320::seam::{self, At};
    let frames = session_backend_util::genx_frames(&(0..400u64).map(|i| vec![th(6400 + 64 * i), cd(0, 1, 1, 6401 + 64 * i, 1)]).collect::<Vec<_>>());
    for at_end in [false, true] {
        let (device, gate) = gated_genx(frames.clone()); let regs = device.registers();
        let (device, exclusive_while_held) = observed_exclusive(device, &gate);
        let base = Instant::now();
        let mut b = Genx320::new(device, GenxOptions::default()).unwrap().with_clock(std::sync::Arc::new(move || base));
        b.control().configure(tx::STC, b"stc_cut_trail").unwrap();
        assert!(transaction_sent(&mut b)); gate.entered();
        let released = gate.clone();
        seam::set(Some(Box::new(move |at| if at == At::RestartWait || (at_end && at == At::CutoffWait) { released.release(); })));
        let _clear = ClearGenxHook;
        if at_end { let (polled, _) = session_backend_util::poll_all(&mut b); assert!(polled.last().is_some_and(|p| p.kind == "end")); }
        let restarted = b.restart();
        gate.release(); b.synchronize_control();
        assert!(!exclusive_while_held.load(std::sync::atomic::Ordering::SeqCst) && restarted.is_ok() && regs.lock().unwrap().is_empty(), "restart {restarted:?}, old transaction changed new boot registers");
    }
    let (device, gate) = gated_genx(frames); let regs = device.registers();
    let (device, exclusive_while_held) = observed_exclusive(device, &gate);
    let time = std::sync::Arc::new(std::sync::Mutex::new(Instant::now())); let observed = time.clone();
    let mut b = Genx320::new(device, GenxOptions::default()).unwrap().with_clock(std::sync::Arc::new(move || *observed.lock().unwrap()));
    b.control().configure(tx::STC, b"stc_cut_trail").unwrap();
    assert!(transaction_sent(&mut b)); gate.entered();
    let advanced = time.clone();
    seam::set(Some(Box::new(move |at| if at == At::RestartWait || at == At::CutoffWait { *advanced.lock().unwrap() += Duration::from_secs(2); })));
    let _clear = ClearGenxHook;
    let (polled, _) = session_backend_util::poll_all(&mut b);
    let result = b.restart(); let untouched = regs.lock().unwrap().is_empty();
    gate.release(); b.synchronize_control();
    assert!(!exclusive_while_held.load(std::sync::atomic::Ordering::SeqCst) && polled.last().is_some_and(|p| p.kind == "end") && result.is_err() && untouched, "restart crossed a blocked transaction: {result:?}");
}

/// Every GenX320 constructor shares the process's abandoned-worker admission cap, including an inline-control
/// fake device. Serialize all tests constructing one while another test deliberately fills that cap.
fn ctl_serial() -> std::sync::MutexGuard<'static, ()> {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    ONE.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Waits (at most 30 s) for worker-exit notifications until none is left abandoned in this process.
fn no_abandoned_workers() -> bool {
    let (done, exited) = std::sync::mpsc::channel();
    std::thread::spawn(move || { unievent_backend_genx320::synchronize_abandoned_workers(); let _ = done.send(()); });
    exited.recv_timeout(Duration::from_secs(30)).is_ok() && unievent_backend_genx320::abandoned_workers() == 0
}

/// Reads the bounded fake stream: record kinds, End tail and transaction outcomes.
#[allow(clippy::type_complexity)]
fn poll_records(b: &mut impl Backend<'static>) -> (Vec<&'static str>, Option<unievent_contract::Tail>, Vec<(unievent_contract::ConfigOutcome, bool)>) {
    let (mut kinds, mut tail, mut configs) = (Vec::new(), None, Vec::new());
    for _ in 0..2048 {
        let r = b.poll(Instant::now() + Duration::from_millis(5));
        match r {
            Ok(Poll::Packet(p)) => kinds.push(match p.record {
                unievent_contract::Record::End { tail: t, .. } => {
                    tail = Some(t);
                    "end"
                }
                unievent_contract::Record::Config(c) => {
                    configs.push((c.outcome, !c.attempted.is_empty()));
                    "config"
                }
                unievent_contract::Record::RawPacket(_) => "raw",
                _ => "other",
            }),
            Ok(Poll::Ended) | Err(_) => break,
            Ok(Poll::Pending) => {}
        }
    }
    (kinds, tail, configs)
}

#[test]
fn today_i5_genx320_cutoff_waits_for_the_bus() {
    let _one = ctl_serial();
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
    use std::sync::Arc;
    use unievent_backend_genx320::seam::{self, At};
    use unievent_conformance::words::{cd, th};
    use unievent_contract::{Record, Tail};
    let frames = session_backend_util::genx_frames(&(0..30u64).map(|i| vec![th(6400 + 64 * i), cd(0, 1, 1, 6401 + 64 * i, 1)]).collect::<Vec<_>>());
    for (timeout, fail) in [(false, false), (true, false), (false, true)] {
        let (mut device, gate) = gated_genx(frames.clone());
        if fail { device = device.failing_cutoff(); }
        let (device, exclusive_while_held) = observed_exclusive(device, &gate);
        let log = device.bus_log();
        let time = Arc::new(std::sync::Mutex::new(Instant::now())); let observed = time.clone();
        let mut b = Genx320::new(device, GenxOptions::default()).unwrap().with_clock(Arc::new(move || *observed.lock().unwrap()));
        b.control().configure(tx::STC, b"stc_cut_trail").unwrap();
        assert!(transaction_sent(&mut b)); gate.entered();
        let (probe_done, ignored_deadline, calls) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
        let (done, ignored, count) = (probe_done.clone(), ignored_deadline.clone(), calls.clone());
        let released = gate.clone(); let advanced = time.clone();
        seam::set(Some(Box::new(move |at| if at == At::CutoffWait {
            if !done.load(SeqCst) {
                if count.fetch_add(1, SeqCst) > 0 { ignored.store(true, SeqCst); released.release(); }
            } else if timeout { *advanced.lock().unwrap() += Duration::from_secs(2); } else { released.release(); }
        })));
        let _clear = ClearGenxHook;
        let (mut ended, mut tail) = (false, None);
        while !ended {
            let deadline = *time.lock().unwrap();
            match b.poll(deadline) {
                Ok(Poll::Packet(p)) => if let Record::End { tail: t, .. } = p.record { ended = true; tail = Some(t); },
                Ok(Poll::Ended) | Err(_) => break,
                Ok(Poll::Pending) => std::thread::yield_now(),
            }
            if calls.load(SeqCst) != 0 { probe_done.store(true, SeqCst); }
        }
        let before_release = log.lock().unwrap().clone();
        gate.release(); b.synchronize_control(); drop(b);
        let after_release = log.lock().unwrap().clone();
        let unbounded = matches!(tail, Some(Tail::Uncertain(c)) if c.hi().is_none());
        let ordered = if timeout { before_release.cutoffs.is_empty() && unbounded }
            else { after_release.accesses > 0 && after_release.cutoffs == [after_release.accesses] && (!fail || unbounded) };
        assert!(!exclusive_while_held.load(SeqCst) && ended && !ignored_deadline.load(SeqCst) && ordered, "CUTOFF_MUST_RESPECT_BUS_AND_DEADLINE: timeout {timeout}, failed cutoff {fail}, ended {ended}, ignored deadline {}, log {after_release:?}, End {tail:?}", ignored_deadline.load(SeqCst));
    }
    assert!(no_abandoned_workers(), "control worker failed to return");
}

#[test]
fn today_i5_genx320_blocked_workers_are_bounded() {
    // A backend dropped inside a blocked bus access waits TX_TIMEOUT, then abandons its control worker. At the
    // process limit construction must refuse before touching the new device, and recover when those workers return.
    let _one = ctl_serial();
    use std::sync::atomic::{AtomicBool, Ordering};
    use unievent_backend::harness::{Delivered, Stimulus};
    use unievent_backend_genx320::{abandoned_workers, device, ABANDONED_WORKERS};
    use unievent_conformance::words::{cd, th};
    use unievent_contract::Record;
    use unievent_core::ConfigRef;

    // A failed assertion or an unexpected panic must never leave the real fake buses blocked.
    struct Release(std::sync::Arc<AtomicBool>);
    impl Drop for Release {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    // Panicking hooks make a misplaced guard fail without depending on the host's scheduling latency.
    struct PoisonDevice;
    impl Stimulus for PoisonDevice {
        type Meta = unievent_capture::FrameMeta;
        fn advance(&mut self, _: Instant) -> std::io::Result<Delivered> {
            panic!("Device::advance reached at abandoned worker limit");
        }
        fn held(&self) -> Option<(&[u8], Self::Meta)> {
            panic!("Device::held reached at abandoned worker limit");
        }
        fn allocation(&self) -> Option<&[u8]> {
            panic!("Device::allocation reached at abandoned worker limit");
        }
    }
    impl device::Ops for PoisonDevice {
        fn restart(&mut self) -> std::io::Result<()> {
            panic!("Device::restart reached at abandoned worker limit");
        }
        fn halt(&mut self) {
            panic!("Device::halt reached at abandoned worker limit");
        }
        fn cutoff(&mut self, _: Instant) -> std::io::Result<()> {
            panic!("Device::cutoff reached at abandoned worker limit");
        }
        fn now_us(&mut self) -> i64 {
            panic!("Device::now_us reached at abandoned worker limit");
        }
        fn read(&mut self, _: u16) -> std::io::Result<u32> {
            panic!("Device::read reached at abandoned worker limit");
        }
        fn write(&mut self, _: u16, _: u32) -> std::io::Result<()> {
            panic!("Device::write reached at abandoned worker limit");
        }
        fn guarantees(&mut self) -> unievent_capture::SourceGuarantees {
            panic!("Device::guarantees reached at abandoned worker limit");
        }
        fn cleared(&mut self) -> bool {
            panic!("Device::cleared reached at abandoned worker limit");
        }
        fn identity(&mut self) -> device::DeviceIdentity {
            panic!("Device::identity reached at abandoned worker limit");
        }
        fn bus(&mut self) -> Option<Box<dyn device::Bus>> {
            panic!("Device::bus reached at abandoned worker limit");
        }
        fn has_bus(&mut self) -> bool {
            panic!("Device::has_bus reached at abandoned worker limit");
        }
    }

    // Raise the abandoned count during bus handover to exercise the second cap check as well as entry refusal.
    struct AbandonOnBus {
        device: FakeDevice,
        pending: Option<Genx320<FakeDevice>>,
    }
    impl Stimulus for AbandonOnBus {
        type Meta = unievent_capture::FrameMeta;
        fn advance(&mut self, deadline: Instant) -> std::io::Result<Delivered> {
            self.device.advance(deadline)
        }
        fn held(&self) -> Option<(&[u8], Self::Meta)> {
            self.device.held()
        }
    }
    impl device::Ops for AbandonOnBus {
        fn restart(&mut self) -> std::io::Result<()> {
            device::Ops::restart(&mut self.device)
        }
        fn halt(&mut self) {
            device::Ops::halt(&mut self.device);
        }
        fn now_us(&mut self) -> i64 {
            device::Ops::now_us(&mut self.device)
        }
        fn read(&mut self, reg: u16) -> std::io::Result<u32> {
            device::Ops::read(&mut self.device, reg)
        }
        fn write(&mut self, reg: u16, value: u32) -> std::io::Result<()> {
            device::Ops::write(&mut self.device, reg, value)
        }
        fn bus(&mut self) -> Option<Box<dyn device::Bus>> {
            drop(self.pending.take());
            device::Ops::bus(&mut self.device)
        }
    }

    let clean = no_abandoned_workers();
    let time = std::sync::Arc::new(std::sync::Mutex::new(Instant::now()));
    let advancing = time.clone();
    unievent_backend_genx320::seam::set(Some(Box::new(move |at| {
        if at == unievent_backend_genx320::seam::At::WorkerReleaseWait {
            *advancing.lock().unwrap() += Duration::from_secs(2);
        }
    })));
    let _clear = ClearGenxHook;
    let go = std::sync::Arc::new(AtomicBool::new(false));
    let release = Release(go.clone());
    let frames = session_backend_util::genx_frames(&(0..400u64).map(|i| vec![th(6400 + 64 * i), cd(0, 1, 1, 6401 + 64 * i, 1)]).collect::<Vec<_>>());
    let (mut most, mut sent, mut setup_errors) = (0, 0, Vec::new());
    let mut pending = None;
    for i in 0..ABANDONED_WORKERS {
        let device = FakeDevice::new(frames.clone(), FakeFaults::default()).on_control_thread().hanging_bus(go.clone());
        let observed = time.clone();
        let mut b = match Genx320::new(device, GenxOptions::default()) {
            Ok(b) => b.with_clock(std::sync::Arc::new(move || *observed.lock().unwrap())),
            Err(e) => {
                setup_errors.push(format!("constructor: {e}"));
                break;
            }
        };
        if let Err(e) = b.control().configure(tx::STC, b"stc_cut_trail") {
            setup_errors.push(format!("configure: {e:?}"));
            drop(b);
            break;
        }
        // A transition frame proves the transaction was sent to the control thread's first hanging access.
        for _ in 0..1000 {
            if let Ok(Poll::Packet(p)) = b.poll(Instant::now() + Duration::from_millis(5)) {
                if matches!((p.record, p.config), (Record::RawPacket(_), ConfigRef::Transition(e)) if e.0 == 1) {
                    sent += 1;
                    break;
                }
            }
        }
        if i + 1 == ABANDONED_WORKERS {
            pending = Some(b);
        } else {
            drop(b);
        }
        most = most.max(abandoned_workers());
    }
    let before_crossing = abandoned_workers();
    let device = AbandonOnBus { device: FakeDevice::new(frames.clone(), FakeFaults::default()).on_control_thread(), pending };
    let crossed = match Genx320::new(device, GenxOptions::default()) {
        Ok(b) => {
            drop(b);
            None
        }
        Err(e) => Some((e.kind(), e.to_string())),
    };
    let at_cap = abandoned_workers();
    let device = FakeDevice::new(frames.clone(), FakeFaults::default()).on_control_thread().hanging_bus(go.clone());
    let refused = match Genx320::new(device, GenxOptions::default()) {
        Ok(b) => {
            drop(b);
            None
        }
        Err(e) => Some((e.kind(), e.to_string())),
    };
    let untouched = match std::panic::catch_unwind(|| Genx320::new(PoisonDevice, GenxOptions::default())) {
        Ok(Err(e)) => e.kind() == std::io::ErrorKind::WouldBlock,
        Ok(Ok(b)) => {
            drop(b);
            false
        }
        Err(_) => false,
    };
    most = most.max(abandoned_workers());
    drop(release);
    let returned = no_abandoned_workers();
    let recovered = match Genx320::new(FakeDevice::new(frames, FakeFaults::default()).on_control_thread(), GenxOptions::default()) {
        Ok(b) => {
            drop(b);
            true
        }
        Err(_) => false,
    };
    eprintln!("crossing constructor {crossed:?}; cap constructor {refused:?}; {sent} sent, {most} abandoned, at cap {at_cap}, returned {returned}, recovered {recovered}");
    assert!(
        clean && setup_errors.is_empty() && sent == ABANDONED_WORKERS && before_crossing == ABANDONED_WORKERS - 1 && at_cap == ABANDONED_WORKERS && most == ABANDONED_WORKERS,
        "{sent} transactions sent; at most {most} control threads abandoned (bound {ABANDONED_WORKERS}); initial workers returned {clean}; setup errors {setup_errors:?}"
    );
    assert!(
        refused.as_ref().is_some_and(|(kind, message)| *kind == std::io::ErrorKind::WouldBlock && message.contains("abandoned control worker limit") && message.contains(&ABANDONED_WORKERS.to_string())),
        "CAP_CONSTRUCTOR_REFUSES_AT_LIMIT: opening at {ABANDONED_WORKERS} abandoned workers must return WouldBlock with the limit; got {refused:?}"
    );
    assert!(
        crossed.as_ref().is_some_and(|(kind, message)| *kind == std::io::ErrorKind::WouldBlock && message.contains("abandoned control worker limit") && message.contains(&ABANDONED_WORKERS.to_string())),
        "CAP_CONSTRUCTOR_REFUSES_LIMIT_CROSSING: constructor must refuse when bus handover reaches the abandoned worker limit; got {crossed:?}"
    );
    assert!(untouched, "CAP_CONSTRUCTOR_SKIPS_DEVICE_HOOKS: constructor touched the device at the abandoned worker limit");
    assert!(returned, "worker exit acknowledgments incomplete");
    assert!(recovered, "CAP_CONSTRUCTOR_RECOVERS: constructor refused after all blocked workers returned");
}

#[test]
fn today_i5_genx320_failed_bus_clone_never_blocks_capture() {
    let _one = ctl_serial();
    use unievent_conformance::words::{cd, th};
    let frames = session_backend_util::genx_frames(&(0..200u64).map(|i| vec![th(6400 + 64 * i), cd(0, 1, 1, 6401 + 64 * i, 1)]).collect::<Vec<_>>());
    let accesses = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)); let observed = accesses.clone();
    let device = FakeDevice::new(frames, FakeFaults::default()).failing_bus_clone().bus_access_hook(move || { observed.fetch_add(1, std::sync::atomic::Ordering::SeqCst); });
    let mut b = Genx320::new(device, GenxOptions::default()).unwrap().with_clock(ManualClock::default().reader());
    b.control().configure(tx::STC, b"stc_cut_trail").unwrap();
    let (kinds, _, configs) = poll_records(&mut b);
    assert!(accesses.load(std::sync::atomic::Ordering::SeqCst) == 0 && kinds.last() == Some(&"end") && configs == [(unievent_contract::ConfigOutcome::Failed, false)], "Config records (outcome, wrote) {configs:?}");
}

#[test]
fn today_i5_supervised_stall_keeps_lanes_open() {
    use unievent_session::{Builder, Config, Item, Lane, Policy, Reason, Supervise};
    let run = |stall: Duration, give_up: Option<Duration>| {
        let clock = ManualClock::default();
        let held = Gate::default();
        let mut b = Builder::new(Config { dead: Duration::from_millis(100), ..Config::default() }).unwrap();
        clock.install(&mut b);
        b.supervise(Supervise { attempts: 3, backoff: Duration::ZERO, max_backoff: Duration::ZERO, silent: None });
        if let Some(d) = give_up { b.give_up_after(d); }
        let sub = b.subscribe("all", Lane { credits: 600, control: 200, policy: Policy::Required { fail: false } }).unwrap();
        let o = unievent_backend_synthetic::Options { windows: 6, ..Default::default() };
        let completed = Gate::default();
        let s = b.start(ReleaseOnDrop(Held(unievent_backend_synthetic::Synthetic::new(o).unwrap(), vec![(Point::Poll(10), held.clone())], 0), completed.clone()));
        assert!(held.arrived());
        clock.advance(stall);
        s.watchdog_tick();
        // A recoverable stall leaves the lane open; a give-up publishes while capture stays held.
        let before = s.health();
        let stayed_open = before.lanes[0].ended.is_none();
        if give_up.is_none() { held.release(); }
        let mut seqs = Vec::new();
        let mut ended = None;
        let items = if give_up.is_none() { drain_until(&sub, &completed) } else { drain_ready(&sub) };
        for it in items {
            match it {
                Item::Packet(d) => seqs.push(d.seq),
                Item::Lost { last, .. } | Item::Skipped { last, .. } => seqs.push(last),
                Item::Uncertain { .. } => {},
                Item::Ended(r) => ended = Some(r),
            }
        }
        held.release();
        completed.arrived_or_released();
        let h = s.finish(Duration::ZERO).unwrap_or_else(|e| e.0);
        (seqs.iter().enumerate().all(|(i, &q)| q == i as u64 + 1), seqs.len(), ended, h.stalls, stayed_open)
    };
    let (whole, n, ended, stalls, stayed_open) = run(Duration::from_millis(400), None);
    assert!(stayed_open && whole && n > 10 && ended == Some(Reason::SourceEnded) && stalls == 1,
        "every seq in order {whole} ({n}); ended {ended:?}; stalls {stalls}");
    let (_, _, ended, _, _) = run(Duration::from_secs(3), Some(Duration::from_millis(300)));
    assert_eq!(ended, Some(Reason::CaptureSilent));
}


/// Bus accesses are gated by an explicit permit, and identify their actual caller.
#[derive(Clone)]
struct BusGate(std::sync::Arc<(std::sync::Mutex<(bool, usize)>, std::sync::Condvar)>, std::sync::Arc<std::sync::atomic::AtomicBool>);
impl BusGate {
    fn new() -> Self { Self(std::sync::Arc::new((std::sync::Mutex::new((false, 0)), std::sync::Condvar::new())), std::sync::Arc::default()) }
    fn access(&self) {
        let mut state = self.0.0.lock().unwrap(); state.1 += 1; self.0.1.notify_all();
        while !state.0 { state = self.0.1.wait(state).unwrap(); }
    }
    fn entered(&self) {
        let mut state = self.0.0.lock().unwrap();
        while state.1 == 0 && !self.wrong_thread() { state = self.0.1.wait(state).unwrap(); }
    }
    fn release(&self) { self.0.0.lock().unwrap().0 = true; self.0.1.notify_all(); }
    fn wrong_thread(&self) -> bool { self.1.load(std::sync::atomic::Ordering::SeqCst) }
    fn calls(&self) -> usize { self.0.0.lock().unwrap().1 }
}
struct ClearGenxHook;
impl Drop for ClearGenxHook { fn drop(&mut self) { unievent_backend_genx320::seam::set(None); } }

fn gated_genx(frames: std::sync::Arc<[unievent_backend_genx320::fake::Recorded]>) -> (FakeDevice, BusGate) {
    let gate = BusGate::new(); let held = gate.clone(); let polling = std::thread::current().id();
    let device = FakeDevice::new(frames, FakeFaults::default()).on_control_thread().bus_access_hook(move || {
        if std::thread::current().id() == polling { held.1.store(true, std::sync::atomic::Ordering::SeqCst); return; }
        held.access();
    });
    (device, gate)
}
fn transaction_sent(b: &mut Genx320<FakeDevice>) -> bool {
    for _ in 0..1000 {
        if let Ok(Poll::Packet(p)) = b.poll(Instant::now()) {
            if matches!((p.record, p.config), (unievent_contract::Record::RawPacket(_), unievent_core::ConfigRef::Transition(e)) if e.0 == 1) { return true; }
        }
    }
    false
}

/// A forbidden actual device operation is observed before its mutex can block; release the fixture for cleanup.
fn observed_exclusive(device: FakeDevice, gate: &BusGate) -> (FakeDevice, std::sync::Arc<std::sync::atomic::AtomicBool>) {
    let crossed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let seen = crossed.clone(); let held = gate.clone();
    let device = device.before_exclusive(move || {
        let still_held = !held.0.0.lock().unwrap().0;
        if still_held {
            seen.store(true, std::sync::atomic::Ordering::SeqCst);
            held.release();
        }
    });
    (device, crossed)
}
