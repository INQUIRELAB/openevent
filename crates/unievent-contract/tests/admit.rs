//! Admission traces: packets in arrival order, each with the verdict it must get. Every packet first passes the
//! single-packet rules (it encodes), so only a rule across packets can refuse it.

use unievent_contract::*;
use unievent_core::{BootId, Certainty, ClockEpochId, ConfigEpochId, ConfigRef, EventCD, StreamId, Unit};
use ByteWitness::{Missing, Overlap};
use ConfigOutcome::{Committed, Failed, PartiallyApplied};
use Violation::*;

/// FPGA-like source: raw packets CRC-covered in the header only, watermarks on a 16-tick lateness bound, one IMU.
static DECL: BackendContract<'static> = BackendContract {
    identity: Identity { stream: StreamId(2), boot: BootId(0xB007), sensor: "GenX320", serial: None, versions: &[] },
    acquisition: Acquisition {
        boundary: Boundary::FpgaOutput,
        format: "EVT21",
        preservation: Preservation::ByteExact,
        aux: &[AuxChannel { id: 1, name: "imu", format: "ICM-42688 FIFO" }],
    },
    observation: Observation {
        counters: &[Counter { id: 1, cause: cause::QUEUE_OVERFLOW, name: "fifo", unit: Unit::Words, bits: 16, saturates: true }],
        blind_spots: &[],
    },
    clock: ClockContract { tick_hz: 1_000_000, epochs: &["reset"], lateness: Some(16), host_stamps: None },
    configuration: &[Facility { name: "bias", confirm: Certainty::Exact, apply: Apply::Interval }],
    resources: Resources { max_rate: None, scratch: &[], bus: "AXI", memory: "DMA ring", max_packet: 4096 },
    integrity: Integrity { raw: Coverage::Header, decoded: Coverage::Packet },
};

/// A saturated reading of the declared FIFO counter.
const FIFO: Evidence = Evidence { counter: 1, cause: cause::QUEUE_OVERFLOW, unit: Unit::Words, value: Some(3), saturated: true, wrapped: false };
static LATE: [EventCD; 1] = [EventCD { x: 0, y: 0, p: 1, t: 99 }];

const OK: Verdict = Verdict::Admitted { lost: None, bytes: None };

fn lost(first: u64, last: u64) -> Verdict {
    Verdict::Admitted { lost: Some((first, last)), bytes: None }
}

fn bytes(w: ByteWitness) -> Verdict {
    Verdict::Admitted { lost: None, bytes: Some(w) }
}

fn no(v: Violation) -> Verdict {
    Verdict::Refused(v)
}

fn conf(t: u64) -> ConfigRef {
    ConfigRef::Confirmed(ConfigEpochId(t))
}

fn trans(t: u64) -> ConfigRef {
    ConfigRef::Transition(ConfigEpochId(t))
}

/// A packet of the declared source in clock epoch 1 under confirmed transaction 1, with no span.
fn pkt(seq: u64, record: Record<'static>) -> Packet<'static> {
    let coverage = if matches!(record, Record::RawPacket(_)) { Coverage::Header } else { Coverage::Packet };
    Packet {
        stream: StreamId(2),
        boot: BootId(0xB007),
        contract: DECL.digest(),
        seq,
        clock_epoch: ClockEpochId(1),
        tick_hz: 1_000_000,
        ticks: None,
        config: conf(1),
        coverage,
        evidence: (&[][..]).into(),
        extensions: Extensions::NONE,
        record,
    }
}

/// Raw words spanning tick `seq`: the span is what admission sees of their ticks.
fn data(seq: u64) -> Packet<'static> {
    Packet { ticks: Some((seq, seq)), ..pkt(seq, Record::RawPacket(b"words")) }
}

fn spanned(seq: u64, lo: u64, hi: u64) -> Packet<'static> {
    Packet { ticks: Some((lo, hi)), ..data(seq) }
}

/// The five raw words read from source byte `offset` on.
fn raw_at(seq: u64, offset: u64) -> Packet<'static> {
    let body: &'static [u8] = Box::leak(Box::new(offset.to_le_bytes()));
    let ext: &'static [Extension] = Box::leak(Box::new([Extension { kind: Extension::SOURCE_OFFSET, critical: false, body }]));
    Packet { extensions: ext.into(), ..data(seq) }
}

fn aux(seq: u64, channel: u16) -> Packet<'static> {
    Packet { ticks: Some((seq, seq)), ..pkt(seq, Record::Aux { channel, data: b"imu" }) }
}

fn heartbeat(seq: u64) -> Packet<'static> {
    pkt(seq, Record::Progress(Progress::Heartbeat))
}

/// A heartbeat that carries a counter reading, so it takes a seq of its own.
fn reading(seq: u64, e: Evidence) -> Packet<'static> {
    let e: &'static [Evidence] = Box::leak(Box::new([e]));
    Packet { evidence: e.into(), ..heartbeat(seq) }
}

fn watermark(seq: u64, tick: u64, lateness: u64) -> Packet<'static> {
    pkt(seq, Record::Progress(Progress::Watermark { tick, lateness }))
}

fn clock(seq: u64, epoch: u64) -> Packet<'static> {
    Packet { clock_epoch: ClockEpochId(epoch), ..pkt(seq, Record::Clock { wrap_bits: 32, reason: unievent_contract::ClockReason::Declared }) }
}

fn epoch(p: Packet<'static>, e: u64) -> Packet<'static> {
    Packet { clock_epoch: ClockEpochId(e), ..p }
}

fn under(p: Packet<'static>, config: ConfigRef) -> Packet<'static> {
    Packet { config, ..p }
}

/// The Config record concluding transaction `t`; `attempted` empty means nothing was written.
fn config(seq: u64, t: u64, outcome: ConfigOutcome, confidence: Certainty, attempted: &'static [u8], confirmed: bool) -> Packet<'static> {
    let c = Config { requested: b"bias=2", validated: attempted, attempted, effective: b"bias=1", outcome, confidence };
    under(pkt(seq, Record::Config(c)), if confirmed { conf(t) } else { trans(t) })
}

/// Encode current packets and explicit legacy header-only inputs, retaining the old admission fixtures.
fn encode_compatible(p: &Packet, out: &mut [u8]) -> Result<usize, WireError> {
    let n = Packet { coverage: Coverage::Packet, ..*p }.encode(out)?;
    if p.coverage == Coverage::Header {
        out[15] = 0;
        out[12] &= !4;
        let crc = Packet::sealing_crc(&out[..n - 4])?;
        out[n - 4..n].copy_from_slice(&crc.to_le_bytes());
    }
    Ok(n)
}

/// Admits `steps` in order on a fresh admission of `decl` and checks every verdict.
fn steps(decl: &BackendContract, steps: &[(Packet<'static>, Verdict)]) {
    let mut a = Admission::new(decl);
    for (i, (p, want)) in steps.iter().enumerate() {
        let mut wire = [0; 512];
        let n = encode_compatible(p, &mut wire).unwrap_or_else(|e| panic!("step {i} is not a valid packet ({e:?}): {p:?}"));
        assert_eq!(Packet::decode(&wire[..n]).unwrap(), *p, "legacy/current packet fields");
        assert_eq!(a.admit(p), *want, "step {i}: {p:?}");
    }
}

/// The same after the opening every trace shares: clock epoch 1 at seq 1, transaction 1 committed at seq 2.
fn after_open(rest: &[(Packet<'static>, Verdict)]) {
    let mut all = vec![(under(clock(1, 1), trans(0)), OK), (config(2, 1, Committed, Certainty::Exact, b"bias=1", true), OK)];
    all.extend_from_slice(rest);
    steps(&DECL, &all);
}

/// Gaps are evidence: every missing seq is named once, a bare heartbeat names the last seq published.
#[test]
fn loss_is_reported_not_refused() {
    after_open(&[
        (data(3), OK),
        (heartbeat(3), OK),
        (data(6), lost(4, 5)),
        (heartbeat(8), lost(7, 8)),
        (data(9), OK),
        (watermark(10, 400, 16), OK),
        (pkt(11, Record::End { last_committed_seq: 10, tail: Tail::Complete }), OK),
    ]);
}

/// A counter reading or a watermark takes a seq of its own, so losing one shows, and none repeats a seq.
#[test]
fn evidence_takes_a_seq() {
    after_open(&[
        (data(3), OK),
        (reading(4, FIFO), OK),
        // The saturated reading at 5 is lost: the next packet names it.
        (data(6), lost(5, 5)),
        (reading(6, FIFO), no(Behind)),
        (watermark(7, 100, 16), OK),
        (watermark(7, 200, 16), no(Behind)),
        (heartbeat(7), OK),
    ]);
}

/// A packet behind the last admitted is refused and leaves the state as it was; the gap it fell into stands.
#[test]
fn reordered_and_repeated() {
    after_open(&[
        (data(3), OK),
        (data(5), lost(4, 4)),
        (data(4), no(Behind)),
        (data(5), no(Behind)),
        (heartbeat(4), no(Behind)),
        (heartbeat(5), OK),
        (data(6), OK),
        // Refused packets are lost to the admitted stream: 7 was refused, 8 names it.
        (Packet { stream: StreamId(3), ..data(7) }, no(Source)),
        (data(8), lost(7, 7)),
    ]);
}

#[test]
fn clock_epochs_in_order() {
    after_open(&[
        (data(3), OK),
        (clock(4, 2), OK),
        (epoch(data(5), 1), no(ClockEpoch)),
        (clock(5, 2), no(ClockEpoch)),
        (epoch(data(5), 3), no(ClockEpoch)),
        (Packet { tick_hz: 2_000_000, ..epoch(data(5), 2) }, no(ClockEpoch)),
        // Epoch 3's Clock record may be in the gap.
        (epoch(data(7), 3), lost(5, 6)),
        (clock(8, 5), no(ClockEpoch)),
        (clock(8, 4), OK),
    ]);
}

#[test]
fn config_transactions_in_order() {
    after_open(&[
        (under(data(3), trans(2)), OK),
        (under(data(4), conf(2)), no(Transaction)),
        (config(4, 2, Committed, Certainty::Exact, b"bias=2", true), OK),
        (under(data(5), trans(2)), no(Transaction)),
        (config(5, 2, Committed, Certainty::Exact, b"bias=2", true), no(Transaction)),
        (under(data(5), conf(2)), OK),
        (under(data(6), trans(4)), no(Transaction)),
        (config(6, 3, PartiallyApplied, Certainty::Bounded, b"bias=3", false), OK),
        (under(data(7), conf(3)), no(Transaction)),
        (under(data(7), trans(3)), OK),
        // Seq 8 is lost: it holds one conclusion, not those of transactions 4 and 5.
        (under(data(9), conf(5)), no(Transaction)),
        (under(data(9), conf(4)), lost(8, 8)),
        (under(data(10), trans(4)), no(Transaction)),
    ]);
}

/// Each lost seq hides at most one record, whatever its kind: Clock records are counted first, then conclusions.
#[test]
fn a_gap_hides_one_record_per_seq() {
    after_open(&[
        (data(3), OK),
        // Seq 4 is lost. It can hold epoch 2's Clock record, not the 99 that epoch 100 needs...
        (epoch(data(5), 100), no(ClockEpoch)),
        // ...nor a Clock record and the conclusion a confirmed transaction 2 assumes.
        (epoch(under(data(5), conf(2)), 2), no(Transaction)),
        // The Clock record fills it, so transaction 2 cannot have concluded there: it is under way.
        (epoch(under(data(5), trans(2)), 2), lost(4, 4)),
        (epoch(under(data(6), trans(3)), 2), no(Transaction)),
        (epoch(config(6, 2, Committed, Certainty::Exact, b"bias=2", true), 2), OK),
    ]);
}

/// A lost conclusion that leaves the reference unchanged (PartiallyApplied): after the gap, transaction 2 is under
/// way or concluded unconfirmed, and what follows either reading is admitted until the stream settles it.
#[test]
fn a_gap_may_hide_an_unconfirmed_conclusion() {
    let gap = [(under(data(3), trans(2)), OK), (under(data(5), trans(2)), lost(4, 4))];
    let then = |rest: &[(Packet<'static>, Verdict)]| after_open(&[&gap[..], rest].concat());
    // It concluded at 4: data under the faulted state goes on, transaction 3 starts at once, and a refusal that
    // wrote nothing cannot confirm the state 2 left.
    then(&[
        (under(data(6), trans(2)), OK),
        (under(data(7), trans(3)), OK),
        (config(8, 3, Failed, Certainty::Bounded, b"", true), no(Transaction)),
        (config(8, 3, Failed, Certainty::Bounded, b"", false), OK),
    ]);
    // It is still under way: its Config record comes.
    then(&[(config(6, 2, Committed, Certainty::Exact, b"bias=2", true), OK)]);
    // A confirmed reference assumes a conclusion the stream has not shown: refused until a gap could hold one.
    then(&[(under(data(6), conf(2)), no(Transaction)), (under(data(6), trans(2)), OK), (under(data(8), conf(2)), lost(7, 7))]);
}

/// `Failed` confirms only a state known unchanged (nothing written, confirmed before) or verified restored (read back).
#[test]
fn failed_confirms_only_a_known_state() {
    let refused = |seq, t, confirmed| config(seq, t, Failed, Certainty::Bounded, b"", confirmed);
    after_open(&[
        (refused(3, 2, true), OK),
        (under(data(4), trans(3)), OK),
        (refused(5, 3, true), OK),
        (config(6, 4, PartiallyApplied, Certainty::Bounded, b"bias=3", false), OK),
        (refused(7, 5, true), no(Transaction)),
        (refused(7, 5, false), OK),
        (config(8, 6, Failed, Certainty::Exact, b"bias=3", true), OK),
        // After a gap: no transaction could conclude between 7 and 8, so the faulted state before 8 is known;
        // between 8 and 10 one could, so the state before 10 is unknown and a refusal may confirm.
        (config(9, 7, PartiallyApplied, Certainty::Bounded, b"bias=3", false), OK),
        (under(data(11), trans(8)), lost(10, 10)),
        (refused(12, 8, true), no(Transaction)),
        (under(data(14), trans(10)), lost(12, 13)),
        (refused(15, 10, true), OK),
    ]);
    // Nothing confirmed yet in the boot: a refusal confirms nothing.
    steps(&DECL, &[(under(clock(1, 1), trans(0)), OK), (refused(2, 1, true), no(Transaction)), (refused(2, 1, false), OK)]);
}

/// A refusal that wrote nothing leaves the state before it: over a known state its header names that state; after a
/// gap that may hide a conclusion, either reading is admitted.
#[test]
fn failed_writing_nothing_names_the_state_before() {
    let refused = |seq, t, confirmed| config(seq, t, Failed, Certainty::Bounded, b"", confirmed);
    after_open(&[(refused(3, 2, false), no(Transaction)), (refused(3, 2, true), OK), (under(data(4), conf(2)), OK)]);
    // Seq 3 may hold transaction 2's conclusion, confirmed or not.
    for confirmed in [false, true] {
        after_open(&[(refused(4, 3, confirmed), lost(3, 3))]);
    }
}

#[test]
fn watermarks_hold() {
    after_open(&[
        (watermark(3, 100, 16), OK),
        (watermark(4, 90, 16), no(Watermark)),
        (watermark(4, 100, 0), no(Watermark)),
        (spanned(4, 95, 120), no(Watermark)),
        (Packet { ticks: None, ..pkt(4, Record::Decoded(LATE[..].into())) }, no(Watermark)),
        // Admission sees raw and aux ticks only through the span, so a source that sends watermarks gives one.
        (Packet { ticks: None, ..data(4) }, no(Watermark)),
        (Packet { ticks: None, ..aux(4, 1) }, no(Watermark)),
        (spanned(4, 100, 120), OK),
        (watermark(5, 100, 16), OK),
        // A new epoch starts with no watermark.
        (clock(6, 2), OK),
        (epoch(spanned(7, 5, 9), 2), OK),
    ]);
    // A source that declares no lateness bound sends no watermark, and its spans stay optional.
    let unbounded = BackendContract { clock: ClockContract { lateness: None, ..DECL.clock }, ..DECL };
    let c = unbounded.digest();
    let mine = |p: Packet<'static>| Packet { contract: c, ..under(p, trans(0)) };
    steps(
        &unbounded,
        &[(mine(clock(1, 1)), OK), (mine(watermark(2, 0, 0)), no(Watermark)), (mine(Packet { ticks: None, ..data(2) }), OK)],
    );
}

/// Events and triggers are judged at a watermark by their own ticks; a span only has to contain them.
#[test]
fn watermark_judges_events_and_triggers_by_their_ticks() {
    static AT_95: [EventCD; 1] = [EventCD { x: 0, y: 0, p: 1, t: 95 }];
    static AT_110: [EventCD; 1] = [EventCD { x: 0, y: 0, p: 1, t: 110 }];
    static EDGE_110: [Trigger; 1] = [Trigger { t: 110, id: 1, value: true }];
    let wide = |seq, record| Packet { ticks: Some((90, 120)), ..pkt(seq, record) };
    after_open(&[
        (watermark(3, 100, 16), OK),
        (wide(4, Record::Decoded(AT_95[..].into())), no(Watermark)),
        (wide(4, Record::Decoded(AT_110[..].into())), OK),
        (wide(5, Record::Trigger(EDGE_110[..].into())), OK),
    ]);
}

/// The digest binds the declaration; each packet is also held to it: counters with their cause and unit, channels.
#[test]
fn readings_and_channels_are_declared() {
    after_open(&[
        (reading(3, Evidence { cause: cause::RECEIVER_DISCARD, ..FIFO }), no(Contract)),
        (reading(3, Evidence { unit: Unit::Events, ..FIFO }), no(Contract)),
        (reading(3, Evidence { counter: 2, ..FIFO }), no(Contract)),
        (reading(3, FIFO), OK),
        (aux(4, 2), no(Contract)),
        (aux(4, 1), OK),
    ]);
}

#[test]
fn source_declaration_and_end() {
    after_open(&[
        (Packet { boot: BootId(1), ..data(3) }, no(Source)),
        (Packet { contract: DECL.digest() ^ 1, ..data(3) }, no(Contract)),
        (Packet { coverage: Coverage::Packet, ..data(3) }, no(CrcCoverage)),
        (data(3), OK),
        (pkt(4, Record::End { last_committed_seq: 2, tail: Tail::Complete }), no(End)),
        (pkt(4, Record::End { last_committed_seq: 3, tail: Tail::Complete }), OK),
        (data(5), no(End)),
        (heartbeat(4), no(End)),
    ]);
}

/// Consecutive source extents witness bytes beside seqs; a RawPacket without one leaves the bytes after it unknown.
#[test]
fn byte_gaps_between_known_extents() {
    after_open(&[
        // A boot's first extent follows byte 0.
        (raw_at(3, 2), bytes(Missing { start: 0, end: 2 })),
        (raw_at(4, 7), OK),
        (raw_at(5, 10), bytes(Overlap { start: 10, end: 12 })),
        (reading(6, FIFO), OK),
        // Seq 7 and bytes 15..20 witness one loss: both are named, neither is added to the other.
        (raw_at(8, 20), Verdict::Admitted { lost: Some((7, 7)), bytes: Some(Missing { start: 15, end: 20 }) }),
        (data(9), OK),
        (raw_at(10, 40), OK),
        (raw_at(11, 50), bytes(Missing { start: 45, end: 50 })),
    ]);
}

/// An extent inside one already admitted overlaps it without moving the end back, so the bytes after it are not
/// taken for lost. A RawPacket without an extent changes neither: its bytes lie past that end, up to the next extent
/// that starts there or later.
#[test]
fn overlap_keeps_the_furthest_end() {
    static WORDS: [u8; 100] = [0; 100];
    let raw = |seq, start, len| Packet { record: Record::RawPacket(&WORDS[..len]), ..raw_at(seq, start) };
    after_open(&[(raw(3, 0, 100), OK), (raw(4, 10, 10), bytes(Overlap { start: 10, end: 100 })), (raw(5, 100, 10), OK)]);
    let unplaced = [(raw(3, 0, 100), OK), (data(4), OK), (raw(5, 10, 10), bytes(Overlap { start: 10, end: 100 }))];
    after_open(&[&unplaced[..], &[(raw(6, 100, 10), OK)][..]].concat());
    // Bytes 100..150 may be seq 4's; once placed, the witness returns.
    after_open(&[&unplaced[..], &[(raw(6, 150, 10), OK), (raw(7, 170, 10), bytes(Missing { start: 160, end: 170 }))][..]].concat());
}

/// The transport holds frames to the declared `max_packet` (4096 bytes, CRC included); the decoder never sees it.
#[test]
fn transport_bounds_the_frame() {
    let frame = |payload: usize| {
        let words: &'static [u8] = Box::leak(vec![0; payload].into_boxed_slice());
        let mut buf = vec![0; 4200];
        let n = encode_compatible(&Packet { record: Record::RawPacket(words), ..data(1) }, &mut buf).unwrap();
        buf.truncate(n);
        buf
    };
    let (largest, over) = (frame(4012), frame(4013));
    assert_eq!((largest.len(), over.len()), (4096, 4097));
    assert!(DECL.resources.fits(largest.len()));
    assert!(!DECL.resources.fits(over.len()));
    assert!(Packet::decode(&over).is_ok());
}
