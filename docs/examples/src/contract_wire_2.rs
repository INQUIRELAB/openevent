//! A source declaration, its digest, and admission of a short stream with a lost packet, a byte gap, a bare
//! heartbeat, an unknown extension and three refusals.

use unievent_contract::{
    cause, Acquisition, Admission, BackendContract, Boundary, ClockContract, ClockReason, Counter, Coverage, Entries, Evidence,
    Extension, Extensions, Identity, Integrity, Observation, Packet, Preservation, Progress, Record, Resources, Tail,
};
use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, StreamId, Unit};

static COUNTERS: [Counter<'static>; 1] =
    [Counter { id: 1, cause: cause::RECEIVER_DISCARD, name: "rx_discards", unit: Unit::Packets, bits: 24, saturates: true }];

static DECLARATION: BackendContract<'static> = BackendContract {
    identity: Identity { stream: StreamId(1), boot: BootId(7), sensor: "demo", serial: None, versions: &[("firmware", "1.0")] },
    acquisition: Acquisition { boundary: Boundary::SensorWords, format: "EVT21", preservation: Preservation::ByteExact, aux: &[] },
    observation: Observation { counters: &COUNTERS, blind_spots: &["receiver discards before the first read"] },
    clock: ClockContract { tick_hz: 1_000_000, epochs: &["sensor reset"], lateness: None, host_stamps: None },
    configuration: &[],
    resources: Resources { max_rate: None, scratch: &[], bus: "none", memory: "owned", max_packet: 4096 },
    integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
};

/// A packet of the declared source at `seq`, in clock epoch 1.
fn packet<'a>(seq: u64, record: Record<'a>, extensions: &'a [Extension<'a>], evidence: &'a [Evidence]) -> Packet<'a> {
    Packet {
        stream: StreamId(1),
        boot: BootId(7),
        contract: DECLARATION.digest(),
        seq,
        clock_epoch: ClockEpochId(1),
        tick_hz: 1_000_000,
        ticks: None,
        config: ConfigRef::Transition(ConfigEpochId(0)),
        coverage: Coverage::Packet,
        evidence: Entries::from(evidence),
        extensions: Extensions::from(extensions),
        record,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut walked = 0usize;
    DECLARATION.walk(&mut |b| walked += b.len());
    println!("declaration digest {:#018x} over {walked} bytes", DECLARATION.digest());

    let words = [0u8; 16];
    let (at0, at40) = (0u64.to_le_bytes(), 40u64.to_le_bytes());
    let from0 = [Extension { kind: Extension::SOURCE_OFFSET, critical: false, body: &at0 }];
    let from40 = [
        Extension { kind: Extension::SOURCE_OFFSET, critical: false, body: &at40 },
        Extension { kind: 0x7F01, critical: false, body: b"note" },
    ];
    let reading = [Evidence { counter: 1, cause: cause::RECEIVER_DISCARD, unit: Unit::Packets, value: Some(3), saturated: false, wrapped: false }];
    let undeclared = [Evidence { counter: 2, ..reading[0] }];
    let tail = Tail::Complete;

    let mut stranger = packet(5, Record::Progress(Progress::Heartbeat), &[], &reading);
    stranger.contract ^= 1;
    let steps: Vec<(&str, Packet)> = vec![
        ("seq 1 Clock opens epoch 1", packet(1, Record::Clock { wrap_bits: 34, reason: ClockReason::Declared }, &[], &[])),
        ("seq 2 RawPacket, bytes 0..16", packet(2, Record::RawPacket(&words), &from0, &[])),
        ("seq 4 RawPacket, bytes 40..56", packet(4, Record::RawPacket(&words), &from40, &[])),
        ("seq 4 bare heartbeat", packet(4, Record::Progress(Progress::Heartbeat), &[], &[])),
        ("seq 4 again, with a reading", packet(4, Record::Progress(Progress::Heartbeat), &[], &reading)),
        ("seq 5 undeclared counter", packet(5, Record::Progress(Progress::Heartbeat), &[], &undeclared)),
        ("seq 5 other declaration", stranger),
        ("seq 5 heartbeat with a reading", packet(5, Record::Progress(Progress::Heartbeat), &[], &reading)),
        ("seq 6 End, last committed 5", packet(6, Record::End { last_committed_seq: 5, tail }, &[], &[])),
        ("seq 7 after End", packet(7, Record::Progress(Progress::Heartbeat), &[], &reading)),
    ];

    let mut admission = Admission::new(&DECLARATION);
    for (what, p) in &steps {
        // Every packet goes through the wire first, as it would arrive from a link.
        let mut wire = vec![0u8; p.wire_len().map_err(|e| format!("{what}: {e:?}"))?];
        p.encode(&mut wire).map_err(|e| format!("{what}: {e:?}"))?;
        let decoded = Packet::decode(&wire).map_err(|e| format!("{what}: {e:?}"))?;
        println!("{what:<32} {:>3} bytes  {:?}", wire.len(), admission.admit(&decoded));
    }
    let s = admission.state();
    println!("state: seq {}, epoch {}, furthest byte {}, ended {}", s.seq, s.epoch, s.end, s.ended);
    println!("a 4096-byte frame fits max_packet: {}, a 4097-byte one: {}", DECLARATION.resources.fits(4096), DECLARATION.resources.fits(4097));
    Ok(())
}
