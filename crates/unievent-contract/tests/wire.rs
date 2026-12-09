//! Wire format v1: every record kind round-trips, every malformed-framing class is refused with its own typed error,
//! encode and decode enforce the same rules, and decoding never panics. Byte layout and per-field checks are in
//! `tests/fixtures.rs`.

use unievent_contract::*;
use unievent_core::count::Count;
use unievent_core::{BootId, Certainty, ClockEpochId, ConfigEpochId, ConfigRef, EventCD, StreamId, Unit};

/// Bitwise CRC-32C, independent of the crate's table.
fn crc32c(b: &[u8]) -> u32 {
    let mut c = !0u32;
    for &x in b {
        c ^= x as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { (c >> 1) ^ 0x82F6_3B78 } else { c >> 1 };
        }
    }
    !c
}

/// Rewrites the trailer of a whole-coverage packet after a test edits it, so the edit reaches the field checks.
fn reseal(b: &mut [u8]) {
    let n = b.len() - 4;
    let c = crc32c(&b[..n]);
    b[n..].copy_from_slice(&c.to_le_bytes());
}

static EVIDENCE: [Evidence; 3] = [
    Evidence { counter: 1, cause: 7, unit: Unit::Packets, value: Some(12), saturated: false, wrapped: true },
    Evidence { counter: 2, cause: 9, unit: Unit::Bytes, value: None, saturated: false, wrapped: false },
    Evidence { counter: 5, cause: 0x8003, unit: Unit::Frames, value: Some(u64::MAX), saturated: true, wrapped: false },
];
// Ticks at both ends of the span `base` declares, which is inclusive.
static EVENTS: [EventCD; 2] = [EventCD { x: 1, y: 2, p: 1, t: 1000 }, EventCD { x: 319, y: 0, p: 0, t: 1999 }];
static TRIGGERS: [Trigger; 1] = [Trigger { t: 1500, id: 1, value: true }];
static RAW: [u8; 3] = [0x11, 0x22, 0x33];
static OFFSET: [u8; 8] = 4096u64.to_le_bytes();
static EXTENSIONS: [Extension; 2] = [
    Extension { kind: 0x7F00, critical: false, body: b"" },
    Extension { kind: Extension::SOURCE_OFFSET, critical: false, body: &OFFSET },
];

fn base(record: Record<'_>) -> Packet<'_> {
    Packet {
        stream: StreamId(2),
        boot: BootId(0xB007),
        contract: 0xD1CE_0000_0000_0001,
        seq: 41,
        clock_epoch: ClockEpochId(3),
        tick_hz: 1_000_000,
        ticks: Some((1000, 1999)),
        config: ConfigRef::Confirmed(ConfigEpochId(5)),
        coverage: Coverage::Packet,
        evidence: EVIDENCE[..].into(),
        extensions: Extensions::NONE,
        record,
    }
}

fn config(outcome: ConfigOutcome, confidence: Certainty, effective: &'static [u8]) -> Record<'static> {
    Record::Config(Config { requested: b"bias=3", validated: b"bias=2", attempted: b"bias=2", effective, outcome, confidence })
}

/// A refusal before any write: `Failed` with nothing attempted, effective values inferred.
fn refused() -> Record<'static> {
    let c = Config { requested: b"bias=9", validated: b"", attempted: b"", effective: b"bias=1", outcome: ConfigOutcome::Failed, confidence: Certainty::Bounded };
    Record::Config(c)
}

fn every_kind() -> Vec<Packet<'static>> {
    let transition = ConfigRef::Transition(ConfigEpochId(5));
    let no_clock = |p| Packet { clock_epoch: ClockEpochId(0), tick_hz: 0, ticks: None, ..p };
    vec![
        base(Record::RawPacket(&RAW)),
        Packet { ticks: None, ..base(Record::RawPacket(&[])) },
        Packet { extensions: EXTENSIONS[..].into(), ..base(Record::RawPacket(&RAW)) },
        Packet { config: ConfigRef::Transition(ConfigEpochId(0)), ..no_clock(base(Record::RawPacket(&RAW))) },
        base(Record::Decoded(EVENTS[..].into())),
        base(Record::Trigger(TRIGGERS[..].into())),
        base(Record::Aux { channel: 1, data: b"" }),
        base(config(ConfigOutcome::Committed, Certainty::Exact, b"bias=2")),
        Packet { config: transition, ..base(config(ConfigOutcome::PartiallyApplied, Certainty::Bounded, b"bias=1")) },
        base(config(ConfigOutcome::Failed, Certainty::Exact, b"bias=1")),
        Packet { config: transition, ..base(config(ConfigOutcome::Failed, Certainty::Bounded, b"bias=1")) },
        base(refused()),
        Packet { config: transition, ..base(refused()) },
        Packet { config: transition, ..base(config(ConfigOutcome::EffectiveUnknown, Certainty::Unknown, b"")) },
        base(Record::Clock { wrap_bits: 34, reason: unievent_contract::ClockReason::Declared }),
        Packet { seq: 0, ticks: None, evidence: (&[][..]).into(), ..base(Record::Progress(Progress::Heartbeat)) },
        base(Record::Progress(Progress::Heartbeat)),
        base(Record::Progress(Progress::Watermark { tick: 1500, lateness: 0 })),
        base(Record::End { last_committed_seq: 40, tail: Tail::Complete }),
        base(Record::End { last_committed_seq: 40, tail: Tail::Uncertain(Count::at_least(Unit::Bytes, 0)) }),
        base(Record::End { last_committed_seq: 40, tail: Tail::Uncertain(Count::between(Unit::Events, 3, 9).unwrap()) }),
    ]
}

/// Sizes the buffer from the encoder's own `TooShort`, fills it with garbage, and encodes.
fn encode(p: &Packet) -> Vec<u8> {
    let n = match p.encode(&mut []) {
        Err(WireError::TooShort { needed }) => needed,
        r => panic!("sizing call returned {r:?}"),
    };
    let mut v = vec![0xAA; n + 3];
    assert_eq!(p.encode(&mut v), Ok(n));
    v.truncate(n);
    v
}

#[test]
fn round_trip_every_record_kind() {
    for p in every_kind() {
        let bytes = encode(&p);
        let q = Packet::decode(&bytes).unwrap_or_else(|e| panic!("{e:?} for {p:?}"));
        assert_eq!(q, p);
        assert_eq!(encode(&q), bytes, "re-encoding the borrowed view changed the bytes");
    }
}

fn valid() -> Vec<u8> {
    encode(&base(Record::RawPacket(&RAW)))
}

#[test]
fn short_buffer() {
    let v = valid();
    assert_eq!(Packet::decode(&[]), Err(WireError::TooShort { needed: 84 }));
    assert_eq!(Packet::decode(&v[..83]), Err(WireError::TooShort { needed: 84 }));
}

#[test]
fn bad_magic() {
    let mut v = valid();
    v[1] ^= 1;
    assert_eq!(Packet::decode(&v), Err(WireError::BadMagic));
}

#[test]
fn unknown_version() {
    let mut v = valid();
    v[4] = 2;
    assert_eq!(Packet::decode(&v), Err(WireError::UnknownVersion(2)));
}

#[test]
fn header_len_mismatch() {
    // Past the buffer (once unaligned), and short of the counters.
    for delta in [16i16, 4, -16] {
        let mut v = valid();
        v[6] = (v[6] as i16 + delta) as u8;
        assert_eq!(Packet::decode(&v), Err(WireError::HeaderLen), "header_len {}", v[6]);
    }
}

#[test]
fn payload_len_mismatch() {
    let v = valid();
    let mut longer = v.clone();
    longer.push(0);
    assert_eq!(Packet::decode(&longer), Err(WireError::PayloadLen), "trailing byte");
    for delta in [1u8, 0xFF] {
        let mut w = v.clone();
        w[8] = w[8].wrapping_add(delta);
        assert_eq!(Packet::decode(&w), Err(WireError::PayloadLen), "payload_len {}", w[8]);
    }
    // Lengths agree with the buffer but not with the payload kind's layout.
    for (kind, len) in [(6u8, 9usize), (2, 17), (3, 17), (4, 7), (7, 8), (8, 31), (5, 19)] {
        let raw = vec![0u8; len];
        let mut w = encode(&base(Record::RawPacket(&raw)));
        w[5] = kind;
        reseal(&mut w);
        assert_eq!(Packet::decode(&w), Err(WireError::PayloadLen), "kind {kind}, {len} bytes");
    }
}

#[test]
fn counter_count_past_the_buffer() {
    let mut v = valid();
    v[14] = 200;
    assert_eq!(Packet::decode(&v), Err(WireError::CounterCount));
}

#[test]
fn crc_mismatch() {
    let v = valid();
    assert!(Packet::decode(&v).is_ok(), "control: the unmodified packet decodes");
    for at in [33, v.len() - 5] {
        let mut w = v.clone();
        w[at] ^= 0x40;
        assert!(matches!(Packet::decode(&w), Err(WireError::Crc { stored, computed }) if stored != computed), "byte {at}");
    }
    // Header coverage leaves the payload to the transport: a payload change passes, a header change does not.
    let mut h = encode(&base(Record::RawPacket(&RAW)));
    h[15] = 0; // Explicit legacy v1.0 packet.
    h[12] &= !4;
    let n = h.len() - 4;
    let header_len = u16::from_le_bytes([h[6], h[7]]) as usize;
    let crc = crc32c(&h[..header_len]);
    h[n..].copy_from_slice(&crc.to_le_bytes());
    let mut w = h.clone();
    let n = w.len();
    w[n - 5] ^= 0x40;
    assert_eq!(Packet::decode(&w).map(|p| p.record), Ok(Record::RawPacket(&[0x11, 0x22, 0x73])));
    let mut w = h;
    w[33] ^= 0x40;
    assert!(matches!(Packet::decode(&w), Err(WireError::Crc { .. })));
}

/// The encoder refuses what the decoder would refuse, rather than write it, and `validate` refuses the same.
#[test]
fn encode_refuses_inconsistent_records() {
    let bad = |p: Packet| {
        let e = p.encode(&mut [0u8; 512]);
        assert_eq!(p.validate(), e.map(|_| ()), "validate disagrees with encode: {p:?}");
        e
    };
    let raw = || base(Record::RawPacket(&RAW));
    assert_eq!(bad(Packet { ticks: Some((5, 4)), ..raw() }), Err(WireError::BadField("ticks")));
    assert_eq!(bad(Packet { tick_hz: 0, ..raw() }), Err(WireError::BadField("clock_epoch")));
    assert_eq!(bad(Packet { seq: 0, ..raw() }), Err(WireError::BadField("seq")));
    assert_eq!(bad(Packet { config: ConfigRef::Confirmed(ConfigEpochId(0)), ..raw() }), Err(WireError::BadField("config")));
    let ev = |counter, cause, value, saturated| Evidence { counter, cause, unit: Unit::Events, value, saturated, wrapped: false };
    // Absent but saturated, cause 0, counter 0, counters out of order.
    let cases: [&[Evidence]; 4] = [
        &[ev(1, 1, None, true)],
        &[ev(1, 0, Some(1), false)],
        &[ev(0, 1, Some(1), false)],
        &[ev(2, 1, Some(1), false), ev(1, 1, Some(1), false)],
    ];
    for evidence in cases {
        assert_eq!(bad(Packet { evidence: evidence.into(), ..raw() }), Err(WireError::BadField("evidence")), "{evidence:?}");
    }
    let too_many: Vec<Evidence> = (1..=256).map(|i| ev(i, 1, Some(0), false)).collect();
    assert_eq!(bad(Packet { evidence: too_many[..].into(), ..raw() }), Err(WireError::BadField("evidence")));
    let ext = |kind, critical, body| [Extension { kind, critical, body }];
    assert_eq!(bad(Packet { extensions: ext(0x7F00, true, b"")[..].into(), ..raw() }), Err(WireError::UnknownCritical(0x7F00)));
    assert_eq!(bad(Packet { extensions: ext(0, false, b"")[..].into(), ..raw() }), Err(WireError::BadField("extension")));
    assert_eq!(bad(Packet { extensions: ext(1, false, b"short")[..].into(), ..raw() }), Err(WireError::BadField("extension")));
    let twice = [EXTENSIONS[1], EXTENSIONS[1]];
    assert_eq!(bad(Packet { extensions: twice[..].into(), ..raw() }), Err(WireError::BadField("extension")));
    let big = vec![0u8; 65_536];
    assert_eq!(bad(Packet { extensions: ext(0x7F00, false, &big)[..].into(), ..raw() }), Err(WireError::BadField("extensions")));
    assert_eq!(bad(base(Record::Aux { channel: 0, data: b"" })), Err(WireError::BadField("channel")));
    let clock = Record::Clock { wrap_bits: 34, reason: unievent_contract::ClockReason::Declared };
    assert_eq!(bad(Packet { coverage: Coverage::Header, ..base(clock) }), Err(WireError::BadField("coverage")));
    let trigger = Record::Trigger(TRIGGERS[..].into());
    assert_eq!(bad(Packet { coverage: Coverage::Header, ..base(trigger) }), Err(WireError::BadField("coverage")));
    assert_eq!(bad(base(Record::Clock { wrap_bits: 65, reason: unievent_contract::ClockReason::Declared })), Err(WireError::BadField("wrap_bits")));
    let no_clock = Packet { clock_epoch: ClockEpochId(0), tick_hz: 0, ticks: None, ..base(clock) };
    assert_eq!(bad(no_clock), Err(WireError::BadField("clock_epoch")));
    assert_eq!(bad(base(config(ConfigOutcome::EffectiveUnknown, Certainty::Exact, b""))), Err(WireError::BadField("confidence")));
    let transition = ConfigRef::Transition(ConfigEpochId(5));
    let unknown_with_values = Packet { config: transition, ..base(config(ConfigOutcome::EffectiveUnknown, Certainty::Unknown, b"x")) };
    assert_eq!(bad(unknown_with_values), Err(WireError::BadField("effective")));
    assert_eq!(bad(base(config(ConfigOutcome::PartiallyApplied, Certainty::Exact, b""))), Err(WireError::BadField("config")));
    // Failed: a read-back confirms; a write without one cannot.
    let failed_unconfirmed = Packet { config: transition, ..base(config(ConfigOutcome::Failed, Certainty::Exact, b"")) };
    assert_eq!(bad(failed_unconfirmed), Err(WireError::BadField("config")));
    assert_eq!(bad(base(config(ConfigOutcome::Failed, Certainty::Bounded, b"bias=1"))), Err(WireError::BadField("config")));
    let end = Record::End { last_committed_seq: 41, tail: Tail::Complete };
    assert_eq!(bad(base(end)), Err(WireError::BadField("last_committed_seq")));
    // A negative tick has no wire form; only the encoder can meet one.
    let negative = [EventCD { t: -1, ..EVENTS[0] }];
    let no_span = Packet { ticks: None, ..base(Record::Decoded(negative[..].into())) };
    assert_eq!(bad(no_span), Err(WireError::BadField("event")));
}

#[test]
fn encode_states_the_size_needed() {
    for p in every_kind() {
        let n = encode(&p).len();
        assert_eq!(p.encode(&mut vec![0; n - 1]), Err(WireError::TooShort { needed: n }));
        assert_eq!(p.encode(&mut vec![0; n]), Ok(n));
        assert_eq!(p.validate(), Ok(()));
    }
}

/// Every truncation, every single-bit flip, resealed multi-byte mutations and random bytes: decode returns a value
/// or an error and never panics; a flipped bit is always caught; an accepted packet re-encodes to its exact bytes.
#[test]
fn decode_is_total() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for p in every_kind() {
        let v = encode(&p);
        for n in 0..v.len() {
            assert!(Packet::decode(&v[..n]).is_err());
        }
        let payload = u16::from_le_bytes([v[6], v[7]]) as usize..v.len() - 4;
        for bit in 0..v.len() * 8 {
            let mut w = v.clone();
            w[bit / 8] ^= 1 << (bit % 8);
            let unprotected = p.coverage == Coverage::Header && payload.contains(&(bit / 8));
            assert!(unprotected || Packet::decode(&w).is_err(), "bit {bit} of {p:?}");
        }
        if p.coverage == Coverage::Packet {
            for _ in 0..2000 {
                let mut w = v.clone();
                for _ in 0..1 + rand() % 3 {
                    let at = rand() as usize % (w.len() - 4);
                    w[at] = rand() as u8;
                }
                reseal(&mut w);
                if let Ok(q) = Packet::decode(&w) {
                    let mut current = w.clone();
                    current[15] = 1; // A valid legacy packet upgrades to the current minor on encoding.
                    current[12] |= 4;
                    reseal(&mut current);
                    assert_eq!(encode(&Packet { coverage: Coverage::Packet, ..q }), current, "accepted a non-canonical packet");
                }
            }
        }
    }
    for _ in 0..20_000 {
        let len = rand() as usize % 160;
        let mut w: Vec<u8> = (0..len).map(|_| rand() as u8).collect();
        if len >= 8 && rand() % 2 == 0 {
            w[..5].copy_from_slice(&[0x89, b'U', b'E', b'P', 1]);
        }
        let _ = Packet::decode(&w);
    }
}

// Computed from the CONTRACT.md walk by a separate program, which also reproduces the previous walk's constant.
const DIGEST: u64 = 0xACD1_1312_8488_3CAF;
/// `MCU` with the sensor `"GenX320 é€𝛑"`: 2-, 3- and 4-byte UTF-8, 11 characters in 17 bytes.
const NON_ASCII: u64 = 0x8806_04C9_692E_F7E0;
/// `MCU` with no lateness bound and no max rate.
const NO_OPTIONS: u64 = 0xCD6B_7B73_D8A8_F2DB;

/// A microcontroller declares itself with no allocation.
static MCU: BackendContract<'static> = BackendContract {
    identity: Identity { stream: StreamId(1), boot: BootId(0), sensor: "GenX320", serial: None, versions: &[("firmware", "0.1.0")] },
    acquisition: Acquisition {
        boundary: Boundary::McuFiltered { ops: &["roi", "hot_pixel_mask"] },
        format: "EVT21",
        preservation: Preservation::Derived,
        aux: &[AuxChannel { id: 1, name: "imu", format: "ICM-42688 FIFO" }],
    },
    observation: Observation {
        counters: &[Counter { id: 1, cause: cause::QUEUE_OVERFLOW, name: "fifo_overflow", unit: Unit::Words, bits: 16, saturates: true }],
        blind_spots: &["losses inside the sensor before its output FIFO"],
    },
    clock: ClockContract { tick_hz: 1_000_000, epochs: &["sensor reset"], lateness: Some(0), host_stamps: None },
    configuration: &[Facility { name: "roi", confirm: Certainty::Exact, apply: Apply::Interval }],
    resources: Resources {
        max_rate: Some((2_000_000, Unit::Events)),
        scratch: &[("roi", 64)],
        bus: "UART",
        memory: "static buffers",
        max_packet: 512,
    },
    integrity: Integrity { raw: Coverage::Packet, decoded: Coverage::Packet },
};

/// The digest follows the walk CONTRACT.md defines (UTF-8 byte lengths, option tags, fixed enum indices), leaves out
/// the fields a host fills at run time and the notes in words, and changes with any other declared field.
#[test]
fn declaration_digest() {
    assert_eq!(MCU.digest(), DIGEST);
    let accented = BackendContract { identity: Identity { sensor: "GenX320 \u{e9}\u{20ac}\u{1d6d1}", ..MCU.identity }, ..MCU };
    assert_eq!(accented.digest(), NON_ASCII);
    let unbounded = BackendContract {
        clock: ClockContract { lateness: None, ..MCU.clock },
        resources: Resources { max_rate: None, ..MCU.resources },
        ..MCU
    };
    assert_eq!(unbounded.digest(), NO_OPTIONS);
    let at_run_time = Identity { stream: StreamId(9), boot: BootId(7), serial: Some("SN-1"), ..MCU.identity };
    assert_eq!(BackendContract { identity: at_run_time, ..MCU }.digest(), DIGEST);
    let reworded = BackendContract {
        observation: Observation { blind_spots: &[], ..MCU.observation },
        clock: ClockContract { epochs: &["reset pin", "watchdog"], host_stamps: Some("PTP on eth0"), ..MCU.clock },
        resources: Resources { memory: "one ring, no copies", ..MCU.resources },
        ..MCU
    };
    assert_eq!(reworded.digest(), DIGEST);
    let wider = [Counter { bits: 32, ..MCU.observation.counters[0] }];
    let changed = BackendContract { observation: Observation { counters: &wider, ..MCU.observation }, ..MCU };
    assert_ne!(changed.digest(), DIGEST);
    let bigger = BackendContract { resources: Resources { max_packet: 1024, ..MCU.resources }, ..MCU };
    assert_ne!(bigger.digest(), DIGEST);
}
