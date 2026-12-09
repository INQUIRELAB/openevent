//! Golden fixtures: one packet per record kind plus one with extensions, written byte by byte from the CONTRACT.md
//! table by a builder that shares no code with the crate. The encoder must produce each fixture file exactly, the
//! decoder must read back its fields, and a missing file fails. Mutations then carry a valid recomputed CRC, so each
//! field check is shown to hold on its own rather than behind the checksum.

use std::path::PathBuf;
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

/// Appends fields little-endian; `at` asserts the offset the table gives for the next field.
struct B(Vec<u8>);

impl B {
    fn at(&mut self, offset: usize) -> &mut Self {
        assert_eq!(self.0.len(), offset, "builder is off the table");
        self
    }
    fn u8(&mut self, v: u8) -> &mut Self {
        self.0.push(v);
        self
    }
    fn u16(&mut self, v: u16) -> &mut Self {
        self.0.extend(v.to_le_bytes());
        self
    }
    fn u32(&mut self, v: u32) -> &mut Self {
        self.0.extend(v.to_le_bytes());
        self
    }
    fn u64(&mut self, v: u64) -> &mut Self {
        self.0.extend(v.to_le_bytes());
        self
    }
    fn bytes(&mut self, v: &[u8]) -> &mut Self {
        self.0.extend(v);
        self
    }
    fn zeros(&mut self, n: usize) -> &mut Self {
        self.0.resize(self.0.len() + n, 0);
        self
    }
}

// Header values wider than 32 bits where the field is u64, so a narrowed write shows.
const STREAM: u32 = 2;
const TICK_HZ: u32 = 1_000_000;
const BOOT: u64 = 0x0102_0304_0506_0708;
const SEQ: u64 = 0x1_0000_0009;
const CLOCK_EPOCH: u64 = 0x3_0000_0003;
const CONFIG: u64 = 0x5_0000_0005;
const TICKS: (u64, u64) = (0x10, 0x1_0000_0020);
const CONTRACT: u64 = 0x0C0D_0E0F_1011_1213;

/// Offset of the first counter entry, the end of the fixed header.
const H: usize = 80;
/// Offset of the payload in the fixtures with one counter and no extension.
const P: usize = H + 16;

/// Fixed header, offsets 0 to 80. `flags`: bit 0 ticks, bit 1 config confirmed, bit 2 CRC covers the payload.
fn header(kind: u8, header_len: u16, payload_len: u32, flags: u16, n: u8) -> B {
    let mut b = B(Vec::new());
    b.at(0).bytes(&[0x89, b'U', b'E', b'P']);
    b.at(4).u8(1).at(5).u8(kind).at(6).u16(header_len).at(8).u32(payload_len).at(12).u16(flags);
    b.at(14).u8(n).at(15).u8(0).at(16).u32(STREAM).at(20).u32(TICK_HZ).at(24).u64(BOOT).at(32).u64(SEQ);
    b.at(40).u64(CLOCK_EPOCH).at(48).u64(CONFIG).at(56).u64(TICKS.0).at(64).u64(TICKS.1).at(72).u64(CONTRACT).at(H);
    b
}

/// Counter entry `i`: value, counter id, cause, unit, flags (bit 0 absent, 1 saturated, 2 wrapped), reserved.
fn counter(b: &mut B, i: usize, value: u64, id: u16, cause: u16, unit: u8, flags: u8) {
    let o = H + 16 * i;
    b.at(o).u64(value).at(o + 8).u16(id).at(o + 10).u16(cause).at(o + 12).u8(unit).at(o + 13).u8(flags);
    b.at(o + 14).u16(0);
}

/// The one counter most fixtures carry: id 1, receiver discard, 12 packets, wrapped.
fn one_counter(b: &mut B) {
    counter(b, 0, 12, 1, 1, 5, 4);
}

/// Appends the trailer over the covered bytes.
fn seal(mut b: B, header_len: usize) -> Vec<u8> {
    let covered = if b.0[12] & 4 != 0 { b.0.len() } else { header_len };
    let c = crc32c(&b.0[..covered]);
    b.u32(c);
    b.0
}

static EV1: [Evidence; 1] = [Evidence { counter: 1, cause: cause::RECEIVER_DISCARD, unit: Unit::Packets, value: Some(12), saturated: false, wrapped: true }];
static EV2: [Evidence; 2] = [
    EV1[0],
    Evidence { counter: 2, cause: 0x8001, unit: Unit::Bytes, value: None, saturated: false, wrapped: false },
];
// Event ticks at both ends of the inclusive span TICKS; trigger ticks inside it.
static EVENTS: [EventCD; 2] = [EventCD { x: 1, y: 2, p: 1, t: TICKS.0 as i64 }, EventCD { x: 319, y: 0, p: 0, t: TICKS.1 as i64 }];
static TRIGGERS: [Trigger; 2] = [Trigger { t: 150, id: 0, value: true }, Trigger { t: 0x1_0000_0000, id: 3, value: false }];
static OFFSET: [u8; 8] = 0x1_0000_0400u64.to_le_bytes();
// The padded body comes first, so the second extension's offset depends on the padding.
static EXTENSIONS: [Extension; 2] = [
    Extension { kind: 0x7F01, critical: false, body: &[0xAA, 0xBB, 0xCC] },
    Extension { kind: Extension::SOURCE_OFFSET, critical: false, body: &OFFSET },
];
/// Raw bytes that also read as an Aux payload (channel 1, no data), so changing the kind alone tests where the source
/// offset may appear.
static RAW8: [u8; 8] = [1, 0, 0, 0, 0, 0, 0, 0];

fn packet(record: Record<'static>) -> Packet<'static> {
    Packet {
        stream: StreamId(STREAM),
        boot: BootId(BOOT),
        contract: CONTRACT,
        seq: SEQ,
        clock_epoch: ClockEpochId(CLOCK_EPOCH),
        tick_hz: TICK_HZ,
        ticks: Some(TICKS),
        config: ConfigRef::Confirmed(ConfigEpochId(CONFIG)),
        coverage: Coverage::Packet,
        evidence: EV1[..].into(),
        extensions: Extensions::NONE,
        record,
    }
}

/// `(file name, bytes from the table, the fields they encode)` for every fixture.
fn fixtures() -> Vec<(&'static str, Vec<u8>, Packet<'static>)> {
    let mut v = Vec::new();

    let mut b = header(1, 112, 3, 7, 2);
    one_counter(&mut b);
    counter(&mut b, 1, 0, 2, 0x8001, 3, 1);
    b.at(112).bytes(&[0x11, 0x22, 0x33]);
    v.push(("raw", seal(b, 112), Packet { evidence: EV2[..].into(), ..packet(Record::RawPacket(&[0x11, 0x22, 0x33])) }));

    let mut b = header(2, 96, 32, 7, 1);
    one_counter(&mut b);
    b.at(P).u16(1).u16(2).u16(1).u16(0).u64(TICKS.0);
    b.at(P + 16).u16(319).u16(0).u16(0).u16(0).u64(TICKS.1);
    v.push(("decoded", seal(b, P), packet(Record::Decoded(EVENTS[..].into()))));

    let mut b = header(3, 96, 32, 7, 1);
    one_counter(&mut b);
    b.at(P).u8(0).u8(1).zeros(6).at(P + 8).u64(150);
    b.at(P + 16).u8(3).u8(0).zeros(6).at(P + 24).u64(0x1_0000_0000);
    v.push(("trigger", seal(b, P), packet(Record::Trigger(TRIGGERS[..].into()))));

    let mut b = header(4, 96, 13, 7, 1);
    one_counter(&mut b);
    b.at(P).u16(2).zeros(6).at(P + 8).bytes(b"imu01");
    v.push(("auxiliary", seal(b, P), packet(Record::Aux { channel: 2, data: b"imu01" })));

    // Partially applied, so the header names transaction CONFIG as a transition (flag bit 1 clear).
    let mut b = header(5, 96, 48, 5, 1);
    one_counter(&mut b);
    b.at(P).u8(2).u8(2).u16(0).at(P + 4).u32(11).u32(7).u32(7).u32(3);
    b.at(P + 20).bytes(b"a=1;b=2;c=3").at(P + 31).bytes(b"a=1;b=2").at(P + 38).bytes(b"a=1;b=2").at(P + 45).bytes(b"a=1");
    let cfg = Config {
        requested: b"a=1;b=2;c=3",
        validated: b"a=1;b=2",
        attempted: b"a=1;b=2",
        effective: b"a=1",
        outcome: ConfigOutcome::PartiallyApplied,
        confidence: Certainty::Bounded,
    };
    v.push(("config", seal(b, P), Packet { config: ConfigRef::Transition(ConfigEpochId(CONFIG)), ..packet(Record::Config(cfg)) }));

    let mut b = header(6, 96, 8, 7, 1);
    one_counter(&mut b);
    b.at(P).u8(34).zeros(7);
    v.push(("clock", seal(b, P), packet(Record::Clock { wrap_bits: 34, reason: unievent_contract::ClockReason::Unknown })));

    let mut b = header(7, 96, 24, 7, 1);
    one_counter(&mut b);
    b.at(P).u8(2).zeros(7).at(P + 8).u64(0x1500).at(P + 16).u64(16);
    v.push(("progress", seal(b, P), packet(Record::Progress(Progress::Watermark { tick: 0x1500, lateness: 16 }))));

    let mut b = header(8, 96, 32, 7, 1);
    one_counter(&mut b);
    b.at(P).u64(SEQ - 1).at(P + 8).u8(2).u8(1).u8(1).zeros(5).at(P + 16).u64(3).at(P + 24).u64(9);
    let tail = Tail::Uncertain(Count::between(Unit::Events, 3, 9).unwrap());
    v.push(("end", seal(b, P), packet(Record::End { last_committed_seq: SEQ - 1, tail })));

    // Header-only coverage, no counters, a source offset and an unknown optional extension with a padded body.
    let mut b = header(1, 112, 8, 3, 0);
    b.at(H).u16(0x7F01).u8(0).u8(0).u32(3).at(H + 8).bytes(&[0xAA, 0xBB, 0xCC]).zeros(5);
    b.at(H + 16).u16(1).u8(0).u8(0).u32(8).at(H + 24).bytes(&OFFSET);
    b.at(112).bytes(&RAW8);
    let p = Packet {
        coverage: Coverage::Header,
        evidence: (&[][..]).into(),
        extensions: EXTENSIONS[..].into(),
        ..packet(Record::RawPacket(&RAW8))
    };
    v.push(("extension", seal(b, 112), p));
    v
}

fn path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures").join(format!("{name}.bin"))
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(path(name)).unwrap_or_else(|e| panic!("required fixture {} is missing: {e}", path(name).display()))
}

fn encode(p: &Packet) -> Vec<u8> {
    let mut v = vec![0xAA; 512];
    let n = p.encode(&mut v).unwrap_or_else(|e| panic!("{e:?} for {p:?}"));
    v.truncate(n);
    v
}

#[test]
fn fixtures_match_the_table() {
    let all = fixtures();
    assert_eq!(all.len(), 9, "eight record kinds and the extension packet");
    for (name, built, p) in all {
        let file = fixture(name);
        assert_eq!(built, file, "{name}.bin differs from the table");
        let mut current = file.clone();
        current[15] = 1;
        current[12] |= 4;
        reseal(&mut current);
        assert_eq!(encode(&Packet { coverage: Coverage::Packet, ..p }), current, "{name}: current encoder");
        let q = Packet::decode(&file).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert_eq!(q, p, "{name}: decoder");
    }
    let file = fixture("extension");
    let ext = Packet::decode(&file).unwrap();
    assert_eq!(ext.source_bytes(), Some(0x1_0000_0400..0x1_0000_0408), "offset + payload_len, end exclusive");
    assert_eq!(ext.extensions.iter().next().map(|e| e.kind), Some(0x7F01), "an unknown optional extension is kept");
}

/// Regenerates `fixtures/` from the table. Run on purpose, after a table change: `cargo test --test fixtures --
/// --ignored write_fixtures`.
#[test]
#[ignore = "writes fixtures/"]
fn write_fixtures() {
    std::fs::create_dir_all(path("x").parent().unwrap()).unwrap();
    for (name, built, _) in fixtures() {
        std::fs::write(path(name), built).unwrap();
    }
}

fn bytes(name: &str) -> Vec<u8> {
    fixtures().into_iter().find(|f| f.0 == name).unwrap().1
}

/// Recomputes the trailer of an edited packet over what its flags say it covers.
fn reseal(w: &mut [u8]) {
    let body = w.len() - 4;
    let header_len = u16::from_le_bytes([w[6], w[7]]) as usize;
    let covered = if w[12] & 4 != 0 { body } else { header_len.min(body) };
    let c = crc32c(&w[..covered]);
    w[body..].copy_from_slice(&c.to_le_bytes());
}

/// A fixture name, byte edits `(offset, bytes)`, and the error the edited packet must give.
type Mutation = (&'static str, &'static [(usize, &'static [u8])], WireError);

/// Clears the ticks flag, the tick rate, the clock epoch and the span: a packet with no clock.
const NO_CLOCK: &[(usize, &[u8])] = &[(12, &[6]), (20, &[0; 4]), (40, &[0; 8]), (56, &[0; 16])];

/// Each edit is well framed and correctly sealed, so only the field check named can refuse it.
#[test]
fn mutations_with_valid_crc() {
    use WireError::{BadField as F, HeaderLen, UnknownCritical};
    const Z8: &[u8] = &[0; 8];
    let cases: &[Mutation] = &[
        ("raw", &[(5, &[9])], F("kind")),
        ("raw", &[(5, &[0])], F("kind")),
        ("raw", &[(13, &[0x80])], F("flags")),
        ("raw", &[(15, &[2])], F("minor_version")),
        ("raw", &[(32, Z8)], F("seq")),
        ("raw", &[(40, Z8)], F("clock_epoch")),
        ("raw", &[(20, &[0; 4])], F("clock_epoch")),
        ("raw", &[(12, &[6])], F("ticks")),
        ("raw", &[(56, &[0x30, 0, 0, 0, 2])], F("ticks")),
        ("raw", &[(48, Z8)], F("config")),
        ("raw", &[(H + 8, &[0, 0])], F("evidence")),
        ("raw", &[(H + 24, &[1, 0])], F("evidence")),
        ("raw", &[(H + 10, &[0, 0])], F("evidence")),
        ("raw", &[(H + 12, &[6])], F("evidence")),
        ("raw", &[(H + 13, &[8])], F("evidence")),
        ("raw", &[(H + 14, &[1])], F("evidence")),
        ("raw", &[(H + 16, &[1])], F("evidence")),
        ("clock", &[(12, &[3])], F("coverage")),
        ("extension", &[(H, &[0, 0])], F("extension")),
        ("extension", &[(H + 2, &[1])], UnknownCritical(0x7F01)),
        ("extension", &[(H + 2, &[2])], F("extension")),
        ("extension", &[(H + 3, &[1])], F("extension")),
        ("extension", &[(H + 20, &[7])], F("extension")),
        ("extension", &[(H + 11, &[1])], F("extension")),
        ("extension", &[(H + 4, &[0xFF])], HeaderLen),
        ("extension", &[(H + 18, &[1])], F("extension")),
        ("decoded", &[(P + 6, &[1])], F("event")),
        ("trigger", &[(P + 1, &[2])], F("trigger")),
        ("trigger", &[(P + 2, &[1])], F("trigger")),
        ("auxiliary", &[(P, &[0, 0])], F("channel")),
        ("auxiliary", &[(P + 2, &[1])], F("reserved")),
        ("config", &[(P, &[0])], F("outcome")),
        ("config", &[(P, &[5])], F("outcome")),
        ("config", &[(P + 1, &[4])], F("confidence")),
        ("config", &[(P + 2, &[1])], F("reserved")),
        ("config", &[(12, &[7])], F("config")),
        ("config", &[(48, Z8)], F("config")),
        ("clock", &[(P, &[0])], F("wrap_bits")),
        ("clock", &[(P, &[65])], F("wrap_bits")),
        ("clock", &[(P + 1, &[1])], F("reserved")),
        ("clock", NO_CLOCK, F("clock_epoch")),
        ("progress", &[(P, &[3])], F("progress")),
        ("progress", &[(P, &[1])], F("progress")),
        ("end", &[(P, &[9])], F("last_committed_seq")),
        ("end", &[(P + 16, &[10])], F("tail")),
        ("end", &[(P + 9, &[0])], F("tail")),
        // One unsigned tick domain: every event and trigger inside the span, a clock behind every timestamp.
        ("decoded", &[(P + 8, &[0x0F])], F("span")),
        ("decoded", &[(P + 24, &[0x21])], F("span")),
        ("decoded", &[(P + 15, &[0x80])], F("event")),
        ("decoded", NO_CLOCK, F("clock")),
        ("trigger", &[(P + 8, &[0x0F])], F("span")),
        ("trigger", NO_CLOCK, F("clock")),
        ("progress", NO_CLOCK, F("clock")),
        // A heartbeat with a counter reading takes a normal seq; only a bare one repeats (0 before any).
        ("progress", &[(P, &[1]), (P + 8, &[0; 16]), (32, Z8)], F("seq")),
        // The source offset belongs to a RawPacket, and its end fits in u64.
        ("extension", &[(5, &[4]), (12, &[7])], F("extension")),
        ("extension", &[(H + 24, &[0xFF; 8])], F("extension")),
        // Failed: a write without a read-back cannot confirm; a read-back must.
        ("config", &[(P, &[3]), (12, &[7])], F("config")),
        ("config", &[(P, &[3]), (P + 1, &[1])], F("config")),
    ];
    for (name, edits, want) in cases {
        let mut w = bytes(name);
        assert!(Packet::decode(&w).is_ok(), "control: {name} decodes unedited");
        for (at, v) in edits.iter() {
            w[*at..*at + v.len()].copy_from_slice(v);
        }
        reseal(&mut w);
        assert_eq!(Packet::decode(&w).map(|_| ()), Err(*want), "{name} {edits:?}");
    }
}

/// Cut at every section boundary and resealed: the framing check for that section answers, never the CRC.
#[test]
fn truncation_at_each_boundary() {
    use WireError::{CounterCount, HeaderLen, PayloadLen, TooShort};
    let cases: &[(&str, &[(usize, WireError)])] = &[
        ("raw", &[(0, TooShort { needed: 84 }), (64, TooShort { needed: 84 }), (H, CounterCount), (H + 16, CounterCount), (H + 32, PayloadLen)]),
        ("extension", &[(H, HeaderLen), (H + 8, HeaderLen), (H + 16, HeaderLen), (H + 24, HeaderLen), (H + 32, PayloadLen)]),
        ("config", &[(H, CounterCount), (P, PayloadLen), (P + 20, PayloadLen), (P + 31, PayloadLen), (P + 45, PayloadLen)]),
    ];
    for (name, cuts) in cases {
        let v = bytes(name);
        for &(at, want) in cuts.iter() {
            let mut w = v[..at].to_vec();
            w.extend(crc32c(&w).to_le_bytes());
            assert_eq!(Packet::decode(&w).map(|_| ()), Err(want), "{name} cut at {at}");
        }
    }
    // Lengths kept consistent with the cut: the kind's layout check answers.
    for name in ["decoded", "trigger", "auxiliary", "config", "clock", "progress", "end"] {
        let v = bytes(name);
        let header_len = u16::from_le_bytes([v[6], v[7]]) as usize;
        let payload_len = u32::from_le_bytes(v[8..12].try_into().unwrap()) as usize;
        let keep = if name == "auxiliary" { 7 } else { payload_len - 1 };
        let mut w = v[..header_len + keep + 4].to_vec();
        w[8..12].copy_from_slice(&(keep as u32).to_le_bytes());
        reseal(&mut w);
        assert_eq!(Packet::decode(&w).map(|_| ()), Err(PayloadLen), "{name} payload of {keep} bytes");
    }
    // An extension area shortened by 8 bytes, header_len kept consistent: the walk no longer fits.
    let v = bytes("extension");
    let mut w = [&v[..H + 24], &v[H + 32..]].concat();
    w[6] = (H + 24) as u8;
    reseal(&mut w);
    assert_eq!(Packet::decode(&w).map(|_| ()), Err(HeaderLen));
    // header_len moved 4 bytes back into the extensions, payload_len to match: no extension ends there.
    let mut w = v.clone();
    w[6] = (H + 28) as u8;
    w[8] = 12;
    reseal(&mut w);
    assert_eq!(Packet::decode(&w).map(|_| ()), Err(HeaderLen));
}
