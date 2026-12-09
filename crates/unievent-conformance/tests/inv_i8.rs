//! I8, exact by default, at a named boundary. An archive meets the preservation it declares. `ByteExact`: the archive
//! is the source's packet stream at the declared acquisition boundary, packet for packet (identity, format, length,
//! order, original bytes, unknown words, redundant time words, partial tails). `EventExact`: every event of every
//! class the boundary carries (CD, triggers, OTHERS), not its bytes: each class in its order, every event with its
//! time, so the order across classes is their time order and events of two classes at one tick are unordered.
//! `Derived` promises neither. Every reduction is opted in by the profile and named, with its count, in each chunk it
//! affects.
//!
//! Today's archives, each held to the preservation it declares: the capture recorder (the bytes `Capture::step`
//! hands to `raw`) at `Boundary::SensorWords` (receiver frames without the end-of-frame marker and the stale bytes
//! after it), compared as one packet on each side; the RAW writer at its own input, an `EventSlice` of CD events;
//! the MCAP recorder (`unievent-record`), packet by packet against the admission log.

use unievent_capture::replay::ReplaySource;
use unievent_capture::Capture;
use unievent_conformance::words::{cd, le, others, sensor, th, trigger, Ev, Events};
use unievent_core::{Geometry, Sink, Timestamp};
use unievent_stream::{EventBatch, SoaSink};
use unievent_evt::{Decoder, Evt21Decoder, EvtFormat, TimeBase, WordOrder};
use unievent_raw::{write_raw, FormatSpec, RawReader};
use unievent_conformance::archive::{declaration, end, heartbeat, make_critical, raw_at, small, wire, Logged, Session};
use unievent_contract::{Preservation, Record, Tail};
use unievent_record::{recover, Body, Mode};
use unievent_conformance::archive::{records, rewrite_messages, signed_json, small as small_chunks, unchunk};
use unievent_record::{crc32, mcap, JsonValue, ReadError, Rec};

// Each native test invocation owns its RAW files, including simultaneous repetitions of this binary.
struct RawScratch(std::path::PathBuf);
impl RawScratch {
    fn new() -> Self {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let dir = std::env::temp_dir().join(format!("event-vision-sdk-i8-{}-{}", std::process::id(), NEXT.fetch_add(1, Relaxed)));
            match std::fs::create_dir(&dir) {
                Ok(()) => return Self(dir),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("creating RAW fixture directory {}: {e}", dir.display()),
            }
        }
    }
}
impl Drop for RawScratch {
    fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
}

/// A packet at the acquisition boundary: its source (stream, boot), source sequence, format, original bytes.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pkt<'a> {
    source: (u32, u64),
    seq: u64,
    format: &'a str,
    bytes: &'a [u8],
}

/// Every event of the EVT 2.1 classes: CD events, triggers `(t, id, rising)`, OTHERS words `(t, subtype, payload)`.
#[derive(Default, Debug, PartialEq)]
struct Classes {
    cd: Vec<Ev>,
    trig: Vec<(Timestamp, u8, bool)>,
    oth: Vec<(Timestamp, u16, u32)>,
}

impl Sink for Classes {
    fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mut mask: u32) {
        while mask != 0 {
            self.cd.push((x0 + mask.trailing_zeros() as u16, y, p, t));
            mask &= mask - 1;
        }
    }
    fn trigger(&mut self, t: Timestamp, id: u8, v: bool) {
        self.trig.push((t, id, v));
    }
    fn others(&mut self, t: Timestamp, sub: u16, payload: u32) {
        self.oth.push((t, sub, payload));
    }
    fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
    fn flush(&mut self) {}
}

/// The model, ByteExact.
fn byte_exact(source: &[Pkt], archive: &[Pkt]) -> bool {
    archive == source
}

/// The model, EventExact.
fn event_exact(source: &Classes, archive: &Classes) -> bool {
    archive == source
}

/// The model, reductions: every reduction applied, `(name, chunk, count)`, is opted in by the profile and named with
/// its count in the chunk it affected.
fn reductions_declared(applied: &[(&str, u64, u64)], profile: &[&str], chunks: &[(u64, &str, u64)]) -> bool {
    applied.iter().all(|&(name, chunk, n)| profile.contains(&name) && chunks.contains(&(chunk, name, n)))
}

/// The events of every class in EVT 2.1 packets, in sensor time.
fn classes(packets: &[Pkt]) -> Classes {
    let mut d = Evt21Decoder::new().with_time_base(TimeBase::Absolute);
    let mut c = Classes::default();
    for p in packets {
        d.decode(p.bytes, &mut c);
    }
    d.finish(&mut c);
    c
}

/// Today's archive and its source as one packet each.
fn one(bytes: &[u8]) -> [Pkt<'_>; 1] {
    [Pkt { source: (1, 1), seq: 1, format: "EVT21", bytes }]
}

/// A redundant TIME_HIGH, a reserved-type word, a trigger and an OTHERS word, CD events, then a 1-byte partial tail.
fn source() -> Vec<u8> {
    let mut b = le(&[th(0), th(0), 0x3000_0000_0000_0000, cd(32, 5, 1, 3, 0b101), trigger(9, 1, true), th(64), others(70, 0x14, 7), cd(64, 6, 0, 80, 1)]);
    b.push(0xAB);
    b
}

// ---- planted defects ----

#[test]
fn plant_i8_derived_claims_byte_exact() {
    let src = source();
    let mut reencoded = le(&[th(0), cd(32, 5, 1, 3, 0b101), trigger(9, 1, true), th(64), others(70, 0x14, 7), cd(64, 6, 0, 80, 1)]);
    assert!(!byte_exact(&one(&src), &one(&reencoded)));
    assert!(event_exact(&classes(&one(&src)), &classes(&one(&reencoded))));
    reencoded.truncate(reencoded.len() - 8); // and one that loses an event
    assert!(!event_exact(&classes(&one(&src)), &classes(&one(&reencoded))));
}

#[test]
fn plant_i8_partial_tail_dropped() {
    let src = source();
    assert!(!byte_exact(&one(&src), &one(&src[..src.len() - 1])));
}

#[test]
fn plant_i8_packet_boundaries_lost() {
    // The same bytes, but two source packets archived as one: identity and lengths are gone.
    let src = source();
    let (a, b) = src.split_at(16);
    let packets = [one(a)[0], Pkt { seq: 2, ..one(b)[0] }];
    assert!(!byte_exact(&packets, &one(&src)));
    assert!(byte_exact(&packets, &packets));
}

#[test]
fn plant_i8_source_replaced() {
    // The same bytes and sequence from the source's next boot: a restart is not the stream it replaced.
    let src = source();
    let rebooted = [Pkt { source: (1, 2), ..one(&src)[0] }];
    assert!(!byte_exact(&one(&src), &rebooted));
}

#[test]
fn plant_i8_event_exact_drops_trigger() {
    let src = source();
    let no_trigger = le(&[th(0), cd(32, 5, 1, 3, 0b101), th(64), others(70, 0x14, 7), cd(64, 6, 0, 80, 1)]);
    assert!(!event_exact(&classes(&one(&src)), &classes(&one(&no_trigger))));
}

#[test]
fn plant_i8_event_exact_drops_others() {
    let src = source();
    let no_others = le(&[th(0), cd(32, 5, 1, 3, 0b101), trigger(9, 1, true), th(64), cd(64, 6, 0, 80, 1)]);
    assert!(!event_exact(&classes(&one(&src)), &classes(&one(&no_others))));
}

#[test]
fn plant_i8_unnamed_reduction() {
    let profile = ["roi"];
    assert!(!reductions_declared(&[("roi", 3, 120)], &profile, &[]));
    assert!(!reductions_declared(&[("roi", 3, 120)], &profile, &[(3, "roi", 100)]));
    assert!(!reductions_declared(&[("roi", 3, 120)], &profile, &[(4, "roi", 120)]));
    assert!(reductions_declared(&[("roi", 3, 120)], &profile, &[(3, "roi", 120)]));
}

#[test]
fn plant_i8_reduction_not_opted_in() {
    assert!(!reductions_declared(&[("roi", 3, 120)], &[], &[(3, "roi", 120)]));
}

// ---- today's code: the RAW writer, EventExact at its CD-event input ----

#[test]
fn today_i8_raw_writer_event_exact() {
    let g = Geometry::new(320, 320);
    let mut input = EventBatch::new(g);
    let expected = vec![(32, 5, 1, 3), (34, 5, 1, 3), (64, 6, 0, 80)];
    for &(x, y, p, t) in &expected {
        input.push(x, y, p, t);
    }
    let scratch = RawScratch::new();
    let path = scratch.0.join("i8_event_exact.raw");
    let spec = FormatSpec { format: EvtFormat::Evt21, geometry: Some(g), word_order: WordOrder::Native };
    write_raw(&path, &spec, &input.as_slice(), &[]).unwrap();
    // Read back as any reader would: through the format and geometry its header declares.
    let mut archive = Classes::default();
    RawReader::new(&std::fs::read(&path).unwrap()[..], TimeBase::Absolute).unwrap().decode_all(&mut archive).unwrap();
    let cd = expected;
    assert!(event_exact(&Classes { cd, ..Classes::default() }, &archive), "input {} CD events, archive {archive:?}", input.len());
    let file = std::fs::read(&path).unwrap();
    let body = file.split_inclusive(|b| *b == b'\n').take_while(|line| line.first() == Some(&b'%')).map(|line| line.len()).sum::<usize>();
    let words = le(&[0x8000_0000_0000_0000, 0x10C1_0005_0000_0005, 0x8000_0001_0000_0000, 0x0402_0006_0000_0001]);
    assert_eq!(&file[body..], words, "RAW writer payload must match independent EVT2.1 words");
}

// ---- today's code: the capture recorder, ByteExact at the sensor words ----

/// Replays `payload` in frames of `words` words and returns the bytes handed to the recorder.
fn capture_archive(payload: &[u8], words: usize) -> Vec<u8> {
    let mut src = ReplaySource::new(payload, 7, words);
    src.min_words = words;
    let mut cap = Capture::new(src);
    let mut archive = Vec::new();
    while cap.step(&mut Events::default(), &mut |b: &[u8]| archive.extend_from_slice(b)).unwrap().is_some() {}
    archive
}

/// A sensor stream with words no decoder delivers (CD before the first TIME_HIGH, a reserved type, a pixel outside
/// 320 x 320, a trigger, an OTHERS word), a duplicated word, and 70 repeats of a TIME_HIGH: a whole 64-word frame
/// with no CD event, of redundant time words only.
fn odd_payload() -> Vec<u64> {
    let (mut words, _) = sensor(64, 300, 3);
    words.insert(0, cd(0, 1, 1, 0, 1));
    for (at, w) in [(40, 0x3000_0000_0000_0000), (80, cd(320, 2, 0, 0, 1)), (120, trigger(0, 2, false)), (160, others(0, 0x14, 9))] {
        words.insert(at, w);
    }
    words.insert(100, words[100]);
    let time = *words[..200].iter().rev().find(|w| *w >> 60 == 0x8).unwrap();
    words.splice(200..200, [time; 70]);
    words
}

#[test]
fn today_i8_capture_archive_keeps_undecodable_words() {
    let payload = le(&odd_payload());
    let archive = capture_archive(&payload, 64);
    assert!(byte_exact(&one(&payload), &one(&archive)), "undecodable words: payload {} B, archive {} B", payload.len(), archive.len());
}

#[test]
fn today_i8_capture_archive_keeps_partial_tail() {
    let mut payload = le(&odd_payload());
    payload.extend_from_slice(&[0xAB, 0xCD, 0xEF]);
    let archive = capture_archive(&payload, 64);
    assert!(byte_exact(&one(&payload), &one(&archive)), "3-byte tail: payload {} B, archive {} B", payload.len(), archive.len());
}

#[test]
fn today_i8_capture_archive_after_false_marker() {
    // An OTHERS word matching the marker mask at word 10 of a 64-word frame; the frame's data continues after it.
    let mut words = odd_payload();
    words.insert(10, 0xE000_0019_0000_0000);
    let payload = le(&words);
    let archive = capture_archive(&payload, 64);
    assert!(byte_exact(&one(&payload), &one(&archive)), "false marker at word 10: payload {} B, archive {} B", payload.len(), archive.len());
}

// ---- today's code: the MCAP recorder, ByteExact packet by packet ----

/// Admits and records two streams, two boots of stream 1, RawPackets with every tail length, misaligned source
/// offsets, empty and short payloads, an odd-length unknown non-critical extension, a seq gap, bare heartbeats, End
/// records, and refused frames (an unknown critical extension, a repeated seq, a non-packet, a damaged CRC).
fn archive_run() -> (Vec<u8>, Vec<Logged>, Vec<Result<unievent_contract::Verdict, unievent_contract::WireError>>) {
    let decls = [declaration(1, 7, false), declaration(1, 3, true), declaration(2, 1, true)];
    let mut s = Session::open(small(2048), &decls);
    let mut verdicts = Vec::new();
    let stream = le(&odd_payload());
    let (mut off, mut seq) = (0usize, [0u64; 3]);
    for (i, len) in [0usize, 1, 5, 8, 13, 63, 64, 101, 250, 7, 2, 900, 3, 4, 6].into_iter().enumerate() {
        let k = [0, 2, 1][i % 3];
        seq[k] += if i == 9 { 2 } else { 1 };
        let p = &stream[off % 4096..off % 4096 + len];
        let f = match i {
            4 => wire(&decls[k], seq[k], Record::RawPacket(p), &[(0x7001, false, &b"odd"[..])]),
            _ => raw_at(&decls[k], seq[k], p, off as u64 + 3),
        };
        verdicts.push(s.deliver(decls[k].identity.stream.0, &f));
        if i % 4 == 0 {
            verdicts.push(s.deliver(decls[k].identity.stream.0, &heartbeat(&decls[k], seq[k])));
        }
        off += len;
    }
    let mut critical = wire(&decls[0], seq[0] + 1, Record::RawPacket(&stream[..16]), &[(0x7002, false, &[1u8; 8][..])]);
    make_critical(&mut critical);
    verdicts.push(s.deliver(1, &critical));
    verdicts.push(s.deliver(1, &raw_at(&decls[0], seq[0], &stream[..16], 0)));
    verdicts.push(s.deliver(2, b"not a packet"));
    let mut bad = raw_at(&decls[2], seq[2] + 1, &stream[..24], 0);
    bad[30] ^= 1;
    verdicts.push(s.deliver(2, &bad));
    for (k, d) in decls.iter().enumerate() {
        verdicts.push(s.deliver(d.identity.stream.0, &end(d, seq[k] + 1, seq[k], Tail::Complete)));
    }
    let log = std::mem::take(&mut s.log);
    (s.close(), log, verdicts)
}

/// Records as packets of the model, with their ord, arrival stamp and refusal code (a refused frame has no
/// trusted identity).
type Row = (u64, u64, Option<u16>, Vec<u8>);

fn as_pkts(rows: &[Row]) -> Vec<(u64, u64, Option<u16>, Pkt<'_>)> {
    let id = |b: &[u8]| (u32::from_le_bytes(b[16..20].try_into().unwrap()), u64::from_le_bytes(b[24..32].try_into().unwrap()), u64::from_le_bytes(b[32..40].try_into().unwrap()));
    rows.iter()
        .map(|(o, t, code, b)| {
            let (s, boot, seq) = if code.is_some() || b.len() < 84 { (0, 0, 0) } else { id(b) };
            (*o, *t, *code, Pkt { source: (s, boot), seq, format: "EVT21", bytes: b })
        })
        .collect()
}

fn decls() -> [unievent_contract::BackendContract<'static>; 3] {
    [declaration(1, 7, false), declaration(1, 3, true), declaration(2, 1, true)]
}

#[test]
fn today_i8_archive_packet_identity() {
    let (file, log, verdicts) = archive_run();
    use unievent_contract::{Verdict, Violation, WireError};
    let admission_truth = verdicts.len() == 26 && verdicts.iter().enumerate().all(|(i, v)| match (i, v) {
        (12, Ok(Verdict::Admitted { lost: Some((4, 4)), .. })) => true,
        (19, Err(WireError::UnknownCritical(0x7002))) => true,
        (20, Ok(Verdict::Refused(Violation::Behind))) => true,
        (21, Err(WireError::TooShort { needed: 84 })) => true,
        (22, Err(WireError::Crc { .. })) => true,
        (12 | 19..=22, _) => false,
        (_, Ok(Verdict::Admitted { lost: None, .. })) => true,
        _ => false,
    });
    assert!(admission_truth, "archive inputs must have their independent admission verdicts: {verdicts:?}");
    let want: Vec<Row> = log.iter().map(|l| (l.ord, l.arrival_ns, l.refused, l.bytes.clone())).collect();
    for mode in [Mode::Strict, Mode::PointInTime, Mode::Salvage] {
        let got: Vec<Row> = recover(&file, mode, &decls(), &[])
            .map(|r| {
                r.records
                    .into_iter()
                    .filter_map(|r| match r.body {
                        Body::Packet { bytes, .. } => Some((r.ord, r.arrival_ns, None, bytes)),
                        Body::Refused { code, frame, .. } => Some((r.ord, r.arrival_ns, Some(code), frame)),
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        let (a, b) = (as_pkts(&got), as_pkts(&want));
        let same = a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| (x.0, x.1, x.2) == (y.0, y.1, y.2) && byte_exact(&[x.3], &[y.3]));
        assert!(same, "{mode:?}: archive {} records, admission log {}", a.len(), b.len());
    }
    let golden = include_bytes!("../fixtures/archive_v1.mcap");
    let header = |bytes: &[u8]| records(bytes).into_iter().find(|r| r.1 == mcap::HEADER).map(|(a, _, b)| bytes[a..b].to_vec()).unwrap();
    assert_eq!(header(&file), header(golden), "golden MCAP header changed");
    let normalize = |bytes: &[u8]| {
        let mut r = recover(bytes, Mode::Strict, &decls(), &[]).expect("golden MCAP must remain strictly readable").records;
        for rec in &mut r {
            if let Body::Meta { name, map } = &mut rec.body {
                if name == "event_vision_sdk.session" {
                    // The storage probe measures wall time. Its rate and the checksum binding it vary per run.
                    let mut storage: JsonValue = map["storage"].parse().unwrap();
                    storage["rate"] = JsonValue::String("measured".into());
                    map.insert("storage".into(), storage.to_string());
                    map.remove("crc32c");
                }
            }
        }
        r
    };
    let (got, want) = (normalize(&file), normalize(golden));
    assert!(got == want, "golden MCAP records changed: {:?}", got.iter().zip(&want).find(|(a, b)| a != b));
}

/// The model, declared preservation: an archive meets what its writer declares.
fn meets(declared: Preservation, source: &[Pkt], archive: &[Pkt]) -> bool {
    match declared {
        Preservation::ByteExact => byte_exact(source, archive),
        Preservation::EventExact => event_exact(&classes(source), &classes(archive)),
        Preservation::Derived => true,
    }
}

#[test]
fn today_i8_writers_declare_preservation() {
    // the RAW writer, at its CD-event input: the words it writes after its header (a repeated TIME_HIGH is lost)
    let src = le(&[th(0), th(0), cd(32, 5, 1, 3, 0b101), th(64), cd(64, 6, 0, 80, 1)]);
    let g = Geometry::new(320, 320);
    let mut input = EventBatch::new(g);
    let mut d = Evt21Decoder::new().with_time_base(TimeBase::Absolute);
    d.decode(&src, &mut SoaSink::new(&mut input));
    d.finish(&mut SoaSink::new(&mut input));
    let scratch = RawScratch::new();
    let path = scratch.0.join("i8_declared.raw");
    let spec = FormatSpec { format: EvtFormat::Evt21, geometry: Some(g), word_order: WordOrder::Native };
    write_raw(&path, &spec, &input.as_slice(), &[]).unwrap();
    let raw = std::fs::read(&path).unwrap();
    let mut at = 0;
    while raw.get(at) == Some(&b'%') {
        at += raw[at..].iter().position(|&b| b == b'\n').map_or(raw.len() - at, |n| n + 1);
    }
    let body = &raw[at..];
    // the capture recorder, at the sensor words
    let mut payload = le(&odd_payload());
    payload.extend_from_slice(&[0xAB, 0xCD, 0xEF]);
    let captured = capture_archive(&payload, 64);
    let writers = [
        ("raw", unievent_raw::WRITER_PRESERVATION, one(&src), one(body)),
        ("capture", unievent_capture::RECORDER_PRESERVATION, one(&payload), one(&captured)),
    ];
    for (writer, declared, a, b) in writers {
        assert!(meets(declared, &a, &b), "{writer} declares {declared:?}, its archive does not meet it");
    }
    assert_eq!(unievent_raw::WRITER_PRESERVATION, Preservation::EventExact, "RAW preservation level");
    assert_eq!(unievent_capture::RECORDER_PRESERVATION, Preservation::ByteExact, "capture preservation level");
    assert_eq!(unievent_record::PRESERVATION, Preservation::ByteExact, "MCAP preservation level");
    // the MCAP recorder names its declaration in the file, and its archive meets it (today_i8_archive_packet_identity)
    let (file, _, _) = archive_run();
    let named = recover(&file, Mode::PointInTime, &[], &[]).ok().and_then(|r| {
        r.records.into_iter().find_map(|r| match r.body {
            Body::Meta { name, map } if name == "event_vision_sdk.session" => Some(map["preservation"].clone()),
            _ => None,
        })
    });
    assert_eq!(named, Some(format!("{:?}", unievent_record::PRESERVATION)), "the MCAP recorder's file names no preservation");
}

// ---- today's code: the partial word after an ambiguous marker ----

#[test]
fn today_i8_partial_suffix_after_marker() {
    // A TIME_HIGH, a marker-looking OTHERS word, then 3 bytes of a word: no stale data, so the bytes are the frame's
    // own and undecided, and the archive keeps them.
    let mut payload = le(&[th(64), 0xE000_0019_0000_0000]);
    payload.extend_from_slice(&[0xAB, 0xCD, 0xEF]);
    let archive = capture_archive(&payload, 2);
    let mut d = Evt21Decoder::new();
    d.decode_frame(&payload, &mut Events::default());
    let undecided = d.counters().marker_unresolved_bytes;
    assert!(byte_exact(&one(&payload), &one(&archive)) && undecided == 3, "partial word after a marker: payload {} B, archive {} B, undecided {undecided} B", payload.len(), archive.len());
}

// ---- today's code: strict checks the summary ----

fn archive_decls() -> [unievent_contract::BackendContract<'static>; 3] {
    [declaration(1, 7, false), declaration(1, 3, true), declaration(2, 1, true)]
}

#[test]
fn today_i8_strict_checks_summary() {
    let (f, _, _) = archive_run();
    let decls = archive_decls();
    let recs = records(&f);
    let footer = f.len() - 37;
    let de = recs.iter().find(|r| r.1 == mcap::DATA_END).unwrap().0;
    let first = |op: u8, after: usize| recs.iter().find(|r| r.1 == op && r.0 > after).unwrap().0;
    let resign = |g: &mut Vec<u8>| {
        let crc = crc32(&g[de + 13..footer + 25]);
        g[footer + 25..footer + 29].copy_from_slice(&crc.to_le_bytes());
        let crc = crc32(&g[..de]);
        g[de + 9..de + 13].copy_from_slice(&crc.to_le_bytes());
    };
    let edit = |at: usize, resigned: bool| {
        let mut g = f.clone();
        g[at] ^= 1;
        if resigned {
            resign(&mut g);
        }
        g
    };
    let (st, ci, mi) = (first(mcap::STATISTICS, de), first(mcap::CHUNK_INDEX, de), first(mcap::MESSAGE_INDEX, 0));
    // a chunk and its Chunk Index stating the same wrong start time
    let chunk = first(mcap::CHUNK, 0);
    let mut times = f.clone();
    for at in [chunk + 9, ci + 9] {
        let t = u64::from_le_bytes(times[at..at + 8].try_into().unwrap()) - 1;
        times[at..at + 8].copy_from_slice(&t.to_le_bytes());
    }
    resign(&mut times);
    // the second Message Index after a chunk
    let mi2 = recs.windows(3).find(|w| w[0].1 == mcap::CHUNK && w[1].1 == mcap::MESSAGE_INDEX && w[2].1 == mcap::MESSAGE_INDEX).unwrap()[2].0;
    // `closed` counting no records, its chunk rebuilt uncompressed: the defect is at that message, not its chunk
    let closed = rewrite_messages(&f, &mut |data| {
        let v: JsonValue = std::str::from_utf8(data).ok()?.parse().ok()?;
        let text = format!(r#"{{"t":"closed","ord":{},"time_ns":{},"counts":{{}},"last_sync_index":{},"reason":"stop""#, v["ord"], v["time_ns"], v["last_sync_index"]);
        (v["t"] == "closed").then(|| signed_json(&text))
    });
    let closed_at = records(&closed)
        .into_iter()
        .filter(|r| r.1 == mcap::CHUNK)
        .find_map(|(at, _, end)| {
            // an uncompressed chunk's records start after its 40-byte header
            let (from, mut i) = (at + 9 + 40, 0);
            while let Some((op, b, e)) = mcap::record_at(&closed[from..end], i) {
                if op == mcap::MESSAGE && b[22..].starts_with(br#"{"t":"closed""#) {
                    return Some(from + i);
                }
                i = e;
            }
            None
        })
        .unwrap();
    let cases = [
        ("footer summary crc", edit(footer + 25, false), footer),
        ("statistics message count", edit(st + 9, true), st),
        ("chunk index offset", edit(ci + 9 + 16, true), ci),
        ("message index entry offset", edit(mi + 9 + 14, true), mi),
        ("chunk and chunk index times", times, chunk),
        ("second message index entry offset", edit(mi2 + 9 + 14, true), mi2),
        ("closed counts, in an uncompressed chunk", closed, closed_at),
    ];
    let base = recover(&f, Mode::Strict, &decls, &[]).map(|r| r.records.len());
    let wrong: Vec<String> = cases
        .iter()
        .filter_map(|(what, g, at)| match recover(g, Mode::Strict, &decls, &[]) {
            Err(ReadError::Strict { offset, .. }) if offset == *at as u64 => None,
            other => Some(format!("{what} at {at}: {:?}", other.map(|r| r.records.len()))),
        })
        .collect();
    assert!(base.is_ok() && wrong.is_empty(), "strict on the closed file: {base:?}; damaged summaries it missed: {wrong:?}");
}

// ---- today's code: salvage finds every record the profile writes ----

/// `f` with each chunk's records compressed as one zstd frame (a tool's recompression).
fn compress_chunks(f: &[u8]) -> Vec<u8> {
    let mut out = f[..8].to_vec();
    for (at, op, end) in records(f) {
        if op != mcap::CHUNK {
            out.extend_from_slice(&f[at..end]);
            continue;
        }
        let mut c = mcap::Cur::new(&f[at + 9..end]);
        let (start, stop, size, crc) = (c.u64().unwrap(), c.u64().unwrap(), c.u64().unwrap(), c.u32().unwrap());
        let _ = c.str();
        let n = c.u64().unwrap() as usize;
        let z = zstd::bulk::compress(c.take(n).unwrap(), 1).unwrap();
        let mut b = mcap::Body::default();
        b.u64(start).u64(stop).u64(size).u32(crc).str("zstd").u64(z.len() as u64).raw(&z);
        out.extend_from_slice(&b.record(mcap::CHUNK));
    }
    out
}

#[test]
fn today_i8_salvage_finds_every_record() {
    let same = |all: &[Rec], r: &Rec| all.iter().any(|a| (a.ord, &a.topic, a.arrival_ns, &a.body) == (r.ord, &r.topic, r.arrival_ns, &r.body));
    // (1) records moved out of their chunks to top level; one message in the middle damaged
    let decls = archive_decls();
    let (f, _, _) = archive_run();
    let all = recover(&f, Mode::PointInTime, &decls, &[]).unwrap().records;
    let u = unchunk(&f);
    let msgs: Vec<usize> = records(&u).iter().filter(|r| r.1 == mcap::MESSAGE).map(|r| r.0).collect();
    let mut g = u.clone();
    g[msgs[msgs.len() / 2] + 9 + 22 + 30] ^= 0x10;
    let top = recover(&g, Mode::Salvage, &decls, &[]).map(|r| r.records).unwrap_or_default();
    let top_ok = top.len() + 1 == all.len() && top.iter().all(|r| same(&all, r));
    // (2) one zstd chunk of several blocks, cut inside it
    let d = [declaration(1, 2, true)];
    let mut s = Session::open(small_chunks(4 << 20), &d);
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for seq in 1..=200u64 {
        let noise: Vec<u8> = (0..2000)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect();
        let _ = s.deliver(1, &raw_at(&d[0], seq, &noise, 0));
    }
    let z = compress_chunks(&s.close());
    let whole = recover(&z, Mode::PointInTime, &d, &[]).unwrap().records;
    let chunk = records(&z).into_iter().find(|r| r.1 == mcap::CHUNK).unwrap();
    let cut = &z[..chunk.0 + (chunk.2 - chunk.0) * 7 / 10];
    let (pit, salvage) = (recover(cut, Mode::PointInTime, &d, &[]).unwrap().records, recover(cut, Mode::Salvage, &d, &[]).unwrap().records);
    let cut_ok = salvage.len() > pit.len() + 50 && salvage.iter().all(|r| same(&whole, r));
    assert!(top_ok && cut_ok, "salvage: top-level messages {} of {} (one damaged); cut zstd chunk {} records, point_in_time {}", top.len(), all.len(), salvage.len(), pit.len());
}

// ---- acceptance (framing_damage): seeded values in every length no CRC covers ----

#[test]
fn today_i8_framing_damage() {
    let decls = archive_decls();
    let (f, _, _) = archive_run();
    let clean = recover(&f, Mode::PointInTime, &decls, &[]).unwrap();
    assert!(clean.closed && clean.k > 20 && clean.records.len() > 20 && clean.boots.len() == 3, "framing baseline must contain a closed recording of three boots");
    let all: std::collections::BTreeMap<u64, Rec> = clean.records.into_iter().map(|r| (r.ord, r)).collect();
    // A damaged late chunk cannot erase the trusted records in earlier chunks.
    let last = records(&f).into_iter().filter(|r| r.1 == mcap::CHUNK).last().unwrap().0;
    let mut late = f.clone();
    late[last + 1..last + 9].copy_from_slice(&u64::MAX.to_le_bytes());
    for mode in [Mode::PointInTime, Mode::Salvage] {
        let recovered = recover(&late, mode, &decls, &[]).unwrap();
        assert!(recovered.records.len() > 10 && recovered.records.iter().all(|r| all.get(&r.ord) == Some(r)), "framing damage must retain the trusted prefix in {mode:?}");
    }
    // each top-level record length, and each length inside a chunk (the chunk CRC covers those; the partial-chunk
    // read of salvage does not)
    let mut lens: Vec<usize> = Vec::new();
    for (at, op, end) in records(&f) {
        lens.push(at + 1);
        if op == mcap::CHUNK {
            let mut i = at + 9 + 8 + 8 + 8 + 4 + 4 + 8;
            while let Some((_, _, e)) = mcap::record_at(&f[..end], i) {
                lens.push(i + 1);
                i = e;
            }
        }
    }
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut bad = Vec::new();
    for case in 0..10_000 {
        let at = lens[(next() % lens.len() as u64) as usize];
        let old = u64::from_le_bytes(f[at..at + 8].try_into().unwrap());
        let v = match case % 3 {
            0 => next(),
            1 => old.wrapping_add(next() % 64).wrapping_sub(32),
            _ => next() % f.len() as u64,
        };
        let mut g = f.clone();
        g[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for mode in [Mode::Strict, Mode::PointInTime, Mode::Salvage] {
            let Ok(r) = recover(&g, mode, &decls, &[]) else { continue };
            let ords: std::collections::BTreeSet<u64> = r.records.iter().map(|r| r.ord).collect();
            if let Some(y) = r.records.iter().find(|r| all.get(&r.ord).is_none_or(|a| (&a.topic, a.arrival_ns, &a.body) != (&r.topic, r.arrival_ns, &r.body))) {
                bad.push(format!("{mode:?}, length at {at} = {v}: ord {} differs", y.ord));
            }
            if let Some(l) = r.boots.iter().find(|l| l.uncertain.is_none() && (1..=l.last_ord).any(|o| !ords.contains(&o))) {
                bad.push(format!("{mode:?}, length at {at} = {v}: boot ({}, {}) complete with an ord missing", l.stream, l.boot));
            }
        }
    }
    assert!(bad.is_empty(), "{} of 30000 reads broke a section 8 property; first: {:?}", bad.len(), bad.first());
}

// ---- today's code: salvage reads a cut chunk at every stop and every candidate ----

#[test]
fn today_i8_salvage_after_damage_and_cut() {
    let same = |all: &[Rec], r: &Rec| all.iter().any(|a| (a.ord, &a.topic, a.arrival_ns, &a.body) == (r.ord, &r.topic, r.arrival_ns, &r.body));
    // zstd chunks of several compressed blocks each (one payload repeated, so no block is stored raw and no record
    // shows through a compressed one), the input cut inside the last full chunk
    let d = [declaration(1, 2, true)];
    let chunk_charge = 300 << 10;
    let mut s = Session::open(small_chunks(chunk_charge), &d);
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let noise: Vec<u8> = (0..2000)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
        .collect();
    for seq in 1..=600u64 {
        let _ = s.deliver(1, &raw_at(&d[0], seq, &noise, 0));
    }
    let z = compress_chunks(&s.close());
    let whole = recover(&z, Mode::PointInTime, &d, &[]).unwrap().records;
    let chunks: Vec<(usize, u8, usize)> = records(&z).into_iter().filter(|r| r.1 == mcap::CHUNK).collect();
    // Close appends durability records in separate chunks. Select the last fully charged data chunk by its
    // parsed uncompressed size, so the cut still crosses several compressed blocks rather than a short tail.
    let t = chunks.iter().rposition(|&(at, _, end)| {
        let mut c = mcap::Cur::new(&z[at + 9..end]);
        let _ = (c.u64(), c.u64());
        c.u64().unwrap() >= chunk_charge * 9 / 10
    }).expect("fixture must contain a fully charged chunk");
    let last = chunks[t];
    let before = recover(&z[..last.0], Mode::PointInTime, &d, &[]).unwrap().records.iter().map(|r| r.ord).max().unwrap_or(0);
    let cut = &z[..last.0 + (last.2 - last.0) * 7 / 10];
    // Decode the cut zstd bytes independently of archive recovery, then hand-read complete
    // MCAP Message envelopes. Every complete message in the last chunk must survive.
    let mut c = mcap::Cur::new(&cut[last.0 + 9..]);
    let _ = (c.u64(), c.u64(), c.u64(), c.u32(), c.str(), c.u64());
    let mut uncompressed = Vec::new();
    let _ = std::io::Read::read_to_end(&mut zstd::stream::read::Decoder::new(c.rest()).unwrap(), &mut uncompressed);
    let (mut offset, mut expected_cut) = (0, std::collections::BTreeSet::new());
    while let Some((op, body, end)) = mcap::record_at(&uncompressed, offset) {
        if op == mcap::MESSAGE {
            let data = &body[22..];
            let ord = if data.first() == Some(&b'{') {
                let json: JsonValue = std::str::from_utf8(data).unwrap().parse().unwrap();
                json["ord"].as_str().unwrap().parse().unwrap()
            } else {
                u64::from_le_bytes(data[8..16].try_into().unwrap())
            };
            expected_cut.insert(ord);
        }
        offset = end;
    }
    assert!(expected_cut.len() > 20, "cut-chunk truth must contain complete messages");
    let set_len = |g: &mut [u8], at: usize, len: u64| g[at + 1..at + 9].copy_from_slice(&len.to_le_bytes());
    // (1) the first chunk's length off by 5: the walk stops there, and later stops at the cut chunk
    let mut early = cut.to_vec();
    set_len(&mut early, chunks[0].0, (chunks[0].2 - chunks[0].0 - 9 + 5) as u64);
    // (2) the length before the cut chunk past the input: only the scan can reach the cut chunk
    let mut next = cut.to_vec();
    set_len(&mut next, chunks[t - 1].0, u64::MAX / 2);
    let mut bad = Vec::new();
    for (name, g) in [("damage, then a later cut chunk", early), ("damage just before the cut chunk", next)] {
        let got = recover(&g, Mode::Salvage, &d, &[]).map(|r| r.records).unwrap_or_default();
        let cut_ords: std::collections::BTreeSet<u64> = got.iter().filter(|r| r.ord > before).map(|r| r.ord).collect();
        let from_cut = cut_ords.len();
        if t < 2 || cut_ords != expected_cut || !got.iter().all(|r| same(&whole, r)) {
            bad.push(format!("{name}: {} records, {from_cut} from the cut chunk, {} chunks", got.len(), chunks.len()));
        }
    }
    // One complete message in a cut candidate is sufficient. Its length runs past EOF,
    // and an earlier damaged chunk forces the scanner to judge this candidate itself.
    let mut settings = small_chunks(1);
    settings.level = unievent_record::Level::Close;
    let mut single = Session::open(settings, &d);
    let first = raw_at(&d[0], 1, &[1, 2, 3], 0);
    let second = raw_at(&d[0], 2, &[4, 5, 6], 3);
    assert!(single.deliver(1, &first).is_ok() && single.deliver(1, &second).is_ok());
    let expected = single.log.last().unwrap().clone();
    let file = compress_chunks(&single.close());
    let chunks: Vec<_> = records(&file).into_iter().filter(|r| r.1 == mcap::CHUNK).collect();
    let target = chunks[1];
    let mut edge = file[..target.2].to_vec();
    set_len(&mut edge, chunks[0].0, u64::MAX);
    set_len(&mut edge, target.0, u64::MAX);
    let edge = recover(&edge, Mode::Salvage, &d, &[]).unwrap();
    if !edge.records.iter().any(|r| r.ord == expected.ord && matches!(&r.body, Body::Packet { bytes, .. } if bytes == &expected.bytes)) {
        bad.push("one complete message at a cut candidate was skipped".into());
    }
    assert!(bad.is_empty(), "salvage left a cut chunk's complete blocks unread: {bad:?}");
}

// ---- today's code: recovery work is linear in the records ----

#[test]
fn today_i8_recovery_linear() {
    let d = [declaration(1, 9, true)];
    for n in [2_000u64, 200_000] {
        let mut s = Session::open(small_chunks(16 << 10), &d);
        for seq in 1..=n {
            let _ = s.deliver(1, &raw_at(&d[0], seq, &(seq as u32).to_le_bytes(), 4 * (seq - 1)));
        }
        let _ = s.deliver(1, &end(&d[0], n + 1, n, Tail::Complete));
        s.log.clear();
        let f = s.close();
        let r = recover(&f, Mode::PointInTime, &d, &[]);
        // ord lookups and every probe of the owning histories an acknowledgment's check takes
        let lookups = unievent_record::last_lookups();
        let records = r.as_ref().map_or(0, |r| r.records.len() as u64);
        let complete = r.as_ref().is_ok_and(|r| r.boots.iter().all(|l| l.uncertain.is_none()));
        let acks = r.as_ref().map_or(0, |r| r.records.iter().filter(|x| matches!(&x.body, unievent_record::Body::Json { t, .. } if t == "durable_up_to")).count() as u64);
        assert!(complete && records > n && acks * 1000 > n && lookups <= 3 * (records + 1), "{n} packets: {records} records, {acks} acknowledgments, complete {complete}, {lookups} lookups");
    }
}

// ---- today's code: the bytes after an ambiguous marker, every shape ----

#[test]
fn today_i8_marker_suffix_shapes() {
    let marker = 0xE000_0019_0000_0000u64;
    let data = cd(64, 5, 1, 6400, 1);
    // (shape, words after the frame's TIME_HIGH, then 3 bytes of a word; archive bytes kept, undecided bytes)
    let cases: [(&str, Vec<u64>, usize, u64); 6] = [
        ("stale TIME_HIGH, then a partial word", vec![marker, th(0)], 8, 0),
        ("data, a marker, stale TIME_HIGH, then a partial word", vec![marker, data, marker, th(0)], 24, 8),
        ("data, then a partial word", vec![marker, data], 27, 11),
        ("the frame's next TIME_HIGH, then a partial word", vec![marker, th(6464)], 27, 0),
        // a TIME_HIGH of the unit the frame began in can be a word of the buffer's earlier use: it shows nothing
        ("a TIME_HIGH of the frame's start unit, then a partial word", vec![marker, th(6400)], 27, 11),
        ("markers only, then a partial word", vec![marker, marker], 27, 11),
    ];
    let mut bad = Vec::new();
    for (shape, words, kept, undecided) in &cases {
        let mut w = vec![th(6400)];
        w.extend_from_slice(words);
        let mut payload = le(&w);
        payload.extend_from_slice(&[0xAB, 0xCD, 0xEF]);
        let archive = capture_archive(&payload, w.len());
        let mut dec = Evt21Decoder::new();
        dec.decode_frame(&payload, &mut Events::default());
        let got = dec.counters().marker_unresolved_bytes;
        if archive != payload[..*kept] || got != *undecided {
            bad.push(format!("{shape}: archive {} B (want {kept}), undecided {got} B (want {undecided})", archive.len()));
        }
    }
    assert!(bad.is_empty(), "bytes after an ambiguous marker: {bad:#?}");
}

// Session and backends: the identity a backend reads from its device.

#[test]
fn today_i8_genx320_declares_device_identity() {
    // The GenX320's declaration had to be `'static`, so it named no serial and no versions and the
    // archive could not say which device and driver took it. The device's identity, read at each boot's start, now
    // reaches the declaration (and its digest), and a restart that reads the same identity keeps nothing new.
    use unievent_backend::Backend;
    use unievent_backend_genx320::device::DeviceIdentity;
    use unievent_backend_genx320::fake::{FakeDevice, FakeFaults, Recorded};
    use unievent_backend_genx320::{Genx320, Options};
    let frames: std::sync::Arc<[Recorded]> = Vec::new().into();
    let id = DeviceIdentity { serial: Some("GX320-A1-0042".into()), versions: vec![("driver".into(), "rp1-cfe".into()), ("firmware".into(), "1.2.3".into())] };
    let mut b = Genx320::new(FakeDevice::new(frames.clone(), FakeFaults::default()).identifying(id), Options::default()).unwrap();
    let bare = Genx320::new(FakeDevice::new(frames, FakeFaults::default()), Options::default()).unwrap().contract();
    let first = b.contract();
    b.restart().unwrap();
    let again = b.contract();
    let named = |c: &unievent_contract::BackendContract<'static>| (c.identity.serial, c.identity.versions.to_vec());
    assert!(
        named(&first) == (Some("GX320-A1-0042"), vec![("driver", "rp1-cfe"), ("firmware", "1.2.3")]) && first.digest() != bare.digest() && named(&again) == named(&first) && std::ptr::eq(first.identity.versions, again.identity.versions),
        "declared {:?}, after a restart {:?}; digest differs from a bare device: {}",
        named(&first),
        named(&again),
        first.digest() != bare.digest()
    );
    let huge = "x".repeat(unievent_backend::IDENTITY_BYTES + 1);
    assert!(unievent_backend::intern(&huge).is_none(), "a string over the identity bound was kept");
}


/// The historical golden archive stays at minor 0; current packets independently cross the real recorder and
/// strict recovery without a byte or order change, including every data and control record kind.
#[test]
fn current_minor_packets_archive_byte_exact() {
    use unievent_conformance::archive::wire_current;
    use unievent_contract::{AuxChannel, ClockReason, Config, ConfigOutcome, Extensions, Packet, Progress, Trigger, Verdict};
    use unievent_core::{Certainty, ClockEpochId, ConfigEpochId, ConfigRef, EventCD};
    let aux = [AuxChannel { id: 1, name: "monitor", format: "bytes" }];
    let mut d = declaration(9, 4, true);
    d.acquisition.aux = &aux;
    d.clock.tick_hz = 1_000_000;
    let decls = [d];
    let d = &decls[0];
    let offset = 0u64.to_le_bytes();
    let seed = wire_current(d, 1, Record::RawPacket(&[0x80, 0x55, 0xAA]), &[(unievent_contract::Extension::SOURCE_OFFSET, false, &offset)]);
    let base = Packet::decode(&seed).unwrap();
    let mut frames = vec![seed.clone(), wire_current(d, 1, Record::Progress(Progress::Heartbeat), &[])];
    let events = [EventCD { x: 1, y: 2, p: 1, t: 10 }];
    let triggers = [Trigger { id: 2, value: true, t: 11 }];
    let configured = ConfigRef::Confirmed(ConfigEpochId(1));
    let records = [
        (2, Record::Clock { wrap_bits: 34, reason: ClockReason::Declared }, base.config, None),
        (3, Record::Config(Config { requested: b"x=1", validated: b"x=1", attempted: b"x=1", effective: b"x=1", outcome: ConfigOutcome::Committed, confidence: Certainty::Exact }), configured, None),
        (4, Record::Decoded(events[..].into()), configured, Some((10, 10))),
        (5, Record::Trigger(triggers[..].into()), configured, Some((11, 11))),
        (6, Record::Aux { channel: 1, data: &[0xF0, 0x0D] }, configured, Some((12, 12))),
        (7, Record::End { last_committed_seq: 6, tail: Tail::Complete }, configured, None),
    ];
    for (seq, record, config, ticks) in records {
        let packet = Packet { seq, record, config, ticks, clock_epoch: ClockEpochId(1), tick_hz: 1_000_000, extensions: Extensions::NONE, ..base };
        let mut frame = vec![0; packet.wire_len().unwrap()];
        packet.encode(&mut frame).unwrap();
        assert_eq!(Packet::decode(&frame).unwrap(), packet);
        frames.push(frame);
    }
    assert_eq!(frames.iter().map(|f| f[5]).collect::<Vec<_>>(), [1, 7, 6, 5, 2, 3, 4, 8], "all eight record kinds are exercised");
    assert!(frames.iter().all(|f| f[15] == 1), "all current packet inputs identify minor 1");
    let mut session = Session::open(small(512), &decls);
    for frame in &frames {
        assert!(matches!(session.deliver(9, frame), Ok(Verdict::Admitted { lost: None, .. })), "current packet admission");
    }
    let expected: Vec<_> = session.log.iter().map(|r| (r.ord, r.arrival_ns, r.bytes.clone())).collect();
    let file = session.close();
    let recovered: Vec<_> = recover(&file, Mode::Strict, &decls, &[]).unwrap().records.into_iter().filter_map(|r| match r.body {
        Body::Packet { bytes, .. } => Some((r.ord, r.arrival_ns, bytes)),
        Body::Refused { .. } => panic!("an admitted current packet was archived as refused"),
        _ => None,
    }).collect();
    assert_eq!(recovered, expected, "strict recovery preserves every current packet byte, arrival stamp and order");
    assert_eq!(recovered.len(), 8);
    assert!(recovered.iter().all(|r| r.2[15] == 1), "recording retains current minor 1 bytes");
    let legacy = declaration(10, 5, false);
    assert!(std::panic::catch_unwind(|| wire_current(&legacy, 1, Record::RawPacket(&[]), &[])).is_err(), "current helper rejects legacy Header declarations");
}
