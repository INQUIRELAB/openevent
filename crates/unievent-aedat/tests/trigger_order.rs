//! Real, size-prefixed IOHE, EVTS, TRIG and FTAB FlatBuffers, without an SDK encoder.
//! TRIG follows dv-processing bf8c0ee's data/trigger.fbs: an offset vector of Trigger
//! tables (timestamp:i64, type:i8), rather than an inline vector of 16-byte structs.
use std::io::Cursor;
use unievent_aedat::{Aedat4Reader, AedatCounters};
use unievent_core::{Each, Geometry};
use unievent_evidence::{Cause, LossLedger, Stage};
use unievent_stream::{EventBatch, SoaSink};

fn put(b: &mut [u8], at: usize, bytes: &[u8]) {
    b[at..at + bytes.len()].copy_from_slice(bytes);
}

struct Packet {
    stream: i32,
    body: Vec<u8>,
    times: Vec<i64>,
}

fn vector_root(kind: &[u8; 4], n: usize, bytes: usize) -> Vec<u8> {
    let mut b = vec![0; 40 + bytes];
    put(&mut b, 4, &16u32.to_le_bytes());
    put(&mut b, 8, kind);
    for (at, value) in [(12, 6u16), (14, 8), (16, 4)] {
        put(&mut b, at, &value.to_le_bytes());
    }
    put(&mut b, 20, &8i32.to_le_bytes());
    put(&mut b, 24, &12u32.to_le_bytes());
    put(&mut b, 36, &(n as u32).to_le_bytes());
    b
}

fn finish(mut b: Vec<u8>) -> Vec<u8> {
    let size = (b.len() - 4) as u32;
    put(&mut b, 0, &size.to_le_bytes());
    b
}

fn events(stream: i32, times: &[i64]) -> Packet {
    let mut b = vector_root(b"EVTS", times.len(), 16 * times.len());
    for (i, time) in times.iter().enumerate() {
        put(&mut b, 40 + 16 * i, &time.to_le_bytes());
        put(&mut b, 48 + 16 * i, &((i % 7) as i16).to_le_bytes());
        put(&mut b, 50 + 16 * i, &((i % 11) as i16).to_le_bytes());
        b[52 + 16 * i] = (i % 2) as u8;
    }
    Packet { stream, body: finish(b), times: times.to_vec() }
}

fn triggers(entries: &[(i64, i8)]) -> Packet {
    let mut b = vector_root(b"TRIG", entries.len(), 4 * entries.len());
    for (i, (time, kind)) in entries.iter().enumerate() {
        while b.len() % 8 != 0 { b.push(0); }
        let vtable = b.len();
        b.extend_from_slice(&[0; 8]);
        let table = b.len();
        b.extend_from_slice(&[0; 16]);
        // FlatBuffers omits a field equal to its default: an absent trigger type is RESET=0.
        for (at, value) in [(0, 8u16), (2, 16), (4, 8), (6, if *kind == 0 { 0 } else { 4 })] {
            put(&mut b, vtable + at, &value.to_le_bytes());
        }
        put(&mut b, table, &8i32.to_le_bytes());
        b[table + 4] = *kind as u8;
        put(&mut b, table + 8, &time.to_le_bytes());
        let element = 40 + 4 * i;
        put(&mut b, element, &((table - element) as u32).to_le_bytes());
    }
    Packet { stream: 2, body: finish(b), times: entries.iter().map(|(t, _)| *t).collect() }
}

fn file(packets: &[Packet], trigger_source: &str) -> Vec<u8> {
    file_sources(packets, Some(trigger_source), Some("camera-a"))
}

fn file_sources(packets: &[Packet], trigger_source: Option<&str>, event_source: Option<&str>) -> Vec<u8> {
    let mut xml = String::from("<dv><node name=\"outInfo\">");
    for (id, name, kind, source) in [
        (0, "events0", "EVTS", event_source),
        (1, "events1", "EVTS", Some("camera-b")),
        (2, "triggers", "TRIG", trigger_source),
    ] {
        xml.push_str(&format!(
            "<node name=\"{id}\"><attr key=\"typeIdentifier\">{kind}</attr>\
             <attr key=\"originalOutputName\">{name}</attr><node name=\"info\">"
        ));
        if let Some(source) = source {
            xml.push_str(&format!("<attr key=\"source\">{source}</attr>"));
        }
        xml.push_str("</node></node>");
    }
    xml.push_str("</node></dv>");
    let mut header = vec![0; 52 + xml.len() + 1];
    put(&mut header, 4, &20u32.to_le_bytes());
    put(&mut header, 8, b"IOHE");
    for (at, value) in [(12, 10u16), (14, 24), (16, 4), (18, 8), (20, 16)] {
        put(&mut header, at, &value.to_le_bytes());
    }
    put(&mut header, 24, &12i32.to_le_bytes());
    put(&mut header, 40, &8u32.to_le_bytes());
    put(&mut header, 48, &(xml.len() as u32).to_le_bytes());
    put(&mut header, 52, xml.as_bytes());
    let mut out = b"#!AER-DAT4.0\r\n".to_vec();
    out.extend(finish(header));
    let mut offsets = Vec::new();
    for packet in packets {
        offsets.push(out.len() as i64 + 8);
        out.extend_from_slice(&packet.stream.to_le_bytes());
        out.extend_from_slice(&(packet.body.len() as i32).to_le_bytes());
        out.extend_from_slice(&packet.body);
    }
    let table_at = out.len() as i64;
    put(&mut out, 14 + 32, &table_at.to_le_bytes());
    let mut footer = vector_root(b"FTAB", packets.len(), 4 * packets.len());
    for (i, (packet, offset)) in packets.iter().zip(offsets).enumerate() {
        let vtable = footer.len();
        footer.extend_from_slice(&[0; 14]);
        while footer.len() % 8 != 0 { footer.push(0); }
        let table = footer.len();
        footer.extend_from_slice(&[0; 48]);
        for (at, value) in [(0, 14u16), (2, 48), (4, 8), (6, 16), (8, 24), (10, 32), (12, 40)] {
            put(&mut footer, vtable + at, &value.to_le_bytes());
        }
        put(&mut footer, table, &((table - vtable) as i32).to_le_bytes());
        put(&mut footer, table + 8, &offset.to_le_bytes());
        put(&mut footer, table + 16, &packet.stream.to_le_bytes());
        put(&mut footer, table + 20, &(packet.body.len() as i32).to_le_bytes());
        put(&mut footer, table + 24, &(packet.times.len() as i64).to_le_bytes());
        put(&mut footer, table + 32, &packet.times.first().copied().unwrap_or(0).to_le_bytes());
        put(&mut footer, table + 40, &packet.times.last().copied().unwrap_or(0).to_le_bytes());
        let element = 40 + 4 * i;
        put(&mut footer, element, &((table - element) as u32).to_le_bytes());
    }
    out.extend(finish(footer));
    out
}

#[derive(Clone, Copy, Debug)]
enum Mode { SerialWhole, ParallelRows, ParallelDirect, Packets }
const MODES: [Mode; 4] = [Mode::SerialWhole, Mode::ParallelRows, Mode::ParallelDirect, Mode::Packets];

struct Decoded { times: Vec<i64>, counters: AedatCounters, ledger: LossLedger }

fn decode(bytes: &[u8], mode: Mode, stream_id: i32) -> Decoded {
    let mut reader = Aedat4Reader::new(Cursor::new(bytes.to_vec())).unwrap();
    decode_reader(&mut reader, mode, stream_id)
}

fn decode_reader(reader: &mut Aedat4Reader<Cursor<Vec<u8>>>, mode: Mode, stream_id: i32) -> Decoded {
    let stream = reader.streams.iter().find(|s| s.id == stream_id).unwrap().clone();
    let times = if matches!(mode, Mode::ParallelDirect) {
        let mut times = Vec::new();
        reader.decode_stream_parallel(&stream, &mut Each(|_, _, _, t| times.push(t)), 2).unwrap();
        times
    } else {
        let mut batch = EventBatch::new(Geometry::new(100, 100));
        let mut sink = SoaSink::new(&mut batch);
        match mode {
            Mode::SerialWhole => reader.decode_stream_parallel(&stream, &mut sink, 1).unwrap(),
            Mode::ParallelRows => reader.decode_stream_parallel(&stream, &mut sink, 2).unwrap(),
            Mode::Packets => for i in 0..reader.packets.len() {
                reader.decode_packet(i, &stream, &mut sink).unwrap();
            },
            Mode::ParallelDirect => unreachable!(),
        }
        batch.t().to_vec()
    };
    Decoded { times, counters: reader.counters, ledger: reader.ledger() }
}

fn assert_order(decoded: &Decoded, expected: &[i64], regressions: u64, mode: Mode) {
    assert_eq!(decoded.times, expected, "events changed in {mode:?}");
    assert_eq!(decoded.counters.events, expected.len() as u64, "event count in {mode:?}");
    assert_eq!(decoded.counters.bad_packets, 0, "bad fixture packet in {mode:?}");
    assert_eq!(decoded.counters.dropped_negative_coord, 0, "dropped event in {mode:?}");
    assert_eq!(decoded.counters.time_regressions, regressions,
        "wrong timestamp-descent count in {mode:?}: {}", decoded.ledger.to_json());
    let records: Vec<_> = decoded.ledger.records().into_iter()
        .filter(|r| r.stage == Stage::Decode && r.cause == Cause::TimestampRegression).collect();
    if regressions == 0 {
        assert!(records.is_empty(), "invented timestamp regression in {mode:?}");
    } else {
        assert_eq!(records.len(), 1, "one aggregate timestamp record in {mode:?}");
        assert_eq!((records[0].events.lo(), records[0].events.hi()), (0, None),
            "timestamp regression must keep unknown affected events in {mode:?}");
    }
}

#[derive(Clone, Copy, Debug)]
enum TriggerCase { DeclaredOnly, EmptyPacket, Ordinary }

fn insert_triggers(packets: &mut Vec<Packet>, case: TriggerCase) {
    match case {
        TriggerCase::DeclaredOnly => {},
        TriggerCase::EmptyPacket => packets.push(triggers(&[])),
        // EXTERNAL_SIGNAL_RISING_EDGE=1, EXTERNAL_SIGNAL_FALLING_EDGE=2, never TIMESTAMP_RESET=0.
        TriggerCase::Ordinary => packets.push(triggers(&[(500, 1), (400, 2)])),
    }
}

fn fake_descents(mode: Mode, case: TriggerCase) {
    let mut packets = vec![events(0, &[100, 110])];
    insert_triggers(&mut packets, case);
    packets.push(events(0, &[90, 80]));
    packets.push(events(0, &[120, 130]));
    packets.push(events(0, &[125, 135]));
    let decoded = decode(&file(&packets, "camera-a"), mode, 0);
    // Two packet seams (110 -> 90, 130 -> 125), and one internal descent (90 -> 80).
    assert_order(&decoded, &[100, 110, 90, 80, 120, 130, 125, 135], 3, mode);
}

macro_rules! cases_for_mode {
    ($declared:ident, $empty:ident, $ordinary:ident, $mode:expr) => {
        #[test] fn $declared() { fake_descents($mode, TriggerCase::DeclaredOnly); }
        #[test] fn $empty() { fake_descents($mode, TriggerCase::EmptyPacket); }
        #[test] fn $ordinary() { fake_descents($mode, TriggerCase::Ordinary); }
    }
}
cases_for_mode!(declared_trigger_serial, empty_trigger_serial, ordinary_trigger_serial, Mode::SerialWhole);
cases_for_mode!(declared_trigger_parallel_rows, empty_trigger_parallel_rows, ordinary_trigger_parallel_rows, Mode::ParallelRows);
cases_for_mode!(declared_trigger_parallel_direct, empty_trigger_parallel_direct, ordinary_trigger_parallel_direct, Mode::ParallelDirect);
cases_for_mode!(declared_trigger_packets, empty_trigger_packets, ordinary_trigger_packets, Mode::Packets);

#[test]
fn equal_event_times_are_valid_with_any_nonreset_trigger_case() {
    for case in [TriggerCase::DeclaredOnly, TriggerCase::EmptyPacket, TriggerCase::Ordinary] {
        let mut packets = vec![events(0, &[100, 100])];
        insert_triggers(&mut packets, case);
        packets.push(events(0, &[100, 100]));
        packets.push(events(0, &[100, 100]));
        let bytes = file(&packets, "camera-a");
        for mode in MODES {
            let decoded = decode(&bytes, mode, 0);
            assert_order(&decoded, &[100; 6], 0, mode);
            assert_eq!(decoded.counters.element_count_mismatch, 0);
            assert_eq!(decoded.counters.trigger_events, if matches!(case, TriggerCase::Ordinary) { 2 } else { 0 });
            if matches!(case, TriggerCase::DeclaredOnly) { assert!(decoded.ledger.is_clean()); }
        }
    }
}

#[test]
fn event_order_is_scoped_to_the_selected_camera_stream() {
    let bytes = file(&[
        events(0, &[100, 110]), events(1, &[1000, 990]), triggers(&[(800, 1), (700, 2)]),
        events(0, &[120, 130]), events(1, &[980, 970]), events(0, &[140, 150]),
    ], "camera-b");
    for mode in MODES {
        assert_order(&decode(&bytes, mode, 0), &[100, 110, 120, 130, 140, 150], 0, mode);
        assert_order(&decode(&bytes, mode, 1), &[1000, 990, 980, 970], 3, mode);
    }
}

#[test]
fn today_aedat_declared_trigger_keeps_order_check() {
    let bytes = file(&[events(0, &[100, 110]), events(0, &[90, 80])], "camera-a");
    let decoded = decode(&bytes, Mode::SerialWhole, 0);
    assert_eq!(decoded.counters.time_regressions, 2, "TRIG_DECLARATION_MUST_NOT_DISABLE_ORDER");
    assert_order(&decoded, &[100, 110, 90, 80], 2, Mode::SerialWhole);
}

#[test]
fn genuine_reset_restarts_the_matching_camera_order_at_its_boundary() {
    let bytes = file(&[
        events(0, &[100, 110]), triggers(&[(0, 0)]), events(0, &[10, 20]), events(0, &[30, 40]),
    ], "camera-a");
    for mode in MODES {
        let decoded = decode(&bytes, mode, 0);
        assert_order(&decoded, &[100, 110, 10, 20, 30, 40], 0, mode);
        assert_eq!((decoded.counters.trigger_packets, decoded.counters.trigger_events), (1, 1));
    }
}

#[test]
fn fake_descents_before_and_after_a_reset_are_still_counted() {
    let bytes = file(&[
        events(0, &[100, 110]), events(0, &[90, 80]), triggers(&[(0, 0)]),
        events(0, &[10, 20]), events(0, &[15, 25]),
    ], "camera-a");
    for mode in MODES {
        // The reset clears 80 -> 10 only; earlier descents and the later 20 -> 15 remain evidence.
        assert_order(&decode(&bytes, mode, 0), &[100, 110, 90, 80, 10, 20, 15, 25], 3, mode);
    }
}

#[test]
fn another_camera_reset_cannot_excuse_the_selected_camera_descent() {
    let bytes = file(&[
        events(0, &[100, 110]), events(1, &[1000, 1010]), triggers(&[(0, 0)]),
        events(0, &[90, 80]), events(1, &[10, 20]), events(0, &[120, 130]),
    ], "camera-b");
    for mode in MODES {
        assert_order(&decode(&bytes, mode, 0), &[100, 110, 90, 80, 120, 130], 2, mode);
        assert_order(&decode(&bytes, mode, 1), &[1000, 1010, 10, 20], 0, mode);
    }
}

#[test]
fn reset_boundary_repeats_each_traversal_but_trigger_accounting_is_once() {
    for (tail, regressions) in [([30, 40], 0), ([15, 25], 1)] {
        let bytes = file(&[
            events(0, &[100, 110]), triggers(&[(0, 0)]), events(0, &[10, 20]), events(0, &tail),
        ], "camera-a");
        for mode in MODES {
            let mut reader = Aedat4Reader::new(Cursor::new(bytes.clone())).unwrap();
            for traversal in 1..=2 {
                let decoded = decode_reader(&mut reader, mode, 0);
                assert_eq!(decoded.times, [100, 110, 10, 20, tail[0], tail[1]], "events in {mode:?}");
                assert_eq!(decoded.counters.events, 6 * traversal);
                assert_eq!(decoded.counters.time_regressions, regressions * traversal,
                    "reset boundary changed on traversal {traversal} in {mode:?}");
                assert_eq!((decoded.counters.trigger_packets, decoded.counters.trigger_events), (1, 1));
                let record = decoded.ledger.records().into_iter().find(|r| r.cause == Cause::TimestampRegression);
                if regressions == 0 {
                    assert!(record.is_none());
                } else {
                    let record = record.expect("missing regression evidence on repeated traversal");
                    assert_eq!((record.events.lo(), record.events.hi()), (0, None));
                }
            }
        }
    }
}

#[test]
fn packet_prefix_counts_only_triggers_it_has_reached_and_keeps_event_order() {
    let bytes = file(&[
        events(0, &[100, 110]), events(0, &[105, 115]), triggers(&[(0, 0)]), events(0, &[10, 20]),
    ], "camera-a");
    let mut reader = Aedat4Reader::new(Cursor::new(bytes)).unwrap();
    let stream = reader.streams.iter().find(|s| s.id == 0).unwrap().clone();
    let mut times = Vec::new();
    reader.decode_packet(0, &stream, &mut Each(|_, _, _, t| times.push(t))).unwrap();
    assert_eq!(times, [100, 110]);
    assert_eq!((reader.counters.trigger_packets, reader.counters.trigger_events), (0, 0));
    assert_eq!(reader.counters.time_regressions, 0);
    assert!(reader.ledger().is_clean(), "unreached triggers changed the prefix ledger");

    reader.decode_packet(1, &stream, &mut Each(|_, _, _, t| times.push(t))).unwrap();
    assert_eq!(reader.counters.time_regressions, 1, "the prefix's final timestamp was forgotten");
    assert_eq!((reader.counters.trigger_packets, reader.counters.trigger_events), (0, 0));
    for i in 2..reader.packets.len() {
        reader.decode_packet(i, &stream, &mut Each(|_, _, _, t| times.push(t))).unwrap();
    }
    let decoded = Decoded { times, counters: reader.counters, ledger: reader.ledger() };
    // The real reset clears 115 -> 10, while the earlier 110 -> 105 remains evidence.
    assert_order(&decoded, &[100, 110, 105, 115, 10, 20], 1, Mode::Packets);
    assert_eq!((decoded.counters.trigger_packets, decoded.counters.trigger_events), (1, 1));
    assert_eq!(decoded.counters.lz4_zero_offsets, 0);
}

#[test]
fn abandoned_packet_prefix_still_parses_resets_on_a_restarted_full_traversal() {
    let bytes = file(&[
        events(0, &[100, 110]), triggers(&[(0, 0)]), events(0, &[10, 20]), events(0, &[30, 40]),
    ], "camera-a");
    for mode in MODES {
        let mut reader = Aedat4Reader::new(Cursor::new(bytes.clone())).unwrap();
        let stream = reader.streams.iter().find(|s| s.id == 0).unwrap().clone();
        let mut prefix = Vec::new();
        reader.decode_packet(0, &stream, &mut Each(|_, _, _, t| prefix.push(t))).unwrap();
        assert_eq!(prefix, [100, 110]);
        assert_eq!((reader.counters.trigger_packets, reader.counters.trigger_events), (0, 0));
        assert!(reader.ledger().is_clean());

        let decoded = decode_reader(&mut reader, mode, 0);
        assert_eq!(decoded.times, [100, 110, 10, 20, 30, 40], "events in {mode:?}");
        assert_eq!(decoded.counters.events, 8, "prefix plus full traversal in {mode:?}");
        assert_eq!(decoded.counters.time_regressions, 0, "unseen reset was not parsed in {mode:?}");
        // Counting stays attached to the abandoned first traversal; reset parsing must not depend on it.
        assert_eq!((decoded.counters.trigger_packets, decoded.counters.trigger_events), (0, 0));
        assert_eq!(decoded.counters.lz4_zero_offsets, 0);
        assert!(decoded.ledger.is_clean(), "restart invented a loss in {mode:?}: {}", decoded.ledger.to_json());
    }
}

#[test]
fn malformed_zero_sized_trigger_object_cannot_hide_event_descent() {
    let mut trigger = triggers(&[(0, 0)]);
    // One trigger: vector element at40, vtable at48, table at56.
    // Its vtable's declared object-size is at50. Zero cannot hold the table soffset.
    put(&mut trigger.body, 50, &0u16.to_le_bytes());
    let bytes = file(&[events(0, &[100, 110]), trigger, events(0, &[10, 20])], "camera-a");
    for mode in MODES {
        let decoded = decode(&bytes, mode, 0);
        assert_order(&decoded, &[100, 110, 10, 20], 1, mode);
        assert_eq!((decoded.counters.trigger_packets, decoded.counters.trigger_events), (1, 1));
    }
}

#[test]
fn malformed_timestamp_field_outside_trigger_object_cannot_hide_event_descent() {
    let mut trigger = triggers(&[(0, 0)]);
    // Object size4 holds only its soffset; field timestamp at+8 is outside it.
    // The packet still has trailing zero bytes, which loose buffer-only reads accept.
    put(&mut trigger.body, 50, &4u16.to_le_bytes());
    let bytes = file(&[events(0, &[100, 110]), trigger, events(0, &[10, 20])], "camera-a");
    for mode in MODES {
        assert_order(&decode(&bytes, mode, 0), &[100, 110, 10, 20], 1, mode);
    }
}

#[test]
fn reset_without_nonempty_matching_sources_cannot_hide_event_descent() {
    for (trigger_source, event_source) in [
        (None, Some("camera-a")), (Some(""), Some("camera-a")),
        (Some("camera-a"), None), (Some("camera-a"), Some("")),
        (None, None), (Some(""), Some("")),
    ] {
        let bytes = file_sources(&[
            events(0, &[100, 110]), triggers(&[(0, 0)]), events(0, &[10, 20]),
        ], trigger_source, event_source);
        for mode in MODES {
            let decoded = decode(&bytes, mode, 0);
            assert_order(&decoded, &[100, 110, 10, 20], 1, mode);
            assert_eq!((decoded.counters.trigger_packets, decoded.counters.trigger_events), (1, 1));
        }
    }
}

#[test]
fn reset_with_both_default_fields_omitted_is_valid() {
    let mut trigger = triggers(&[(0, 0)]);
    // A valid table containing only its soffset: timestamp and type both default to zero.
    put(&mut trigger.body, 50, &4u16.to_le_bytes());
    put(&mut trigger.body, 52, &0u16.to_le_bytes());
    trigger.body = finish(trigger.body[..60].to_vec());
    let bytes = file(&[events(0, &[100, 110]), trigger, events(0, &[10, 20])], "camera-a");
    for mode in MODES {
        let decoded = decode(&bytes, mode, 0);
        assert_order(&decoded, &[100, 110, 10, 20], 0, mode);
        assert_eq!((decoded.counters.trigger_packets, decoded.counters.trigger_events), (1, 1));
    }
}
