//! The file readers, the decoders and the ledger count what they set aside. Each test names the
//! accounting defect it falsifies. Every file is built in memory by `accounting_util`.

mod accounting_util;

use accounting_util::{aedat4, body, cd, dat, ev, hdf5, info, trig, Pkt};
use std::io::Cursor;
use unievent_aedat::Aedat4Reader;
use unievent_clock::{ClockEpoch, ClockEpochId, Opening};
use unievent_core::count::{Count, Unit};
use unievent_core::Geometry;
use unievent_evidence::{Cause, DecodeCounters, LossLedger, Stage};
use unievent_evt::{Decoder, Evt3Decoder, TimeBase};
use unievent_hdf5::Hdf5Reader;
use unievent_raw::dat::DatReader;
use unievent_raw::RawReader;
use unievent_stream::{EventBatch, SoaSink};

/// The one record of `cause` at `stage`, if any.
fn record(l: &LossLedger, stage: Stage, cause: Cause) -> Option<Count> {
    l.records().into_iter().find(|r| r.stage == stage && r.cause == cause).map(|r| r.events)
}

/// A `.dat` file cut on a record boundary reported exactly 0 lost; its end must stand as a loss of
/// unknown events, as a RAW file's does.
#[test]
fn today_dat_end_is_witnessed() {
    let bytes = dat(&[(10, 1, 2, 1), (20, 3, 4, 0), (30, 5, 6, 1)]);
    let mut rd = DatReader::new(Cursor::new(bytes)).unwrap();
    let (batch, l) = rd.read_all().unwrap();
    assert_eq!(batch.len(), 3);
    assert_eq!(record(&l, Stage::Io, Cause::Unknown), Some(Count::at_least(Unit::Events, 0)), "dat end: {}", l.to_json());
    assert_eq!(l.events_lost().hi(), None, "a cut .dat file reads complete: {}", l.to_json());
}

/// An AEDAT4 file without a data table, cut at a packet boundary, reported exactly 0 lost.
#[test]
fn today_aedat4_tableless_end_is_witnessed() {
    let xml = info(&[(0, "events", "EVTS"), (1, "triggers", "TRIG")]);
    let pkts = [
        Pkt { stream: 0, body: body(b"EVTS", &[ev(100, 1, 2, 1), ev(110, 3, 4, 0)]), elements: 2, ts_start: 100 },
        Pkt { stream: 1, body: body(b"TRIG", &[trig(105)]), elements: 1, ts_start: 105 },
    ];
    let mut rd = Aedat4Reader::new(Cursor::new(aedat4(&xml, &pkts, false))).unwrap();
    let (batch, l) = rd.read_all(None).unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!(record(&l, Stage::Io, Cause::Unknown), Some(Count::at_least(Unit::Events, 0)), "table-less end: {}", l.to_json());
    assert_eq!(record(&l, Stage::Decode, Cause::UnsupportedEventClass), Some(Count::exact(Unit::Events, 1)), "table-less trigger: {}", l.to_json());
}

/// AEDAT4 table entries with `timestampStart` -1 and the trigger stream were skipped without a count.
#[test]
fn today_aedat4_skipped_entries_and_triggers_counted() {
    let xml = info(&[(0, "events", "EVTS"), (1, "triggers", "TRIG")]);
    let pkts = [
        Pkt { stream: 0, body: body(b"EVTS", &[ev(100, 1, 2, 1), ev(110, 3, 4, 0)]), elements: 2, ts_start: 100 },
        Pkt { stream: 0, body: body(b"EVTS", &[ev(120, 1, 1, 1), ev(121, 2, 2, 1), ev(122, 3, 3, 0)]), elements: 3, ts_start: -1 },
        Pkt { stream: 1, body: body(b"TRIG", &[trig(101), trig(102), trig(103), trig(104)]), elements: 4, ts_start: 101 },
    ];
    let mut rd = Aedat4Reader::new(Cursor::new(aedat4(&xml, &pkts, true))).unwrap();
    let (batch, l) = rd.read_all(None).unwrap();
    assert_eq!(batch.len(), 2, "dv-processing skips the untimed entry");
    assert_eq!(record(&l, Stage::Decode, Cause::CorruptPacket), Some(Count::exact(Unit::Events, 3)), "untimed entry: {}", l.to_json());
    assert_eq!(record(&l, Stage::Decode, Cause::UnsupportedEventClass), Some(Count::exact(Unit::Events, 4)), "triggers: {}", l.to_json());
    assert_eq!(record(&l, Stage::Io, Cause::Unknown), None, "a file with a data table is not cut");
    assert_eq!(l.events_lost(), Count::exact(Unit::Events, 7), "disjoint reader records add: {}", l.to_json());
}

/// HDF5 chunks indexed past the dataset's extent were skipped without a count.
#[test]
fn today_hdf5_chunks_past_extent_counted() {
    let chunks = [(0, vec![cd(5, 1, 2, 1), cd(6, 3, 4, 0)]), (2, vec![cd(7, 5, 6, 1), cd(8, 7, 8, 1)])];
    let mut rd = Hdf5Reader::new(Cursor::new(hdf5(2, 2, &chunks))).unwrap();
    let (batch, l) = rd.read_all().unwrap();
    assert_eq!(batch.len(), 2, "the extent holds two events");
    assert_eq!(record(&l, Stage::Io, Cause::Unknown), Count::between(Unit::Events, 0, 2), "chunk past the extent: {}", l.to_json());
}

/// The EVT 3.0 events of `words` (16-bit), decoded on a 64 x 16 sensor with absolute time, and the counters.
fn evt3(words: &[u16]) -> (Vec<(u16, u16, u8, i64)>, DecodeCounters) {
    evt3_split(words, words.len())
}

/// As [`evt3`], fed in two chunks split after word `at`.
fn evt3_split(words: &[u16], at: usize) -> (Vec<(u16, u16, u8, i64)>, DecodeCounters) {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut d = Evt3Decoder::new(Geometry::new(64, 16)).with_time_base(TimeBase::Absolute);
    let mut b = EventBatch::new(Geometry::new(64, 16));
    d.decode(&bytes[..2 * at], &mut SoaSink::new(&mut b));
    d.decode(&bytes[2 * at..], &mut SoaSink::new(&mut b));
    d.finish(&mut SoaSink::new(&mut b));
    let ev = (0..b.len()).map(|i| (b.x()[i], b.y()[i], b.p()[i], b.t()[i])).collect();
    (ev, *d.counters())
}

/// The two words after a VECT_12 were read as masks whatever their type, so a TIME_HIGH after a cut
/// group became events and its time was lost. A VECT_12 outside the 12-12-8 pattern is one word of the EVT 3.0 word
/// table: its own bits are events at the base, which advances by 12.
#[test]
fn today_evt3_lone_vect12_by_word_table() {
    let on = |x: u16| (x, 5u16, 1u8, 1i64 << 12);
    // TIME_HIGH 1, ADDR_Y 5, VECT_BASE_X 0 (ON), VECT_12 (4 bits), then TIME_HIGH 2, TIME_LOW 5, ADDR_X 10 (OFF)
    let (ev, c) = evt3(&[0x8001, 0x0005, 0x3800, 0x400F, 0x8002, 0x6005, 0x200A]);
    assert_eq!(ev, vec![on(0), on(1), on(2), on(3), (10, 5, 0, (2 << 12) | 5)], "lone VECT_12 decoded");
    assert_eq!((c.invalid_vector_words, c.invalid_vector_events), (0, 0), "lone VECT_12 not a loss");
    // VECT_12, VECT_12 (1 bit), then TIME_HIGH 2 where the VECT_8 belongs: the second mask sits at base 12
    let (ev, c) = evt3(&[0x8001, 0x0005, 0x3800, 0x400F, 0x4001, 0x8002, 0x6005, 0x200A]);
    assert_eq!(ev, vec![on(0), on(1), on(2), on(3), on(12), (10, 5, 0, (2 << 12) | 5)], "VECT_12 pair at bases 0 and 12");
    assert_eq!((c.invalid_vector_words, c.invalid_vector_events), (0, 0), "VECT_12 pair not a loss");
}

/// A decoder's exact counts under two causes never added, so the decode stage could not close exactly
/// (`bound` took disjoint spanless aggregates as possibly one population).
#[test]
fn today_decoder_causes_add() {
    let mut c = DecodeCounters::default();
    (c.words_before_base, c.events_before_base, c.out_of_range_words, c.out_of_range_events) = (2, 5, 1, 3);
    let mut l = LossLedger::new();
    l.add_decoder(&c, false);
    assert_eq!(l.events_lost(), Count::exact(Unit::Events, 8), "one decoder's causes: {}", l.to_json());
    assert!(l.overlaps().is_empty(), "one decoder's causes listed as overlapping: {}", l.to_json());
    // records from no declared partition stay an interval: they may be one population
    let mut p = LossLedger::new();
    p.record(Stage::Decode, Cause::BeforeTimeBase, 2, 0, Count::exact(Unit::Events, 5), None);
    p.record(Stage::Decode, Cause::OutOfGeometry, 1, 0, Count::exact(Unit::Events, 3), None);
    assert_eq!(p.events_lost(), Count::between(Unit::Events, 5, 8).unwrap(), "plain records: {}", p.to_json());
    // a plain record merged into a disjoint aggregate makes it ordinary again
    l.record(Stage::Decode, Cause::OutOfGeometry, 1, 0, Count::exact(Unit::Events, 1), None);
    assert_eq!(l.events_lost(), Count::between(Unit::Events, 5, 9).unwrap(), "mixed aggregate: {}", l.to_json());
}

/// An anomaly count added past u64 panicked in debug builds and wrapped in
/// release ones.
#[test]
fn today_anomaly_counts_saturate() {
    let mut l = LossLedger::new();
    l.anomaly(Stage::Decode, "reader_accounting", u64::MAX);
    l.anomaly(Stage::Decode, "reader_accounting", 1);
    assert_eq!(l.anomalies(), vec![(Stage::Decode, "reader_accounting", u64::MAX)]);
}

/// A RAW EVT 2.1 file (320 x 320) of TIME_HIGH words at the given microseconds.
fn evt21_time_highs(us: &[u64]) -> Vec<u8> {
    let mut b = b"% format EVT21;height=320;width=320\n% end\n".to_vec();
    for t in us {
        b.extend_from_slice(&((0x8u64 << 60) | ((t >> 6) & 0x0FFF_FFFF) << 32).to_le_bytes());
    }
    b
}

/// One sensor-time scope spanned clock resets, so holes on either side of a reset, which lie in two
/// timelines, joined into one incident wherever their windows overlapped.
#[test]
fn today_raw_holes_scoped_by_clock_epoch() {
    // a hole in [6464, 7040), a reset to 3200, a hole in [3264, 6720) of the new epoch
    let file = evt21_time_highs(&[6400, 7040, 3200, 6720]);
    let mut rd = RawReader::new(&file[..], TimeBase::Absolute).unwrap();
    let (_, l) = rd.read_all().unwrap();
    let holes = l.incidents().iter().filter(|i| i.witnesses.iter().any(|w| w.record.cause == Cause::SensorTimeHole)).count();
    assert_eq!(holes, 2, "holes of two clock epochs joined: {}", l.to_json());
    let scopes: Vec<u64> = l.incidents().iter().flat_map(|i| &i.witnesses).filter_map(|w| w.spans.ticks.map(|t| t.scope.0)).collect();
    assert_eq!(scopes, vec![1, 2, 2], "hole, hole, file end: each in its epoch's ticks");
}

/// The file readers that decode no EVT stream announced no clock epoch, so their batches carried
/// times with no epoch (I4).
#[test]
fn today_file_readers_announce_their_epoch() {
    let start = |t| Some((ClockEpoch { id: ClockEpochId(1), tick_hz: 1_000_000, opening: Opening::Start }, t));
    let first = |b: &EventBatch| b.marks().first().and_then(|m| match m.mark {
        unievent_stream::Mark::Epoch { t, epoch } if m.row == 0 => Some((epoch, t)),
        _ => None,
    });
    let (b, _) = DatReader::new(Cursor::new(dat(&[(10, 1, 2, 1), (20, 3, 4, 0)]))).unwrap().read_all().unwrap();
    assert_eq!(first(&b), start(10), "dat");
    let xml = info(&[(0, "events", "EVTS")]);
    let pkts = [Pkt { stream: 0, body: body(b"EVTS", &[ev(100, 1, 2, 1)]), elements: 1, ts_start: 100 }];
    let (b, _) = Aedat4Reader::new(Cursor::new(aedat4(&xml, &pkts, true))).unwrap().read_all(None).unwrap();
    assert_eq!(first(&b), start(100), "aedat4");
    let (b, _) = Hdf5Reader::new(Cursor::new(hdf5(2, 2, &[(0, vec![cd(5, 1, 2, 1), cd(6, 3, 4, 0)])]))).unwrap().read_all().unwrap();
    assert_eq!(first(&b), start(5), "hdf5");
}

/// Regression: a cut group at the end of the stream waited for a third word, so the event after it was
/// truncated; a VECT_8 right after a lone VECT_12 was dropped with its mask uncounted.
#[test]
fn today_evt3_cut_group_recovers_at_once() {
    let on = |x: u16| (x, 5u16, 1u8, 1i64 << 12);
    let off = (10, 5, 0, 1 << 12);
    // VECT_12 (4 bits), then ADDR_X 10 (OFF) as the last word: whole, and split after the VECT_12
    let words = [0x8001, 0x0005, 0x3800, 0x400F, 0x200A];
    for at in [5, 4, 3] {
        let (ev, c) = evt3_split(&words, at);
        assert_eq!((ev, c.invalid_vector_words, c.invalid_vector_events, c.truncated_bytes), (vec![on(0), on(1), on(2), on(3), off], 0, 0, 0), "split at {at}");
    }
    // a VECT_12 as the last word of the stream
    for at in [4, 3] {
        let (ev, c) = evt3_split(&words[..4], at);
        assert_eq!((ev, c.truncated_bytes), (vec![on(0), on(1), on(2), on(3)], 0), "last word, split at {at}");
    }
    // VECT_12 (1 bit), VECT_8 (1 bit), then ADDR_X 10: masks at bases 0 and 12
    let (ev, c) = evt3(&[0x8001, 0x0005, 0x3800, 0x4001, 0x5001, 0x200A]);
    assert_eq!((ev, c.invalid_vector_words, c.invalid_vector_events), (vec![on(0), on(12), off], 0, 0), "VECT_12, VECT_8");
}

/// Regression: a trigger packet's events were taken from the table unchecked, and without a table its vector
/// length was believed past the packet's end.
#[test]
fn today_aedat4_trigger_count_read_from_the_packet() {
    let xml = info(&[(0, "events", "EVTS"), (1, "triggers", "TRIG")]);
    let pkts = |trig: Vec<u8>| [Pkt { stream: 0, body: body(b"EVTS", &[ev(100, 1, 2, 1)]), elements: 1, ts_start: 100 }, Pkt { stream: 1, body: trig, elements: 1, ts_start: 101 }];
    let four = body(b"TRIG", &[trig(101), trig(102), trig(103), trig(104)]);
    let (_, l) = Aedat4Reader::new(Cursor::new(aedat4(&xml, &pkts(four), true))).unwrap().read_all(None).unwrap();
    assert_eq!(record(&l, Stage::Decode, Cause::UnsupportedEventClass), Some(Count::exact(Unit::Events, 4)), "table says 1, packet holds 4: {}", l.to_json());
    // one trigger stored, its vector claiming four, in a file without a table
    let mut cut = body(b"TRIG", &[trig(101)]);
    let i = cut.windows(20).position(|w| w[..4] == 1u32.to_le_bytes() && w[4..] == trig(101)).unwrap();
    cut[i..i + 4].copy_from_slice(&4u32.to_le_bytes());
    let (_, l) = Aedat4Reader::new(Cursor::new(aedat4(&xml, &pkts(cut), false))).unwrap().read_all(None).unwrap();
    assert_eq!(record(&l, Stage::Decode, Cause::UnsupportedEventClass), Some(Count::at_least(Unit::Events, 0)), "vector past the packet: {}", l.to_json());
}

/// Regression: the table's element counts were added unchecked; past u64 a debug build panicked and a release
/// build wrapped to an exact small count.
#[test]
fn today_aedat4_counts_past_u64_unbounded() {
    let xml = info(&[(0, "events", "EVTS")]);
    let p = |elements, ts_start| Pkt { stream: 0, body: body(b"EVTS", &[ev(100, 1, 2, 1)]), elements, ts_start };
    let pkts = [p(1, 100), p(i64::MAX, -1), p(i64::MAX, -1), p(2, -1)];
    let (_, l) = Aedat4Reader::new(Cursor::new(aedat4(&xml, &pkts, true))).unwrap().read_all(None).unwrap();
    assert_eq!(record(&l, Stage::Decode, Cause::CorruptPacket).map(|c| c.hi()), Some(None), "entries past u64: {}", l.to_json());
}

/// Regression: a second traversal of one reader recounted every trigger, and its batch carried no clock epoch.
#[test]
fn today_rereads_count_once_and_announce() {
    let xml = info(&[(0, "left", "EVTS"), (1, "right", "EVTS"), (2, "triggers", "TRIG")]);
    let pkts = [
        Pkt { stream: 0, body: body(b"EVTS", &[ev(100, 1, 2, 1)]), elements: 1, ts_start: 100 },
        Pkt { stream: 1, body: body(b"EVTS", &[ev(105, 3, 4, 0)]), elements: 1, ts_start: 105 },
        Pkt { stream: 2, body: body(b"TRIG", &[trig(101)]), elements: 1, ts_start: 101 },
    ];
    let mut rd = Aedat4Reader::new(Cursor::new(aedat4(&xml, &pkts, true))).unwrap();
    rd.read_all(Some("left")).unwrap();
    let (b, l) = rd.read_all(Some("right")).unwrap();
    assert_eq!(record(&l, Stage::Decode, Cause::UnsupportedEventClass), Some(Count::exact(Unit::Events, 1)), "one trigger: {}", l.to_json());
    assert!(b.epoch_at(0).is_some(), "aedat4, second stream: {:?}", b.marks());
    let mut rd = Hdf5Reader::new(Cursor::new(hdf5(2, 2, &[(0, vec![cd(5, 1, 2, 1), cd(6, 3, 4, 0)])]))).unwrap();
    rd.read_all().unwrap();
    let (b, _) = rd.read_all().unwrap();
    assert!(b.epoch_at(0).is_some(), "hdf5, second read: {:?}", b.marks());
}

/// Regression: a trigger entry without timestamps took the table's count unchecked, and VECT_8
/// words left outside a group (after a cut group, or alone) were dropped with their masks uncounted.
#[test]
fn today_untimed_triggers_and_orphan_masks_decoded() {
    let xml = info(&[(0, "events", "EVTS"), (1, "triggers", "TRIG")]);
    let four = body(b"TRIG", &[trig(101), trig(102), trig(103), trig(104)]);
    let pkts = [Pkt { stream: 0, body: body(b"EVTS", &[ev(100, 1, 2, 1)]), elements: 1, ts_start: 100 }, Pkt { stream: 1, body: four, elements: 1, ts_start: -1 }];
    let (_, l) = Aedat4Reader::new(Cursor::new(aedat4(&xml, &pkts, true))).unwrap().read_all(None).unwrap();
    assert_eq!(record(&l, Stage::Decode, Cause::UnsupportedEventClass), Some(Count::exact(Unit::Events, 4)), "untimed entry holds 4: {}", l.to_json());
    // VECT_12 (1 bit), VECT_8 (1 bit), VECT_8 (1 bit), then ADDR_X 10: masks at bases 0, 12 and 20, whole and split
    let words = [0x8001, 0x0005, 0x3800, 0x4001, 0x5001, 0x5001, 0x200A];
    let on = |x: u16| (x, 5u16, 1u8, 1i64 << 12);
    for at in [7, 5, 6, 4] {
        let (ev, c) = evt3_split(&words, at);
        assert_eq!((ev, c.invalid_vector_words, c.invalid_vector_events), (vec![on(0), on(12), on(20), (10, 5, 0, 1 << 12)], 0, 0), "masks, split at {at}");
    }
}

/// Parallel whole-file decoders: the parallel paths count what the serial paths count (the
/// stream's untimed entries, the trigger packets, chunks past the extent) and announce the clock epoch the same way.
#[test]
fn today_parallel_readers_count_as_serial() {
    let rows = |b: &EventBatch| (0..b.len()).map(|i| (b.x()[i], b.y()[i], b.p()[i], b.t()[i])).collect::<Vec<_>>();
    let g = Geometry::new(64, 16);
    let xml = info(&[(0, "events", "EVTS"), (1, "triggers", "TRIG")]);
    // the trigger packet after the first event packet: the parallel path reads it after its first, serial, packets
    let mut pkts = vec![
        Pkt { stream: 0, body: body(b"EVTS", &[ev(90, 1, 1, 1), ev(91, 2, 2, 1), ev(92, 3, 3, 0)]), elements: 3, ts_start: -1 },
        Pkt { stream: 0, body: body(b"EVTS", &[ev(100, 1, 2, 1)]), elements: 1, ts_start: 100 },
        Pkt { stream: 1, body: body(b"TRIG", &[trig(101), trig(102)]), elements: 2, ts_start: 101 },
    ];
    pkts.extend((0..20).map(|k| Pkt { stream: 0, body: body(b"EVTS", &[ev(200 + 2 * k, 1, 2, 1), ev(201 + 2 * k, 3, 4, 0)]), elements: 2, ts_start: 200 + 2 * k }));
    let file = aedat4(&xml, &pkts, true);
    let (mut serial, mut parallel) = (Aedat4Reader::new(Cursor::new(file.clone())).unwrap(), Aedat4Reader::new(Cursor::new(file)).unwrap());
    let s = serial.event_stream(None).unwrap().clone();
    let (mut a, mut b) = (EventBatch::new(g), EventBatch::new(g));
    serial.decode_stream(&s, &mut SoaSink::new(&mut a)).unwrap();
    parallel.decode_stream_parallel(&s, &mut SoaSink::new(&mut b), 4).unwrap();
    let l = parallel.ledger();
    assert_eq!(record(&l, Stage::Decode, Cause::UnsupportedEventClass), Some(Count::exact(Unit::Events, 2)), "parallel aedat4 triggers: {}", l.to_json());
    assert_eq!(record(&l, Stage::Decode, Cause::CorruptPacket), Some(Count::exact(Unit::Events, 3)), "parallel aedat4 untimed entry: {}", l.to_json());
    assert!(parallel.counters == serial.counters && rows(&a) == rows(&b) && a.marks() == b.marks(), "parallel aedat4 differs from serial: {:?} {:?}", parallel.counters, b.marks());
    let mut chunks: Vec<(u64, Vec<[u8; 16]>)> = (0..20).map(|k| (2 * k, vec![cd(5 + 2 * k as i64, 1, 2, 1), cd(6 + 2 * k as i64, 3, 4, 0)])).collect();
    chunks.push((40, vec![cd(99, 5, 6, 1), cd(100, 7, 8, 1)]));
    let file = hdf5(40, 2, &chunks);
    let (mut serial, mut parallel) = (Hdf5Reader::new(Cursor::new(file.clone())).unwrap(), Hdf5Reader::new(Cursor::new(file)).unwrap());
    let (mut a, mut b) = (EventBatch::new(g), EventBatch::new(g));
    serial.decode_all(&mut SoaSink::new(&mut a)).unwrap();
    parallel.decode_all_parallel(&mut SoaSink::new(&mut b), 4).unwrap();
    let l = parallel.ledger();
    assert_eq!(record(&l, Stage::Io, Cause::Unknown), Count::between(Unit::Events, 0, 2), "parallel hdf5 chunk past the extent: {}", l.to_json());
    assert!(parallel.counters == serial.counters && rows(&a) == rows(&b) && a.marks() == b.marks(), "parallel hdf5 differs from serial: {:?} {:?}", parallel.counters, b.marks());
}

/// The Python binding's packet-at-a-time AEDAT4 API: a traversal by `decode_packet` from packet 0
/// counts what `decode_stream` counts (the stream's untimed entries and the trigger packets) and announces the epoch.
#[test]
fn today_packet_api_counts_as_stream() {
    let rows = |b: &EventBatch| (0..b.len()).map(|i| (b.x()[i], b.y()[i], b.p()[i], b.t()[i])).collect::<Vec<_>>();
    let g = Geometry::new(64, 16);
    let xml = info(&[(0, "events", "EVTS"), (1, "triggers", "TRIG")]);
    let pkts = [
        Pkt { stream: 0, body: body(b"EVTS", &[ev(100, 1, 2, 1), ev(110, 3, 4, 0)]), elements: 2, ts_start: 100 },
        Pkt { stream: 0, body: body(b"EVTS", &[ev(120, 1, 1, 1), ev(121, 2, 2, 1), ev(122, 3, 3, 0)]), elements: 3, ts_start: -1 },
        Pkt { stream: 1, body: body(b"TRIG", &[trig(101), trig(102), trig(103)]), elements: 3, ts_start: 101 },
        Pkt { stream: 0, body: body(b"EVTS", &[ev(130, 5, 6, 1)]), elements: 1, ts_start: 130 },
    ];
    let file = aedat4(&xml, &pkts, true);
    let (mut whole, mut each) = (Aedat4Reader::new(Cursor::new(file.clone())).unwrap(), Aedat4Reader::new(Cursor::new(file)).unwrap());
    let s = whole.event_stream(None).unwrap().clone();
    let (mut a, mut b) = (EventBatch::new(g), EventBatch::new(g));
    whole.decode_stream(&s, &mut SoaSink::new(&mut a)).unwrap();
    for k in 0..each.packets.len() {
        each.decode_packet(k, &s, &mut SoaSink::new(&mut b)).unwrap();
    }
    let l = each.ledger();
    assert!(each.counters == whole.counters && rows(&a) == rows(&b) && a.marks() == b.marks(), "packet API differs from decode_stream: {:?} {}", each.counters, l.to_json());
    assert_eq!(l.events_lost(), Count::exact(Unit::Events, 6), "packet API, untimed entry and triggers: {}", l.to_json());
}
