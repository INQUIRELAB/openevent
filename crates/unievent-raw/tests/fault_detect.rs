//! Audit regression: a replayed EVT3 chunk repeats older CD time within one source.
//! LOW can interleave between sources; only emitted CD of the same source is comparable.
use std::io::Cursor;
use unievent_core::{Each, Geometry};
use unievent_evt::{Decoder, Evt3Decoder, TimeBase};
use unievent_raw::RawReader;

fn regression(ledger: &unievent_evidence::LossLedger) -> Option<unievent_evidence::LossRecord> {
    ledger.records().into_iter().find(|r| r.cause == unievent_evidence::Cause::TimestampRegression)
}

#[test]
fn today_evt3_duplicate_chunk_reports_cd_time_regression() {
    let bytes = include_bytes!("../fixtures/fault_detect_evt3_duplicate_chunk.raw");
    let expected: Vec<i64> = (0..48).chain(32..48).chain(48..128).map(|i| 128 + 64 * i).collect();
    let at = bytes.windows(6).position(|w| w == b"% end\n").unwrap() + 6;
    let words: Vec<u16> = bytes[at..].chunks_exact(2).map(|w| u16::from_le_bytes([w[0], w[1]])).collect();
    let (times, plain) = ledger(&words, Geometry::new(320, 320));
    assert_eq!(times, expected, "a sink that lends nothing gets the same events");
    assert!(regression(&plain).is_some(), "a sink that lends nothing must report the replay too: {}", plain.to_json());
    for chunk in [1, 2, 3, 7, 256, bytes.len()] {
        let mut reader = RawReader::new(Cursor::new(bytes), TimeBase::Absolute).unwrap().with_chunk_size(chunk);
        let (batch, ledger) = reader.read_all().unwrap();
        assert_eq!(batch.t(), expected, "the replayed events must remain delivered at chunk {chunk}");
        let indices: Vec<u16> = (0..48).chain(32..48).chain(48..128).collect();
        assert_eq!(batch.x(), indices.iter().map(|i| 7 * i % 200).collect::<Vec<_>>());
        assert_eq!(batch.y(), indices.iter().map(|i| 11 * i % 200).collect::<Vec<_>>());
        assert_eq!(batch.p(), indices.iter().map(|i| (i % 2) as u8).collect::<Vec<_>>());
        let record = regression(&ledger);
        assert!(record.is_some(), "same-source replay stayed unreported: {}", ledger.to_json());
        let record = record.unwrap();
        assert_eq!(record.stage, unievent_evidence::Stage::Decode);
        assert_eq!((record.events.lo(), record.events.hi()), (0, None), "a descent proves no exact lost count");
        assert!(!ledger.is_clean());
    }
}

fn ledger(words: &[u16], geometry: Geometry) -> (Vec<i64>, unievent_evidence::LossLedger) {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut decoder = Evt3Decoder::new(geometry).with_time_base(TimeBase::Absolute);
    let mut times = Vec::new();
    for byte in bytes.chunks(1) { decoder.decode(byte, &mut Each(|_, _, _, t| times.push(t))); }
    decoder.finish(&mut Each(|_, _, _, t| times.push(t)));
    let mut ledger = unievent_evidence::LossLedger::new();
    ledger.add_decoder(decoder.counters(), true);
    (times, ledger)
}

#[test]
fn evt3_valid_source_interleaving_and_wraps_add_no_temporal_record() {
    for words in [
        vec![0x8000, 0x6064, 0x0001, 0x2001, 0x605a, 0xa001, 0x606e, 0x2002],
        vec![0x8000, 0x6064, 0x0001, 0x2001, 0x605a, 0xe014, 0xf000, 0xf000, 0x7000, 0x606e, 0x2002],
        vec![0x8000, 0x6064, 0x0001, 0x2001, 0x605a, 0x0801, 0x2002, 0x606e, 0x0001, 0x2003],
        vec![0x8000, 0x6064, 0x0001, 0x2001, 0x8000, 0x6064, 0x2001],
        vec![0x8000, 0x6064, 0x0001, 0x2001, 0x8000, 0x2001],
        vec![0x8000, 0x6fff, 0x0001, 0x2001, 0x8001, 0x6000, 0x2002],
        vec![0x8fff, 0x6fff, 0x0001, 0x2001, 0x8000, 0x6000, 0x2002],
    ] {
        let (_, evidence) = ledger(&words, Geometry::new(320, 320));
        assert!(regression(&evidence).is_none(), "legal interleaving or wrap reported: {}", evidence.to_json());
    }
    // Preserve the decoder's existing Y semantics; a large geometry also exercises both source histories.
    let (times, evidence) = ledger(&[0x8000, 0x6064, 0x0001, 0x2001, 0x605a, 0x0801, 0x2002, 0x606e, 0x0001, 0x2003], Geometry::new(4096, 4096));
    assert_eq!(times, [100, 90, 110]);
    assert!(regression(&evidence).is_none(), "two CD source histories were combined");
}

#[test]
fn evt3_scalar_and_vector_paths_report_only_emitted_cd_regressions() {
    for words in [
        vec![0x8000, 0x6064, 0x0001, 0x2001, 0x605a, 0x2002],
        vec![0x8000, 0x6064, 0x0001, 0x2001, 0x605a, 0x0002, 0x2002],
        vec![0x8000, 0x6064, 0x0001, 0x2001, 0x605a, 0x3000, 0x4001, 0x4000, 0x5000],
    ] {
        let (times, evidence) = ledger(&words, Geometry::new(320, 320));
        assert_eq!(times, [100, 90]);
        assert!(regression(&evidence).is_some(), "CD emission path skipped its temporal record: {}", evidence.to_json());
    }
    let (_, evidence) = ledger(&[0x8000, 0x6064, 0x0001, 0x2001, 0x605a, 0x3000, 0x4000, 0x4000, 0x5000, 0x606e, 0x2002], Geometry::new(320, 320));
    assert!(regression(&evidence).is_none(), "an empty vector is no emitted CD source event");
}

#[test]
fn evt3_audit_valid_control_has_only_unchanged_eof_record() {
    let bytes = include_bytes!("../fixtures/fault_detect_evt3_control.raw");
    let mut reader = RawReader::new(Cursor::new(bytes), TimeBase::Absolute).unwrap();
    let (batch, evidence) = reader.read_all().unwrap();
    assert_eq!(batch.len(), 128);
    assert_eq!(batch.t(), (0..128).map(|i| 128 + 64 * i).collect::<Vec<_>>());
    let records = evidence.records();
    assert_eq!(records.len(), 1);
    assert_eq!((records[0].stage, records[0].cause), (unievent_evidence::Stage::Io, unievent_evidence::Cause::Unknown));
    assert_eq!((records[0].events.lo(), records[0].events.hi()), (0, None));
    assert!(evidence.anomalies().is_empty());
}
