//! Same-window timestamp descents from the damaged-recording audit (2026-10-22).
//! Frozen source words, not SDK encoder output, establish the real-fault oracles.
use std::io::Cursor;
use unievent_core::{AosBatch, Each, EventCD, Geometry};
use unievent_evt::{Decoder, Evt2Decoder, Evt21Decoder, TimeBase, WordOrder};
use unievent_evidence::{Cause, LossLedger, Stage};
use unievent_raw::RawReader;
use unievent_stream::{EventBatch, SoaSink};

type Cd = (u16, u16, u8, i64);
fn b2(words: &[u32]) -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() }
fn b21(words: &[u64], order: WordOrder) -> Vec<u8> {
    words.iter().flat_map(|&w| if order == WordOrder::Native { w } else { w.rotate_left(32) }.to_le_bytes()).collect()
}
fn cd2(t: u32, x: u32) -> u32 { t << 22 | x << 11 | 1 }
fn cd21(t: u64, mask: u64) -> u64 { t << 54 | 1 << 32 | mask }
fn rows(batch: &EventBatch) -> Vec<Cd> {
    (0..batch.len()).map(|i| (batch.x()[i], batch.y()[i], batch.p()[i], batch.t()[i])).collect()
}
fn evidence(d: &impl Decoder, count: u64) {
    assert_eq!(d.counters().cd_time_regressions, count, "CD_DESCENT_MUST_BE_COUNTED");
    let mut ledger = LossLedger::new();
    ledger.add_decoder(d.counters(), true);
    let records: Vec<_> = ledger.records().into_iter().filter(|r| r.cause == Cause::TimestampRegression).collect();
    assert_eq!(records.len(), usize::from(count > 0));
    if let Some(r) = records.first() {
        assert_eq!((r.stage, r.events.lo(), r.events.hi()), (Stage::Decode, 0, None));
    }
}
fn paths<D: Decoder>(new: impl Fn() -> D, bytes: &[u8], expected: &[i64], count: u64) {
    let mut oracle = Vec::new();
    let mut d = new();
    d.decode(bytes, &mut Each(|x, y, p, t| oracle.push((x, y, p, t))));
    d.finish(&mut Each(|x, y, p, t| oracle.push((x, y, p, t))));
    assert_eq!(oracle.iter().map(|r| r.3).collect::<Vec<_>>(), expected);
    evidence(&d, count);
    for chunk in [1, 3, 7, 8, 17, bytes.len().max(1)] {
        let mut d = new();
        let mut got = Vec::new();
        for b in bytes.chunks(chunk) { d.decode(b, &mut Each(|x, y, p, t| got.push((x, y, p, t)))); }
        d.finish(&mut Each(|x, y, p, t| got.push((x, y, p, t))));
        assert_eq!(got, oracle, "scalar chunk {chunk}");
        evidence(&d, count);
        for slots in [1, 5, 4096] {
            let mut d = new();
            let mut got = Vec::new();
            {
                let mut sink = AosBatch::with_buffer(|s: &[EventCD]| got.extend(s.iter().map(|e| (e.x, e.y, e.p as u8, e.t))), vec![EventCD::default(); slots + 32]);
                for b in bytes.chunks(chunk) { d.decode(b, &mut sink); }
                d.finish(&mut sink);
            }
            assert_eq!(got, oracle, "slots {slots} chunk {chunk}");
            evidence(&d, count);
        }
        let mut d = new();
        let mut got = EventBatch::new(Geometry::MAX_EVT);
        {
            let mut sink = SoaSink::new(&mut got);
            for b in bytes.chunks(chunk) { d.decode(b, &mut sink); }
            d.finish(&mut sink);
        }
        assert_eq!(rows(&got), oracle, "columns chunk {chunk}");
        evidence(&d, count);
    }
}

#[test]
fn today_evt2_same_window_faults_report_cd_descents() {
    // real_sparklers_duplicate_chunk.raw, SHA256
    // 5ca545149b1c1bd9a0ddae33a1fd15b945c7c20340c33597bd77fd7c4b2098e5.
    // Verbatim source bytes [1056246,1056250) + [1057546,1057558).
    // Original event 261751: 913757743 -> 913757712 (low 47 -> 16).
    let real = b2(&[0x80d9_db58, 0x1bc2_59bd, 0x80d9_db58, 0x140c_99c9]);
    paths(|| Evt2Decoder::new().with_time_base(TimeBase::Absolute), &real, &[913757743, 913757712], 1);
}

#[test]
fn evt2_minimal_cd_descents_use_the_immediate_predecessor() {
    // Minimal independent case, with equality and recovery below the previous maximum:
    // immediate predecessors give 2 descents, not a count against the high-water mark.
    let minimal = b2(&[0x8000_0001, cd2(47, 1), cd2(16, 2), cd2(16, 2), cd2(30, 3), cd2(20, 4), cd2(25, 5)]);
    paths(|| Evt2Decoder::new().with_time_base(TimeBase::Absolute), &minimal, &[111, 80, 80, 94, 84, 89], 2);
    paths(Evt2Decoder::new, &minimal, &[47, 16, 16, 30, 20, 25], 2);
}

#[test]
fn today_evt21_same_window_faults_report_cd_descents() {
    // real_wave2_backward_clock.raw, SHA256
    // 548b96cc42706fde9904082d2639bb4676cd3c9ff20215a6bd03cd485cb89c56.
    // Verbatim native bytes [38311341,38311349) + [38311453,38311477).
    // Original event 4400749: 6261437 -> 6261376 (low 61 -> 0).
    for order in [WordOrder::Native, WordOrder::Legacy] {
        let real = b21(&[0x8001_7e2a_0000_0000, 0x1f49_00fb_8000_0000, 0x8001_7e2a_0000_0000, 0x1008_0096_0100_0000], order);
        paths(|| Evt21Decoder::new().with_word_order(order).with_time_base(TimeBase::Absolute), &real, &[6261437, 6261376], 1);
    }
}

#[test]
fn evt21_minimal_cd_descents_use_the_immediate_predecessor() {
    for order in [WordOrder::Native, WordOrder::Legacy] {
        let minimal = b21(&[0x8000_0001_0000_0000, cd21(61, 1), cd21(0, 3), cd21(0, 1), cd21(30, 1), cd21(20, 7), cd21(25, 1)], order);
        paths(|| Evt21Decoder::new().with_word_order(order).with_time_base(TimeBase::Absolute), &minimal, &[125, 64, 64, 64, 94, 84, 84, 84, 89], 2);
        paths(|| Evt21Decoder::new().with_word_order(order), &minimal, &[61, 0, 0, 0, 30, 20, 20, 20, 25], 2);
        let mut d = Evt21Decoder::new().with_word_order(order).with_time_base(TimeBase::Absolute);
        let mut times = Vec::new();
        for words in [&[0x8000_0001_0000_0000, cd21(61, 1)][..], &[cd21(0, 3)][..]] {
            let mut bytes = b21(words, order);
            // EOF is recognized on stored words in both modes.
            bytes.extend(0xe000_0019_0000_0000u64.to_le_bytes());
            assert!(d.decode_frame(&bytes, &mut Each(|_, _, _, t| times.push(t))).marker);
        }
        assert_eq!(times, [125, 64, 64]);
        evidence(&d, 1);
    }
}

#[test]
fn today_evt21_word_path_descents_are_counted() {
    for order in [WordOrder::Native, WordOrder::Legacy] {
        let words = b21(&[0x8000_0001_0000_0000, cd21(61, 0b11), cd21(0, 0b11), cd21(5, 0b101)], order);
        paths(|| Evt21Decoder::new().with_word_order(order).with_time_base(TimeBase::Absolute), &words, &[125, 125, 64, 64, 69, 69], 1);
    }
}

#[test]
fn emitted_cd_history_ignores_controls_drops_and_empty_vectors() {
    // Controls and a dropped CD must not replace the immediately previous emitted CD.
    let bytes = b2(&[0x8000_0001, cd2(40, 1), 0xafc0_0000, 0xefc0_0014, 0xf000_0000, cd2(63, 100), cd2(50, 1), cd2(10, 100), cd2(45, 1)]);
    paths(|| Evt2Decoder::new().with_geometry(Geometry::new(32, 32)).with_time_base(TimeBase::Absolute), &bytes, &[104, 114, 109], 1);
    for order in [WordOrder::Native, WordOrder::Legacy] {
        let bytes = b21(&[0x8000_0001_0000_0000, cd21(40, 1), 0xafc0_0000_0000_0000, 0xefc0_0014_0000_0000, cd21(63, 0), cd21(63, 1) | 100 << 43, cd21(50, 1), cd21(10, 0), cd21(45, 3)], order);
        paths(|| Evt21Decoder::new().with_word_order(order).with_geometry(32, 32).with_time_base(TimeBase::Absolute), &bytes, &[104, 114, 109, 109], 1);
    }
}

#[test]
fn counted_wraps_stay_comparable_and_clock_resets_clear_cd_history() {
    let words2 = [0x8fff_ffff, cd2(63, 1), 0x8000_0000, cd2(0, 1), cd2(63, 1), cd2(0, 1), 0x8000_0064, cd2(63, 1), 0x8000_0032, cd2(0, 1)];
    paths(|| Evt2Decoder::new().with_time_base(TimeBase::Absolute), &b2(&words2), &[(1 << 34) - 1, 1 << 34, (1 << 34) + 63, 1 << 34, (1 << 34) + 6463, 3200], 1);
    for order in [WordOrder::Native, WordOrder::Legacy] {
        let words = [0x8fff_ffff_0000_0000, cd21(63, 1), 0x8000_0000_0000_0000, cd21(0, 1), cd21(63, 1), cd21(0, 1), 0x8000_0064_0000_0000, cd21(63, 1), 0x8000_0032_0000_0000, cd21(0, 1)];
        paths(|| Evt21Decoder::new().with_word_order(order).with_time_base(TimeBase::Absolute), &b21(&words, order), &[(1 << 34) - 1, 1 << 34, (1 << 34) + 63, 1 << 34, (1 << 34) + 6463, 3200], 1);
    }
}

#[cfg(unix)]
#[test]
fn evt2_parallel_ranges_count_interior_and_seam_descents_once() {
    let dir = std::env::temp_dir().join(format!("event_vision_sdk_evt2_regress_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("same-window.raw");
    let mut bytes = b"% format EVT2;width=32;height=32\n% end\n".to_vec();
    // With one word per range, controls-only and dropped-only ranges must retain history.
    let payload = b2(&[0x8000_0001, cd2(47, 1), 0xf000_0000, cd2(63, 100), cd2(16, 2), cd2(30, 3), cd2(20, 4), cd2(25, 5)]);
    bytes.extend(&payload);
    std::fs::write(&path, bytes).unwrap();
    for chunk in [4, 5, 8, 13] {
        for range in [4, 8, 12, 4096] {
            let mut reader = RawReader::open_with(&path, TimeBase::Absolute).unwrap().with_workers(2).with_chunk_size(chunk).with_range_bytes(range);
            let mut batch = EventBatch::new(Geometry::new(32, 32));
            reader.decode_all(&mut SoaSink::new(&mut batch)).unwrap();
            let ledger = reader.ledger();
            assert!(reader.parallel_ranges() > 0, "parallel test took serial fallback");
            assert_eq!(batch.t(), [111, 80, 94, 84, 89]);
            assert_eq!(reader.decoder.counters().cd_time_regressions, 2, "RANGE_SEAM_DESCENT_MUST_BE_COUNTED");
            assert!(!ledger.records().iter().any(|r| r.cause == Cause::TimestampRegression), "A_DESCENT_INSIDE_ONE_TIME_HIGH_UNIT_IS_A_NOTE");
            assert!(ledger.anomalies().iter().any(|a| a.1 == "cd_subunit_regressions" && a.2 == 2), "A_DESCENT_INSIDE_ONE_TIME_HIGH_UNIT_IS_COUNTED: {:?}", ledger.anomalies());
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn raw_chunked_paths_publish_the_existing_temporal_ledger_cause() {
    for (header, payload, expected) in [
        ("% format EVT2;width=32;height=32\n% end\n", b2(&[0x8000_0001, cd2(47, 1), cd2(16, 2)]), vec![111, 80]),
        ("% format EVT21;width=32;height=32\n% end\n", b21(&[0x8000_0001_0000_0000, cd21(61, 1), cd21(0, 3)], WordOrder::Native), vec![125, 64, 64]),
    ] {
        let mut bytes = header.as_bytes().to_vec(); bytes.extend(payload);
        for chunk in [1, 7, 64] {
            let mut reader = RawReader::new(Cursor::new(&bytes), TimeBase::Absolute).unwrap().with_chunk_size(chunk);
            let (batch, ledger) = reader.read_all().unwrap();
            assert_eq!(batch.t(), expected);
            let record = ledger.records().into_iter().find(|r| r.cause == Cause::TimestampRegression).unwrap();
            assert_eq!((record.stage, record.events.lo(), record.events.hi()), (Stage::Decode, 0, None));
        }
    }
}

#[test]
fn evt2_fork_decode_absorb_retains_history_through_empty_ranges() {
    for time_base in [TimeBase::Absolute, TimeBase::FirstTimeHigh] {
        let mut d = Evt2Decoder::new().with_geometry(Geometry::new(32, 32)).with_time_base(time_base);
        let mut got = Vec::new();
        d.decode(&b2(&[0x8000_0001, cd2(47, 1)]), &mut Each(|_, _, _, t| got.push(t)));
        for words in [vec![0xf000_0000], vec![cd2(63, 100)], vec![cd2(16, 1), cd2(30, 1)], vec![0x8000_0001], vec![cd2(20, 1), cd2(25, 1)]] {
            let mut f = d.fork(d.state().unwrap());
            // Byte carry and ordinary decode are supported by range forks as well as fill_rows.
            for byte in b2(&words).chunks(1) { f.decode(byte, &mut Each(|_, _, _, t| got.push(t))); }
            d.absorb(&f);
        }
        assert_eq!(got, if time_base == TimeBase::Absolute { vec![111, 80, 94, 84, 89] } else { vec![47, 16, 30, 20, 25] });
        assert_eq!(d.counters().cd_time_regressions, 2, "FORK_DECODE_SEAM_MUST_BE_COUNTED");
    }
}

#[test]
fn evt2_fork_absorb_clock_reset_clears_the_cd_predecessor() {
    for empty in [false, true] {
        for time_base in [TimeBase::Absolute, TimeBase::FirstTimeHigh] {
            let mut d = Evt2Decoder::new().with_time_base(time_base);
            d.decode(&b2(&[0x8000_0064, cd2(47, 1)]), &mut Each(|_, _, _, _| {}));
            let mut f = d.fork(d.state().unwrap());
            f.decode(&b2(&[0x8000_0032]), &mut Each(|_, _, _, _| {}));
            if !empty { f.decode(&b2(&[cd2(0, 1)]), &mut Each(|_, _, _, _| {})); }
            d.absorb(&f);
            if empty { d.decode(&b2(&[cd2(0, 1)]), &mut Each(|_, _, _, _| {})); }
            assert_eq!(d.counters().cd_time_regressions, 0, "RESET_RANGE_MUST_CLEAR_CD_HISTORY");
        }
    }
    // A descent at a range's first CD still counts when that range resets later, even if it ends at the reset.
    for after_reset in [false, true] {
        let mut d = Evt2Decoder::new().with_time_base(TimeBase::Absolute);
        d.decode(&b2(&[0x8000_0064, cd2(47, 1)]), &mut Each(|_, _, _, _| {}));
        let mut f = d.fork(d.state().unwrap());
        f.decode(&b2(&[cd2(16, 1), 0x8000_0032]), &mut Each(|_, _, _, _| {}));
        if after_reset { f.decode(&b2(&[cd2(0, 1)]), &mut Each(|_, _, _, _| {})); }
        d.absorb(&f);
        d.decode(&b2(&[cd2(0, 1)]), &mut Each(|_, _, _, _| {}));
        assert_eq!(d.counters().cd_time_regressions, 1, "PRE_RESET_RANGE_SEAM_MUST_STILL_COUNT");
    }
}

#[test]
fn evt2_file_ledger_verdict_and_sites_are_the_same_on_every_platform() {
    let dir = std::env::temp_dir().join(format!("event_vision_sdk_evt2_platform_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("subunit.raw");
    let mut bytes = b"% format EVT2;width=32;height=32\n% end\n".to_vec();
    bytes.extend(b2(&[0x8000_0001, cd2(47, 1), cd2(16, 2), 0x3000_0000]));
    std::fs::write(&path, bytes).unwrap();
    let mut reader = RawReader::open_with(&path, TimeBase::Absolute).unwrap();
    let (batch, ledger) = reader.read_all().unwrap();
    assert_eq!(batch.t(), [111, 80]);
    assert!(!ledger.records().iter().any(|r| r.cause == Cause::TimestampRegression), "SUBUNIT_DESCENT_IN_A_FILE_IS_A_NOTE_ON_EVERY_PLATFORM: {:?}", ledger.records());
    assert!(ledger.anomalies().iter().any(|a| a.1 == "cd_subunit_regressions" && a.2 == 1), "{:?}", ledger.anomalies());
    let reserved = ledger.records().into_iter().find(|r| r.cause == Cause::ReservedWord).unwrap();
    assert!(reserved.first_offset.is_some(), "RESERVED_WORD_IS_PLACED_ON_EVERY_PLATFORM: {reserved:?}");
    assert!(!ledger.sites().is_empty());
    drop(reader);
    std::fs::remove_dir_all(dir).unwrap();
}
