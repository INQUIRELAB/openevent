mod fault_support;
use fault_support::*;
use unievent_aedat::Aedat4Reader;
use unievent_evidence::{Cause, Stage};

#[test]
fn bench_defect_cut_aedat4_returns_its_whole_packets_and_declares_the_cut() {
    let whole = file(&[(0, vec![100, 110]), (0, vec![120, 130]), (0, vec![140, 150])], false);
    let third = Aedat4Reader::new(std::io::Cursor::new(whole.clone())).unwrap().packets[2].offset - 8;
    for (cut, times, lost) in [(third as usize + 20, vec![100, 110, 120, 130], 20u64), (third as usize, vec![100, 110, 120, 130], 0)] {
        let bytes = whole[..cut].to_vec();
        let rd = Aedat4Reader::new(std::io::Cursor::new(bytes.clone()));
        assert!(rd.as_ref().is_ok_and(|rd| rd.counters.missing_table_at.is_some_and(|at| at >= cut as u64)), "CUT_AEDAT4_MUST_OPEN: {:?}", rd.as_ref().err());
        for mode in 0..3 {
            let (got, ledger) = decode(&bytes, mode, 0);
            assert_eq!(got, times, "CUT_AEDAT4_MUST_RETURN_THE_WHOLE_PACKETS");
            let cut_record = ledger.records().iter().find(|r| r.stage == Stage::Io && r.cause == Cause::TruncatedStream).map(|r| (r.bytes, r.first_offset));
            assert_eq!(cut_record, (lost > 0).then_some((lost, Some(third))), "CUT_MUST_BE_DECLARED_WITH_ITS_OFFSET: {}", ledger.to_json());
            assert!(ledger.records().iter().any(|r| r.stage == Stage::Io && r.cause == Cause::Unknown), "CUT_AEDAT4_END_MUST_STAY_UNPROVEN: {}", ledger.to_json());
            assert!(!ledger.is_clean() && ledger.anomalies().iter().any(|a| a.1 == "file_data_table_missing" && a.2 == 1), "CUT_AEDAT4_MUST_NAME_THE_MISSING_TABLE: {}", ledger.to_json());
        }
    }
    let (got, ledger) = decode(&whole, 0, 0);
    assert_eq!(got, vec![100, 110, 120, 130, 140, 150]);
    assert!(ledger.is_clean(), "{}", ledger.to_json());
}
