mod fault_support;
use fault_support::*;

#[test]
fn today_aedat_duplicate_packet_reports_only_its_time_descent() {
    let bytes = file(&[(0, vec![100, 110]), (0, vec![120, 130]), (0, vec![120, 130]), (0, vec![140, 150])], false);
    for mode in 0..4 {
        let (times, ledger) = decode(&bytes, mode, 0);
        assert_eq!(times, [100, 110, 120, 130, 120, 130, 140, 150]);
        assert!(regression(&ledger), "replayed AEDAT packet time stayed unreported: {}", ledger.to_json());
    }
    // Content repetition at equal timestamps is legal and supplies no anomaly evidence.
    let control = file(&[(0, vec![100, 100]), (0, vec![100, 100]), (0, vec![100, 100])], false);
    for mode in 0..4 { let (times, ledger) = decode(&control, mode, 0); assert_eq!(times, [100; 6]); assert!(ledger.is_clean(), "content repetition was treated as corruption: {}", ledger.to_json()); }
}
