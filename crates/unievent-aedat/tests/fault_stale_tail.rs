mod fault_support;
use fault_support::*;

#[test]
fn today_aedat_stale_tail_reports_its_backward_packet_boundary() {
    let bytes = file(&[(0, vec![100, 110]), (0, vec![120, 130]), (0, vec![140, 150]), (0, vec![100, 110])], false);
    for mode in 0..4 {
        let (times, ledger) = decode(&bytes, mode, 0);
        assert_eq!(times, [100, 110, 120, 130, 140, 150, 100, 110]);
        assert!(regression(&ledger), "stale AEDAT tail stayed unreported: {}", ledger.to_json());
        assert!(!ledger.is_clean());
    }
    let control = file(&[(0, vec![100, 110]), (0, vec![120, 130]), (0, vec![140, 150])], false);
    for mode in 0..4 { let (_, ledger) = decode(&control, mode, 0); assert!(ledger.is_clean(), "valid tail changed: {}", ledger.to_json()); }
}
