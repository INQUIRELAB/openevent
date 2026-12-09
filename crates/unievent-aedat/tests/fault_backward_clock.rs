mod fault_support;
use fault_support::*;
use unievent_core::{Each, Geometry};
use unievent_stream::{EventBatch, SoaSink};

#[test]
fn today_aedat_backward_clock_is_reported_without_dropping_events() {
    // A packet's own vector descends, and a later packet begins behind the previous packet.
    let packets = [(0, vec![100, 110]), (0, vec![90, 80]), (0, vec![120, 130])];
    let bytes = file(&packets, false);
    for mode in 0..4 {
        let (times, ledger) = decode(&bytes, mode, 0);
        assert_eq!(times, [100, 110, 90, 80, 120, 130], "events changed at mode {mode}");
        assert!(regression(&ledger), "AEDAT backward time stayed unreported: {}", ledger.to_json());
        let r = ledger.records().into_iter().find(|r| r.cause == unievent_evidence::Cause::TimestampRegression).unwrap();
        assert_eq!((r.events.lo(), r.events.hi()), (0, None));
        assert!(!ledger.is_clean());
    }
}

#[test]
fn aedat_equal_time_reset_capability_and_separate_streams_stay_unchanged() {
    for packets in [vec![(0, vec![100, 100]), (0, vec![100, 100])], vec![(0, vec![100, 110]), (1, vec![10, 20]), (0, vec![120, 130]), (1, vec![30, 40])]] {
        let bytes = file(&packets, false);
        for mode in 0..4 { for id in [0, 1] {
            if !packets.iter().any(|p| p.0 == id) { continue; }
            let (_, ledger) = decode(&bytes, mode, id); assert!(ledger.is_clean(), "valid control changed: {}", ledger.to_json());
        }}
    }
    let bytes = file(&[(0, vec![100, 90]), (0, vec![80, 70])], true);
    for mode in 0..4 { let (_, ledger) = decode(&bytes, mode, 0); assert!(regression(&ledger), "empty trigger metadata suppressed event chronology: {}", ledger.to_json()); }
}

#[test]
fn aedat_repeated_and_random_access_traversals_do_not_invent_file_regressions() {
    let bytes = file(&[(0, vec![100, 110]), (0, vec![120, 130]), (0, vec![140, 150]), (1, vec![10, 20])], false);
    let mut rd = reader(&bytes); let stream = rd.streams[0].clone(); let other = rd.streams[1].clone();
    for _ in 0..2 { let mut batch = EventBatch::new(Geometry::new(100, 100)); rd.decode_stream_parallel(&stream, &mut SoaSink::new(&mut batch), 2).unwrap(); assert!(rd.ledger().is_clean()); }
    for (i, s) in [(2, &stream), (1, &stream), (3, &other), (2, &stream)] { rd.decode_packet(i, s, &mut Each(|_, _, _, _| {})).unwrap(); }
    assert!(rd.ledger().is_clean(), "caller access order became a file fault: {}", rd.ledger().to_json());
}

#[test]
fn aedat_internal_packet_descent_is_observed_without_a_boundary_descent() {
    let bytes = file(&[(0, vec![50, 60]), (0, vec![100, 90]), (0, vec![110, 120])], false);
    for mode in 0..4 {
        let (times, ledger) = decode(&bytes, mode, 0);
        assert_eq!(times, [50, 60, 100, 90, 110, 120]);
        assert!(regression(&ledger), "within-packet descent was ignored: {}", ledger.to_json());
    }
}
