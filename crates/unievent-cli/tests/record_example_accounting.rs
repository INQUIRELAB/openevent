//! The book's archive boundary includes packets missed by either the writer or its lane.
#[allow(dead_code)]
#[path = "../../../docs/examples/src/record_1.rs"]
mod record_example;

#[test]
fn record_example_counts_all_unrecorded_packets() {
    for (written, unwritten, lost, admitted, expected) in [
        (201, 0, 0, 201, 0),
        (66, 135, 0, 201, 135),
        (66, 134, 1, 201, 135),
        (66, 82, 53, 201, 135),
    ] {
        let actual = record_example::unrecorded_packets(written, unwritten, lost, admitted).map_err(|e| e.kind());
        assert_eq!(actual, Ok(expected), "RECORD_EXAMPLE_UNRECORDED_MUST_INCLUDE_LANE_LOSS");
    }
}

#[test]
fn record_example_rejects_unbalanced_packet_counts() {
    let actual = record_example::unrecorded_packets(66, 134, 0, 201).map_err(|e| e.kind());
    assert_eq!(actual, Err(std::io::ErrorKind::InvalidData), "RECORD_EXAMPLE_PACKET_TOTAL_MUST_BALANCE");
}

#[test]
fn record_example_rejects_packet_count_overflow() {
    for counts in [(0, u64::MAX, 1, 0), (u64::MAX, 1, 0, 0)] {
        let actual = record_example::unrecorded_packets(counts.0, counts.1, counts.2, counts.3).map_err(|e| e.kind());
        assert_eq!(actual, Err(std::io::ErrorKind::InvalidData), "RECORD_EXAMPLE_PACKET_TOTAL_MUST_NOT_WRAP");
    }
}
