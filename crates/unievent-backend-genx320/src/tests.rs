use super::*;

#[test]
fn today_default_openers_clear_before_requeue() {
    let failures = v4l2::tests::default_opener_failures();
    assert!(failures.is_empty(), "default opener queued stale DMA bytes: {}", failures.join("; "));
}

#[test]
fn today_unknown_sensor_refused_before_streaming() {
    let failures = v4l2::tests::unidentified_device_refusals();
    assert!(failures.is_empty(), "unidentified sensor reached streaming: {}", failures.join("; "));
}

#[test]
fn today_media_graph_admits_pi_before_chip_read() {
    let failures = v4l2::tests::media_graph_admission_failures();
    assert!(failures.is_empty(), "Pi media graph admission failed: {}", failures.join("; "));
}

#[test]
fn today_media_graph_rejects_foreign_before_streaming() {
    let failures = v4l2::tests::media_graph_foreign_failures();
    assert!(failures.is_empty(), "foreign media graph reached streaming: {}", failures.join("; "));
}

#[test]
fn withheld_empty_proof_scans_stopping_word_suffix_and_entire_fill() {
    let bytes = |words: &[u64]| words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>();
    let marker = 0xE7C0_0019_0000_0000;
    let cd = 0x0000_0001_0000_0001;
    assert_eq!(verified_empty_tail(&bytes(&[cd, marker, 0, 0]), 8, 8), Some(8));
    assert_eq!(verified_empty_tail(&bytes(&[cd, cd, 0]), 8, 8), Some(0), "stopping word was skipped");
    assert_eq!(verified_empty_tail(&bytes(&[cd, marker, 0, cd, 0]), 8, 24), Some(8), "first zero hid a later CD word");
    assert_eq!(verified_empty_tail(&bytes(&[cd, marker, 0, cd]), 8, 8), None, "nonzero trailing fill was ignored");
    assert_eq!(verified_empty_tail(&[1, 0, 0], 0, 3), Some(0), "partial word certified");
    assert_eq!(verified_empty_tail(&[0; 8], 1, 7), None, "unaligned word certified");
    assert_eq!(verified_empty_tail(&[0; 8], 8, 1), None);
    assert_eq!(verified_empty_tail(&[0; 8], usize::MAX, 8), None);
}
