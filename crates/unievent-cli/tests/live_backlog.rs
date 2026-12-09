#![cfg(target_os = "linux")]
extern crate unievent_backend_genx320 as real_genx320;
extern crate self as unievent_backend_genx320;
include!("support/live_device.rs");
#[allow(dead_code)]
#[path = "../src/live.rs"]
mod live;
type R = Result<(), Box<dyn std::error::Error>>;
fn usage_error(message: impl Into<String>) -> Box<dyn std::error::Error> { message.into().into() }

struct Scratch(std::path::PathBuf);
impl Drop for Scratch { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
fn report_number(report: &str, key: &str) -> u64 {
    report.split_whitespace().find_map(|field| field.strip_prefix(&format!("{key}=")))
        .unwrap_or_else(|| panic!("missing {key} in {report}")).parse().unwrap()
}

#[test]
fn today_live_drains_bounded_burst_after_consumer_pause() {
    FINITE_BURST.store(true, SeqCst);
    let scratch = Scratch(std::env::temp_dir().join(format!("event-vision-sdk-live-backlog-{}", std::process::id())));
    std::fs::create_dir_all(&scratch.0).unwrap();
    let out = scratch.0.join("burst.raw");
    let regs = scratch.0.join("receiver.txt");
    std::fs::write(&regs, "CSI2_DISCARDS_OVERFLOW 0x0\nCSI2_DISCARDS_INACTIVE 0x0\nCSI2_DISCARDS_UNMATCHED 0x0\nCSI2_DISCARDS_LEN_LIMIT 0x0\n").unwrap();
    let args = ["capture", "--secs", "60", "--out", out.to_str().unwrap(), "--i2c", "none", "--csi2-regs", regs.to_str().unwrap()]
        .map(str::to_string);
    let result = live::with_receiver_test_control(FixtureReceiver::new(), || live::run(&args));
    let report = std::fs::read_to_string(out.with_extension("raw.ledger.txt")).unwrap();
    eprintln!("BACKLOG_WITNESS: dma_buffers=32 retained_packet_capacity={} pause_released_at={} acquired={}",
        cli_credits(), PAUSE_RELEASED_AT.load(SeqCst), ACQUIRED.load(SeqCst));
    assert_eq!(PAUSE_RELEASED_AT.load(SeqCst), BURST_FRAMES, "fixture must retain the first delivery through the entire finite burst");
    assert!(result.as_ref().map_or_else(|e| e.to_string().contains("declared losses of unknown count"), |_| true), "BOUNDED_BACKLOG_MUST_DRAIN: result={result:?}; report={report}");
    assert!(DROPPED.load(SeqCst) && ACQUIRED.load(SeqCst) == BURST_FRAMES, "finite source must end and join after the exact burst");
    let recorded = std::fs::read(&out).unwrap();
    let header_end = recorded.windows(6).position(|bytes| bytes == b"% end\n").unwrap() + 6;
    let expected: Vec<u8> = (1..=BURST_FRAMES).flat_map(|i|
        [0x8000_0000_0000_0000u64 | (i as u64) << 32, 0x0000_0001_0000_0001]
            .into_iter().flat_map(u64::to_le_bytes)).collect();
    assert_eq!(&recorded[header_end..], expected.as_slice(), "BOUNDED_BACKLOG_PAYLOAD_MUST_MATCH: every frame payload must survive the pause");
    assert_eq!(report_number(&report, "frames"), BURST_FRAMES as u64);
    assert_eq!(report_number(&report, "received_data_records"), BURST_FRAMES as u64);
    assert_eq!(report_number(&report, "payload_bytes"), expected.len() as u64);
    let received = report_number(&report, "received_records");
    let admitted = report_number(&report, "admitted_records");
    assert!(received > BURST_FRAMES as u64 && received == admitted && report_number(&report, "lane_lost") == 0,
        "BOUNDED_BACKLOG_RECORDS_MUST_CLOSE: received={received}; admitted={admitted}; report={report}");
    assert!(report.contains("lane_ended=\"source_ended\"") && report.contains("declared_complete=true") && !report.contains("\"cause\":\"QueueOverflow\""),
        "BOUNDED_BACKLOG_MUST_BE_DECLARED_CLEAN: {report}");
}
