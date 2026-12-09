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
fn today_runtime_failure_retains_started_session_progress() {
    CLEAR_ACCOUNTING.store(true, SeqCst);
    let scratch = Scratch(std::env::temp_dir().join(format!("event-vision-sdk-live-runtime-failure-{}", std::process::id())));
    std::fs::create_dir_all(&scratch.0).unwrap();
    let out = scratch.0.join("runtime.raw");
    // The finite fixture ends this run; the duration is only a watchdog for a broken termination path.
    let args = ["capture", "--secs", "60", "--out", out.to_str().unwrap(), "--i2c", "none", "--csi2-regs", "none"]
        .map(str::to_string);
    let error = live::run(&args).expect_err("missing backend accounting is a runtime failure").to_string();
    let report = std::fs::read_to_string(out.with_extension("raw.ledger.txt")).unwrap();
    assert!(error.contains("backend left no accounting") && CUTOFF.load(SeqCst) && DROPPED.load(SeqCst) && REMOVED_FRAMES.load(SeqCst) >= FRAMES,
        "fixture must remove final accounts after real acquisition and join: error={error}; cutoff={}; dropped={}; removed_frames={}", CUTOFF.load(SeqCst), DROPPED.load(SeqCst), REMOVED_FRAMES.load(SeqCst));
    assert!(report.contains("session_started=true") && !report.contains("session_started=false"),
        "RUNTIME_FAILURE_MUST_RETAIN_PROGRESS: {report}");
    assert!(report.contains("report_incomplete=true") && report.contains("source_accounting=\"unavailable\"") && report.contains("frames=null") && report.contains("source_events=null"),
        "RUNTIME_FAILURE_MUST_LABEL_UNKNOWN_SOURCE_COUNTS: {report}");
    let received = report_number(&report, "received_records");
    let admitted = report_number(&report, "admitted_records");
    assert!(received > 0 && admitted == received, "RUNTIME_FAILURE_MUST_RETAIN_RECORDS: received={received}; admitted={admitted}; report={report}");
    assert_eq!(report_number(&report, "received_data_records"), FRAMES as u64, "RUNTIME_FAILURE_MUST_RETAIN_DATA: {report}");
    assert_eq!(report_number(&report, "received_payload_bytes"), (FRAMES * 16) as u64, "RUNTIME_FAILURE_MUST_RETAIN_BYTES: {report}");
    assert!(report.contains("lane_ended=\"source_ended\"") && report_number(&report, "lane_lost") == 0 && report.contains("\"cause\":\"Unknown\"") && !report.contains("\"cause\":\"SourceError\"") && report.contains("ledger_clean=false") && report.contains("clean_except_declared=false"),
        "RUNTIME_FAILURE_MUST_RETAIN_HONEST_UNCERTAINTY: {report}");
}
