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
fn today_live_full_stops_joins_and_retains_capture_ledger() {
    let scratch = Scratch(std::env::temp_dir().join(format!("event-vision-sdk-live-full-{}", std::process::id())));
    std::fs::create_dir_all(&scratch.0).unwrap();
    let out = scratch.0.join("full.raw");
    let args = ["capture", "--secs", "60", "--out", out.to_str().unwrap(), "--i2c", "none", "--csi2-regs", "none"]
        .map(str::to_string);
    let stopped = std::sync::Arc::new(AtomicBool::new(false));
    let saw_stop = stopped.clone();
    unievent_session::seam::set(Some(Box::new(move |at| {
        if at == unievent_session::seam::At::Stop { saw_stop.store(true, SeqCst); }
    })));
    let ordered = std::sync::Arc::new(AtomicBool::new(false));
    let observed = ordered.clone();
    let result = live::with_finish_sink_observer(move || {
        let stopped = stopped.load(SeqCst);
        observed.store(stopped, SeqCst);
        // Record the forbidden order before allowing a missing-stop mutant to finish.
        // The positive fixture retains its live, event-free tail until the real stop drains it.
        if !stopped { END_LIVE_TAIL.store(true, SeqCst); }
    }, || live::run(&args));
    unievent_session::seam::set(None);
    let error = result.expect_err("a full required lane must return the documented runtime failure (exit 1)").to_string();
    let report = std::fs::read_to_string(out.with_extension("raw.ledger.txt")).unwrap();
    assert!(ordered.load(SeqCst) && error.contains("Some(Full)") && !error.contains("session still running") && CUTOFF.load(SeqCst) && DROPPED.load(SeqCst), "FULL_LANE_MUST_STOP_AND_JOIN: error={error}; cutoff={}; dropped={}; report={report}", CUTOFF.load(SeqCst), DROPPED.load(SeqCst));
    assert!(report.contains("lane_ended=\"full\"") && !report.contains("session_started=false") && report.contains("ledger_clean=false") && report.contains("clean_except_declared=false"), "FULL_LANE_MUST_RETAIN_REPORT: {report}");
    assert_eq!(report_number(&report, "frames"), ACQUIRED.load(SeqCst) as u64, "acquisition report must retain the actual backend frames");
    let recorded = std::fs::read(&out).unwrap();
    let header_end = recorded.windows(6).position(|bytes| bytes == b"% end\n").unwrap() + 6;
    let payload = &recorded[header_end..];
    assert_eq!(payload.len(), cli_credits() * 16, "fixture must deliver exactly the queued raw packets before Full");
    assert_eq!(report_number(&report, "payload_bytes"), payload.len() as u64, "FULL_LANE_PAYLOAD_MUST_MATCH_RECORDING: {report}");
    let received = report_number(&report, "received_records");
    let admitted = report_number(&report, "admitted_records");
    let lost = report_number(&report, "lane_lost");
    assert!(received > 0 && lost >= 2 && received + lost == admitted, "FULL_LANE_RECORDS_MUST_CLOSE: received={received}; lost={lost}; admitted={admitted}; report={report}");
    assert!(report.contains(&format!("\"cause\":\"QueueOverflow\",\"frames\":0,\"packets\":{lost}")), "FULL_LANE_LEDGER_MUST_RECORD_OVERFLOW: {report}");
    // No per-record payload sizes or events are known after lane termination; the overflow witness stays unknown.
    let overflow = report.split("\"cause\":\"QueueOverflow\"").nth(1).unwrap();
    assert!(overflow.starts_with(&format!(",\"frames\":0,\"packets\":{lost},\"words\":0,\"bytes\":0,\"events\":0,\"events_hi\":null")), "FULL_LANE_LOSS_MUST_NOT_INVENT_BYTES_OR_EVENTS: {overflow}");
}
