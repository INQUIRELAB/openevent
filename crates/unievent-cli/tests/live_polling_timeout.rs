#![cfg(target_os = "linux")]
extern crate unievent_backend_genx320 as real_genx320;
extern crate self as unievent_backend_genx320;
include!("support/live_device.rs");
#[allow(dead_code)]
#[path = "../src/live.rs"]
mod live;
type R = Result<(), Box<dyn std::error::Error>>;
fn usage_error(message: impl Into<String>) -> Box<dyn std::error::Error> { message.into().into() }

// The wait seam reports expiry only after the real worker has entered its blocking read.
// It also records the exact production budgets supplied to the reply and shutdown waits.
struct TimeoutControl {
    now: Instant,
    entered: std::sync::Mutex<Option<std::sync::mpsc::Sender<()>>>,
    waiting: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
    replies: AtomicUsize,
    shutdowns: AtomicUsize,
}
impl live::ReceiverTestControl for TimeoutControl {
    fn now(&self) -> Instant { self.now }
    fn before_read(&self, _point: live::ReceiverPoint) {
        if let Some(entered) = self.entered.lock().unwrap().take() { entered.send(()).unwrap(); }
    }
    fn reply_times_out(&self, budget: std::time::Duration) -> bool {
        assert_eq!(budget, std::time::Duration::from_millis(250));
        self.waiting.lock().unwrap().recv().unwrap();
        self.replies.fetch_add(1, SeqCst);
        true
    }
    fn shutdown_times_out(&self, budget: std::time::Duration) -> bool {
        assert_eq!(budget, std::time::Duration::from_millis(250));
        self.shutdowns.fetch_add(1, SeqCst);
        true
    }
}
#[test]
fn polling_timeout_probe() {
    let Some(dir) = std::env::var_os("EVENT_VISION_SDK_TEST_CSI_PATH") else { return; };
    let dir = std::path::PathBuf::from(dir);
    let out = dir.join("full.raw");
    let regs = dir.join("missing_regs");
    let args = ["capture", "--secs", "60", "--out", out.to_str().unwrap(), "--i2c", "none",
        "--csi2-regs", regs.to_str().unwrap(), "--receiver-helper"].map(str::to_string);
    let (entered, waiting) = std::sync::mpsc::channel();
    let control = std::sync::Arc::new(TimeoutControl { now: Instant::now(), entered: std::sync::Mutex::new(Some(entered)),
        waiting: std::sync::Mutex::new(waiting), replies: AtomicUsize::new(0), shutdowns: AtomicUsize::new(0) });
    let error = live::with_receiver_test_control(control.clone(), || live::run(&args))
        .expect_err("Full remains a runtime failure").to_string();
    let report = std::fs::read_to_string(out.with_extension("raw.ledger.txt")).unwrap();
    assert!(error.contains("Some(Full)") && CUTOFF.load(SeqCst) && DROPPED.load(SeqCst),
        "RECEIVER_TIMEOUT_MUST_STOP_AND_JOIN_SOURCE: error={error}; report={report}");
    assert_eq!(control.replies.load(SeqCst), 1, "RECEIVER_TIMEOUT_MUST_HAVE_BOUNDED_WAIT: one expired reply wait");
    assert_eq!(control.shutdowns.load(SeqCst), 1, "RECEIVER_TIMEOUT_MUST_HAVE_BOUNDED_WAIT: one expired shutdown wait");
    assert!(report.contains("shutdown timed out") && report.contains("blocked read worker detached")
        && report.contains("\"cause\":\"Unknown\"") && report.contains("clean_except_declared=false"),
        "RECEIVER_TIMEOUT_MUST_RETAIN_UNKNOWN: {report}");
    eprintln!("RECEIVER_TIMEOUT_WITNESS: reply_budget_ms=250 shutdown_budget_ms=250 acquired={} cutoff={} dropped={}",
        ACQUIRED.load(SeqCst), CUTOFF.load(SeqCst), DROPPED.load(SeqCst));
}

struct Scratch(std::path::PathBuf);
impl Drop for Scratch { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
#[test]
fn today_live_receiver_timeout_still_stops_and_joins_full_lane() {
    use std::os::unix::fs::PermissionsExt;
    let scratch = Scratch(std::env::temp_dir().join(format!("event-vision-sdk-live-polling-timeout-{}", std::process::id())));
    std::fs::create_dir_all(&scratch.0).unwrap();
    let sudo = scratch.0.join("sudo");
    // The real helper never replies. EOF on child-process exit releases it; wait expiry is injected explicitly.
    std::fs::write(&sudo, "#!/bin/sh\nwhile read -r request; do :; done\n").unwrap();
    std::fs::set_permissions(&sudo, std::fs::Permissions::from_mode(0o755)).unwrap();
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "polling_timeout_probe", "--nocapture"])
        .env("EVENT_VISION_SDK_TEST_CSI_PATH", &scratch.0)
        .env("PATH", format!("{}:{}", scratch.0.display(), std::env::var("PATH").unwrap_or_default()))
        .output().unwrap();
    eprintln!("{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    assert!(output.status.success(), "RECEIVER_TIMEOUT_PROBE_MUST_PASS");
}
