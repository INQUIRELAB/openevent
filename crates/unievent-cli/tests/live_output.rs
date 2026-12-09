//! Live CLI regressions exercise validation and failed device opening without camera hardware.
#![cfg(target_os = "linux")]
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
static NEXT: AtomicU64 = AtomicU64::new(0);
fn dir() -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "event_vision_sdk_live_{}_{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}
fn live(extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_event-vision-sdk"))
        .args([
            "capture",
            "--secs",
            "0.01",
            "--dev",
            "/definitely-missing/event-vision-sdk-camera",
            "--i2c",
            "none",
            "--csi2-regs",
            "none",
        ])
        .args(extra)
        .output()
        .unwrap()
}
#[test]
fn today_failed_device_preserves_recording_and_writes_ledger() {
    let d = dir();
    let out = d.join("existing.raw");
    std::fs::write(&out, b"previous recording must survive").unwrap();
    let o = live(&["--out", out.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(1));
    assert_eq!(
        std::fs::read(&out).unwrap(),
        b"previous recording must survive",
        "failed camera open replaced the existing recording"
    );
    let report = std::fs::read_to_string(format!("{}.ledger.txt", out.display()))
        .expect("failed open must leave a ledger sidecar");
    assert!(
        report.contains("ledger_clean=false")
            && report.contains("/definitely-missing/event-vision-sdk-camera"),
        "{report}"
    );
    std::fs::remove_dir_all(d).unwrap();
}
