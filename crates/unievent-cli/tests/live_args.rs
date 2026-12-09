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
fn today_live_missing_and_invalid_values_are_usage_errors() {
    let d = dir();
    let out = d.join("never.raw");
    let p = out.to_str().unwrap();
    let mut failures = Vec::new();
    for (flag, value) in [
        ("--csi2-regs", None),
        ("--i2c", None),
        ("--nbuf", Some("1.5")),
        ("--nbuf", Some("4294967296")),
        ("--secs", Some("inf")),
        ("--secs", Some("NaN")),
        ("--inject-drop", Some("-1")),
        ("--inject-stall-at", Some("1.2")),
        ("--inject-stall-ms", Some("inf")),
        ("--dev", Some("--unknown")),
    ] {
        let mut args = vec!["--out", p, flag];
        if let Some(v) = value {
            args.push(v);
        }
        let o = live(&args);
        if o.status.code() != Some(2)
            || !String::from_utf8_lossy(&o.stderr).contains(flag)
            || out.exists()
        {
            failures.push(format!(
                "{args:?}: exit={:?} output_exists={} {}",
                o.status.code(),
                out.exists(),
                String::from_utf8_lossy(&o.stderr)
            ));
        }
        let _ = std::fs::remove_file(&out);
    }
    assert!(
        failures.is_empty(),
        "malformed live flags accepted or misclassified: {failures:#?}"
    );
    std::fs::remove_dir_all(d).unwrap();
}
