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
fn today_unapplied_profile_settings_are_named() {
    let d = dir();
    let out = d.join("never.raw");
    let profile = d.join("capture.toml");
    let prefix = "schema_version = 1\n[device]\nbackend = \"genx320\"\n";
    let canonical = unievent_profile::Resolved::defaults(&unievent_profile::genx320())
        .unwrap()
        .to_toml();
    let cases = [
        (
            format!("{prefix}[sensor]\nbias_diff = 51\nstc = \"off\"\n"),
            vec!["sensor.bias_diff", "sensor.stc"],
        ),
        (
            format!("{prefix}[sensor]\npreset = \"standard\"\n"),
            vec!["sensor.preset"],
        ),
        (
            format!("{prefix}[[pipeline]]\nstage = \"roi\"\nx = 0\n"),
            vec!["pipeline"],
        ),
        (canonical, vec!["sensor.bias_diff", "sensor.stc"]),
    ];
    let mut failures = Vec::new();
    for (text, keys) in cases {
        std::fs::write(&profile, text).unwrap();
        let o = live(&[
            "--out",
            out.to_str().unwrap(),
            "--profile",
            profile.to_str().unwrap(),
        ]);
        let error = String::from_utf8_lossy(&o.stderr);
        if o.status.success()
            || !error.contains("not applied")
            || keys.iter().any(|key| !error.contains(key))
        {
            failures.push(error.into_owned());
        }
    }
    assert!(
        failures.is_empty(),
        "unapplied profile settings were ignored: {failures:#?}"
    );
    // A heap-only profile remains supported and proceeds to the device open.
    std::fs::write(
        &profile,
        format!("{prefix}[transport]\nv4l2_heap = \"test_heap\"\n"),
    )
    .unwrap();
    let o = live(&[
        "--out",
        out.to_str().unwrap(),
        "--profile",
        profile.to_str().unwrap(),
    ]);
    assert!(String::from_utf8_lossy(&o.stderr).contains("/dev/dma_heap/test_heap"));
    std::fs::remove_dir_all(d).unwrap();
}
