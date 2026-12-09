#![cfg(target_os = "linux")]
#[allow(dead_code)]
#[path = "../src/live.rs"]
mod live;
type R = Result<(), Box<dyn std::error::Error>>;
fn usage_error(message: impl Into<String>) -> Box<dyn std::error::Error> {
    message.into().into()
}
use std::io::Write;
#[test]
fn today_live_output_errors_name_destination() {
    let dir = std::env::temp_dir().join(format!("event_vision_sdk_output_paths_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let missing = dir.join("missing_parent").join("capture.raw");
    let create = live::RecordingOutput::create(missing.to_str().unwrap())
        .err()
        .unwrap()
        .to_string();
    let destination = dir.join("capture.raw");
    let mut output = live::RecordingOutput::create(destination.to_str().unwrap()).unwrap();
    output.write_all(b"payload").unwrap();
    let temporary = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.extension().is_some_and(|ext| ext == "part"))
        .unwrap();
    std::fs::remove_file(&temporary).unwrap();
    let rename = output.publish().unwrap_err().to_string();
    assert!(
        create.contains(missing.to_str().unwrap())
            && rename.contains(destination.to_str().unwrap()),
        "live file errors lost paths: create={create:?}; rename={rename:?}"
    );
    drop(output);
    std::fs::remove_dir_all(dir).unwrap();
}
#[test]
fn live_device_and_sidecar_errors_name_paths() {
    let dir = std::env::temp_dir().join(format!("event_vision_sdk_sidecar_paths_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let destination = dir.join("capture.raw");
    let ledger = format!("{}.ledger.txt", destination.display());
    std::fs::create_dir(&ledger).unwrap();
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_event-vision-sdk"))
        .args([
            "capture",
            "--secs",
            "0.01",
            "--dev",
            "/dev/null",
            "--i2c",
            "none",
            "--csi2-regs",
            "none",
            "--out",
        ])
        .arg(&destination)
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&o.stderr).contains(&ledger),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(!destination.exists());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn today_sidecar_failure_preserves_primary_device_error() {
    let dir = std::env::temp_dir().join(format!("event_vision_sdk_primary_error_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let device = dir.join("missing_video");
    let output = dir.join("missing_parent").join("capture.raw");
    let ledger = format!("{}.ledger.txt", output.display());
    let result = std::process::Command::new(env!("CARGO_BIN_EXE_event-vision-sdk"))
        .args([
            "capture",
            "--secs",
            "0.01",
            "--i2c",
            "none",
            "--csi2-regs",
            "none",
            "--dev",
        ])
        .arg(&device)
        .arg("--out")
        .arg(&output)
        .output()
        .unwrap();
    let message = String::from_utf8_lossy(&result.stderr);
    assert!(
        result.status.code() == Some(1)
            && message.contains(device.to_str().unwrap())
            && message.contains(&ledger),
        "sidecar failure hid the primary device error: {message}"
    );
    assert!(!output.exists());
    std::fs::remove_dir_all(dir).unwrap();
}
