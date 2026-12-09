use std::process::Command;

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "live capture needs Linux (V4L2); the CLI refuses it before validating the archive options")]
fn invalid_archive_options_preserve_raw_output() {
    let raw = std::env::temp_dir().join(format!("event-vision-sdk-archive-options-{}.raw", std::process::id()));
    std::fs::write(&raw, b"existing RAW recording").unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).args(["capture", "--secs", "1", "--out"]).arg(&raw)
        .args(["--archive", "another.mcap", "--archive-byte-ceiling", "0"]).output().unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("--archive-byte-ceiling needs a positive integer"));
    assert_eq!(std::fs::read(&raw).unwrap(), b"existing RAW recording");
    std::fs::remove_file(raw).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn archive_options_are_accepted_before_device_open() {
    let archive = std::env::temp_dir().join(format!("event-vision-sdk-archive-options-{}.mcap", std::process::id()));
    let result = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).args(["capture", "--secs", "1", "--archive"]).arg(&archive)
        .args(["--archive-byte-ceiling", "1024", "--archive-frame-ceiling", "1", "--dev", "/nonexistent/event-vision-sdk-video", "--i2c", "none", "--csi2-regs", "none"]).output().unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("dmabuf stream on /nonexistent/event-vision-sdk-video"), "{}", String::from_utf8_lossy(&result.stderr));
    assert!(!archive.exists());
}
