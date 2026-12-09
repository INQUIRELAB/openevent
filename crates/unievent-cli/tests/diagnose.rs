#[path = "support/archive.rs"] mod archive;
use std::process::Command;
use serde_json::Value;
#[test]
fn today_diagnose_writes_one_read_only_support_bundle() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-diagnose-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("capture.mcap");
    let output = dir.join("diagnostics.json");
    archive::fixture(&input);
    let before = std::fs::read(&input).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).arg("diagnose").arg(&input).arg("--out").arg(&output).env("HOME", "/diagnostic-fixture-home").env("EVENT_VISION_SDK_SECRET_TEST", "must-not-be-exported").output().unwrap();
    assert!(result.status.success(), "diagnose did not write a bundle: {}", String::from_utf8_lossy(&result.stderr));
    let text = std::fs::read_to_string(&output).unwrap();
    let bundle: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(bundle["sdk"]["version"], env!("CARGO_PKG_VERSION"));
    assert!(bundle["toolchain"]["rustc"].is_object() && bundle["toolchain"]["cargo"].is_object());
    assert_eq!(bundle["platform"]["os"], std::env::consts::OS);
    assert_eq!(bundle["platform"]["arch"], std::env::consts::ARCH);
    assert!(bundle["devices"]["detected"].is_array());
    assert_eq!(bundle["source"]["events"], 1);
    assert!(bundle["source"]["ledger"]["records"].is_array(), "bundle is missing its ledger");
    assert_eq!(bundle["environment"]["studio"]["HOME"], "/diagnostic-fixture-home", "declared environment setting absent");
    assert!(!text.contains("must-not-be-exported"));
    assert_eq!(std::fs::read(&input).unwrap(), before);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
    let alias = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).arg("diagnose").arg(&input).arg("--out").arg(&input).output().unwrap();
    assert!(!alias.status.success());
    assert_eq!(std::fs::read(&input).unwrap(), before);
    let missing = dir.join("missing.raw");
    let result = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).arg("diagnose").arg(&missing).arg("--out").arg(&output).output().unwrap();
    assert!(result.status.success());
    let bundle: Value = serde_json::from_slice(&std::fs::read(&output).unwrap()).unwrap();
    assert!(bundle["source"]["error"].is_string());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn today_cli_archive_fixture_probe_tolerates_scheduler_pause() {
    struct Paused(bool);
    impl unievent_record::Probe for Paused {
        fn elapsed(&self, start: std::time::Instant) -> std::time::Duration { archive::fixture_elapsed(start) }
        fn write_all(&mut self, _: &[u8]) -> std::io::Result<()> {
            if !std::mem::replace(&mut self.0, true) {
                std::thread::sleep(std::time::Duration::from_millis(3));
            }
            Ok(())
        }
        fn sync_data(&mut self) -> std::io::Result<()> { Ok(()) }
    }
    let path = std::env::temp_dir().join(format!("event-vision-sdk-probe-pause-{}.mcap", std::process::id()));
    let mut probe = Paused(false);
    let opened = archive::fixture_with_probe(&path, &mut probe);
    assert!(opened.is_ok(), "CLI_FAKE_ARCHIVE_PROBE_PAUSE: fixture admission failed: {opened:?}");
    assert!(probe.0, "the real fixture probe path must run");
    assert!(std::fs::metadata(&path).unwrap().len() > 0);
    std::fs::remove_file(path).unwrap();
}
