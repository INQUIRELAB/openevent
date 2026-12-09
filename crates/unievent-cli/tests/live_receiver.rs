#![cfg(target_os = "linux")]
#[allow(dead_code)]
#[path = "../src/live.rs"]
mod live;
type R = Result<(), Box<dyn std::error::Error>>;
fn usage_error(message: impl Into<String>) -> Box<dyn std::error::Error> {
    message.into().into()
}
use std::os::unix::fs::PermissionsExt;
use std::process::Command;
#[test]
fn receiver_probe() {
    let Some(path) = std::env::var_os("EVENT_VISION_SDK_TEST_CSI_PATH") else {
        return;
    };
    let mut r = live::ReceiverReader::open(
        std::path::Path::new(&path),
        std::env::var_os("EVENT_VISION_SDK_TEST_CSI_ALLOW").is_some(),
    );
    println!("timed={} result={:?}", r.is_direct(), r.read());
}
#[test]
fn today_receiver_helper_requires_explicit_opt_in() {
    let dir = std::env::temp_dir().join(format!("event_vision_sdk_receiver_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let sudo = dir.join("sudo");
    std::fs::write(
        &sudo,
        "#!/bin/sh\nprintf invoked >> \"$EVENT_VISION_SDK_TEST_CSI_MARKER\"\nexit 1\n",
    )
    .unwrap();
    std::fs::set_permissions(&sudo, std::fs::Permissions::from_mode(0o755)).unwrap();
    let marker = dir.join("spawned");
    let missing = dir.join("missing_regs");
    let path = format!(
        "{}:{}",
        dir.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let probe = |allow| {
        let mut c = Command::new(std::env::current_exe().unwrap());
        c.args(["--exact", "receiver_probe", "--nocapture"])
            .env("PATH", &path)
            .env("EVENT_VISION_SDK_TEST_CSI_MARKER", &marker)
            .env("EVENT_VISION_SDK_TEST_CSI_PATH", &missing)
            .env_remove("EVENT_VISION_SDK_TEST_CSI_ALLOW");
        if allow {
            c.env("EVENT_VISION_SDK_TEST_CSI_ALLOW", "1");
        }
        c.output().unwrap()
    };
    let o = probe(false);
    assert!(
        o.status.success() && !marker.exists(),
        "receiver reader spawned sudo without opt-in: {}",
        String::from_utf8_lossy(&o.stdout)
    );
    let note = String::from_utf8_lossy(&o.stdout);
    assert!(
        note.contains("not timed")
            && note.contains("--receiver-helper")
            && note.contains("missing_regs"),
        "{note}"
    );
    let o = probe(true);
    assert!(
        o.status.success() && marker.exists(),
        "explicit receiver helper was not invoked"
    );
    let regs = dir.join("direct_regs");
    std::fs::write(&regs, "CSI2_DISCARDS_OVERFLOW 0x0\nCSI2_DISCARDS_INACTIVE 0x0\nCSI2_DISCARDS_UNMATCHED 0x0\nCSI2_DISCARDS_LEN_LIMIT 0x0\n").unwrap();
    let mut direct = live::ReceiverReader::open(&regs, false);
    assert!(direct.is_direct() && direct.read().is_ok());
    std::fs::remove_dir_all(dir).unwrap();
}
