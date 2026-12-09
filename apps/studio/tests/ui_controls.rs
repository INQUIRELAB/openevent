//! Execute the handlers embedded in the production pages without requiring Chromium.
use std::path::PathBuf;
use std::process::Command;

fn check(name: &str) {
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/ui_controls.js");
    let result = Command::new("node")
        .arg(script)
        .arg(name)
        .output()
        .unwrap_or_else(|e| panic!("UI behavior checks need Node: {e}"));
    assert!(
        result.status.success(),
        "{name}:\n{}{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
}

#[test]
fn default_view_returns_to_polarity_from_every_representation() {
    check("default_view");
}

#[test]
fn settings_closes_without_changing_playback() {
    check("settings_close");
}
