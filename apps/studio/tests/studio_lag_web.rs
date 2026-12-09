//! Execute browser handoff regressions against production JavaScript through Node.
use std::path::PathBuf;
use std::process::Command;
fn check(name: &str) {
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/studio_lag_web.js");
    let result = Command::new("node").arg(script).arg(name).output().expect("browser regression tests require Node");
    assert!(result.status.success(), "{name}:\n{}{}", String::from_utf8_lossy(&result.stdout), String::from_utf8_lossy(&result.stderr));
}
#[test] fn browser_binary_work_stays_bounded() { check("browser_binary_work_stays_bounded"); }
#[test] fn browser_binary_epoch_and_ahead_generation_are_preserved() { check("browser_binary_epoch_and_ahead_generation_are_preserved"); }
#[test] fn browser_display_drops_are_separate_from_camera_counts() { check("browser_display_drops_are_separate_from_camera_counts"); }
#[test] fn browser_tiles_inflate_together_and_settle_before_next_message() { check("browser_tiles_inflate_together_and_settle_before_next_message"); }
