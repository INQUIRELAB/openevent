use std::path::PathBuf;
use std::process::Command;

#[test]
fn today_studio_polarity_lut_and_legends_follow_sensor_signs() {
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/polarity_web.js");
    let result = Command::new("node").arg(script).output().expect("Node is required for Studio's production web tests");
    assert!(result.status.success(), "POLARITY_WEB_MUST_MATCH_SENSOR_SIGNS\nstdout: {}\nstderr: {}", String::from_utf8_lossy(&result.stdout), String::from_utf8_lossy(&result.stderr));
}
