//! Runs the real deterministic soak controller against owned temporary fixtures.
#[test]
fn frozen_rerun_rejects_schedule_artifact_and_ownership_drift() {
    let python = if cfg!(windows) { "python" } else { "python3" };
    let output = std::process::Command::new(python)
        .args(["-B", "test_rerun_soak.py"])
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/pi/soak"))
        .output()
        .expect("Python3 deterministic soak controller tests");
    assert!(output.status.success(), "SOAK_RERUN_FROZEN_PROTOCOL_REQUIRED\n{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
}
