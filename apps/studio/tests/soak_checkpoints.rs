//! Runs the checkpoint controller, analyzer prefix and receiver tests against owned temporary fixtures.
#[test]
fn soak_checkpoints_stop_on_first_failure_and_deliver_verdicts() {
    let python = if cfg!(windows) { "python" } else { "python3" };
    let output = std::process::Command::new(python)
        .args(["-B", "test_soak_checkpoints.py"])
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/pi/soak"))
        .output()
        .expect("Python3 soak checkpoint tests");
    assert!(output.status.success(), "SOAK_CHECKPOINTS_REQUIRED\n{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
}
