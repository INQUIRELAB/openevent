use std::path::PathBuf;
use std::process::Command;

#[test]
fn soak_instrument_contracts() {
    let python = if cfg!(windows) { "python" } else { "python3" };
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("pi/soak/test_soak_instrument.py");
    let output = Command::new(python)
        .arg("-B")
        .arg(script)
        .output()
        .expect("Python is required to check the shipped soak instrument");
    assert!(output.status.success(), "SOAK_INSTRUMENT_CONTRACTS_REQUIRED: stdout={} stderr={}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
}
