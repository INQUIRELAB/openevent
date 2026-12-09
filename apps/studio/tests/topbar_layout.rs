//! Real layout and pointer regressions; optional unless a browser is selected.
use std::path::PathBuf;
use std::process::Command;

#[test]
fn meter_updates_preserve_the_pressed_more_button() {
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/browser/header_layout.py");
    let configured_python = std::env::var_os("STUDIO_BROWSER_PYTHON");
    let required = std::env::var_os("STUDIO_BROWSER").is_some() || configured_python.is_some();
    let python = configured_python.unwrap_or_else(|| "python3".into());
    let check = match Command::new(&python).arg(&script).arg("--check").output() {
        Ok(result) => result,
        Err(error) if !required && error.kind() == std::io::ErrorKind::NotFound => {
            eprintln!(
                "SKIP optional top-bar pointer test: Python/browser dependencies are not installed"
            );
            return;
        }
        Err(error) => panic!("browser availability probe must launch: {error}"),
    };
    if check.status.code() == Some(77) && !required {
        eprintln!(
            "SKIP optional top-bar pointer test: select an installed STUDIO_BROWSER to require it"
        );
        return;
    }
    assert!(
        check.status.success(),
        "configured Studio browser must actually launch: {}{}",
        String::from_utf8_lossy(&check.stdout),
        String::from_utf8_lossy(&check.stderr)
    );
    let result = Command::new(&python)
        .arg(&script)
        .arg(env!("CARGO_BIN_EXE_event-vision-sdk-studio"))
        .output()
        .expect("real top-bar pointer guard must launch");
    let stdout = String::from_utf8_lossy(&result.stdout);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        stdout.contains("STUDIO_TOPBAR_POINTER_PATH_EXECUTED"),
        "the guard must execute the real pointer path: {stdout}{stderr}"
    );
    println!("{stdout}");
    assert!(
        result.status.success(),
        "STUDIO_TOPBAR_POINTER_TARGET_REQUIRED: {stdout}{stderr}"
    );
}
