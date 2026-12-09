use std::path::PathBuf;
use std::process::Command;

#[test]
#[cfg_attr(windows, ignore = "needs the Python playwright package with Chromium; install them, set STUDIO_BROWSER_PYTHON and run with --include-ignored")]
fn the_camera_panel_script_shows_units_defaults_states_presets_history_and_narrow_rows() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let script = root.join("tests/browser/camera_panel.py");
    let python = std::env::var_os("STUDIO_BROWSER_PYTHON").unwrap_or_else(|| "python3".into());
    let check = Command::new(&python).arg(&script).arg("--check").output().unwrap_or_else(|error| {
        panic!("CAMERA_PANEL_BROWSER_TEST_NEEDS_PYTHON: {} could not run ({error}); install it or set STUDIO_BROWSER_PYTHON", python.to_string_lossy())
    });
    assert!(check.status.success(), "CAMERA_PANEL_BROWSER_TEST_NEEDS_A_BROWSER: Playwright's Chromium did not launch from {}: {}{}", python.to_string_lossy(), String::from_utf8_lossy(&check.stdout), String::from_utf8_lossy(&check.stderr));
    let result = Command::new(&python).arg(&script).arg(root.join("web/camera.js")).arg(root.join("tests/fixtures/cameras_panel.json")).output().expect("camera panel browser test must launch");
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(stdout.contains("CAMERA_PANEL_BROWSER_CASES_RAN 7"), "{stdout}{}", String::from_utf8_lossy(&result.stderr));
    assert!(result.status.success(), "CAMERA_PANEL_BROWSER_CASES_MUST_PASS: {stdout}");
}
