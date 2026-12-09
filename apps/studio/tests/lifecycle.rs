//! The binary entrypoint, real process descriptors, HTTP, and the tracked Pi supervisor.
#[cfg(target_os = "linux")]
fn run(mode: &str, artifact: &str) {
    let output = std::process::Command::new("python3")
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/lifecycle_driver.py"))
        .args([mode, artifact]).output().expect("python3 lifecycle driver");
    assert!(output.status.success(), "STUDIO_LIFECYCLE_REQUIRED: {}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
}

#[cfg(target_os = "linux")]
#[test]
fn lifecycle_direct_live_entrypoint_respects_another_camera_owner() {
    run("ownership", env!("CARGO_BIN_EXE_event-vision-sdk-studio"));
}

#[cfg(target_os = "linux")]
#[test]
fn lifecycle_no_data_or_delayed_camera_is_not_ready() {
    run("readiness", env!("CARGO_BIN_EXE_event-vision-sdk-studio"));
}

#[cfg(target_os = "linux")]
#[test]
fn lifecycle_inherited_lock_needs_exact_inode_and_exclusive_proof() {
    run("inherited", env!("CARGO_BIN_EXE_event-vision-sdk-studio"));
}

#[cfg(target_os = "linux")]
#[test]
fn lifecycle_yield_supervisor_audits_declared_and_unexpected_exits() {
    run("wrapper", concat!(env!("CARGO_MANIFEST_DIR"), "/pi/studio_yield.sh"));
}

#[cfg(target_os = "linux")]
#[test]
fn lifecycle_sigterm_retains_terminal_accounting_before_process_exit() {
    run("terminal", env!("CARGO_BIN_EXE_event-vision-sdk-studio"));
}

#[cfg(target_os = "linux")]
#[test]
fn lifecycle_supervisor_audit_failure_reaps_child_before_unlock() {
    run("wrapper_failure", concat!(env!("CARGO_MANIFEST_DIR"), "/pi/studio_yield.sh"));
}

#[cfg(target_os = "linux")]
#[test]
fn lifecycle_supervisor_bounds_ordered_lock_admission() {
    run("admission", concat!(env!("CARGO_MANIFEST_DIR"), "/pi/studio_yield.sh"));
}

#[cfg(target_os = "linux")]
#[test]
fn lifecycle_only_one_supervisor_owns_the_camera() {
    run("singleton", concat!(env!("CARGO_MANIFEST_DIR"), "/pi/studio_yield.sh"));
}

#[cfg(target_os = "linux")]
#[test]
fn lifecycle_start_ignores_a_reused_supervisor_pid() {
    run("stale_start", concat!(env!("CARGO_MANIFEST_DIR"), "/pi/studio_yield.sh"));
}

#[cfg(target_os = "linux")]
#[test]
fn lifecycle_supervisor_lock_of_another_user_fails_once() {
    run("foreign_lock", concat!(env!("CARGO_MANIFEST_DIR"), "/pi/studio_yield.sh"));
}
