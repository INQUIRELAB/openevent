//! Exercise the public opt-in command with a recorded toolchain driver: a failed crate must not be reported clean.
#![cfg(target_os = "linux")]

use std::os::unix::fs::PermissionsExt;
use std::process::Command;

#[test]
fn today_sanitize_instruments_every_native_crate_and_propagates_failure() {
    let temp = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("event-vision-sdk-sanitize-{}", std::process::id()));
    std::fs::create_dir_all(&temp).unwrap();
    let driver = temp.join("rustup");
    let receipt = temp.join("invocations");
    std::fs::write(&driver, r#"#!/bin/sh
if [ "$*" = "run nightly rustc -vV" ]; then
    echo "host: x86_64-unknown-linux-gnu"
    exit 0
fi
printf '%s|%s|%s|%s|%s\n' "$*" "$RUSTFLAGS" "$CFLAGS" "$ASAN_OPTIONS" "$UBSAN_OPTIONS" >> "$SANITIZE_TEST_RECEIPT"
case "$*" in
    *unievent-lz4*) echo "native sanitizer probe failed"; exit 42 ;;
    *) exit 0 ;;
esac
"#).unwrap();
    std::fs::set_permissions(&driver, std::fs::Permissions::from_mode(0o755)).unwrap();
    let path = std::env::join_paths(std::iter::once(temp.clone()).chain(std::env::split_paths(&std::env::var_os("PATH").unwrap()))).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .arg("sanitize")
        .env("PATH", path)
        .env("SANITIZE_TEST_RECEIPT", &receipt)
        .env("CARGO_TARGET_DIR", temp.join("target"))
        .output().unwrap();
    let calls = std::fs::read_to_string(&receipt).unwrap_or_default();
    let output_text = format!("{}{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    let _ = std::fs::remove_dir_all(&temp);
    assert_eq!(output.status.code(), Some(1), "SANITIZE_FAILURE_MUST_PROPAGATE: {output_text}");
    for package in ["unievent-codec", "unievent-lz4", "unievent-core", "unievent-stream", "unievent-session", "unievent-c"] {
        let call = calls.lines().find(|line| line.contains(&format!("-p {package} ")));
        assert!(call.is_some(), "SANITIZE_CRATE_MUST_RUN: {package}: {calls}");
        let call = call.unwrap();
        assert!(call.contains("--target x86_64-unknown-linux-gnu") && call.contains("-Zsanitizer=address"), "RUST_ASAN_MUST_BE_ACTIVE: {call}");
        assert!(call.contains("-fsanitize=address,undefined") && call.contains("-fno-sanitize-recover=all") && call.contains("-Clink-arg=-lubsan"), "NATIVE_ASAN_UBSAN_MUST_BE_ACTIVE: {call}");
        assert!(call.contains("halt_on_error=1") && call.contains("detect_leaks=1"), "SANITIZER_ERRORS_MUST_FAIL: {call}");
    }
    assert!(output_text.contains("native sanitizer probe failed") && output_text.contains("1 of 6 sanitizer crates failed") && calls.contains("run nightly cargo test --locked --target x86_64-unknown-linux-gnu -p unievent-c --test c_api -- --ignored --exact asan_example_is_clean"), "SANITIZE_FAILURE_MUST_STAY_VISIBLE: {output_text}");
}
