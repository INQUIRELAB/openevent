#![cfg(target_os = "linux")]
#[allow(dead_code)]
#[path = "../src/live.rs"]
mod live;
type R = Result<(), Box<dyn std::error::Error>>;
fn usage_error(message: impl Into<String>) -> Box<dyn std::error::Error> {
    message.into().into()
}
#[test]
fn today_raw_header_uses_utc_and_omits_unknown_integrator() {
    let header = live::raw_header_at(std::time::UNIX_EPOCH);
    assert!(
        !header.contains("camera_integrator_name"),
        "unknown sensor integrator was invented: {header}"
    );
    assert!(
        header.contains("% date 1970-01-01 00:00:00\n"),
        "UTC epoch must come from Rust: {header}"
    );
    let leap =
        live::raw_header_at(std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_709_251_199));
    assert!(leap.contains("% date 2024-02-29 23:59:59\n"), "{leap}");
}
