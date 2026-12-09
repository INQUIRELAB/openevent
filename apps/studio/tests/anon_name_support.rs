#![cfg(target_os = "linux")]
mod anon_name;

use std::io::Read;

fn kernel_config() -> Option<String> {
    if let Ok(gz) = std::fs::read("/proc/config.gz") {
        let mut text = String::new();
        flate2::read::GzDecoder::new(&gz[..]).read_to_string(&mut text).ok()?;
        return Some(text);
    }
    let release = std::fs::read_to_string("/proc/sys/kernel/osrelease").ok()?;
    std::fs::read_to_string(format!("/boot/config-{}", release.trim())).ok()
}

#[test]
fn the_detector_matches_the_kernel() {
    let found = anon_name::anon_names();
    match kernel_config() {
        Some(config) if !config.lines().any(|l| l == "CONFIG_ANON_VMA_NAME=y") => {
            assert!(found.is_err(), "ANON_NAME_UNSUPPORTED_BY_CONFIG but the detector reports supported");
            eprintln!("{}", found.unwrap_err());
        }
        _ => assert_eq!(found, Ok(()), "ANON_NAME_SUPPORTED"),
    }
}
