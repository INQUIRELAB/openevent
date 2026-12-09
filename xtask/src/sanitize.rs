//! Opt-in Linux sanitizer run. Rust has ASan; GCC instruments the bundled C with ASan and UBSan.
use super::{run_with_deadline, Step};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

const PACKAGES: [&str; 5] = ["unievent-codec", "unievent-lz4", "unievent-core", "unievent-stream", "unievent-session"];
const RUST_FLAGS: &str = "-Zsanitizer=address -Cforce-frame-pointers=yes -Clink-arg=-lubsan";
const C_FLAGS: &str = "-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer";

pub(super) fn check(ws: &Path) -> Step {
    if !cfg!(target_os = "linux") {
        return Err("sanitize requires Linux, nightly Rust and GCC with libubsan".into());
    }
    let version = Command::new("rustup").args(["run", "nightly", "rustc", "-vV"]).output()
        .map_err(|e| format!("nightly Rust unavailable: {e}"))?;
    if !version.status.success() {
        return Err(format!("install nightly Rust: {}", String::from_utf8_lossy(&version.stderr)));
    }
    let version = String::from_utf8_lossy(&version.stdout);
    let host = version.lines().find_map(|line| line.strip_prefix("host: ")).ok_or("rustc did not report its host target")?;
    if !matches!(host, "x86_64-unknown-linux-gnu" | "aarch64-unknown-linux-gnu") {
        return Err(format!("sanitize supports Linux GNU x86_64/aarch64 targets; rustc host is {host}"));
    }
    let target = std::env::var_os("CARGO_TARGET_DIR").map(PathBuf::from).unwrap_or_else(|| ws.join("target")).join("sanitize");
    let logs = target.join("logs");
    std::fs::create_dir_all(&logs).map_err(|e| e.to_string())?;
    println!("Rust ASan; bundled zstd/LZ4 C: GCC ASan + UBSan (Rust has no -Zsanitizer=undefined).");
    println!("Artifacts: {}; ASan needs an unrestricted virtual address space for shadow memory.", target.display());
    let mut failures = Vec::new();
    for package in PACKAGES {
        let log = logs.join(format!("{package}.log"));
        let mut c = Command::new("rustup");
        c.current_dir(ws).args(["run", "nightly", "cargo", "test", "--locked", "--target", host, "-p", package, "--tests"])
            .env("CARGO_TARGET_DIR", &target)
            .env_remove("CARGO_ENCODED_RUSTFLAGS")
            .env("RUSTFLAGS", RUST_FLAGS)
            .env("CC", "gcc").env("CXX", "g++")
            .env("CFLAGS", C_FLAGS).env("CXXFLAGS", C_FLAGS)
            // zstd must build its bundled C rather than use an uninstrumented system library.
            .env_remove("ZSTD_SYS_USE_PKG_CONFIG")
            .env("ASAN_OPTIONS", "halt_on_error=1:detect_leaks=1")
            .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1");
        let started = Instant::now();
        let result = run_with_deadline(c, &log, Duration::from_secs(900));
        match result {
            Ok((Some(0), _)) => println!("{package}: PASS ({:.1}s); {}", started.elapsed().as_secs_f64(), log.display()),
            other => {
                let detail = match other {
                    Ok((code, out)) => format!("exit {code:?}: {out}"),
                    Err(error) => error,
                };
                eprintln!("{package}: FAIL ({:.1}s); {}\n{detail}", started.elapsed().as_secs_f64(), log.display());
                failures.push(package);
            }
        }
    }
    let log = logs.join("unievent-c.log");
    let mut c = Command::new("rustup");
    c.current_dir(ws).args(["run", "nightly", "cargo", "test", "--locked", "--target", host, "-p", "unievent-c", "--test", "c_api", "--", "--ignored", "--exact", "asan_example_is_clean", "--nocapture"])
        .env("CARGO_TARGET_DIR", target.with_file_name("sanitize-c"))
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env("RUSTFLAGS", RUST_FLAGS)
        .env("CC", "gcc").env("CXX", "g++")
        .env("CFLAGS", C_FLAGS).env("CXXFLAGS", C_FLAGS)
        .env_remove("ZSTD_SYS_USE_PKG_CONFIG")
        .env("ASAN_OPTIONS", "halt_on_error=1:detect_leaks=1")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1");
    match run_with_deadline(c, &log, Duration::from_secs(900)) {
        Ok((Some(0), _)) => println!("unievent-c: Rust ASan library under the GCC ASan + UBSan C example: PASS; {}", log.display()),
        other => {
            eprintln!("unievent-c: Rust ASan library under the GCC ASan + UBSan C example: FAIL; {}\n{other:?}", log.display());
            failures.push("unievent-c");
        }
    }
    let summary = format!("{} of {} sanitizer crates failed", failures.len(), PACKAGES.len() + 1);
    println!("{summary}");
    if failures.is_empty() { Ok(summary) } else { Err(format!("{summary}: {}", failures.join(", "))) }
}
