//! I10, no hidden switches, open default build. Every environment read in the workspace is declared with the files
//! that read it and its effect; no declaration permits a change of event counts (such a switch becomes an explicit
//! API or feature, never a declared variable); a declaration no file uses is stale. No package in the resolved build
//! graph is OpenEB or Metavision, by name or by the native library it links.
//!
//! Handover: `cargo xtask ci` owns the scan and the one declaration inventory (`xtask/src/main.rs`,
//! `ENV_ALLOW` and the resolved-graph check). This file states the policy that scan enforces, with its planted
//! defects; it scans nothing itself.

/// A declared environment read: the variable, the files that may read it, whether it can change event counts.
struct Decl<'a> {
    var: &'a str,
    files: &'a [&'a str],
    changes_counts: bool,
}

/// The model, environment, over the `(variable, file)` reads a scan found. A read whose variable the scan cannot
/// name is undeclared.
fn env_policy(reads: &[(&str, &str)], declared: &[Decl]) -> bool {
    declared.iter().all(|d| !d.changes_counts)
        && reads.iter().all(|(v, f)| declared.iter().any(|d| d.var == *v && d.files.contains(f)))
        && declared.iter().all(|d| d.files.iter().all(|f| reads.contains(&(d.var, *f))))
}

/// The model, dependencies, over `(name, links)` of every package in the resolved graph.
fn open_build(packages: &[(&str, Option<&str>)]) -> bool {
    let hit = |s: &str| ["openeb", "metavision"].iter().any(|k| s.to_ascii_lowercase().contains(k));
    !packages.iter().any(|(n, l)| hit(n) || l.is_some_and(hit))
}

const HEAP: &[(&str, &str)] = &[("V4L2_HEAP", "crates/unievent-capture/src/v4l2.rs")];
const DECL: Decl = Decl { var: "V4L2_HEAP", files: &["crates/unievent-capture/src/v4l2.rs"], changes_counts: false };

#[test]
fn plant_i10_undeclared_read() {
    assert!(!env_policy(HEAP, &[]));
    assert!(!env_policy(&[HEAP[0], ("V4L2_HEAP", "crates/unievent-cli/src/live.rs")], &[DECL]));
    assert!(env_policy(HEAP, &[DECL]));
}

#[test]
fn plant_i10_count_changing_declaration() {
    assert!(!env_policy(HEAP, &[Decl { changes_counts: true, ..DECL }]));
}

#[test]
fn plant_i10_stale_declaration() {
    assert!(!env_policy(&[], &[DECL]));
}

#[test]
fn plant_i10_openeb_dependency() {
    assert!(!open_build(&[("serde", None), ("metavision-hal", None)]));
    assert!(!open_build(&[("psee-sys", Some("MetavisionSDK"))]));
    assert!(open_build(&[("serde", None), ("libc", Some("c"))]));
}

// The real Linux ioctl structures and request builders, tested without a V4L2 device.
#[cfg(target_os = "linux")]
#[allow(dead_code)]
#[path = "../../unievent-backend-genx320/src/v4l2_abi.rs"]
mod v4l2_abi;

#[cfg(target_os = "linux")]
#[test]
fn today_i10_linux_ioctl_matches_c_abi() {
    use core::mem::{offset_of, size_of};
    use v4l2_abi::{Buffer, Format};
    // Linux videodev2.h ILP32/LP64 layouts, including the timestamp and pointer union.
    let layout32 = [size_of::<Buffer<i32, u32>>(), offset_of!(Buffer<i32, u32>, tv_sec), offset_of!(Buffer<i32, u32>, sequence), offset_of!(Buffer<i32, u32>, m), offset_of!(Buffer<i32, u32>, length), size_of::<Format<u32>>(), offset_of!(Format<u32>, fmt)];
    let layout64 = [size_of::<Buffer<i64, u64>>(), offset_of!(Buffer<i64, u64>, tv_sec), offset_of!(Buffer<i64, u64>, sequence), offset_of!(Buffer<i64, u64>, m), offset_of!(Buffer<i64, u64>, length), size_of::<Format<u64>>(), offset_of!(Format<u64>, fmt)];
    // Size is the ABI-dependent part of _IOC; libc supplies the target's direction bits.
    let size_bits = |r: [libc::c_ulong; 3]| r.map(|n| (n >> 16) & 0x1fff);
    let sizes = [size_bits(v4l2_abi::requests::<i32, u32>()), size_bits(v4l2_abi::requests::<i64, u64>())];
    assert_eq!((layout32, layout64, sizes), ([68, 20, 44, 52, 56, 204, 4], [88, 24, 56, 64, 72, 208, 8], [[204, 68, 68], [208, 88, 88]]), "Linux ioctl argument layouts and encoded sizes must share the target C ABI");
}

// Exercise the compiler's non-Linux reachability analysis with the real module, without requiring target std.
#[cfg(target_os = "linux")]
#[test]
fn today_i10_nonlinux_latency_compiles_without_warnings() {
    let original = include_str!("../../unievent-cli/src/latency.rs");
    let source = original.replace("target_os = \"linux\"", "target_os = \"windows\"");
    let cli = include_str!("../../unievent-cli/src/lib.rs");
    let status = &cli[cli.find("#[derive(Debug)]\nstruct ReportedStatus").unwrap()..cli.find("\nfn finish_stdout()").unwrap()];
    let source = format!("type R = Result<(), Box<dyn std::error::Error>>;\n{status}\nmod latency {{\n{source}\n}}\npub fn run(args: &[String]) -> R {{ latency::run(args) }}\n");
    let scratch = std::env::temp_dir().join(format!("event-vision-sdk-latency-cfg-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();
    let input = scratch.join("latency_cfg.rs");
    std::fs::write(&input, source).unwrap();
    let result = std::process::Command::new("rustc")
        .args(["--crate-name", "latency_cfg", "--crate-type", "lib", "--edition", "2021", "--deny", "warnings", "--emit", "metadata"])
        .arg(&input).arg("-o").arg(scratch.join("latency_cfg.rmeta"))
        .output().expect("rustc is required for the compile gate");
    std::fs::remove_dir_all(&scratch).unwrap();
    assert!(result.status.success(), "non-Linux latency code emitted compiler diagnostics: {}", String::from_utf8_lossy(&result.stderr));
}
