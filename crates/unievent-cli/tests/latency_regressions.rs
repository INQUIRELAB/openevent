//! CLI latency regressions exercise validation before hardware access and real CSV auditing.
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

// Compile the production artifact writer. These stubs satisfy unrelated command-entry references;
// invoking one in a test is an error, so they cannot stand in for the writer under test.
#[allow(dead_code)]
#[path = "../src/latency.rs"]
mod latency;
#[allow(dead_code)]
#[path = "../src/live.rs"]
mod live;
type R = Result<(), Box<dyn std::error::Error>>;
fn usage_error(_: impl Into<String>) -> Box<dyn std::error::Error> { unreachable!("compile-only usage stub") }
fn reported_status(_: i32) -> R { unreachable!("compile-only status stub") }
fn stdout_is_broken() -> bool { unreachable!("compile-only stdout stub") }


struct Scratch(PathBuf);
impl Scratch {
    fn new(label: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("event_vision_sdk_latency_{label}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn path(&self, name: &str) -> PathBuf { self.0.join(name) }
}
impl Drop for Scratch {
    fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
}
fn latency(args: &[&str], out: Option<&Path>) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk"));
    cmd.arg("latency").args(args);
    if let Some(out) = out { cmd.arg("--out").arg(out); }
    cmd.output().unwrap()
}
fn stderr(out: &Output) -> String { String::from_utf8_lossy(&out.stderr).into_owned() }

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "live latency needs Linux (V4L2); the CLI refuses it before validating on other systems")]
fn today_latency_no_writes_requires_no_gate_before_side_effects() {
    let scratch = Scratch::new("no_writes");
    let dest = scratch.path("must_not_exist");
    let out = latency(&["run", "--no-writes", "--mask", "missing-mask.txt", "--write1-pol", "on"], Some(&dest));
    let message = stderr(&out);
    assert!(out.status.code() == Some(2) && !dest.exists() && message.contains("--no-writes requires --no-gate"), "no-writes validation: status={:?}, output_exists={}, stderr={message}", out.status.code(), dest.exists());
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "live latency needs Linux (V4L2); the CLI refuses it before validating on other systems")]
fn today_latency_led_cpu_none_reaches_hardware_checks() {
    let scratch = Scratch::new("led_none");
    let out = latency(&["calibrate", "--led-cpu", "none", "--dev", "/event_vision_sdk/missing-camera"], Some(&scratch.path("out")));
    let message = stderr(&out);
    assert!(out.status.code() == Some(1) && !message.contains("--led-cpu needs a number") && message.contains("/sys/class/leds/ACT/brightness"), "LED affinity off: status={:?}, stderr={message}", out.status.code());
}

#[test]
fn today_latency_failed_calibration_preserves_output_absence() {
    let scratch = Scratch::new("calibrate");
    let dest = scratch.path("must_not_exist");
    let out = latency(&["calibrate", "--dev", "/event_vision_sdk/missing-camera"], Some(&dest));
    assert!(!out.status.success() && !dest.exists(), "failed calibration created {}: {}", dest.display(), stderr(&out));
}

#[test]
fn today_latency_audit_includes_trial_zero() {
    let scratch = Scratch::new("audit_zero");
    let csv = scratch.path("buffers.csv");
    let mut text = String::from("k,frame_start_ns,dq_ns,seq,mask_on,mask_off\n");
    let mut fs = 0i64;
    for i in 0..2000u32 {
        fs += if (1000..1010).contains(&i) { 961_000 } else { 240_000 };
        text += &format!("0,{fs},{},{i},0,0\n", fs + 300_000);
    }
    std::fs::write(&csv, text).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).args(["latency", "audit-buffers"]).arg(&csv).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.code() == Some(3) && text.contains("\"trials_invalidated\":[0]"), "trial-zero audit: status={:?}, stdout={text}, stderr={}", out.status.code(), stderr(&out));
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "live latency needs Linux (V4L2); the CLI refuses it before validating on other systems")]
fn today_latency_value_flags_reject_missing_and_following_options() {
    let scratch = Scratch::new("values");
    let dest = scratch.path("must_not_exist");
    let flags = ["--out", "--dev", "--nbuf", "--window-us", "--expect-window", "--det-us", "--real", "--switches", "--settle-ms", "--mask", "--profile", "--write1-pol", "--led-cpu", "--csi2-regs"];
    let mut failures = Vec::new();
    for flag in flags {
        for trailing_option in [false, true] {
            let mut cmd = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk"));
            cmd.args(["latency", "calibrate", "--out"]).arg(&dest).arg(flag);
            if trailing_option { cmd.arg("--no-gate"); }
            let out = cmd.output().unwrap();
            let message = stderr(&out);
            if out.status.code() != Some(2) || dest.exists() || !message.contains(flag) {
                failures.push(format!("{flag} following_option={trailing_option}: {:?}: {message}", out.status.code()));
            }
        }
    }
    assert!(failures.is_empty(), "latency value flags reached side effects or lost option name: {failures:?}");
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "live latency needs Linux (V4L2); the CLI refuses it before validating on other systems")]
fn today_latency_numeric_values_do_not_truncate() {
    let scratch = Scratch::new("numeric_overflow");
    let dest = scratch.path("must_not_exist");
    let mut failures = Vec::new();
    for (flag, value) in [("--nbuf", "4294967296"), ("--window-us", "4294967296"), ("--expect-window", "4294967296"), ("--led-cpu", "1024")] {
        let out = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).args(["latency", "calibrate", "--out"]).arg(&dest).args([flag, value]).output().unwrap();
        let message = stderr(&out);
        if out.status.code() != Some(2) || dest.exists() || !message.contains(flag) {
            failures.push(format!("{flag} {value}: {:?}: {message}", out.status.code()));
        }
    }
    assert!(failures.is_empty(), "latency numeric overflow or unsafe CPU index accepted: {failures:?}");
}

#[test]
fn today_latency_missing_audit_csv_names_path() {
    let scratch = Scratch::new("audit_missing");
    let csv = scratch.path("missing-buffers.csv");
    let out = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).args(["latency", "audit-buffers"]).arg(&csv).output().unwrap();
    let message = stderr(&out);
    assert!(out.status.code() == Some(1) && message.contains(csv.to_str().unwrap()), "missing CSV error omitted {}: {message}", csv.display());
}


#[test]
fn today_latency_malformed_audit_csv_names_path() {
    let scratch = Scratch::new("audit_malformed");
    let csv = scratch.path("malformed-buffers.csv");
    std::fs::write(&csv, "k,frame_start_ns,dq_ns,seq\nnot-a-number,1,1,1\n").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).args(["latency", "audit-buffers"]).arg(&csv).output().unwrap();
    let message = stderr(&out);
    assert!(out.status.code() == Some(1) && message.contains(csv.to_str().unwrap()) && message.contains("line 2"), "invalid CSV error omitted {}: {message}", csv.display());
}

#[test]
fn today_latency_output_file_errors_name_full_artifact_paths() {
    use std::io::Write;
    let scratch = Scratch::new("output_errors");
    let missing = scratch.path("missing-parent/summary.json");
    let missing = missing.to_str().unwrap();
    let mut errors = vec![(missing.to_string(), latency::output_file(missing, |file| file.write_all(b"summary")).unwrap_err())];
    #[cfg(target_os = "linux")]
    {
        // A small write fails at flush; a large write reaches the file directly.
        errors.push(("/dev/full".into(), latency::output_file("/dev/full", |file| file.write_all(b"summary")).unwrap_err()));
        errors.push(("/dev/full".into(), latency::output_file("/dev/full", |file| file.write_all(&[0u8; 16_384])).unwrap_err()));
    }
    assert!(errors.iter().all(|(path, error)| error.contains(path)), "latency artifact create/write/flush errors omitted paths: {errors:?}");
}


#[cfg(target_os = "linux")]
#[test]
fn latency_receiver_probe() {
    let Some(path) = std::env::var_os("EVENT_VISION_SDK_LATENCY_CSI_PATH") else { return };
    let mut args = vec!["latency".into(), "calibrate".into(), "--out".into(), "unused-output".into(), "--csi2-regs".into(), path.to_string_lossy().into_owned()];
    if std::env::var_os("EVENT_VISION_SDK_LATENCY_CSI_ALLOW").is_some() { args.push("--receiver-helper".into()); }
    println!("receiver={:?}", latency::probe_receiver(&args));
}

#[cfg(target_os = "linux")]
#[test]
fn today_latency_receiver_helper_requires_explicit_opt_in() {
    use std::os::unix::fs::PermissionsExt;
    let scratch = Scratch::new("receiver_helper");
    let sudo = scratch.path("sudo");
    std::fs::write(&sudo, "#!/bin/sh\nprintf invoked >> \"$EVENT_VISION_SDK_LATENCY_CSI_MARKER\"\nexit 1\n").unwrap();
    std::fs::set_permissions(&sudo, std::fs::Permissions::from_mode(0o755)).unwrap();
    let marker = scratch.path("spawned");
    let missing = scratch.path("missing_regs");
    let path = format!("{}:{}", scratch.0.display(), std::env::var("PATH").unwrap_or_default());
    let probe = |allow| {
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", "latency_receiver_probe", "--nocapture"]).env("PATH", &path)
            .env("EVENT_VISION_SDK_LATENCY_CSI_PATH", &missing).env("EVENT_VISION_SDK_LATENCY_CSI_MARKER", &marker).env_remove("EVENT_VISION_SDK_LATENCY_CSI_ALLOW");
        if allow { cmd.env("EVENT_VISION_SDK_LATENCY_CSI_ALLOW", "1"); }
        cmd.output().unwrap()
    };
    let default = probe(false);
    let note = String::from_utf8_lossy(&default.stdout);
    let no_helper = default.status.success() && !marker.exists() && note.contains("not timed") && note.contains("--receiver-helper") && note.contains("missing_regs");
    let explicit = probe(true);
    let opted_in = explicit.status.success() && marker.exists();
    assert!(no_helper && opted_in, "latency receiver helper ignored opt-in: default={}, explicit={}, marker={}", note, String::from_utf8_lossy(&explicit.stdout), marker.exists());
}
