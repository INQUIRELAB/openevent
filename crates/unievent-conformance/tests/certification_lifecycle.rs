//! Runtime lifecycle contract for every public certification entrypoint.
#![cfg(target_os = "linux")]
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};
use unievent_backend::harness::{certify_process, certify_worker_with_clock, Plan, ProcessJob, Report};

const DISPATCH: &str = "__certification_lifecycle_dispatch";

#[test]
fn lifecycle_worker() {
    if !std::env::args().any(|a| a == DISPATCH) { return; }
    let mode = std::env::current_dir().unwrap().file_name().unwrap().to_str().unwrap().to_owned();
    std::fs::write("pid", std::process::id().to_string()).unwrap();
    if mode == "dispatch" {
        std::fs::write("ready", b"dispatch blocked").unwrap();
        loop { std::thread::park(); }
    }
    let now = Instant::now();
    certify_worker_with_clock(std::sync::Arc::new(move || now), move |_, _| {
        if mode == "blocked" {
            std::fs::write("ready", b"job blocked").unwrap();
            loop { std::thread::park(); }
        }
        // Even a successful or failed closure can have spawned another thread. Exiting the worker must stop it.
        let (started, ready) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            started.send(()).unwrap();
            loop { std::thread::park(); }
        });
        ready.recv().unwrap();
        match mode.as_str() {
            "error" => Err("deliberate lifecycle error".into()),
            "panic" => panic!("deliberate lifecycle panic"),
            _ => Ok(Report::default()),
        }
    });
}

fn run(dir: &Path, mode: &str) -> (Result<Report, String>, bool) {
    let mut command = Command::new(std::env::current_exe().unwrap());
    command.args(["--exact", "lifecycle_worker", "--nocapture", "--skip", DISPATCH]);
    command.current_dir(dir).stderr(std::process::Stdio::null());
    let budget = if ["dispatch", "blocked"].contains(&mode) { Duration::from_millis(200) } else { Duration::from_secs(3) };
    let base = Instant::now();
    let ready = dir.join("ready");
    let clock = std::sync::Arc::new(move || if ready.exists() { base + budget } else { base });
    let result = certify_process(Plan { budget, ..Plan::default() }, ProcessJob::new(command, Vec::new()).with_clock(clock)).map_err(|e| e.to_string());
    let pid = std::fs::read_to_string(dir.join("pid")).unwrap();
    let reaped = !PathBuf::from("/proc").join(&pid).exists();
    println!("entry={mode}, result={result:?}, pid={pid}, reaped={reaped}");
    // A mutation deliberately abandons this child. Clean only this probe's own child before failing the assertion.
    // waitpid(WNOHANG) proves ownership before kill; an already reaped/reused PID is never signalled.
    if !reaped {
        let pid: libc::pid_t = pid.parse().unwrap();
        let mut status = 0;
        if unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) } == 0 {
            assert_eq!(unsafe { libc::kill(pid, libc::SIGKILL) }, 0);
            while unsafe { libc::waitpid(pid, &mut status, 0) } < 0 {
                assert_eq!(std::io::Error::last_os_error().kind(), std::io::ErrorKind::Interrupted);
            }
        }
    }
    (result, reaped)
}

#[test]
fn today_b2_public_certification_entries_reap_all_work() {
    let root = std::env::temp_dir().join(format!("event-vision-sdk-public-certification-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    for mode in ["dispatch", "blocked", "success", "error", "panic"] {
        let dir = root.join(mode);
        std::fs::create_dir(&dir).unwrap();
        let (result, stopped) = run(&dir, mode);
        let expected = match mode {
            "success" => result.is_ok(),
            "error" => result.as_ref().is_err_and(|e| e.contains("deliberate lifecycle error")),
            "panic" => result.as_ref().is_err_and(|e| e.contains("panicked")),
            _ => result.as_ref().is_err_and(|e| e.contains("timed out")),
        };
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(expected && stopped, "PUBLIC_CERTIFICATION_WORKER_SURVIVED: {mode}: result={result:?}, stopped={stopped}");
    }
    std::fs::remove_dir(&root).unwrap();
    // Keep the removed public entry in this contract: overlaying this final regression on the old API must fail.
    // The archived red runtime probe qualifies why that entry cannot remain available; the compile_fail doctest
    // independently proves that clients cannot import it after the migration.
    let public_harness = include_str!("../../unievent-backend/src/harness.rs");
    assert!(!public_harness.contains("pub fn certify<") && !public_harness.contains("pub fn certify_in_thread"),
        "PUBLIC_CERTIFICATION_LEGACY_ENTRY_REMAINS: the old public closure API can return while its worker is alive");

}
