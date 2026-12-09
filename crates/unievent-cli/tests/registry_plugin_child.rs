#![cfg(target_os = "linux")]

use std::process::Command;
use std::time::{Duration, Instant};

fn alive(pid: &str) -> bool {
    std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|s| s.rsplit(") ").next().is_some_and(|r| !r.starts_with('Z')))
}

#[test]
fn a_plugin_child_dies_with_a_killed_caller() {
    let dir = std::env::temp_dir().join(format!("event-vision-sdk-plugin-child-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("slow.json"), r#"{"name":"slow","extensions":["slow"],"timeout_s":600,"read":["sh","-c","echo $$ > \"$0.pid\"; exec sleep 60","{path}"]}"#).unwrap();
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::set_permissions(dir.join("slow.json"), std::fs::Permissions::from_mode(0o644)).unwrap();
    }
    let input = dir.join("a.slow");
    std::fs::write(&input, b"x").unwrap();
    let pid_file = dir.join("a.slow.pid");
    let mut cli = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk")).arg("info").arg(&input).env("EVENT_VISION_SDK_FORMAT_PATH", &dir).spawn().unwrap();
    let start = Instant::now();
    while !std::fs::read_to_string(&pid_file).is_ok_and(|s| s.ends_with('\n')) && start.elapsed() < Duration::from_secs(30) {
        std::thread::sleep(Duration::from_millis(20));
    }
    let pid = std::fs::read_to_string(&pid_file).unwrap().trim().to_string();
    cli.kill().unwrap();
    cli.wait().unwrap();
    let killed = Instant::now();
    while alive(&pid) && killed.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(20));
    }
    let survived = alive(&pid);
    if survived {
        let _ = Command::new("kill").arg("-9").arg(&pid).status();
    }
    std::fs::remove_dir_all(dir).unwrap();
    assert!(!survived, "PLUGIN_CHILD_MUST_DIE_WITH_ITS_CALLER");
}
