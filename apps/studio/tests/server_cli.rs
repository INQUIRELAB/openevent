use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn binary() -> Command { Command::new(env!("CARGO_BIN_EXE_event-vision-sdk-studio")) }

#[test]
fn help_exits_successfully() {
    let output = binary().arg("--help").output().unwrap();
    assert!(output.status.success(), "--help status: {}", output.status);
    assert!(String::from_utf8_lossy(&output.stderr).contains("usage:") || String::from_utf8_lossy(&output.stdout).contains("usage:"));
}

#[test]
fn version_exits_successfully() {
    let output = binary().arg("--version").output().unwrap();
    assert!(output.status.success(), "--version status: {}", output.status);
    let text = format!("{}{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    assert!(text.contains(env!("CARGO_PKG_VERSION")), "{text}");
}

fn startup(extra: &[&str]) -> String {
    let data = scratch("server-cli");
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw");
    let mut child = binary().arg(file).args(["--port", "0", "--data"]).arg(&data).args(extra).stdout(Stdio::null()).stderr(Stdio::piped()).spawn().unwrap();
    let stderr = child.stderr.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let reader = std::thread::spawn(move || {
        let mut text = String::new();
        for line in BufReader::new(stderr).lines() {
            let line = line.unwrap();
            let ready = line.contains("Studio on http://");
            text.push_str(&line);
            text.push('\n');
            if ready { break; }
        }
        let _ = tx.send(text);
    });
    let result = rx.recv();
    let _ = child.kill();
    let _ = child.wait();
    reader.join().unwrap();
    let _ = std::fs::remove_dir_all(data);
    result.expect("server did not announce its bind address")
}

#[test]
fn default_bind_is_loopback() {
    let text = startup(&[]);
    assert!(text.contains("Studio on http://127.0.0.1:"), "{text}");
    assert!(!text.contains("WARNING"), "loopback should not warn: {text}");
}

#[test]
fn nonloopback_bind_warns_and_pi_explicitly_keeps_lan_bind() {
    let text = startup(&["--bind", "0.0.0.0"]);
    assert!(text.contains("WARNING") && text.contains("0.0.0.0") && text.contains("not loopback"), "{text}");
    for script in ["pi/start.sh", "pi/studio.service"] {
        let text = std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(script)).unwrap();
        assert!(text.contains("--bind 0.0.0.0"), "Pi launcher {script} lost its explicit LAN bind");
    }
}

#[test]
fn obsolete_source_module_is_removed() {
    assert!(!PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/source.rs").exists(), "dead source.rs is still shipped");
}

/// A running Studio on the fixture file: its port, and the child (killed when the guard drops).
struct Running {
    child: std::process::Child,
    port: u16,
    data: PathBuf,
}

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.data);
    }
}

fn scratch(name: &str) -> PathBuf {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    std::env::temp_dir().join(format!("event-vision-sdk-studio-{name}-{}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)))
}

fn running(extra: &[&str]) -> Running {
    let data = scratch("fix-b1");
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw");
    let mut child = binary().arg(file).args(["--port", "0", "--data"]).arg(&data).args(extra).stdout(Stdio::null()).stderr(Stdio::piped()).spawn().unwrap();
    let stderr = child.stderr.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut sent = false;
        for line in BufReader::new(stderr).lines() {
            let Ok(line) = line else { break };
            if !sent {
                if let Some(rest) = line.strip_prefix("Studio on http://127.0.0.1:") {
                    let _ = tx.send(rest.split('/').next().unwrap().parse::<u16>().unwrap());
                    sent = true;
                }
            }
        }
    });
    let port = rx.recv().expect("server did not announce its port");
    Running { child, port, data }
}

/// Status and lower-cased head of `GET path` with the given extra headers.
fn get(port: u16, path: &str, extra: &[(&str, &str)]) -> (u16, String) {
    use std::io::{Read, Write};
    let mut request = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n");
    for (k, v) in extra {
        request += &format!("{k}: {v}\r\n");
    }
    request += "\r\n";
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.write_all(request.as_bytes()).unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).unwrap();
    let text = String::from_utf8_lossy(&raw).to_ascii_lowercase();
    let head = text.split("\r\n\r\n").next().unwrap_or("").to_string();
    (head.split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap_or(0), head)
}

#[test]
fn fix_b1_the_binary_enforces_its_access_key_file() {
    let dir = scratch("fix-b1-key");
    std::fs::create_dir_all(&dir).unwrap();
    let key_file = dir.join("studio.key");
    std::fs::write(&key_file, "0123456789abcdef0123456789\n").unwrap();
    let s = running(&["--access-key-file", key_file.to_str().unwrap()]);
    assert_eq!(get(s.port, "/healthz", &[]).0, 401, "no key");
    assert_eq!(get(s.port, "/healthz", &[("X-Studio-Key", "0123456789abcdef0123456789")]).0, 200, "the key from the file, without its newline");
    let (status, head) = get(s.port, "/?key=0123456789abcdef0123456789", &[]);
    assert_eq!(status, 303);
    assert!(head.contains("httponly") && head.contains("samesite=strict"), "{head}");
    assert_eq!(get(s.port, "/healthz", &[("Origin", "http://evil.example"), ("X-Studio-Key", "0123456789abcdef0123456789")]).0, 403, "the key does not let another site in");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn fix_b1_without_a_key_file_the_binary_answers_without_a_key_but_not_to_another_site() {
    let s = running(&[]);
    assert_eq!(get(s.port, "/healthz", &[]).0, 200);
    assert_eq!(get(s.port, "/api/v1/state", &[("Origin", "http://untrusted.example")]).0, 403);
}

#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "the camera ownership check needs Linux and runs before the access-key check")]
fn fix_b1_a_missing_or_weak_access_key_file_stops_startup() {
    let dir = scratch("fix-b1-bad");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("weak.key"), "short\n").unwrap();
    for file in [dir.join("weak.key"), dir.join("absent.key")] {
        let out = binary().args(["--port", "0", "--data"]).arg(dir.join("data")).arg("--access-key-file").arg(&file).stdin(Stdio::null()).output().unwrap();
        assert_eq!(out.status.code(), Some(2), "{}: {}", file.display(), String::from_utf8_lossy(&out.stderr));
        assert!(String::from_utf8_lossy(&out.stderr).contains("access key"), "{}", String::from_utf8_lossy(&out.stderr));
    }
    let _ = std::fs::remove_dir_all(dir);
}
