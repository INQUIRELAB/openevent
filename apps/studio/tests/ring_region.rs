#![cfg(target_os = "linux")]
mod anon_name;

use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const RING_REGION: &str = "[anon:event-vision-sdk-studio-ring]";

struct Running { child: Child, root: PathBuf }
impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn state(port: u16) -> Option<Value> {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(3))).ok()?;
    stream.write_all(b"GET /api/v1/state HTTP/1.0\r\nHost: localhost\r\nConnection: close\r\n\r\n").ok()?;
    let mut reply = String::new();
    stream.read_to_string(&mut reply).ok()?;
    serde_json::from_str(reply.split_once("\r\n\r\n")?.1).ok()
}

fn region(pid: u32, name: &str) -> Option<f64> {
    let smaps = std::fs::read_to_string(format!("/proc/{pid}/smaps")).ok()?;
    let (mut inside, mut found, mut rss) = (false, false, 0.0);
    for line in smaps.lines() {
        let first = line.split_whitespace().next().unwrap_or("");
        if first.contains('-') && !first.ends_with(':') {
            inside = line.ends_with(name);
            found |= inside;
        } else if inside && first == "Rss:" {
            rss += line.split_whitespace().nth(1)?.parse::<f64>().ok()? * 1024.0;
        }
    }
    found.then_some(rss)
}

#[test]
fn the_ring_lives_in_its_own_measured_region() {
    if let Err(why) = anon_name::anon_names() {
        eprintln!("SKIP: {why}");
        return;
    }
    let root = std::env::temp_dir().join(format!("studio-ring-region-{}", std::process::id()));
    std::fs::create_dir_all(root.join("data")).unwrap();
    std::fs::write(root.join("data/studio.json"), json!({ "n": 0, "ring": { "max_mb": 16.0, "seconds": 5.0 } }).to_string()).unwrap();
    let raw = root.join("dense.raw");
    let mut bytes = b"% evt 2.1\n% format EVT21;height=320;width=320\n% endianness little\n% end\n".to_vec();
    for tick in (0..30_000_000u64).step_by(64) {
        bytes.extend_from_slice(&(0x8000_0000_0000_0000u64 | ((tick >> 6) << 32)).to_le_bytes());
        for k in 0..40u64 {
            bytes.extend_from_slice(&((1u64 << 60) | ((k % 10 * 32) << 43) | ((k * 7 % 320) << 32) | 1).to_le_bytes());
        }
    }
    std::fs::write(&raw, bytes).unwrap();
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let child = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk-studio"))
        .args(["--port", &port.to_string(), "--bind", "127.0.0.1", "--dev"])
        .arg(format!("replay:{}", raw.display()))
        .arg("--data").arg(root.join("data"))
        .stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
    let pid = child.id();
    let _running = Running { child, root };
    let started = Instant::now();
    let mut checked = 0;
    while started.elapsed() < Duration::from_secs(40) && checked < 20 {
        std::thread::sleep(Duration::from_millis(250));
        let Some(s) = state(port) else { continue };
        let Some(ring) = s["meters"]["memory"]["capacities"].as_array().and_then(|c| c.iter().find(|c| c["name"] == "ring")).cloned() else { continue };
        assert_eq!(ring["region"], RING_REGION, "RING_CAPACITY_NAMES_ITS_MAPPING {ring}");
        assert_eq!(ring["map_failures"].as_u64(), Some(0), "RING_MAP_FAILURES_PUBLISHED {ring}");
        let logical = ring["allocated_bytes"].as_f64().unwrap();
        if logical < 8e6 {
            continue;
        }
        let resident = region(pid, RING_REGION).expect("RING_REGION_IN_SMAPS");
        assert!(resident >= 0.8 * logical && resident <= logical + 4e6, "RING_RESIDENT_MATCHES_ITS_BYTES resident {resident} logical {logical}");
        checked += 1;
    }
    assert_eq!(checked, 20, "RING_FILLED: {checked} checked samples");
}
