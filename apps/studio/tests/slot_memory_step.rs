#![cfg(target_os = "linux")]
mod anon_name;

use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const BAND_BYTES: f64 = 2_000_000.0;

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

fn rss(pid: u32) -> Option<f64> {
    let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    let kb: f64 = status.lines().find(|l| l.starts_with("VmRSS:"))?.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024.0)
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

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[test]
fn a_rate_step_leaves_no_retained_step_in_the_session_slots() {
    if let Err(why) = anon_name::anon_names() {
        eprintln!("SKIP: {why}");
        return;
    }
    let root = std::env::temp_dir().join(format!("studio-slot-memory-step-{}", std::process::id()));
    std::fs::create_dir_all(root.join("data")).unwrap();
    std::fs::write(root.join("data/studio.json"), json!({ "n": 0, "ring": { "max_mb": 16.0, "seconds": 5.0 } }).to_string()).unwrap();
    let raw = root.join("stepped.raw");
    let mut bytes = b"% evt 2.1\n% format EVT21;height=320;width=320\n% endianness little\n% end\n".to_vec();
    for tick in (0..30_000_000u64).step_by(64) {
        bytes.extend_from_slice(&(0x8000_0000_0000_0000u64 | ((tick >> 6) << 32)).to_le_bytes());
        let words = if (8_000_000..10_000_000).contains(&tick) { 120 } else { 1 };
        for k in 0..words {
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
    let running = Running { child, root };
    let started = Instant::now();
    let mut samples: Vec<(f64, f64, Option<u64>, Option<f64>)> = Vec::new();
    let mut high: Option<f64> = None;
    while started.elapsed() < Duration::from_secs(60) {
        std::thread::sleep(Duration::from_millis(200));
        let (Some(s), Some(r)) = (state(port), rss(pid)) else { continue };
        let Some(ring) = region(pid, "[anon:event-vision-sdk-studio-ring]") else { continue };
        let ev_s = s["meters"]["stats"]["ev_s"].as_f64().unwrap_or(0.0);
        let written = s["meters"]["memory"]["session_slots"]["slot_written_high_water_bytes"].as_u64();
        let now = started.elapsed().as_secs_f64();
        samples.push((now, r - ring, written, region(pid, "[anon:event-vision-sdk-session-slots]")));
        if high.is_none() && ev_s > 1e6 && now > 5.0 {
            high = Some(now);
        }
        if high.is_some_and(|h| now - h > 19.0) {
            break;
        }
    }
    let high = high.expect("STIMULUS_HIGH_PHASE_SEEN");
    let window = |a: f64, b: f64, f: &dyn Fn(&(f64, f64, Option<u64>, Option<f64>)) -> Option<f64>| -> Vec<f64> {
        samples.iter().filter(|x| x.0 - high >= a && x.0 - high < b).filter_map(f).collect()
    };
    let (before, after) = (window(-4.0, -1.0, &|x| Some(x.1)), window(12.0, 19.0, &|x| Some(x.1)));
    assert!(before.len() >= 5 && after.len() >= 10, "SAMPLES {} before, {} after", before.len(), after.len());
    let (slots_before, slots_after) = (window(-4.0, -1.0, &|x| x.3), window(12.0, 19.0, &|x| x.3));
    assert!(slots_before.len() == before.len() && slots_after.len() == after.len(), "SLOT_MAPPING_MEASURED in /proc/{pid}/smaps");
    let written = samples.iter().filter_map(|x| x.2).max().unwrap_or(0);
    assert!(written >= 1168 * 10_000, "STIMULUS_FILLED_THE_SLOTS: written high water {written}");
    let process = median(after) - median(before);
    let slots = median(slots_after) - median(slots_before);
    drop(running);
    eprintln!("RETAINED process {:.3} MB slots {:.3} MB", process / 1e6, slots / 1e6);
    assert!(slots < BAND_BYTES, "SLOT_STEP_AFTER_RATE_PEAK {:.1} MB against a {:.1} MB band (process retained {:.1} MB, slots written high water {:.1} MB)",
        slots / 1e6, BAND_BYTES / 1e6, process / 1e6, written as f64 / 1e6);
}
