#![cfg(target_os = "linux")]
use serde_json::Value;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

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

#[test]
fn memory_meter_keeps_slot_counters_outside_the_capacities() {
    let root = std::env::temp_dir().join(format!("studio-memory-capacities-{}", std::process::id()));
    std::fs::create_dir_all(root.join("data")).unwrap();
    let raw = root.join("stepped.raw");
    let mut bytes = b"% evt 2.1
% format EVT21;height=320;width=320
% endianness little
% end
".to_vec();
    for tick in (0..4_000_000u64).step_by(64) {
        bytes.extend_from_slice(&(0x8000_0000_0000_0000u64 | ((tick >> 6) << 32)).to_le_bytes());
        let words = if (1_000_000..3_000_000).contains(&tick) { 40 } else { 1 };
        for k in 0..words {
            bytes.extend_from_slice(&((1u64 << 60) | ((k % 10 * 32) << 43) | ((k * 7 % 320) << 32) | 0xffff).to_le_bytes());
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
    let mut running = Running { child, root };
    let started = Instant::now();
    let (mut last, mut seen) = (0, 0);
    while started.elapsed() < Duration::from_secs(30) {
        assert!(running.child.try_wait().unwrap().is_none(), "Studio exited");
        std::thread::sleep(Duration::from_millis(100));
        let Some(s) = state(port) else { continue };
        let memory = &s["meters"]["memory"];
        let Some(caps) = memory["capacities"].as_array() else { continue };
        assert_eq!(caps.iter().map(|c| c["name"].as_str().unwrap_or("")).collect::<Vec<_>>(), ["ring"], "ONLY_MEASURED_OR_DECLARED_CAPACITIES");
        assert!(caps.iter().all(|c| c["region"].as_str().is_some_and(|r| !r.is_empty())), "EVERY_CAPACITY_NAMES_ITS_REGION {caps:?}");
        let slots = &memory["session_slots"];
        let Some(written) = slots["slot_written_high_water_bytes"].as_u64() else { continue };
        let resident = slots["slot_resident_estimate_bytes"].as_u64().expect("SLOT_RESIDENT_ESTIMATE_PUBLISHED");
        let ceiling = slots["slot_ceiling_bytes"].as_u64().expect("SLOT_CEILING_PUBLISHED");
        assert!(written >= last, "SLOT_HIGH_WATER_NEVER_FALLS {written} < {last}");
        assert!(written <= ceiling && resident <= ceiling, "SLOT_COUNTERS_WITHIN_CEILING {written} {resident} {ceiling}");
        assert_eq!(slots["slot_map_failures"].as_u64(), Some(0), "SLOT_MAP_FAILURES_PUBLISHED");
        assert!(slots["slot_largest_packet_bytes"].as_u64().is_some_and(|n| n <= 65_536), "SLOT_LARGEST_PACKET_PUBLISHED");
        last = written;
        if written >= 1168 * 5_000 {
            seen += 1;
            if seen >= 20 {
                return;
            }
        }
    }
    panic!("SLOT_COUNTERS_FOLLOW_THE_RATE_PEAK: written high water {last}");
}
