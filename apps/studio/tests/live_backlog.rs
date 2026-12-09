//! Exercise the actual live Session, Clean filter, recorder, clock and renderer under overload.
#![cfg(target_os = "linux")]
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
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

fn rows(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path).unwrap_or_default().lines().filter_map(|line| {
        let v: Value = serde_json::from_str(line).ok()?;
        (v["t"] == "studio_perf").then_some(v)
    }).collect()
}

fn state(port: u16) -> Value {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    stream.write_all(b"GET /api/v1/state HTTP/1.0\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
    let mut reply = String::new();
    stream.read_to_string(&mut reply).unwrap();
    assert!(reply.starts_with("HTTP/1.0 200") || reply.starts_with("HTTP/1.1 200"), "{reply}");
    serde_json::from_str(reply.split_once("\r\n\r\n").unwrap().1).unwrap()
}

#[test]
fn live_view_drains_queued_packets_before_rendering_again() {
    let root = std::env::temp_dir().join(format!("studio-live-backlog-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let raw = root.join("paced.raw");
    let mut bytes = b"% evt 2.1\n% format EVT21;height=320;width=320\n% endianness little\n% end\n".to_vec();
    // Three adjacent 32-pixel vectors plus one isolated noise event every 64 us: 1,515,625 events/s.
    // The edge moves down the sensor; the isolated pixel has no neighbours and exercises actual filtering.
    for tick in (0..5_000_000u64).step_by(64) {
        bytes.extend_from_slice(&(0x8000_0000_0000_0000u64 | ((tick >> 6) << 32)).to_le_bytes());
        let row = 64 + ((tick >> 6) % 160);
        let pol = (tick >> 6) & 1;
        for x in [64u64, 96, 128] {
            let word = (pol << 60) | (x << 43) | (row << 32) | 0xffff_ffff;
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes.extend_from_slice(&((300u64 << 43) | (300u64 << 32) | 1).to_le_bytes());
    }
    std::fs::write(&raw, bytes).unwrap();
    let data = root.join("data");
    std::fs::create_dir_all(&data).unwrap();
    let render = json!({"mode":"polarity","polarity":"both","window_us":1_000,"decay_tau_us":100_000,
        "count_max":8,"display_hz":60,"motion_events":20_000,"rhythm_window_us":2_000_000,
        "spacetime_depth_us":500_000,"voxel_window_us":40_000,"afterglow":true,"orient":{"fx":1,"fy":1,"rot":0}});
    // Omit noise.mode deliberately: this pins the product's default Clean mode rather than overriding it.
    std::fs::write(data.join("studio.json"), serde_json::to_vec(&json!({"n":0,"render":render,"noise":{"mask":null,"mute":false}})).unwrap()).unwrap();
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let log = root.join("perf.jsonl");
    let stderr = std::fs::File::create(&log).unwrap();
    let child = Command::new(env!("CARGO_BIN_EXE_event-vision-sdk-studio"))
        .args(["--port", &port.to_string(), "--bind", "127.0.0.1", "--dev"])
        .arg(format!("replay:{}", raw.display()))
        .arg("--data").arg(&data)
        .env("STUDIO_PERF", "1").env("STUDIO_PERF_RENDER_DELAY_US", "25000")
        .stdout(Stdio::null()).stderr(stderr).spawn().unwrap();
    let mut running = Running { child, root };
    let started = Instant::now();
    let samples = loop {
        let samples = rows(&log);
        if samples.len() >= 3 { break samples; }
        assert!(running.child.try_wait().unwrap().is_none(), "Studio exited: {}", std::fs::read_to_string(&log).unwrap_or_default());
        assert!(started.elapsed() < Duration::from_secs(20), "no live stage samples: {}", std::fs::read_to_string(&log).unwrap_or_default());
        std::thread::sleep(Duration::from_millis(25));
    };
    let status = state(port);
    println!("LIVE_BACKLOG_STATE {}", serde_json::to_string(&status).unwrap());
    println!("LIVE_BACKLOG_SAMPLES {}", serde_json::to_string(&samples).unwrap());
    assert_eq!(status["render"]["window_us"], 1_000, "regression must use the 1 ms render window");
    assert_eq!(status["noise"]["mode"], "clean", "the product's default filter must remain Clean");
    let filter = &status["noise"]["view"];
    assert_eq!(filter["mode"], "clean", "the actual live filter must be Clean");
    let render_delay_us = 25_000i64;
    let budget_us = render_delay_us + 2 * 16_667 + 16_000;
    let ages: Vec<i64> = samples.iter().map(|r| r["gauges"]["capture_sensor_us"].as_i64().unwrap() - r["gauges"]["produced_frame_sensor_us"].as_i64().unwrap()).collect();
    println!("LIVE_BACKLOG_PICTURE_AGE_US {ages:?}");
    for &age in &ages {
        assert!((0..=budget_us).contains(&age), "LIVE_PICTURE_AGE_MUST_STAY_WITHIN_ITS_BUDGET: the rendered picture is {age} us behind the newest captured packet, budget {budget_us} us: {ages:?}");
    }
    for pair in samples.windows(2) {
        let a = &pair[0];
        let b = &pair[1];
        let view = b["gauges"]["view_seq"].as_u64().unwrap_or(0);
        let capture = b["gauges"]["capture_seq"].as_u64().unwrap_or(0);
        assert!(view > a["gauges"]["view_seq"].as_u64().unwrap_or(0)
            && b["counters"]["decoded_events"].as_u64().unwrap_or(0) > 0
            && capture.saturating_sub(view) < 128,
            "live view must drain past render-induced backlog: view={view}, capture={capture}, samples={samples:?}");
        let events = b["counters"]["replay_events_released"].as_u64().unwrap();
        let interval = b["interval_us"].as_u64().unwrap();
        assert!(events > interval, "the real live source must exceed 1M events/s: events={events}, interval_us={interval}");
    }
    assert!(filter["admitted"].as_u64().unwrap() > 10_000, "the live filter must process the stimulus");
    assert!(filter["kept"].as_u64().unwrap() > 10_000, "the moving edge must reach the picture");
    assert!(filter["unsupported"].as_u64().unwrap() > 0, "Clean must reject the isolated noise");
    for r in samples {
        let g = &r["gauges"];
        assert_eq!(g["record_lane_lost"].as_u64(), Some(0), "recording must not lose packets");
        assert_eq!(g["record_unwritten"].as_u64(), Some(0), "recording must write its packets");
        assert_eq!(g["ledger_lane_lost"].as_u64(), Some(0), "independent ledger must not lose packets");
        assert_eq!(g["session_starved"].as_u64(), Some(0), "capture must retain its reserve");
        let admitted = g["session_admitted"].as_u64().unwrap();
        let written = g["record_written"].as_u64().unwrap();
        assert!(written >= admitted.saturating_sub(64), "recorder must keep up independently: admitted={admitted}, written={written}");
    }
}
