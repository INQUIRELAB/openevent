#![cfg(target_os = "linux")]
#[allow(dead_code)]
#[path = "../src/live.rs"]
mod live;
type R = Result<(), Box<dyn std::error::Error>>;
fn usage_error(message: impl Into<String>) -> Box<dyn std::error::Error> { message.into().into() }

// Model exact read intervals while retaining the real request/collect reader and sampler worker.
struct SpanTimes { origin: std::time::Instant }
impl live::ReceiverTestControl for SpanTimes {
    fn times(&self, point: live::ReceiverPoint, _began: std::time::Instant, _completed: std::time::Instant)
        -> (std::time::Instant, std::time::Instant) {
        use live::ReceiverPoint::*;
        let (began, completed) = match point {
            Pre => (0, 1), On => (66, 101), First => (101, 136),
            Last => (136, 137), Post => (202, 203), Mid => panic!("unexpected periodic read"),
        };
        (self.origin + std::time::Duration::from_millis(began), self.origin + std::time::Duration::from_millis(completed))
    }
}
#[test]
fn receiver_span_probe() {
    use live::{ReceiverPoint, ReceiverSampler};
    use std::time::Instant;
    let Some(path) = std::env::var_os("EVENT_VISION_SDK_TEST_CSI_PATH") else { return; };
    let origin = Instant::now();
    live::with_receiver_test_control(std::sync::Arc::new(SpanTimes { origin }), || {
        let mut sampler = ReceiverSampler::open(Some(std::path::Path::new(&path)), true, origin);
        let pre = sampler.read(ReceiverPoint::Pre);
        let on = sampler.read(ReceiverPoint::On);
        let first = sampler.read(ReceiverPoint::First);
        let last = sampler.read(ReceiverPoint::Last);
        let post = sampler.read(ReceiverPoint::Post);
        sampler.finish().unwrap();
        let single_read_s = 0.035;
        assert!(single_read_s < unievent_capture::MIN_WRAP_S && 2.0 * single_read_s > unievent_capture::MIN_WRAP_S,
            "scripted individual intervals must be safe and their combined interval ambiguous");
        assert!(pre.snap.is_ok() && on.snap.is_ok() && last.snap.is_ok() && post.snap.is_ok() && !sampler.is_direct(),
            "helper setup and startup/shutdown transitions must succeed: pre={pre:?} on={on:?} last={last:?} post={post:?}");
        assert_eq!(((first.at_s - on.at_s) * 1e6).round() as u64, 35_000);
        assert!(first.snap.as_ref().is_err_and(|error| error.contains("receiver read interval cannot exclude a wrap")),
            "COMBINED_RECEIVER_SPAN_MUST_REMAIN_UNKNOWN: {first:?}");
        eprintln!("RECEIVER_SPAN_WITNESS: On=[66,101]ms First=[101,136]ms first={first:?}");
    });
}

struct Scratch(std::path::PathBuf);
impl Drop for Scratch { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
#[test]
fn today_receiver_combined_read_span_remains_unknown() {
    use std::os::unix::fs::PermissionsExt;
    let scratch = Scratch(std::env::temp_dir().join(format!("event-vision-sdk-receiver-span-{}", std::process::id())));
    std::fs::create_dir_all(&scratch.0).unwrap();
    let sudo = scratch.0.join("sudo");
    // The helper replies immediately; the worker observes exact scripted 35 ms read intervals.
    std::fs::write(&sudo, "#!/bin/sh\nwhile read -r request; do\nprintf 'CSI2_DISCARDS_OVERFLOW 0x0\\nCSI2_DISCARDS_INACTIVE 0x0\\nCSI2_DISCARDS_UNMATCHED 0x0\\nCSI2_DISCARDS_LEN_LIMIT 0x0\\n@@csi2_regs_end 0\\n'\ndone\n").unwrap();
    std::fs::set_permissions(&sudo, std::fs::Permissions::from_mode(0o755)).unwrap();
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "receiver_span_probe", "--nocapture"])
        .env("EVENT_VISION_SDK_TEST_CSI_PATH", scratch.0.join("missing_regs"))
        .env("PATH", format!("{}:{}", scratch.0.display(), std::env::var("PATH").unwrap_or_default()))
        .output().unwrap();
    eprintln!("{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    assert!(output.status.success(), "COMBINED_RECEIVER_SPAN_PROBE_MUST_PASS");
}
