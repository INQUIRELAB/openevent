//! Live report fields: whitespace-separated `key=value` pairs whose values are JSON.
//! Strings are escaped, absent or non-finite numbers are null, and sample vectors
//! are compact arrays. The same lines go to stdout and the recording sidecar.
use core::fmt::{Display, Write};
use unievent_capture::{CaptureAccounting, FrameTiming};
use unievent_session::{Health, Reason, Tail};

pub fn text(value: &str) -> String {
    let mut out = String::from("\"");
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c <= '\u{1f}' => write!(&mut out, "\\u{:04x}", c as u32).unwrap(),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub fn optional(value: Option<impl Display>) -> String {
    value.map_or_else(|| "null".into(), |n| n.to_string())
}

pub fn number(value: f64, precision: usize) -> String {
    if value.is_finite() { format!("{value:.precision$}") } else { "null".into() }
}

pub fn frames(a: &CaptureAccounting, timing: &FrameTiming, wall: f64, nbuf: u32, buffer_bytes: usize, heap: &str, dev: &str) -> String {
    format!(
        "frames={} frames_per_s={} period_us={} first_sequence={} buffers={nbuf} buffer_bytes={buffer_bytes} bytes_valid={} valid_min={} valid_max={} heap={} dev={}",
        a.frames, number(a.frames as f64 / wall, 2), optional(timing.period_us), optional(a.first_sequence),
        a.bytes_valid, optional(a.valid_min), a.valid_max, text(heap), text(dev)
    )
}

pub fn output(out: &str, payload_bytes: u64, write_error: Option<&str>) -> String {
    format!("out={} payload_bytes={payload_bytes} write_error={}", text(out), write_error.map_or_else(|| "null".into(), text))
}

pub fn gaps(timing: &FrameTiming) -> String {
    let quads = |v: &[(u64, i64, u32, u64)]| format!("[{}]", v.iter().map(|(a,b,c,d)| format!("[{a},{b},{c},{d}]")).collect::<Vec<_>>().join(","));
    let pairs = format!("[{}]", timing.sensor_only.iter().map(|(a,b)| format!("[{a},{b}]")).collect::<Vec<_>>().join(","));
    format!(
        "frame_gap_frames={} confirmed_host_gaps={} sensor_only_holes={} host_timestamp_jitter={} host_timestamp_jitter_samples={}",
        timing.frame_gap_frames, quads(&timing.gaps), pairs, timing.jitter_steps, quads(&timing.jitter)
    )
}

fn tail(value: Tail) -> (&'static str, Option<u64>) {
    match value {
        Tail::Running => ("running", None),
        Tail::Complete { last } => ("complete", Some(last)),
        Tail::Uncertain { last_committed } => ("uncertain", Some(last_committed)),
    }
}

pub fn session(health: &Health, lost: u64, uncertain_after: Option<u64>, ended: Option<&Reason>, i2c_note: &str) -> String {
    let (tail, tail_last) = tail(health.tail);
    let (stored, stored_last) = self::tail(health.stored);
    let (reason, error) = match ended {
        None => (None, None),
        Some(Reason::SourceEnded) => (Some("source_ended"), None),
        Some(Reason::SourceFailed(e)) => (Some("source_failed"), Some(e.as_str())),
        Some(Reason::Stopped) => (Some("stopped"), None),
        Some(Reason::ControlOverflow) => (Some("control_overflow"), None),
        Some(Reason::Full) => (Some("full"), None),
        Some(Reason::BranchFailed(e)) => (Some("branch_failed"), Some(e.as_str())),
        Some(Reason::CapturePanicked(e)) => (Some("capture_panicked"), Some(e.as_str())),
        Some(Reason::CaptureSilent) => (Some("capture_silent"), None),
        Some(Reason::Dropped) => (Some("dropped"), None),
    };
    format!(
        "scope=\"session\" tail={} tail_last={} stored={} stored_last={} lane_lost={lost} lane_uncertain_after={} lane_ended={} lane_error={} source_lost={} i2c={}",
        text(tail), optional(tail_last), text(stored), optional(stored_last), optional(uncertain_after),
        reason.map_or_else(|| "null".into(), text), error.map_or_else(|| "null".into(), text), health.source_lost, text(i2c_note)
    )
}
