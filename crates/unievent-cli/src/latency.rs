//! `event-vision-sdk latency`: light-to-user-code latency of the Pi's ACT LED, measured through the production capture
//! path (V4L2 DMA-BUF leases, EVT 2.1 decoder, [`unievent_capture::Capture`] with its loss ledger), so one run
//! carries both halves of the headline: every event counted (ledger) and the detection latency.
//!
//!   event-vision-sdk latency calibrate --out DIR [--window-us W] [--expect-window W] [--switches 80]
//!       blink at 125 ms; per-pixel response maps -> LED mask (mask.txt), the polarity writing "1" produces, and
//!       whether the LED is in view (cal.json)
//!   event-vision-sdk latency run --out DIR --mask FILE --write1-pol on|off [--window-us W] [--expect-window W]
//!       [--det-us 5000] [--real 400] [--no-writes --no-gate]
//!       slots 15-45 ms apart (3 x det .. 3 x det + 30 ms); every real switch is preceded by one control slot (same
//!       stamps, write skipped); summary.json (strict JSON), slots.csv, frames.csv; exit 3 when a gate rule fails
//!   event-vision-sdk latency audit-buffers BUFFERS_CSV
//!       the host-timestamp half of the frame-loss rule on a legacy buffers.csv (k,frame_start_ns,dq_ns,seq,..);
//!       exit 3 when it finds a frame-start step of 1.5 frame periods or more per sequence step
//!   common: --dev /dev/video0 --nbuf 32 --led-cpu 1|none --csi2-regs PATH|none --profile FILE   (run as root: LED, I2C,
//!       debugfs; the profile gives the capture heap). `--led-cpu none` keeps the thread's inherited affinity.
//!       Controls-only `run --no-writes` requires `--no-gate`; output directories are created after setup checks.
//!       `--receiver-helper` permits the `sudo -n` receiver fallback; otherwise an inaccessible counter is not timed.
//!
//! Detector (all of it evaluated after the capture, from per-frame and per-mask-event records):
//! - Attribution: a buffer belongs to slot s when its frame start (rp1-cfe SOF, CLOCK_MONOTONIC) lies in
//!   [t_s, t_s + det), t_s = the moment just before the LED write.
//! - Causal filter: an event counts only if its sensor timestamp is at or after the write mapped to sensor time.
//!   The map uses `offset_hi` = the smallest (dequeue time - latest event time) over the frames dequeued within
//!   250 ms of the write. Every event is generated before its buffer is dequeued, so offset_hi is at or above the
//!   true host-minus-sensor offset, and the mapped write is at or before the true write in sensor time: the filter
//!   can admit events at most (shortest event-to-dequeue delay) before the write, never reject a post-write one.
//! - Threshold (in-run background): min_ev per polarity = max(1 + the largest background count, the fitted tail
//!   with P(N >= k) < 1e-3). A slot's background count = events of its polarity in the mask with sensor times in
//!   [mapped write - (det + window), mapped write): the same run, the LED state before that slot, after start-up.
//! - Detection = the host time (CLOCK_MONOTONIC, stamped when the decoder hands the event's vector to user code)
//!   of the min_ev-th counted event. Latency = detection - LED write start.
//! - Invalid slot: its LED write failed or wrote 0 bytes, or a bad frame (error flag, bytesused mismatch, no end
//!   marker, decoder anomaly, sequence step != 1, a stretch where frame starts pull ahead of the sequence for good
//!   ([`hidden_stretches`]; a single late stamp is not one), hole in sensor time) starts in
//!   (or the gap before it lies) in [t_s - det - 2 x window, t_s + det + window), or no clock map, or t_s within 1 s
//!   of the first frame.

#[cfg(any(target_os = "linux", test))]
use std::fmt::Write as _;

#[cfg(any(target_os = "linux", test))]
pub const W: usize = 320;
#[cfg(any(target_os = "linux", test))]
pub const P_FALSE: f64 = 1e-3;
#[cfg(any(target_os = "linux", test))]
const MAP_HALF_NS: i64 = 250_000_000;
#[cfg(any(target_os = "linux", test))]
const STARTUP_NS: i64 = 1_000_000_000;

#[cfg(any(target_os = "linux", test))]
pub const BAD_ERROR: u8 = 1;
#[cfg(any(target_os = "linux", test))]
pub const BAD_LENGTH: u8 = 2;
#[cfg(any(target_os = "linux", test))]
pub const BAD_MARKER: u8 = 4;
#[cfg(any(target_os = "linux", test))]
pub const BAD_DECODE: u8 = 8;
#[cfg(any(target_os = "linux", test))]
pub const BAD_SEQUENCE: u8 = 16;
#[cfg(any(target_os = "linux", test))]
pub const BAD_HOST_GAP: u8 = 32;
#[cfg(any(target_os = "linux", test))]
pub const BAD_SENSOR_HOLE: u8 = 64;

/// One delivered frame.
#[derive(Clone, Copy, Debug, Default)]
#[cfg(any(target_os = "linux", test))]
pub struct FrameRec {
    pub fs_ns: i64,
    pub dq_ns: i64,
    pub done_ns: i64,
    pub seq: u32,
    pub n: u32,
    pub tmin: i64,
    pub tmax: i64,
    pub bad: u8,
}

/// One event inside the LED mask: sensor time (us), host time its vector reached user code, frame index, polarity.
#[derive(Clone, Copy, Debug)]
#[cfg(any(target_os = "linux", test))]
pub struct MaskEv {
    pub t: i64,
    pub host_ns: i64,
    pub frame: u32,
    pub p: u8,
}

/// One scheduled slot: a real LED switch, or a control (same stamps, write skipped).
#[derive(Clone, Debug)]
#[cfg(any(target_os = "linux", test))]
pub struct Slot {
    pub real: bool,
    /// Value written (real) or that a switch here would write (control).
    pub value: u8,
    /// Event polarity the switch produces (1 = ON).
    pub pol: u8,
    pub t_before: i64,
    pub t_after: i64,
    pub write_err: Option<String>,
}

#[derive(Clone, Debug, Default)]
#[cfg(any(target_os = "linux", test))]
pub struct SlotOut {
    pub valid: bool,
    pub why: String,
    pub offset_us: f64,
    pub write_sensor_us: f64,
    pub bg: u32,
    pub detect_ns: i64,
    pub det_frame: i64,
    pub det_fs: i64,
    pub det_t: i64,
    pub first_t: i64,
    pub counted: u32,
    pub excluded_pre: u32,
    pub detect_ns_nocausal: i64,
}

#[derive(Clone, Debug, Default)]
#[cfg(any(target_os = "linux", test))]
pub struct Thresh {
    pub windows: usize,
    pub mean: f64,
    pub var: f64,
    pub max_seen: u32,
    pub model: &'static str,
    pub k_model: u32,
    pub k_emp: u32,
    pub min_ev: u32,
}

#[derive(Clone, Debug, Default)]
#[cfg(any(target_os = "linux", test))]
pub struct PolStats {
    pub real_valid: usize,
    pub real_invalid: usize,
    pub detected: usize,
    pub missed: usize,
    pub lat_us: Vec<f64>,
    pub fs_lat_us: Vec<f64>,
    pub ctrl_valid: usize,
    pub ctrl_invalid: usize,
    pub ctrl_false: usize,
    pub counted_events: u64,
    pub excluded_pre_events: u64,
    pub nocausal_differs: usize,
}

#[derive(Clone, Debug, Default)]
#[cfg(any(target_os = "linux", test))]
pub struct Eval {
    pub slots: Vec<SlotOut>,
    /// index = polarity (0 OFF, 1 ON)
    pub thresh: [Thresh; 2],
    pub stats: [PolStats; 2],
    pub period_us: f64,
    pub bad_frames: [u64; 7],
    pub offset_drift_ppm: f64,
    pub offset_span_us: f64,
    pub led_write_failures: usize,
    /// background window length (us): det + window
    pub bg_len_us: f64,
    pub window_us: f64,
}

/// Nearest-rank on (n - 1): v[round(q (n - 1))], NaN when empty.
#[cfg(any(target_os = "linux", test))]
pub fn pct(v: &[f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[((q / 100.0) * (s.len() - 1) as f64).round() as usize]
}

/// Strict-JSON number: `null` for NaN or infinity.
pub fn jf(x: f64) -> String {
    if x.is_finite() {
        format!("{x:.1}")
    } else {
        "null".into()
    }
}

#[cfg(any(target_os = "linux", test))]
fn jf3(x: f64) -> String {
    if x.is_finite() {
        format!("{x:.3}")
    } else {
        "null".into()
    }
}

#[cfg(any(target_os = "linux", test))]
fn jstr(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o += "\\\"",
            '\\' => o += "\\\\",
            c if (c as u32) < 0x20 => {
                let _ = write!(o, "\\u{:04x}", c as u32);
            }
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// ln Gamma (Lanczos, g = 7), for the negative-binomial tail.
#[cfg(any(target_os = "linux", test))]
fn ln_gamma(x: f64) -> f64 {
    const G: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = G[0];
    let t = x + 7.5;
    for (i, g) in G.iter().enumerate().skip(1) {
        a += g / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// min_ev from background window counts: max(1 + max seen, smallest k with model P(N >= k) < `p_false`), the model
/// Poisson, or negative binomial (moments) when the variance exceeds 1.05 x the mean.
#[cfg(any(target_os = "linux", test))]
pub fn tail_threshold(n: &[u32], p_false: f64) -> Thresh {
    if n.is_empty() {
        return Thresh { model: "none", min_ev: u32::MAX, ..Default::default() };
    }
    let mean = n.iter().map(|&v| v as f64).sum::<f64>() / n.len() as f64;
    let var = n.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n.len() as f64;
    let max_seen = *n.iter().max().unwrap();
    let (model, logpmf): (&'static str, Box<dyn Fn(f64) -> f64>) = if var <= mean * 1.05 || var == 0.0 {
        let lam = mean.max(1e-12);
        ("poisson", Box::new(move |i: f64| -lam + i * lam.ln() - ln_gamma(i + 1.0)))
    } else {
        let p = mean / var;
        let r = mean * p / (1.0 - p);
        ("negative_binomial", Box::new(move |i: f64| ln_gamma(i + r) - ln_gamma(r) - ln_gamma(i + 1.0) + r * p.ln() + i * (1.0 - p).ln()))
    };
    let mut k = 0u32;
    let mut cdf = 0.0f64; // P(N < k)
    while 1.0 - cdf >= p_false && k < 1_000_000 {
        cdf += logpmf(k as f64).exp();
        k += 1;
    }
    let k_model = k.max(1);
    let k_emp = max_seen + 1;
    Thresh { windows: n.len(), mean, var, max_seen, model, k_model, k_emp, min_ev: k_model.max(k_emp) }
}

fn median_i64(v: &mut [i64]) -> i64 {
    v.sort_unstable();
    v[v.len() / 2]
}

/// Median frame-start step over steps with sequence + 1 (us), NaN with fewer than 8.
pub fn frame_period_us(fs_ns: &[i64], seq: &[u32]) -> f64 {
    let mut d: Vec<i64> = (1..fs_ns.len()).filter(|&i| seq[i].wrapping_sub(seq[i - 1]) == 1 && fs_ns[i] > fs_ns[i - 1]).map(|i| fs_ns[i] - fs_ns[i - 1]).collect();
    if d.len() < 8 {
        return f64::NAN;
    }
    median_i64(&mut d) as f64 / 1e3
}

const HALF: usize = 8;

fn med(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[s.len() / 2]
}

/// Frames hidden from the sequence number, by host frame starts alone, robust to late stamps: the residual
/// r_i = (fs_i - fs_0) / period - (seq_i - seq_0) jumps up for good where frames vanish, and only spikes where one
/// stamp is late. Index i is flagged when median(r[i..i+8]) - median(r[i-8..i]) >= 0.75; consecutive flagged
/// indices form one stretch (a, b, frames hidden = round(median(r[b..b+8]) - median(r[a-8..a]))). Indices within
/// 8 of either end cannot be judged and are not flagged.
pub fn hidden_stretches(fs_ns: &[i64], seq: &[u32], period_us: f64) -> Vec<(usize, usize, i64)> {
    let n = fs_ns.len();
    let mut out = Vec::new();
    if !period_us.is_finite() || n < 2 * HALF + 2 {
        return out;
    }
    let p_ns = period_us * 1e3;
    let r: Vec<f64> = (0..n).map(|i| (fs_ns[i] - fs_ns[0]) as f64 / p_ns - seq[i].wrapping_sub(seq[0]) as f64).collect();
    let jump = |i: usize| med(&r[i..i + HALF]) - med(&r[i - HALF..i]);
    let mut i = HALF;
    while i + HALF <= n {
        if jump(i) >= 0.75 {
            let a = i;
            while i + 1 + HALF <= n && jump(i + 1) >= 0.75 {
                i += 1;
            }
            let h = (med(&r[i..i + HALF]) - med(&r[a - HALF..a])).round() as i64;
            out.push((a, i, h));
        }
        i += 1;
    }
    out
}

/// Upper bound on the host-minus-sensor clock offset (us) near host time `t_ns`: min over frames with events,
/// dequeued within `half` of it, of (dequeue - latest event time).
#[cfg(any(target_os = "linux", test))]
fn offset_hi(frames: &[FrameRec], t_ns: i64, half: i64) -> Option<f64> {
    let a = frames.partition_point(|f| f.dq_ns < t_ns - half);
    let b = frames.partition_point(|f| f.dq_ns < t_ns + half);
    frames[a..b].iter().filter(|f| f.n > 0).map(|f| f.dq_ns as f64 / 1e3 - f.tmax as f64).fold(None, |m: Option<f64>, v| Some(m.map_or(v, |m| m.min(v))))
}

/// The whole detector (see the module docs). `frames` in delivery order, `ev` in delivery order.
#[cfg(any(target_os = "linux", test))]
pub fn evaluate(frames_in: &[FrameRec], ev: &[MaskEv], slots: &[Slot], det_ns: i64, window_us: f64) -> Eval {
    let mut e = Eval::default();
    let mut frames = frames_in.to_vec();
    let fs: Vec<i64> = frames.iter().map(|f| f.fs_ns).collect();
    let seq: Vec<u32> = frames.iter().map(|f| f.seq).collect();
    e.period_us = frame_period_us(&fs, &seq);
    for (a, b, _) in hidden_stretches(&fs, &seq, e.period_us) {
        for f in &mut frames[a..=b] {
            f.bad |= BAD_HOST_GAP;
        }
    }
    for f in &frames {
        for b in 0..7 {
            if f.bad & (1 << b) != 0 {
                e.bad_frames[b] += 1;
            }
        }
    }
    // a bad frame spoils the stretch from the previous frame start to its own (a gap lies before it)
    let bad_iv: Vec<(i64, i64)> = (0..frames.len()).filter(|&i| frames[i].bad != 0).map(|i| (if i > 0 { frames[i - 1].fs_ns } else { frames[i].fs_ns }, frames[i].fs_ns)).collect();
    // per-frame event ranges (events are in frame order)
    let ev_start = |fi: usize| ev.partition_point(|x| (x.frame as usize) < fi);
    let mut tp: [Vec<i64>; 2] = [Vec::new(), Vec::new()];
    for x in ev {
        tp[x.p as usize].push(x.t);
    }
    tp[0].sort_unstable();
    tp[1].sort_unstable();
    let w_ns = (window_us * 1e3) as i64;
    let bg_len_us = det_ns as f64 / 1e3 + window_us;
    let first_fs = frames.first().map_or(i64::MAX, |f| f.fs_ns);
    // pass 1: clock map, background, validity
    let mut outs: Vec<SlotOut> = Vec::with_capacity(slots.len());
    for s in slots {
        let mut o = SlotOut { valid: true, detect_ns: -1, det_frame: -1, det_fs: -1, det_t: -1, first_t: -1, detect_ns_nocausal: -1, ..Default::default() };
        let mut why: Vec<&str> = Vec::new();
        if s.real && s.write_err.is_some() {
            why.push("led_write_failed");
        }
        if s.t_before - first_fs < STARTUP_NS {
            why.push("start_up");
        }
        let lo = s.t_before - det_ns - 2 * w_ns;
        let hi = s.t_before + det_ns + w_ns;
        let k = bad_iv.partition_point(|iv| iv.0 < hi);
        if k > 0 && bad_iv[k - 1].1 >= lo {
            why.push("bad_frame");
        }
        match offset_hi(&frames, s.t_before, MAP_HALF_NS) {
            Some(off) => {
                o.offset_us = off;
                o.write_sensor_us = s.t_before as f64 / 1e3 - off;
                let v = &tp[s.pol as usize];
                let a = v.partition_point(|&t| (t as f64) < o.write_sensor_us - bg_len_us);
                let b = v.partition_point(|&t| (t as f64) < o.write_sensor_us);
                o.bg = (b - a) as u32;
            }
            None => why.push("no_clock_map"),
        }
        o.valid = why.is_empty();
        o.why = why.join("+");
        outs.push(o);
    }
    for pol in 0..2 {
        let n: Vec<u32> = slots.iter().zip(&outs).filter(|(s, o)| s.pol as usize == pol && o.valid).map(|(_, o)| o.bg).collect();
        e.thresh[pol] = tail_threshold(&n, P_FALSE);
    }
    // pass 2: detection
    for (s, o) in slots.iter().zip(outs.iter_mut()) {
        if o.why.contains("no_clock_map") {
            continue;
        }
        let need = e.thresh[s.pol as usize].min_ev;
        let mut fi = fs.partition_point(|&x| x < s.t_before);
        let (mut c, mut cn) = (0u32, 0u32);
        while fi < frames.len() && frames[fi].fs_ns < s.t_before + det_ns {
            for x in &ev[ev_start(fi)..ev_start(fi + 1)] {
                if x.p != s.pol {
                    continue;
                }
                cn += 1;
                if cn == need && o.detect_ns_nocausal < 0 {
                    o.detect_ns_nocausal = x.host_ns;
                }
                if (x.t as f64) < o.write_sensor_us {
                    o.excluded_pre += 1;
                    continue;
                }
                c += 1;
                if c == 1 {
                    o.first_t = x.t;
                }
                if c == need && o.detect_ns < 0 {
                    (o.detect_ns, o.det_frame, o.det_fs, o.det_t) = (x.host_ns, fi as i64, frames[fi].fs_ns, x.t);
                }
            }
            fi += 1;
        }
        o.counted = c;
    }
    // summaries
    for (s, o) in slots.iter().zip(&outs) {
        let st = &mut e.stats[s.pol as usize];
        if s.real && s.write_err.is_some() {
            e.led_write_failures += 1;
        }
        match (s.real, o.valid) {
            (true, true) => {
                st.real_valid += 1;
                st.counted_events += o.counted as u64;
                st.excluded_pre_events += o.excluded_pre as u64;
                if o.detect_ns >= 0 {
                    st.detected += 1;
                    st.lat_us.push((o.detect_ns - s.t_before) as f64 / 1e3);
                    st.fs_lat_us.push((o.det_fs - s.t_before) as f64 / 1e3);
                } else {
                    st.missed += 1;
                }
                if o.detect_ns != o.detect_ns_nocausal {
                    st.nocausal_differs += 1;
                }
            }
            (true, false) => st.real_invalid += 1,
            (false, true) => {
                st.ctrl_valid += 1;
                if o.detect_ns >= 0 {
                    st.ctrl_false += 1;
                }
            }
            (false, false) => st.ctrl_invalid += 1,
        }
    }
    // clock map stability: 1 s blocks of min(dequeue - latest event), slope by least squares
    let mut blocks: Vec<(f64, f64)> = Vec::new();
    let mut i = 0;
    while i < frames.len() {
        let t0 = frames[i].dq_ns;
        let mut m = f64::INFINITY;
        while i < frames.len() && frames[i].dq_ns < t0 + 1_000_000_000 {
            if frames[i].n > 0 {
                m = m.min(frames[i].dq_ns as f64 / 1e3 - frames[i].tmax as f64);
            }
            i += 1;
        }
        if m.is_finite() {
            blocks.push((t0 as f64 / 1e9, m));
        }
    }
    if blocks.len() >= 3 {
        let n = blocks.len() as f64;
        let (mx, my) = (blocks.iter().map(|b| b.0).sum::<f64>() / n, blocks.iter().map(|b| b.1).sum::<f64>() / n);
        let sxy: f64 = blocks.iter().map(|b| (b.0 - mx) * (b.1 - my)).sum();
        let sxx: f64 = blocks.iter().map(|b| (b.0 - mx).powi(2)).sum();
        e.offset_drift_ppm = sxy / sxx; // us per s = ppm
        let (lo, hi) = blocks.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), b| (l.min(b.1), h.max(b.1)));
        e.offset_span_us = hi - lo;
    } else {
        e.offset_drift_ppm = f64::NAN;
        e.offset_span_us = f64::NAN;
    }
    e.slots = outs;
    e.bg_len_us = bg_len_us;
    e.window_us = window_us;
    e
}

/// One pre-stated rule.
#[cfg(any(target_os = "linux", test))]
pub struct Rule {
    pub name: String,
    pub value: String,
    pub limit: String,
    pub pass: bool,
}

/// The pre-stated gate (report of the joint-headline run): per polarity, `need` valid real switches, 0 misses,
/// median < 1.0 ms and p99 < 1.5 ms, `need` valid controls with at most 1% false detections; for the run, no LED
/// write failure and a clean loss ledger.
#[cfg(any(target_os = "linux", test))]
pub fn gate(e: &Eval, ledger_clean: bool, need: usize) -> Vec<Rule> {
    let mut r = Vec::new();
    let mut add = |name: String, value: String, limit: &str, pass: bool| r.push(Rule { name, value, limit: limit.into(), pass });
    for (pol, name) in [(1usize, "on"), (0, "off")] {
        let s = &e.stats[pol];
        add(format!("{name}_valid_switches"), s.real_valid.to_string(), &format!(">= {need}"), s.real_valid >= need);
        add(format!("{name}_missed"), s.missed.to_string(), "== 0", s.missed == 0);
        let (p50, p99) = (pct(&s.lat_us, 50.0), pct(&s.lat_us, 99.0));
        add(format!("{name}_median_us"), jf(p50), "< 1000", p50 < 1000.0);
        add(format!("{name}_p99_us"), jf(p99), "< 1500", p99 < 1500.0);
        add(format!("{name}_valid_controls"), s.ctrl_valid.to_string(), &format!(">= {need}"), s.ctrl_valid >= need);
        let rate = if s.ctrl_valid > 0 { s.ctrl_false as f64 / s.ctrl_valid as f64 } else { f64::NAN };
        add(format!("{name}_control_false_rate"), format!("{}/{}", s.ctrl_false, s.ctrl_valid), "<= 1%", rate <= 0.01);
    }
    add("led_write_failures".into(), e.led_write_failures.to_string(), "== 0", e.led_write_failures == 0);
    add("ledger_clean".into(), ledger_clean.to_string(), "== true", ledger_clean);
    r
}

#[cfg(any(target_os = "linux", test))]
pub fn rules_json(rules: &[Rule]) -> String {
    let v: Vec<String> = rules.iter().map(|r| format!("{{\"rule\":{},\"value\":{},\"limit\":{},\"pass\":{}}}", jstr(&r.name), jstr(&r.value), jstr(&r.limit), r.pass)).collect();
    format!("[{}]", v.join(","))
}

#[cfg(any(target_os = "linux", test))]
pub fn eval_json(e: &Eval) -> String {
    let mut j = String::from("{");
    for (pol, name) in [(1usize, "on"), (0, "off")] {
        let s = &e.stats[pol];
        let t = &e.thresh[pol];
        let _ = write!(
            j,
            "\"{name}\":{{\"real_valid\":{},\"real_invalid\":{},\"detected\":{},\"missed\":{},\"latency_us\":{{\"p50\":{},\"p90\":{},\"p99\":{},\"max\":{},\"min\":{}}},\"frame_start_from_write_us\":{{\"p50\":{},\"p99\":{}}},\"controls_valid\":{},\"controls_invalid\":{},\"control_false\":{},\"causal\":{{\"counted_events\":{},\"pre_write_events_excluded\":{},\"detections_changed_by_filter\":{},\"background_per_ms\":{},\"background_events_in_window_plus_1ms\":{}}},\"threshold\":{{\"windows\":{},\"mean\":{},\"var\":{},\"max_seen\":{},\"model\":\"{}\",\"k_model\":{},\"k_empirical\":{},\"min_ev\":{}}}}},",
            s.real_valid,
            s.real_invalid,
            s.detected,
            s.missed,
            jf(pct(&s.lat_us, 50.0)),
            jf(pct(&s.lat_us, 90.0)),
            jf(pct(&s.lat_us, 99.0)),
            jf(pct(&s.lat_us, 100.0)),
            jf(pct(&s.lat_us, 0.0)),
            jf(pct(&s.fs_lat_us, 50.0)),
            jf(pct(&s.fs_lat_us, 99.0)),
            s.ctrl_valid,
            s.ctrl_invalid,
            s.ctrl_false,
            s.counted_events,
            s.excluded_pre_events,
            s.nocausal_differs,
            jf3(t.mean / e.bg_len_us * 1e3),
            jf3(t.mean / e.bg_len_us * (e.window_us + 1000.0)),
            t.windows,
            jf(t.mean),
            jf(t.var),
            t.max_seen,
            t.model,
            t.k_model,
            t.k_emp,
            t.min_ev
        );
    }
    let names = ["error", "length", "no_marker", "decode", "sequence", "host_gap", "sensor_hole"];
    let bf: Vec<String> = names.iter().zip(e.bad_frames).map(|(n, c)| format!("\"{n}\":{c}")).collect();
    let _ = write!(
        j,
        "\"period_us\":{},\"bad_frames\":{{{}}},\"led_write_failures\":{},\"clock_map\":{{\"offset_drift_ppm\":{},\"offset_span_us\":{},\"half_window_ms\":{}}}}}",
        jf(e.period_us),
        bf.join(","),
        e.led_write_failures,
        jf(e.offset_drift_ppm),
        jf(e.offset_span_us),
        MAP_HALF_NS / 1_000_000
    );
    j
}

/// Calibration maps: per pixel, events per [switch type: 0 = write "1", 1 = write "0"][polarity: 0 ON, 1 OFF]
/// [bin: 0 = frame start 0-3 ms after the write, 1 = 60-120 ms].
#[cfg(any(target_os = "linux", test))]
pub struct CalMaps {
    pub m: Vec<u32>,
    pub switches: [u32; 2],
}

#[cfg(any(target_os = "linux", test))]
impl CalMaps {
    pub fn new() -> Self {
        Self { m: vec![0; 8 * W * W], switches: [0; 2] }
    }
    #[inline(always)]
    pub fn idx(sw: usize, pol: usize, bin: usize) -> usize {
        ((sw * 2 + pol) * 2 + bin) * W * W
    }
}

#[cfg(any(target_os = "linux", test))]
impl Default for CalMaps {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(any(target_os = "linux", test))]
pub struct CalOut {
    /// polarity writing "1" produces (1 = ON)
    pub write1_pol: u8,
    pub fast_excess: [f64; 2],
    pub mask: Vec<bool>,
    pub mask_px: usize,
    pub bbox: [usize; 4],
    pub resp_per_switch: [f64; 2],
    pub idle_per_ms: [f64; 2],
    pub led_in_view: bool,
}

/// Largest 4-connected blob (scored by pixels of `m`) after a 1-pixel dilation that bridges single-pixel gaps.
#[cfg(any(target_os = "linux", test))]
pub fn largest_blob(m: &[bool]) -> Vec<bool> {
    let mut dil = m.to_vec();
    for y in 0..W {
        for x in 0..W {
            if m[y * W + x] {
                if y > 0 {
                    dil[(y - 1) * W + x] = true;
                }
                if y + 1 < W {
                    dil[(y + 1) * W + x] = true;
                }
                if x > 0 {
                    dil[y * W + x - 1] = true;
                }
                if x + 1 < W {
                    dil[y * W + x + 1] = true;
                }
            }
        }
    }
    let mut lab = vec![0u32; W * W];
    let (mut best, mut best_n, mut cur) = (0u32, 0usize, 0u32);
    let mut q = std::collections::VecDeque::new();
    for p0 in 0..W * W {
        if !dil[p0] || lab[p0] != 0 {
            continue;
        }
        cur += 1;
        lab[p0] = cur;
        q.push_back(p0);
        let mut n = 0;
        while let Some(p) = q.pop_front() {
            n += m[p] as usize;
            let (y, x) = (p / W, p % W);
            let mut nb = [usize::MAX; 4];
            if y > 0 {
                nb[0] = p - W;
            }
            if y + 1 < W {
                nb[1] = p + W;
            }
            if x > 0 {
                nb[2] = p - 1;
            }
            if x + 1 < W {
                nb[3] = p + 1;
            }
            for &qp in &nb {
                if qp != usize::MAX && dil[qp] && lab[qp] == 0 {
                    lab[qp] = cur;
                    q.push_back(qp);
                }
            }
        }
        if n > best_n {
            (best, best_n) = (cur, n);
        }
    }
    (0..W * W).map(|p| m[p] && best != 0 && lab[p] == best).collect()
}

/// The mask rule, plus the in-view rule: mask >= 20 pixels and an in-mask response of
/// at least 100 events per switch in the first 3 ms, in both polarities.
#[cfg(any(target_os = "linux", test))]
pub fn cal_mask(c: &CalMaps) -> CalOut {
    let n = [c.switches[0].max(1) as f64, c.switches[1].max(1) as f64];
    let sum = |sw, pol, bin| c.m[CalMaps::idx(sw, pol, bin)..CalMaps::idx(sw, pol, bin) + W * W].iter().map(|&v| v as f64).sum::<f64>();
    // response to write "1" (sw 0) in each polarity, minus that polarity's idle rate over 3 ms (idle from sw 1)
    let ex_on = sum(0, 0, 0) - 3.0 * sum(1, 0, 1) / 60.0 * (n[0] / n[1]);
    let ex_off = sum(0, 1, 0) - 3.0 * sum(1, 1, 1) / 60.0 * (n[0] / n[1]);
    let write1_pol = if ex_on > ex_off { 1u8 } else { 0u8 };
    // switch type producing ON events (pol index 0) and OFF events (pol index 1)
    let sw_on = if write1_pol == 1 { 0 } else { 1 };
    let sw_off = 1 - sw_on;
    let mut m = vec![false; W * W];
    let px = |sw: usize, pol: usize, bin: usize, p: usize| c.m[CalMaps::idx(sw, pol, bin) + p] as f64;
    for (p, mp) in m.iter_mut().enumerate() {
        let resp_on = px(sw_on, 0, 0, p) / n[sw_on];
        let resp_off = px(sw_off, 1, 0, p) / n[sw_off];
        let bg_on = px(sw_off, 0, 1, p) / n[sw_off] / 60.0;
        let bg_off = px(sw_on, 1, 1, p) / n[sw_on] / 60.0;
        *mp = resp_on - 3.0 * bg_on >= 0.5 && resp_off - 3.0 * bg_off >= 0.5;
    }
    let mask = largest_blob(&m);
    let mut bbox = [W, W, 0, 0];
    let (mut r_on, mut r_off, mut i_on, mut i_off, mut mask_px) = (0.0, 0.0, 0.0, 0.0, 0usize);
    for p in (0..W * W).filter(|&p| mask[p]) {
        mask_px += 1;
        let (y, x) = (p / W, p % W);
        bbox = [bbox[0].min(x), bbox[1].min(y), bbox[2].max(x), bbox[3].max(y)];
        r_on += px(sw_on, 0, 0, p) / n[sw_on];
        r_off += px(sw_off, 1, 0, p) / n[sw_off];
        i_on += px(sw_off, 0, 1, p) / n[sw_off] / 60.0;
        i_off += px(sw_on, 1, 1, p) / n[sw_on] / 60.0;
    }
    let led_in_view = mask_px >= 20 && r_on >= 100.0 && r_off >= 100.0;
    CalOut { write1_pol, fast_excess: [ex_off, ex_on], mask, mask_px, bbox, resp_per_switch: [r_off, r_on], idle_per_ms: [i_off, i_on], led_in_view }
}

/// Slot plan: `real` real switches, each preceded by one control; gaps uniform in [3 det, 3 det + 30 ms].
#[cfg(any(target_os = "linux", test))]
pub fn plan(real: usize, det_us: u64, seed: u64, no_writes: bool) -> Vec<(bool, u64)> {
    let mut rng = seed | 1;
    let mut out = Vec::with_capacity(2 * real);
    for _ in 0..real {
        for is_real in [false, true] {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            out.push((is_real && !no_writes, 3 * det_us + rng % 30_000));
        }
    }
    out
}

/// Legacy buffers.csv (k,frame_start_ns,dq_ns,seq,...): host-timestamp frame-loss audit as JSON; true if any
/// step hides a frame.
pub fn audit_buffers(text: &str) -> Result<(String, bool), String> {
    let (mut k, mut fs, mut seq) = (Vec::new(), Vec::new(), Vec::new());
    for (i, line) in text.lines().enumerate().skip(1) {
        let v: Vec<&str> = line.split(',').collect();
        if v.len() < 4 {
            return Err(format!("line {}: expected k,frame_start_ns,dq_ns,seq", i + 1));
        }
        let p = |s: &str| s.trim().parse::<i64>().map_err(|e| format!("line {}: {e}", i + 1));
        let trial = p(v[0])?;
        let stamp = p(v[1])?;
        if trial < 0 || k.last().is_some_and(|last| trial < *last) {
            return Err(format!("line {}: trial k must be nonnegative and nondecreasing", i + 1));
        }
        if stamp < 0 || fs.first().is_some_and(|first| stamp.checked_sub(*first).is_none()) {
            return Err(format!("line {}: frame timestamp outside the supported range", i + 1));
        }
        k.push(trial);
        fs.push(stamp);
        seq.push(u32::try_from(p(v[3])?).map_err(|_| format!("line {}: sequence outside u32", i + 1))?);
    }
    if fs.len() < 8 {
        return Err("at least 8 buffers are required".into());
    }
    let period = frame_period_us(&fs, &seq);
    if !period.is_finite() || period <= 0.0 {
        return Err("at least 8 positive consecutive sequence steps are required to estimate the frame period".into());
    }
    // late stamps: single steps of 1.5 periods or more per sequence step (not loss by themselves)
    let late = (1..fs.len()).filter(|&i| (fs[i] - fs[i - 1]) as f64 / 1e3 >= 1.5 * period * seq[i].wrapping_sub(seq[i - 1]).max(1) as f64).count();
    let st = hidden_stretches(&fs, &seq, period);
    let hidden: i64 = st.iter().map(|g| g.2.max(0)).sum();
    // Bound expansion by the amount of observed evidence, even for corrupt trial labels.
    let mut total = 0u64;
    for g in &st {
        let width = (k[g.1] as u64).checked_sub(k[g.0] as u64).and_then(|n| n.checked_add(1))
            .ok_or("invalid trial range")?;
        total = total.checked_add(width).ok_or("trial ranges overflow")?;
        if total > fs.len() as u64 {
            return Err("trial ranges exceed the number of observed buffers".into());
        }
    }
    let mut trials: Vec<i64> = st.iter().flat_map(|g| k[g.0]..=k[g.1]).collect();
    trials.dedup();
    let list: Vec<String> = st.iter().take(40).map(|g| format!("[{},{},{},{},{},{}]", g.0, g.1, k[g.0], k[g.1], (fs[g.1] - fs[g.0 - 1]) / 1000, g.2)).collect();
    let j = format!(
        "{{\"buffers\":{},\"period_us\":{},\"long_single_steps\":{late},\"stretches\":{},\"frames_hidden\":{hidden},\"trials_invalidated\":{:?},\"stretch_list\":[{}],\"stretch_columns\":\"first index, last index, trial k first, trial k last, frame-start span us, frames hidden\",\"verdict\":\"{}\"}}",
        fs.len(),
        jf(period),
        st.len(),
        trials,
        list.join(","),
        if hidden > 0 { "FAIL: frames lost with no sequence gap; these trials are invalid and the run fails the ledger rule" } else { "clean" }
    );
    Ok((j, hidden > 0))
}

pub fn run(args: &[String]) -> super::R {
    match args.get(1).map(String::as_str) {
        Some("audit-buffers") if args.len() == 3 => {
            let path = &args[2];
            let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
            let (j, flagged) = audit_buffers(&text).map_err(|e| format!("{path}: {e}"))?;
            println!("{j}");
            if flagged {
                return crate::reported_status(3);
            }
            Ok(())
        }
        Some("calibrate") | Some("run") => live_run(args),
        _ => Err("usage: event-vision-sdk latency calibrate --out DIR [opts] | run --out DIR --mask FILE --write1-pol on|off [opts] | audit-buffers BUFFERS_CSV".into()),
    }
}

/// Open, write and flush one artifact with its full path on every I/O failure.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn output_file(path: &str, write: impl FnOnce(&mut std::io::BufWriter<std::fs::File>) -> std::io::Result<()>) -> Result<(), String> {
    let result = (|| {
        let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
        write(&mut file)?;
        std::io::Write::flush(&mut file)
    })();
    result.map_err(|e| format!("{path}: {e}"))
}

// Exercise receiver setup without requiring a camera or LED in integration tests.
#[cfg(all(test, target_os = "linux"))]
pub(crate) fn probe_receiver(args: &[String]) -> Result<(bool, Result<unievent_capture::csi2::Snapshot, String>), String> {
    linux::probe_receiver(args)
}

#[cfg(not(target_os = "linux"))]
fn live_run(_args: &[String]) -> super::R {
    Err("live latency needs Linux (V4L2)".into())
}

#[cfg(target_os = "linux")]
fn live_run(args: &[String]) -> super::R {
    linux::run(args)
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use std::cell::Cell;
    use std::io::{self, Write};
    use std::os::unix::fs::FileExt;
    use std::path::PathBuf;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};
    use unievent_backend_genx320::heap_path;
    use unievent_backend_genx320::v4l2::{genx320_stream_without_clearing, DmabufStream, I2c, I2C_BUS};
    use unievent_capture::{add_csi2, build_ledger, csi2, Capture, Csi2Read, Csi2Reads, Frame, FrameSource};
    use unievent_core::{Sink, Timestamp};
    use unievent_evt::Decoder;

    const LED: &str = "/sys/class/leds/ACT/brightness";
    const REG_WINDOW: u16 = 0x704C;
    const WINDOW_MASK: u32 = 0x0000_FFF0;

    pub fn mono_ns() -> i64 {
        // SAFETY: plain struct filled by the kernel.
        let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
        ts.tv_sec * 1_000_000_000 + ts.tv_nsec
    }

    fn sched_desc() -> String {
        // SAFETY: plain queries of this thread's scheduling.
        unsafe {
            let pol = libc::sched_getscheduler(0);
            let mut p = libc::sched_param { sched_priority: 0 };
            libc::sched_getparam(0, &mut p);
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set);
            let cpus: Vec<String> = (0..libc::CPU_SETSIZE as usize).filter(|&c| libc::CPU_ISSET(c, &set)).map(|c| c.to_string()).collect();
            let name = match pol {
                libc::SCHED_FIFO => "FIFO",
                libc::SCHED_RR => "RR",
                libc::SCHED_OTHER => "OTHER",
                _ => "other",
            };
            format!("{{\"policy\":\"{name}\",\"priority\":{},\"cpus\":[{}]}}", p.sched_priority, cpus.join(","))
        }
    }

    fn pin_other(cpu: usize) -> Result<String, String> {
        // SAFETY: affinity and policy of the calling thread.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_SET(cpu, &mut set);
            if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
                return Err(format!("sched_setaffinity cpu {cpu}: {}", io::Error::last_os_error()));
            }
            let p = libc::sched_param { sched_priority: 0 };
            if libc::sched_setscheduler(0, libc::SCHED_OTHER, &p) != 0 {
                return Err(format!("sched_setscheduler OTHER: {}", io::Error::last_os_error()));
            }
        }
        Ok(sched_desc())
    }

    /// Stamps the dequeue time and publishes the frame start for the sink (calibration bins by it).
    struct Tap {
        inner: DmabufStream,
        dq_ns: i64,
        cur: Rc<Cell<(u64, i64)>>,
        count: u64,
    }

    impl FrameSource for Tap {
        fn next_frame(&mut self) -> io::Result<Option<Frame<'_>>> {
            let r = self.inner.next_frame();
            self.dq_ns = mono_ns();
            if let Ok(Some(f)) = &r {
                self.cur.set((self.count, f.meta.timestamp_us * 1000));
                self.count += 1;
            }
            r
        }

        fn guarantees(&self) -> unievent_capture::SourceGuarantees {
            self.inner.guarantees()
        }
    }

    /// Per-frame time range and count, plus mask events (run) or calibration maps (calibrate).
    struct LSink {
        cur: Rc<Cell<(u64, i64)>>,
        n: u32,
        tmin: i64,
        tmax: i64,
        mask: Vec<bool>,
        bbox: [u16; 4],
        ev: Vec<MaskEv>,
        cal: Option<CalMaps>,
        /// calibration: switch write times (shared with the LED thread), and the bin of the current frame
        tb: Arc<Vec<AtomicI64>>,
        cal_frame: u64,
        cal_sel: Option<(usize, usize)>,
    }

    impl LSink {
        fn begin(&mut self) {
            self.n = 0;
            self.tmin = i64::MAX;
            self.tmax = i64::MIN;
        }
        fn cal_select(&mut self) {
            let (idx, fs) = self.cur.get();
            if self.cal_frame == idx + 1 {
                return;
            }
            self.cal_frame = idx + 1;
            // latest switch whose write began at or before this frame started
            let mut k = 0usize;
            while k + 1 < self.tb.len() {
                let t = self.tb[k + 1].load(Ordering::Acquire);
                if t == 0 || t > fs {
                    break;
                }
                k += 1;
            }
            self.cal_sel = if k == 0 {
                None
            } else {
                let dt = (fs - self.tb[k].load(Ordering::Acquire)) as f64 * 1e-6;
                let sw = if k % 2 == 1 { 0 } else { 1 };
                if dt < 3.0 {
                    Some((sw, 0))
                } else if (60.0..120.0).contains(&dt) {
                    Some((sw, 1))
                } else {
                    None
                }
            };
        }
    }

    impl Sink for LSink {
        #[inline(always)]
        fn cd_vector(&mut self, x0: u16, y: u16, p: u8, t: Timestamp, mask: u32) {
            self.n += mask.count_ones();
            self.tmin = self.tmin.min(t);
            self.tmax = self.tmax.max(t);
            if self.cal.is_some() {
                self.cal_select();
                if let (Some((sw, bin)), Some(c)) = (self.cal_sel, self.cal.as_mut()) {
                    let base = CalMaps::idx(sw, if p == 1 { 0 } else { 1 }, bin) + y as usize * W;
                    let mut m = mask;
                    while m != 0 {
                        let x = x0 as usize + m.trailing_zeros() as usize;
                        m &= m - 1;
                        if x < W {
                            c.m[base + x] += 1;
                        }
                    }
                }
                return;
            }
            let [bx0, by0, bx1, by1] = self.bbox;
            if y < by0 || y > by1 || x0 > bx1 || x0 + 31 < bx0 {
                return;
            }
            let mut stamp = 0i64;
            let frame = self.cur.get().0 as u32;
            let mut m = mask;
            while m != 0 {
                let x = x0 as usize + m.trailing_zeros() as usize;
                m &= m - 1;
                if x < W && self.mask[y as usize * W + x] {
                    if stamp == 0 {
                        stamp = mono_ns();
                    }
                    self.ev.push(MaskEv { t, host_ns: stamp, frame, p });
                }
            }
        }
        fn trigger(&mut self, _: i64, _: u8, _: bool) {}
        fn others(&mut self, _: i64, _: u16, _: u32) {}
        fn clock_epoch(&mut self, _: unievent_core::ClockEpoch, _: i64) {}
        fn flush(&mut self) {}
    }

    struct Opts {
        calibrate: bool,
        out: String,
        dev: String,
        nbuf: u32,
        window_us: u32,
        expect_window: u32,
        det_us: u64,
        real: usize,
        switches: usize,
        mask: Option<String>,
        write1_pol: Option<u8>,
        led_cpu: Option<usize>,
        no_writes: bool,
        gate: bool,
        regs: Option<PathBuf>,
        receiver_helper: bool,
        settle_ms: u64,
        profile: Option<String>,
    }

    fn parse(args: &[String]) -> Result<Opts, String> {
        let mut o = Opts {
            calibrate: args[1] == "calibrate",
            out: String::new(),
            dev: "/dev/video0".into(),
            nbuf: 32,
            window_us: 0,
            expect_window: 0,
            det_us: 5000,
            real: 400,
            switches: 80,
            mask: None,
            write1_pol: None,
            led_cpu: Some(1),
            no_writes: false,
            gate: true,
            regs: Some(csi2::find_regs()),
            receiver_helper: false,
            settle_ms: 1500,
            profile: None,
        };
        let mut i = 2;
        while i < args.len() {
            let v = args.get(i + 1).filter(|s| !s.is_empty() && !s.starts_with("--")).cloned();
            let num = |v: &Option<String>| -> Result<u64, String> { v.as_ref().and_then(|s| s.parse().ok()).ok_or(format!("{} needs a number", args[i])) };
            let num32 = |v: &Option<String>| -> Result<u32, String> { u32::try_from(num(v)?).map_err(|_| format!("{} needs a number in 0..={}", args[i], u32::MAX)) };
            let num_usize = |v: &Option<String>| -> Result<usize, String> { usize::try_from(num(v)?).map_err(|_| format!("{} needs a number in 0..={}", args[i], usize::MAX)) };
            let mut step = 2;
            match args[i].as_str() {
                "--out" => o.out = v.ok_or("--out needs a path")?,
                "--dev" => o.dev = v.ok_or("--dev needs a path")?,
                "--nbuf" => o.nbuf = num32(&v)?,
                "--window-us" => o.window_us = num32(&v)?,
                "--expect-window" => o.expect_window = num32(&v)?,
                "--det-us" => o.det_us = num(&v)?,
                "--real" => o.real = num_usize(&v)?,
                "--switches" => o.switches = num_usize(&v)?,
                "--settle-ms" => o.settle_ms = num(&v)?,
                "--mask" => o.mask = Some(v.ok_or("--mask needs a file")?),
                "--profile" => o.profile = Some(v.ok_or("--profile needs a file")?),
                "--write1-pol" => {
                    o.write1_pol = Some(match v.as_deref() {
                        Some("on") => 1,
                        Some("off") => 0,
                        _ => return Err("--write1-pol on|off".into()),
                    })
                }
                "--led-cpu" => o.led_cpu = if v.as_deref() == Some("none") { None } else { Some(num_usize(&v)?) },
                "--csi2-regs" => o.regs = Some(v.ok_or("--csi2-regs needs a path or none")?).filter(|s| s != "none").map(PathBuf::from),
                "--receiver-helper" => {
                    o.receiver_helper = true;
                    step = 1
                }
                "--no-writes" => {
                    o.no_writes = true;
                    step = 1
                }
                "--no-gate" => {
                    o.gate = false;
                    step = 1
                }
                x => return Err(format!("unknown option {x}")),
            }
            i += step;
        }
        if o.led_cpu.is_some_and(|cpu| cpu >= libc::CPU_SETSIZE as usize) {
            return Err(format!("--led-cpu needs none or a number below {}", libc::CPU_SETSIZE));
        }
        if !o.calibrate && o.no_writes && o.gate {
            return Err("--no-writes requires --no-gate".into());
        }
        if o.out.is_empty() {
            return Err("--out DIR is required".into());
        }
        if o.window_us != 0 && (o.window_us % 16 != 0 || o.window_us < 64 || o.window_us > 0xFFF0) {
            return Err("--window-us needs a multiple of 16 in 64..65520".into());
        }
        if !o.calibrate && (o.mask.is_none() || o.write1_pol.is_none()) {
            return Err("run needs --mask FILE and --write1-pol on|off (from calibrate)".into());
        }
        Ok(o)
    }

    fn receiver(o: &Opts) -> Option<crate::live::ReceiverReader> {
        o.regs.as_deref().map(|path| crate::live::ReceiverReader::open(path, o.receiver_helper))
    }

    #[cfg(test)]
    pub(super) fn probe_receiver(args: &[String]) -> Result<(bool, Result<csi2::Snapshot, String>), String> {
        let o = parse(args)?;
        let mut reader = receiver(&o).ok_or("receiver registers disabled")?;
        Ok((reader.is_direct(), reader.read()))
    }

    fn load_mask(path: &str) -> Result<(Vec<bool>, [u16; 4]), String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let mut m = vec![false; W * W];
        let mut bb = [u16::MAX, u16::MAX, 0, 0];
        for (i, line) in s.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let p: Vec<usize> = line.split(',').filter_map(|v| v.trim().parse().ok()).collect();
            if p.len() != 2 || p[0] >= W || p[1] >= W {
                return Err(format!("{path}:{}: expected x,y in 0..319", i + 1));
            }
            m[p[1] * W + p[0]] = true;
            bb = [bb[0].min(p[0] as u16), bb[1].min(p[1] as u16), bb[2].max(p[0] as u16), bb[3].max(p[1] as u16)];
        }
        if bb[0] == u16::MAX {
            return Err(format!("{path}: empty mask"));
        }
        Ok((m, bb))
    }

    pub fn run(args: &[String]) -> crate::R {
        let o = parse(args).map_err(crate::usage_error)?;
        let led = std::fs::OpenOptions::new().write(true).open(LED).map_err(|e| format!("{LED}: {e} (trigger none, writable)"))?;
        let w0 = led.write_at(b"0", 0).map_err(|e| format!("{LED}: {e}"))?;
        if w0 != 1 {
            return Err(format!("{LED}: initial write wrote {w0} bytes").into());
        }
        let (mask, bbox) = if o.calibrate { (Vec::new(), [0; 4]) } else { load_mask(o.mask.as_deref().unwrap())? };
        let reader_sched = sched_desc();
        let i2c = I2c::open(I2C_BUS).map_err(|e| format!("{I2C_BUS}: {e}"))?;
        let seed = (mono_ns() as u64) ^ 0x9E37_79B9_7F4A_7C15;
        let plan: Vec<(bool, u64)> = if o.calibrate { (0..o.switches).map(|_| (true, 125_000)).collect() } else { super::plan(o.real, o.det_us, seed, o.no_writes) };
        let nslots = plan.len();

        let mut csi = receiver(&o);
        let read_regs = |c: &mut Option<crate::live::ReceiverReader>| -> Result<csi2::Snapshot, String> { c.as_mut().map_or_else(|| Err("disabled (--csi2-regs none)".into()), |r| r.read()) };
        let origin = Instant::now();
        let timed = csi.as_ref().is_some_and(|r| r.is_direct());
        let pre = Csi2Read { at_s: origin.elapsed().as_secs_f64(), snap: read_regs(&mut csi) };
        let heap = heap_path(&crate::live::profile_heap(o.profile.as_deref())?);
        let stream = genx320_stream_without_clearing(&o.dev, o.nbuf, &heap).map_err(|e| format!("dmabuf stream on {} ({heap}): {e}", o.dev))?;
        eprintln!("stream: uncleared (host stale-tail clearing disabled)");
        let mut req_at: Vec<f64> = Vec::new();
        if let Some(r) = csi.as_mut() {
            r.request();
        }
        req_at.push(origin.elapsed().as_secs_f64());
        // window: the driver configures the sensor inside STREAMON; read until it answers, then write if asked
        let mut orig = None;
        for _ in 0..200 {
            if let Ok(v) = i2c.read(REG_WINDOW) {
                orig = Some(v);
                break;
            }
            std::thread::sleep(Duration::from_micros(500));
        }
        let orig = orig.ok_or("sensor silent on I2C after STREAMON")?;
        let mut reglog = vec![format!("read 0x704C 0x{orig:08X}")];
        let mut active = orig;
        if o.window_us != 0 {
            let new = (orig & !WINDOW_MASK) | o.window_us;
            i2c.write(REG_WINDOW, new).map_err(|e| format!("{I2C_BUS}: write 0x704C: {e}"))?;
            let rb = i2c.read(REG_WINDOW).map_err(|e| format!("{I2C_BUS}: read 0x704C: {e}"))?;
            reglog.push(format!("write 0x704C 0x{new:08X} readback 0x{rb:08X}"));
            if rb != new {
                return Err(format!("0x704C readback 0x{rb:08X} != 0x{new:08X}").into());
            }
            active = rb;
        }
        let window_rb = active & WINDOW_MASK;
        if o.expect_window != 0 && window_rb != o.expect_window {
            return Err(format!("0x704C window {window_rb} us, expected {} us", o.expect_window).into());
        }

        // Setup must succeed before creating the requested output directory.
        std::fs::create_dir_all(&o.out).map_err(|e| format!("{}: {e}", o.out))?;

        // LED thread: CPU led_cpu, SCHED_OTHER; t_before stored before each write
        let tb: Arc<Vec<AtomicI64>> = Arc::new((0..=nslots + 1).map(|_| AtomicI64::new(0)).collect());
        let stop = Arc::new(AtomicBool::new(false));
        let (tb2, st2, led_cpu, settle, plan2, cal) = (tb.clone(), stop.clone(), o.led_cpu, o.settle_ms, plan.clone(), o.calibrate);
        let th = std::thread::spawn(move || -> (Result<String, String>, Vec<Slot>) {
            let pinned = led_cpu.map(pin_other).unwrap_or_else(|| Ok(sched_desc()));
            std::thread::sleep(Duration::from_millis(settle));
            let mut state = 0u8;
            let mut slots = Vec::with_capacity(plan2.len());
            for (k, &(real, gap)) in plan2.iter().enumerate() {
                std::thread::sleep(Duration::from_micros(gap));
                let value = 1 - state;
                let a = mono_ns();
                if cal {
                    tb2[k + 1].store(a, Ordering::Release);
                }
                let mut err = None;
                if real {
                    match led.write_at(if value == 1 { b"1" } else { b"0" }, 0) {
                        Ok(1) => state = value,
                        Ok(n) => err = Some(format!("{LED}: wrote {n} bytes")),
                        Err(e) => err = Some(format!("{LED}: {e}")),
                    }
                }
                let b = mono_ns();
                slots.push(Slot { real, value, pol: 0, t_before: a, t_after: b, write_err: err });
            }
            std::thread::sleep(Duration::from_millis(150));
            let _ = led.write_at(b"0", 0);
            st2.store(true, Ordering::Release);
            (pinned, slots)
        });

        let cur = Rc::new(Cell::new((0u64, 0i64)));
        let mut cap = Capture::new(Tap { inner: stream, dq_ns: 0, cur: cur.clone(), count: 0 });
        let mut sink = LSink {
            cur,
            n: 0,
            tmin: 0,
            tmax: 0,
            mask,
            bbox,
            // Retain mask events for post-capture causal detection and background thresholds. Reserve
            // headroom before timestamping so ordinary runs avoid reallocations in the timed sink;
            // calibration uses per-pixel counters instead and needs no mask-event reservation.
            ev: Vec::with_capacity(if o.calibrate { 0 } else { 4_000_000 }),
            cal: if o.calibrate { Some(CalMaps::new()) } else { None },
            tb: tb.clone(),
            cal_frame: 0,
            cal_sel: None,
        };
        // Clock maps, frame-loss checks and slot attribution need the complete frame history after
        // capture. Reserve the usual run's records before the measured loop for the same timing reason.
        let mut frames: Vec<FrameRec> = Vec::with_capacity(200_000);
        const CSI2_POLL_S: f64 = 0.02;
        let mut first_requested = false;
        let mut prev_seq: Option<u32> = None;
        let deadline = Instant::now() + Duration::from_secs_f64(o.settle_ms as f64 / 1e3 + plan.iter().map(|p| p.1).sum::<u64>() as f64 / 1e6 + 30.0);
        let mut src_err: Option<String> = None;
        loop {
            let c0 = *cap.decoder().counters();
            let lm0 = cap.acct.length_mismatch_frames;
            sink.begin();
            let s = match cap.step(&mut sink, &mut |_: &[u8]| {}) {
                Ok(Some(s)) => s,
                Ok(None) => break,
                Err(e) => {
                    cap.acct.source_error = Some(format!("{}: {e}", o.dev));
                    src_err = Some(format!("{}: {e}", o.dev));
                    break;
                }
            };
            let done = mono_ns();
            let c1 = *cap.decoder().counters();
            let mut bad = 0u8;
            if s.meta.error {
                bad |= BAD_ERROR;
            }
            if cap.acct.length_mismatch_frames != lm0 {
                bad |= BAD_LENGTH;
            }
            if !s.end.marker {
                bad |= BAD_MARKER;
            }
            let anomalies = |c: &unievent_evidence::DecodeCounters| c.words_before_base + c.reserved_words + c.out_of_range_words + c.time_high_discrepancies + c.marker_mid_frame;
            if anomalies(&c1) != anomalies(&c0) {
                bad |= BAD_DECODE;
            }
            if c1.time_high_jumps != c0.time_high_jumps {
                bad |= BAD_SENSOR_HOLE;
            }
            let expect = prev_seq.map_or(0, |p| p.wrapping_add(1));
            if s.meta.sequence != expect {
                bad |= BAD_SEQUENCE;
            }
            prev_seq = Some(s.meta.sequence);
            frames.push(FrameRec { fs_ns: s.meta.timestamp_us * 1000, dq_ns: cap.source.dq_ns, done_ns: done, seq: s.meta.sequence, n: sink.n, tmin: sink.tmin, tmax: sink.tmax, bad });
            let now = origin.elapsed().as_secs_f64();
            if s.index == 0 || now - req_at.last().copied().unwrap_or(0.0) >= CSI2_POLL_S {
                if let Some(r) = csi.as_mut() {
                    r.request();
                }
                req_at.push(now);
                first_requested = true;
            }
            if stop.load(Ordering::Acquire) || Instant::now() > deadline {
                break;
            }
        }
        stop.store(true, Ordering::Release);
        let (pinned, mut slots) = th.join().map_err(|_| "LED thread panicked")?;
        let window_end = i2c.read(REG_WINDOW).map_err(|e| format!("{I2C_BUS}: end read 0x704C: {e}"))?;
        reglog.push(format!("read_end 0x704C 0x{window_end:08X}"));
        let window_changed = window_end & WINDOW_MASK != window_rb;
        let mut collect = |at: f64| Csi2Read { at_s: at, snap: csi.as_mut().map_or_else(|| Err("disabled (--csi2-regs none)".to_string()), |r| r.collect()) };
        let on = collect(req_at[0]);
        let (first, mid) = if first_requested { (collect(req_at[1]), req_at[2..].iter().map(|&at| collect(at)).collect::<Vec<_>>()) } else { (Csi2Read { at_s: req_at[0], snap: Err("no frame captured".into()) }, Vec::new()) };
        let last = Csi2Read { at_s: origin.elapsed().as_secs_f64(), snap: read_regs(&mut csi) };
        let (source, decoder, acct) = cap.into_parts();
        drop(source);
        let post = Csi2Read { at_s: origin.elapsed().as_secs_f64(), snap: read_regs(&mut csi) };
        if o.window_us != 0 {
            // the driver rewrites its own value at the next STREAMON; restore anyway
            let _ = i2c.write(REG_WINDOW, orig);
        }
        let (mut ledger, timing) = build_ledger(&decoder, &acct);
        let csi_json = add_csi2(&mut ledger, &Csi2Reads { pre, on, first, mid, last, post, timed });
        let ledger_clean = ledger.is_clean() && src_err.is_none() && !window_changed;
        let head = format!(
            "\"tree\":\"event-vision-sdk latency\",\"window_us\":{window_rb},\"window_req_us\":{},\"expect_window_us\":{},\"window_changed_during_run\":{window_changed},\"regs\":{},\"reader_sched\":{reader_sched},\"led_thread\":{},\"frames\":{},\"first_sequence\":{:?},\"period_us_ledger\":{},\"frame_gap_frames\":{},\"confirmed_host_gaps\":{},\"host_timestamp_jitter_steps\":{},\"source_error\":{},\"csi2\":{csi_json},\"ledger\":{},\"ledger_clean\":{ledger_clean}",
            o.window_us,
            o.expect_window,
            format!("[{}]", reglog.iter().map(|r| jstr(r)).collect::<Vec<_>>().join(",")),
            match &pinned {
                Ok(s) => s.clone(),
                Err(e) => jstr(e),
            },
            acct.frames,
            acct.first_sequence.unwrap_or(u32::MAX),
            timing.period_us.map_or("null".into(), |p| p.to_string()),
            timing.frame_gap_frames,
            jstr(&format!("{:?}", timing.gaps)),
            timing.jitter_steps,
            src_err.as_deref().map_or("null".into(), jstr),
            ledger.to_json()
        );
        if pinned.is_err() {
            return Err(format!("LED thread: {}", pinned.unwrap_err()).into());
        }

        if o.calibrate {
            let mut c = sink.cal.take().unwrap();
            c.switches = [(slots.len() as u32 + 1) / 2, slots.len() as u32 / 2];
            let r = cal_mask(&c);
            output_file(&format!("{}/mask.txt", o.out), |mf| {
                writeln!(mf, "# x,y: LED mask (excess >= 0.5 events/switch in 0-3 ms over the idle rate, both polarities, largest blob)")?;
                for p in (0..W * W).filter(|&p| r.mask[p]) {
                    writeln!(mf, "{},{}", p % W, p / W)?;
                }
                Ok(())
            })?;
            let failed = slots.iter().filter(|s| s.write_err.is_some()).count();
            let j = format!(
                "{{\"calibrate\":true,{head},\"switches\":{},\"led_write_failures\":{failed},\"write1_pol\":\"{}\",\"write1_evidence\":{{\"fast_excess_ON\":{},\"fast_excess_OFF\":{}}},\"mask_px\":{},\"bbox\":{:?},\"resp_0_3ms_per_switch\":{{\"ON\":{},\"OFF\":{}}},\"idle_per_ms\":{{\"ON\":{},\"OFF\":{}}},\"led_in_view\":{},\"led_in_view_rule\":\"mask >= 20 px and in-mask 0-3 ms response >= 100 events per switch in both polarities\"}}",
                slots.len(),
                if r.write1_pol == 1 { "on" } else { "off" },
                jf(r.fast_excess[1]),
                jf(r.fast_excess[0]),
                r.mask_px,
                r.bbox,
                jf(r.resp_per_switch[1]),
                jf(r.resp_per_switch[0]),
                jf(r.idle_per_ms[1]),
                jf(r.idle_per_ms[0]),
                r.led_in_view
            );
            output_file(&format!("{}/cal.json", o.out), |file| file.write_all(j.as_bytes()))?;
            println!("{j}");
            return if failed > 0 { Err(format!("{LED}: {failed} LED writes failed during calibration").into()) } else { Ok(()) };
        }

        let w1 = o.write1_pol.unwrap();
        for s in slots.iter_mut() {
            s.pol = if s.value == 1 { w1 } else { 1 - w1 };
        }
        let ev = std::mem::take(&mut sink.ev);
        let e = evaluate(&frames, &ev, &slots, o.det_us as i64 * 1000, window_rb as f64);
        let rules = gate(&e, ledger_clean, o.real / 2);
        let pass = rules.iter().all(|r| r.pass);
        output_file(&format!("{}/slots.csv", o.out), |sf| {
            writeln!(sf, "i,kind,value,pol,t_write_start_ns,t_write_return_ns,write_err,valid,why,offset_hi_us,write_sensor_us,bg,detect_ns,latency_us,det_frame_start_ns,det_frame,first_sensor_t,detect_sensor_t,counted,pre_write_excluded,detect_ns_nocausal")?;
            for (i, (s, r)) in slots.iter().zip(&e.slots).enumerate() {
                writeln!(
                    sf,
                    "{i},{},{},{},{},{},{},{},{},{:.1},{:.1},{},{},{},{},{},{},{},{},{},{}",
                    if s.real { "real" } else { "control" },
                    s.value,
                    if s.pol == 1 { "ON" } else { "OFF" },
                    s.t_before,
                    s.t_after,
                    s.write_err.as_deref().unwrap_or(""),
                    r.valid,
                    r.why,
                    r.offset_us,
                    r.write_sensor_us,
                    r.bg,
                    r.detect_ns,
                    if r.detect_ns >= 0 { format!("{:.1}", (r.detect_ns - s.t_before) as f64 / 1e3) } else { String::new() },
                    r.det_fs,
                    r.det_frame,
                    r.first_t,
                    r.det_t,
                    r.counted,
                    r.excluded_pre,
                    r.detect_ns_nocausal
                )?;
            }
            Ok(())
        })?;
        output_file(&format!("{}/frames.csv", o.out), |ff| {
            writeln!(ff, "i,frame_start_ns,dq_ns,done_ns,seq,events,tmin,tmax,bad")?;
            for (i, f) in frames.iter().enumerate() {
                writeln!(ff, "{i},{},{},{},{},{},{},{},{}", f.fs_ns, f.dq_ns, f.done_ns, f.seq, f.n, if f.n > 0 { f.tmin } else { -1 }, if f.n > 0 { f.tmax } else { -1 }, f.bad)?;
            }
            Ok(())
        })?;
        let j = format!(
            "{{\"calibrate\":false,{head},\"mode\":\"{}\",\"det_window_us\":{},\"slots\":{nslots},\"write1_pol\":\"{}\",\"mask\":{},\"mask_events\":{},\"result\":{},\"gate_applied\":{},\"rules\":{},\"pass\":{pass},\"latency_note\":\"LED write start to the host time the min_ev-th causal matching event reached user code; contains the LED driver and pixel response; bright LED step, default biases\"}}",
            if o.no_writes { "controls_only" } else { "real_and_controls" },
            o.det_us,
            if w1 == 1 { "on" } else { "off" },
            jstr(o.mask.as_deref().unwrap()),
            ev.len(),
            eval_json(&e),
            o.gate,
            rules_json(&rules)
        );
        output_file(&format!("{}/summary.json", o.out), |file| file.write_all(j.as_bytes()))?;
        println!("{j}");
        if o.gate && !pass {
            if !crate::stdout_is_broken() {
                eprintln!("GATE FAIL: {}", rules.iter().filter(|r| !r.pass).map(|r| format!("{}={} (limit {})", r.name, r.value, r.limit)).collect::<Vec<_>>().join("; "));
            }
            return crate::reported_status(3);
        }
        if let Some(e) = src_err {
            return Err(format!("capture source failed: {e}").into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use unievent_capture::replay::{ReplayFaults, ReplaySource};
    use unievent_capture::Capture;

    #[test]
    fn strict_json_has_no_nan() {
        assert_eq!(jf(f64::NAN), "null");
        assert_eq!(jf(f64::INFINITY), "null");
        let e = Eval::default();
        let j = eval_json(&e);
        assert!(!j.contains("NaN") && !j.contains("inf"), "{j}");
    }

    #[test]
    fn threshold_takes_the_larger_of_model_and_max_seen() {
        let n: Vec<u32> = (0..400).map(|i| 10 + (i % 7)).collect();
        let t = tail_threshold(&n, P_FALSE);
        assert_eq!(t.k_emp, 17);
        assert!(t.min_ev >= t.k_emp && t.min_ev >= t.k_model);
        let mut n2 = n.clone();
        n2[5] = 300; // a burst: max seen dominates
        assert_eq!(tail_threshold(&n2, P_FALSE).min_ev, 301);
    }

    #[test]
    fn ln_gamma_matches_factorials() {
        for (x, f) in [(1.0f64, 1.0f64), (5.0, 24.0), (10.0, 362_880.0)] {
            assert!((ln_gamma(x) - f.ln()).abs() < 1e-9);
        }
    }

    /// Synthetic run: 240 us frames, background 2 events/ms per polarity, the LED response 300 events starting
    /// 150 us after each real write; returns (frames, events, slots).
    fn synth(real: usize, drop_frames: Option<(usize, usize)>, fail_write: Option<usize>) -> (Vec<FrameRec>, Vec<MaskEv>, Vec<Slot>) {
        let period = 240_000i64;
        let off_us = 5_000_000i64; // host = sensor + 5 s; dequeue 300 us after the window ends
        let p = plan(real, 5000, 7, false);
        let mut slots = Vec::new();
        let mut t = 2_000_000_000i64;
        let mut state = 0u8;
        for (i, &(r, gap)) in p.iter().enumerate() {
            t += gap as i64 * 1000;
            let value = 1 - state;
            let err = if r && fail_write == Some(i) { Some("EIO".to_string()) } else { None };
            if r && err.is_none() {
                state = value;
            }
            slots.push(Slot { real: r, value, pol: value ^ 1, t_before: t, t_after: t + 20_000, write_err: err });
        }
        let end = t + 100_000_000;
        let mut frames = Vec::new();
        let mut ev = Vec::new();
        let mut rng = 1u64;
        let mut fs = 1_000_000_000i64;
        let mut seq = 0u32;
        let mut fi = 0u32;
        let mut gen = 0usize;
        let ws: Vec<(i64, u8)> = slots.iter().filter(|sl| sl.real && sl.write_err.is_none()).map(|sl| (sl.t_before / 1000 - off_us, sl.pol)).collect();
        while fs < end {
            let skip = drop_frames.is_some_and(|(a, b)| gen >= a && gen < b);
            gen += 1;
            let s0 = fs / 1000 - off_us; // sensor window [s0, s0 + 240)
            let mut evs = Vec::new();
            for us in s0..s0 + 240 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                if rng % 500 == 0 {
                    evs.push((us, (rng >> 20) as u8 & 1));
                }
                let mut k = ws.partition_point(|x| x.0 + 450 <= us);
                while k < ws.len() && ws[k].0 + 150 <= us {
                    if us < ws[k].0 + 450 {
                        evs.push((us, ws[k].1));
                    }
                    k += 1;
                }
            }
            if !skip {
                let dq = fs + 240_000 + 300_000;
                let n = evs.len() as u32;
                for (j, &(us, p)) in evs.iter().enumerate() {
                    ev.push(MaskEv { t: us, host_ns: dq + 10_000 + j as i64 * 10, frame: fi, p });
                }
                frames.push(FrameRec { fs_ns: fs, dq_ns: dq, done_ns: dq + 50_000, seq, n, tmin: evs.first().map_or(0, |e| e.0), tmax: evs.last().map_or(0, |e| e.0), bad: 0 });
                fi += 1;
                seq += 1; // rp1-cfe: the sequence does not advance for frames it never delivers
            }
            fs += period;
        }
        (frames, ev, slots)
    }

    #[test]
    fn clean_synthetic_run_passes_and_is_causal() {
        let (f, ev, s) = synth(400, None, None);
        let e = evaluate(&f, &ev, &s, 5_000_000, 240.0);
        let rules = gate(&e, true, 200);
        for r in &rules {
            assert!(r.pass, "{} = {} (limit {})", r.name, r.value, r.limit);
        }
        // the clock map is an upper bound: offset_hi >= the true 5 s offset, never more than one window + dequeue lag
        for o in e.slots.iter().filter(|o| o.valid) {
            assert!(o.offset_us >= 5_000_000.0 && o.offset_us <= 5_000_000.0 + 540.0, "{}", o.offset_us);
        }
        assert!(e.stats[1].detected == 200 && e.stats[0].detected == 200);
    }

    #[test]
    fn silent_frame_loss_fails_the_gate() {
        // 27 frames vanish with no sequence advance (stock 240 us, k = 37): frame starts jump, sequence steps by 1.
        // Inside a trial's window: that trial is invalid (and the run fails); between windows: the trials stand, and
        // the run fails on the ledger, which records the loss as FrameGap (below).
        let (_, _, s0) = synth(400, None, None);
        let k = s0.iter().position(|x| x.real && x.t_before > 3_000_000_000).unwrap();
        let g = ((s0[k].t_before - 1_000_000_000) / 240_000) as usize + 2;
        let (f, ev, s) = synth(400, Some((g, g + 27)), None);
        let e = evaluate(&f, &ev, &s, 5_000_000, 240.0);
        assert!(e.bad_frames[5] >= 1, "host gap not flagged");
        assert!(e.slots[k].why.contains("bad_frame"), "trial over the loss not invalidated: {}", e.slots[k].why);
        assert!(gate(&e, true, 200).iter().any(|r| r.name == "on_valid_switches" || r.name == "off_valid_switches") && gate(&e, true, 200).iter().any(|r| !r.pass));
        let (f2, ev2, s2) = synth(400, Some((g - 60, g - 33)), None);
        let e2 = evaluate(&f2, &ev2, &s2, 5_000_000, 240.0);
        assert!(gate(&e2, false, 200).iter().any(|r| r.name == "ledger_clean" && !r.pass));
        // and the ledger of the capture path records it as FrameGap (sensor-clock confirmed)
        let payload = {
            let g = unievent_core::Geometry::new(320, 320);
            let mut b = unievent_stream::EventBatch::new(g);
            let mut t = 0i64;
            for i in 0..200_000u64 {
                t += (i % 5) as i64;
                b.push((i % 320) as u16, ((i / 320) % 320) as u16, (i & 1) as u8, t);
            }
            unievent_evt::encode::encode_evt21(&b.as_slice(), unievent_evt::WordOrder::Native).unwrap()
        };
        let mut src = ReplaySource::new(&payload, 3, 4096);
        src.min_words = 512;
        src.faults = ReplayFaults { lose_silent: Some(40), ..Default::default() };
        let mut cap = Capture::new(src);
        let mut sink = unievent_core::CountSink::default();
        while cap.step(&mut sink, &mut |_: &[u8]| {}).unwrap().is_some() {}
        let (l, t) = cap.ledger();
        assert!(!l.is_clean() && t.frame_gap_frames >= 1, "ledger missed the silent loss");
    }

    #[test]
    fn failed_led_write_invalidates_its_trial() {
        let (f, ev, s) = synth(400, None, Some(101));
        let e = evaluate(&f, &ev, &s, 5_000_000, 240.0);
        assert_eq!(e.led_write_failures, 1);
        let rules = gate(&e, true, 200);
        assert!(rules.iter().any(|r| r.name == "led_write_failures" && !r.pass));
        assert!(e.slots[101].why.contains("led_write_failed"));
    }

    #[test]
    fn pre_write_events_cannot_reach_the_threshold() {
        // a burst of matching events just before the write, delivered in a buffer that starts after it
        let (mut f, mut ev, s) = synth(400, None, None);
        let k = s.iter().position(|x| x.real && x.t_before > 3_000_000_000).unwrap();
        let fi = f.partition_point(|x| x.fs_ns < s[k].t_before);
        let w = s[k].t_before / 1000 - 5_000_000;
        let at = ev.partition_point(|x| (x.frame as usize) < fi);
        let host = ev[at].host_ns;
        // generated 6-7 ms before the write (outside its background window), delivered in a buffer that starts after it
        let burst: Vec<MaskEv> = (0..2000).map(|j| MaskEv { t: w - 6000 - (j % 1000), host_ns: host, frame: fi as u32, p: s[k].pol }).collect();
        ev.splice(at..at, burst);
        f[fi].n += 2000;
        let e = evaluate(&f, &ev, &s, 5_000_000, 240.0);
        let o = &e.slots[k];
        assert!(o.excluded_pre >= 2000, "{}", o.excluded_pre);
        assert!(o.detect_ns > host, "detection used pre-write events");
        assert!(o.detect_ns_nocausal == host, "without the filter the burst would have detected");
    }

    #[test]
    fn late_stamps_are_not_loss() {
        // 496 us frames; every 200th stamp 280 us late and the next one early (old v2 496 us run): no stretch
        let (mut fs, mut seq) = (Vec::new(), Vec::new());
        for i in 0..5000i64 {
            fs.push(i * 496_000 + if i % 200 == 100 { 280_000 } else { 0 });
            seq.push(i as u32);
        }
        assert!(hidden_stretches(&fs, &seq, 496.0).is_empty());
        // one frame really lost: the stamps step two periods and stay ahead
        for f in fs.iter_mut().skip(3000) {
            *f += 496_000;
        }
        let st = hidden_stretches(&fs, &seq, 496.0);
        assert_eq!(st.iter().map(|s| s.2).sum::<i64>(), 1, "{st:?}");
    }

    #[test]
    fn calibration_finds_the_led_and_its_polarity() {
        let mut c = CalMaps::new();
        c.switches = [40, 40];
        for y in 100..120 {
            for x in 200..220 {
                let p = y * W + x;
                // write "1" -> OFF burst (active-low LED), write "0" -> ON burst
                c.m[CalMaps::idx(0, 1, 0) + p] = 40 * 5;
                c.m[CalMaps::idx(1, 0, 0) + p] = 40 * 5;
                c.m[CalMaps::idx(0, 0, 1) + p] = 40;
                c.m[CalMaps::idx(1, 1, 1) + p] = 40;
            }
        }
        let r = cal_mask(&c);
        assert_eq!(r.write1_pol, 0);
        assert_eq!(r.mask_px, 400);
        assert!(r.led_in_view);
        let empty = cal_mask(&CalMaps { m: vec![0; 8 * W * W], switches: [40, 40] });
        assert!(!empty.led_in_view);
    }

    #[test]
    fn output_file_errors_name_the_artifact() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("event_vision_sdk_latency_output_{}", std::process::id()));
        let missing = dir.join("missing-parent").join("summary.json");
        let path = missing.to_str().unwrap();
        let error = output_file(path, |file| file.write_all(b"summary")).unwrap_err();
        assert!(error.contains(path), "{error}");
        #[cfg(target_os = "linux")]
        {
            // The small write buffers successfully; flushing is the failing operation.
            let error = output_file("/dev/full", |file| file.write_all(b"summary")).unwrap_err();
            assert!(error.contains("/dev/full"), "{error}");
        }
    }

    #[test]
    fn today_latency_rejects_insufficient_evidence() {
        for n in 0..9 {
            let mut csv = String::from("k,frame_start_ns,dq_ns,seq\n");
            for i in 0..n { csv += &format!("0,{},{},{i}\n", i * 240_000, i * 240_000); }
            assert!(audit_buffers(&csv).is_err(), "audit accepted {n} buffers without eight usable period steps");
        }
        let csv = String::from("k,frame_start_ns,dq_ns,seq\n") + &(0..9).map(|i| format!("0,{},{},{i}\n", i * 240_000, i * 240_000)).collect::<String>();
        assert!(audit_buffers(&csv).is_ok());
    }

    #[test]
    fn today_latency_bounds_csv_trial_expansion_and_arithmetic() {
        for end in [3000i64, i64::MAX] {
            let mut csv = String::from("k,frame_start_ns,dq_ns,seq\n");
            let mut fs = 0;
            for i in 0..2000 {
                fs += if (1000..1010).contains(&i) { 961_000 } else { 240_000 };
                let k = if i < 1005 { 0 } else { end };
                csv += &format!("{k},{fs},{fs},{i}\n");
            }
            assert!(audit_buffers(&csv).is_err(), "unbounded trial range {end} accepted");
        }
        let mut csv = String::from("k,frame_start_ns,dq_ns,seq\n");
        for i in 0..20 { csv += &format!("-1,{},{},-1\n", i * 240_000, i * 240_000); }
        assert!(audit_buffers(&csv).is_err());
        assert!(audit_buffers("k,frame_start_ns,dq_ns,seq\n0,-9223372036854775808,0,0\n0,9223372036854775807,0,1\n").is_err());
    }

    #[test]
    fn audit_flags_the_old_stock_240_pattern() {
        let mut s = String::from("k,frame_start_ns,dq_ns,seq,mask_on,mask_off\n");
        let mut fs = 0i64;
        for i in 0..2000u32 {
            let step = if (1000..1010).contains(&i) { 961_000 } else { 240_000 };
            fs += step;
            s += &format!("{},{fs},{},{i},0,0\n", 1 + i / 100, fs + 300_000);
        }
        let (j, flagged) = audit_buffers(&s).unwrap();
        assert!(flagged, "{j}");
        assert!(j.contains("\"frames_hidden\":30"), "{j}");
    }

    /// Fuzz finding: trial numbers 0 to 4e9 across a hidden stretch were all listed (a 100-byte file asked for 32 GB).
    /// The core bound rejects this expansion because it exceeds the observed buffer count.
    #[test]
    fn today_fuzz_audit_refuses_a_stretch_that_spans_millions_of_trials() {
        let mut s = String::from("k,frame_start_ns,dq_ns,seq,mask_on,mask_off\n");
        let mut fs = 0i64;
        for i in 0..2000u32 {
            let step = if (1000..1010).contains(&i) { 961_000 } else { 240_000 };
            fs += step;
            s += &format!("{},{fs},{},{i},0,0\n", i as i64 * 200_000, fs + 300_000);
        }
        let result = audit_buffers(&s);
        assert!(result.is_err(), "a stretch of 2e6 trials was listed: {:?}", result.map(|r| r.0.len()));
    }

    /// Fuzz finding: frame-start stamps are signed 64-bit numbers from the file, and the step between two of them can
    /// pass the range (two rows were enough to panic a debug build and wrap in a release build).
    #[test]
    fn today_fuzz_audit_frame_starts_far_apart_do_not_overflow() {
        let two = "k,frame_start_ns,dq_ns,seq
-1,8000000000000000002,0,3
-1,-1888888888888882100,0,8
";
        let r = std::panic::catch_unwind(|| audit_buffers(two));
        assert!(r.is_ok_and(|r| r.is_err()), "audit_buffers panicked or accepted two invalid stamps 1e19 ns apart");
        // Negative timestamps must be rejected before the period and stretch arithmetic.
        let mut many = String::from("k,frame_start_ns,dq_ns,seq
");
        for i in 0..20 {
            many += &format!("{i},{},0,{i}
", if i % 2 == 0 { -5_000_000_000_000_000_000i64 } else { 5_000_000_000_000_000_000 });
        }
        let r = std::panic::catch_unwind(|| audit_buffers(&many));
        assert!(r.is_ok_and(|r| r.is_err()), "audit_buffers panicked or accepted twenty invalid stamps alternating 1e19 ns apart");
    }
}
