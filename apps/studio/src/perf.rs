//! Explicitly enabled diagnostics; `STUDIO_PERF=1` emits one aggregate JSON row per second.
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

pub fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("STUDIO_PERF").is_ok_and(|v| v == "1"))
}

#[derive(Default)]
struct Timing { n: u64, us: u64, max_us: u64, buckets: [u64; 12] }
const LIMITS: [u64; 12] = [1, 4, 16, 64, 256, 1_000, 4_000, 10_000, 20_000, 50_000, 100_000, u64::MAX];
struct Data {
    epoch: Instant, last: Instant,
    timings: BTreeMap<&'static str, Timing>, counters: BTreeMap<&'static str, u64>,
    gauges: BTreeMap<&'static str, i64>,
}
fn data() -> &'static Mutex<Data> {
    static DATA: OnceLock<Mutex<Data>> = OnceLock::new();
    DATA.get_or_init(|| { let now = Instant::now(); Mutex::new(Data { epoch: now, last: now, timings: BTreeMap::new(), counters: BTreeMap::new(), gauges: BTreeMap::new() }) })
}
pub fn start() -> Option<Instant> { enabled().then(Instant::now) }
/// Measurement-only render overload, exercised by the real live loop. Recording receives the original packets.
pub fn render_delay() {
    if !enabled() { return; }
    static DELAY: OnceLock<u64> = OnceLock::new();
    let us = *DELAY.get_or_init(|| std::env::var("STUDIO_PERF_RENDER_DELAY_US").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0).min(1_000_000));
    if us > 0 {
        let at = start();
        std::thread::sleep(std::time::Duration::from_micros(us));
        finish("render_injected_wait", at);
    }
}
pub fn finish(stage: &'static str, token: Option<Instant>) {
    if let Some(at) = token { observe(stage, at.elapsed().as_micros() as u64); }
}
pub fn observe(stage: &'static str, elapsed_us: u64) {
    if !enabled() { return; }
    let mut d = data().lock().unwrap_or_else(|e| e.into_inner());
    let t = d.timings.entry(stage).or_default();
    t.n += 1; t.us += elapsed_us; t.max_us = t.max_us.max(elapsed_us);
    t.buckets[LIMITS.iter().position(|&v| elapsed_us <= v).unwrap_or(11)] += 1;
}
pub fn count(name: &'static str, delta: u64) {
    if enabled() { *data().lock().unwrap_or_else(|e| e.into_inner()).counters.entry(name).or_default() += delta; }
}
pub fn gauge(name: &'static str, value: i64) {
    if enabled() { data().lock().unwrap_or_else(|e| e.into_inner()).gauges.insert(name, value); }
}
pub fn maybe_emit() {
    if !enabled() { return; }
    let mut d = data().lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    if now.duration_since(d.last).as_secs_f64() < 1.0 { return; }
    let timings: BTreeMap<_, _> = std::mem::take(&mut d.timings).into_iter().map(|(name,t)| {
        let q = |part: u64| { let mut n = 0; for (i,b) in t.buckets.iter().enumerate() { n += b; if n * 100 >= t.n * part { return LIMITS[i]; } } 0 };
        (name, serde_json::json!({"n":t.n,"sum_us":t.us,"max_us":t.max_us,"p50_le_us":q(50),"p95_le_us":q(95),"p99_le_us":q(99),"buckets":t.buckets}))
    }).collect();
    let unix_ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |x| x.as_millis() as u64);
    eprintln!("{}", serde_json::json!({"t":"studio_perf","unix_ms":unix_ms,"bucket_le_us":LIMITS,"elapsed_us":now.duration_since(d.epoch).as_micros() as u64,"interval_us":now.duration_since(d.last).as_micros() as u64,"timings":timings,"counters":std::mem::take(&mut d.counters),"gauges":d.gauges}));
    d.last = now;
}

/// Timed backend acquisition. Its poll includes the device wait, which is distinguished from CPU by thread samples.
pub struct Backend<B> { pub inner: B, pub t0: Instant }
impl<B: unievent_backend::Backend<'static>> unievent_backend::Backend<'static> for Backend<B> {
    fn contract(&self) -> unievent_contract::BackendContract<'static> { self.inner.contract() }
    fn control(&self) -> std::sync::Arc<dyn unievent_backend::Control> { self.inner.control() }
    fn stop(&mut self) { self.inner.stop(); }
    fn finished(&self) -> bool { self.inner.finished() }
    fn restart(&mut self) -> std::io::Result<()> { self.inner.restart() }
    fn poll(&mut self, deadline: Instant) -> std::io::Result<unievent_backend::Poll<'_>> {
        let at = start();
        let result = self.inner.poll(deadline);
        finish("sensor_poll_including_wait", at);
        if enabled() {
            if let Ok(unievent_backend::Poll::Packet(p)) = &result {
                gauge("capture_seq", p.seq as i64);
                if let unievent_contract::Record::RawPacket(b) = p.record {
                    count("capture_raw_packets", 1); count("capture_bytes", b.len() as u64);
                    if let Some((_,hi)) = p.ticks { gauge("capture_sensor_us", hi as i64); gauge("capture_mono_us", self.t0.elapsed().as_micros() as i64); }
                }
            }
        }
        result
    }
}
