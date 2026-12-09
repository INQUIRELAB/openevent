//! The live GenX320 through the SDK: V4L2 device, genx320 backend, one session with a DropOldest view lane and a
//! lossless record branch into the replay buffer. The view lane passes the noise filter (noise.rs) before the picture;
//! the record branch never does. The view is drawn on a steady display clock: each frame shows sensor time one frame
//! period after the last, a small delay behind the newest data, so a 1 ms window never flashes between packets.
//! Retries every 2 s when the camera is missing or lost.

use crate::clips::Clips;
use crate::engine::{lock, Accum, Renderer};
use crate::noise;
use crate::state::Shared;
use crate::trigger::{MotionCounts, Trigger};
use std::collections::VecDeque;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The packets' explicit clock: a Clock record opens a clock epoch and every packet names its boot and
/// epoch, so a packet that opens or names another one is a clock restart, whatever its timestamps say. The GenX320
/// backend opens one epoch per camera start and declares that a sensor clock reset inside it opens none (its blind
/// spot), so the live loop keeps its timestamp guard beside this.
#[derive(Default)]
pub struct ClockId(Option<(u64, u64)>);

impl ClockId {
    /// Whether `p` begins another clock epoch than the packets before it were in (never the first packet).
    pub fn restarts(&mut self, p: &unievent_contract::Packet) -> bool {
        let named = (p.boot.0, p.clock_epoch.0);
        let was = self.0.replace(named);
        was.is_some() && (matches!(p.record, unievent_contract::Record::Clock { .. }) || was != Some(named))
    }
}

/// The steady display clock. Sensor time advances exactly one frame period per frame. The target it follows is
/// `scheduled instant + lead - delay - period / 2`: `lead` is how far sensor time runs ahead of the host clock for the
/// freshest packets (the largest `hi - arrival` over 2 s), the delay covers the arrival jitter, and the half period
/// puts the band the playhead may wander in (the target plus or minus half a period) wholly behind the newest data.
/// Past that band one frame corrects by one period (a step of 0 or 2 periods; the afterglow spans the step), and a
/// target more than 200 ms away is taken at once. It never goes back and never passes the newest data: a frame that
/// would is held at the newest data, and the next goes on from there.
#[derive(Default)]
pub struct Clock {
    samples: VecDeque<(u64, i64)>,
    last: Option<i64>,
    pub last_t: i64,
    pub delay_us: f64,
    /// Frames that corrected by a period, and jumps to a far target.
    pub corrections: u64,
    pub resyncs: u64,
    /// Each frame shows the newest data (live low-latency view): no steady delay behind it.
    pub newest: bool,
}

impl Clock {
    pub fn reset(&mut self) {
        *self = Clock { newest: self.newest, ..Clock::default() };
    }

    pub fn sample(&mut self, wall_us: u64, hi: i64) {
        self.samples.push_back((wall_us, hi - wall_us as i64));
        while self.samples.front().is_some_and(|s| wall_us.saturating_sub(s.0) > 2_000_000) {
            self.samples.pop_front();
        }
    }

    /// Display time for the frame scheduled at `sched_us` (host us), and the sensor time since the last frame.
    pub fn t(&mut self, sched_us: u64, newest: i64, period: i64) -> Option<(i64, i64)> {
        if self.samples.is_empty() {
            return None;
        }
        if self.newest {
            let t = newest.max(self.last.unwrap_or(i64::MIN));
            let step = self.last.map_or(period, |l| t.saturating_sub(l));
            (self.last, self.last_t, self.delay_us) = (Some(t), t, 0.0);
            return Some((t, step));
        }
        let mut leads: Vec<i64> = self.samples.iter().map(|s| s.1).collect();
        leads.sort_unstable();
        let max = *leads.last().expect("not empty");
        let p10 = leads[leads.len() / 10];
        self.delay_us = ((max - p10) as f64 + 2_000.0).clamp(4_000.0, 40_000.0);
        let target = sched_us as i64 + max - self.delay_us as i64 - period / 2;
        let t = match self.last {
            None => target,
            Some(last) => {
                let next = last + period;
                let err = target - next;
                if err.abs() > 200_000 {
                    self.resyncs += 1;
                    target
                } else if err > period / 2 {
                    self.corrections += 1;
                    next + period
                } else if err < -(period / 2) {
                    self.corrections += 1;
                    last
                } else {
                    next
                }
            }
        };
        let t = t.min(newest).max(self.last.unwrap_or(i64::MIN));
        let step = self.last.map_or(period, |l| t.saturating_sub(l));
        self.last = Some(t);
        self.last_t = t;
        Some((t, step))
    }
}

/// Counters the live thread turns into the 100 ms rates.
#[derive(Default)]
struct Bin {
    ev: u64,
    on: u64,
    shown: u64,
    bytes: u64,
    frames: u32,
}

/// One decoded sensor event. It is counted and given to Learn noise and the motion trigger first, as the sensor sent
/// it; only then does it go through the picture's filter (`v`, none in Show everything without a mask) to the picture.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn sensor_event(x: u16, y: u16, pol: u8, t: i64, b: &mut Bin, motion: &mut MotionCounts, learner: &mut Option<noise::Learner>, v: Option<&mut noise::View<'_>>, acc: &mut Accum) {
    b.ev += 1;
    b.on += pol as u64;
    motion.push(x, y, t);
    if let Some(l) = learner.as_mut() {
        l.add(x, y, t);
    }
    match v {
        Some(v) => {
            if v.push(x, y, pol, t) {
                v.flush(&mut |x, y, p, t| {
                    acc.push(x, y, p, t);
                    b.shown += 1;
                });
            }
        }
        None => {
            b.shown += 1;
            acc.push(x, y, pol, t);
        }
    }
}

#[derive(Default)]
pub struct Tally {
    pub decoded: u64,
    pub packets: u64,
    pub chain: [u8; 32],
    pub undelivered: Vec<(u64, u64)>,
    pub uncertain_after: Option<u64>,
    pub checkpoints: Vec<(u64, u64, String)>,
    pub unplaced: Vec<(u64, u64)>,
    /// One line per packet (`STUDIO_IMX636_PACKET_DUMP`): seq, how it was decoded, events, event hash, carry in and out.
    pub dump: Option<std::io::BufWriter<std::fs::File>>,
}

impl Tally {
    fn row(&mut self, seq: u64, kind: char, events: u64, digest: &[u8; 32], carry: (usize, usize)) {
        use std::io::Write;
        if let Some(d) = self.dump.as_mut() {
            let _ = writeln!(d, "{kind}\t{seq}\t{events}\t{}\t{}\t{}", hex(digest), carry.0, carry.1);
        }
    }

    pub fn reset(&mut self, before: u64) {
        self.row(before, 'R', 0, &[0; 32], (0, 0));
    }

    pub fn thinned(&mut self, seq: u64, events: u64, carry: (usize, usize)) {
        self.row(seq, 'T', events, &[0; 32], carry);
        self.skip(seq, seq);
    }

    pub fn decoded(&mut self, seq: u64, kind: char, events: u64, digest: &[u8; 32], carry: (usize, usize)) {
        self.row(seq, kind, events, digest, carry);
        self.packet(seq, events, digest);
    }

    pub fn packet(&mut self, seq: u64, events: u64, digest: &[u8; 32]) {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(self.chain);
        h.update(seq.to_le_bytes());
        h.update(events.to_le_bytes());
        h.update(digest);
        self.chain = h.finalize().into();
        self.decoded += events;
        self.packets += 1;
        if self.checkpoints.last().is_none_or(|c| c.0 / 1024 != seq / 1024) {
            self.checkpoints.push((seq, self.decoded, hex(&self.chain)));
        }
    }

    pub fn skip(&mut self, first: u64, last: u64) {
        match self.undelivered.last_mut() {
            Some(r) if r.1 + 1 == first => r.1 = last,
            _ => self.undelivered.push((first, last)),
        }
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({ "decoded_events": self.decoded, "decoded_packets": self.packets, "ordered_hash": hex(&self.chain), "undelivered": self.undelivered, "uncertain_after": self.uncertain_after, "checkpoints": self.checkpoints, "unplaced": self.unplaced })
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|b| format!("{b:02x}")).collect()
}

#[allow(clippy::too_many_arguments)]
fn drain(pool: &mut Option<crate::viewpool::Pool>, block: bool, sh: &Shared, gen: u64, b: &mut Bin, acc: &mut Accum, pic: &mut Option<(unievent_filter_k::Counts, Option<u32>)>, merged_hi: &mut i64, tally: &mut Tally, shown: &mut Shown) {
    let Some(p) = pool.as_mut() else { return };
    let at = crate::perf::start();
    loop {
        let o = p.ready(block);
        if p.gaps != shown.gaps {
            shown.gaps = p.gaps;
            acc.clear();
            shown.gap = true;
        }
        let Some(o) = o else { break };
        if o.thinned {
            tally.thinned(o.seq, o.events, o.carry);
            lock(&sh.ledger).view_thinned += 1;
            crate::perf::count("view_packets_dropped", 1);
            crate::perf::count("view_packets_thinned_for_picture_age", 1);
            if !std::mem::replace(&mut shown.thinning, true) {
                acc.clear();
                shown.gap = true;
            }
            if let Some(h) = o.hi {
                *merged_hi = (*merged_hi).max(h);
            }
            continue;
        }
        shown.thinning = false;
        if let Some(h) = o.hi {
            shown.drawn(h, o.arrived);
        }
        tally.decoded(o.seq, 'P', o.events, &o.digest, o.carry);
        if o.unplaced > 0 {
            tally.unplaced.push((o.seq, o.unplaced));
        }
        b.ev += o.events;
        b.on += o.on;
        b.shown += o.kept.len() as u64;
        for &(k, t) in &o.kept {
            let (x, y, p) = crate::viewpool::unpack(k);
            acc.push(x, y, p, t);
        }
        if let Some(c) = o.counts {
            *pic = Some((c, o.dt_us));
        }
        if let Some(h) = o.hi {
            *merged_hi = (*merged_hi).max(h);
        }
        sh.note_camera_events(gen, o.events);
        crate::perf::count("decoded_events", o.events);
    }
    crate::perf::finish("view_merge", at);
}

#[derive(Default)]
pub struct Shown {
    drawn: std::collections::VecDeque<(i64, Instant)>,
    pub age: Duration,
    gap: bool,
    gaps: u64,
    thinning: bool,
    dump: Option<std::io::BufWriter<std::fs::File>>,
}

impl Shown {
    fn drawn(&mut self, hi: i64, arrived: Instant) {
        self.drawn.push_back((hi, arrived));
    }

    fn clear(&mut self) {
        self.drawn.clear();
    }

    fn handed(&mut self, seq: u32, t: i64, at: Instant, thinned: u64) {
        while self.drawn.len() > 1 && self.drawn[0].0 < t {
            self.drawn.pop_front();
        }
        let Some(&(_, arrived)) = self.drawn.front() else { return };
        self.age = at.saturating_duration_since(arrived);
        let us = self.age.as_micros() as u64;
        crate::perf::observe("picture_age_measured", us);
        crate::perf::gauge("picture_age_measured_us", us as i64);
        if let Some(d) = self.dump.as_mut() {
            use std::io::Write;
            let _ = writeln!(d, "{seq}\t{t}\t{us}\t{thinned}");
        }
    }
}

/// The session's slots and its three lanes (picture, ledger, recorder): every lane's credits plus the capture reserve
/// fit the slots, or the session refuses to start (`Refused::Reserve`).
const SLOTS: usize = 1168;
/// Drain ready picture work before rendering again; keep both work and elapsed time bounded.
const VIEW_BATCH: usize = 256;
const VIEW_DRAIN: Duration = Duration::from_millis(16);
const STOP_DRAIN: Duration = Duration::from_secs(8);
/// A RAW recording's finish has no time limit: exit waits for the disk, and a second stop names what it lacks.
const RECORD_FINISH: Duration = Duration::from_secs(1 << 32);
/// How long frames after a declared gap carry [`crate::player::FLAG_GAP`].
const GAP_MARK: Duration = Duration::from_millis(500);
/// The packets' newest tick bounds their events from above by up to one EVT3 TIME_HIGH step.
pub const TICK_LEAD_US: i64 = 4_096;

/// The live picture's time: the newest event drawn, and never more than [`TICK_LEAD_US`] behind the source's newest
/// tick, so source time expires old pixels even when no event survives (a quiet or fully filtered scene).
pub fn shown_time(drawn: i64, newest_hi: i64) -> i64 {
    drawn.min(newest_hi).max(newest_hi.saturating_sub(TICK_LEAD_US))
}

/// At most 32 already-observed source packets (about 28 ms at 9 M events/s) may precede a decoded display
/// packet. Older RAW packets are counted and discarded only on the view lane; the recorder is independent.
const VIEW_FRESH_PACKETS: u64 = 32;

fn view_fresh_packets() -> u64 {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("STUDIO_VIEW_FRESH_PACKETS").ok().and_then(|v| v.parse().ok()).unwrap_or(VIEW_FRESH_PACKETS))
}
const VIEW_LANE: unievent_session::Lane = unievent_session::Lane { credits: 512, control: 64, policy: unievent_session::Policy::DropOldest };
/// The ledger lane's consumer only hashes and counts, so 128 packets of slack are ample; out of credit it misses the
/// packet as a declared gap (never stalls capture), which the independent check reports as missing on the lane.
const LEDGER_LANE: unievent_session::Lane = unievent_session::Lane { credits: 128, control: 16, policy: unievent_session::Policy::Required { fail: false } };
const RECORD_LANE: unievent_session::Lane = unievent_session::Lane { credits: 384, control: 56, policy: unievent_session::Policy::Required { fail: false } };

pub fn run(sh: Arc<Shared>, clips: Arc<Clips>, trig: Arc<Mutex<Trigger>>, dev: String, nbuf: u32) {
    let mut r = Renderer::new(320, 320);
    let mut nb = noise::Bufs::default();
    let mut restarts = 0u64;
    let mut retry_log = crate::state::Limiter::new(Duration::from_secs(60));
    loop {
        // a stop that lands during the retry pause must not open the camera again
        if sh.camera_stop.load(std::sync::atomic::Ordering::Acquire) { return; }
        let res = once(&sh, &clips, &trig, &mut r, &mut nb, &dev, nbuf, restarts);
        *lock(&sh.control) = None;
        if sh.camera_stop.load(std::sync::atomic::Ordering::Acquire) { return; }
        lock(&trig).stream_lost(&sh, &clips);
        // Learn noise cannot finish without the camera; the next start writes the mask in force
        let cam = {
            let mut n = lock(&sh.noise);
            if n.learn.take().is_some() {
                n.want_changed();
                n.result = Some(serde_json::json!({ "ok": false, "message": "Learn noise stopped: the camera stream ended. Nothing changed." }));
            }
            n.cam
        };
        crate::sensor::camera_changed(&sh, cam, false);
        sh.noise_changed();
        let streamed = res.is_ok();
        let complete_end = crate::netsrc::is_network(&dev) && matches!(&res, Ok(why) if why == "SourceEnded")
            && lock(&sh.ledger).live_accounting.as_ref().is_some_and(|a| a["terminal"] == true && a["health"]["tail"].as_str().is_some_and(|t| t.starts_with("Complete")));
        let (state, msg) = match res {
            Ok(why) if why == IMX636_MASK_RESTART => ("starting", "Starting the camera again to write the new hot-pixel mask.".to_string()),
            Ok(_) if complete_end => ("ended", "The network stream ended with its end packet. Studio is waiting for the next stream.".to_string()),
            Ok(why) => ("camera_lost", format!("The camera stream ended ({why}). Studio keeps trying.")),
            Err(e) => ("camera_missing", format!("Camera not found or busy: {e}. Studio keeps looking.")),
        };
        // a stream that ran and ended starts a new episode; an open that keeps failing is journaled once a minute
        if streamed {
            retry_log.reset();
        }
        sh.note_camera_retry(&mut retry_log, Instant::now(), state, &msg, restarts + 1);
        sh.set_source(|s| {
            s.state = state.into();
            s.message = Some(msg);
            s.restarts = restarts;
        });
        restarts += 1;
        if state != "starting" {
            retry_pause(&sh, Duration::from_secs(2));
        }
    }
}

/// The pause between camera retries; it ends early when Studio shuts down.
fn retry_pause(sh: &Shared, d: Duration) {
    let end = Instant::now() + d;
    while !sh.camera_stop.load(std::sync::atomic::Ordering::Acquire) {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() { return; }
        std::thread::sleep(left.min(Duration::from_millis(50)));
    }
}

#[allow(clippy::too_many_arguments)]
fn once(sh: &Arc<Shared>, clips: &Arc<Clips>, trig: &Arc<Mutex<Trigger>>, r: &mut Renderer, nb: &mut noise::Bufs, dev: &str, nbuf: u32, restarts: u64) -> Result<String, String> {
    if let Some(serial) = imx636_serial(dev) {
        sh.begin_camera_generation(restarts + 1);
        sh.set_source(|s| {
            *s = crate::state::SourceInfo { kind: "live".into(), name: format!("IMX636{}", serial.map(|s| format!(" (serial {s})")).unwrap_or_default()), state: "starting".into(), message: None, geometry: [320, 320], path: Some(dev.into()), restarts, ..Default::default() };
        });
        imx636_sensor(sh);
        let link = unievent_usb_host::preflight::open_on_this_host(|| unievent_backend_imx636::usb::UsbLink::find(serial)).map_err(|e| e.to_string())?;
        let backend = imx636_open(sh, link)?;
        return imx636_stream(sh, clips, trig, r, nb, backend, restarts);
    }
    if crate::netsrc::is_network(dev) {
        sh.begin_camera_generation(restarts + 1);
        sh.set_source(|s| {
            *s = crate::state::SourceInfo { kind: "network".into(), name: crate::netsrc::name(dev).into(), state: "starting".into(), message: None, geometry: [320, 320], path: Some(dev.into()), restarts, ..Default::default() };
        });
        let backend = crate::netsrc::open(dev)?;
        return once_net(sh, clips, trig, r, nb, backend, restarts);
    }
    let replay = dev.strip_prefix("replay:");
    sh.begin_camera_generation(restarts + 1);
    sh.set_source(|s| {
        *s = crate::state::SourceInfo { kind: if replay.is_some() { "replay" } else { "live" }.into(), name: if replay.is_some() { "EVT21 replay" } else { "GenX320" }.into(), state: "starting".into(), message: None, geometry: [320, 320], path: Some(dev.into()), restarts, ..Default::default() };
    });
    if let Some(spec) = dev.strip_prefix("video:") {
        let (path, mut o) = unievent_backend_video::parse_source(spec)?;
        if o.size.is_none() { o.size = Some((320, 320)); }
        if o.size != Some((320, 320)) { return Err("Studio shows 320x320: leave width, height and preset unset and the video is scaled to 320x320".into()); }
        o.mode = unievent_backend_video::Mode::SensorTime;
        let backend = unievent_backend_video::Video::open(&path, o).map_err(|e| format!("video {}: {e}", path.display()))?;
        sh.set_source(|s| { s.kind = "video".into(); s.name = format!("Video simulator: {}", backend.source()); });
        return once_backend(sh, clips, trig, r, nb, backend, restarts, false);
    }
    if let Some(path) = replay {
        #[cfg(target_os = "linux")]
        return once_backend(sh, clips, trig, r, nb, crate::replay::Paced::open(path, sh.t0)?, restarts, false);
        #[cfg(not(target_os = "linux"))]
        return Err(format!("replay:{path} needs Linux"));
    }
    once_genx320(sh, clips, trig, r, nb, dev, nbuf, restarts)
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn once_genx320(sh: &Arc<Shared>, clips: &Arc<Clips>, trig: &Arc<Mutex<Trigger>>, r: &mut Renderer, nb: &mut noise::Bufs, dev: &str, nbuf: u32, restarts: u64) -> Result<String, String> {
    use unievent_backend_genx320::v4l2::{I2c, V4l2Device, I2C_BUS};
    use unievent_backend_genx320::{heap_path, Genx320, Options};
    let heap = unievent_profile::Resolved::defaults(&unievent_profile::genx320()).map(|r| r.v4l2_heap().to_string()).map_err(|e| format!("profile: {e:?}"))?;
    let heap = heap_path(&heap);
    let i2c = I2c::open(I2C_BUS).ok();
    let device = V4l2Device::open(dev, nbuf, &heap, i2c).map_err(|e| format!("{dev} ({heap}): {e}"))?;
    let backend = Genx320::new(device, Options::default()).map_err(|e| format!("backend: {e}"))?;
    once_accounted_backend(sh, clips, trig, r, nb, backend, restarts, true, Some(Genx320::snapshot_accounts))
}

#[cfg(not(target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn once_genx320(_sh: &Arc<Shared>, _clips: &Arc<Clips>, _trig: &Arc<Mutex<Trigger>>, _r: &mut Renderer, _nb: &mut noise::Bufs, _dev: &str, _nbuf: u32, _restarts: u64) -> Result<String, String> {
    Err("the GenX320 needs Linux (V4L2); here Studio streams --source imx636[:SERIAL], a network source, or plays a file".into())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    Genx320,
    Imx636,
}

pub const VIEW_SIDE: u16 = 320;
pub fn imx636_sensor(sh: &Shared) {
    crate::imx636::refresh_answer(sh);
}

/// Why an IMX636 stream ends after Learn noise saved a new mask: the next start programs it.
pub const IMX636_MASK_RESTART: &str = "the hot-pixel mask changed";

/// The pixels of `--mask FILE.csv` (`event-vision-sdk capture --mask`'s format), checked against the sensor before Studio starts.
pub fn imx636_mask_file(path: &std::path::Path) -> Result<Vec<(u16, u16)>, String> {
    use unievent_backend_imx636::protocol::{HEIGHT, MASK_SLOTS, WIDTH};
    let text = std::fs::read_to_string(path).map_err(|e| format!("--mask {}: {e}", path.display()))?;
    let xy = unievent_backend_imx636::capture::read_mask(&text).map_err(|e| format!("--mask {}: {e}", path.display()))?;
    if xy.len() > MASK_SLOTS {
        return Err(format!("--mask {}: {} pixels, the sensor masks at most {MASK_SLOTS}", path.display(), xy.len()));
    }
    if let Some((x, y)) = xy.iter().find(|&&(x, y)| x >= WIDTH || y >= HEIGHT) {
        return Err(format!("--mask {}: pixel ({x}, {y}) is outside {WIDTH}x{HEIGHT}", path.display()));
    }
    Ok(xy)
}

/// Opens the IMX636 with the mask in force programmed (`--mask` and Learn noise, noise.rs `imx636_start_mask`).
pub fn imx636_open<L: unievent_backend_imx636::Link + 'static>(sh: &Shared, link: L) -> Result<unievent_backend_imx636::Imx636<L>, String> {
    let mask = noise::imx636_start_mask(&lock(&sh.noise))?;
    let settings = *lock(&sh.imx636_want);
    let backend = unievent_backend_imx636::Imx636::open(link, unievent_backend_imx636::Options { mask, settings, ..Default::default() }).map_err(|e| format!("IMX636: {e}"))?;
    lock(&sh.noise).imx636_held = backend.mask().to_vec();
    Ok(backend)
}

pub fn imx636_serial(dev: &str) -> Option<Option<&str>> {
    if dev == "imx636" {
        return Some(None);
    }
    dev.strip_prefix("imx636:").map(|s| Some(s).filter(|s| !s.is_empty()))
}

pub fn sensor_geometry(sensor: &str) -> Option<unievent_core::Geometry> {
    match sensor {
        unievent_backend_imx636::SENSOR => Some(unievent_backend_imx636::GEOMETRY),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binning {
    pub geometry: unievent_core::Geometry,
    pub bin: u16,
    pub left: u16,
    pub top: u16,
}

impl Binning {
    pub fn into_view(geometry: unievent_core::Geometry) -> Self {
        let bin = geometry.width.max(geometry.height).div_ceil(VIEW_SIDE).max(1);
        let left = (VIEW_SIDE - geometry.width.div_ceil(bin)) / 2;
        let top = (VIEW_SIDE - geometry.height.div_ceil(bin)) / 2;
        Self { geometry, bin, left, top }
    }

    pub fn shown(&self) -> [u16; 2] {
        [self.geometry.width.div_ceil(self.bin), self.geometry.height.div_ceil(self.bin)]
    }
}

pub enum ViewDecoder {
    Evt21(unievent_evt::Evt21Decoder),
    Evt3 { d: unievent_evt::Evt3Decoder, done: unievent_evidence::DecodeCounters, binning: Binning, loops: Option<u64> },
}

fn evt3_view(geometry: unievent_core::Geometry) -> unievent_evt::Evt3Decoder {
    unievent_evt::Evt3Decoder::new(geometry).with_time_base(unievent_evt::TimeBase::Absolute)
}

impl ViewDecoder {
    pub fn genx320() -> Self {
        Self::Evt21(unievent_evt::Evt21Decoder::new().with_geometry(VIEW_SIDE, VIEW_SIDE).with_time_base(unievent_evt::TimeBase::Absolute))
    }

    pub fn for_contract(c: &unievent_contract::BackendContract<'_>) -> Result<Self, String> {
        let (format, sensor) = (c.acquisition.format, c.identity.sensor);
        match format {
            "EVT21" => Ok(Self::genx320()),
            "EVT3" => {
                let geometry = sensor_geometry(sensor).ok_or_else(|| format!("Studio has no geometry for the {sensor} sensor ({format})"))?;
                Ok(Self::Evt3 { d: evt3_view(geometry), done: Default::default(), binning: Binning::into_view(geometry), loops: None })
            }
            _ => Err(format!("Studio cannot show {format} from the {sensor} sensor")),
        }
    }

    pub fn gap(&mut self) {
        use unievent_evt::Decoder;
        match self {
            Self::Evt21(d) => d.gap(),
            Self::Evt3 { d, done, binning, loops } => {
                done.add(d.counters());
                *d = evt3_view(binning.geometry);
                *loops = None;
            }
        }
    }

    pub fn decode(&mut self, bytes: &[u8], ticks: Option<(u64, u64)>, f: &mut impl FnMut(u16, u16, u8, i64)) {
        self.decode_learning(bytes, ticks, None, None, f)
    }

    /// [`Self::decode`], with Learn noise counting the IMX636's own pixels (the picture's are binned), and `hash`
    /// taking each emitted sensor event in order ([`crate::viewpool::hash_event`]).
    pub fn decode_learning(&mut self, bytes: &[u8], ticks: Option<(u64, u64)>, mut learn: Option<&mut noise::Learner>, mut hash: Option<&mut sha2::Sha256>, f: &mut impl FnMut(u16, u16, u8, i64)) {
        use unievent_evt::Decoder;
        match self {
            Self::Evt21(d) => d.decode(bytes, &mut unievent_core::Each(|x, y, p, t| f(x, y, p, t))),
            Self::Evt3 { d, binning, loops, .. } => {
                if loops.is_none() && d.high_loops().is_none() {
                    *loops = ticks.map(|t| t.0 >> 24);
                }
                let (b, shift) = (*binning, (loops.unwrap_or(0) << 24) as i64);
                d.decode(bytes, &mut unievent_core::Each(|x: u16, y: u16, p, t: i64| {
                    if let Some(l) = learn.as_deref_mut() {
                        l.add(x, y, t + shift);
                    }
                    if let Some(h) = hash.as_deref_mut() {
                        crate::viewpool::hash_event(h, x, y, p, t);
                    }
                    f(x / b.bin + b.left, y / b.bin + b.top, p, t + shift)
                }))
            }
        }
    }

    pub fn pending_bytes(&self) -> usize {
        use unievent_evt::Decoder;
        match self {
            Self::Evt21(d) => d.pending_bytes(),
            Self::Evt3 { d, .. } => d.pending_bytes(),
        }
    }

    pub fn fork(&self) -> Option<(unievent_evt::Evt3Decoder, Binning, Option<u64>)> {
        match self {
            Self::Evt21(_) => None,
            Self::Evt3 { d, binning, loops, .. } => Some((d.clone(), *binning, *loops)),
        }
    }

    pub fn last_time_high_us(&self) -> Option<u64> {
        match self {
            Self::Evt21(d) => d.last_time_high_us(),
            Self::Evt3 { .. } => None,
        }
    }

    pub fn counters(&self) -> unievent_evidence::DecodeCounters {
        use unievent_evt::Decoder;
        match self {
            Self::Evt21(d) => *d.counters(),
            Self::Evt3 { d, done, .. } => {
                let mut c = *done;
                c.add(d.counters());
                c
            }
        }
    }
}

#[derive(Clone, Default)]
struct UsbAccounts {
    overrun_bytes: u64,
    mask_pixels: u32,
}

impl UsbAccounts {
    fn observe(&mut self, p: &unievent_contract::Packet) {
        for e in p.evidence.iter().filter(|e| e.counter == unievent_backend_imx636::OVERRUN_BYTES) {
            self.overrun_bytes = self.overrun_bytes.max(e.value.unwrap_or(0));
        }
    }

    /// The capture's losses; `declared` adds the programmed mask as a declared sensor filter, as `event-vision-sdk capture`
    /// records it (backend-imx636 capture.rs), for the ledger panel.
    fn ledger(&self, declared: bool) -> unievent_evidence::LossLedger {
        use unievent_evidence::{Cause, Count, Declaration, LossRecord, Spans, Stage, Unit};
        let mut l = unievent_evidence::LossLedger::new();
        if declared && self.mask_pixels > 0 {
            let r = LossRecord { stage: Stage::Capture, cause: Cause::IntentionalFilter, frames: 0, packets: 0, words: 0, bytes: 0, events: Count::at_least(Unit::Events, 0), first_offset: None };
            let id = l.witness(r, Spans::default());
            l.declare(id, Declaration::SensorFilter { pixels: self.mask_pixels });
        }
        if self.overrun_bytes > 0 {
            l.record(Stage::Transport, Cause::QueueOverflow, 0, self.overrun_bytes, Count::at_least(Unit::Events, 0), None);
        }
        l
    }
}


/// SDK accounting snapshots share the capture acquisition; view decoding never supplies this ledger.
struct SourceSnapshot {
    accounts: Option<unievent_backend_genx320::Accounts>,
    net: Option<NetAccounts>,
    last_seq: u64,
    observed_mono_us: u64,
    final_snapshot: bool,
    end: Option<(u64, unievent_contract::StreamTail)>,
    announced: Option<u64>,
    usb: Option<UsbAccounts>,
}
struct AccountingBackend<B> {
    inner: B,
    snapshot: Option<fn(&B) -> unievent_backend_genx320::Accounts>,
    latest: Arc<Mutex<Option<SourceSnapshot>>>,
    sh: Arc<Shared>,
    generation: u64,
    next: Instant,
    last_seq: u64,
    end: Option<(u64, unievent_contract::StreamTail)>,
    withheld: unievent_capture::WithheldCounter,
    unnoted: u64,
    acquired: u64,
    net: Option<NetAccounts>,
    usb: Option<UsbAccounts>,
}

#[derive(Clone, Default)]
struct NetAccounts {
    observable: bool,
    not_observed: &'static [&'static str],
    seen: [u64; unievent_backend_net::source::COUNTER_SLOTS],
    gaps: u64,
    gap_packets: u64,
    gap_events: u64,
}
impl NetAccounts {
    fn observe(&mut self, p: &unievent_contract::Packet) {
        use unievent_backend_net::source::{GAP_EVENTS, GAP_PACKETS};
        let mut rise = [0u64; unievent_backend_net::source::COUNTER_SLOTS];
        for e in p.evidence.iter() {
            let (i, v) = (e.counter as usize, e.value.unwrap_or(0));
            if i < self.seen.len() && v > self.seen[i] {
                rise[i] = v - self.seen[i];
                self.seen[i] = v;
            }
        }
        if rise[GAP_PACKETS as usize] > 0 || rise[GAP_EVENTS as usize] > 0 {
            self.gaps += 1;
            self.gap_packets += rise[GAP_PACKETS as usize];
            self.gap_events += rise[GAP_EVENTS as usize];
        }
    }
    fn ledger(&self, declared: bool) -> unievent_evidence::LossLedger {
        use unievent_backend_net::source::{FLOORED, INCONSISTENT, MALFORMED, RAISED, RESTARTED, STALE};
        use unievent_evidence::{Cause, Count, Stage, Unit};
        let mut l = unievent_evidence::LossLedger::new();
        if self.gaps > 0 {
            let events = if self.seen[INCONSISTENT as usize] > 0 { Count::at_least(Unit::Events, 0) } else { Count::exact(Unit::Events, self.gap_events) };
            l.record_packets(Stage::Capture, Cause::SequenceGap, self.gap_packets, events);
        }
        if self.seen[INCONSISTENT as usize] > 0 {
            l.record_packets(Stage::Capture, Cause::CorruptPacket, self.seen[INCONSISTENT as usize], Count::at_least(Unit::Events, 0));
        }
        for (name, i) in [("malformed frames", MALFORMED), ("stale frames", STALE), ("raised timestamps", RAISED), ("floored timestamps", FLOORED), ("frames after a sender restart", RESTARTED)] {
            l.anomaly(Stage::Capture, name, self.seen[i as usize]);
        }
        if declared && !self.observable {
            l.record_packets(Stage::Transport, Cause::Unknown, 0, Count::at_least(Unit::Events, 0));
        }
        l
    }
    fn scope(&self) -> serde_json::Value {
        use unievent_evidence::{Cause, Count, Declaration, LossRecord, Spans, Stage, Unit};
        let mut l = unievent_evidence::LossLedger::new();
        let id = l.witness(LossRecord { stage: Stage::Capture, cause: Cause::Unknown, frames: 0, packets: 0, words: 0, bytes: 0, events: Count::at_least(Unit::Events, 0), first_offset: None }, Spans::default());
        if self.observable {
            l.declare(id, Declaration::SenderScope);
        }
        let witness = if self.observable { "the sender's packet numbering (epoch, seq, first_event) and its end packet" } else { "none" };
        serde_json::json!({"witness": witness, "not_observed": self.not_observed,
            "ledger": serde_json::from_str::<serde_json::Value>(&l.to_json()).expect("scope ledger JSON"), "clean_except_declared": l.is_clean_except_declared(), "declared": l.is_declared(), "ledger_state": l.state().as_str()})
    }
}
impl<B> AccountingBackend<B> {
    fn snapshot(&mut self, final_snapshot: bool) {
        let accounts = self.snapshot.map(|read| read(&self.inner));
        if accounts.is_some() || self.net.is_some() || self.usb.is_some() {
            let announced = accounts.as_ref().and_then(|_| self.withheld.declared_value());
            let s = SourceSnapshot { accounts, net: self.net.clone(), last_seq: self.last_seq, observed_mono_us: self.sh.mono_us(), final_snapshot, end: self.end, announced, usb: self.usb.clone() };
            if final_snapshot {
                *lock(&self.latest) = Some(s);
            } else {
                match self.latest.try_lock() {
                    Ok(mut g) => *g = Some(s),
                    Err(std::sync::TryLockError::Poisoned(p)) => *p.into_inner() = Some(s),
                    Err(std::sync::TryLockError::WouldBlock) => return,
                }
            }
        }
        self.next = Instant::now() + Duration::from_millis(500);
    }
}
impl<B: unievent_backend::Backend<'static>> unievent_backend::Backend<'static> for AccountingBackend<B> {
    fn contract(&self) -> unievent_contract::BackendContract<'static> { self.inner.contract() }
    fn control(&self) -> Arc<dyn unievent_backend::Control> { self.inner.control() }
    fn stop(&mut self) { self.inner.stop(); }
    fn finished(&self) -> bool { self.inner.finished() }
    fn restart(&mut self) -> std::io::Result<()> { self.inner.restart() }
    fn poll(&mut self, deadline: Instant) -> std::io::Result<unievent_backend::Poll<'_>> {
        if Instant::now() >= self.next { self.snapshot(false); }
        let result = self.inner.poll(deadline);
        if let (Some(n), Ok(unievent_backend::Poll::Packet(p))) = (self.net.as_mut(), &result) {
            n.observe(p);
        }
        if let (Some(u), Ok(unievent_backend::Poll::Packet(p))) = (self.usb.as_mut(), &result) {
            u.observe(p);
        }
        if let Ok(unievent_backend::Poll::Packet(p)) = &result {
            self.last_seq = p.seq;
            if let Some(e) = p.evidence.iter().find(|e| e.counter == unievent_backend_genx320::WITHHELD_BYTES) {
                self.withheld.observe(e);
            }
            if let unievent_contract::Record::End { last_committed_seq, tail } = p.record {
                self.end = Some((last_committed_seq, tail));
            }
            if let unievent_contract::Record::RawPacket(b) = p.record {
                if !b.is_empty() {
                    self.unnoted += 1;
                    self.acquired += u64::from(if self.usb.is_some() { crate::state::LanePacket::events_evt3(b) } else { crate::state::LanePacket::events(b) });
                    self.sh.publish_source_events(self.generation, self.acquired);
                }
            }
        }
        if self.unnoted > 0 && self.sh.try_note_camera_packets(self.generation, self.unnoted) {
            self.unnoted = 0;
        }
        result
    }
}
impl<B> Drop for AccountingBackend<B> {
    fn drop(&mut self) {
        if self.unnoted > 0 { self.sh.note_camera_packets(self.generation, self.unnoted); }
        self.snapshot(true);
    }
}

fn publish_accounting(sh: &Shared, generation: u64, source: &Arc<Mutex<Option<SourceSnapshot>>>, h: &unievent_session::Health, terminal: bool, finish_error: Option<String>) {
    publish_accounting_as(sh, generation, source, h, terminal, finish_error, true)
}

#[allow(clippy::too_many_arguments)]
fn publish_accounting_as(sh: &Shared, generation: u64, source: &Arc<Mutex<Option<SourceSnapshot>>>, h: &unievent_session::Health, terminal: bool, finish_error: Option<String>, recorded: bool) {
    use serde_json::json;
    use unievent_session::Tail;
    let source = lock(source);
    let sdk = source.as_ref().and_then(|s| match (&s.accounts, &s.net) {
        (Some(a), _) => {
            let mut ledger = unievent_capture::build_ledger(&a.decoder, &a.acct).0;
            if terminal && s.end.is_some() && s.announced.is_some() {
                unievent_capture::account_withheld(&mut ledger, s.announced, &a.acct, a.acct.host_cleared);
            }
            Some(ledger)
        }
        (None, Some(n)) => Some(n.ledger(false)),
        (None, None) => s.usb.as_ref().map(|u| u.ledger(u.mask_pixels > 0)),
    });
    let declared_uncertain = source.as_ref().and_then(|s| s.net.as_ref()).is_some_and(|n| !n.observable);
    let filter_pixels = source.as_ref().and_then(|s| s.usb.as_ref()).map_or(0, |u| u.mask_pixels);
    let shown = source.as_ref().and_then(|s| s.net.as_ref()).filter(|_| declared_uncertain).map(|n| n.ledger(true))
        .or_else(|| source.as_ref().and_then(|s| s.usb.as_ref()).filter(|_| filter_pixels > 0).map(|u| u.ledger(true)));
    let proven = terminal && source.as_ref().is_some_and(|s| s.final_snapshot && s.end.is_some_and(|(last, tail)|
        last.checked_add(1) == Some(h.last_seq) && h.admitted == h.last_seq
            && match &s.accounts {
                Some(a) => unievent_capture::stopping_tail_proven(tail, s.announced, &a.acct, a.acct.host_cleared),
                None => tail == unievent_contract::StreamTail::Complete,
            }));
    let tail_ok = |t: &Tail| matches!(t, Tail::Complete { .. }) || (proven && *t == Tail::Uncertain { last_committed: h.last_seq - 1 });
    let bounds = sdk.as_ref().map(|l| l.events_lost());
    let source_clean = sdk.as_ref().map(|l| l.is_clean());
    let declared_clean = sdk.as_ref().map(|l| l.is_clean_except_declared());
    let record = h.branches.iter().find(|b| b.name == "record");
    let record_lane = h.lanes.iter().find(|l| l.name == "record");
    let source_failure = matches!(&h.tail, Tail::Uncertain { .. }) && !tail_ok(&h.tail);
    let record_loss = record.is_some_and(|b| b.unwritten > 0 || b.failed.is_some()) || record_lane.is_some_and(|l| l.lost > 0);
    let session_loss = h.source_lost > 0 || h.starved > 0 || h.oversize > 0 || h.bytes_missing > 0 || h.overlaps > 0;
    let declared = sdk.as_ref().map(|l| l.is_declared());
    let source_loss = declared == Some(false);
    let cutoff = source.as_ref().map_or(h.last_seq, |s| s.last_seq);
    let record_clean = !recorded || record.is_some_and(|b| b.unwritten == 0 && b.failed.is_none() && b.written >= cutoff)
        && record_lane.is_some_and(|l| l.lost == 0 && (!terminal || tail_ok(&l.tail)));
    let coverage_valid = source.as_ref().is_some_and(|s| s.last_seq > 0 && s.last_seq <= h.last_seq && (!terminal || s.final_snapshot))
        && !session_loss && !source_failure && finish_error.is_none()
        && (!terminal || tail_ok(&h.stored));
    let state = if session_loss || record_loss || source_loss { "lossy" }
        else if coverage_valid && record_clean && source_clean == Some(true) && bounds.is_some_and(|b| b.hi() == Some(0)) { if declared_uncertain { "declared_uncertain" } else { "clean" } }
        else { "unknown" };
    let health = json!({
        "admitted":h.admitted,"last_seq":h.last_seq,"source_lost":h.source_lost,"starved":h.starved,"oversize":h.oversize,
        "bytes_missing":h.bytes_missing,"overlaps":h.overlaps,"tail":format!("{:?}",h.tail),"stored":format!("{:?}",h.stored),
        "lanes":h.lanes.iter().map(|l|json!({"name":l.name,"delivered":l.delivered,"lost":l.lost,"tail":format!("{:?}",l.tail),"ended":l.ended.as_ref().map(|e|format!("{e:?}")),"cause":l.cause.as_ref().map(|e|format!("{e:?}"))})).collect::<Vec<_>>(),
        "branches":h.branches.iter().map(|b|json!({"name":b.name,"written":b.written,"unwritten":b.unwritten,"failed":b.failed})).collect::<Vec<_>>()
    });
    let total_hi = bounds.and_then(|b| b.hi()).filter(|_| coverage_valid && record_clean && !declared_uncertain);
    let source_ledger = shown.as_ref().or(sdk.as_ref()).map(|l| serde_json::from_str::<serde_json::Value>(&l.to_json()).expect("SDK ledger JSON"));
    let frames = |causes: &[&str]| source_ledger.as_ref().and_then(|v| v["records"].as_array())
        .map_or(0, |r| r.iter().filter(|r| causes.iter().any(|c| r["cause"] == *c)).map(|r| r["frames"].as_u64().unwrap_or(0)).sum::<u64>());
    let (ledger_lost_frames, ledger_coverage_gaps) = (frames(&["SequenceGap", "FrameGap"]), frames(&["CoverageGap"]));
    let value = json!({"generation":generation,"started_mono_us":sh.camera_generation_started_mono_us.load(Relaxed),
        "observed_mono_us":source.as_ref().map_or(sh.mono_us(),|s|s.observed_mono_us),"last_seq":cutoff,
        "terminal":terminal,"finish_error":finish_error,"source_available":source.is_some(),
        "source_scope":"sdk_capture","source_acquisition":sdk.as_ref().map(|l|l.acquisition().get()),
        "source_ledger":source_ledger,
        "declared_uncertain":declared_uncertain,
        "network_scope":source.as_ref().and_then(|s| s.net.as_ref()).map(|n| n.scope()),
        "source_declarations":shown.as_ref().or(sdk.as_ref()).map(|l|l.declaration_records().iter().map(|(id,d)|json!({"incident":id.to_string(),"declaration":format!("{d:?}")})).collect::<Vec<_>>()),
        "sensor_filter_pixels":filter_pixels,
        "source_clean":source_clean,"clean_except_declared":declared_clean,"declared":declared,"ledger_state":sdk.as_ref().map(|l| l.state().as_str()),"stopping_tail_proven":proven,"record_clean":record_clean,"coverage_valid":coverage_valid,
        "source_events_lost":bounds.map(|b|b.lo()).unwrap_or(0),"source_events_lost_hi":bounds.and_then(|b|b.hi()).filter(|_| !declared_uncertain),
        "events_lost":bounds.map(|b|b.lo()).unwrap_or(0),"events_lost_hi":total_hi,"health":health,"state":state});
    let mut l = lock(&sh.ledger);
    if sh.camera_generation.load(Relaxed) != generation { return; }
    // this generation's counts on top of the earlier generations' totals (state.rs LiveBase)
    let base = l.live_base.clone();
    l.source_lost = base.source_lost + h.source_lost;
    l.starved = base.starved + h.starved;
    l.oversize = base.oversize + h.oversize;
    if let Some(b) = record { l.rec_written = base.rec_written + b.written; l.rec_unwritten = base.rec_unwritten + b.unwritten; }
    l.events_lost = base.events_lost + bounds.map(|b|b.lo()).unwrap_or(0);
    l.events_lost_hi = base.events_lost_hi.zip(total_hi).map(|(a, b)| a + b);
    let (lost_frames, coverage_gaps) = (base.lost_frames + ledger_lost_frames, base.coverage_gaps + ledger_coverage_gaps);
    if lost_frames > l.lost_frames || coverage_gaps > l.coverage_gaps {
        l.last_loss_utc = Some(crate::engine::now_utc());
    }
    l.lost_frames = l.lost_frames.max(lost_frames);
    l.coverage_gaps = l.coverage_gaps.max(coverage_gaps);
    l.live_accounting = Some(value.clone());
    if terminal {
        let mut receipt = crate::ownership::identity().value.clone();
        receipt["t"] = json!("studio_live_terminal");
        receipt["accounting"] = value.clone();
        eprintln!("{receipt}");
        crate::ownership::audit("terminal_accounting", json!({"accounting":value}));
    }
}

#[allow(clippy::too_many_arguments)]
fn once_backend<B: unievent_backend::Backend<'static> + Send + 'static>(sh: &Arc<Shared>, clips: &Arc<Clips>, trig: &Arc<Mutex<Trigger>>, r: &mut Renderer, nb: &mut noise::Bufs, backend: B, restarts: u64, hardware: bool) -> Result<String, String> {
    once_accounted_backend(sh, clips, trig, r, nb, backend, restarts, hardware, None)
}

#[allow(clippy::too_many_arguments)]
fn once_net(sh: &Arc<Shared>, clips: &Arc<Clips>, trig: &Arc<Mutex<Trigger>>, r: &mut Renderer, nb: &mut noise::Bufs, backend: unievent_backend_net::NetSource, restarts: u64) -> Result<String, String> {
    let net = NetAccounts { observable: backend.loss_observable(), not_observed: unievent_backend::Backend::contract(&backend).observation.blind_spots, ..Default::default() };
    once_sourced(sh, clips, trig, r, nb, backend, restarts, false, None, Some(net), View::Genx320)
}

#[allow(clippy::too_many_arguments)]
fn once_accounted_backend<B: unievent_backend::Backend<'static> + Send + 'static>(sh: &Arc<Shared>, clips: &Arc<Clips>, trig: &Arc<Mutex<Trigger>>, r: &mut Renderer, nb: &mut noise::Bufs, backend: B, restarts: u64, hardware: bool, snapshot: Option<fn(&B) -> unievent_backend_genx320::Accounts>) -> Result<String, String> {
    once_sourced(sh, clips, trig, r, nb, backend, restarts, hardware, snapshot, None, View::Genx320)
}

#[allow(clippy::too_many_arguments)]
/// Streams an opened IMX636; its settings are declared once this start's generation and counters exist.
#[allow(clippy::too_many_arguments)]
pub fn imx636_stream<L: unievent_backend_imx636::Link + 'static>(sh: &Arc<Shared>, clips: &Arc<Clips>, trig: &Arc<Mutex<Trigger>>, r: &mut Renderer, nb: &mut noise::Bufs, backend: unievent_backend_imx636::Imx636<L>, restarts: u64) -> Result<String, String> {
    *lock(&sh.imx636_next) = Some(backend.controls());
    let r = once_view(sh, clips, trig, r, nb, backend, restarts, View::Imx636);
    lock(&sh.imx636_next).take();
    crate::imx636::stopped(sh);
    r
}

fn once_view<B: unievent_backend::Backend<'static> + Send + 'static>(sh: &Arc<Shared>, clips: &Arc<Clips>, trig: &Arc<Mutex<Trigger>>, r: &mut Renderer, nb: &mut noise::Bufs, backend: B, restarts: u64, view: View) -> Result<String, String> {
    once_sourced(sh, clips, trig, r, nb, backend, restarts, false, None, None, view)
}

#[allow(clippy::too_many_arguments)]
fn once_sourced<B: unievent_backend::Backend<'static> + Send + 'static>(sh: &Arc<Shared>, clips: &Arc<Clips>, trig: &Arc<Mutex<Trigger>>, r: &mut Renderer, nb: &mut noise::Bufs, backend: B, restarts: u64, hardware: bool, snapshot: Option<fn(&B) -> unievent_backend_genx320::Accounts>, net: Option<NetAccounts>, view: View) -> Result<String, String> {
    use crate::engine::now_utc;
    use crate::ring::RingRecorder;
    use unievent_backend::{Backend, Discontinuity, Follow};
    use unievent_backend_genx320::{SEQUENCE_GAP, TIME_BASE_BREAKS};
    use unievent_contract::Record;
    use unievent_session::{Builder, Config, Item, LostBy, RecvError};
    let gen = restarts + 1;
    sh.begin_camera_generation(gen);
    let source_accounts = Arc::new(Mutex::new(None));
    let backend = AccountingBackend { inner: backend, snapshot, latest: source_accounts.clone(), sh: sh.clone(), generation: gen, next: Instant::now(), last_seq: 0, end: None, withheld: Default::default(), unnoted: 0, acquired: 0, net, usb: (view == View::Imx636).then(|| UsbAccounts { mask_pixels: lock(&sh.noise).imx636_held.len() as u32, ..Default::default() }) };
    let backend = crate::perf::Backend { inner: backend, t0: sh.t0 };
    let control = backend.control();
    let contract = backend.contract();
    let mut decoder = match view {
        View::Genx320 => ViewDecoder::genx320(),
        View::Imx636 => ViewDecoder::for_contract(&contract)?,
    };
    if let ViewDecoder::Evt3 { binning, .. } = &decoder {
        let (sensor, b) = (contract.identity.sensor, *binning);
        sh.set_source(|s| {
            s.sensor = Some(crate::state::SensorInfo { name: sensor.into(), format: contract.acquisition.format.into(), geometry: [b.geometry.width, b.geometry.height], bin: b.bin, shown: b.shown() });
        });
    }
    *lock(&sh.contract) = Some(contract);
    let cfg = Config { slots: SLOTS, slot_bytes: 1 << 16, max_bytes: 1 << 16, ..Config::default() };
    let mut builder = Builder::new(cfg).map_err(|e| format!("session: {e:?}"))?;
    let lane = builder.subscribe("view", VIEW_LANE).map_err(|e| format!("session: {e:?}"))?;
    // the ledger lane: every packet, counted apart from the recorder, the ring and the writer (state.rs `LanePacket`)
    let ledger = builder.subscribe("ledger", LEDGER_LANE).map_err(|e| format!("session: {e:?}"))?;
    // STC transactions and their Config records are matched within this camera start (sensor.rs TxLog)
    lock(&sh.tx_log).camera(gen);
    let recorded = view == View::Genx320;
    if recorded {
        let rec = RingRecorder { ring: sh.ring.clone(), gen, t0: sh.t0 };
        builder.record("record", RECORD_LANE, Box::new(rec)).map_err(|e| format!("session: {e:?}"))?;
    }
    let evt3 = view == View::Imx636;
    let raw_record = std::env::var_os("STUDIO_IMX636_RECORD").filter(|_| evt3).map(|p| std::path::PathBuf::from(format!("{}_g{gen}.raw", p.to_string_lossy())));
    let mut on_disk = None;
    if let Some(path) = raw_record.as_ref() {
        let rec = crate::viewpool::RawFile::create(path, sh.t0, &sh.raw_drains).map_err(|e| format!("{}: {e}", path.display()))?;
        on_disk = Some(rec.pending());
        builder.record("record", RECORD_LANE, Box::new(rec)).map_err(|e| format!("session: {e:?}"))?;
    }
    let disk_health = |h: &unievent_session::Health| on_disk.as_ref().map_or_else(|| h.clone(), |p| crate::viewpool::recorded_health(h, p));
    let accounted = recorded || raw_record.is_some();
    let session = builder.start(backend);
    *lock(&sh.slot_meter) = Some((session.slot_memory(), session.slot_ceiling()));
    *lock(&sh.control) = Some(control);
    sh.last_seq.store(0, Relaxed);
    sh.newest_sensor_us.store(0, Relaxed);
    crate::sensor::camera_changed(sh, gen, hardware);
    // nothing written to the sensor is known to hold from this camera start on: clips start from this note
    sh.sensor_note();
    // Private to this Session: a finishing ledger from an older camera must not age this view, nor confirm a change.
    let observed_seq = if evt3 { crate::imx636::ledger_cursor(sh) } else { Arc::new(std::sync::atomic::AtomicU64::new(0)) };
    if let Some(ctl) = lock(&sh.imx636_next).take() {
        crate::imx636::started(sh, ctl);
    }
    sh.noise_changed();
    {
        let sh2 = sh.clone();
        let observed_seq = observed_seq.clone();
        std::thread::Builder::new().name("ledger".into()).spawn(move || {
            loop {
                match ledger.recv(Duration::from_millis(200)) {
                    Ok(Item::Packet(d)) => d.with(|p| {
                        match p.record {
                            Record::RawPacket(b) => {
                                let (events, hash) = if evt3 { crate::state::LanePacket::digest_evt3(b) } else { crate::state::LanePacket::digest(b) };
                                let mut l = lock(&sh2.lane);
                                if l.len() >= crate::state::LANE_KEEP {
                                    l.pop_front();
                                }
                                l.push_back(crate::state::LanePacket { gen, seq: p.seq, events, hash });
                            }
                            // every Config record answers one STC transaction; this lane loses none silently
                            Record::Config(c) => {
                                let outcome = format!("{:?}", c.outcome).to_lowercase();
                                {
                                    let mut s = lock(&sh2.sensor);
                                    s.effective = Some(String::from_utf8_lossy(c.effective).into_owned());
                                    s.message = Some(format!("Sensor reported {:?} for {}", c.outcome, String::from_utf8_lossy(c.requested)));
                                }
                                lock(&sh2.tx_log).record(gen, c.requested, &outcome);
                                sh2.sensor_q.poke();
                            }
                            _ => {}
                        }
                        sh2.last_seq.fetch_max(p.seq, Relaxed);
                        observed_seq.fetch_max(p.seq, Relaxed);
                    }),
                    // a gap this lane declares may have taken a Config record: the STC transactions it could have
                    // answered become unknown and settle before the setting is written again
                    Ok(Item::Lost { .. }) | Ok(Item::Uncertain { .. }) => {
                        if lock(&sh2.tx_log).gap(gen) {
                            sh2.sensor_q.poke();
                        }
                    }
                    // positions a later cumulative record covers lose nothing; a missed record may have been a Config
                    Ok(Item::Skipped { lost, .. }) if lost > 0 => {
                        if lock(&sh2.tx_log).gap(gen) {
                            sh2.sensor_q.poke();
                        }
                    }
                    Ok(Item::Ended(_)) | Err(RecvError::Closed) => break,
                    _ => {}
                }
            }
        }).map_err(|e| format!("ledger lane: {e}"))?;
    }
    // biases and ERC, STC, the hot-pixel mask, anti-flicker: the sensor lost them all when it powered down; the
    // sensor owner writes them (a newer start replaces an older one it has not begun)
    if hardware { crate::sensor::camera_started(sh); }
    r.clear();
    lock(&trig).relearn();
    // the view lane's noise filter: built for the mask in force, rebuilt when it changes (`vf` borrows `nb`)
    let mut nf = noise::Follow::read(sh);
    nf.gen = 0;
    let mut motion = MotionCounts::new(320, 320);
    motion.set_skip(nf.saved.clone());
    nb.set_mask(nf.mask.as_deref());
    let mut base = unievent_filter_k::Counts::default();
    let mut vf = noise::View::new(&mut nb.state, &nb.mask, nf.mode, base).ok();
    let mut learner: Option<noise::Learner> = None;
    let mut clock = Clock { newest: true, ..Clock::default() };
    let mut overrun_seen = 0u64;
    let mut follow = Follow::default();
    let mut clock_id = ClockId::default();
    let mut first = true;
    let (lf0, tb0) = {
        let mut l = lock(&sh.ledger);
        l.lost_frames_boot = 0;
        l.time_breaks_boot = 0;
        (l.lost_frames, l.time_breaks)
    };
    let (fd0, fm0, fu0) = {
        let l = lock(&sh.ledger);
        (l.filtered_display, l.filter_masked, l.filter_unsupported)
    };
    let mut last_health = Instant::now();
    let mut bin = Bin::default();
    let mut bin_start = Instant::now();
    let mut fps_n = 0u32;
    let mut fps_t = Instant::now();
    let mut next = Instant::now();
    let mut newest_hi = i64::MIN;
    // the clock epoch: one more at each time-base restart (a Learn noise span belongs to one)
    let mut epoch = 0u64;
    let mut t_arr = 0u64;
    let mut packets = 0u64;
    let mut last_frame = None;
    let mut last_packet = Instant::now();
    // Learn noise is dropped, never finished, when the lane it counts lost packets or the sensor clock restarted
    let mut learn_broken: Option<&'static str> = None;
    let mut fast_forwarding = false;
    let mut pool = if evt3 { Some(crate::viewpool::Pool::new(crate::viewpool::WORKERS, nf.mode, nf.mask.clone(), sh.view_worker_delay_us.clone())?) } else { None };
    let mut pic: Option<(unievent_filter_k::Counts, Option<u32>)> = None;
    let mut merged_hi = i64::MIN;
    let mut tally = Tally::default();
    tally.dump = std::env::var_os("STUDIO_IMX636_PACKET_DUMP").filter(|_| evt3).and_then(|p| std::fs::File::create(format!("{}_g{gen}.tsv", p.to_string_lossy())).ok()).map(std::io::BufWriter::new);
    let mut stopping: Option<Instant> = None;
    let mut gap_shown: Option<Instant> = None;
    let mut shown = Shown { dump: std::env::var_os("STUDIO_IMX636_AGE_DUMP").filter(|_| evt3).and_then(|p| std::fs::File::create(format!("{}_g{gen}.tsv", p.to_string_lossy())).ok()).map(std::io::BufWriter::new), ..Shown::default() };
    macro_rules! drain {
        ($block:expr) => {
            drain(&mut pool, $block, sh, gen, &mut bin, &mut r.acc, &mut pic, &mut merged_hi, &mut tally, &mut shown)
        };
    }
    macro_rules! pool_ctl {
        ($c:expr) => {
            if let Some(pl) = pool.as_mut() {
                pl.ctl($c);
            }
        };
    }
    // after a declared gap the picture starts again from nothing and carries the gap mark
    macro_rules! gap_reset {
        () => {
            if evt3 {
                r.clear();
                gap_shown = Some(Instant::now() + GAP_MARK);
            }
        };
    }
    let ended = 'stream: loop {
        if sh.camera_stop.load(std::sync::atomic::Ordering::Acquire) {
            if !evt3 || stopping.is_some_and(|s| s.elapsed() >= STOP_DRAIN) { break "Studio shutdown requested".into(); }
            if stopping.is_none() {
                session.stop();
                stopping = Some(Instant::now());
            }
        }
        let now = Instant::now();
        let wait = next.saturating_duration_since(now).min(Duration::from_millis(4));
        let recv_at = crate::perf::start();
        let mut item = lane.recv(wait);
        crate::perf::finish("view_lane_recv_including_wait", recv_at);
        // a new noise choice or mask: a new filter for a new mask, a new mode on the same one; Learn noise begins
        if sh.noise_gen.load(Relaxed) != nf.gen {
            drain!(true);
            let next_nf = noise::Follow::read(sh);
            let (shown, acc) = (&mut bin.shown, &mut r.acc);
            let mut out = |x, y, p, t| {
                acc.push(x, y, p, t);
                *shown += 1;
            };
            if nf.mask_changed(&next_nf) {
                if let Some(v) = vf.as_mut() {
                    v.flush(&mut out);
                    base = v.counts();
                }
                drop(vf);
                nb.set_mask(next_nf.mask.as_deref());
                vf = noise::View::new(&mut nb.state, &nb.mask, next_nf.mode, base).ok();
            } else if let Some(v) = vf.as_mut() {
                v.set_mode(next_nf.mode, &mut out);
            }
            // the motion trigger counts the sensor's events, never the picture's: a noise choice leaves it alone
            motion.set_skip(next_nf.saved.clone());
            pool_ctl!(crate::viewpool::Ctl::Config(next_nf.mode, next_nf.mask.clone()));
            nf = next_nf;
            // the IMX636 mask is programmed at the camera start only: Learn noise counts with it on, from the newest
            // packet, and a newly learned mask starts the camera again
            if evt3 {
                let mut n = lock(&sh.noise);
                if std::mem::take(&mut n.imx636_restart) {
                    break 'stream IMX636_MASK_RESTART.into();
                }
                if let Some(l) = n.learn.as_mut().filter(|l| l.phase == "clearing") {
                    l.phase = "counting";
                    l.boundary = Some((gen, sh.last_seq.load(Relaxed)));
                }
            }
            // counting starts after the sensor confirmed the mask off, in this camera start (sensor.rs record_mask)
            let counting = lock(&sh.noise).learn.as_ref().filter(|l| l.phase == "counting").and_then(|l| l.boundary.map(|b| (l.id, b)));
            match counting {
                Some((id, (cam, seq))) if cam == gen && learner.as_ref().is_none_or(|l| l.id != id) => {
                    let l = noise::Learner::armed(id, cam, seq);
                    learner = Some(if evt3 { l.sized(unievent_backend_imx636::protocol::WIDTH as usize, unievent_backend_imx636::protocol::HEIGHT as usize) } else { l });
                    learn_broken = None;
                }
                Some(_) => {}
                None => learner = None,
            }
        }
        let drain_started = Instant::now();
        let mut batch_items = 0usize;
        loop {
        match item {
            Ok(Item::Packet(d)) => {
                let wall = sh.mono_us();
                let arrived = d.arrived;
                last_packet = Instant::now();
                let mut delivered_raw = false;
                d.with(|p| {
                    crate::perf::gauge("view_seq", p.seq as i64);
                    // a new explicit clock epoch: a new time base, and Learn ends, before any byte of this packet is
                    // decoded or counted
                    if clock_id.restarts(&p) && !first {
                        drain!(true);
                        pool_ctl!(crate::viewpool::Ctl::Reset);
                        merged_hi = i64::MIN;
                        shown.clear();
                        r.clear();
                        motion.clear();
                        if let Some(v) = vf.as_mut() {
                            v.reset();
                        }
                        epoch += 1;
                        if let Some(why) = learner.as_mut().and_then(|l| l.evidence(epoch, false, 0)) {
                            learn_broken = Some(why);
                        }
                        decoder.gap();
                        tally.reset(p.seq);
                        clock.reset();
                        first = true;
                    }
                    if follow.before(&p) != Discontinuity::None {
                        decoder.gap();
                        tally.reset(p.seq);
                    }
                    // frames the packet reports lost end a Learn noise span before its events count; frames decoded from
                    // a cleared time base (several a second live) are counted for its result
                    let (mut lost, mut resynced) = (false, 0u64);
                    {
                        let mut l = lock(&sh.ledger);
                        for ev in p.evidence.iter() {
                            let v = ev.value.unwrap_or(0);
                            if evt3 && ev.counter == unievent_backend_imx636::OVERRUN_BYTES {
                                if v > overrun_seen {
                                    overrun_seen = v;
                                    l.last_loss_utc = Some(now_utc());
                                    lost = true;
                                }
                            } else if ev.counter == SEQUENCE_GAP && v > l.lost_frames_boot {
                                l.lost_frames_boot = v;
                                l.lost_frames = l.lost_frames.max(lf0 + v);
                                l.last_loss_utc = Some(now_utc());
                                lost = true;
                            } else if ev.counter == TIME_BASE_BREAKS && v > l.time_breaks_boot {
                                resynced += v - l.time_breaks_boot;
                                l.time_breaks_boot = v;
                                l.time_breaks = tb0 + v;
                            }
                        }
                    }
                    if let Some(why) = learner.as_mut().and_then(|l| l.evidence(epoch, lost, resynced)) {
                        learn_broken = Some(why);
                    }
                    // the span starts at the first RAW packet with sensor time after the confirmed boundary
                    let raw = matches!(p.record, Record::RawPacket(_));
                    if let Some(l) = learner.as_mut().filter(|_| learn_broken.is_none()) {
                        if l.begin(p.seq, raw, p.ticks.map(|t| t.0 as i64), epoch) {
                            if let Some(x) = lock(&sh.noise).learn.as_mut().filter(|x| x.id == l.id) {
                                x.span = Some((l.from, l.to));
                            }
                        }
                    }
                    match p.record {
                        Record::RawPacket(bytes) => {
                            // The independent ledger observes capture even when the expensive picture consumer
                            // cannot decode every packet. Do not spend its next budget decoding an old queue.
                            let behind = observed_seq.load(Relaxed).saturating_sub(p.seq);
                            let measured = learner.is_none() && pool.is_some();
                            let full = measured && pool.as_ref().is_some_and(|pl| pl.full());
                            let stale = Instant::now().saturating_duration_since(arrived) > crate::viewpool::MAX_PICTURE_AGE / 2;
                            let backlog = full || (measured && shown.age > crate::viewpool::MAX_PICTURE_AGE && (stale || pool.as_ref().is_some_and(|pl| !pl.idle())));
                            if let Some(pl) = pool.as_ref() {
                                crate::perf::gauge("view_pool_outstanding", pl.outstanding() as i64);
                            }
                            if backlog || (!measured && behind > view_fresh_packets()) {
                                lock(&sh.ledger).view_thinned += 1;
                                crate::perf::count("view_packets_dropped", 1);
                                crate::perf::count(if full { "view_packets_thinned_queue_full" } else if backlog { "view_packets_thinned_for_picture_age" } else { "view_packets_replaced_for_freshness" }, 1);
                                if learner.is_some() { learn_broken = Some("the picture lane skipped old packets while it counted"); }
                                if !fast_forwarding {
                                    if measured {
                                        pool_ctl!(crate::viewpool::Ctl::Gap);
                                    } else {
                                        drain!(true);
                                        pool_ctl!(crate::viewpool::Ctl::Gap);
                                        if let Some(v) = vf.as_mut() { v.gap(); }
                                        gap_reset!();
                                    }
                                    fast_forwarding = true;
                                }
                                let (carry_in, mut n) = (decoder.pending_bytes(), 0u64);
                                decoder.decode(bytes, p.ticks.map(|t| (t.0, t.1)), &mut |_, _, _, _| n += 1);
                                tally.thinned(p.seq, n, (carry_in, decoder.pending_bytes()));
                                return;
                            }
                            fast_forwarding = false;
                            crate::perf::gauge("view_packets_behind", behind as i64);
                            delivered_raw = !bytes.is_empty();
                            packets += 1;
                            bin.bytes += bytes.len() as u64;
                            t_arr = wall;
                            // the sensor clock restarted inside a camera start (no epoch announces it): the packet's
                            // own span says so before its bytes are decoded
                            if let Some((_, hi)) = p.ticks.filter(|_| !first) {
                                if (hi as i64) < newest_hi - 1_000_000 {
                                    drain!(true);
                                    pool_ctl!(crate::viewpool::Ctl::Reset);
                                    merged_hi = i64::MIN;
                                    shown.clear();
                                    epoch += 1;
                                    if let Some(why) = learner.as_mut().and_then(|l| l.evidence(epoch, false, 0)) {
                                        learn_broken = Some(why);
                                    }
                                    r.clear();
                                    motion.clear();
                                    if let Some(v) = vf.as_mut() {
                                        v.reset();
                                    }
                                    clock.reset();
                                    first = true;
                                }
                            }
                            let learner_free = learner.is_none();
                            let (acc, b, lr, mc, v) = (&mut r.acc, &mut bin, &mut learner, &mut motion, &mut vf);
                            // the IMX636's Learn noise counts the sensor's pixels in the decoder, the picture's never
                            let mut binned = None;
                            let (lr, ls) = if evt3 { (&mut binned, lr.as_mut()) } else { (lr, None) };
                            let parallel = learner_free && pool.is_some();
                            if parallel {
                                let decode_at = crate::perf::start();
                                if let Some((fork, binning, loops)) = decoder.fork() {
                                    let ticks = p.ticks.map(|t| (t.0, t.1));
                                    decoder.decode(bytes, ticks, &mut |_, _, _, _| {});
                                    if let Some(pl) = pool.as_mut() {
                                        pl.submit(crate::viewpool::Job { fork, binning, loops, bytes: bytes.to_vec(), ticks, seq: p.seq, arrived });
                                    }
                                }
                                crate::perf::finish("view_dispatch_decode", decode_at);
                            } else {
                            drain(&mut pool, true, sh, gen, b, acc, &mut pic, &mut merged_hi, &mut tally, &mut shown);
                            let decode_at = crate::perf::start();
                            let before = b.ev;
                            let unplaced = decoder.counters().events_before_base;
                            let (mut hook_ns, mut hook_samples) = (0u64, 0u64);
                            let (carry_in, mut eh) = (decoder.pending_bytes(), <sha2::Sha256 as sha2::Digest>::new());
                            let hash = evt3.then_some(&mut eh);
                            if crate::perf::enabled() {
                                decoder.decode_learning(bytes, p.ticks.map(|t| (t.0, t.1)), ls, hash, &mut |x, y, pol, t| {
                                    // Sample 1/1024 callbacks; keep timing and aggregation out of the common event path.
                                    if b.ev & 1023 == 0 {
                                        let at = Instant::now();
                                        sensor_event(x, y, pol, t, b, mc, lr, v.as_mut(), acc);
                                        hook_ns += at.elapsed().as_nanos() as u64;
                                        hook_samples += 1;
                                    } else {
                                        sensor_event(x, y, pol, t, b, mc, lr, v.as_mut(), acc);
                                    }
                                });
                            } else {
                                decoder.decode_learning(bytes, p.ticks.map(|t| (t.0, t.1)), ls, hash, &mut |x, y, pol, t| sensor_event(x, y, pol, t, b, mc, lr, v.as_mut(), acc));
                            }
                            crate::perf::finish("view_decode_including_event_hook", decode_at);
                            if evt3 {
                                use sha2::Digest;
                                tally.decoded(p.seq, 'S', b.ev - before, &eh.finalize().into(), (carry_in, decoder.pending_bytes()));
                                let unplaced = decoder.counters().events_before_base - unplaced;
                                if unplaced > 0 {
                                    tally.unplaced.push((p.seq, unplaced));
                                }
                            }
                            sh.note_camera_events(gen, b.ev - before);
                            crate::perf::count("decoded_events", b.ev - before);
                            crate::perf::count("event_hook_sample_ns", hook_ns);
                            crate::perf::count("event_hook_samples", hook_samples);
                            let flush_at = crate::perf::start();
                            if let Some(v) = v.as_mut() {
                                v.flush(&mut |x, y, p, t| {
                                    acc.push(x, y, p, t);
                                    b.shown += 1;
                                });
                            }
                            crate::perf::finish("filter_flush", flush_at);
                            }
                            let hi = p.ticks.map(|t| t.1 as i64).or_else(|| decoder.last_time_high_us().map(|t| t as i64));
                            if let Some(hi) = hi {
                                if first || hi < newest_hi - 1_000_000 {
                                    // the first data, or the sensor clock restarted: a new time base
                                    if !first {
                                        drain!(true);
                                        pool_ctl!(crate::viewpool::Ctl::Reset);
                                        merged_hi = i64::MIN;
                                        shown.clear();
                                        r.clear();
                                        motion.clear();
                                        if let Some(v) = vf.as_mut() {
                                            v.reset();
                                        }
                                        epoch += 1;
                                        if let Some(why) = learner.as_mut().and_then(|l| l.evidence(epoch, false, 0)) {
                                            learn_broken = Some(why);
                                        }
                                    }
                                    clock.reset();
                                    first = false;
                                    newest_hi = hi;
                                }
                                if !parallel {
                                    shown.drawn(hi, arrived);
                                }
                                // never back within one time base, so the display time never passes the newest data
                                newest_hi = newest_hi.max(hi);
                                sh.newest_sensor_us.store(newest_hi, Relaxed);
                                clock.sample(wall, hi);
                                crate::perf::gauge("view_sensor_us", hi);
                                crate::perf::gauge("view_mono_us", wall as i64);
                            }
                        }
                        _ => {}
                    }
                });
                drain!(false);
                if delivered_raw && lock(&sh.source).state != "streaming" {
                    sh.set_source(|s| {
                        s.state = "streaming".into();
                        s.message = None;
                    });
                }
            }
            Ok(Item::Lost { first: a, last: b, by }) => {
                if learner.is_some() {
                    learn_broken = Some("the picture lane dropped packets while it counted");
                }
                tally.skip(a, b);
                let mut l = lock(&sh.ledger);
                match by {
                    LostBy::Source => l.last_loss_utc = Some(now_utc()),
                    LostBy::Lane => { l.view_thinned += b - a + 1; crate::perf::count("view_packets_dropped", b - a + 1); },
                }
                drop(l);
                drain!(true);
                pool_ctl!(crate::viewpool::Ctl::Gap);
                decoder.gap();
                tally.reset(b + 1);
                gap_reset!();
                if let Some(v) = vf.as_mut() {
                    v.gap();
                }
            }
            // a viewer's omitted positions: `lost` of them were records (picture thinning, never data loss), the rest
            // progress that a later cumulative record covers
            Ok(Item::Skipped { first, last, lost }) => {
                if lost > 0 {
                    tally.skip(first, last);
                    if learner.is_some() {
                        learn_broken = Some("the picture lane dropped packets while it counted");
                    }
                    lock(&sh.ledger).view_thinned += lost;
                    crate::perf::count("view_packets_dropped", lost);
                    drain!(true);
                    pool_ctl!(crate::viewpool::Ctl::Gap);
                    decoder.gap();
                    tally.reset(last + 1);
                    gap_reset!();
                    if let Some(v) = vf.as_mut() {
                        v.gap();
                    }
                }
            }
            Ok(Item::Uncertain { after }) => {
                tally.uncertain_after = Some(after);
                if learner.is_some() {
                    learn_broken = Some("the camera reported a gap while it counted");
                }
                let mut l = lock(&sh.ledger);
                l.uncertain += 1;
                l.last_loss_utc = Some(now_utc());
                drop(l);
                drain!(true);
                pool_ctl!(crate::viewpool::Ctl::Gap);
                decoder.gap();
                tally.reset(after + 1);
                gap_reset!();
                if let Some(v) = vf.as_mut() {
                    v.gap();
                }
            }
            Ok(Item::Ended(_)) if stopping.is_some() => break 'stream "Studio shutdown requested".into(),
            Ok(Item::Ended(why)) => break 'stream format!("{why:?}"),
            Err(RecvError::Timeout) => {
                // the GenX320 sends time words even from a still scene: 5 s of nothing is a stalled stream
                if last_packet.elapsed() >= Duration::from_secs(5) {
                    break 'stream "no data from the camera for 5 s".into();
                }
            }
            Err(_) => break 'stream "closed".into(),
        }
        batch_items += 1;
        if batch_items >= VIEW_BATCH || drain_started.elapsed() >= VIEW_DRAIN {
            break;
        }
        // Loss and skipped positions also need draining; rendering after each can starve RAW packets.
        match lane.recv(Duration::ZERO) {
            Err(RecvError::Timeout) => break,
            next_item => item = next_item,
        }
        }
        crate::perf::count("view_items_consumed", batch_items as u64);
        crate::perf::count("view_batches", 1);
        crate::perf::observe("view_batch", drain_started.elapsed().as_micros() as u64);
        // the sensor owner was given up on (sensor.rs run_owner): close the device and start the camera again
        if sh.restart_camera.swap(false, Relaxed) {
            break "the sensor stopped responding".into();
        }
        if let Some(why) = learn_broken.take() {
            if let Some(l) = learner.take() {
                {
                    let mut n = lock(&sh.noise);
                    if n.learn.as_ref().is_some_and(|x| x.id == l.id) {
                        n.learn = None;
                        n.want_changed();
                        n.result = Some(serde_json::json!({ "ok": false, "message": format!("Learn noise stopped: {why}. Nothing changed; try again.") }));
                    }
                }
                sh.noise_changed();
                crate::sensor::request(sh);
            }
        }
        let now = Instant::now();
        if now >= next {
            drain!(false);
            if std::mem::take(&mut shown.gap) && evt3 {
                gap_shown = Some(now + GAP_MARK);
            }
            let newest_hi = if pool.as_ref().is_some_and(|p| !p.idle()) { merged_hi.min(newest_hi) } else { newest_hi };
            let c = *lock(&sh.cfg);
            let period = c.period_us();
            let sched = next.saturating_duration_since(sh.t0).as_micros() as u64;
            next += Duration::from_micros(period as u64);
            if now > next + Duration::from_micros(2 * period as u64) {
                next = now + Duration::from_micros(period as u64);
            }
            let shown_newest = if clock.newest { shown_time(r.acc.newest, newest_hi) } else { newest_hi };
            if let Some((t, step)) = clock.t(sched, shown_newest, period).filter(|_| newest_hi != i64::MIN) {
                if sh.player_active.load(Relaxed) {
                    // the player draws the main view; keep the per-pixel state current for the way back
                    r.advance(t);
                    last_frame = None;
                } else {
                    let flags = if step == period { 0 } else { crate::player::FLAG_CLOCK };
                    let flags = flags | if gap_shown.is_some_and(|u| now < u) { crate::player::FLAG_GAP } else { 0 };
                    let slow = sh.view_render_delay_us.load(Relaxed);
                    if slow > 0 {
                        std::thread::sleep(Duration::from_micros(slow));
                    }
                    let f = crate::player::render_frame(sh, r, &c, t, step, "live", false, t_arr, flags, false);
                    if evt3 {
                        let at = Instant::now();
                        shown.handed(f.seq, t, at, lock(&sh.ledger).view_thinned);
                        if let Some(pl) = pool.as_ref() {
                            pl.thin_before((shown.age > crate::viewpool::MAX_PICTURE_AGE).then(|| at - crate::viewpool::MAX_PICTURE_AGE / 2));
                        }
                    }
                    last_frame = Some(f);
                    bin.frames += 1;
                    fps_n += 1;
                }
                crate::perf::gauge("display_sensor_us", t);
                crate::perf::gauge("display_newest_lag_us", newest_hi - t);
                let mut ls = lock(&sh.live_stats);
                ls.t_newest_us = newest_hi;
                ls.t_display_us = t;
                ls.delay_ms = (newest_hi - t) as f64 / 1000.0;
                ls.packets = packets;
            }
            let want = recorded && {
                let mut tg = lock(trig);
                tg.tick(sh, clips, &mut motion, newest_hi, last_frame.as_ref());
                tg.take_want()
            };
            if want {
                // the trigger's peak while the player owns the view: a live picture drawn for it alone
                let f = crate::player::still_frame(r, &c, clock.last_t);
                lock(trig).give_frame(f, sh, clips);
            }
            if let Some(l) = learner.as_ref().filter(|l| l.started() && l.epoch == epoch) {
                let done = newest_hi > l.to;
                let progress = l.progress(newest_hi);
                if let Some(x) = lock(&sh.noise).learn.as_mut().filter(|x| x.id == l.id) {
                    x.progress = progress;
                    if done {
                        x.phase = "computing";
                    }
                }
                if done {
                    let l = learner.take().expect("learner");
                    let sh2 = sh.clone();
                    std::thread::spawn(move || if evt3 { noise::finish_imx636(&sh2, l) } else { noise::finish(&sh2, l) });
                }
            }
        }
        if now.duration_since(bin_start) >= Duration::from_millis(100) {
            let dt = now.duration_since(bin_start).as_secs_f64();
            bin_start = now;
            let mut ls = lock(&sh.live_stats);
            ls.ev_s = (bin.ev as f64 / dt) as u64;
            ls.on_s = (bin.on as f64 / dt) as u64;
            ls.shown_s = (bin.shown as f64 / dt) as u64;
            ls.bw_mbps = bin.bytes as f64 * 8.0 / dt / 1e6;
            ls.events_total += bin.ev;
            ls.shown_total += bin.shown;
            if now.duration_since(fps_t) >= Duration::from_secs(1) {
                ls.render_fps = (fps_n as f64 / now.duration_since(fps_t).as_secs_f64()).round() as u32;
                fps_n = 0;
                fps_t = now;
            }
            drop(ls);
            if let Some(v) = vf.as_ref() {
                let c = pic.map_or_else(|| v.counts(), |p| p.0);
                {
                    let mut l = lock(&sh.ledger);
                    l.filtered_display = fd0 + c.excluded();
                    l.filter_masked = fm0 + c.masked;
                    l.filter_unsupported = fu0 + c.unsupported + c.unsupported_uncertain;
                    l.filter_label = v.mode.label().to_string();
                }
                let hidden = if bin.ev > 0 { 1.0 - bin.shown as f64 / bin.ev as f64 } else { 0.0 };
                lock(&sh.noise).view = serde_json::json!({
                    "mode": v.mode.name(), "dt_ms": pic.map_or_else(|| v.dt_us(), |p| p.1).map(|d| d as f64 / 1000.0), "hidden_share": hidden,
                    "sensor_ev_s": (bin.ev as f64 / dt).round(), "shown_ev_s": (bin.shown as f64 / dt).round(),
                    "admitted": c.admitted, "kept": c.kept, "masked": c.masked, "unsupported": c.unsupported + c.unsupported_uncertain,
                    "clock_corrections": clock.corrections,
                });
            } else {
                lock(&sh.ledger).filter_label = noise::Mode::All.label().to_string();
                let ev_s = (bin.ev as f64 / dt).round();
                lock(&sh.noise).view = serde_json::json!({ "mode": "all", "dt_ms": null, "hidden_share": 0.0, "sensor_ev_s": ev_s, "shown_ev_s": ev_s, "clock_corrections": clock.corrections });
            }
            bin = Bin::default();
        }
        if now.duration_since(last_health) >= Duration::from_millis(500) {
            last_health = now;
            let h = session.health();
            if crate::perf::enabled() {
                for lane in &h.lanes {
                    let keys = match lane.name.as_str() {
                        "view" => Some(("view_queue_held", "view_lane_delivered", "view_lane_lost", "view_handoff_misses")),
                        "ledger" => Some(("ledger_queue_held", "ledger_lane_delivered", "ledger_lane_lost", "ledger_handoff_misses")),
                        "record" => Some(("record_queue_held", "record_lane_delivered", "record_lane_lost", "record_handoff_misses")),
                        _ => None,
                    };
                    if let Some((q, d, l, m)) = keys {
                        crate::perf::gauge(q, lane.held as i64);
                        crate::perf::gauge(d, lane.delivered as i64);
                        crate::perf::gauge(l, lane.lost as i64);
                        crate::perf::gauge(m, lane.handoff_misses as i64);
                    }
                }
                crate::perf::gauge("session_admitted", h.admitted as i64);
                crate::perf::gauge("session_starved", h.starved as i64);
                if let Some(b) = h.branches.iter().find(|b| b.name == "record") {
                    crate::perf::gauge("record_written", b.written as i64);
                    crate::perf::gauge("record_unwritten", b.unwritten as i64);
                }
            }
            publish_accounting_as(sh, gen, &source_accounts, &disk_health(&h), false, None, accounted);
            let c = decoder.counters();
            let mut l = lock(&sh.ledger);
            l.reserved = c.reserved_words;
            l.before_base = c.events_before_base;
            l.holes = c.time_high_jumps;
            l.display_time_breaks = c.time_high_discrepancies;
            l.out_of_range = c.out_of_range_events + r.acc.out_of_range;
        }
        crate::perf::maybe_emit();
    };
    drain!(true);
    drop(pool);
    if evt3 {
        *lock(&sh.view_tally) = tally.json();
    }
    if let Some(v) = vf.as_ref() {
        let c = pic.map_or_else(|| v.counts(), |p| p.0);
        let mut l = lock(&sh.ledger);
        l.filtered_display = fd0 + c.excluded();
        l.filter_masked = fm0 + c.masked;
        l.filter_unsupported = fu0 + c.unsupported + c.unsupported_uncertain;
    }
    {
        let mut ls = lock(&sh.live_stats);
        ls.events_total += bin.ev;
        ls.shown_total += bin.shown;
        if crate::perf::enabled() {
            eprintln!("{}", serde_json::json!({ "t": "studio_live_decoded", "generation": gen, "events_total": ls.events_total, "shown_total": ls.shown_total, "view": tally.json() }));
        }
    }
    {
        let c = decoder.counters();
        let mut l = lock(&sh.ledger);
        l.reserved = c.reserved_words;
        l.before_base = c.events_before_base;
        l.holes = c.time_high_jumps;
        l.display_time_breaks = c.time_high_discrepancies;
        l.out_of_range = c.out_of_range_events + r.acc.out_of_range;
    }
    session.stop();
    match session.finish(if raw_record.is_some() { RECORD_FINISH } else { Duration::from_secs(3) }) {
        Ok(h) => { publish_accounting_as(sh, gen, &source_accounts, &disk_health(&h), true, None, accounted); sh.note_session_end(true); }
        Err(e) => { publish_accounting_as(sh, gen, &source_accounts, &disk_health(&e.0), true, Some(e.to_string()), accounted); sh.note_session_end(false); }
    }
    Ok(ended)
}


/// The camera-unavailable worker still participates in Studio's shutdown join.
#[cfg(test)]
fn wait_without_camera(sh: &Shared) {
    while !sh.camera_stop.load(std::sync::atomic::Ordering::Acquire) {
        std::thread::park_timeout(std::time::Duration::from_millis(100));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ci_time_scale_from(v: Option<&str>) -> f64 {
        v.and_then(|v| v.parse::<f64>().ok()).filter(|s| s.is_finite() && *s >= 1.0).unwrap_or(1.0)
    }

    fn ci_time_scale() -> f64 {
        ci_time_scale_from(std::env::var("EVENT_VISION_SDK_CI_TIME_SCALE").ok().as_deref())
    }

    #[test]
    fn ci_time_scale_is_one_unless_a_runner_sets_a_larger_one() {
        assert_eq!(ci_time_scale_from(None), 1.0);
        assert_eq!(ci_time_scale_from(Some("3")), 3.0);
        assert_eq!(ci_time_scale_from(Some("0.5")), 1.0);
        assert_eq!(ci_time_scale_from(Some("fast")), 1.0);
    }

    /// Run outside other tests so profiling's OnceLocks and deliberate render overload stay isolated.
    #[cfg(target_os = "linux")]
    #[test]
    fn overloaded_display_preserves_the_recorded_raw_payload() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "live::tests::overload_record_payload_child", "--ignored", "--nocapture"])
            .env("STUDIO_PERF", "1").env("STUDIO_PERF_RENDER_DELAY_US", "750000")
            .output().unwrap();
        assert!(out.status.success(), "recording payload child failed:\n{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        println!("{}", String::from_utf8_lossy(&out.stdout));
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "isolated worker invoked by overloaded_display_preserves_the_recorded_raw_payload"]
    fn overload_record_payload_child() {
        use std::io;
        use unievent_backend::{Backend, Control, Poll};
        use unievent_contract::{Packet, Record};
        use unievent_core::Each;
        use unievent_evt::{Decoder, Evt21Decoder, TimeBase};
        struct Finite { replay: crate::replay::Paced, ended: bool }
        impl Backend<'static> for Finite {
            fn contract(&self) -> unievent_contract::BackendContract<'static> { self.replay.contract() }
            fn control(&self) -> Arc<dyn Control> { self.replay.control() }
            fn stop(&mut self) { self.replay.stop(); }
            fn finished(&self) -> bool { self.ended }
            fn restart(&mut self) -> io::Result<()> { self.ended = false; self.replay.restart() }
            fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
                if self.ended { return Ok(Poll::Ended); }
                match self.replay.poll(deadline)? {
                    Poll::Packet(p) if matches!(p.record, Record::Clock { .. }) && p.clock_epoch.0 > 1 => {
                        self.ended = true;
                        // This terminates the first epoch; it does not begin a timestamp restart in the consumer.
                        Ok(Poll::Packet(Packet { record: Record::End { last_committed_seq: p.seq - 1, tail: unievent_contract::StreamTail::Complete }, clock_epoch: unievent_core::ClockEpochId(1), ..p }))
                    }
                    other => Ok(other),
                }
            }
        }
        let dir = crate::test_root().join(format!("studio-live-record-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("paced.raw");
        let mut file = b"% evt 2.1\n% format EVT21;height=320;width=320\n% endianness little\n% end\n".to_vec();
        let mut payload = Vec::new();
        for tick in (0..2_500_000u64).step_by(64) {
            payload.extend_from_slice(&(0x8000_0000_0000_0000u64 | ((tick >> 6) << 32)).to_le_bytes());
            let row = 64 + ((tick >> 6) % 160);
            let pol = (tick >> 6) & 1;
            for x in [64u64, 96, 128] {
                let word = (pol << 60) | (x << 43) | (row << 32) | 0xffff_ffff;
                payload.extend_from_slice(&word.to_le_bytes());
            }
            payload.extend_from_slice(&((300u64 << 43) | (300u64 << 32) | 1).to_le_bytes());
        }
        file.extend_from_slice(&payload);
        std::fs::write(&path, file).unwrap();
        let data = dir.join("data");
        std::fs::create_dir_all(&data).unwrap();
        // Prevent a host's imported mask from hiding any part of this controlled fixture.
        std::fs::write(data.join("studio.json"), br#"{"n":0,"noise":{"mask":null,"mute":false}}"#).unwrap();
        let sh = Shared::new(data, true);
        lock(&sh.cfg).window_us = 1_000;
        assert_eq!(lock(&sh.noise).mode, noise::Mode::Clean, "the default live filter must remain Clean");
        sh.set_source(|s| s.kind = "replay".into());
        let clips = Clips::new(sh.clone());
        let trig = Arc::new(Mutex::new(Trigger::new(crate::trigger::TrigCfg::default())));
        let backend = Finite { replay: crate::replay::Paced::open(path.to_str().unwrap(), sh.t0).unwrap(), ended: false };
        let result = once_backend(&sh, &clips, &trig, &mut Renderer::new(320, 320), &mut noise::Bufs::default(), backend, 0, false);
        assert!(result.is_ok(), "finite live source must finish: {result:?}");
        let ledger = lock(&sh.ledger);
        assert!(ledger.view_thinned > 0, "recording equality must be exercised while the display actually drops packets");
        assert!(ledger.filtered_display > 0, "Clean must actually reject noise during this recording");
        let display_dropped = ledger.view_thinned;
        drop(ledger);
        let stats = lock(&sh.live_stats);
        assert!(stats.shown_total > 0 && stats.shown_total < stats.events_total, "the live Clean filter must keep the edge and reject isolated events");
        drop(stats);
        let mut ring = lock(&sh.ring);
        ring.close();
        let mut recorded = Vec::new();
        for seg in &ring.segs {
            for k in 0..seg.pk.len() {
                let p = Packet::decode(seg.packet(k)).unwrap();
                if let Record::RawPacket(raw) = p.record { recorded.extend_from_slice(raw); }
            }
        }
        assert_eq!(ring.lost_seqs, 0, "the independent record branch must have no gaps");
        assert_eq!(recorded, payload, "every original RAW byte must survive render overload in recording order");
        let (mut count, mut hash) = (0u64, 0xcbf29ce484222325u64);
        Evt21Decoder::new().with_geometry(320, 320).with_time_base(TimeBase::Absolute).decode(&recorded, &mut Each(|x,y,p,t| {
            let tick = count / 97;
            let offset = count % 97;
            let expected = if offset < 96 { (64 + offset as u16, 64 + (tick % 160) as u16, (tick & 1) as u8) } else { (300,300,0) };
            assert_eq!((x,y,p), expected, "RAW event position and polarity must retain source order");
            assert_eq!(t, (tick * 64) as i64, "RAW event timestamps must retain source order");
            hash = (hash ^ t as u64 ^ ((x as u64) << 32) ^ ((y as u64) << 48) ^ p as u64).wrapping_mul(0x100000001b3);
            count += 1;
        }));
        assert_eq!(count, (0..2_500_000u64).step_by(64).count() as u64 * 97);
        println!("LIVE_RECORD_PAYLOAD bytes={} events={} event_hash={hash:016x} display_packets_dropped={display_dropped}", recorded.len(), count);
        drop(ring);
        drop(clips);
        drop(sh);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Learn follows the packets' explicit clock. A Clock record, or a packet naming another clock epoch
    /// or boot, is a restart (the live loop then ends Learn before that packet's bytes count); the camera start's own
    /// first Clock record is not.
    #[test]
    fn an_imx636_source_reaches_the_picture_the_ledger_lane_and_the_live_stats() {
        use unievent_backend_imx636::fake::FakeLink;
        use unievent_evt::Decoder;
        let file = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../../crates/unievent-raw/fixtures/fault_detect_evt3_control.raw")).unwrap();
        let mut rd = &file[..];
        let h = unievent_raw::RawHeader::read(&mut rd).unwrap();
        let payload = file[h.header_bytes as usize..].to_vec();
        let mut whole = evt3_view(unievent_backend_imx636::GEOMETRY);
        let mut decoded = 0u64;
        whole.decode(&payload, &mut unievent_core::Each(|_x, _y, _p, _t| decoded += 1));
        let sent = decoded + whole.counters().events_before_base;
        let dir = crate::test_root().join(format!("studio-live-imx636-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("studio.json"), br#"{"n":0,"noise":{"mask":null,"mute":false}}"#).unwrap();
        let sh = Shared::new(dir.clone(), true);
        let clips = Clips::new(sh.clone());
        let trig = Arc::new(Mutex::new(Trigger::new(crate::trigger::TrigCfg::default())));
        let backend = unievent_backend_imx636::Imx636::open(FakeLink::new(payload, 128), unievent_backend_imx636::Options::default()).unwrap();
        let stopper = sh.clone();
        let stop = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(1500));
            stopper.camera_stop.store(true, std::sync::atomic::Ordering::Release);
        });
        let result = once_view(&sh, &clips, &trig, &mut Renderer::new(320, 320), &mut noise::Bufs::default(), backend, 0, View::Imx636);
        stop.join().unwrap();
        assert!(result.is_ok(), "{result:?}");
        let deadline = Instant::now() + Duration::from_secs(3);
        let lane = loop {
            let n: u64 = lock(&sh.lane).iter().map(|p| u64::from(p.events)).sum();
            if n >= sent || Instant::now() > deadline { break n; }
            std::thread::sleep(Duration::from_millis(20));
        };
        assert_eq!(lane, sent, "IMX636_LEDGER_LANE_MUST_COUNT_EVT3: the ledger lane counts every event the camera sent");
        let total = lock(&sh.live_stats).events_total;
        assert!(total > 0 && total <= sent, "the picture decoded {total} of {sent}");
        let l = lock(&sh.ledger);
        assert_eq!(l.out_of_range, 0, "every 1280x720 event lands inside the 320x320 view");
        let a = l.live_accounting.clone().expect("the ledger panel's accounting");
        drop(l);
        assert_eq!(a["source_available"], true, "{a}");
        assert_eq!(a["record_clean"], true, "IMX636_LEDGER_STATE_MUST_NOT_NEED_A_RECORDER: no recorder runs for this source: {a}");
        drop(clips);
        drop(sh);
        let _ = std::fs::remove_dir_all(dir);
    }

    fn lit_anywhere(f: &crate::engine::Frame) -> usize {
        f.main.data.iter().filter(|&&v| v != 0).count()
    }

    /// Frames as (sensor time, lit pixels) until the source ends or `camera_stop` is set.
    fn watch_frames(sh: &Arc<Shared>, done: Arc<std::sync::atomic::AtomicBool>) -> std::thread::JoinHandle<Vec<(i64, usize)>> {
        let watch = sh.clone();
        std::thread::spawn(move || {
            let (mut out, mut last) = (Vec::new(), 0u32);
            while !done.load(std::sync::atomic::Ordering::Acquire) && !watch.camera_stop.load(std::sync::atomic::Ordering::Acquire) {
                if let Some(f) = watch.frames.borrow().clone() {
                    if f.seq != last {
                        last = f.seq;
                        out.push((f.t_us, lit_anywhere(&f)));
                    }
                }
                std::thread::sleep(Duration::from_millis(3));
            }
            out
        })
    }

    #[test]
    fn the_live_picture_time_follows_the_source_when_no_event_is_drawn() {
        assert_eq!(shown_time(crate::engine::NEVER, 50_000), 50_000 - TICK_LEAD_US);
        assert_eq!(shown_time(49_000, 50_000), 49_000, "the newest drawn event while events come");
        assert_eq!(shown_time(10_000, 500_000), 500_000 - TICK_LEAD_US, "LIVE_PICTURE_MUST_EXPIRE_BY_SOURCE_TIME");
    }

    #[test]
    fn an_imx636_picture_goes_dark_when_the_scene_goes_quiet() {
        use unievent_backend_imx636::fake::FakeLink;
        const TRANSFER: usize = 2000;
        let mut payload = imx636_square(16_000_000, 300_000);
        let quiet_from = 16_300_000u64;
        for k in 1..=200u64 {
            let t = quiet_from + k * 4096;
            let mut w = vec![0x8000 | ((t >> 12) & 0xFFF) as u16];
            w.resize(TRANSFER / 2, 0x6000 | (t & 0xFFF) as u16);
            payload.extend(w.iter().flat_map(|w| w.to_le_bytes()));
        }
        let transfers = payload.len().div_ceil(TRANSFER);
        let dir = crate::test_root().join(format!("studio-imx636-quiet-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("studio.json"), br#"{"n":0,"noise":{"mask":null,"mute":false}}"#).unwrap();
        let sh = Shared::new(dir.clone(), true);
        let clips = Clips::new(sh.clone());
        let trig = Arc::new(Mutex::new(Trigger::new(crate::trigger::TrigCfg::default())));
        let link = FakeLink::new(payload, TRANSFER).hold(0);
        let pacer = FakeLink(link.0.clone());
        let backend = unievent_backend_imx636::Imx636::open(link, unievent_backend_imx636::Options::default()).unwrap();
        let stopper = sh.clone();
        let feed = std::thread::spawn(move || {
            let start = Instant::now();
            for sent in 0..transfers {
                std::thread::sleep((start + Duration::from_millis(5 * sent as u64)).saturating_duration_since(Instant::now()));
                pacer.release(1);
            }
            std::thread::sleep(Duration::from_millis(300));
            stopper.camera_stop.store(true, std::sync::atomic::Ordering::Release);
        });
        let seen = watch_frames(&sh, Arc::new(std::sync::atomic::AtomicBool::new(false)));
        let result = once_view(&sh, &clips, &trig, &mut Renderer::new(320, 320), &mut noise::Bufs::default(), backend, 0, View::Imx636);
        feed.join().unwrap();
        let rows = seen.join().unwrap();
        assert!(result.is_ok(), "{result:?}");
        assert!(rows.iter().any(|r| r.0 < quiet_from as i64 && r.1 > 0), "the square is drawn first: {rows:?}");
        let late: Vec<_> = rows.iter().filter(|r| r.0 > quiet_from as i64 + 100_000).collect();
        assert!(late.len() >= 5, "LIVE_PICTURE_TIME_MUST_ADVANCE_IN_A_QUIET_SCENE: no picture past {} us: {rows:?}", quiet_from + 100_000);
        assert!(late.iter().all(|r| r.1 == 0), "LIVE_PICTURE_MUST_EXPIRE_OLD_PIXELS_IN_A_QUIET_SCENE: {late:?}");
        drop(clips);
        drop(sh);
        let _ = std::fs::remove_dir_all(dir);
    }

    struct Gated<B> {
        inner: B,
        open: Arc<std::sync::atomic::AtomicBool>,
    }

    impl<B: unievent_backend::Backend<'static>> unievent_backend::Backend<'static> for Gated<B> {
        fn contract(&self) -> unievent_contract::BackendContract<'static> { self.inner.contract() }
        fn control(&self) -> Arc<dyn unievent_backend::Control> { self.inner.control() }
        fn stop(&mut self) { self.inner.stop() }
        fn finished(&self) -> bool { self.inner.finished() }
        fn restart(&mut self) -> std::io::Result<()> { self.inner.restart() }
        fn poll(&mut self, deadline: Instant) -> std::io::Result<unievent_backend::Poll<'_>> {
            if !self.open.load(std::sync::atomic::Ordering::Acquire) {
                std::thread::sleep(deadline.saturating_duration_since(Instant::now()).min(Duration::from_millis(1)));
                return Ok(unievent_backend::Poll::Pending);
            }
            std::thread::sleep(Duration::from_micros(100));
            self.inner.poll(deadline)
        }
    }

    #[test]
    fn an_imx636_change_stays_pending_until_the_packets_queued_before_its_write_are_decoded() {
        use std::sync::atomic::{AtomicBool, Ordering::{Acquire, Release}};
        use unievent_backend_imx636::fake::FakeLink;
        const QUEUED: usize = 200;
        let mut payload = Vec::new();
        for k in 0..3000u16 {
            for w in [0x8000 | (k & 0xFFF), 0x6001, 0x0005, 0x2007] {
                payload.extend(w.to_le_bytes());
            }
        }
        let dir = crate::test_root().join(format!("studio-imx636-watermark-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("studio.json"), br#"{"n":0,"noise":{"mask":null,"mute":false}}"#).unwrap();
        let sh = Shared::new(dir.clone(), true);
        let clips = Clips::new(sh.clone());
        let trig = Arc::new(Mutex::new(Trigger::new(crate::trigger::TrigCfg::default())));
        let link = FakeLink::new(payload, 8).hold(0);
        let camera = FakeLink(link.0.clone());
        let backend = imx636_open(&sh, link).unwrap();
        *lock(&sh.imx636_next) = Some(backend.controls());
        let open = Arc::new(AtomicBool::new(false));
        let gate = Gated { inner: backend, open: open.clone() };
        let stream = {
            let (sh, clips, trig) = (sh.clone(), clips.clone(), trig.clone());
            std::thread::spawn(move || once_view(&sh, &clips, &trig, &mut Renderer::new(320, 320), &mut noise::Bufs::default(), gate, 0, View::Imx636))
        };
        let until = |what: &str, f: &dyn Fn() -> bool| {
            let deadline = Instant::now() + Duration::from_secs(10);
            while !f() {
                assert!(Instant::now() < deadline, "timed out waiting for {what}");
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        until("the camera start", &|| lock(&sh.imx636_ctl).is_some() && lock(&sh.imx636_next).is_none());
        camera.release(QUEUED);
        until("the queued transfers", &|| camera.state().transfers >= QUEUED);
        let notes = |sh: &Shared| -> Vec<(u64, serde_json::Value)> { lock(&sh.sensor_log).iter().map(|n| (n.seq, n.state["imx636"].clone())).collect() };
        crate::imx636::set(&sh, &serde_json::json!({ "bias": { "diff_off": 20 } })).expect("set");
        let entry = lock(&sh.ledger).sensor_settings.back().cloned().unwrap();
        assert_eq!(entry["state"], "pending", "IMX636_CHANGE_STAYS_PENDING_AFTER_A_TIMEOUT: nothing queued before the write was decoded: {entry}");
        assert!(!notes(&sh).iter().any(|n| n.1["bias_offsets"]["diff_off"] == 20 && n.1["state"].is_null()), "IMX636_CHANGE_STAYS_PENDING_AFTER_A_TIMEOUT: {:?}", notes(&sh));
        open.store(true, Release);
        let stop = Arc::new(AtomicBool::new(false));
        let feed = {
            let (camera, stop) = (FakeLink(camera.0.clone()), stop.clone());
            std::thread::spawn(move || while !stop.load(Acquire) {
                camera.release(1);
                std::thread::sleep(Duration::from_millis(1));
            })
        };
        let before = sh.last_seq.load(Relaxed);
        let queued_until = (QUEUED + 1) as u64;
        assert!(before < queued_until, "the queue is still full when the write is sent ({before})");
        crate::imx636::set(&sh, &serde_json::json!({ "bias": { "diff_off": 30 } })).expect("set");
        stop.store(true, Release);
        feed.join().unwrap();
        sh.camera_stop.store(true, Release);
        assert!(stream.join().unwrap().is_ok());
        let n = notes(&sh);
        let pending = n.iter().find(|x| x.0 >= before && x.1["state"] == "writing" && x.1["writing"]["value"] == 30).cloned().unwrap_or_else(|| panic!("the change is pending first: {n:?}"));
        let held = n.iter().find(|x| x.1["bias_offsets"]["diff_off"] == 30 && x.1["state"].is_null()).cloned().unwrap_or_else(|| panic!("the confirmed note: {n:?}"));
        assert!(held.0 >= queued_until, "IMX636_CHANGE_CONFIRMED_ONLY_AFTER_THE_QUEUED_PACKETS: the {QUEUED} transfers queued before the write end at packet {queued_until}, confirmed at {}", held.0);
        let (start, _) = sh.sensor_span(lock(&sh.noise).cam, pending.0 + 1, pending.0 + 2);
        assert_eq!(start["imx636"]["state"], "writing", "a packet inside the change is labelled neither old nor new: {start}");
        drop(clips);
        drop(sh);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_timed_out_imx636_change_is_confirmed_once_the_packets_queued_before_its_write_are_decoded() {
        use std::sync::atomic::{AtomicBool, Ordering::{Acquire, Release}};
        use unievent_backend_imx636::fake::FakeLink;
        const QUEUED: usize = 200;
        let mut payload = Vec::new();
        for k in 0..3000u16 {
            for w in [0x8000 | (k & 0xFFF), 0x6001, 0x0005, 0x2007] {
                payload.extend(w.to_le_bytes());
            }
        }
        let dir = crate::test_root().join(format!("studio-imx636-reconcile-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("studio.json"), br#"{"n":0,"noise":{"mask":null,"mute":false}}"#).unwrap();
        let sh = Shared::new(dir.clone(), true);
        let clips = Clips::new(sh.clone());
        let trig = Arc::new(Mutex::new(Trigger::new(crate::trigger::TrigCfg::default())));
        let link = FakeLink::new(payload, 8).hold(0);
        let camera = FakeLink(link.0.clone());
        let backend = imx636_open(&sh, link).unwrap();
        *lock(&sh.imx636_next) = Some(backend.controls());
        let open = Arc::new(AtomicBool::new(false));
        let gate = Gated { inner: backend, open: open.clone() };
        let stream = {
            let (sh, clips, trig) = (sh.clone(), clips.clone(), trig.clone());
            std::thread::spawn(move || once_view(&sh, &clips, &trig, &mut Renderer::new(320, 320), &mut noise::Bufs::default(), gate, 0, View::Imx636))
        };
        let until = |what: &str, f: &dyn Fn() -> bool| {
            let deadline = Instant::now() + Duration::from_secs(10);
            while !f() {
                assert!(Instant::now() < deadline, "timed out waiting for {what}");
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        until("the camera start", &|| lock(&sh.imx636_ctl).is_some() && lock(&sh.imx636_next).is_none());
        camera.release(QUEUED);
        until("the queued transfers", &|| camera.state().transfers >= QUEUED);
        crate::imx636::set(&sh, &serde_json::json!({ "bias": { "diff_off": 20 } })).expect("set");
        let first = lock(&sh.ledger).sensor_settings.back().cloned().unwrap();
        assert_eq!(first["state"], "pending", "nothing queued before the write was decoded: {first}");
        open.store(true, Release);
        let stop = Arc::new(AtomicBool::new(false));
        let feed = {
            let (camera, stop) = (FakeLink(camera.0.clone()), stop.clone());
            std::thread::spawn(move || while !stop.load(Acquire) {
                camera.release(1);
                std::thread::sleep(Duration::from_millis(1));
            })
        };
        let id = first["change_id"].clone();
        let later = || lock(&sh.ledger).sensor_settings.iter().find(|e| e["change_id"] == id && !id.is_null()).cloned();
        let deadline = Instant::now() + Duration::from_secs(10);
        let confirmed = loop {
            match later() {
                Some(e) if e.get("confirmed_after_packet_seq").is_some() => break Some(e),
                _ if Instant::now() > deadline => break None,
                _ => std::thread::sleep(Duration::from_millis(5)),
            }
        };
        stop.store(true, Release);
        feed.join().unwrap();
        let settings = lock(&sh.noise).imx636_settings.clone();
        sh.camera_stop.store(true, Release);
        assert!(stream.join().unwrap().is_ok());
        let e = confirmed.unwrap_or_else(|| panic!("IMX636_TIMED_OUT_CHANGE_MUST_RECONCILE: the change stays pending after its packets were decoded: {:?}", later()));
        assert!(e["state"].is_null(), "a reconciled change is no longer pending: {e}");
        assert!(e["confirmed_after_packet_seq"].as_u64().unwrap() > QUEUED as u64, "IMX636_TIMED_OUT_CHANGE_MUST_RECONCILE_AFTER_ITS_PACKETS: {e}");
        let (timed_out, at) = (e["timed_out_mono_us"].as_u64().unwrap(), e["confirmed_mono_us"].as_u64().unwrap());
        assert!(timed_out < at, "both times are kept, the timeout first: {e}");
        assert!(settings["state"].is_null() && settings["bias_offsets"]["diff_off"] == 20, "the settings no longer show it pending: {settings}");
        drop(clips);
        drop(sh);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_replayed_recording_picture_goes_dark_in_its_quiet_stretch() {
        use std::io;
        use unievent_backend::{Backend, Control, Poll};
        struct Finite { replay: crate::replay::Paced, ended: bool }
        impl Backend<'static> for Finite {
            fn contract(&self) -> unievent_contract::BackendContract<'static> { self.replay.contract() }
            fn control(&self) -> Arc<dyn Control> { self.replay.control() }
            fn stop(&mut self) { self.replay.stop(); }
            fn finished(&self) -> bool { self.ended }
            fn restart(&mut self) -> io::Result<()> { self.ended = false; self.replay.restart() }
            fn poll(&mut self, deadline: Instant) -> io::Result<Poll<'_>> {
                if self.ended { return Ok(Poll::Ended); }
                match self.replay.poll(deadline)? {
                    Poll::Packet(p) if matches!(p.record, unievent_contract::Record::Clock { .. }) && p.clock_epoch.0 > 1 => {
                        self.ended = true;
                        Ok(Poll::Packet(unievent_contract::Packet { record: unievent_contract::Record::End { last_committed_seq: p.seq - 1, tail: unievent_contract::StreamTail::Complete }, clock_epoch: unievent_core::ClockEpochId(1), ..p }))
                    }
                    other => Ok(other),
                }
            }
        }
        let dir = crate::test_root().join(format!("studio-replay-quiet-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("quiet.raw");
        let mut file = b"% evt 2.1\n% format EVT21;height=320;width=320\n% endianness little\n% end\n".to_vec();
        let quiet_from = 300_000u64;
        for tick in (0..1_000_000u64).step_by(64) {
            file.extend_from_slice(&(0x8000_0000_0000_0000u64 | ((tick >> 6) << 32)).to_le_bytes());
            if tick < quiet_from {
                for x in [64u64, 96, 128] {
                    file.extend_from_slice(&(((tick >> 6) & 1) << 60 | (x << 43) | ((64 + (tick >> 6) % 160) << 32) | 0xffff_ffff).to_le_bytes());
                }
            }
        }
        std::fs::write(&path, file).unwrap();
        let data = dir.join("data");
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(data.join("studio.json"), br#"{"n":0,"noise":{"mask":null,"mute":false}}"#).unwrap();
        let sh = Shared::new(data, true);
        sh.set_source(|s| s.kind = "replay".into());
        let clips = Clips::new(sh.clone());
        let trig = Arc::new(Mutex::new(Trigger::new(crate::trigger::TrigCfg::default())));
        let backend = Finite { replay: crate::replay::Paced::open(path.to_str().unwrap(), sh.t0).unwrap(), ended: false };
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let seen = watch_frames(&sh, done.clone());
        let result = once_backend(&sh, &clips, &trig, &mut Renderer::new(320, 320), &mut noise::Bufs::default(), backend, 0, false);
        done.store(true, std::sync::atomic::Ordering::Release);
        let rows = seen.join().unwrap();
        assert!(result.is_ok(), "{result:?}");
        assert!(rows.iter().any(|r| r.0 < quiet_from as i64 && r.1 > 0), "the moving edge is drawn first: {rows:?}");
        let late: Vec<_> = rows.iter().filter(|r| r.0 > quiet_from as i64 + 100_000).collect();
        assert!(late.len() >= 5, "REPLAY_PICTURE_TIME_MUST_ADVANCE_IN_A_QUIET_STRETCH: {rows:?}");
        assert!(late.iter().all(|r| r.1 == 0), "REPLAY_PICTURE_MUST_EXPIRE_OLD_PIXELS_IN_A_QUIET_STRETCH: {late:?}");
        drop(clips);
        drop(sh);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn an_imx636_camera_start_is_declared_in_its_own_generation() {
        use unievent_backend_imx636::fake::FakeLink;
        let dir = crate::test_root().join(format!("studio-imx636-start-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("studio.json"), br#"{"n":0,"noise":{"mask":null,"mute":false}}"#).unwrap();
        let sh = Shared::new(dir.clone(), true);
        sh.begin_camera_generation(1);
        lock(&sh.noise).camera(1, true);
        sh.last_seq.store(900, Relaxed);
        sh.newest_sensor_us.store(5_000_000, Relaxed);
        let clips = Clips::new(sh.clone());
        let trig = Arc::new(Mutex::new(Trigger::new(crate::trigger::TrigCfg::default())));
        sh.begin_camera_generation(2);
        let backend = imx636_open(&sh, FakeLink::new(imx636_square(0, 100_000), 2000)).unwrap();
        let stopper = sh.clone();
        let stop = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(600));
            stopper.camera_stop.store(true, std::sync::atomic::Ordering::Release);
        });
        let result = imx636_stream(&sh, &clips, &trig, &mut Renderer::new(320, 320), &mut noise::Bufs::default(), backend, 1);
        stop.join().unwrap();
        assert!(result.is_ok(), "{result:?}");
        let start = lock(&sh.ledger).sensor_settings.iter().find(|e| e["event"] == "camera_start").cloned().expect("declared");
        assert_eq!((start["camera_start"].clone(), start["after_packet_seq"].clone(), start["sensor_us"].clone()), (serde_json::json!(2), serde_json::json!(0), serde_json::json!(0)), "IMX636_CAMERA_START_MUST_BE_DECLARED_IN_ITS_GENERATION: {start}");
        drop(clips);
        drop(sh);
        let _ = std::fs::remove_dir_all(dir);
    }

    fn imx636_square(t0: u64, us: u64) -> Vec<u8> {
        let mut w: Vec<u16> = Vec::new();
        let mut high = u64::MAX;
        for k in 0..us / 100 {
            let t = (t0 + k * 100) & 0xFF_FFFF;
            if t >> 12 != high {
                high = t >> 12;
                w.push(0x8000 | high as u16);
            }
            w.push(0x6000 | (t & 0xFFF) as u16);
            w.push(360 + (k % 8) as u16);
            w.extend((640..648).map(|x| 0x2000 | 1 << 11 | x));
        }
        w.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn lit(f: &crate::engine::Frame, inside: bool) -> usize {
        let w = f.main.w as usize;
        f.main.data.iter().enumerate().filter(|&(i, &v)| v != 0 && ((150..=170).contains(&(i % w)) && (150..=170).contains(&(i / w))) == inside).count()
    }

    fn imx636_frames_across_a_wrap_and_a_burst(dump: Option<&str>) -> (Vec<(u32, i64, u64, usize, usize, u8)>, Option<Arc<crate::engine::Frame>>, Option<Arc<crate::engine::Frame>>, u64) {
        use unievent_backend_imx636::fake::FakeLink;
        const TRANSFER: usize = 2000;
        let payload = imx636_square(16_000_000, 3_000_000);
        let transfers = payload.len().div_ceil(TRANSFER);
        let dir = crate::test_root().join(format!("studio-imx636-picture-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("studio.json"), br#"{"n":0,"noise":{"mask":null,"mute":false}}"#).unwrap();
        let sh = Shared::new(dir.clone(), true);
        let clips = Clips::new(sh.clone());
        let trig = Arc::new(Mutex::new(Trigger::new(crate::trigger::TrigCfg::default())));
        let link = FakeLink::new(payload, TRANSFER).hold(0);
        struct Pacer { link: FakeLink, slow: Arc<std::sync::atomic::AtomicU64> }
        let pacer = Pacer { link: FakeLink(link.0.clone()), slow: sh.view_worker_delay_us.clone() };
        let backend = unievent_backend_imx636::Imx636::open(link, unievent_backend_imx636::Options::default()).unwrap();
        let stopper = sh.clone();
        let feed = std::thread::spawn(move || {
            let start = Instant::now();
            let mut sent = 0usize;
            while sent < transfers {
                let due = start + Duration::from_millis(10 * sent as u64);
                std::thread::sleep(due.saturating_duration_since(Instant::now()));
                let n = match sent { 110..=149 => 0, 150 => 41, _ => 1 };
                pacer.slow.store(if (150..180).contains(&sent) { 20_000 } else { 0 }, std::sync::atomic::Ordering::Relaxed);
                if n > 0 {
                    pacer.link.release(n);
                }
                sent += 1;
            }
            std::thread::sleep(Duration::from_millis(300));
            stopper.camera_stop.store(true, std::sync::atomic::Ordering::Release);
        });
        let watch = sh.clone();
        let seen = std::thread::spawn(move || {
            let mut out = Vec::new();
            let (mut early, mut late, mut last) = (None, None, 0u32);
            while !watch.camera_stop.load(std::sync::atomic::Ordering::Acquire) {
                if let Some(f) = watch.frames.borrow().clone() {
                    if f.seq != last {
                        last = f.seq;
                        let row = (f.seq, f.t_us, f.events_in_window, lit(&f, true), lit(&f, false), f.flags);
                        if f.t_us < 16_700_000 && row.3 > 0 { early = Some(f.clone()); }
                        if f.t_us > 18_000_000 { late = Some(f.clone()); }
                        out.push(row);
                    }
                }
                std::thread::sleep(Duration::from_millis(3));
            }
            (out, early, late)
        });
        let result = once_view(&sh, &clips, &trig, &mut Renderer::new(320, 320), &mut noise::Bufs::default(), backend, 0, View::Imx636);
        feed.join().unwrap();
        let (rows, early, late) = seen.join().unwrap();
        assert!(result.is_ok(), "{result:?}");
        let thinned = lock(&sh.ledger).view_thinned;
        let shown = lock(&sh.source).sensor.clone();
        assert_eq!(shown, Some(crate::state::SensorInfo { name: "IMX636".into(), format: "EVT3".into(), geometry: [1280, 720], bin: 4, shown: [320, 180] }), "IMX636_SOURCE_MUST_NAME_ITS_SENSOR_AND_GEOMETRY");
        if let Some(path) = dump {
            let mut text = String::from("seq,t_us,events_in_window,lit_in_square,lit_elsewhere,flags\n");
            for r in &rows {
                text += &format!("{},{},{},{},{},{}\n", r.0, r.1, r.2, r.3, r.4, r.5);
            }
            std::fs::write(format!("{path}.csv"), text).unwrap();
            for (name, f) in [("early", &early), ("late", &late)] {
                if let Some(f) = f {
                    std::fs::write(format!("{path}_{name}_{}x{}.gray", f.main.w, f.main.h), &f.main.data).unwrap();
                }
            }
        }
        drop(clips);
        drop(sh);
        let _ = std::fs::remove_dir_all(dir);
        (rows, early, late, thinned)
    }

    #[test]
    fn an_imx636_picture_lights_the_pixels_the_camera_sent_after_its_clock_wraps_and_the_view_skips() {
        let (rows, early, late, thinned) = imx636_frames_across_a_wrap_and_a_burst(std::env::var("STUDIO_PIC_DUMP").ok().as_deref());
        assert!(early.is_some(), "IMX636_PICTURE_MUST_LIGHT_WHERE_THE_CAMERA_SENT: {rows:?}");
        assert!(thinned > 0, "the burst makes the picture skip packets");
        let after: Vec<_> = rows.iter().filter(|r| r.1 > 18_000_000).collect();
        let with_events: Vec<_> = after.iter().filter(|r| r.2 > 0).collect();
        assert!(with_events.len() >= 10, "IMX636_PICTURE_MUST_FOLLOW_THE_SENSOR_CLOCK_ACROSS_A_VIEW_GAP: pictures with camera events in their window keep coming after the wrap and the burst: {rows:?}");
        let dark = with_events.iter().filter(|r| r.3 == 0).count();
        assert!(dark == 0, "IMX636_PICTURE_MUST_FOLLOW_THE_SENSOR_CLOCK_ACROSS_A_VIEW_GAP: {dark} of {} pictures after the wrap and the burst are black where the camera put events: {rows:?}", with_events.len());
        let undeclared: Vec<_> = after.iter().filter(|r| r.2 == 0 && r.5 & crate::player::FLAG_GAP == 0).collect();
        assert!(undeclared.is_empty(), "IMX636_EMPTY_PICTURE_MUST_FOLLOW_A_DECLARED_GAP: {undeclared:?} in {rows:?}");
        assert!(after.iter().all(|r| r.4 == 0), "nothing is lit where the camera sent nothing");
        assert!(late.is_some_and(|f| lit(&f, true) > 0));
    }

    #[test]
    fn after_a_declared_gap_the_imx636_picture_holds_no_event_from_before_it_and_carries_the_gap_mark() {
        use unievent_backend_imx636::fake::FakeLink;
        const TRANSFER: usize = 2000;
        let square = |t0: u64, us: u64, x0: u16| -> Vec<u8> {
            let mut w: Vec<u16> = Vec::new();
            for k in 0..us / 100 {
                let t = t0 + k * 100;
                w.extend([0x8000 | (t >> 12 & 0xFFF) as u16, 0x6000 | (t & 0xFFF) as u16, 360]);
                w.extend((x0..x0 + 8).map(|x| 0x2000 | 1 << 11 | x));
            }
            w.iter().flat_map(|w| w.to_le_bytes()).collect()
        };
        let mut payload = square(1_000_000, 2_000_000, 200);
        payload.truncate(110 * TRANSFER);
        let t_b = 2_000_000u64;
        payload.extend(square(t_b, 2_000_000, 640));
        let transfers = payload.len().div_ceil(TRANSFER);
        let dir = crate::test_root().join(format!("studio-imx636-gap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("studio.json"), br#"{"n":0,"noise":{"mask":null,"mute":false}}"#).unwrap();
        let sh = Shared::new(dir.clone(), true);
        lock(&sh.cfg).window_us = 1_000_000;
        let clips = Clips::new(sh.clone());
        let trig = Arc::new(Mutex::new(Trigger::new(crate::trigger::TrigCfg::default())));
        let link = FakeLink::new(payload, TRANSFER).hold(0);
        let (pace, slow) = (FakeLink(link.0.clone()), sh.view_worker_delay_us.clone());
        let backend = unievent_backend_imx636::Imx636::open(link, unievent_backend_imx636::Options::default()).unwrap();
        let stopper = sh.clone();
        let feed = std::thread::spawn(move || {
            let start = Instant::now();
            for sent in 0..transfers {
                std::thread::sleep((start + Duration::from_millis(10 * sent as u64)).saturating_duration_since(Instant::now()));
                slow.store(if (150..180).contains(&sent) { 20_000 } else { 0 }, Relaxed);
                match sent { 110..=149 => {}, 150 => pace.release(41), _ => pace.release(1) }
            }
            std::thread::sleep(Duration::from_millis(300));
            stopper.camera_stop.store(true, std::sync::atomic::Ordering::Release);
        });
        let watch = sh.clone();
        let seen = std::thread::spawn(move || {
            let (mut out, mut last) = (Vec::new(), 0u32);
            while !watch.camera_stop.load(std::sync::atomic::Ordering::Acquire) {
                if let Some(f) = watch.frames.borrow().clone() {
                    if f.seq != last {
                        last = f.seq;
                        let w = f.main.w as usize;
                        let lit = |x0: usize| f.main.data.iter().enumerate().filter(|&(i, &v)| v != 0 && (x0..x0 + 3).contains(&(i % w))).count();
                        out.push((f.seq, f.t_us, f.flags, lit(200 / 4 + crate::live::Binning::into_view(unievent_backend_imx636::GEOMETRY).left as usize), lock(&watch.ledger).view_thinned));
                    }
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            out
        });
        let result = once_view(&sh, &clips, &trig, &mut Renderer::new(320, 320), &mut noise::Bufs::default(), backend, 0, View::Imx636);
        feed.join().unwrap();
        let rows = seen.join().unwrap();
        assert!(result.is_ok(), "{result:?}");
        assert!(lock(&sh.ledger).view_thinned > 0, "the burst makes the picture thin packets");
        let first_after = rows.iter().position(|r| r.4 > 0).expect("frames after the thinning");
        assert!(rows[..first_after].iter().any(|r| r.3 > 0), "the picture shows the first square before the gap: {rows:?}");
        let after: Vec<_> = rows[first_after + 2..].iter().filter(|r| r.1 >= t_b as i64).collect();
        assert!(!after.is_empty(), "frames after the gap: {rows:?}");
        assert!(after.iter().all(|r| r.3 == 0), "IMX636_PICTURE_MUST_CLEAR_AFTER_A_GAP: events from before the gap are drawn with those after it: {rows:?}");
        assert!(rows[first_after..].iter().any(|r| r.2 & crate::player::FLAG_GAP != 0), "IMX636_PICTURE_MUST_MARK_THE_GAP: {rows:?}");
        drop(clips);
        drop(sh);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn slow_imx636_picture_workers_thin_before_dispatch_so_the_picture_stays_within_50_ms() {
        use unievent_backend_imx636::fake::FakeLink;
        const T0: u64 = 1_000_000;
        const MS: u64 = 3_000;
        let mut payload = Vec::new();
        for k in 0..MS {
            let t = T0 + k * 1000;
            for w in [0x8000 | ((t >> 12) & 0xFFF) as u16, 0x6000 | (t & 0xFFF) as u16, 360, 0x2000 | 640] {
                payload.extend(w.to_le_bytes());
            }
        }
        let dir = crate::test_root().join(format!("studio-imx636-backlog-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("studio.json"), br#"{"n":0,"noise":{"mask":null,"mute":false}}"#).unwrap();
        let sh = Shared::new(dir.clone(), true);
        sh.view_worker_delay_us.store(5_000, Relaxed);
        let clips = Clips::new(sh.clone());
        let trig = Arc::new(Mutex::new(Trigger::new(crate::trigger::TrigCfg::default())));
        let link = FakeLink::new(payload, 8).hold(0);
        let pacer = FakeLink(link.0.clone());
        let backend = unievent_backend_imx636::Imx636::open(link, unievent_backend_imx636::Options::default()).unwrap();
        let start = Arc::new(Mutex::new(None::<Instant>));
        let (stopper, began) = (sh.clone(), start.clone());
        let feed = std::thread::spawn(move || {
            let at = Instant::now();
            *lock(&began) = Some(at);
            for k in 0..MS {
                std::thread::sleep((at + Duration::from_millis(k)).saturating_duration_since(Instant::now()));
                pacer.release(1);
            }
            std::thread::sleep(Duration::from_millis(200));
            stopper.camera_stop.store(true, std::sync::atomic::Ordering::Release);
        });
        let (watch, began) = (sh.clone(), start.clone());
        let seen = std::thread::spawn(move || {
            let (mut ages, mut last) = (Vec::new(), 0u32);
            while !watch.camera_stop.load(std::sync::atomic::Ordering::Acquire) {
                let at = *lock(&began);
                if let (Some(f), Some(at)) = (watch.frames.borrow().clone(), at) {
                    let now = at.elapsed().as_micros() as i64;
                    if f.seq != last {
                        last = f.seq;
                        if (1_000_000..(MS as i64 - 100) * 1000).contains(&now) {
                            ages.push(T0 as i64 + now - f.t_us);
                        }
                    }
                }
                std::thread::sleep(Duration::from_millis(3));
            }
            ages
        });
        let result = once_view(&sh, &clips, &trig, &mut Renderer::new(320, 320), &mut noise::Bufs::default(), backend, 0, View::Imx636);
        feed.join().unwrap();
        let ages = seen.join().unwrap();
        assert!(result.is_ok(), "{result:?}");
        let worst = ages.iter().copied().max().unwrap_or(i64::MAX);
        let period = lock(&sh.cfg).period_us();
        let scale = ci_time_scale();
        assert!(ages.len() as f64 > 20.0 / scale && worst as f64 <= 50_000.0 * scale + period as f64, "IMX636_PICTURE_AGE_MUST_STAY_WITHIN_ONE_FRAME_OF_50_MS: workers decode 600 packets/s of 1000, so the picture thins once a frame passes 50 ms; a frame handed to the browser socket shows events up to {worst} us after their capture: {ages:?}");
        assert!(lock(&sh.ledger).view_thinned > 0, "IMX636_PICTURE_THINNING_MUST_BE_DECLARED");
        drop(clips);
        drop(sh);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_9m_imx636_picture_thins_only_when_its_measured_age_passes_50_ms() {
        use unievent_backend_imx636::fake::FakeLink;
        const T0: u64 = 1_000_000;
        const MS: u64 = 4_000;
        const ROWS: u64 = 7;
        const SLOW: std::ops::Range<u64> = 2_000..2_600;
        const CALM_RENDER_US: u64 = 8_000;
        let mut payload = Vec::new();
        for k in 0..MS {
            let t = T0 + k * 1000;
            let mut w = vec![0x8000 | ((t >> 12) & 0xFFF) as u16, 0x6000 | (t & 0xFFF) as u16];
            for r in 0..ROWS {
                w.extend([((k * ROWS + r) % 720) as u16, 0x3000 | ((r & 1) << 11) as u16]);
                for _ in 0..40 {
                    w.extend([0x4FFF, 0x4FFF, 0x50FF]);
                }
            }
            payload.extend(w.iter().flat_map(|w| w.to_le_bytes()));
        }
        let transfer = payload.len() / MS as usize;
        let dir = crate::test_root().join(format!("studio-imx636-9m-age-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("studio.json"), br#"{"n":0,"noise":{"mask":null,"mute":false}}"#).unwrap();
        let sh = Shared::new(dir.clone(), true);
        let clips = Clips::new(sh.clone());
        let trig = Arc::new(Mutex::new(Trigger::new(crate::trigger::TrigCfg::default())));
        let link = FakeLink::new(payload, transfer).hold(0);
        let pacer = FakeLink(link.0.clone());
        let backend = unievent_backend_imx636::Imx636::open(link, unievent_backend_imx636::Options::default()).unwrap();
        let start = Arc::new(Mutex::new(None::<Instant>));
        let (stopper, began) = (sh.clone(), start.clone());
        let feed = std::thread::spawn(move || {
            let at = Instant::now();
            *lock(&began) = Some(at);
            for k in 0..MS {
                std::thread::sleep((at + Duration::from_millis(k)).saturating_duration_since(Instant::now()));
                stopper.view_render_delay_us.store(if SLOW.contains(&k) { 80_000 } else { CALM_RENDER_US }, Relaxed);
                pacer.release(1);
            }
            std::thread::sleep(Duration::from_millis(200));
            stopper.camera_stop.store(true, std::sync::atomic::Ordering::Release);
        });
        let (watch, began) = (sh.clone(), start.clone());
        let seen = std::thread::spawn(move || {
            let (mut rows, mut last) = (Vec::new(), 0u32);
            while !watch.camera_stop.load(std::sync::atomic::Ordering::Acquire) {
                let at = *lock(&began);
                if let (Some(f), Some(at)) = (watch.frames.borrow().clone(), at) {
                    let now = at.elapsed().as_micros() as i64;
                    if f.seq != last {
                        last = f.seq;
                        rows.push((now / 1000, T0 as i64 + now - f.t_us, lock(&watch.ledger).view_thinned));
                    }
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            rows
        });
        let result = once_view(&sh, &clips, &trig, &mut Renderer::new(320, 320), &mut noise::Bufs::default(), backend, 0, View::Imx636);
        feed.join().unwrap();
        let rows = seen.join().unwrap();
        assert!(result.is_ok(), "{result:?}");
        let calm: Vec<_> = rows.iter().filter(|r| (300..SLOW.start as i64 - 50).contains(&r.0)).collect();
        let worst = calm.iter().map(|r| r.1).max().unwrap_or(i64::MAX);
        assert!(calm.len() as f64 > 50.0 / ci_time_scale(), "the replay at 9 M ev/s with an 8 ms render draws the calm part: {} frames", calm.len());
        let before: Vec<_> = std::iter::once(&(-1, 0, 0)).chain(rows.iter().filter(|r| r.0 < SLOW.start as i64 - 50)).collect();
        let unexplained: Vec<_> = before.windows(2).filter(|w| w[1].2 > w[0].2).map(|w| w[1]).filter(|t| !before.iter().any(|r| r.1 > 50_000 - TICK_LEAD_US && (t.0 - 150..=t.0).contains(&r.0))).collect();
        assert!(unexplained.is_empty(), "IMX636_PICTURE_MUST_NOT_THIN_UNDER_50_MS: packets thinned with an 8 ms render while every frame of the 150 ms before was under 50 ms (worst calm frame {worst} us): {unexplained:?}");
        let thinned = lock(&sh.ledger).view_thinned;
        assert!(thinned > 0, "IMX636_PICTURE_MUST_THIN_WHEN_A_SLOW_RENDER_AGES_IT: nothing thinned with an 80 ms render: {rows:?}");
        let undelivered: u64 = lock(&sh.view_tally)["undelivered"].as_array().map_or(0, |v| v.iter().map(|r| r[1].as_u64().unwrap() - r[0].as_u64().unwrap() + 1).sum());
        assert_eq!(undelivered, thinned, "IMX636_THINNING_MUST_BE_DECLARED: the ledger counts {thinned} thinned packets and the picture's tally names {undelivered}");
        drop(clips);
        drop(sh);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn an_imx636_picture_decodes_every_packet_the_camera_sent_before_the_stop() {
        use std::sync::atomic::{AtomicBool, Ordering::Release};
        use unievent_backend_imx636::fake::FakeLink;
        const TRANSFERS: usize = 30;
        let payload = imx636_square(16_000_000, 300_000);
        let dir = crate::test_root().join(format!("studio-imx636-stop-drain-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("studio.json"), br#"{"n":0,"noise":{"mask":null,"mute":false}}"#).unwrap();
        let sh = Shared::new(dir.clone(), true);
        let clips = Clips::new(sh.clone());
        let trig = Arc::new(Mutex::new(Trigger::new(crate::trigger::TrigCfg::default())));
        let link = FakeLink::new(payload, 2000).hold(0);
        let camera = FakeLink(link.0.clone());
        let backend = unievent_backend_imx636::Imx636::open(link, unievent_backend_imx636::Options::default()).unwrap();
        let open = Arc::new(AtomicBool::new(false));
        let gate = Gated { inner: backend, open: open.clone() };
        let stream = {
            let (sh, clips, trig) = (sh.clone(), clips.clone(), trig.clone());
            std::thread::spawn(move || once_view(&sh, &clips, &trig, &mut Renderer::new(320, 320), &mut noise::Bufs::default(), gate, 0, View::Imx636))
        };
        camera.release(TRANSFERS);
        let deadline = Instant::now() + Duration::from_secs(10);
        while camera.state().transfers < TRANSFERS {
            assert!(Instant::now() < deadline, "the camera sent its transfers");
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(100));
        sh.camera_stop.store(true, Release);
        std::thread::sleep(Duration::from_millis(100));
        open.store(true, Release);
        assert!(stream.join().unwrap().is_ok());
        let deadline = Instant::now() + Duration::from_secs(3);
        let sent = loop {
            let n: u64 = lock(&sh.lane).iter().map(|p| u64::from(p.events)).sum();
            if lock(&sh.lane).len() >= TRANSFERS || Instant::now() > deadline { break n; }
            std::thread::sleep(Duration::from_millis(20));
        };
        let total = lock(&sh.live_stats).events_total;
        assert!(sent > 0 && lock(&sh.lane).len() >= TRANSFERS, "the ledger lane holds what the camera sent: {sent}");
        assert_eq!(total, sent, "IMX636_PICTURE_MUST_DRAIN_ITS_LANE_AT_THE_STOP: the picture decoded {total} of the {sent} events the ledger lane counted");
        drop(clips);
        drop(sh);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn the_imx636_view_bins_the_sensor_into_the_square_and_the_ledger_counts_vector_events() {
        let words: [u16; 12] = [0x8000, 0x6000, 719, 0x2000 | 1 << 11 | 1279, 0, 0x2000, 5, 0x3000 | 1 << 11 | 100, 0x4fff, 0x4003, 0x5001, 0x6001];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut seen = Vec::new();
        let b = Binning::into_view(unievent_backend_imx636::GEOMETRY);
        ViewDecoder::Evt3 { d: evt3_view(b.geometry), done: Default::default(), binning: b, loops: None }.decode(&bytes, None, &mut |x, y, p, _t| seen.push((x, y, p)));
        assert_eq!(seen.len(), 17, "{seen:?}");
        assert_eq!(seen[..2], [(319, 249, 1), (0, 70, 0)], "IMX636_VIEW_MUST_FIT_THE_SQUARE: the far corner and the origin of 1280x720");
        assert!(seen[2..].iter().all(|&(x, y, p)| y == 5 / b.bin + b.top && p == 1 && (25..=(100 + 31) / b.bin).contains(&x)), "{seen:?}");
        assert_eq!(crate::state::LanePacket::events_evt3(&bytes), 17, "IMX636_LEDGER_LANE_MUST_COUNT_VECTOR_EVENTS: two ADDR_X events and a 12 + 2 + 1 bit vector group");
    }

    #[test]
    fn imx636_sources_are_named_with_an_optional_serial() {
        assert_eq!(imx636_serial("imx636"), Some(None));
        assert_eq!(imx636_serial("imx636:"), Some(None));
        assert_eq!(imx636_serial("imx636:4108900123"), Some(Some("4108900123")));
        assert_eq!(imx636_serial("/dev/video0"), None);
        assert_eq!(imx636_serial("imx6360"), None);
        let b = Binning::into_view(unievent_backend_imx636::GEOMETRY);
        assert_eq!((b.bin, b.left, b.top, b.shown()), (4, 0, 70, [320, 180]));
    }

    fn sensor_mask(link: &unievent_backend_imx636::fake::FakeLink) -> Vec<(u16, u16)> {
        let s = link.state();
        (0..64u32).filter_map(|i| s.regs.get(&(0x9100 + 4 * i)).copied()).filter(|w| w >> 31 == 1).map(|w| ((w & 0x7ff) as u16, (w >> 16 & 0x3ff) as u16)).collect()
    }

    #[test]
    fn the_imx636_mask_file_is_programmed_and_declared_in_the_ledger_panel() {
        use unievent_backend_imx636::fake::FakeLink;
        let dir = crate::test_root().join(format!("studio-imx636-mask-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let csv = dir.join("hot_pixels.csv");
        std::fs::copy(concat!(env!("CARGO_MANIFEST_DIR"), "/../../crates/unievent-backend-imx636/tests/hot_pixels.csv"), &csv).unwrap();
        let mask = imx636_mask_file(&csv).unwrap();
        assert_eq!(mask.len(), 9);
        std::fs::write(dir.join("big.csv"), (0..65).map(|i| format!("{i},0\n")).collect::<String>()).unwrap();
        assert!(imx636_mask_file(&dir.join("big.csv")).is_err(), "IMX636_STUDIO_MASK_OVER_64_MUST_BE_REFUSED");
        std::fs::write(dir.join("studio.json"), br#"{"n":0,"noise":{"mask":null,"mute":false}}"#).unwrap();
        let sh = Shared::new(dir.clone(), true);
        lock(&sh.noise).imx636_file = mask.clone();
        let clips = Clips::new(sh.clone());
        let trig = Arc::new(Mutex::new(Trigger::new(crate::trigger::TrigCfg::default())));
        let file = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../../crates/unievent-raw/fixtures/fault_detect_evt3_control.raw")).unwrap();
        let mut rd = &file[..];
        let h = unievent_raw::RawHeader::read(&mut rd).unwrap();
        let link = FakeLink::new(file[h.header_bytes as usize..].to_vec(), 128);
        let watch = link.clone();
        let backend = imx636_open(&sh, link).unwrap();
        assert_eq!(sensor_mask(&watch), mask, "IMX636_STUDIO_MASK_MUST_REACH_THE_SENSOR");
        let stopper = sh.clone();
        let stop = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(1500));
            stopper.camera_stop.store(true, std::sync::atomic::Ordering::Release);
        });
        let result = once_view(&sh, &clips, &trig, &mut Renderer::new(320, 320), &mut noise::Bufs::default(), backend, 0, View::Imx636);
        stop.join().unwrap();
        assert!(result.is_ok(), "{result:?}");
        let l = lock(&sh.ledger);
        let a = l.live_accounting.clone().expect("the ledger panel's accounting");
        assert!(a["source_declarations"].as_array().is_some_and(|d| d.iter().any(|d| d["declaration"] == "SensorFilter { pixels: 9 }")), "IMX636_STUDIO_MASK_MUST_BE_DECLARED: {a}");
        let panel = l.json(true);
        drop(l);
        assert!(panel["summary"].as_str().is_some_and(|s| s.contains("the sensor mask holds 9 pixels")), "IMX636_STUDIO_MASK_MUST_SHOW_IN_THE_LEDGER_PANEL: {panel}");
        assert_ne!(panel["state"], "lossy", "a declared mask is no loss: {panel}");
        drop(clips);
        drop(sh);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn learn_noise_on_the_imx636_writes_the_sensor_mask_at_the_next_start() {
        use unievent_backend_imx636::fake::FakeLink;
        // 13 s of sensor time: pixel (1000, 600) fires every 1 ms, pixel (10, 10) every 100 ms
        let mut words: Vec<u16> = Vec::new();
        for ms in 0..13_000u32 {
            let t = ms * 1000;
            words.extend([0x8000 | (t >> 12 & 0xfff) as u16, 0x6000 | (t & 0xfff) as u16, 600, 0x2000 | 1 << 11 | 1000]);
            if ms % 100 == 0 {
                words.extend([10, 0x2000 | 10]);
            }
        }
        let payload: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let dir = crate::test_root().join(format!("studio-imx636-learn-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("studio.json"), br#"{"n":0,"noise":{"mask":null,"mute":false}}"#).unwrap();
        let sh = Shared::new(dir.clone(), true);
        lock(&sh.noise).imx636_file = vec![(5, 5)];
        let clips = Clips::new(sh.clone());
        let trig = Arc::new(Mutex::new(Trigger::new(crate::trigger::TrigCfg::default())));
        let link = FakeLink::new(payload, 1024).hold(0);
        let pace = link.clone();
        let backend = imx636_open(&sh, link).unwrap();
        let run = {
            let (sh, clips, trig) = (sh.clone(), clips.clone(), trig.clone());
            std::thread::spawn(move || once_view(&sh, &clips, &trig, &mut Renderer::new(320, 320), &mut noise::Bufs::default(), backend, 0, View::Imx636))
        };
        let until = |what: &str, ok: &dyn Fn() -> bool| {
            let deadline = Instant::now() + Duration::from_secs(30);
            while !ok() {
                assert!(Instant::now() < deadline, "{what}: {}", lock(&sh.noise).json());
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        until("the camera start", &|| lock(&sh.noise).cam == 1);
        lock(&sh.noise).new_learn();
        sh.noise_changed();
        until("IMX636_LEARN_NOISE_MUST_COUNT_WITH_THE_START_MASK_ON", &|| lock(&sh.noise).learn.as_ref().is_some_and(|l| l.phase == "counting"));
        let deadline = Instant::now() + Duration::from_secs(60);
        while lock(&sh.noise).learn.is_some() {
            assert!(Instant::now() < deadline, "IMX636_LEARN_NOISE_MUST_FINISH: {}", lock(&sh.noise).json());
            pace.release(1);
            std::thread::sleep(Duration::from_millis(10));
        }
        let result = run.join().unwrap();
        let r = lock(&sh.noise).result.clone().expect("a Learn noise result");
        assert_eq!(r["message"], "2 noisy pixels muted (1 new), noise 1,010 to 10 events/s.", "IMX636_LEARN_NOISE_MUST_COUNT_SENSOR_PIXELS: {r}");
        assert_eq!(result.as_deref(), Ok(IMX636_MASK_RESTART), "IMX636_LEARNED_MASK_MUST_START_THE_CAMERA_AGAIN");
        let kept = std::fs::read_to_string(dir.join("masks").join(noise::IMX636_MASK_FILE)).expect("IMX636_LEARNED_MASK_MUST_BE_KEPT_IN_THE_DATA_DIR");
        assert_eq!(unievent_backend_imx636::capture::read_mask(&kept).unwrap(), [(5, 5), (1000, 600)], "IMX636_LEARNED_MASK_MUST_BE_KEPT_IN_THE_DATA_DIR");
        let next = FakeLink::new(vec![0x00, 0x80], 1024);
        let watch = next.clone();
        drop(imx636_open(&sh, next).unwrap());
        assert_eq!(sensor_mask(&watch), [(5, 5), (1000, 600)], "IMX636_LEARNED_MASK_MUST_REACH_THE_SENSOR_AT_THE_NEXT_START");
        drop(clips);
        drop(sh);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn learn_noise_asked_before_the_imx636_loop_reads_the_noise_state_counts_in_this_start() {
        use unievent_backend_imx636::fake::FakeLink;
        let mut words: Vec<u16> = Vec::new();
        for ms in 0..2_000u32 {
            let t = ms * 1000;
            words.extend([0x8000 | (t >> 12 & 0xfff) as u16, 0x6000 | (t & 0xfff) as u16, 600, 0x2000 | 1 << 11 | 1000]);
        }
        let payload: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let dir = crate::test_root().join(format!("studio-imx636-learn-early-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("studio.json"), br#"{"n":0,"noise":{"mask":null,"mute":false}}"#).unwrap();
        let sh = Shared::new(dir.clone(), true);
        let clips = Clips::new(sh.clone());
        let trig = Arc::new(Mutex::new(Trigger::new(crate::trigger::TrigCfg::default())));
        let link = FakeLink::new(payload, 1024).hold(0);
        let backend = imx636_open(&sh, link).unwrap();
        lock(&sh.noise).new_learn();
        sh.noise_changed();
        let run = {
            let (sh, clips, trig) = (sh.clone(), clips.clone(), trig.clone());
            std::thread::spawn(move || once_view(&sh, &clips, &trig, &mut Renderer::new(320, 320), &mut noise::Bufs::default(), backend, 0, View::Imx636))
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        while !lock(&sh.noise).learn.as_ref().is_some_and(|l| l.phase == "counting") {
            assert!(Instant::now() < deadline, "IMX636_LEARN_NOISE_ASKED_AT_THE_START_MUST_COUNT: {}", lock(&sh.noise).json());
            std::thread::sleep(Duration::from_millis(5));
        }
        sh.camera_stop.store(true, std::sync::atomic::Ordering::Release);
        let result = run.join().unwrap();
        assert!(result.is_ok(), "{result:?}");
        drop(clips);
        drop(sh);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_new_explicit_clock_epoch_ends_learn_before_its_packet_counts() {
        use unievent_contract::{ClockReason, Coverage, Extensions, Packet, Record};
        use unievent_core::{BootId, ClockEpochId, ConfigEpochId, ConfigRef, StreamId};
        let raw = [0u8; 8];
        let pk = |boot, epoch, clock: bool| Packet {
            stream: StreamId(1), boot: BootId(boot), contract: 0, seq: 1, clock_epoch: ClockEpochId(epoch), tick_hz: 1_000_000, ticks: None,
            config: ConfigRef::Transition(ConfigEpochId(0)), coverage: Coverage::Packet, evidence: (&[][..]).into(), extensions: Extensions::NONE,
            record: if clock { Record::Clock { wrap_bits: 34, reason: ClockReason::Restart } } else { Record::RawPacket(&raw) },
        };
        let mut c = ClockId::default();
        assert!(!c.restarts(&pk(1, 1, true)), "the camera start's own Clock record");
        assert!(!c.restarts(&pk(1, 1, false)));
        let mut l = noise::Learner::armed(7, 1, 0);
        let mut epoch = 0;
        assert!(l.begin(2, true, Some(1_000), epoch));
        for (p, what) in [(pk(1, 2, false), "another clock epoch"), (pk(1, 2, true), "a Clock record"), (pk(2, 2, false), "another boot")] {
            assert!(c.restarts(&p), "{what}");
            epoch += 1;
            assert!(l.evidence(epoch, false, 0).is_some(), "{what} ends Learn");
        }
        assert!(!c.restarts(&pk(2, 2, false)), "the same clock goes on");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_session_admits_the_picture_ledger_and_recorder_lanes() {
        use unievent_session::{Builder, Config, Refused};
        let cfg = Config { slots: SLOTS, slot_bytes: 1 << 16, max_bytes: 1 << 16, ..Config::default() };
        let mut b = Builder::new(cfg).unwrap();
        assert!(b.subscribe("view", VIEW_LANE).is_ok());
        assert!(b.subscribe("ledger", LEDGER_LANE).is_ok());
        assert!(b.subscribe("record", RECORD_LANE).is_ok(), "the recorder's lane has the same budget as a subscription");
        // and nothing is left over: one more packet of credit is refused
        let one = unievent_session::Lane { credits: 1, control: 2, policy: unievent_session::Policy::DropNewest };
        assert!(matches!(b.subscribe("extra", one), Err(Refused::Reserve)));
    }

    /// The live path gives the motion trigger every event the sensor sent, before the picture's filter, so its
    /// 20 ms counts (and with them every recording boundary) are the same in Show everything, Clean and Max clean.
    #[test]
    fn the_motion_trigger_counts_what_the_sensor_sent_whatever_the_picture_keeps() {
        use crate::trigger::BIN_US;
        // isolated events with no neighbours: the picture's filters hide most of them
        let events: Vec<(u16, u16, i64)> = (0..20_000i64).map(|k| (((k * 97) % 320) as u16, ((k * 61) % 320) as u16, k * 50)).collect();
        let mut runs = Vec::new();
        for mode in [None, Some(noise::Mode::Clean), Some(noise::Mode::Max)] {
            let mut nb = noise::Bufs::default();
            let mut vf = mode.map(|m| noise::View::new(&mut nb.state, &nb.mask, m, Default::default()).unwrap());
            let (mut b, mut mc, mut lr, mut acc) = (Bin::default(), MotionCounts::new(320, 320), None, Accum::new(320, 320));
            mc.set_area(None);
            for &(x, y, t) in &events {
                sensor_event(x, y, 1, t, &mut b, &mut mc, &mut lr, vf.as_mut(), &mut acc);
            }
            if let Some(v) = vf.as_mut() {
                v.flush(&mut |x, y, p, t| {
                    acc.push(x, y, p, t);
                    b.shown += 1;
                });
            }
            let counts: Vec<u32> = (0..50).map(|k| mc.take(k * BIN_US)).collect();
            runs.push((counts, b.shown, b.ev));
        }
        let raw: Vec<u32> = (0..50).map(|k| events.iter().filter(|e| e.2.div_euclid(BIN_US) == k).count() as u32).collect();
        for (c, _, ev) in &runs {
            assert_eq!(c, &raw);
            assert_eq!(*ev, events.len() as u64);
        }
        assert_eq!(runs[0].1, events.len() as u64);
        assert!(runs[2].1 < runs[0].1 / 2, "Max clean hides most of them from the picture: {} of {}", runs[2].1, runs[0].1);
    }

    /// Packets every 5 ms, sensor time = host time + 1 s, arrival jitter up to 2 ms.
    fn fed(c: &mut Clock, upto_ms: u64) -> i64 {
        for k in 0..upto_ms / 5 {
            let wall = k * 5_000 + (k * 7 % 3) * 1_000;
            c.sample(wall, (k * 5_000) as i64 + 1_000_000);
        }
        (upto_ms as i64 / 5 - 1) * 5_000 + 1_000_000
    }

    #[test]
    fn clock_steps_one_period_and_never_passes_data() {
        let mut n = Clock { newest: true, ..Clock::default() };
        n.sample(0, 1_000);
        assert_eq!(n.t(16_667, 50_000, 16_667), Some((50_000, 16_667)), "LIVE_PICTURE_MUST_SHOW_THE_NEWEST_DATA");
        assert_eq!(n.t(33_333, 49_000, 16_667), Some((50_000, 0)), "never back");
        assert_eq!(n.t(50_000, 70_000, 16_667), Some((70_000, 20_000)));
        let mut c = Clock::default();
        let newest = fed(&mut c, 2_000);
        let p = 16_667;
        let (t1, _) = c.t(1_990_000, newest, p).unwrap();
        let (t2, s2) = c.t(1_990_000 + p as u64, newest + 20_000, p).unwrap();
        assert!(t1 <= newest);
        assert_eq!(t2 - t1, p, "one period of sensor time per frame");
        assert_eq!(s2, p);
        assert!(c.delay_us >= 4_000.0 && c.delay_us <= 6_000.0, "delay {}", c.delay_us);
        let (t3, _) = c.t(1_990_000 + 2 * p as u64, newest + 20_000, p).unwrap();
        assert!(t3 <= newest + 20_000 && t3 >= t2);
    }

    #[test]
    fn steps_stay_exact_while_the_target_wobbles_and_correct_once_past_the_band() {
        let mut c = Clock::default();
        let p = 16_667i64;
        let mut wall = 0u64;
        let mut hi = 1_000_000i64;
        let mut ts = Vec::new();
        // 3,000 frames (50 s); the sensor clock runs 360 ppm fast against the host (18 ms over the run, two band widths)
        // and arrivals jitter by up to 3 ms
        for f in 0..3_000u64 {
            for _ in 0..3 {
                wall += 5_555;
                hi += 5_557;
                c.sample(wall + (f * 13 % 4) * 1_000, hi);
            }
            let (t, step) = c.t(wall, hi, p).unwrap();
            assert!(t <= hi, "never past the newest data");
            if let Some(&(lt, _)) = ts.last() {
                assert!(t >= lt, "never back");
                assert!(step == p || step == 0 || step == 2 * p || t == hi, "frame {f}: step {step}");
            }
            ts.push((t, step));
        }
        let off = ts.iter().skip(1).filter(|x| x.1 != p).count();
        assert!((1..=3).contains(&c.corrections), "{} corrections for 18 ms of drift", c.corrections);
        assert!(off <= 6, "{off} frames off one period");
        assert_eq!(c.resyncs, 0);
    }

    #[test]
    fn a_far_target_is_taken_at_once_and_newest_holds() {
        let mut c = Clock::default();
        let newest = fed(&mut c, 2_000);
        let p = 16_667;
        let (t1, _) = c.t(1_990_000, newest, p).unwrap();
        // the data stops: the playhead holds at the newest event
        let (t2, s2) = c.t(1_990_000 + 10 * p as u64, t1 + 3_000, p).unwrap();
        assert_eq!(t2, t1 + 3_000);
        assert!(s2 < p);
        c.sample(3_000_000, 3_000_000 + 1_000_000);
        let (t3, _) = c.t(3_000_000, 4_000_000, p).unwrap();
        assert!(t3 > t2 + 200_000, "a target 1 s on is taken at once");
        assert_eq!(c.resyncs, 1);
    }
}

#[cfg(all(test, target_os = "linux"))]
#[path = "accounting_tests.rs"]
mod accounting_tests;
