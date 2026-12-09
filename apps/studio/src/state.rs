//! What the threads share: settings, the newest frame, meters inputs, the ring, the transport, and the settings file.

use crate::engine::{lock, Frame, RenderCfg};
use crate::ring::Ring;
use crate::views::ViewsCfg;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};
use tokio::sync::{broadcast, watch};

/// Rendered frames kept for snapshots (2 s at 60 fps).
pub const RECENT: usize = 120;
/// Rate history: 600 bins of 100 ms (the 60 s graph).
pub const HIST: usize = 600;

#[derive(Clone, Debug, Serialize, Default)]
pub struct SourceInfo {
    /// live or file.
    pub kind: String,
    pub name: String,
    /// starting, streaming, camera_missing, camera_lost, playing, error.
    pub state: String,
    pub message: Option<String>,
    pub geometry: [u16; 2],
    pub path: Option<String>,
    pub restarts: u64,
    pub sensor: Option<SensorInfo>,
}

#[derive(Clone, Debug, Serialize, Default, PartialEq, Eq)]
pub struct SensorInfo {
    pub name: String,
    pub format: String,
    pub geometry: [u16; 2],
    pub bin: u16,
    pub shown: [u16; 2],
}

/// Live rates the live thread publishes every 100 ms bin.
#[derive(Clone, Debug, Default, Serialize)]
pub struct LiveStats {
    pub ev_s: u64,
    pub on_s: u64,
    pub bw_mbps: f64,
    pub events_total: u64,
    /// Newest sensor time decoded, and the display time the steady clock shows (us).
    pub t_newest_us: i64,
    pub t_display_us: i64,
    pub delay_ms: f64,
    pub packets: u64,
    pub render_fps: u32,
    /// Events the noise filter let through to the picture: per second, and since the start.
    pub shown_s: u64,
    pub shown_total: u64,
}

/// The loss counters the SDK hands this viewer (the live `ledger` subset).
#[derive(Clone, Debug, Default, Serialize)]
pub struct Ledger {
    pub lost_frames: u64,
    pub coverage_gaps: u64,
    #[serde(skip)]
    pub lost_frames_boot: u64,
    pub time_breaks: u64,
    #[serde(skip)]
    pub time_breaks_boot: u64,
    pub source_lost: u64,
    pub starved: u64,
    pub oversize: u64,
    pub uncertain: u64,
    /// Packets this display lane skipped (DropOldest): display loss, never data loss.
    pub view_thinned: u64,
    /// The record branch: packets it holds, packets it missed.
    pub rec_written: u64,
    pub rec_unwritten: u64,
    pub last_loss_utc: Option<String>,
    pub holes: u64,
    pub out_of_range: u64,
    pub reserved: u64,
    pub before_base: u64,
    /// Events the noise filter kept out of the picture: display only, never a loss (recordings keep them).
    pub filtered_display: u64,
    pub filter_masked: u64,
    pub filter_unsupported: u64,
    /// The noise choice, as the page names it.
    pub filter_label: String,
    /// What the player's noise filter hid from the replayed picture (clips, the replay buffer, files).
    pub replay_filtered: u64,
    pub replay_label: String,
    /// The file reader's full SDK ledger, captured once by the indexing pass (not recounted by playback).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sdk: Option<Value>,
    /// Unique source events lost, as the SDK bounds them. None is an unknown upper bound, never zero.
    pub events_lost: u64,
    pub events_lost_hi: Option<u64>,
    #[serde(skip)]
    pub sdk_clean: bool,
    /// The only SDK incident is the declared end of a fully read file.
    #[serde(skip)]
    pub sdk_end_declared: bool,
    /// True only after the current camera start has delivered RAW data. Restarting clears it.
    #[serde(skip)]
    pub live_ready: bool,
    /// Current camera generation, with SDK capture and session/record accounting kept apart from display counters.
    pub live_accounting: Option<Value>,
    pub live_history: VecDeque<Value>,
    pub live_history_dropped: u64,
    pub live_unverified_generations: u64,
    pub live_lossy_generations: u64,
    /// Decoder clock anomalies from the display lane, independent of source evidence above.
    pub display_time_breaks: u64,
    /// Declared IMX636 sensor settings: each camera start and each change, with the sensor time it took effect.
    pub sensor_settings: VecDeque<Value>,
    pub sensor_settings_dropped: u64,
    /// The sensor settings in force that drop events on the sensor (STC, anti-flicker, rate limit, region).
    pub sensor_dropping: Vec<String>,
    /// Totals of the camera generations before the current one; the live counters add the current one to these.
    #[serde(skip)]
    pub live_base: LiveBase,
}

/// Loss and record totals carried across camera generations, so a restart never erases an earlier loss.
#[derive(Clone, Debug)]
pub struct LiveBase {
    pub source_lost: u64,
    pub starved: u64,
    pub oversize: u64,
    pub rec_written: u64,
    pub rec_unwritten: u64,
    pub events_lost: u64,
    /// None once any generation's upper bound was unknown.
    pub events_lost_hi: Option<u64>,
    pub lost_frames: u64,
    pub coverage_gaps: u64,
}

impl Default for LiveBase {
    fn default() -> Self {
        Self { source_lost: 0, starved: 0, oversize: 0, rec_written: 0, rec_unwritten: 0, events_lost: 0, events_lost_hi: Some(0), lost_frames: 0, coverage_gaps: 0 }
    }
}

impl Ledger {
    /// One plain line on the display filter, apart from the losses.
    pub fn display_line(&self) -> String {
        if self.filter_label.is_empty() || self.filter_label == crate::noise::Mode::All.label() {
            "Nothing is filtered for display (Show everything).".to_string()
        } else {
            format!(
                "Filtered for display only: {} events by the noise filter ({}). The recorder receives packets before this display filter; acquisition and recording loss are reported separately.",
                crate::noise::group(self.filtered_display),
                self.filter_label
            )
        }
    }
    pub fn lossy(&self) -> bool {
        self.lost_frames + self.coverage_gaps + self.source_lost + self.starved + self.oversize + self.uncertain + self.holes + self.rec_unwritten > 0 || (self.sdk.is_some() && !self.sdk_clean && !self.sdk_end_declared)
    }
    pub fn json(&self, live: bool) -> Value {
        let live_state = self.live_accounting.as_ref().and_then(|v| v["state"].as_str());
        let waiting = if live { !self.live_ready && self.live_accounting.as_ref().is_none_or(|v| v["terminal"] != true) } else { self.sdk.is_none() };
        let state = if live {
            if live_state == Some("lossy") || self.live_lossy_generations > 0 { "lossy" } else if waiting { "waiting" } else { live_state.unwrap_or("unknown") }
        } else if waiting { "waiting" } else if self.lossy() { "lossy" } else if !self.sdk_clean && self.sdk_end_declared { "unknown" } else { "clean" };
        let summary = if waiting {
            if live { "Waiting for the camera to start and deliver data.".to_string() } else { "Waiting for the SDK to read the file's loss ledger.".to_string() }
        } else if !live {
            match (self.events_lost, self.events_lost_hi) {
                _ if self.sdk_end_declared => {
                    "Lossy, declared: the SDK read the whole file; a file alone cannot prove the camera stopped at its last byte, so events after it are unknown.".to_string()
                }
                (0, Some(0)) if self.sdk_clean => "Nothing lost: the SDK file ledger marks no loss.".to_string(),
                (0, Some(0)) => "The SDK file ledger marks anomalies; it reports 0 lost events.".to_string(),
                (n, Some(hi)) if n == hi => format!("The file marks {n} lost events in the SDK ledger."),
                (n, Some(hi)) => format!("The file marks between {n} and {hi} lost events in the SDK ledger."),
                (0, None) => "The file's lost event count is unknown in the SDK ledger (including its end).".to_string(),
                (n, None) => format!("The file marks at least {n} lost events in the SDK ledger; the total is unknown (including its end)."),
            }
        } else {
            match state {
                "clean" => format!("The SDK capture and recorder ledgers mark no loss through packet {} of camera generation {}.",
                    self.live_accounting.as_ref().map_or(0, |v| v["last_seq"].as_u64().unwrap_or(0)),
                    self.live_accounting.as_ref().map_or(0, |v| v["generation"].as_u64().unwrap_or(0))),
                "lossy" => "The SDK capture or recorder ledger reports loss or an undeclared anomaly. See the source and record accounting.".to_string(),
                "declared_uncertain" => "The session and recorder lost nothing. The source's wire carries no packet numbers, so network loss before Studio cannot be counted.".to_string(),
                _ => "Acquisition loss is unverified: the SDK source ledger or session completion is incomplete. Display counters cannot prove that nothing was lost.".to_string(),
            }
        };
        let filtered = self.live_accounting.as_ref().filter(|_| live).and_then(|v| v["sensor_filter_pixels"].as_u64()).unwrap_or(0);
        let summary = if filtered > 0 {
            format!("{summary} Declared sensor filter: the sensor mask holds {} pixels, which send no events on purpose (not counted as loss).", crate::noise::group(filtered))
        } else {
            summary
        };
        let mut v = serde_json::to_value(self).unwrap_or(Value::Null);
        v["state"] = json!(state);
        v["summary"] = json!(summary);
        v["view_thinned_packets"] = json!(self.view_thinned);
        let scope = if live { "display" } else { "file" };
        v["decoder"] = json!({ "scope": scope, "out_of_range": self.out_of_range, "reserved": self.reserved, "before_base": self.before_base, "holes": self.holes, "time_breaks": self.display_time_breaks });
        if live { v["display_decoder"] = v["decoder"].clone(); }
        v["display_line"] = json!(self.display_line());
        v["replay_line"] = json!(if self.replay_label.is_empty() || self.replay_label == crate::noise::Mode::All.label() {
            "Nothing is filtered in the replayed picture (Show everything).".to_string()
        } else {
            format!("Hidden in the replayed picture so far: {} events, by the noise filter ({}). Replay filtering leaves the file on disk unchanged.", crate::noise::group(self.replay_filtered), self.replay_label)
        });
        v
    }
}

/// What the main view shows, as the client mirrors it.
#[derive(Clone, Debug, Serialize)]
pub struct Transport {
    /// live, ring (paused or replaying inside the replay buffer), clip (a recording), or file.
    pub mode: &'static str,
    /// Event extent inside the padded 320x320 canvas, after integer shrinking.
    pub geometry: [u16; 2],
    /// Original sensor coordinates are divided by this factor for display; never below 1.
    pub shrink_factor: u16,
    pub playing: bool,
    pub speed: f64,
    pub speed_eff: f64,
    pub capped: bool,
    /// Playhead in sensor us (absolute ticks for ring and live; absolute for clips too, `t0_us` is the clip start).
    pub t_us: i64,
    pub t0_us: i64,
    pub t1_us: i64,
    pub clip: Option<Value>,
    pub loop_ab: Option<(i64, i64)>,
    pub looping: bool,
    pub ended: bool,
    pub indexed: f64,
    pub decimated: bool,
    pub message: Option<String>,
    /// The view owner's generation (a player open or close bumps it); frames carry its low byte (header byte 37).
    pub gen: u32,
    /// Events per second the noise filter lets through to the picture at the playhead.
    pub shown_s: u64,
    /// The picture's history was cut by the accumulator's event bound (the display, not the data).
    pub truncated: bool,
    /// Playhead rates (ev/s total and ON) for a clip.
    pub ev_s: u64,
    pub on_s: u64,
    pub bw_mbps: f64,
    pub unreadable: Vec<String>,
}

impl Default for Transport {
    fn default() -> Self {
        Transport {
            mode: "live",
            geometry: [320, 320],
            shrink_factor: 1,
            playing: true,
            speed: 1.0,
            speed_eff: 1.0,
            capped: false,
            t_us: 0,
            t0_us: 0,
            t1_us: 0,
            clip: None,
            loop_ab: None,
            looping: false,
            ended: false,
            indexed: 1.0,
            decimated: false,
            message: None,
            gen: 0,
            shown_s: 0,
            truncated: false,
            ev_s: 0,
            on_s: 0,
            bw_mbps: 0.0,
            unreadable: Vec::new(),
        }
    }
}

/// Settings that persist in `<data>/studio.json`.
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct Persist {
    pub render: Option<RenderCfg>,
    pub views: Option<ViewsCfg>,
    pub sensor: Option<Value>,
    pub trigger: Option<Value>,
    pub ring: Option<Value>,
    pub disk: Option<Value>,
    pub n: u64,
    #[serde(default)]
    pub noise: Option<Value>,
}

pub struct Shared {
    pub cfg: Mutex<RenderCfg>,
    pub views: Mutex<ViewsCfg>,
    /// Clients on the Representations page and the largest tile they asked for (device pixels).
    pub views_clients: AtomicU64,
    pub views_px: AtomicU64,
    pub deflate_clients: AtomicU64,
    pub frames: watch::Sender<Option<Arc<Frame>>>,
    pub meters: watch::Sender<Arc<String>>,
    /// One-off events for toasts (`event` messages) and list changes.
    pub events: broadcast::Sender<Arc<String>>,
    pub recent: Mutex<VecDeque<Arc<Frame>>>,
    pub hist: Mutex<VecDeque<[u64; 2]>>,
    pub seq: AtomicU32,
    /// The player draws the main view (ring or clip); else the live view does.
    pub player_active: AtomicBool,
    pub source: Mutex<SourceInfo>,
    pub control: Mutex<Option<Arc<dyn unievent_backend::Control>>>,
    pub live_stats: Mutex<LiveStats>,
    pub camera_stop: AtomicBool,
    pub camera_generation: AtomicU64,
    pub camera_generation_started_mono_us: AtomicU64,
    pub camera_last_packet_mono_us: AtomicU64,
    pub camera_packets: AtomicU64,
    pub camera_events: AtomicU64,
    pub source_events: AtomicU64,
    pub camera_last_event_mono_us: AtomicU64,
    pub ledger: Mutex<Ledger>,
    pub ring: Arc<Mutex<Ring>>,
    pub slot_meter: Mutex<Option<(Arc<unievent_session::SlotMemory>, u64)>>,
    pub contract: Mutex<Option<unievent_contract::BackendContract<'static>>>,
    pub transport: Mutex<Transport>,
    pub data_dir: PathBuf,
    pub t0: Instant,
    pub n: AtomicU64,
    pub lists_rev: AtomicU64,
    pub live: bool,
    pub persist: Mutex<Persist>,
    /// The newest live frame drawn while the trigger ran, at the rate peak (for the motion snapshot).
    pub peak_frame: Mutex<Option<Arc<Frame>>>,
    /// Who owns the main view: (the player, the owner generation). Taken around every publication, so a frame of the
    /// previous owner is never published after the next owner's first.
    pub owner: Mutex<(bool, u32)>,
    /// The newest frame carrying Representations tiles (they are drawn at 30 per second on the Pi, the view at 60).
    pub latest_tiles: Mutex<Option<Arc<Frame>>>,
    /// Actual tile bundles published. Read with latest_tiles locked to pair the counter with its frame.
    pub tiles_published: AtomicU64,
    /// The noise chain (noise.rs) and its generation: any change of mode, mask or Learn noise phase bumps it.
    pub noise: Mutex<crate::noise::Noise>,
    pub noise_gen: AtomicU64,
    /// The sensor owner's queue (sensor.rs): all sensor I/O goes through it.
    pub sensor_q: crate::sensor::Queue,
    /// The STC transactions of this camera start and their Config records (sensor.rs `TxLog`).
    pub tx_log: Mutex<crate::sensor::TxLog>,
    pub sensor: Mutex<crate::sensor::SensorState>,
    pub heavy: Arc<tokio::sync::Semaphore>,
    pub import_bytes: AtomicU64,
    /// The session's ledger lane: every packet the sensor sent (camera generation, sequence, events, payload hash),
    /// the newest `LANE_KEEP`, taken apart from the recorder, the ring and the writer, so a recording can be checked
    /// against it.
    pub lane: Mutex<VecDeque<LanePacket>>,
    /// The newest packet sequence the ledger lane received in this camera start.
    pub last_seq: AtomicU64,
    /// The newest sensor time the live picture decoded, in microseconds.
    pub newest_sensor_us: AtomicI64,
    pub imx636_ctl: Mutex<Option<unievent_backend_imx636::control::Controls>>,
    pub view_worker_delay_us: Arc<std::sync::atomic::AtomicU64>,
    pub view_render_delay_us: AtomicU64,
    pub view_tally: Mutex<serde_json::Value>,
    /// The opened IMX636's controls, until its stream's generation exists (live.rs `imx636_stream`).
    pub imx636_next: Mutex<Option<unievent_backend_imx636::control::Controls>>,
    /// One IMX636 command or camera-start declaration at a time (imx636.rs): write, read-back, state and ledger.
    pub imx636_cmd: Mutex<()>,
    /// The packets this camera start's ledger lane has seen; a change is confirmed against its own start's only.
    pub imx636_cursor: Mutex<Option<Arc<AtomicU64>>>,
    pub raw_drains: crate::viewpool::Drains,
    /// The IMX636 settings every camera start writes: factory, then each change that held (a failed one is unknown).
    pub imx636_want: Mutex<unievent_backend_imx636::control::Settings>,
    /// Sensor states, each from the packet after `seq` of camera start `cam` (a write in progress is a state too:
    /// nothing earlier holds once it begins): a clip reads the state in force at its first packet and every change
    /// during it. The notes the replay buffer and the clips being written need are kept ([`Shared::sensor_note`]).
    pub sensor_log: Mutex<VecDeque<SensorNote>>,
    /// Clips being written and the first packet each holds (camera start, sequence).
    pub sensor_holds: Mutex<HashMap<String, (u64, u64)>>,
    /// The sensor owner was given up on (sensor.rs `run_owner`): the live thread restarts the camera.
    pub restart_camera: std::sync::atomic::AtomicBool,
    /// Upload admission is separate from disk/compute admission.
    pub snapshot_uploads: Arc<tokio::sync::Semaphore>,
    pub import_uploads: Arc<tokio::sync::Semaphore>,
    pub receive_deadline_ms: AtomicU64,
    /// A WebSocket session that sends nothing for this long is closed.
    pub ws_idle_ms: AtomicU64,
    #[cfg(test)]
    pub snapshot_test_space: Mutex<Option<(u64, u64)>>,
    /// Small disk reads retain their slot until the blocking work actually ends.
    pub read_slots: Arc<tokio::sync::Semaphore>,
    /// One output deadline shared by live and player renderers.
    pub tile_deadline: Mutex<Option<Instant>>,
    /// Where [`Shared::journal`] writes: stderr (the service journal) when `None`; tests collect the lines instead.
    pub journal_sink: Mutex<Option<Arc<Mutex<Vec<String>>>>>,
    /// Why Studio asked to exit (see [`Shared::fatal`]); `None` while all is well.
    pub fatal: Mutex<Option<String>>,
    pub fatal_notify: tokio::sync::Notify,
    /// Settings waiting for the writer thread (see [`Shared::save`]).
    pub saves: Arc<SaveQueue>,
    /// Called by the writer thread before each write (tests hold the writer with it).
    #[cfg(test)]
    pub before_write: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    /// The name of the thread that last wrote the settings file (tests check it is the writer's, not the caller's).
    #[cfg(test)]
    pub last_writer: Mutex<Option<String>>,
    #[cfg(test)]
    pub after_save: Mutex<Option<std::sync::mpsc::Sender<()>>>,
}

/// The newest settings text waiting to be written, and whether the writer is writing now.
#[derive(Default)]
pub struct SaveQueue {
    state: Mutex<SaveState>,
    wake: Condvar,
    idle: Condvar,
}

#[derive(Default)]
struct SaveState {
    pending: Option<String>,
    writing: bool,
}

/// Lets the first call through, then one call per `every`; [`Limiter::reset`] starts a new episode.
pub struct Limiter {
    every: Duration,
    last: Option<Instant>,
}

impl Limiter {
    pub fn new(every: Duration) -> Limiter {
        Limiter { every, last: None }
    }
    pub fn due(&mut self, now: Instant) -> bool {
        if self.last.is_some_and(|t| now.saturating_duration_since(t) < self.every) {
            return false;
        }
        self.last = Some(now);
        true
    }
    pub fn reset(&mut self) {
        self.last = None;
    }
}

/// Sensor notes kept whatever the holds; beyond it only the ones a hold needs, up to the hard bound.
pub const NOTES_SOFT: usize = 512;
pub const NOTES_HARD: usize = 8192;

/// Drops notes from the front while more than `NOTES_SOFT` are kept, stopping at the first one a hold needs (the
/// state in force at a held packet: the newest note of the hold's camera start before it); past `NOTES_HARD` even
/// those go, and the clips they held report the history as unavailable.
pub fn prune_notes(l: &mut VecDeque<SensorNote>, holds: &[(u64, u64)]) {
    while l.len() > NOTES_SOFT {
        let f = &l[0];
        let next = l.get(1).filter(|n| n.cam == f.cam);
        let needed = holds.iter().any(|&(c, s)| c == f.cam && f.seq < s && next.is_none_or(|n| n.seq >= s));
        if needed && l.len() <= NOTES_HARD {
            break;
        }
        l.pop_front();
    }
}

/// One confirmed sensor state (mask and anti-flicker), in force from the packet after `seq`.
#[derive(Clone, Debug)]
pub struct SensorNote {
    pub cam: u64,
    pub seq: u64,
    pub utc: String,
    pub state: Value,
    /// The mask on the sensor in this state, kept as a reference so the log stays small; clips list its pixels.
    pub mask: Option<Arc<crate::noise::Mask>>,
}

/// Packets the ledger lane keeps (about 2 min at 1,000 packets per second).
pub const LANE_KEEP: usize = 120_000;

/// One packet as the ledger lane received it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LanePacket {
    pub gen: u64,
    pub seq: u64,
    pub events: u32,
    pub hash: u64,
}

impl LanePacket {
    /// The events in an EVT 2.1 payload and an FNV-1a hash of its bytes. Events are counted without decoder state:
    /// each CD word (type 0 or 1 in bits 63..60, little-endian 64-bit words) carries one event per set bit of its
    /// 32-bit valid mask, so a packet counts the same alone as in its stream.
    pub fn digest(raw: &[u8]) -> (u32, u64) {
        let mut h = crate::engine::Fnv::default();
        h.add(raw);
        (Self::events(raw), h.0)
    }

    pub fn digest_evt3(raw: &[u8]) -> (u32, u64) {
        let mut h = crate::engine::Fnv::default();
        h.add(raw);
        (Self::events_evt3(raw), h.0)
    }

    pub fn events_evt3(raw: &[u8]) -> u32 {
        let mut events = 0u32;
        for w in raw.chunks_exact(2) {
            let w = u16::from_le_bytes([w[0], w[1]]);
            events += match w >> 12 {
                0x2 => 1,
                0x4 => (w & 0x0fff).count_ones(),
                0x5 => (w & 0x00ff).count_ones(),
                _ => 0,
            };
        }
        events
    }

    pub fn events(raw: &[u8]) -> u32 {
        let mut events = 0u32;
        for w in raw.chunks_exact(8) {
            let w = u64::from_le_bytes(w.try_into().expect("8 bytes"));
            if w >> 61 == 0 {
                events += (w as u32).count_ones();
            }
        }
        events
    }
}

impl Shared {
    pub fn new(data_dir: PathBuf, live: bool) -> Arc<Shared> {
        let (frames, _) = watch::channel(None);
        let (meters, _) = watch::channel(Arc::new(String::from("{}")));
        let (events, _) = broadcast::channel(64);
        let mut persist: Persist = std::fs::read_to_string(data_dir.join("studio.json")).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
        let ring_cfg = persist.ring.clone().unwrap_or(json!({}));
        let saved_ring_mb = ring_cfg.get("max_mb").and_then(Value::as_f64).unwrap_or(256.0).clamp(16.0, 1024.0);
        let ring_mb = saved_ring_mb.min(crate::ring::MAX_RING_MB);
        let sensor = crate::sensor::SensorState::new(persist.sensor.as_ref());
        let ring_s = ring_cfg.get("seconds").and_then(Value::as_f64).unwrap_or(30.0).clamp(5.0, 60.0);
        // saved settings pass the same checks as the commands that set them; a value out of range resets to the default
        let render = persist.render.and_then(|r| RenderCfg::default().merged(&serde_json::to_value(r).ok()?).ok()).unwrap_or_default();
        let views = persist.views.and_then(|v| ViewsCfg::default().merged(&serde_json::to_value(v).ok()?).ok()).unwrap_or_default();
        persist.render = Some(render);
        persist.views = Some(views);
        let (noise, noise_new) = crate::noise::Noise::load(&data_dir, persist.noise.as_ref(), live);
        if noise_new {
            persist.noise = Some(noise.persist());
        }
        let shared = Arc::new(Shared {
            cfg: Mutex::new(render),
            views: Mutex::new(views),
            views_clients: AtomicU64::new(0),
            views_px: AtomicU64::new(320),
            deflate_clients: AtomicU64::new(0),
            frames,
            meters,
            events,
            recent: Mutex::new(VecDeque::with_capacity(RECENT)),
            hist: Mutex::new(VecDeque::from(vec![[0, 0]; HIST])),
            seq: AtomicU32::new(0),
            player_active: AtomicBool::new(false),
            source: Mutex::new(SourceInfo::default()),
            control: Mutex::new(None),
            live_stats: Mutex::new(LiveStats::default()),
            camera_stop: AtomicBool::new(false),
            camera_generation: AtomicU64::new(0),
            camera_generation_started_mono_us: AtomicU64::new(0),
            camera_last_packet_mono_us: AtomicU64::new(0),
            camera_packets: AtomicU64::new(0),
            camera_events: AtomicU64::new(0),
            source_events: AtomicU64::new(0),
            camera_last_event_mono_us: AtomicU64::new(0),
            ledger: Mutex::new(Ledger::default()),
            ring: Arc::new(Mutex::new(Ring::new((ring_mb * 1e6) as u64, ring_s))),
            slot_meter: Mutex::new(None),
            contract: Mutex::new(None),
            transport: Mutex::new(Transport::default()),
            n: AtomicU64::new(persist.n),
            data_dir,
            t0: Instant::now(),
            lists_rev: AtomicU64::new(1),
            live,
            persist: Mutex::new(persist),
            peak_frame: Mutex::new(None),
            owner: Mutex::new((false, 0)),
            latest_tiles: Mutex::new(None),
            tiles_published: AtomicU64::new(0),
            noise: Mutex::new(noise),
            noise_gen: AtomicU64::new(1),
            sensor_q: crate::sensor::Queue::default(),
            tx_log: Mutex::new(crate::sensor::TxLog::default()),
            sensor: Mutex::new(sensor),
            heavy: Arc::new(tokio::sync::Semaphore::new(1)),
            import_bytes: AtomicU64::new(0),
            lane: Mutex::new(VecDeque::new()),
            last_seq: AtomicU64::new(0),
            newest_sensor_us: AtomicI64::new(0),
            imx636_ctl: Mutex::new(None),
            view_worker_delay_us: Arc::default(),
            view_render_delay_us: AtomicU64::new(0),
            view_tally: Mutex::new(serde_json::Value::Null),
            imx636_next: Mutex::new(None),
            imx636_cmd: Mutex::new(()),
            imx636_cursor: Mutex::new(None),
            raw_drains: Default::default(),
            imx636_want: Mutex::new(unievent_backend_imx636::control::Settings::factory()),
            sensor_log: Mutex::new(VecDeque::new()),
            sensor_holds: Mutex::new(HashMap::new()),
            restart_camera: std::sync::atomic::AtomicBool::new(false),
            snapshot_uploads: Arc::new(tokio::sync::Semaphore::new(2)),
            import_uploads: Arc::new(tokio::sync::Semaphore::new(1)),
            receive_deadline_ms: AtomicU64::new(30_000),
            ws_idle_ms: AtomicU64::new(600_000),
            #[cfg(test)]
            snapshot_test_space: Mutex::new(None),
            read_slots: Arc::new(tokio::sync::Semaphore::new(8)),
            tile_deadline: Mutex::new(None),
            journal_sink: Mutex::new(None),
            fatal: Mutex::new(None),
            fatal_notify: tokio::sync::Notify::new(),
            saves: Arc::new(SaveQueue::default()),
            #[cfg(test)]
            before_write: Mutex::new(None),
            #[cfg(test)]
            last_writer: Mutex::new(None),
            #[cfg(test)]
            after_save: Mutex::new(None),
        });
        let (weak, queue) = (Arc::downgrade(&shared), shared.saves.clone());
        std::thread::Builder::new().name("settings".into()).spawn(move || settings_writer(weak, queue)).expect("thread");
        if ring_mb < saved_ring_mb {
            shared.journal(&format!("warn ring_cap_clamped: the saved replay buffer limit of {saved_ring_mb} MB would leave less than the {} MB base under the {} MiB memory budget; Studio uses {ring_mb} MB.",
                                    crate::ring::RSS_BASE_BYTES as f64 / 1e6, crate::ring::RSS_BUDGET_BYTES >> 20));
        }
        shared
    }

    /// Notes the sensor state now (mask and anti-flicker, confirmed or being written), in force from the next packet.
    pub fn sensor_note(&self) {
        let (cam, state, mask) = {
            let n = lock(&self.noise);
            (n.cam, n.clip_meta(), n.held_mask())
        };
        // what must stay: the state at the oldest packet of the replay buffer and of each clip being written
        let mut holds: Vec<(u64, u64)> = lock(&self.sensor_holds).values().copied().collect();
        let oldest = {
            let r = lock(&self.ring);
            r.segs.front().and_then(|s| s.pk.first().map(|p| (s.gen, p.seq)))
        };
        holds.extend(oldest);
        let mut l = lock(&self.sensor_log);
        if l.back().is_some_and(|b| b.cam == cam && b.state == state) {
            return;
        }
        l.push_back(SensorNote { cam, seq: self.last_seq.load(Relaxed), utc: crate::engine::now_utc(), state, mask });
        prune_notes(&mut l, &holds);
    }

    /// Clip `id` holds packets from `seq` of camera start `cam` on: the sensor history from there stays.
    pub fn sensor_hold(&self, id: &str, cam: u64, seq: u64) {
        lock(&self.sensor_holds).insert(id.to_string(), (cam, seq));
    }

    pub fn sensor_release(&self, id: &str) {
        lock(&self.sensor_holds).remove(id);
    }

    /// The sensor state in force at packet `first` of camera start `cam`, and every confirmed change through packet
    /// `last`: what a clip of those packets records.
    pub fn sensor_span(&self, cam: u64, first: u64, last: u64) -> (Value, Vec<Value>) {
        let l = lock(&self.sensor_log);
        let mine: Vec<&SensorNote> = l.iter().filter(|n| n.cam == cam).collect();
        let full = |n: &SensorNote| {
            let mut s = n.state.clone();
            if let Some(m) = &n.mask {
                s["mask"] = m.json_with_pixels();
            }
            s
        };
        // no note before the first packet: the camera start's own note is gone, so the history is not known
        let start = mine.iter().rev().find(|n| n.seq < first).map_or_else(
            || json!({ "mask_state": "unknown", "history": "unavailable", "note": "Studio no longer holds the sensor state this clip started in." }),
            |n| full(n),
        );
        let changes = mine.iter().filter(|n| n.seq >= first && n.seq < last).map(|n| json!({ "from_packet_seq": n.seq + 1, "utc": n.utc, "state": full(n) })).collect();
        (start, changes)
    }

    pub fn noise_changed(&self) {
        self.noise_gen.fetch_add(1, Relaxed);
    }

    /// Hands the main view to the player with its source's whole transport (`Some`), or back to the live view
    /// (`None`); returns the new owner generation. The generation and the transport change under one lock, so no
    /// reader sees the new generation beside the previous source's clip or mode.
    pub fn set_owner(&self, player: Option<Transport>) -> u32 {
        let mut o = lock(&self.owner);
        o.0 = player.is_some();
        o.1 = o.1.wrapping_add(1);
        self.player_active.store(o.0, Relaxed);
        let mut tr = lock(&self.transport);
        *tr = player.unwrap_or_default();
        tr.gen = o.1;
        o.1
    }

    /// The owner generation a renderer stamps on its frame before drawing it.
    pub fn owner_gen(&self) -> u32 {
        lock(&self.owner).1
    }

    pub fn mono_us(&self) -> u64 {
        self.t0.elapsed().as_micros() as u64
    }

    /// Start the accounting generation before trying to open the device. Past terminal evidence stays auditable.
    pub fn begin_camera_generation(&self, generation: u64) {
        let _source = lock(&self.source);
        let mut l = lock(&self.ledger);
        if self.camera_generation.load(Relaxed) == generation { return; }
        if let Some(old) = l.live_accounting.take() {
            let old_state = old["state"].as_str().unwrap_or("unknown");
            l.live_unverified_generations += u64::from(old_state != "clean" && old_state != "lossy");
            l.live_lossy_generations += u64::from(old_state == "lossy");
            if l.live_history.len() == 64 { l.live_history.pop_front(); l.live_history_dropped += 1; }
            l.live_history.push_back(old);
            l.live_base = LiveBase { source_lost: l.source_lost, starved: l.starved, oversize: l.oversize, rec_written: l.rec_written,
                rec_unwritten: l.rec_unwritten, events_lost: l.events_lost, events_lost_hi: l.events_lost_hi, lost_frames: l.lost_frames, coverage_gaps: l.coverage_gaps };
        }
        self.camera_last_packet_mono_us.store(0, Relaxed);
        self.camera_packets.store(0, Relaxed);
        self.camera_events.store(0, Relaxed);
        self.source_events.store(0, Relaxed);
        self.camera_last_event_mono_us.store(0, Relaxed);
        self.camera_generation_started_mono_us.store(self.mono_us(), Relaxed);
        self.camera_generation.store(generation, std::sync::atomic::Ordering::Release);
        l.live_ready = false;
        l.live_accounting = None;
    }

    /// Only nonempty RAW packets actually published by the backend advance camera readiness.
    pub fn note_camera_packets(&self, generation: u64, packets: u64) {
        let _source = lock(&self.source);
        self.camera_packets_published(generation, packets);
    }

    pub fn try_note_camera_packets(&self, generation: u64, packets: u64) -> bool {
        let _source = match self.source.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return false,
        };
        self.camera_packets_published(generation, packets);
        true
    }

    fn camera_packets_published(&self, generation: u64, packets: u64) {
        if self.camera_generation.load(Relaxed) != generation { return; }
        self.camera_last_packet_mono_us.store(self.mono_us(), Relaxed);
        self.camera_packets.fetch_add(packets, std::sync::atomic::Ordering::Release);
    }

    pub fn note_camera_events(&self, generation: u64, events: u64) {
        let _source = lock(&self.source);
        if events == 0 || self.camera_generation.load(Relaxed) != generation { return; }
        self.camera_last_event_mono_us.store(self.mono_us(), Relaxed);
        self.camera_events.fetch_add(events, std::sync::atomic::Ordering::Release);
    }

    /// This generation's cumulative acquired events, stored by the capture thread without a lock.
    pub fn publish_source_events(&self, generation: u64, total: u64) {
        if self.camera_generation.load(std::sync::atomic::Ordering::Acquire) == generation {
            self.source_events.store(total, Relaxed);
        }
    }

    pub fn set_source(&self, f: impl FnOnce(&mut SourceInfo)) {
        let ready = {
            let mut s = lock(&self.source);
            f(&mut s);
            s.kind == "live" && s.state == "streaming"
        };
        if self.live {
            lock(&self.ledger).live_ready = ready;
        }
    }

    pub fn next_n(&self) -> u64 {
        let n = self.n.fetch_add(1, Relaxed) + 1;
        self.save(|p| p.n = n);
        n
    }

    /// Publishes one rendered frame and keeps it for snapshots, if it was drawn by the view's owner in the current
    /// owner generation (checked and published under the owner lock, so ownership cannot change in between).
    /// Returns whether it was published.
    pub fn publish(&self, f: Arc<Frame>, by_player: bool) -> bool {
        let o = lock(&self.owner);
        if o.0 != by_player || f.gen != o.1 {
            return false;
        }
        {
            let mut r = lock(&self.recent);
            if r.len() >= RECENT {
                r.pop_front();
            }
            r.push_back(f.clone());
        }
        if !f.tiles.is_empty() {
            let mut latest = lock(&self.latest_tiles);
            self.tiles_published.fetch_add(1, Relaxed);
            *latest = Some(f.clone());
        }
        self.frames.send_replace(Some(f));
        true
    }

    /// A one-off event for every client: a toast with a level, a code and a sentence.
    pub fn event(&self, level: &str, code: &str, message: &str, extra: Value) {
        let mut v = json!({ "t": "event", "level": level, "code": code, "message": message, "utc": crate::engine::now_utc() });
        if let (Value::Object(m), Value::Object(e)) = (&mut v, extra) {
            m.extend(e);
        }
        let _ = self.events.send(Arc::new(v.to_string()));
        self.journal(&format!("{level} {code}: {message}"));
    }

    /// One line in the service journal (stderr), stamped with the UTC time, so the timeline of an unattended run is
    /// there to read when no page was open.
    pub fn journal(&self, text: &str) {
        let line = format!("{} {}", crate::engine::now_utc(), text.replace(['\n', '\r'], " "));
        match &*lock(&self.journal_sink) {
            Some(lines) => lock(lines).push(line),
            None => eprintln!("{line}"),
        }
    }

    /// Studio cannot go on serving and asks to exit: the shutdown task ends the running recordings and the process
    /// exits nonzero, so the service manager (`Restart=on-failure`) starts a clean one.
    pub fn fatal(&self, why: &str) {
        self.event("error", "restarting", &format!("{why}. Studio ends its recordings and exits so that the service starts it again."), json!({}));
        *lock(&self.fatal) = Some(why.to_string());
        self.fatal_notify.notify_one();
    }

    /// The camera session was stopped and given 3 s to end. One that did not end may still hold the device when
    /// Studio opens the camera again, so the page and the journal are told.
    pub fn note_session_end(&self, finished: bool) {
        if !finished {
            self.event("warn", "session_stuck", "The camera session did not stop within 3 s. Studio opens the camera again, but the old session may still hold the device.", json!({}));
        }
    }

    /// A camera that cannot be opened or that stopped streaming, as one journal line: the first of an episode, then
    /// at most one a minute while Studio goes on retrying every 2 s. Returns whether a line was written.
    pub fn note_camera_retry(&self, limiter: &mut Limiter, now: Instant, state: &str, message: &str, attempt: u64) -> bool {
        if !limiter.due(now) {
            return false;
        }
        self.journal(&format!("camera {state} (attempt {attempt}): {message}"));
        true
    }

    pub fn lists_changed(&self) {
        self.lists_rev.fetch_add(1, Relaxed);
    }

    /// Changes the persisted settings and hands them to the settings writer thread, which writes `studio.json`
    /// atomically (a temporary file, then a rename). The caller, often an async worker, never waits for the disk; a
    /// write that fails is reported as an event (`settings_save`). Saves made while the writer is busy are merged:
    /// the file ends up holding the newest settings.
    pub fn save(&self, f: impl FnOnce(&mut Persist)) {
        // the text is made and queued under the settings lock, so a newer state is never overtaken by an older one
        let mut p = lock(&self.persist);
        f(&mut p);
        let text = serde_json::to_string_pretty(&*p).unwrap_or_default();
        let mut q = self.saves.state.lock().unwrap_or_else(PoisonError::into_inner);
        q.pending = Some(text);
        drop(q);
        self.saves.wake.notify_one();
    }

    /// Waits until every queued save is on the disk or `timeout` passes (Studio calls it before it exits); true when
    /// nothing is left to write.
    pub fn flush_saves(&self, timeout: Duration) -> bool {
        let end = Instant::now() + timeout;
        let mut q = self.saves.state.lock().unwrap_or_else(PoisonError::into_inner);
        while q.pending.is_some() || q.writing {
            let Some(left) = end.checked_duration_since(Instant::now()) else { return false };
            q = self.saves.idle.wait_timeout(q, left).unwrap_or_else(PoisonError::into_inner).0;
        }
        true
    }

    fn write_settings(&self, text: &str) -> Result<(), String> {
        use std::io::Write;
        static NEXT: AtomicU64 = AtomicU64::new(0);
        #[cfg(test)]
        {
            let hook = lock(&self.before_write).clone();
            if let Some(h) = hook {
                h();
            }
            *lock(&self.last_writer) = std::thread::current().name().map(str::to_string);
        }
        std::fs::create_dir_all(&self.data_dir).map_err(|e| format!("{}: {e}", self.data_dir.display()))?;
        let (tmp, mut file) = loop {
            let tmp = self.data_dir.join(format!(".studio.json.{}.{}", std::process::id(), NEXT.fetch_add(1, Relaxed)));
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp) {
                Ok(f) => break (tmp, f),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("{}: {e}", tmp.display())),
            }
        };
        let target = self.data_dir.join("studio.json");
        let done = file.write_all(text.as_bytes()).and_then(|_| file.sync_all()).and_then(|_| {
            drop(file);
            std::fs::rename(&tmp, &target)
        });
        if let Err(e) = done {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("{}: {e}", target.display()));
        }
        Ok(())
    }
}

/// The settings writer: takes the newest queued text, writes it, reports a failure, and ends when Studio's shared
/// state is gone.
fn settings_writer(sh: Weak<Shared>, q: Arc<SaveQueue>) {
    let mut report = Limiter::new(Duration::from_secs(60));
    let mut failing = false;
    loop {
        let text = {
            let mut st = q.state.lock().unwrap_or_else(PoisonError::into_inner);
            loop {
                if let Some(t) = st.pending.take() {
                    st.writing = true;
                    break t;
                }
                st = q.wake.wait_timeout(st, Duration::from_secs(1)).unwrap_or_else(PoisonError::into_inner).0;
                if sh.strong_count() == 0 {
                    return;
                }
            }
        };
        let Some(shared) = sh.upgrade() else { return };
        let result = shared.write_settings(&text);
        {
            q.state.lock().unwrap_or_else(PoisonError::into_inner).writing = false;
            q.idle.notify_all();
        }
        match result {
            Err(e) if report.due(Instant::now()) => {
                failing = true;
                shared.event("error", "settings_save", &format!("The settings could not be saved ({e}). Studio goes on with them, but a restart will lose the change."), json!({}));
            }
            Err(_) => failing = true,
            Ok(()) if failing => {
                failing = false;
                report.reset();
                shared.event("info", "settings_saved", "The settings are saved again.", json!({}));
            }
            Ok(()) => {}
        }
        #[cfg(test)]
        if let Some(done) = &*lock(&shared.after_save) { let _ = done.send(()); };
    }
}

#[cfg(test)]
mod ledger_tests {
    use super::*;

    #[test]
    fn live_ledger_waits_for_camera_data() {
        let v = Ledger::default().json(true);
        assert_eq!(v["state"], "waiting", "zero counters before capture are not evidence of no loss");
        assert!(v["summary"].as_str().unwrap().to_lowercase().contains("waiting"));
    }

    #[test]
    fn live_ledger_waits_again_during_camera_restart() {
        let sh = Shared::new(crate::test_root().join(format!("studio-state-live-ledger-{}", std::process::id())), true);
        sh.set_source(|s| { s.kind = "live".into(); s.state = "starting".into(); });
        assert_eq!(lock(&sh.ledger).json(true)["state"], "waiting");
        sh.set_source(|s| s.state = "streaming".into());
        assert_eq!(lock(&sh.ledger).json(true)["state"], "unknown", "streaming without an SDK ledger is unverified");
        sh.set_source(|s| s.state = "camera_lost".into());
        assert_eq!(lock(&sh.ledger).json(true)["state"], "waiting");
    }
}

#[cfg(test)]
mod journal_tests {
    use super::*;

    fn collected(sh: &Shared) -> Arc<Mutex<Vec<String>>> {
        let lines = Arc::new(Mutex::new(Vec::new()));
        *lock(&sh.journal_sink) = Some(lines.clone());
        lines
    }

    /// M2: every state event is also a journal line with the UTC time, so a failure with no page open leaves a trace.
    #[test]
    fn every_state_event_is_also_a_stamped_journal_line() {
        let sh = Shared::new(crate::test_root().join(format!("studio-journal-{}", std::process::id())), true);
        let lines = collected(&sh);
        sh.event("error", "clip_meta", "The metadata could not be written.\nThe parts are on disk.", json!({}));
        sh.event("info", "record_start", "Recording.", json!({}));
        let got = lock(&lines).clone();
        assert_eq!(got.len(), 2, "both events are journaled: {got:?}");
        let (stamp, rest) = got[0].split_once(' ').unwrap();
        assert!(stamp.len() == 24 && stamp.ends_with('Z') && stamp.as_bytes()[10] == b'T', "a UTC stamp first: {stamp}");
        assert!(rest.starts_with("error clip_meta: The metadata could not be written."), "{rest}");
        assert!(!got[0].contains('\n'), "one line per event");
        assert!(got[1].ends_with("info record_start: Recording."), "{}", got[1]);
    }

    /// M2: a camera that stays missing writes its first failure, then one line a minute, not one every 2 s.
    #[test]
    fn camera_retry_failures_are_journaled_once_then_once_a_minute() {
        let sh = Shared::new(crate::test_root().join(format!("studio-journal-retry-{}", std::process::id())), true);
        let lines = collected(&sh);
        let mut lim = Limiter::new(Duration::from_secs(60));
        let t0 = Instant::now();
        let at = |s: f64| t0 + Duration::from_secs_f64(s);
        let mut wrote = Vec::new();
        for k in 0..40u64 {
            // a retry every 2 s for 78 s
            wrote.push(sh.note_camera_retry(&mut lim, at(k as f64 * 2.0), "camera_missing", "Camera not found or busy: /dev/video0", k + 1));
        }
        let due: Vec<usize> = wrote.iter().enumerate().filter(|(_, w)| **w).map(|(i, _)| i).collect();
        assert_eq!(due, vec![0, 30], "the first failure, then the one at 60 s: {due:?}");
        let got = lock(&lines).clone();
        assert_eq!(got.len(), 2, "{got:?}");
        assert!(got[0].contains("camera_missing") && got[0].contains("attempt 1") && got[0].contains("/dev/video0"), "{}", got[0]);
        assert!(got[1].contains("attempt 31"), "{}", got[1]);
    }

    /// The result of stopping the camera session was discarded, so a session that did not end left no trace.
    #[test]
    fn a_camera_session_that_does_not_end_in_time_is_reported() {
        let sh = Shared::new(crate::test_root().join(format!("studio-journal-session-{}", std::process::id())), true);
        let lines = collected(&sh);
        sh.note_session_end(true);
        assert!(lock(&lines).is_empty(), "a session that ended says nothing");
        sh.note_session_end(false);
        let got = lock(&lines).clone();
        assert_eq!(got.len(), 1, "a session still running after 3 s is journaled: {got:?}");
        assert!(got[0].contains("session_stuck") && got[0].contains("did not stop within 3 s"), "{}", got[0]);
    }

    #[test]
    fn a_limiter_lets_the_first_call_through_then_one_per_period_and_starts_over_on_reset() {
        let mut lim = Limiter::new(Duration::from_secs(60));
        let t0 = Instant::now();
        assert!(lim.due(t0));
        assert!(!lim.due(t0 + Duration::from_secs(59)));
        assert!(lim.due(t0 + Duration::from_secs(60)));
        assert!(!lim.due(t0 + Duration::from_secs(61)));
        lim.reset();
        assert!(lim.due(t0 + Duration::from_secs(62)), "a new episode");
    }
}

#[cfg(test)]
mod save_tests {
    use super::*;

    fn shared(name: &str) -> (Arc<Shared>, PathBuf) {
        let dir = crate::test_root().join(format!("studio-save-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        (Shared::new(dir.clone(), true), dir)
    }

    fn saved_n(dir: &std::path::Path) -> Option<u64> {
        let text = std::fs::read_to_string(dir.join("studio.json")).ok()?;
        serde_json::from_str::<Persist>(&text).ok().map(|p| p.n)
    }

    /// M5: the settings are written by a thread of their own, never by the async worker that asked.
    #[test]
    fn settings_are_written_by_the_settings_thread_and_not_by_the_caller() {
        let (sh, dir) = shared("thread");
        sh.save(|p| p.n = 7);
        assert!(sh.flush_saves(Duration::from_secs(5)));
        assert_eq!(saved_n(&dir), Some(7));
        let writer = lock(&sh.last_writer).clone();
        assert_eq!(writer.as_deref(), Some("settings"), "written on {writer:?}");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// M5: two settings commands on a hung disk used to hold both async workers. The caller returns at once while
    /// the writer is stuck, and the file ends with the newest settings.
    #[test]
    fn a_stuck_disk_never_holds_the_caller_and_the_file_ends_with_the_newest_settings() {
        let (sh, dir) = shared("stuck");
        let (hold_tx, hold_rx) = std::sync::mpsc::channel::<()>();
        let hold_rx = Mutex::new(hold_rx);
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        *lock(&sh.before_write) = Some(Arc::new(move || {
            entered_tx.send(()).unwrap();
            let _ = lock(&hold_rx).recv();
        }));
        sh.save(|p| p.n = 0);
        entered_rx.recv().unwrap();
        assert!(!sh.flush_saves(Duration::ZERO), "a write in progress is not a flushed queue");
        let caller = {
            let sh = sh.clone();
            std::thread::spawn(move || {
                for n in 1..=200u64 { sh.save(|p| p.n = n); }
            })
        };
        // The caller must finish while the disk gate is still closed, independent of scheduling speed.
        caller.join().unwrap();
        assert!(!sh.flush_saves(Duration::ZERO), "the writer remains stuck after every caller returned");
        *lock(&sh.before_write) = None;
        drop(hold_tx);
        assert!(sh.flush_saves(Duration::from_secs(60)), "the writer finished once the disk answered");
        assert_eq!(saved_n(&dir), Some(200), "the newest settings are on the disk");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// M5: a save that fails (here: `studio.json` is a directory, so the rename cannot replace it) used to vanish.
    #[test]
    fn a_failed_settings_save_is_reported_as_an_event_and_so_is_the_recovery() {
        let (sh, dir) = shared("fail");
        std::fs::create_dir_all(dir.join("studio.json").join("inside")).unwrap();
        let mut events = sh.events.subscribe();
        let (done, completed) = std::sync::mpsc::channel();
        *lock(&sh.after_save) = Some(done);
        sh.save(|p| p.n = 1);
        let next = |events: &mut tokio::sync::broadcast::Receiver<Arc<String>>| {
            completed.recv().unwrap();
            events.try_recv().ok().and_then(|event| serde_json::from_str::<Value>(&event).ok()).unwrap_or(Value::Null)
        };
        let e = next(&mut events);
        assert_eq!((e["code"].as_str(), e["level"].as_str()), (Some("settings_save"), Some("error")), "SETTINGS_WRITER_MUST_REPORT_RESULT: {e}");
        assert!(e["message"].as_str().unwrap().contains("could not be saved"), "{e}");
        std::fs::remove_dir_all(dir.join("studio.json")).unwrap();
        sh.save(|p| p.n = 2);
        let e = next(&mut events);
        assert_eq!(e["code"], "settings_saved", "{e}");
        assert_eq!(saved_n(&dir), Some(2));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_saved_ring_cap_above_the_memory_budget_is_clamped_at_startup() {
        for (saved, expected) in [(128.0, 128_000_000), (1024.0, 256_000_000)] {
            let dir = crate::test_root().join(format!("studio-save-ringcap-{saved}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("studio.json"), json!({ "n": 0, "ring": { "max_mb": saved, "seconds": 30.0 } }).to_string()).unwrap();
            let sh = Shared::new(dir.clone(), true);
            assert_eq!(lock(&sh.ring).max_bytes, expected, "RING_CAP_MUST_FIT_THE_MEMORY_BUDGET: saved {saved} MB");
            drop(sh);
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}
